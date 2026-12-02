//! The once-per-process loader state: registry, trap and probe counters, slot table, host modules, loaded images.

use crate::registry::{ExportKey, ModuleKind, Registry};
use crate::{LoadError, ProcessOptions, TrapRecord};
use std::ffi::c_void;
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

const DLL_THREAD_ATTACH: u32 = 2;
const DLL_THREAD_DETACH: u32 = 3;

static PROCESS: OnceLock<Process> = OnceLock::new();

/// A shim module's opaque handle is the address of its record (never an image or a host module).
#[derive(Debug)]
pub(crate) struct ShimRecord {
    pub name: Box<str>,
}

#[derive(Debug)]
struct ImageRec {
    name: Box<str>,
    base: u64,
    size: u64,
    callbacks: Vec<u64>,
    attached: bool,
}

/// The installed loader. Obtained from [`install`] or [`installed`]; lives until the process ends.
#[derive(Debug)]
pub struct Process {
    pub(crate) reg: Registry,
    scratch: PathBuf,
    on_trap: Option<fn(&TrapRecord)>,
    log: Mutex<Option<File>>,
    traps: AtomicU64,
    probes: AtomicU64,
    last: Mutex<Option<TrapRecord>>,
    slots: Mutex<Vec<(Box<str>, ExportKey)>>,
    pub(crate) shims: Box<[ShimRecord]>,
    pub(crate) hosts: Mutex<Vec<(Box<str>, usize)>>,
    images: Mutex<Vec<ImageRec>>,
    donors: AtomicU32,
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn os_code(e: &std::io::Error) -> u32 {
    e.raw_os_error().map_or(u32::MAX, |c| c as u32)
}

/// Installs the loader once per host process: fixes the registry, creates `scratch`, opens `trap_log`.
pub fn install(registry: Registry, opts: ProcessOptions) -> Result<&'static Process, LoadError> {
    if PROCESS.get().is_some() {
        return Err(LoadError::AlreadyInstalled);
    }
    // T1 loads the donor by full path: a relative `scratch` would let `LoadLibraryExW` search for it.
    let scratch = std::path::absolute(&opts.scratch).map_err(|e| LoadError::Options(os_code(&e)))?;
    std::fs::create_dir_all(&scratch).map_err(|e| LoadError::Options(os_code(&e)))?;
    let log = match &opts.trap_log {
        Some(p) => Some(std::fs::OpenOptions::new().create(true).append(true).open(p).map_err(|e| LoadError::Options(os_code(&e)))?),
        None => None,
    };
    let mut names: Vec<&str> = registry.modules(ModuleKind::Shim).collect();
    names.sort_unstable();
    let shims = names.into_iter().map(|n| ShimRecord { name: n.into() }).collect();
    let p = Process {
        scratch,
        on_trap: opts.on_trap,
        log: Mutex::new(log),
        traps: AtomicU64::new(0),
        probes: AtomicU64::new(0),
        last: Mutex::new(None),
        slots: Mutex::new(Vec::new()),
        shims,
        hosts: Mutex::new(Vec::new()),
        images: Mutex::new(Vec::new()),
        donors: AtomicU32::new(0),
        reg: registry,
    };
    PROCESS.set(p).map_err(|_| LoadError::AlreadyInstalled)?;
    PROCESS.get().ok_or(LoadError::AlreadyInstalled)
}

/// The installed loader, if [`install`] succeeded in this process.
pub fn installed() -> Option<&'static Process> {
    PROCESS.get()
}

impl Process {
    /// Runs `DLL_THREAD_ATTACH` TLS callbacks of every attached image, in load order. Call it on every thread that
    /// runs guest code (other than the primary one) before it does.
    pub fn thread_attach(&self) {
        self.notify(DLL_THREAD_ATTACH);
    }

    /// Runs `DLL_THREAD_DETACH` TLS callbacks of every attached image, in reverse load order, after the thread's
    /// last guest code.
    pub fn thread_detach(&self) {
        self.notify(DLL_THREAD_DETACH);
    }

    fn notify(&self, reason: u32) {
        let mut calls: Vec<(u64, u64)> = lock(&self.images)
            .iter()
            .filter(|i| i.attached)
            .flat_map(|i| i.callbacks.iter().map(move |cb| (i.base, *cb)))
            .collect();
        if reason == DLL_THREAD_DETACH {
            calls.reverse();
        }
        for (base, cb) in calls {
            // SAFETY: `cb` is a relocated TLS callback validated inside a loaded image whose `process_attach` (an
            // `unsafe` call that vouches for running its code) already ran; no lock is held across the call.
            let f: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = unsafe { std::mem::transmute(cb as usize) };
            // SAFETY: as above; TLS callback signature `fn(base, reason, reserved)` [A PE/COFF].
            unsafe { f(base as *mut c_void, reason, std::ptr::null_mut()) };
        }
    }

    /// Calls that reached a trampoline (at most one per process in practice: the first one ends it).
    pub fn traps(&self) -> u64 {
        self.traps.load(Ordering::SeqCst)
    }

    /// Dynamic lookups of a missing shim export (`GetProcAddress` returned NULL).
    pub fn probes(&self) -> u64 {
        self.probes.load(Ordering::SeqCst)
    }

    /// The record of the last trap.
    pub fn last_trap(&self) -> Option<TrapRecord> {
        lock(&self.last).clone()
    }

    pub(crate) fn scratch(&self) -> &Path {
        &self.scratch
    }

    pub(crate) fn donor_counter(&self) -> &AtomicU32 {
        &self.donors
    }

    pub(crate) fn on_trap(&self) -> Option<fn(&TrapRecord)> {
        self.on_trap
    }

    pub(crate) fn next_trap(&self) -> u64 {
        self.traps.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub(crate) fn set_last_trap(&self, r: TrapRecord) {
        *lock(&self.last) = Some(r);
    }

    /// Writes one diagnostic line to stderr and to `trap_log` (flushed).
    pub(crate) fn log_line(&self, line: &str) {
        let mut err = std::io::stderr().lock();
        let _ = writeln!(err, "{line}");
        let _ = err.flush();
        if let Some(f) = lock(&self.log).as_mut() {
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
        }
    }

    /// Counts and logs a `GetProcAddress` miss on a shim module.
    pub(crate) fn probe(&self, dll: &str, key: &ExportKey) {
        let n = self.probes.fetch_add(1, Ordering::SeqCst) + 1;
        self.log_line(&format!("biscuit-probe n={n} {dll}!{key} result=null error=ERROR_PROC_NOT_FOUND"));
    }

    /// Appends slot metadata; returns the first new slot id.
    pub(crate) fn add_slots(&self, new: &[(Box<str>, ExportKey)]) -> Result<u32, LoadError> {
        let mut slots = lock(&self.slots);
        let first = u32::try_from(slots.len()).map_err(|_| LoadError::Thunks(0))?;
        u32::try_from(slots.len() + new.len()).map_err(|_| LoadError::Thunks(0))?;
        slots.extend_from_slice(new);
        Ok(first)
    }

    pub(crate) fn slot(&self, id: u32) -> Option<(Box<str>, ExportKey)> {
        lock(&self.slots).get(id as usize).cloned()
    }

    pub(crate) fn register(&self, name: &str, base: u64, size: u64, callbacks: Vec<u64>) {
        let name = self.reg.canonical(name).unwrap_or_else(|| name.into());
        lock(&self.images).push(ImageRec { name, base, size, callbacks, attached: false });
    }

    pub(crate) fn unregister(&self, base: u64) {
        lock(&self.images).retain(|i| i.base != base);
    }

    pub(crate) fn set_attached(&self, base: u64, on: bool) {
        if let Some(i) = lock(&self.images).iter_mut().find(|i| i.base == base) {
            i.attached = on;
        }
    }

    /// Base of the loaded guest image named `canonical`, or of the first one for `None`.
    pub(crate) fn guest_base(&self, canonical: Option<&str>) -> Option<u64> {
        let images = lock(&self.images);
        match canonical {
            None => images.first().map(|i| i.base),
            Some(n) => images.iter().find(|i| &*i.name == n).map(|i| i.base),
        }
    }

    /// Base of the loaded guest image containing `addr`.
    pub(crate) fn guest_containing(&self, addr: u64) -> Option<u64> {
        lock(&self.images).iter().find(|i| addr >= i.base && addr - i.base < i.size).map(|i| i.base)
    }
}
