//! The once-per-process loader state: registry, trap and probe counters, slot table, host modules, loaded images.

use crate::registry::{ExportKey, ModuleKind, Registry};
use crate::{LoadError, ProcessOptions, TrapRecord};
use std::ffi::c_void;
use std::fs::File;
use std::io::Write as _;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

const DLL_THREAD_ATTACH: u32 = 2;
const DLL_THREAD_DETACH: u32 = 3;

static PROCESS: OnceLock<Process> = OnceLock::new();

thread_local! {
    /// Ids of the images whose `DLL_THREAD_ATTACH` (or `DLL_PROCESS_ATTACH`) already ran on this thread.
    static ATTACHED: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// One slot-table entry: the module and export a trampoline slot stands for.
type SlotMeta = (Box<str>, ExportKey);

/// A shim module's opaque handle is the address of its record (never an image or a host module).
#[derive(Debug)]
pub(crate) struct ShimRecord {
    pub name: Box<str>,
}

#[derive(Debug)]
struct ImageRec {
    id: u64,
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
    /// Indexed by slot id; `None` entries belong to no loaded image and are reused by later loads.
    slots: Mutex<Vec<Option<SlotMeta>>>,
    pub(crate) shims: Box<[ShimRecord]>,
    pub(crate) hosts: Mutex<Vec<(Box<str>, usize)>>,
    images: Mutex<Vec<ImageRec>>,
    next_image: AtomicU64,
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
        next_image: AtomicU64::new(1),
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
    /// Runs the `DLL_THREAD_ATTACH` TLS callbacks of every attached image this thread has not attached to yet, in
    /// load order. Idempotent per (thread, image): call it on every thread that runs guest code (other than the
    /// primary one) before each dispatch, so a thread started before an image loaded still attaches to it.
    pub fn thread_attach(&self) {
        let mut calls = Vec::new();
        {
            let images = lock(&self.images);
            ATTACHED.with_borrow_mut(|done| {
                done.retain(|id| images.iter().any(|i| i.id == *id));
                for i in images.iter().filter(|i| i.attached) {
                    if !done.contains(&i.id) {
                        done.push(i.id);
                        calls.extend(i.callbacks.iter().map(|cb| (i.base, *cb)));
                    }
                }
            });
        }
        run_callbacks(&calls, DLL_THREAD_ATTACH);
    }

    /// Runs `DLL_THREAD_DETACH` TLS callbacks of the attached images this thread attached to, in reverse load order,
    /// after the thread's last guest code. The thread attaches afresh on its next [`Process::thread_attach`].
    pub fn thread_detach(&self) {
        let mut calls: Vec<(u64, u64)> = {
            let images = lock(&self.images);
            ATTACHED.with_borrow_mut(|done| {
                let calls = images
                    .iter()
                    .filter(|i| i.attached && done.contains(&i.id))
                    .flat_map(|i| i.callbacks.iter().map(move |cb| (i.base, *cb)))
                    .collect();
                done.clear();
                calls
            })
        };
        calls.reverse();
        run_callbacks(&calls, DLL_THREAD_DETACH);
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

    /// Stores slot metadata in the first run of free ids long enough (or at the end); returns the first slot id.
    /// The caller owns `[first, first + new.len())` until [`Process::release_slots`].
    pub(crate) fn add_slots(&self, new: &[SlotMeta]) -> Result<u32, LoadError> {
        alloc_slots(&mut lock(&self.slots), new)
    }

    /// Frees the slot ids `[first, first + n)` of an unloaded (or failed) image and trims the table's free tail.
    pub(crate) fn release_slots(&self, first: u32, n: u32) {
        free_slots(&mut lock(&self.slots), first, n);
    }

    pub(crate) fn slot(&self, id: u32) -> Option<SlotMeta> {
        lock(&self.slots).get(id as usize).cloned().flatten()
    }

    /// Records a loaded image; returns its process-unique id.
    pub(crate) fn register(&self, name: &str, base: u64, size: u64, callbacks: Vec<u64>) -> u64 {
        let name = self.reg.canonical(name).unwrap_or_else(|| name.into());
        let id = self.next_image.fetch_add(1, Ordering::SeqCst);
        lock(&self.images).push(ImageRec { id, name, base, size, callbacks, attached: false });
        id
    }

    /// Marks image `id` as attached on the calling thread (the one that ran its `DLL_PROCESS_ATTACH`).
    pub(crate) fn mark_thread_attached(id: u64) {
        ATTACHED.with_borrow_mut(|done| {
            if !done.contains(&id) {
                done.push(id);
            }
        });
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

/// Calls each `(base, callback)` with `reason`, holding no loader lock.
fn run_callbacks(calls: &[(u64, u64)], reason: u32) {
    for &(base, cb) in calls {
        // SAFETY: `cb` is a relocated TLS callback validated inside a loaded image whose `process_attach` (an
        // `unsafe` call that vouches for running its code) already ran; no lock is held across the call.
        let f: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = unsafe { std::mem::transmute(cb as usize) };
        // SAFETY: as above; TLS callback signature `fn(base, reason, reserved)` [A PE/COFF].
        unsafe { f(base as *mut c_void, reason, std::ptr::null_mut()) };
    }
}

fn alloc_slots(slots: &mut Vec<Option<SlotMeta>>, new: &[SlotMeta]) -> Result<u32, LoadError> {
    let n = new.len();
    if n == 0 {
        return Ok(0);
    }
    let mut run = 0;
    let mut start = None;
    for (i, s) in slots.iter().enumerate() {
        run = if s.is_none() { run + 1 } else { 0 };
        if run == n {
            start = Some(i + 1 - n);
            break;
        }
    }
    // No hole fits: extend the table, reusing its trailing free run.
    let start = start.unwrap_or(slots.len() - run);
    let first = u32::try_from(start).map_err(|_| LoadError::Thunks(0))?;
    u32::try_from(start + n).map_err(|_| LoadError::Thunks(0))?;
    if slots.len() < start + n {
        slots.resize(start + n, None);
    }
    for (s, m) in slots[start..start + n].iter_mut().zip(new) {
        *s = Some(m.clone());
    }
    Ok(first)
}

fn free_slots(slots: &mut Vec<Option<SlotMeta>>, first: u32, n: u32) {
    if let Some(run) = slots.get_mut(first as usize..first as usize + n as usize) {
        run.fill(None);
    }
    while slots.last().is_some_and(Option::is_none) {
        slots.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_ids_are_reused_after_release() -> Result<(), LoadError> {
        let meta = |k: u16| (Box::<str>::from("x.dll"), ExportKey::Ordinal(k));
        let mut t = Vec::new();
        let a = alloc_slots(&mut t, &[meta(1), meta(2)])?;
        let b = alloc_slots(&mut t, &[meta(3)])?;
        assert_eq!((a, b), (0, 2));
        free_slots(&mut t, a, 2);
        assert_eq!(alloc_slots(&mut t, &[meta(4)])?, 0, "a freed hole is reused");
        for _ in 0..100 {
            let c = alloc_slots(&mut t, &[meta(5), meta(6), meta(7)])?;
            free_slots(&mut t, c, 3);
        }
        assert_eq!(t.len(), 3, "repeated load and unload never grows the table");
        free_slots(&mut t, 0, 1);
        free_slots(&mut t, b, 1);
        assert!(t.is_empty());
        Ok(())
    }
}
