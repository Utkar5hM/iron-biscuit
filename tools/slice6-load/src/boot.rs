//! The host half of the guest fixture ABI (spec 17 §7): installs the loader with the services registry, boots
//! `guest1` through it, answers its `publish` and `note` callbacks, and checks what the aliasing engine hands the
//! visibility boundary. Shared by `slice6-load` and by the Lane 1 tests of `tools/guests` (`#[path]`), so the
//! harness and the tests cannot disagree about what a boot is.

#![allow(dead_code)]

use biscuit_guests::*;
use biscuit_mem::page::{GuestPage, PAGE_SIZE};
use biscuit_os::task;
use biscuit_os::{BasePolicy, Image, LoadOptions, LoadStats, Process, ProcessOptions, Xmem, XmemConfig, XmemStats, active_xmem, clear_xmem, install_xmem};
use biscuit_svc::SvcConfig;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The guest window: 64 MiB, a multiple of the 4 MiB view and large enough for two aliases of it with room to spare.
pub const WINDOW: u64 = 64 << 20;

/// Services configured with the values `guest1` expects (`EXPECT_*`), saving under `save_root`.
pub fn svc_config(save_root: &Path) -> SvcConfig {
    SvcConfig {
        device_type: EXPECT_DEVICE_TYPE,
        os_version: EXPECT_OS_VERSION,
        hosting_os_version: EXPECT_HOSTING_VERSION,
        family: EXPECT_FAMILY.to_owned(),
        form: EXPECT_FORM.to_owned(),
        runtime_version: EXPECT_RUNTIME_VERSION,
        available_version: EXPECT_AVAILABLE_VERSION,
        user_id: EXPECT_USER_ID,
        local_user_id: EXPECT_LOCAL_ID,
        gamertag: EXPECT_GAMERTAG.to_owned(),
        save_root: save_root.to_path_buf(),
    }
}

/// Installs the loader with the full services registry. Once per host process.
pub fn install(scratch: &Path, trap_log: Option<&Path>, cfg: &SvcConfig) -> Result<&'static Process, String> {
    let registry = biscuit_svc::registry(cfg).map_err(|e| format!("registry: {e:?}"))?;
    let opts = ProcessOptions { scratch: scratch.to_path_buf(), trap_log: trap_log.map(Path::to_path_buf), on_trap: None };
    biscuit_os::loader::install(registry, opts).map_err(|e| format!("install: {e}"))
}

// ---- the callbacks the guest receives ------------------------------------------------------------------------------

#[derive(Default)]
struct Log {
    notes: Vec<(u32, u64, u64)>,
    published: Vec<(u64, u64)>,
    drop_publish: bool,
}

static LOG: Mutex<Log> = Mutex::new(Log { notes: Vec::new(), published: Vec::new(), drop_publish: false });
/// The engine `host_publish` marks pages in; set by [`new_xmem`] (the `Arc` is kept alive by its [`XmemGuard`]).
static XMEM: AtomicPtr<Xmem> = AtomicPtr::new(std::ptr::null_mut());

fn log() -> MutexGuard<'static, Log> {
    LOG.lock().unwrap_or_else(PoisonError::into_inner)
}

unsafe extern "system" fn host_note(key: u32, a: u64, b: u64) {
    log().notes.push((key, a, b));
}

unsafe extern "system" fn host_publish(addr: u64, bytes: u64) -> u32 {
    let drop_it = {
        let mut l = log();
        l.published.push((addr, bytes));
        l.drop_publish
    };
    if drop_it {
        return 0; // the planted fault: accepted, never marked
    }
    let x = XMEM.load(Ordering::Acquire);
    // SAFETY: `XMEM` points into the `Arc<Xmem>` held by the `XmemGuard` that `new_xmem` returned, which nulls `XMEM`
    // before it lets the `Arc` go (after the guest has stopped); `Xmem::publish` takes `&self` and is `Sync`.
    u32::from(x.is_null() || unsafe { &*x }.publish(addr, bytes).is_err())
}

/// Plant: `publish` calls are accepted but never reach the engine (`--plant-drop-publish`).
pub fn set_drop_publish(on: bool) {
    log().drop_publish = on;
}

/// Every `publish` range the guest asked for since the last [`call`], dropped or not.
pub fn published() -> Vec<(u64, u64)> {
    log().published.clone()
}

/// What one entry call returned and reported.
pub struct Run {
    /// The entry's return value: the first failing check (a source line) or 0.
    pub code: u32,
    /// Every `note`, in order.
    pub notes: Vec<(u32, u64, u64)>,
}

impl Run {
    /// The `(a, b)` of the last note with `key`.
    pub fn note(&self, key: u32) -> Option<(u64, u64)> {
        self.notes.iter().rev().find(|n| n.0 == key).map(|n| (n.1, n.2))
    }
}

/// The one table every call passes. It lives for the whole process because the guest keeps the pointer: its TLS
/// process-detach callback reports through it after the last entry call has returned.
fn table() -> *mut HostTable {
    static TABLE: AtomicPtr<HostTable> = AtomicPtr::new(std::ptr::null_mut());
    let t = TABLE.load(Ordering::Acquire);
    if !t.is_null() {
        return t;
    }
    let fresh = Box::into_raw(Box::new(HostTable { size: size_of::<HostTable>() as u32, mode: 0, phase: 0, save_mode: 0, publish: host_publish, note: host_note }));
    match TABLE.compare_exchange(std::ptr::null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => fresh,
        Err(existing) => {
            // SAFETY: `fresh` was never shared; another thread won the race.
            drop(unsafe { Box::from_raw(fresh) });
            existing
        }
    }
}

/// Calls the guest's entry once. The image must have had `process_attach` run; calls are serialized by the caller.
pub fn call(image: &Image, mode: u32, phase: u32, save_mode: u32) -> Run {
    {
        let mut l = log();
        l.notes.clear();
        l.published.clear();
    }
    let t = table();
    // SAFETY: the table is leaked (never freed), and no guest thread reads it while we write: calls are serialized and
    // the guest's engine threads touch only their own atomics.
    unsafe {
        (*t).mode = mode;
        (*t).phase = phase;
        (*t).save_mode = save_mode;
    }
    // SAFETY: the entry of a loaded `guest1` image has exactly the `GuestEntry` signature.
    let code = unsafe {
        let entry: GuestEntry = std::mem::transmute::<usize, GuestEntry>(image.entry());
        entry(t)
    };
    Run { code, notes: std::mem::take(&mut log().notes) }
}

/// FNV-1a over the deterministic notes (keys below [`KEY_ADDRESS_BASE`]): equal for equal boots, whatever the addresses.
pub fn digest(runs: &[&Run]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mut eat = |v: u64| {
        for byte in v.to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    };
    for run in runs {
        eat(u64::from(run.code));
        for &(key, a, b) in run.notes.iter().filter(|n| n.0 < KEY_ADDRESS_BASE) {
            [u64::from(key), a, b].into_iter().for_each(&mut eat);
        }
    }
    h
}

// ---- engine and image lifetime ---------------------------------------------------------------------------------------

/// The installed guest window. Dropping it uninstalls the engine from the `kernelx` shims (also on an early `?`
/// return), so a failed run never leaves the next one `AlreadyInstalled`.
pub struct XmemGuard(Arc<Xmem>);

impl std::ops::Deref for XmemGuard {
    type Target = Xmem;

    fn deref(&self) -> &Xmem {
        &self.0
    }
}

impl Drop for XmemGuard {
    fn drop(&mut self) {
        XMEM.store(std::ptr::null_mut(), Ordering::Release);
        drop(clear_xmem());
    }
}

/// Reserves the guest window (before any Vulkan device exists, spec 17 §5.1) and installs it for the `kernelx` shims.
pub fn new_xmem() -> Result<XmemGuard, String> {
    let x = Arc::new(Xmem::new(XmemConfig { window_bytes: WINDOW, lowest: 0, phys_budget: WINDOW }).map_err(|e| format!("xmem: {e}"))?);
    install_xmem(x.clone()).map_err(|e| format!("install_xmem: {e}"))?;
    XMEM.store(Arc::as_ptr(&x).cast_mut(), Ordering::Release);
    Ok(XmemGuard(x))
}

/// Uninstalls the engine and returns its final record counts.
pub fn drop_xmem(x: XmemGuard) -> XmemStats {
    let engine = x.0.clone();
    drop(x);
    engine.stats()
}

/// Loads `bytes` and runs the TLS process-attach callbacks.
pub fn load(process: &Process, bytes: &[u8], base: BasePolicy) -> Result<Image, String> {
    let image = process.load(bytes, "guest1.exe", &LoadOptions { base }).map_err(|e| format!("load: {e}"))?;
    // SAFETY: the image is our own `guest1` fixture, loaded for this purpose, attached once.
    unsafe { image.process_attach() };
    Ok(image)
}

/// Stops the task engine (no guest callback runs afterwards), detaches and unloads the image.
pub fn retire(image: Image) -> Result<(), String> {
    task::shutdown();
    // SAFETY: the engine threads are joined and the guest started no other thread that outlives its calls.
    unsafe { image.process_detach() };
    // SAFETY: no thread runs or returns into the image any more.
    unsafe { image.unload() }.map_err(|e| format!("unload: {e}"))
}

/// Everything that must be zero after a boot.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Leaks {
    pub views: u64,
    pub placeholders: u64,
    pub sections: u64,
    pub pending_binds: u64,
    pub queues: usize,
    pub asyncs: usize,
    pub users: usize,
    pub providers: usize,
    pub containers_and_updates: usize,
}

/// The live record counts of the engine (when still installed), the task engine and the services.
pub fn leaks(xmem: Option<XmemStats>) -> Leaks {
    let x = xmem.or_else(|| active_xmem().map(|x| x.stats())).unwrap_or_default();
    let (queues, asyncs) = task::live_counts();
    let (users, providers, containers_and_updates) = biscuit_svc::live_counts();
    Leaks { views: x.views, placeholders: x.placeholders, sections: x.sections, pending_binds: x.pending_binds, queues, asyncs, users, providers, containers_and_updates }
}

// ---- what the boundary hands out -----------------------------------------------------------------------------------------

/// Where `guest1` put its aliases (from the notes of phase 0).
#[derive(Clone, Copy, Debug)]
pub struct Views {
    pub a: u64,
    pub b: u64,
    pub sa: u64,
    pub sb: u64,
}

impl Views {
    /// The addresses the guest reported.
    pub fn from_run(run: &Run) -> Option<Self> {
        let (a, b) = run.note(KEY_BIG)?;
        let (sa, sb) = run.note(KEY_SMALL)?;
        Some(Self { a, b, sa, sb })
    }

    /// `(is the small view, page index inside the view)` of guest page `page`, for any of the four aliases.
    pub fn locate(&self, page: u32) -> Option<(bool, u32)> {
        let addr = u64::from(page) * PAGE_SIZE;
        [(self.a, BIG, false), (self.b, BIG, false), (self.sa, SMALL, true), (self.sb, SMALL, true)]
            .into_iter()
            .find(|&(base, len, _)| addr >= base && addr < base + len)
            .map(|(base, _, small)| (small, ((addr - base) / PAGE_SIZE) as u32))
    }
}

/// The page set a list of `(first, pages)` runs of the big view names.
pub fn big_pages(runs: &[(u32, u32)]) -> BTreeSet<(bool, u32)> {
    runs.iter().flat_map(|&(first, n)| (first..first + n).map(|i| (false, i))).collect()
}

/// The word `w` of page `idx` as the guest left it: `mutated` pages hold the phase 1 pattern.
pub fn expected_word(small: bool, idx: u32, w: u64, mutated: bool) -> u64 {
    match (small, mutated) {
        (true, _) => pattern(w, SEED_SMALL),
        (false, false) => pattern(u64::from(idx) * (PAGE / 8) + w, SEED_A),
        (false, true) => pattern(u64::from(idx) * (PAGE / 8) + w, SEED_B),
    }
}

/// Whether big-view page `idx` was rewritten in phase 1 (published or not).
pub fn mutated_in_phase1(idx: u32) -> bool {
    idx == UNPUBLISHED_PAGE || PUBLISH_B.iter().any(|&(first, n)| (first..first + n).contains(&idx))
}

/// The distinct physical pages the uploads of one boundary cover, each checked byte-exact against what the guest wrote.
/// An error names the first violation: a page outside every view, a physical page uploaded twice, or a wrong byte.
pub fn upload_set(views: &Views, uploads: &[biscuit_os::Upload], phase1_done: bool) -> Result<BTreeSet<(bool, u32)>, String> {
    let mut seen = BTreeSet::new();
    for u in uploads {
        for k in 0..u.pages {
            let page = u.page.number() + k;
            let Some(loc) = views.locate(page) else { return Err(format!("upload of page {page:#x} outside every view")) };
            if !seen.insert(loc) {
                return Err(format!("physical page {loc:?} uploaded twice (not deduplicated)"));
            }
            // SAFETY: the boundary that returned `u` is alive in the caller; `src` is readable for `pages` x 64 KiB.
            let bytes = unsafe { std::slice::from_raw_parts(u.src.add(k as usize * PAGE as usize), PAGE as usize) };
            let (small, idx) = loc;
            let mutated = phase1_done && !small && mutated_in_phase1(idx);
            if let Some(w) = bytes.chunks_exact(8).enumerate().find(|(w, c)| u64::from_le_bytes((*c).try_into().unwrap_or([0; 8])) != expected_word(small, idx, *w as u64, mutated)) {
                return Err(format!("page {loc:?} word {} differs from the guest's pattern", w.0));
            }
        }
    }
    Ok(seen)
}

/// One boot: `guest1` loaded once, its services mode and its three aliasing phases run through the engine's boundary
/// without a GPU, then everything retired. The summary a process prints for `--boots`.
#[derive(Debug)]
pub struct Boot {
    pub digest: u64,
    pub stats: LoadStats,
    pub traps: u64,
    pub probes: u64,
    pub leaks: Leaks,
    pub failures: Vec<String>,
}

impl Boot {
    /// Whether the boot passed every check.
    pub fn ok(&self) -> bool {
        self.failures.is_empty() && self.leaks == Leaks::default()
    }
}

/// Runs one full boot in this process (the loader must already be installed).
pub fn boot_once(process: &'static Process, bytes: &[u8], base: BasePolicy) -> Result<Boot, String> {
    let mut failures = Vec::new();
    let mut expect = |ok: bool, what: &str| {
        if !ok {
            failures.push(what.to_owned());
        }
    };
    let xmem = new_xmem()?;
    let image = load(process, bytes, base)?;
    let stats = image.stats();
    let services = call(&image, MODE_SERVICES, 0, SAVE_NORMAL);
    expect(services.code == 0, &format!("services: first failing check guest1 check id {}", services.code));
    let setup = call(&image, MODE_ALIAS, PHASE_SETUP, 0);
    expect(setup.code == 0, &format!("alias setup: first failing check guest1 check id {}", setup.code));
    let views = Views::from_run(&setup);
    expect(views.is_some(), "alias setup reported no addresses");
    let mut runs = vec![&services, &setup];
    let mutate;
    let teardown;
    if let Some(views) = views {
        let drain = |phase1: bool, want: BTreeSet<(bool, u32)>, label: &str, expect: &mut dyn FnMut(bool, &str)| {
            let mut b = xmem.boundary(64);
            let got = upload_set(&views, b.uploads(), phase1);
            expect(got.as_ref().is_ok_and(|g| *g == want), &format!("{label}: uploads {got:?}, wanted {want:?}"));
            let (nb, nu) = (b.binds().len(), b.uploads().len());
            b.ack_binds(nb);
            b.ack_uploads(nu);
        };
        let mut want = big_pages(&PUBLISH_A);
        want.insert((true, 0));
        drain(false, want, "after setup", &mut expect);
        mutate = call(&image, MODE_ALIAS, PHASE_MUTATE, 0);
        expect(mutate.code == 0, &format!("alias mutate: first failing check guest1 check id {}", mutate.code));
        drain(true, big_pages(&PUBLISH_B), "after mutate", &mut expect);
        teardown = call(&image, MODE_ALIAS, PHASE_TEARDOWN, 0);
        expect(teardown.code == 0, &format!("alias teardown: first failing check guest1 check id {}", teardown.code));
        let mut b = xmem.boundary(64);
        let nb = b.binds().len();
        b.ack_binds(nb);
        drop(b);
        runs.extend([&mutate, &teardown]);
    }
    let digest = digest(&runs);
    retire(image)?;
    let engine = drop_xmem(xmem);
    Ok(Boot { digest, stats, traps: process.traps(), probes: process.probes(), leaks: leaks(Some(engine)), failures })
}

/// Percentile `p` (0..=100) of `v` (sorted in place).
pub fn percentile(v: &mut [Duration], p: usize) -> Duration {
    v.sort_unstable();
    v.get((v.len() * p).div_ceil(100).saturating_sub(1)).copied().unwrap_or_default()
}

/// The guest page of `addr` (a window address).
pub fn page_of(addr: u64) -> Option<GuestPage> {
    GuestPage::containing(addr)
}
