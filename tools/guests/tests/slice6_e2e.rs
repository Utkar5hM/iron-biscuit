//! Lane 1 of Slice 6 (spec 17 §7 and §8): `guest1` and `guest1-trap` booted through the loader, the services and the
//! aliasing engine, with no GPU. The loader installs once per process, so the tests that need a pristine process
//! (a trap ends it, a shadowed `PATH`, isolated boots) run a child process: this same test binary re-entered at
//! `child_main` with `BISCUIT_GUEST_CHILD` set. Everything else shares one installed loader (`world`) and takes
//! `SERIAL`, because the engine and the services are process-wide.

// A test fails by panicking: `expect` and `panic!` are how this file reports what went wrong.
#![allow(clippy::expect_used, clippy::panic)]

#[path = "../../slice6-load/src/boot.rs"]
mod boot;

use biscuit_guests::*;
use biscuit_mem::page::PAGE_SIZE;
use biscuit_os::{BasePolicy, LoadError, MapReq, Phys, Process, TRAP_EXIT, Xmem, XmemConfig, XmemError};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

const GUEST1: &str = GUEST1_EXE;
const GUEST_TRAP: &str = GUEST1_TRAP_EXE;
const CHILD_ENV: &str = "BISCUIT_GUEST_CHILD";
const IMAGE_BASE: u64 = 0x1_4000_0000;

fn bytes_of(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// A directory that is removed when dropped (also after a failed assertion).
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("biscuit-slice6-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---- the one in-process world ------------------------------------------------------------------------------------

struct World {
    process: &'static Process,
    scratch: PathBuf,
    saves: PathBuf,
}

static SERIAL: Mutex<()> = Mutex::new(());

fn world() -> &'static World {
    static WORLD: OnceLock<World> = OnceLock::new();
    WORLD.get_or_init(|| {
        let root = std::env::temp_dir().join(format!("biscuit-slice6-{}-inproc", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (scratch, saves) = (root.join("scratch"), root.join("saves"));
        let process = boot::install(&scratch, None, &boot::svc_config(&saves)).expect("install the loader once");
        World { process, scratch, saves }
    })
}

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn scratch_files(w: &World) -> usize {
    std::fs::read_dir(&w.scratch).map_or(0, Iterator::count)
}

/// Whether `RtlLookupFunctionEntry` finds an unwind entry for `addr` in this process.
fn has_unwind_entry(addr: u64) -> bool {
    let mut base = 0u64;
    // SAFETY: a pure lookup in the process's function tables; `base` is a local out parameter.
    !unsafe { windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry(addr, &mut base, std::ptr::null_mut()) }.is_null()
}

// ---- 1. services boot, TLS, SEH, tasks, system, user, save, reboot persistence ------------------------------------

#[test]
fn guest1_services_boot_and_save_persistence() {
    let _g = serial();
    let w = world();
    let guest = bytes_of(GUEST1);
    let probes = w.process.probes();
    let container = w.saves.join("CFG-0001").join(EXPECT_USER_ID.to_string()).join("slot1");
    let mut code_addr = 0;
    // Boot 1 commits the blobs and leaves them on disk; boot 2 (a fresh image) reads them and deletes them; boot 3
    // runs the whole write, read, delete cycle.
    for (boot_no, save_mode) in [SAVE_WRITE_ONLY, SAVE_READ_ONLY, SAVE_NORMAL].into_iter().enumerate() {
        let image = boot::load(w.process, &guest, BasePolicy::ForceRelocate).expect("load guest1");
        assert_ne!(image.base(), IMAGE_BASE, "ForceRelocate must move the image");
        let stats = image.stats();
        assert!(stats.relocs > 0, "the image was relocated: {stats:?}");
        assert_eq!(stats.trampolines, 0, "every import of guest1 is covered: {stats:?}");
        let run = boot::call(&image, MODE_SERVICES, 0, save_mode);
        assert_eq!(run.code, 0, "boot {boot_no}: first failing check: guest1 id {} (module base + source line)", run.code);
        assert_eq!(run.note(KEY_TLS_PRIMARY), Some((1, 1)), "process attach once, template intact");
        assert_eq!(run.note(KEY_TLS_WORKER), Some((1, 1)), "worker thread attach and detach callbacks");
        assert_eq!(run.note(KEY_SEH), Some((1, 0xE047_5331)), "one exception caught in the .pdata frame handler");
        assert_eq!(run.note(KEY_IMAGE_BASE), Some((image.base(), 0)), "the TLS callback saw the relocated base");
        code_addr = run.note(KEY_CODE_ADDR).expect("code address note").0;
        assert!(has_unwind_entry(code_addr), "RtlLookupFunctionEntry finds guest code while loaded");
        assert_eq!(container.is_dir(), save_mode == SAVE_WRITE_ONLY, "container on disk after boot {boot_no}");
        boot::retire(image).expect("retire");
        assert!(!has_unwind_entry(code_addr), "RtlLookupFunctionEntry is NULL for guest code after unload");
        assert_eq!(boot::leaks(None), boot::Leaks::default(), "boot {boot_no} leaked");
        assert_eq!(scratch_files(w), 0, "TLS donor left behind");
        assert_eq!(w.process.traps(), 0);
    }
    assert!(!has_unwind_entry(code_addr));
    assert_eq!(w.process.probes(), probes, "a clean services boot makes no dynamic-lookup miss");
    let _ = std::fs::remove_dir_all(&w.saves);
}

/// `MODE_PROBE`, the planted dynamic miss: one `GetProcAddress` of a missing `xgameruntime.dll` export returns NULL
/// with `ERROR_PROC_NOT_FOUND` and counts exactly one probe (and no trap).
#[test]
fn guest1_probe_mode_counts_exactly_one_probe() {
    let _g = serial();
    let w = world();
    let (probes, traps) = (w.process.probes(), w.process.traps());
    let image = boot::load(w.process, &bytes_of(GUEST1), BasePolicy::ForceRelocate).expect("load guest1");
    let run = boot::call(&image, MODE_PROBE, 0, 0);
    assert_eq!(run.code, 0, "probe mode: first failing check guest1 check id {}", run.code);
    assert_eq!(w.process.probes(), probes + 1, "exactly the one planted miss");
    assert_eq!(w.process.traps(), traps);
    boot::retire(image).expect("retire");
}

// ---- 2. aliasing, boundary, publish ------------------------------------------------------------------------------

#[test]
fn guest1_aliasing_publish_and_take_dirty() {
    let _g = serial();
    let w = world();
    let guest = bytes_of(GUEST1);
    let xmem = boot::new_xmem().expect("window");
    let image = boot::load(w.process, &guest, BasePolicy::ForceRelocate).expect("load guest1");

    let setup = boot::call(&image, MODE_ALIAS, PHASE_SETUP, 0);
    assert_eq!(setup.code, 0, "alias setup: first failing check guest1 check id {}", setup.code);
    let views = boot::Views::from_run(&setup).expect("addresses");
    assert_eq!(views.a % BIG, 0, "alias A honours the 4 MiB alignment requirement");
    assert_ne!((views.a, views.sa), (views.b, views.sb));
    let s = xmem.stats();
    assert_eq!((s.views, s.placeholders, s.sections), (4, 0, 3), "A, B, a and b over three allocations: {s:?}");
    for page in 0..64u32 {
        let (pa, pb) = (boot::page_of(views.a).expect("page").number() + page, boot::page_of(views.b).expect("page").number() + page);
        let aliased = |n: u32| xmem.bitmap().is_aliased(biscuit_mem::page::GuestPage::new(n).expect("page"));
        assert!(aliased(pa) && aliased(pb), "page {page} of A and B is ALIASED");
    }
    // Only the published pages come out of take_dirty (and the small view's page once), each byte-exact.
    assert_eq!(boot::published().len(), PUBLISH_A.len() + 1);
    {
        let mut b = xmem.boundary(64);
        let mut want = boot::big_pages(&PUBLISH_A);
        want.insert((true, 0));
        assert_eq!(boot::upload_set(&views, b.uploads(), false), Ok(want));
        let ops: usize = b.binds().iter().map(Vec::len).sum();
        assert!(ops >= 2 * 64 + 2, "binds for every mapped page: {ops}");
        let (nb, nu) = (b.binds().len(), b.uploads().len());
        b.ack_binds(nb);
        b.ack_uploads(nu);
    }
    {
        let b = xmem.boundary(64);
        assert!(b.uploads().is_empty(), "an acknowledged upload does not come back");
    }

    let mutate = boot::call(&image, MODE_ALIAS, PHASE_MUTATE, 0);
    assert_eq!(mutate.code, 0, "alias mutate: first failing check guest1 check id {}", mutate.code);
    {
        let b = xmem.boundary(64);
        assert_eq!(boot::upload_set(&views, b.uploads(), true), Ok(boot::big_pages(&PUBLISH_B)), "page 50 was written and never published");
        // A boundary dropped without acknowledging keeps its uploads: they come back.
        let n = b.uploads().len();
        assert!(n > 0);
        drop(b);
        let mut again = xmem.boundary(64);
        assert_eq!(again.uploads().len(), n, "un-acked uploads are marked again");
        again.ack_uploads(n);
        let nb = again.binds().len();
        again.ack_binds(nb);
    }

    let teardown = boot::call(&image, MODE_ALIAS, PHASE_TEARDOWN, 0);
    assert_eq!(teardown.code, 0, "alias teardown: first failing check guest1 check id {}", teardown.code);
    {
        let mut b = xmem.boundary(64);
        let nb = b.binds().len();
        b.ack_binds(nb);
    }
    boot::retire(image).expect("retire");
    let stats = boot::drop_xmem(xmem);
    assert_eq!(boot::leaks(Some(stats)), boot::Leaks::default(), "{stats:?}");
    assert_eq!(stats.committed, 0);
}

#[test]
fn dropped_publish_is_never_uploaded() {
    let _g = serial();
    let w = world();
    let xmem = boot::new_xmem().expect("window");
    let image = boot::load(w.process, &bytes_of(GUEST1), BasePolicy::Preferred).expect("load guest1");
    boot::set_drop_publish(true);
    let setup = boot::call(&image, MODE_ALIAS, PHASE_SETUP, 0);
    boot::set_drop_publish(false);
    assert_eq!(setup.code, 0);
    assert_eq!(boot::published().len(), PUBLISH_A.len() + 1, "the guest did ask");
    {
        let mut b = xmem.boundary(64);
        assert!(b.uploads().is_empty(), "a dropped publish is a page that is not uploaded (the plant)");
        let nb = b.binds().len();
        b.ack_binds(nb);
    }
    let _ = boot::call(&image, MODE_ALIAS, PHASE_TEARDOWN, 0);
    {
        let mut b = xmem.boundary(64);
        let nb = b.binds().len();
        b.ack_binds(nb);
    }
    boot::retire(image).expect("retire");
    assert_eq!(boot::leaks(Some(boot::drop_xmem(xmem))), boot::Leaks::default());
}

// ---- 2b. engine: injected failure rollback, coalesced remap, typed errors, timings -------------------------------

fn engine(window: u64) -> Xmem {
    Xmem::new(XmemConfig { window_bytes: window, lowest: 0, phys_budget: window }).expect("window")
}

#[test]
fn map_batch_rollback_then_one_coalesced_4mib_view() {
    let _g = serial();
    let x = engine(32 << 20);
    let phys = x.alloc_phys(BIG).expect("phys");
    let at = x.reserve(BIG, BIG).expect("placeholder");
    for i in 0..63 {
        x.split(at + i * PAGE_SIZE, PAGE_SIZE).expect("split into 64 placeholders");
    }
    let before = x.stats();
    assert_eq!((before.views, before.placeholders), (0, 64));
    let reqs: Vec<MapReq> = (0..64).map(|i| MapReq { phys, offset: i * PAGE_SIZE, at: at + i * PAGE_SIZE, bytes: PAGE_SIZE }).collect();
    x.fail_map_after(10);
    assert_eq!(x.map_batch(&reqs), Err((10, XmemError::Injected)));
    assert_eq!(x.stats(), before, "a failed batch leaves placeholders, counts and queued binds exactly as before");
    x.map_batch(&reqs).expect("the same batch maps once the fault is gone");
    assert_eq!(x.stats().views, 64);
    for i in 0..64 {
        x.unmap(at + i * PAGE_SIZE).expect("unmap");
    }
    x.coalesce(at, BIG).expect("coalesce the 64 pages");
    x.map(MapReq { phys, offset: 0, at, bytes: BIG }).expect("the whole range maps as one 4 MiB view");
    let s = x.stats();
    assert_eq!((s.views, s.placeholders), (1, 0));
    x.unmap(at).expect("unmap");
    x.release(at).expect("release");
    x.free_phys(phys).expect("free");
    let s = x.stats();
    assert_eq!((s.views, s.placeholders, s.sections, s.committed), (0, 0, 0, 0));
}

#[test]
fn invalid_alias_maps_fail_with_typed_errors_and_leave_placeholders_intact() {
    let _g = serial();
    let x = engine(16 << 20);
    let phys = x.alloc_phys(BIG).expect("phys");
    let at = x.reserve(2 * PAGE_SIZE, 0).expect("placeholder");
    let before = x.stats();
    let req = |offset, at, bytes| MapReq { phys, offset, at, bytes };
    assert_eq!(x.map(req(0, at, PAGE_SIZE)), Err(XmemError::NotPlaceholder), "not exactly one placeholder");
    assert_eq!(x.map(req(0, at + 1, 2 * PAGE_SIZE)), Err(XmemError::Unaligned));
    assert_eq!(x.map(req(0, at, 0)), Err(XmemError::Unaligned));
    assert_eq!(x.map(req(BIG, at, 2 * PAGE_SIZE)), Err(XmemError::PhysRange));
    assert_eq!(x.map(MapReq { phys: Phys::from_id(999), offset: 0, at, bytes: 2 * PAGE_SIZE }), Err(XmemError::BadPhys));
    assert_eq!(x.map(req(0, 0x10_0000_0000, 2 * PAGE_SIZE)), Err(XmemError::OutOfWindow));
    assert_eq!(x.unmap(at), Err(XmemError::NotView));
    assert_eq!(x.stats(), before, "placeholders, views and queued binds are intact");
    x.map(req(0, at, 2 * PAGE_SIZE)).expect("the placeholder still maps");
    x.unmap(at).expect("unmap");
    x.release(at).expect("release");
    x.free_phys(phys).expect("free");
}

#[test]
fn coalesced_map_unmap_of_1_to_64_pages_is_under_a_millisecond_p99() {
    let _g = serial();
    let x = engine(32 << 20);
    let phys = x.alloc_phys(BIG).expect("phys");
    let (mut maps, mut unmaps) = (Vec::new(), Vec::new());
    for _ in 0..8 {
        for n in 1..=64u64 {
            let at = x.reserve(n * PAGE_SIZE, 0).expect("placeholder");
            let t = std::time::Instant::now();
            x.map(MapReq { phys, offset: 0, at, bytes: n * PAGE_SIZE }).expect("map");
            maps.push(t.elapsed());
            let t = std::time::Instant::now();
            x.unmap(at).expect("unmap");
            unmaps.push(t.elapsed());
            x.release(at).expect("release");
        }
    }
    let (map99, unmap99) = (boot::percentile(&mut maps, 99), boot::percentile(&mut unmaps, 99));
    eprintln!("window map p99 {map99:?}, unmap p99 {unmap99:?} over {} samples each", maps.len());
    assert!(map99 < Duration::from_millis(1), "map p99 {map99:?}");
    assert!(unmap99 < Duration::from_millis(1), "unmap p99 {unmap99:?}");
    x.free_phys(phys).expect("free");
}

#[test]
fn guest1_loads_in_under_10_ms() {
    let _g = serial();
    let w = world();
    let guest = bytes_of(GUEST1);
    let (mut load, mut tls) = (Vec::new(), Vec::new());
    for _ in 0..30 {
        let image = w.process.load(&guest, "guest1.exe", &biscuit_os::LoadOptions { base: BasePolicy::ForceRelocate }).expect("load");
        let s = image.stats();
        load.push(s.load_time());
        tls.push(s.tls);
        // SAFETY: nothing ran in the image, nothing refers to it.
        unsafe { image.unload() }.expect("unload");
    }
    let (p50, p99, tls99) = (boot::percentile(&mut load, 50), boot::percentile(&mut load, 99), boot::percentile(&mut tls, 99));
    eprintln!("guest1 load p50 {p50:?} p99 {p99:?}; TLS donor p99 {tls99:?}");
    assert!(p99 < Duration::from_millis(10), "load p99 {p99:?}");
    assert_eq!(scratch_files(w), 0);
}

// ---- 5. planted PE mutations -------------------------------------------------------------------------------------

fn u16_at(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize
}

/// File offset of data directory `i`'s `(rva, size)` header entry, and of the directory's first byte.
fn dir_at(b: &[u8], i: usize) -> (usize, usize) {
    let nt = u32_at(b, 0x3C);
    let (sections, opt) = (u16_at(b, nt + 6), u16_at(b, nt + 20));
    let entry = nt + 24 + 112 + i * 8;
    let rva = u32_at(b, entry);
    let table = nt + 24 + opt;
    let file = (0..sections).map(|k| table + k * 40).find_map(|s| {
        let (va, raw, ptr) = (u32_at(b, s + 12), u32_at(b, s + 16), u32_at(b, s + 20));
        (rva >= va && rva < va + raw).then(|| rva - va + ptr)
    });
    (entry, file.expect("directory in a section"))
}

/// File offset of the first `IMAGE_REL_BASED_DIR64` entry of the relocation directory.
fn first_dir64_entry(b: &[u8]) -> usize {
    let start = dir_at(b, 5).1;
    let block = u32_at(b, start + 4);
    (start + 8..start + block).step_by(2).find(|&e| u16_at(b, e) >> 12 == 10).expect("a DIR64 entry")
}

#[test]
fn planted_pe_mutations_fail_closed_with_typed_errors_and_no_leaks() {
    let _g = serial();
    let w = world();
    let clean = bytes_of(GUEST1);
    let nt = u32_at(&clean, 0x3C);
    let force = LoadOptions { base: BasePolicy::ForceRelocate };

    let mut unsupported = clean.clone();
    let entry = first_dir64_entry(&unsupported);
    let (word, offset) = (u16_at(&unsupported, entry), u16_at(&unsupported, entry) & 0xFFF);
    assert_eq!(word >> 12, 10);
    unsupported[entry..entry + 2].copy_from_slice(&((3u16 << 12) | offset as u16).to_le_bytes());
    assert!(matches!(w.process.load(&unsupported, "guest1.exe", &force), Err(LoadError::UnsupportedReloc { ty: 3, .. })));

    let mut machine = clean.clone();
    machine[nt + 4..nt + 6].copy_from_slice(&0x014Cu16.to_le_bytes());
    assert!(matches!(w.process.load(&machine, "guest1.exe", &force), Err(LoadError::BadMachine(0x014C))));

    let mut stripped = clean.clone();
    let chars = u16_at(&stripped, nt + 22) | 1; // IMAGE_FILE_RELOCS_STRIPPED
    stripped[nt + 22..nt + 24].copy_from_slice(&(chars as u16).to_le_bytes());
    assert!(matches!(w.process.load(&stripped, "guest1.exe", &force), Err(LoadError::NotRelocatable)));

    // A present but empty relocation directory cannot move the image either.
    let mut empty_reloc = clean.clone();
    let reloc_size = dir_at(&empty_reloc, 5).0 + 4;
    empty_reloc[reloc_size..reloc_size + 4].copy_from_slice(&0u32.to_le_bytes());
    assert!(matches!(w.process.load(&empty_reloc, "guest1.exe", &force), Err(LoadError::NotRelocatable)));

    // `.pdata` entry 0 whose `UNWIND_INFO` is not DWORD-aligned never reaches `RtlAddFunctionTable`.
    let mut pdata = clean.clone();
    let unwind = dir_at(&pdata, 3).1 + 8;
    let moved = u32_at(&pdata, unwind) as u32 + 2;
    pdata[unwind..unwind + 4].copy_from_slice(&moved.to_le_bytes());
    assert!(matches!(w.process.load(&pdata, "guest1.exe", &force), Err(LoadError::BadPdata(0))));

    assert!(matches!(w.process.load(&clean[..clean.len() / 2], "guest1.exe", &force), Err(LoadError::Truncated(_) | LoadError::BadSection(_) | LoadError::BadHeader(_))));

    assert_eq!(scratch_files(w), 0, "a failed load leaves no donor behind");
    let image = w.process.load(&clean, "guest1.exe", &force).expect("the clean twin still loads");
    // SAFETY: nothing ran in the image.
    unsafe { image.unload() }.expect("unload");
    assert_eq!(scratch_files(w), 0);
    assert_eq!(w.process.traps(), 0);
}

use biscuit_os::LoadOptions;

// ---- 6. biscuit-inspect --------------------------------------------------------------------------------------------

fn inspect(path: &str, deny_trap: bool) -> Output {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    let exe = EXE.get_or_init(|| {
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let out = Command::new(cargo)
            .args(["build", "--quiet", "--message-format=json", "-p", "biscuit-svc", "--bin", "biscuit-inspect"])
            .output()
            .expect("cargo");
        assert!(out.status.success(), "building biscuit-inspect: {}", String::from_utf8_lossy(&out.stderr));
        // Where Cargo put the bin, from its own artifact message (the build-dir layout varies between Cargo versions).
        let json = String::from_utf8_lossy(&out.stdout);
        let mut exe = json.lines().filter_map(|l| l.split_once("\"executable\":\"").and_then(|(_, rest)| rest.split_once('"'))).map(|(p, _)| p.replace("\\\\", "\\"));
        PathBuf::from(exe.rfind(|p| p.ends_with("biscuit-inspect.exe")).expect("biscuit-inspect artifact"))
    });
    let mut cmd = Command::new(exe);
    cmd.arg(path);
    if deny_trap {
        cmd.arg("--deny-trap");
    }
    cmd.output().expect("run biscuit-inspect")
}

#[test]
fn biscuit_inspect_deny_trap_passes_guest1_and_fails_guest1_trap() {
    let clean = inspect(GUEST1, true);
    let text = String::from_utf8_lossy(&clean.stdout);
    assert_eq!(clean.status.code(), Some(0), "{text}");
    assert!(text.contains("trap=0"), "{text}");
    assert!(!text.contains(",trap\n"), "{text}");
    let planted = inspect(GUEST_TRAP, true);
    let text = String::from_utf8_lossy(&planted.stdout);
    assert_eq!(planted.status.code(), Some(1), "{text}");
    assert!(text.contains("xgameruntime.dll,static,XSystemGetConsoleId,trap"), "{text}");
    assert_eq!(inspect(GUEST_TRAP, false).status.code(), Some(0), "without --deny-trap the audit only reports");
}

// ---- 3, 4 and isolated boots: child processes ------------------------------------------------------------------------

fn child(mode: &str, guest: &str, work: &Path) -> Command {
    let mut cmd = Command::new(std::env::current_exe().expect("current exe"));
    cmd.args(["--exact", "child_main", "--nocapture", "--test-threads=1"]).env(CHILD_ENV, mode).env("BISCUIT_GUEST_BIN", guest).env("BISCUIT_WORK", work);
    cmd
}

/// The re-entry point of the child processes; a no-op in a normal test run.
#[test]
fn child_main() {
    let Ok(mode) = std::env::var(CHILD_ENV) else { return };
    let guest = bytes_of(&std::env::var("BISCUIT_GUEST_BIN").expect("guest path"));
    let work = PathBuf::from(std::env::var("BISCUIT_WORK").expect("work dir"));
    let log = work.join("trap.log");
    let process = boot::install(&work.join("scratch"), Some(&log), &boot::svc_config(&work.join("saves"))).expect("install");
    let code = match mode.as_str() {
        "trap" => {
            let image = boot::load(process, &guest, BasePolicy::ForceRelocate).expect("load guest1-trap");
            let run = boot::call(&image, MODE_SERVICES, 0, 0);
            println!("guest1-trap returned {:#x} (the trampoline did not end the process)", run.code);
            2
        }
        "shadow" => shadow(process, &guest),
        _ => match boot::boot_once(process, &guest, BasePolicy::ForceRelocate) {
            Ok(b) => {
                println!("boot-result digest={:016x} ok={} traps={} probes={} load_us={} {:?}", b.digest, b.ok(), b.traps, b.probes, b.stats.load_time().as_micros(), b.failures);
                i32::from(!b.ok())
            }
            Err(e) => {
                println!("boot-error {e}");
                3
            }
        },
    };
    std::process::exit(code);
}

/// The child of the shadowing test: boots `guest1` with `PATH` and the working directory both starting at a directory
/// that holds real DLLs named like our shim modules.
fn shadow(process: &'static Process, guest: &[u8]) -> i32 {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    let b = boot::boot_once(process, guest, BasePolicy::ForceRelocate).expect("boot");
    let loaded = |name: &str| {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated wide string; `GetModuleHandleW` only looks, it never loads.
        (unsafe { GetModuleHandleW(wide.as_ptr()) }) as usize != 0
    };
    let any = ["xgameruntime.dll", "gameinput.dll", "xaudio2_9.dll"].into_iter().any(loaded);
    println!("shadow-result ok={} traps={} any_dummy_loaded={any} failures={:?}", b.ok(), b.traps, b.failures);
    i32::from(!(b.ok() && b.traps == 0 && !any))
}

fn run(cmd: &mut Command) -> Output {
    cmd.output().expect("spawn child")
}

#[test]
fn planted_unimplemented_import_ends_with_trap_exit_and_one_exact_log_line() {
    let work = Dir::new("trap");
    let out = run(&mut child("trap", GUEST_TRAP, &work.0));
    assert_eq!(out.status.code().map(|c| c as u32), Some(TRAP_EXIT), "stdout: {}", String::from_utf8_lossy(&out.stdout));
    let [a, b, c, d] = TRAP_ARGS;
    let want = format!("xgameruntime.dll!{TRAP_EXPORT} rcx={a:016x} rdx={b:016x} r8={c:016x} r9={d:016x}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let line = stderr.lines().find(|l| l.starts_with("biscuit-trap ")).unwrap_or_else(|| panic!("no trap line in: {stderr}"));
    assert!(line.starts_with("biscuit-trap n=1 ") && line.contains(&want), "{line}");
    let logged = std::fs::read_to_string(work.0.join("trap.log")).expect("trap log");
    assert_eq!(logged.trim_end(), line, "the log file holds the same one line");
    assert!(!stderr.contains("returned"), "the process must not resume after a trap");
}

#[test]
fn a_same_name_dll_first_on_path_is_never_bound() {
    let work = Dir::new("shadow");
    let shadow_dir = work.0.join("first-on-path");
    std::fs::create_dir_all(&shadow_dir).expect("dir");
    // Real, loadable DLLs under our shim modules' names: if the loader ever fell back to the Windows search path, one of
    // them would load and show up in the module list.
    let system = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from).join("System32");
    for name in ["xgameruntime.dll", "gameinput.dll", "xaudio2_9.dll"] {
        std::fs::copy(system.join("version.dll"), shadow_dir.join(name)).expect("copy a system DLL under a shim name");
    }
    let path = std::env::join_paths(std::iter::once(shadow_dir.clone()).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()))).expect("PATH");
    let out = run(child("shadow", GUEST1, &work.0).env("PATH", path).current_dir(&shadow_dir));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout: {stdout}\nstderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("shadow-result ok=true traps=0 any_dummy_loaded=false"), "{stdout}");
}

#[test]
fn isolated_boots_in_separate_processes_are_identical() {
    let mut digests = Vec::new();
    for i in 0..5 {
        let work = Dir::new(&format!("boot{i}"));
        let out = run(&mut child("boot", GUEST1, &work.0));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "boot {i}: {stdout}\n{}", String::from_utf8_lossy(&out.stderr));
        let line = stdout.find("boot-result ").map(|at| stdout[at..].lines().next().unwrap_or_default()).unwrap_or_else(|| panic!("no result: {stdout}"));
        assert!(line.contains("ok=true traps=0 probes=0 "), "{line}");
        digests.push(line.split_whitespace().nth(1).expect("digest").to_owned());
    }
    assert!(digests.windows(2).all(|w| w[0] == w[1]), "{digests:?}");
}
