//! Slice 8 gate harness (Stage 8C, spec 21 §8): the source-built `guest3` booted through the loader against
//! `biscuit_storage.dll` and `biscuit_d3d12.dll` on a live device, its files served by the `biscuit-os` asset mount.
//! Every asset is generated at run time into a temporary directory outside the tree; the plaintext is made first and
//! every byte the guest hands back (memory, buffers, texels sampled live on DIRECT) is compared with it.
//!
//! Every device runs in its own child process, one at a time, the discrete GPU first. A planted run exits 1 with
//! `PLANT DETECTED`; its clean twin is the same command without `--plant`. The entropy hook is a generic, project
//! framed table decoder over synthetic tables: it is not compatible with any proprietary texture codec.
//!
//! Every clean run reports the record times of guest3's draw lists: a recording thread draws the streamed 2D
//! textures (sampled in the vertex stage, texture table and root CBV changed before every draw; `--draws` per list,
//! 3 by default for Gate 7 continuity). `--gate-r1` gates spec 21 R1 (R1a): 1,000 draws per list, layers off, every
//! sample present and every draw list of 1,000 draws, record p50 at most 250 ns per draw. Copy and dispatch lists are
//! reported separately and not gated.

mod assets;
mod cli;
mod entropy;
mod host;
mod parent;
#[path = "../../slice7-load/src/profile.rs"]
mod profile;
mod verify;

use biscuit_d3d12::InstallError;
use biscuit_d3d12::rt::Config;
use biscuit_gpu::heap::root::RootBackend;
use biscuit_gpu::{Candidate, Choice, Device};
use biscuit_guests::GUEST3_EXE;
use biscuit_guests::slice8::*;
use biscuit_os::mount::{Mount, MountError, PathRole, clear_mount, install_mount, outside_source_tree, paths_refused};
use biscuit_os::{BasePolicy, LoadOptions, ProcessOptions, Xmem, XmemConfig, clear_xmem, install_xmem};
use cli::{Args, Cli, Plant};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

/// Harness result type.
pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Set in a child process that runs one device.
pub const CHILD: &str = "BISCUIT_SLICE8_CHILD";
/// The guest window.
const WINDOW_BYTES: u64 = 256 << 20;

/// Outcome of one run, by exit code.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Outcome {
    /// Clean pass.
    Pass,
    /// A planted fault was detected.
    Detected,
    /// A failure.
    Fail,
    /// A planted fault went unnoticed (or never ran).
    NotDetected,
}

impl Outcome {
    fn code(self) -> u8 {
        match self {
            Self::Pass => 0,
            Self::Detected | Self::Fail => 1,
            Self::NotDetected => 3,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Detected => "PLANT DETECTED",
            Self::Fail => "FAIL",
            Self::NotDetected => "PLANT NOT DETECTED",
        }
    }
}

/// Spec 21 R1: the most a recorded list may cost per draw at p50 in a layers-off run (as `slice7-load`).
const RECORD_P50_MAX_NS: f64 = 250.0;

fn percentile(v: &mut [f64], p: usize) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    v.get((v.len() * p).div_ceil(100).saturating_sub(1)).copied().unwrap_or(0.0)
}

/// Reports guest3's record times by list kind (spec 20 §6 metric: QPC ticks of a list's span over its commands) and,
/// when `gate` (`--gate-r1`), returns what fails spec 21 R1a: dropped samples, no draw list, a draw list of other than
/// [`cli::GATE_DRAWS`] draws (the gate workload did not run), or a draw-list p50 above the limit.
/// Copy and dispatch lists are reported only: R1 is a cost per draw.
fn record_gate(log: &host::Log, gate: bool) -> Option<String> {
    let ns = |ticks: u64| ticks as f64 * 1.0e9 / log.qpf.max(1) as f64;
    // A list without commands (the clear, the final empty submission) has no per-command cost.
    let per = |kind: u64| -> Vec<f64> { log.records.iter().filter(|r| r.2 == kind && r.1 > 0).map(|&(t, n, _)| ns(t) / n as f64).collect() };
    let empty = log.records.iter().filter(|r| r.1 == 0).count();
    for (name, kind) in [("copy", REC_COPY), ("dispatch", REC_DISPATCH)] {
        let mut v = per(kind);
        println!("telemetry (report only): record ns per command of {name} lists p50 {:.0} p99 {:.0} over {} lists", percentile(&mut v, 50), percentile(&mut v, 99), v.len());
    }
    let mut per_draw = per(REC_DRAW);
    let draws = log.records.iter().find(|r| r.2 == REC_DRAW && r.1 > 0).map_or(0, |r| r.1);
    let within = per_draw.iter().filter(|&&v| v <= RECORD_P50_MAX_NS).count();
    let (p50, p99) = (percentile(&mut per_draw, 50), percentile(&mut per_draw, 99));
    println!(
        "telemetry: record ns/draw p50 {p50:.0} p99 {p99:.0} over {} draw lists of {draws} draws ({empty} lists without commands left out; clock tick {:.0} ns); {:.1}% within {RECORD_P50_MAX_NS:.0}",
        per_draw.len(),
        ns(1),
        100.0 * within as f64 / per_draw.len().max(1) as f64
    );
    let unknown = log.records.iter().filter(|r| r.2 > REC_DRAW).count();
    let complete = log.qpf > 0 && log.lists == Some(log.records.len() as u64) && unknown == 0 && !per_draw.is_empty();
    if !gate {
        println!("gate R1: not evaluated (lists of {draws} draws, report only; the gate run is --gate-r1)");
        return None;
    }
    if !complete {
        return Some(format!(
            "dropped telemetry samples: {} list records of {:?} lists, {} draw lists, {unknown} of an unknown kind, QPC frequency {}",
            log.records.len(),
            log.lists,
            per_draw.len(),
            log.qpf
        ));
    }
    let other = log.records.iter().filter(|r| r.2 == REC_DRAW && r.1 > 0 && r.1 != u64::from(cli::GATE_DRAWS)).count();
    if other > 0 {
        return Some(format!("the R1 gate workload did not run: {other} draw lists of other than {} draws", cli::GATE_DRAWS));
    }
    println!("gate R1: record p50 {p50:.0} ns/draw (limit {RECORD_P50_MAX_NS:.0}) over {} draw lists of {draws} draws", per_draw.len());
    (p50 > RECORD_P50_MAX_NS).then(|| format!("record p50 {p50:.0} ns/draw is above the {RECORD_P50_MAX_NS:.0} ns/draw of spec 21 R1"))
}

/// Every device the selection names, the discrete GPU first.
fn select(sel: &str) -> Res<Vec<Candidate>> {
    let mut all: Vec<(usize, Candidate)> = biscuit_gpu::list()?.into_iter().enumerate().collect();
    all.sort_by_key(|(_, c)| !c.discrete);
    let words: &[&str] = match sel {
        "rtx" | "nvidia" => &["nvidia", "rtx", "geforce"],
        "amd" => &["amd", "radeon"],
        _ => &[],
    };
    all.retain(|(i, c)| {
        if sel.len() == 32 && sel.bytes().all(|b| b.is_ascii_hexdigit()) {
            return device_uuid(c) == sel;
        }
        let name = c.name.to_ascii_lowercase();
        match sel.parse::<usize>() {
            Ok(at) => at == *i,
            Err(_) if !words.is_empty() => words.iter().any(|w| name.contains(w)),
            Err(_) => name.contains(sel),
        }
    });
    if all.is_empty() {
        return Err(format!("no device matches `{sel}`").into());
    }
    Ok(all.into_iter().map(|(_, c)| c).collect())
}

fn device_uuid(c: &Candidate) -> String {
    c.uuid.iter().map(|b| format!("{b:02x}")).collect()
}

/// The guest window, uninstalled from the `kernelx` shims on drop.
struct Engine(Arc<Xmem>);

impl Engine {
    /// Reserved before any Vulkan device exists (spec 17 §5.1).
    fn new() -> Res<Self> {
        let x = Arc::new(Xmem::new(XmemConfig { window_bytes: WINDOW_BYTES, lowest: 0, phys_budget: WINDOW_BYTES })?);
        install_xmem(x.clone())?;
        Ok(Self(x))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        drop(clear_xmem());
    }
}

fn config(dev: &Device, caches: &Path) -> Config {
    let heap = dev.binding.heap;
    let (mut resource, mut sampler) = (0, 0);
    if let Some(c) = heap {
        resource = (c.min_resource_reserved + (1 << 20)).min(c.max_resource_heap);
        sampler = (c.min_sampler_reserved_embedded.max(c.min_sampler_reserved) + (64 << 10)).min(c.max_sampler_heap);
    }
    let backend = if heap.is_some() { RootBackend::Heap } else { RootBackend::Push };
    Config { backend, l1_dir: caches.to_path_buf(), l2_dir: Some(caches.to_path_buf()), workers: 2, resource_heap_bytes: resource, sampler_heap_bytes: sampler, present: None, max_images: 64 }
}

/// `--plant source-tree-path`: the asset root, the overlay root and the pipeline cache directory inside this
/// repository. All three must be refused before anything is created.
fn source_tree(c: &Candidate, work: &Path) -> Res<Outcome> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).ok_or("no repository root")?;
    let inside = repo.join("target").join(format!("slice8-plant-{}", std::process::id()));
    if inside.exists() {
        return Err(format!("{} already exists", inside.display()).into());
    }
    let (assets, overlay) = (work.join("assets"), work.join("overlay"));
    std::fs::create_dir_all(&assets)?;
    let engine = Engine::new()?;
    let before = paths_refused();
    let refused = |e: Option<MountError>, want: PathRole| {
        let hit = matches!(&e, Some(MountError::InSourceTree { role }) if *role == want);
        println!("  {want:?} root inside the source tree: {}", e.map_or("ACCEPTED".to_owned(), |e| format!("refused ({e})")));
        u32::from(hit)
    };
    let mut hits = refused(Mount::new(inside.join("assets"), &overlay).err(), PathRole::Assets);
    hits += refused(Mount::new(&assets, inside.join("overlay")).err(), PathRole::Overlay);
    let dev = Device::new(Choice::Uuid(c.uuid))?;
    let cfg = config(&dev, &inside.join("cache"));
    let cache = match biscuit_d3d12::install(dev, engine.0.clone(), cfg) {
        Err(InstallError::Refused(e)) => Some(e),
        Err(other) => return Err(format!("install: {other:?}").into()),
        Ok(()) => {
            let _ = biscuit_d3d12::uninstall();
            None
        }
    };
    hits += refused(cache, PathRole::Cache);
    let counted = paths_refused() - before;
    let created = inside.exists() || overlay.exists();
    println!("scenario faults/source-tree-path: InSourceTree errors {hits}, paths_refused +{counted}, created on disk {}", u32::from(created));
    let verdict = if hits == 3 && counted == 3 && !created {
        (Outcome::Detected, "PLANT DETECTED")
    } else if hits == 0 {
        (Outcome::NotDetected, "PLANT NOT EXERCISED")
    } else {
        (Outcome::NotDetected, "PLANT NOT DETECTED")
    };
    println!("plant-source-tree-path: {}", verdict.1);
    Ok(verdict.0)
}

/// Files under `dir` that some handle still holds open (an exclusive open fails).
fn held_files(dir: &Path) -> Res<u32> {
    use std::os::windows::fs::OpenOptionsExt;
    let mut held = 0;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        held += u32::from(std::fs::OpenOptions::new().read(true).share_mode(0).open(&path).is_err());
    }
    Ok(held)
}

fn run_device(args: &Args, c: &Candidate, work: &Path) -> Res<Outcome> {
    let corrupt = args.plant == Some(Plant::CorruptStream);
    let (asset_root, overlay_root) = (work.join("assets"), work.join("overlay"));
    let assets = assets::generate(&asset_root, corrupt)?;
    let mut registry = biscuit_svc::registry(&biscuit_svc::SvcConfig::default()).map_err(|e| format!("registry: {e:?}"))?;
    biscuit_d3d12::register(&mut registry).map_err(|e| format!("register: {e:?}"))?;
    let engine = Engine::new()?;
    let xmem = engine.0.clone();
    let dev = Device::new(Choice::Uuid(c.uuid))?;
    let cfg = config(&dev, &work.join("cache"));
    println!(
        "device: {} ({}); backend {:?}; queue families DIRECT {} lane T {} lane C {}",
        dev.name,
        dev.driver,
        cfg.backend,
        dev.family,
        biscuit_gpu::Lane::Transfer.family(&dev),
        biscuit_gpu::Lane::Compute.family(&dev)
    );
    biscuit_d3d12::install(dev, xmem.clone(), cfg).map_err(|e| format!("install: {e:?}"))?;
    let sink = biscuit_d3d12::stream_sink().ok_or("no storage lanes")?;
    let mount = Arc::new(Mount::new(&asset_root, &overlay_root)?);
    install_mount(mount.clone())?;
    biscuit_storage::register(&mut registry, sink, mount).map_err(|e| format!("storage: {e:?}"))?;
    for t in &assets.tables {
        let id = biscuit_storage::set_table(t.slot, t.log, &t.entries).map_err(|e| format!("set_table: {e:?}"))?;
        println!("synthetic entropy table uploaded: slot {} log {} id {id:#018x}", t.slot, t.log);
    }
    let process = biscuit_os::loader::install(registry, ProcessOptions { scratch: work.join("scratch"), trap_log: None, on_trap: None }).map_err(|e| format!("loader: {e}"))?;
    let path = args.guest.clone().unwrap_or_else(|| GUEST3_EXE.into());
    let guest = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let image = process.load(&guest, "guest3.exe", &LoadOptions { base: BasePolicy::ForceRelocate })?;
    // SAFETY: our own `guest3` fixture, loaded for this purpose, attached once.
    unsafe { image.process_attach() };
    match args.plant {
        Some(Plant::SwizzleEq) => biscuit_storage::arm_swizzle(true),
        Some(Plant::QfotDropRelease) => biscuit_d3d12::arm_drop_storage_release(true),
        _ => {}
    }
    host::begin();
    let textures: Vec<Tex> = assets.textures.iter().map(|t| t.tex).collect();
    let table = host::table(&assets, &textures, args.draws);
    let sampler = args.profile.then(profile::start);
    // SAFETY: the entry of a loaded `guest3` image has exactly the `Guest3Entry` signature; the table and the texture
    // list outlive the call.
    let code = unsafe {
        let entry: Guest3Entry = std::mem::transmute::<usize, Guest3Entry>(image.entry());
        entry(&table)
    };
    if code == RESULT_STRANDED {
        // A guest3 thread did not join and may still run guest code: the image stays mapped and nothing it can reach
        // (the runtime, the storage plane, the host log) is uninstalled or freed. The process ends here instead.
        println!("guest3: a guest thread did not join; exiting without unloading the image");
        std::process::exit(i32::from(Outcome::Fail.code()));
    }
    if let Some(s) = sampler {
        s.stop();
    }
    let mut log = host::finish();
    // The guest's last scenario uninstalls storage; a run that stopped earlier is uninstalled here.
    let storage = log.final_report.take().or_else(biscuit_storage::uninstall).ok_or("no storage report")?;
    let swizzled = biscuit_storage::swizzle_hits();
    let dropped = biscuit_d3d12::dropped_storage_releases();
    let report = biscuit_d3d12::uninstall().ok_or("no runtime to uninstall")?;
    // SAFETY: the guest returned and joined its recording thread (a stranded thread exited the process above).
    unsafe { image.process_detach() };
    // SAFETY: as above.
    unsafe { image.unload() }?;
    drop(clear_mount());
    let books = xmem.stats();

    println!("guest3: result {code}, checks {:?}, HRESULT failures {:?}", log.result, log.hresults);
    let (mut problems, wrong) = verify::scenarios(&log, &assets, args.plant);
    verify::totals(&storage);
    println!(
        "frontend: storage lane submits {} ownership transfers {} | submit waits {} record locks {} | lists refused {} calls refused {} skipped {} | unsignalled waits {} fatal {}",
        report.storage_submits,
        report.storage_transfers,
        report.submit_waits,
        report.record_locks,
        report.lists_refused,
        report.refused_calls,
        report.calls_skipped,
        report.unsignalled_waits,
        report.fatal
    );
    let t = report.teardown;
    let open = held_files(&asset_root)? + held_files(&overlay_root)?;
    let live = storage.requests.saturating_sub(storage.completed + storage.failed + storage.cancelled);
    println!(
        "leaks: d3d12 destroyed {} objects {} queues {} images {} slot tables {} ring bytes {} graves {} | storage live requests {live} open files {open} | window views {} placeholders {} sections {} pending binds {} | loader traps {} probes {}",
        t.destroyed,
        t.objects,
        t.queues,
        t.images,
        t.slot_tables,
        t.ring_bytes,
        t.graves,
        books.views,
        books.placeholders,
        books.sections,
        books.pending_binds,
        process.traps(),
        process.probes()
    );
    let sample: Vec<String> = log.stream_sample.iter().map(|&(n, t)| format!("scenario {n} {:.2} ms", t as f64 * 1.0e3 / log.qpf.max(1) as f64)).collect();
    let worst = log.stream_sample.iter().map(|s| s.1).max().unwrap_or(0) as f64 * 1.0e3 / log.qpf.max(1) as f64;
    println!("telemetry (report only): stream to sample, first enqueue to the sampled readback, per texture scenario: {}; p99 (the worst of {}) {worst:.2} ms", sample.join(", "), sample.len());
    profile::report(30);
    // Spec 21 R1a: `--gate-r1` runs only (layers off, no plant; enforced by the command line).
    if let Some(why) = record_gate(&log, args.gate_r1) {
        println!("problem: {why}");
        problems.push(why);
    }
    let mut expect = |ok: bool, what: &str| {
        if !ok {
            println!("problem: {what}");
            problems.push(what.to_owned());
        }
    };
    expect(code == 0, "the guest reported a failed check");
    expect(report.storage_transfers > 0, "no destination moved between queue families");
    expect(report.submit_waits == 0 && report.record_locks == 0, "a CPU wait in submission or a lock in recording");
    expect(report.lists_refused == 0 && report.refused_calls == 0 && report.calls_skipped == 0, "the frontend refused or skipped work");
    expect(report.unsignalled_waits == 0 && report.fatal == 0, "an unsignalled queue wait or a fatal Vulkan failure");
    expect(t.destroyed && t.objects == 0 && t.queues == 0 && t.images == 0 && t.slot_tables == 0 && t.ring_bytes == 0 && t.graves == 0, "uninstall left host objects behind");
    expect(live == 0 && open == 0, "storage left a request live or a file open");
    expect(books.views == 0 && books.placeholders == 0 && books.sections == 0 && books.pending_binds == 0, "window records leaked");
    expect(process.traps() == 0 && process.probes() == 0, "a loader trap or probe");
    expect(storage.failed == if corrupt { 2 } else { 0 }, "unexpected failed requests");

    Ok(match args.plant {
        None => {
            println!("scenario faults: clean twin (plant with --plant corrupt-stream | source-tree-path | qfot-drop-release | swizzle-eq)");
            if problems.is_empty() { Outcome::Pass } else { Outcome::Fail }
        }
        Some(p @ Plant::CorruptStream) => {
            // Verified above: both damaged requests ended with the typed error in their status entries, the signal
            // behind them completed its fence, and everything else matched.
            let (zlib, chunk) = (storage.errors[0], storage.errors[1]);
            println!("scenario faults/corrupt-stream: streams damaged {} | corrupt_zlib {zlib} corrupt_entropy {chunk} | fence hangs {}", assets.corrupted, log.fences.iter().filter(|f| !f.1).count());
            verdict(p, assets.corrupted == 2, zlib == 1 && chunk == 1 && problems.is_empty())
        }
        Some(p @ Plant::SwizzleEq) => {
            let swizzles = assets.textures.iter().filter(|t| verify::swizzled(&t.tex)).count();
            println!("scenario faults/swizzle-eq: dispatches with a corrupted equation {swizzled} | textures differing {wrong} of {swizzles} swizzled");
            verdict(p, swizzled > 0, swizzles > 0 && wrong == swizzles && problems.is_empty())
        }
        Some(Plant::QfotDropRelease) => {
            // The parent decides: only the validator can see an unmatched acquire.
            println!("plant-qfot-drop-release: {dropped} release halves dropped");
            Outcome::Fail
        }
        Some(Plant::SourceTreePath) => Outcome::Fail,
    })
}

fn verdict(p: Plant, exercised: bool, detected: bool) -> Outcome {
    let (outcome, word) = match (exercised, detected) {
        (false, _) => (Outcome::NotDetected, "PLANT NOT EXERCISED"),
        (true, true) => (Outcome::Detected, "PLANT DETECTED"),
        (true, false) => (Outcome::NotDetected, "PLANT NOT DETECTED"),
    };
    println!("{}: {word}", p.name());
    outcome
}

/// Runs this command for one device in this process.
fn child(args: &Args) -> Res<Outcome> {
    let temp = outside_source_tree(std::env::temp_dir(), PathRole::Overlay)?;
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let c = select(&args.device)?.into_iter().next().ok_or("no device")?;
    println!("== {} ==", c.name);
    let work = temp.join(format!("biscuit-slice8-load-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&work)?;
    let outcome = if args.plant == Some(Plant::SourceTreePath) { source_tree(&c, &work) } else { run_device(args, &c, &work) };
    let cleanup = work.canonicalize().and_then(|resolved| {
        if resolved != work {
            return Err(std::io::Error::other("work directory resolved to a different path"));
        }
        std::fs::remove_dir_all(&work)
    });
    let outcome = outcome?;
    cleanup?;
    Ok(outcome)
}

fn run(args: &Args) -> Res<Outcome> {
    if std::env::var_os(CHILD).is_some() {
        return child(args);
    }
    // One device per process, one process at a time.
    let mut worst: Option<Outcome> = None;
    for c in select(&args.device)? {
        let o = parent::device(args, &c)?;
        println!("device done: {} {}", c.name, o.name());
        worst = Some(worst.map_or(o, |w| w.max(o)));
    }
    Ok(worst.unwrap_or(Outcome::Fail))
}

fn main() -> ExitCode {
    match cli::parse(std::env::args().skip(1)) {
        Ok(Cli::Run(args)) => match run(&args) {
            Ok(o) => ExitCode::from(o.code()),
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Cli::Help) => {
            println!("{}", cli::USAGE);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}\n{}", cli::USAGE);
            ExitCode::from(2)
        }
    }
}
