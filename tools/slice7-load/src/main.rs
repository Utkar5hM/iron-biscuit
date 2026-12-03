//! Slice 7 gate harness (Stage 7C, spec 19 §7 and §8): the source-built `guest2` booted through the loader against
//! `biscuit_d3d12.dll` on a live device. Four recording threads, three queues, a descriptor rename, a mid-frame
//! publish through an alias view and a swapchain present; every frame's READBACK bytes are compared with a native
//! Vulkan render of the same scene from authored GLSL on the same device and with the kernel's CPU definition.
//!
//! Every device runs in its own child process, one at a time, the discrete GPU first. `--validate` (implied by
//! `--plant-skip-alias-barrier`, `--plant-qfot-drop-release` and `--plant-third-queue`) runs the child under the
//! Khronos validation layer with synchronization validation. A planted run exits 1 with `PLANT DETECTED`; its clean
//! twin is the same command without the plant flag. `--plant-third-queue` and `--plant-desc-inplace` arm the
//! `biscuit-frame` fault switches (F4 waiter mask off, F2 rename off); a plant whose switch never changed an outcome
//! is `PLANT NOT EXERCISED` (a failure), never a detection. `--plant-desc-inplace` runs the heap backend; a device
//! without `VK_EXT_descriptor_heap` reports it blocked (exit 4).

mod cli;
mod host;
mod native;
mod plant;
#[allow(dead_code)]
#[path = "../../slice5-load/src/window.rs"]
mod window;

use ash::vk;
use biscuit_d3d12::rt::Config;
use biscuit_frame::fault::{self, Fault};
use biscuit_gpu::heap::root::RootBackend;
use biscuit_gpu::{Candidate, Choice, Device, Window};
use biscuit_guests::GUEST2_EXE;
use biscuit_guests::slice7::*;
use biscuit_os::{BasePolicy, LoadOptions, Process, ProcessOptions, TRAP_EXIT, Xmem, XmemConfig, clear_xmem, install_xmem};
use cli::{Args, Backend, Cli, Plant};
use std::process::ExitCode;
use std::sync::Arc;

/// Harness result type.
pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Set in a child process that runs one device.
const CHILD: &str = "BISCUIT_SLICE7_CHILD";
/// The guest window.
const WINDOW_BYTES: u64 = 64 << 20;
/// Frames of a planted run.
const PLANT_FRAMES: u32 = 16;
/// The line `--plant-com-slot` must produce.
const TRAP_LINE: &str = "biscuit-com-trap n=1 interface=ID3D12Device slot=7";

/// Outcome of one run, by exit code.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Outcome {
    Pass,
    Detected,
    Fail,
    NotDetected,
    Blocked,
}

impl Outcome {
    fn code(self) -> u8 {
        match self {
            Self::Pass => 0,
            Self::Detected | Self::Fail => 1,
            Self::NotDetected => 3,
            Self::Blocked => 4,
        }
    }
}

/// Every device the selection names, the discrete GPU first.
fn select(sel: &str) -> Res<Vec<(usize, Candidate)>> {
    let mut all: Vec<(usize, Candidate)> = biscuit_gpu::list()?.into_iter().enumerate().collect();
    all.sort_by_key(|(_, c)| !c.discrete);
    let words: &[&str] = match sel {
        "nvidia" => &["nvidia", "rtx", "geforce"],
        "amd" => &["amd", "radeon"],
        _ => &[],
    };
    all.retain(|(i, c)| {
        let name = c.name.to_ascii_lowercase();
        sel.is_empty() || sel.parse() == Ok(*i) || (!words.is_empty() && words.iter().any(|w| name.contains(w))) || (words.is_empty() && sel.parse::<usize>().is_err() && name.contains(sel))
    });
    if all.is_empty() {
        return Err(format!("no device matches `{sel}`").into());
    }
    Ok(all)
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

fn config(dev: &Device, args: &Args, work: &std::path::Path) -> Res<Config> {
    let heap = dev.binding.heap;
    let backend = match (args.backend, args.plant) {
        (Backend::Push, _) => RootBackend::Push,
        (Backend::Heap, _) if heap.is_none() => return Err("this device has no VK_EXT_descriptor_heap".into()),
        (Backend::Heap, _) => RootBackend::Heap,
        (Backend::Auto, _) if heap.is_some() => RootBackend::Heap,
        (Backend::Auto, _) => RootBackend::Push,
    };
    let (mut resource, mut sampler) = (0, 0);
    if let Some(c) = heap {
        resource = (c.min_resource_reserved + (1 << 20)).min(c.max_resource_heap);
        sampler = (c.min_sampler_reserved_embedded.max(c.min_sampler_reserved) + (64 << 10)).min(c.max_sampler_heap);
    }
    Ok(Config {
        backend,
        l1_dir: work.join("l1"),
        l2_dir: Some(work.join("l2")),
        workers: 2,
        resource_heap_bytes: resource,
        sampler_heap_bytes: sampler,
        present: args.swapchain.then_some(vk::Extent2D { width: RT, height: RT }),
        max_images: 16,
    })
}

fn percentile(v: &mut [f64], p: usize) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    v.get((v.len() * p).div_ceil(100).saturating_sub(1)).copied().unwrap_or(0.0)
}

fn telemetry(log: &host::Log) {
    let ns = |ticks: u64| ticks as f64 * 1.0e9 / log.qpf.max(1) as f64;
    let mut record: Vec<f64> = log.records.iter().map(|&(t, d)| ns(t) / d.max(1) as f64).collect();
    let mut submit: Vec<f64> = log.submits.iter().map(|&t| ns(t) / 1.0e3).collect();
    println!(
        "telemetry: record ns/draw p50 {:.0} p99 {:.0} ({} lists); submit us p50 {:.1} p99 {:.1} ({} calls); pipeline create to first frame done {:.1} ms",
        percentile(&mut record, 50),
        percentile(&mut record, 99),
        record.len(),
        percentile(&mut submit, 50),
        percentile(&mut submit, 99),
        submit.len(),
        ns(log.pso_ticks) / 1.0e6
    );
}

fn run_device(args: &Args, c: &Candidate, process: &'static Process, guest: &[u8], work: &std::path::Path) -> Res<Outcome> {
    let engine = Engine::new()?;
    let xmem = engine.0.clone();
    let com = args.plant == Some(Plant::ComSlot);
    let switch = match args.plant {
        Some(Plant::ThirdQueue) => Some(Fault::ThirdQueue),
        Some(Plant::DescInPlace) => Some(Fault::DescInPlace),
        _ => None,
    };
    std::fs::create_dir_all(work)?;
    let expected = if com { Vec::new() } else { native::expected(c.uuid, work)? };
    let win = if args.swapchain { Some(window::AppWindow::new(RT as i32, RT as i32)?) } else { None };
    let mut dev = match &win {
        // SAFETY: `win` is a live window of this thread and outlives the device (uninstalled before `win` drops).
        Some(w) => unsafe { Device::new_presenting(Choice::Uuid(c.uuid), Window::Win32 { hinstance: w.hinstance(), hwnd: w.hwnd() }) }?,
        None => Device::new(Choice::Uuid(c.uuid))?,
    };
    if args.plant == Some(Plant::DescInPlace) && dev.binding.heap.is_none() {
        println!("plant-desc-inplace: BLOCKED, this device has no VK_EXT_descriptor_heap (only the heap backend renames slots)");
        return Ok(Outcome::Blocked);
    }
    let cfg = config(&dev, args, work)?;
    let coherency = dev.coherency();
    println!(
        "device: {} ({}); backend {:?}; coherency: device reports {coherency:?}, guest-view publishes are staged on every device; queue families DIRECT {} COMPUTE {} COPY {}",
        dev.name,
        dev.driver,
        cfg.backend,
        dev.guest_queue(biscuit_gpu::GuestQueue::Direct).family,
        dev.guest_queue(biscuit_gpu::GuestQueue::Compute).family,
        dev.guest_queue(biscuit_gpu::GuestQueue::Copy).family,
    );
    let shimmed = plant::arm(&mut dev, args.plant, args.validate)?;
    if let Some(f) = switch {
        fault::arm(f, true);
    }
    let frames = if args.plant.is_some() { args.frames.min(PLANT_FRAMES) } else { args.frames };
    biscuit_d3d12::install(dev, xmem.clone(), cfg).map_err(|e| format!("install: {e:?}"))?;
    let image = process.load(guest, "guest2.exe", &LoadOptions { base: BasePolicy::ForceRelocate })?;
    // SAFETY: our own `guest2` fixture, loaded for this purpose, attached once.
    unsafe { image.process_attach() };
    let log = host::Log { expected, drop_publish: args.plant == Some(Plant::DropPublish), stop_on_wrong: args.plant.is_some(), ..host::Log::default() };
    host::begin(log, &xmem, win.as_ref());
    let (mode, flags) = (if com { MODE2_COM_TRAP } else { MODE2_FRAMES }, if args.swapchain { FLAG_PRESENT } else { 0 });
    let table = host::table(mode, frames, flags);
    // SAFETY: the entry of a loaded `guest2` image has exactly the `Guest2Entry` signature; the table outlives the call.
    let code = unsafe {
        let entry: Guest2Entry = std::mem::transmute::<usize, Guest2Entry>(image.entry());
        entry(&table)
    };
    let (log, allocs, regions) = host::finish();
    let report = biscuit_d3d12::uninstall().ok_or("no runtime to uninstall")?;
    let hits = switch.map(|f| {
        fault::arm(f, false);
        fault::hits(f)
    });
    // SAFETY: the guest joined its threads (or failed before the harness unloads it at exit).
    unsafe { image.process_detach() };
    // SAFETY: no thread runs or returns into the image any more.
    unsafe { image.unload() }?;
    let books = xmem.stats();
    drop(win);

    println!("guest2: result {code}, checks {:?}, HRESULT failures {:?}", log.result, log.hresults);
    println!("frames: {} of {frames} compared, {} differ{}", log.frames, log.wrong_frames, log.first_wrong.as_ref().map_or(String::new(), |w| format!(" ({w})")));
    println!("frontend: {report:?}");
    println!("recording and descriptor paths: {allocs} Rust allocations in {regions} armed regions");
    let (binds, bind_fails) = plant::settled();
    let hazards = plant::hazards();
    if shimmed {
        println!(
            "validation shim: {binds} sparse bind signals host-waited (validation only), {bind_fails} did not complete; {} segment alias barriers placed by the owner; causal alias detector: {} unordered cross-alias heads",
            plant::placed(),
            hazards.map_or("unknown (table full)".to_owned(), |n| n.to_string())
        );
    } else {
        println!("validation shim: not installed (loader dispatch; no host wait anywhere in submission)");
    }
    println!("window records at exit: views {} placeholders {} sections {} pending binds {}; traps {} probes {}", books.views, books.placeholders, books.sections, books.pending_binds, process.traps(), process.probes());
    telemetry(&log);

    if let Some(p) = args.plant {
        if matches!(p, Plant::SkipAliasBarrier | Plant::QfotDropRelease) {
            println!("{}: {} barrier recordings dropped", p.name(), plant::dropped());
            if plant::dropped() == 0 || (p == Plant::SkipAliasBarrier && plant::placed() == 0) {
                println!("{}: PLANT NOT EXERCISED", p.name());
                return Ok(Outcome::Fail);
            }
        }
        if let Some(n) = hits {
            println!("{}: the fault switch changed {n} outcomes ({})", p.name(), if p == Plant::ThirdQueue { "foreign waits skipped" } else { "in-flight slots rewritten in place" });
            if n == 0 {
                println!("{}: PLANT NOT EXERCISED", p.name());
                return Ok(Outcome::Fail);
            }
        }
        if p == Plant::DropPublish {
            println!("{}: {} publishes accepted and dropped", p.name(), log.dropped_publishes);
        }
        let parity = if log.wrong_frames > 0 { "differs from the native render" } else { "is byte exact with the native render" };
        // SyncVal cannot see cross-alias hazards in the sparse window: the causal detector is this plant's evidence.
        let causal = p == Plant::SkipAliasBarrier && hazards.is_some_and(|n| n > 0);
        let seen = log.wrong_frames > 0 || causal;
        println!("{}: readback {parity}; causal detector {causal}: {}", p.name(), if seen { "PLANT DETECTED" } else { "PLANT NOT DETECTED by readback or causal detector" });
        return Ok(if seen { Outcome::Detected } else { Outcome::NotDetected });
    }
    let mut problems = Vec::new();
    let mut expect = |ok: bool, what: &str| {
        if !ok {
            problems.push(what.to_owned());
        }
    };
    expect(code == 0, "the guest reported a failed check");
    expect(log.frames == frames && log.wrong_frames == 0, "not every frame was byte exact");
    expect(report.lists_refused == 0 && report.refused_calls == 0, "the frontend refused a list or a call");
    expect(report.presents == if args.swapchain { u64::from(frames) } else { 0 }, "present count");
    expect(allocs == 0, "the recording or descriptor path allocated");
    expect(frames <= 8 || regions > 0, "the allocation probe never armed");
    expect(books.views == 0 && books.placeholders == 0 && books.sections == 0 && books.pending_binds == 0, "window records leaked");
    expect(process.traps() == 0 && process.probes() == 0, "a loader trap or probe");
    expect(bind_fails == 0, "a validation-only bind wait did not complete");
    expect(!shimmed || hazards == Some(0), "the causal alias detector saw an unordered cross-alias head (or overflowed)");
    for p in &problems {
        println!("problem: {p}");
    }
    Ok(if problems.is_empty() { Outcome::Pass } else { Outcome::Fail })
}

/// Runs this command for one device in this process.
fn child(args: &Args) -> Res<Outcome> {
    let path = args.guest.clone().unwrap_or_else(|| GUEST2_EXE.into());
    let guest = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let work = std::env::temp_dir().join(format!("biscuit-slice7-load-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    let mut registry = biscuit_svc::registry(&biscuit_svc::SvcConfig::default()).map_err(|e| format!("registry: {e:?}"))?;
    biscuit_d3d12::register(&mut registry).map_err(|e| format!("register: {e:?}"))?;
    let process = biscuit_os::loader::install(registry, ProcessOptions { scratch: work.join("scratch"), trap_log: None, on_trap: None }).map_err(|e| format!("loader: {e}"))?;
    let (_, c) = select(&args.device)?.into_iter().next().ok_or("no device")?;
    println!("== {} ==", c.name);
    let outcome = run_device(args, &c, process, &guest, &work);
    let _ = std::fs::remove_dir_all(&work);
    outcome
}

/// One device in a child process, under the validation layer when asked, and the verdict on its output.
fn spawn(args: &Args, index: usize) -> Res<Outcome> {
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    if let Some(i) = argv.iter().position(|a| a == "--device") {
        argv.drain(i..(i + 2).min(argv.len()));
    }
    argv.extend(["--device".into(), index.to_string()]);
    let mut cmd = std::process::Command::new(std::env::current_exe()?);
    cmd.args(argv).env(CHILD, "1").env("VK_LOADER_LAYERS_DISABLE", "~implicit~");
    if args.validate {
        cmd.env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
            .env("VK_KHRONOS_VALIDATION_VALIDATE_SYNC", "true")
            .env("VK_KHRONOS_VALIDATION_REPORT_FLAGS", "error,warn")
            .env("VK_KHRONOS_VALIDATION_DEBUG_ACTION", "VK_DBG_LAYER_ACTION_LOG_MSG")
            .env("VK_KHRONOS_VALIDATION_ENABLE_MESSAGE_LIMIT", "false")
            .env("VK_LOADER_DEBUG", "layer");
    }
    let out = cmd.output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let (mut loaded, mut vuid, mut hazard, mut other, mut trapped, mut exercised) = (0, 0u32, 0u32, 0u32, false, true);
    let mut ids = std::collections::BTreeMap::<String, u32>::new();
    for line in text.lines() {
        if line.contains("Insert instance layer") && line.contains("VK_LAYER_KHRONOS_validation") {
            loaded += 1;
            continue;
        }
        if line.contains("[Vulkan Loader]") || line.starts_with("LAYER:") || line.starts_with("INFO:") || line.starts_with("DEBUG:") {
            continue;
        }
        trapped |= line.trim() == TRAP_LINE;
        exercised &= !line.contains("PLANT NOT EXERCISED");
        let id = line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_')).find(|w| w.starts_with("VUID-") || w.starts_with("SYNC-HAZARD"));
        if let Some(id) = id {
            if id.starts_with("SYNC") {
                hazard += 1;
            } else {
                vuid += 1;
            }
            let n = ids.entry(id.to_owned()).or_default();
            *n += 1;
            // The first report of each kind in full; the rest are counted.
            if *n > 1 {
                continue;
            }
        } else if line.contains("Validation Error") || line.contains("Validation Warning") {
            other += 1;
        }
        println!("{}", line.chars().take(900).collect::<String>());
    }
    if args.validate {
        println!("validation: layer instances={loaded} VUID={vuid} SYNC-HAZARD={hazard} other={other} {ids:?}");
    }
    let status = out.status.code();
    Ok(match args.plant {
        None => {
            let clean = !args.validate || (loaded >= 1 && vuid + hazard + other == 0);
            if status == Some(0) && clean { Outcome::Pass } else { Outcome::Fail }
        }
        Some(Plant::ComSlot) => {
            let seen = trapped && status == Some(TRAP_EXIT as i32);
            println!("plant-com-slot: exit {status:?}, `{TRAP_LINE}` {trapped}: {}", if seen { "PLANT DETECTED" } else { "PLANT NOT DETECTED" });
            if seen { Outcome::Detected } else { Outcome::NotDetected }
        }
        Some(p) => {
            if status == Some(4) {
                println!("{}: exit 4: BLOCKED", p.name());
                return Ok(Outcome::Blocked);
            }
            // 1 = the child saw it (readback or causal detector); 3 = not seen there, where only a validator report of
            // the planted kind counts: the unmatched-acquire VUID for a dropped release, a hazard otherwise.
            let child = status == Some(1) && text.contains("PLANT DETECTED");
            let unmatched = ids.keys().any(|k| k.starts_with("VUID-vkQueueSubmit2-") && k.ends_with("-03879"));
            let layer = args.validate
                && loaded >= 1
                && match p {
                    Plant::SkipAliasBarrier | Plant::ThirdQueue => hazard > 0,
                    Plant::QfotDropRelease => unmatched,
                    _ => false,
                };
            let seen = exercised && matches!(status, Some(1 | 3)) && (child || layer);
            println!("{}: exit {status:?}, child {child}, validator {layer}: {}", p.name(), if seen { "PLANT DETECTED" } else { "PLANT NOT DETECTED" });
            if seen { Outcome::Detected } else { Outcome::NotDetected }
        }
    })
}

fn run(args: &Args) -> Res<Outcome> {
    if std::env::var_os(CHILD).is_some() {
        return child(args);
    }
    // One device per process, one process at a time.
    let mut worst: Option<Outcome> = None;
    for (index, _) in select(&args.device)? {
        let o = spawn(args, index)?;
        println!("device done: {}", match o {
            Outcome::Pass => "PASS",
            Outcome::Detected => "PLANT DETECTED",
            Outcome::Fail => "FAIL",
            Outcome::NotDetected => "PLANT NOT DETECTED",
            Outcome::Blocked => "BLOCKED",
        });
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
        Ok(Cli::List) => match biscuit_gpu::list() {
            Ok(all) => {
                for (i, c) in all.iter().enumerate() {
                    println!("{i}  {}{}", c.name, if c.discrete { " (discrete)" } else { "" });
                }
                ExitCode::SUCCESS
            }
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
