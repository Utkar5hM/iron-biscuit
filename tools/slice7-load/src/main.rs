//! Slice 7 gate harness (Stage 7C, spec 19 §7 and §8): the source-built `guest2` booted through the loader against
//! `biscuit_d3d12.dll` on a live device. Four recording threads, three queues, a descriptor rename, a mid-frame
//! publish through an alias view and a swapchain present; every frame's READBACK bytes are compared with a native
//! Vulkan render of the same scene from authored GLSL on the same device and with the kernel's CPU definition.
//!
//! Every device runs in its own child process, one at a time, the discrete GPU first. `--validate` (implied by
//! `--plant-skip-alias-barrier`, `--plant-qfot-drop-release`, `--plant-third-queue` and `--plant-desc-inplace`) runs
//! the child under the Khronos validation layer with synchronization validation, behind the device shim and its causal
//! trackers. A planted run exits 1 with `PLANT DETECTED`; its clean twin is the same command without the plant flag
//! (plus `--validate`). `--plant-third-queue` and `--plant-desc-inplace` arm the `biscuit-frame` fault switches (F4
//! waiter mask off, F2 rename off) and are detected only when the switch changed an outcome (else `PLANT NOT
//! EXERCISED`, a failure) and a tracker or a readback saw the invariant broken. `--plant-desc-inplace` runs either
//! backend (see `causal.rs` for what the push backend can and cannot show). `--plant-third-queue` needs a COMPUTE host
//! queue distinct from DIRECT's and COPY's (else blocked, exit 4). `--two-pass` is the persistent cache check.
//! `--gpu-time` is a layers-off measurement of the DIRECT host queue's submissions (see `gputime.rs`). Every clean
//! run reports the record times and requires complete samples; `--gate-r1` gates spec 21 R1a: 1,000 draws per list,
//! layers off, record p50 at most 250 ns/draw.

mod cache;
mod causal;
mod cli;
mod count;
mod gputime;
mod host;
mod native;
mod plant;
mod profile;
#[allow(dead_code)]
#[path = "../../slice5-load/src/window.rs"]
mod window;

use ash::vk;
use biscuit_d3d12::rt::{Config, Report};
use biscuit_frame::fault::{self, Fault};
use biscuit_gpu::heap::root::RootBackend;
use biscuit_gpu::{Candidate, Choice, Device, GuestQueue, Window};
use biscuit_guests::GUEST2_EXE;
use biscuit_guests::slice7::*;
use biscuit_os::mount::{PathRole, outside_source_tree};
use biscuit_os::{BasePolicy, LoadOptions, Process, ProcessOptions, TRAP_EXIT, Xmem, XmemConfig, clear_xmem, install_xmem};
use cli::{Args, Backend, Cli, Plant};
use std::path::Path;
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

fn config(dev: &Device, args: &Args, caches: &std::path::Path) -> Res<Config> {
    let heap = dev.binding.heap;
    let backend = match args.backend {
        Backend::Push => RootBackend::Push,
        Backend::Heap if heap.is_none() => return Err("this device has no VK_EXT_descriptor_heap".into()),
        Backend::Heap => RootBackend::Heap,
        Backend::Auto if heap.is_some() => RootBackend::Heap,
        Backend::Auto => RootBackend::Push,
    };
    let (mut resource, mut sampler) = (0, 0);
    if let Some(c) = heap {
        resource = (c.min_resource_reserved + (1 << 20)).min(c.max_resource_heap);
        sampler = (c.min_sampler_reserved_embedded.max(c.min_sampler_reserved) + (64 << 10)).min(c.max_sampler_heap);
    }
    Ok(Config {
        backend,
        l1_dir: caches.to_path_buf(),
        l2_dir: Some(caches.to_path_buf()),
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

/// Spec 21 R1: the most a recorded list may cost per draw at p50 in a layers-off run.
const RECORD_P50_MAX_NS: f64 = 250.0;

/// Record ns per draw of every list (spec 20 §6, the Gate 7 metric): QPC ticks of the list's span over its draws.
fn record_ns_per_draw(log: &host::Log) -> Vec<f64> {
    log.records.iter().map(|&(t, d)| t as f64 * 1.0e9 / log.qpf.max(1) as f64 / d.max(1) as f64).collect()
}

/// Why the run's samples are not complete (`None`: one per list and per frame, each frame with every thread's CPU).
fn dropped_samples(log: &host::Log, frames: u32) -> Option<String> {
    let lists = frames as usize * THREADS as usize;
    let complete = log.qpf > 0
        && log.records.len() == lists
        && log.parts.len() == lists
        && log.thread_cpus == lists
        && log.direct.len() == frames as usize
        && log.direct_incomplete == 0
        && log.cpu_failed == 0
        && log.pending_cpu.2 == 0;
    (!complete).then(|| {
        format!(
            "dropped telemetry samples: {} of {lists} list records, {} split records, {} thread CPU records ({} CPU spans with a failed or unmatched query), {} of {frames} frame DIRECT records ({} left out without every thread's CPU)",
            log.records.len(),
            log.parts.len(),
            log.thread_cpus,
            log.cpu_failed,
            log.direct.len(),
            log.direct_incomplete
        )
    })
}

/// Reported, with one gate: R1a (record p50, [`RECORD_P50_MAX_NS`]) is enforced by `run_device` in `--gate-r1` runs.
/// `native` is the reference device's baseline (never the guest's path); `direct` the `--gpu-time` measurement of
/// the guest's DIRECT submissions.
fn telemetry(log: &host::Log, r: &Report, frames: u32, native: Option<Vec<f64>>, direct: Option<gputime::Summary>) {
    let ns = |ticks: u64| ticks as f64 * 1.0e9 / log.qpf.max(1) as f64;
    let mut record = record_ns_per_draw(log);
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
    // The same lists split (spec 21 R1 breakdown): reset and setup, the draw loop, close, each per draw.
    let part = |k: usize| -> (f64, f64) {
        let mut v: Vec<f64> = log.parts.iter().zip(&log.records).map(|(p, &(_, d))| ns([p.0, p.1, p.2][k]) / d.max(1) as f64).collect();
        (percentile(&mut v, 50), percentile(&mut v, 99))
    };
    let (setup, draws, close) = (part(0), part(1), part(2));
    // Spec 21 R1: the share of lists recorded within 250 ns per draw, and the median list as a whole (the clock ticks
    // in units of 1e9 / qpf ns, so a short list's time is a small whole number of ticks).
    let within = log.records.iter().filter(|&&(t, d)| ns(t) <= 250.0 * d.max(1) as f64).count();
    let mut whole: Vec<f64> = log.records.iter().map(|&(t, _)| ns(t)).collect();
    println!(
        "telemetry: record per list p50 {:.0} ns (clock tick {:.0} ns); {:.1}% of lists within 250 ns/draw",
        percentile(&mut whole, 50),
        ns(1),
        100.0 * within as f64 / log.records.len().max(1) as f64
    );
    let mut frame: Vec<f64> = log.frame_ticks.iter().map(|&t| ns(t) / 1.0e6).collect();
    let cold_frame = frame.first().copied().unwrap_or(0.0);
    let cold_lists = (THREADS as usize).min(log.records.len());
    let cold_record = log.records[..cold_lists].iter().map(|&(t, d)| ns(t) / d.max(1) as f64).fold(0.0, f64::max);
    println!(
        "telemetry: record split ns/draw p50 (p99): setup {:.0} ({:.0}) draw loop {:.0} ({:.0}) close {:.0} ({:.0}); frame ms p50 {:.2} p99 {:.2}; cold first use: frame 0 {:.2} ms, its lists {:.0} ns/draw max; prewarm (guest Create*PipelineState) {:.2} ms, runtime create_pso_wait {:.2} ms",
        setup.0,
        setup.1,
        draws.0,
        draws.1,
        close.0,
        close.1,
        percentile(&mut frame, 50),
        percentile(&mut frame, 99),
        cold_frame,
        cold_record,
        ns(log.prewarm_ticks) / 1.0e6,
        r.create_pso_wait_ns as f64 / 1.0e6
    );
    // The whole DIRECT work of a frame, wherever its cost sits: record start (the recording threads are released) to
    // the return of `ExecuteCommandLists` (the submission is in the driver), and the CPU every thread in it used (the
    // recording threads over their lists, the submitting thread over the span). Cycles come from
    // `QueryThreadCycleTime`, which Microsoft documents as not convertible to time, so they stay cycles; time comes
    // from `GetThreadTimes`, which counts in 100 ns units but is charged at the clock interrupt.
    let pair = |mut v: Vec<f64>| (percentile(&mut v, 50), percentile(&mut v, 99));
    let wall = pair(log.direct.iter().map(|d| ns(d.0) / 1.0e3).collect());
    let cycles = pair(log.direct.iter().map(|d| d.1 as f64).collect());
    let cpu_us = pair(log.direct.iter().map(|d| d.2 as f64 / 10.0).collect());
    let tick = host::cpu_time_tick().map_or("unknown".to_owned(), |t| format!("{:.0} us", t as f64 / 10.0));
    let list_draws = log.records.last().map_or(0, |r| r.1);
    println!(
        "telemetry: DIRECT work per frame ({THREADS} lists of {list_draws} draws, a prologue and an epilogue list; {THREADS} recording threads over their lists, the submitting thread from release to submission): record start to submission (wall) us p50 {:.1} p99 {:.1}; CPU cycles (QueryThreadCycleTime, raw) p50 {:.0} p99 {:.0}; CPU time (GetThreadTimes) us p50 {:.1} p99 {:.1}, resolution limit: charged per clock interrupt ({tick}), so a frame's value is a sum of whole ticks and is not a per-frame measurement below that",
        wall.0,
        wall.1,
        cycles.0,
        cycles.1,
        cpu_us.0,
        cpu_us.1
    );
    println!(
        "telemetry: skipped work: {} binds elided (state equal to the bound state), {} draws repeated (empty dirty mask), {} calls skipped, {} calls refused, {} lists refused; staged {} bytes ({} commands recorded)",
        r.binds_elided,
        r.draws_repeated,
        r.calls_skipped,
        r.refused_calls,
        r.lists_refused,
        r.staged_bytes,
        r.commands
    );
    // Spec 21 R6: what a deferred list's recording no longer pays is paid here, inside the submit times above.
    let us = |n: u64| n as f64 / 1.0e3;
    println!(
        "telemetry: deferred lists at execute ({} submissions with lists): replay us p50 {:.1} p99 {:.1} mean {:.1}; host encode us p50 {:.1} p99 {:.1} mean {:.1}; {} rendering instances merged, {} command buffers beyond the submissions' own",
        r.encodes,
        us(r.replay_ns[0]),
        us(r.replay_ns[1]),
        us(r.replay_ns[2]) / r.encodes.max(1) as f64,
        us(r.encode_ns[0]),
        us(r.encode_ns[1]),
        us(r.encode_ns[2]) / r.encodes.max(1) as f64,
        r.renders_merged,
        r.encode_buffers
    );
    let (f, ms) = (r.feedback, |n: u64| n as f64 / 1.0e6);
    println!(
        "pipelines: {} built; driver creation feedback hit {} miss {} unknown {}; driver creation time (VkPipelineCreationFeedback duration, valid creations only) total {:.3} ms max {:.3} ms; compiler worker build (modules, layout, vkCreate*Pipelines; lift excluded) total {:.3} ms max {:.3} ms",
        r.pipelines_compiled,
        f.hits,
        f.misses,
        f.unknown,
        ms(f.driver_ns),
        ms(f.max_driver_ns),
        ms(r.build_ns),
        ms(r.max_build_ns)
    );
    match native {
        Some(mut v) => println!(
            "native reference baseline (separate device, authored GLSL, not the guest path): render pass GPU time p50 {:.1} us max {:.1} us over {} variants of {DRAWS} draws",
            percentile(&mut v, 50) / 1.0e3,
            percentile(&mut v, 100) / 1.0e3,
            v.len()
        ),
        None => println!("native reference baseline: GPU timestamps unavailable (the queue family reports 0 valid timestamp bits)"),
    }
    if let Some(mut d) = direct {
        let total: f64 = d.samples.iter().sum();
        let per_frame = if d.busy == 0 && d.lost == 0 { format!("{:.1} us", total / f64::from(frames.max(1)) / 1.0e3) } else { "unknown (calls unmeasured)".into() };
        println!(
            "gpu-time (DIRECT host queue, per vkQueueSubmit2 call, layers off): {} calls p50 {:.1} us p99 {:.1} us max {:.1} us; sum per frame {per_frame}; {} unmeasured (slot in flight), {} lost",
            d.samples.len(),
            percentile(&mut d.samples, 50) / 1.0e3,
            percentile(&mut d.samples, 99) / 1.0e3,
            percentile(&mut d.samples, 100) / 1.0e3,
            d.busy,
            d.lost
        );
    }
}

/// Spec 24 H0 (report only): the steady-state call counts, the cold PSO split, the memory budget, launch to first
/// correct frame, and the fence wait paths.
fn h0(log: &host::Log, r: &Report, counts: Option<&count::Counts>, launch: std::time::Instant) {
    let ns = |ticks: u64| ticks as f64 * 1.0e9 / log.qpf.max(1) as f64;
    let ms = |n: u64| n as f64 / 1.0e6;
    let first = log.first_ok.map_or("never".to_owned(), |t| format!("{:.1} ms", t.duration_since(launch).as_secs_f64() * 1.0e3));
    println!("h0 launch: device creation (after the native reference) to the first correct frame {first}");
    if let Some(c) = counts {
        let calls = |v: &[u64; 5]| count::COUNTED.iter().zip(v).map(|(n, k)| format!("{n} {k}")).collect::<Vec<_>>().join(", ");
        println!("h0 steady-state calls (frame {} to the end): {}; whole run: {}", c.from, calls(&c.steady), calls(&c.total));
        let per = |(n, t): (u64, u64)| format!("{n} calls {:.3} ms", ms(t));
        let driver = c.modules.1 + c.pipelines.1;
        let wait = r.create_pso_wait_ns;
        let pipelines = r.pipelines_compiled.max(1);
        println!(
            "h0 cold PSO split ({} pipelines, totals): guest Create*PipelineState {:.3} ms; runtime create wait {:.3} ms; compiler worker build {:.3} ms (lift and mapping, the create wait less the build: {:.3} ms); vkCreateShaderModule {}; vkCreate*Pipelines {}; host-controlled share (create wait less both driver calls) {:.3} ms, {:.3} ms per PSO; first submission {:.1} us; create to first frame {:.2} ms",
            r.pipelines_compiled,
            ns(log.prewarm_ticks) / 1.0e6,
            ms(wait),
            ms(r.build_ns),
            ms(wait.saturating_sub(r.build_ns)),
            per(c.modules),
            per(c.pipelines),
            ms(wait.saturating_sub(driver)),
            ms(wait.saturating_sub(driver)) / pipelines as f64,
            log.submits.first().map_or(0.0, |&t| ns(t) / 1.0e3),
            ns(log.pso_ticks) / 1.0e6
        );
        let heaps: Vec<String> = c.heaps.iter().enumerate().map(|(i, h)| format!("heap {i} peak {:.1} MiB of budget {:.1} MiB (window start {:.1})", h.0 as f64 / 1048576.0, h.1 as f64 / 1048576.0, h.2 as f64 / 1048576.0)).collect();
        println!("h0 memory budget (VK_EXT_memory_budget, sampled per frame): {}", if heaps.is_empty() { "unavailable".to_owned() } else { heaps.join("; ") });
    }
    if !log.fences.is_empty() {
        let mut lines = Vec::new();
        for (path, name) in [(FENCE_SPIN, "GetCompletedValue spin"), (FENCE_BLOCK, "blocking SetEventOnCompletion"), (FENCE_EVENT, "event SetEventOnCompletion")] {
            let mut v: Vec<f64> = log.fences.iter().filter(|f| f.1 == path).map(|f| ns(f.0) / 1.0e3).collect();
            lines.push(format!("{name} p50 {:.1} p99 {:.1} max {:.1} ({} waits)", percentile(&mut v, 50), percentile(&mut v, 99), percentile(&mut v, 100), v.len()));
        }
        println!("h0 fence wait, submission to waiter return, us: {}", lines.join("; "));
    }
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
    let (expected, native_gpu) = if com { (Vec::new(), None) } else { native::expected(c.uuid, work)? };
    // Launch is timed from the guest device's creation: the native reference above is the harness's own device.
    let launch = std::time::Instant::now();
    let win = if args.swapchain { Some(window::AppWindow::new(RT as i32, RT as i32)?) } else { None };
    let mut dev = match &win {
        // SAFETY: `win` is a live window of this thread and outlives the device (uninstalled before `win` drops).
        Some(w) => unsafe { Device::new_presenting(Choice::Uuid(c.uuid), Window::Win32 { hinstance: w.hinstance(), hwnd: w.hwnd() }) }?,
        None => Device::new(Choice::Uuid(c.uuid))?,
    };
    let [direct, compute, copy] = [GuestQueue::Direct, GuestQueue::Compute, GuestQueue::Copy].map(|k| dev.guest_queue(k));
    // The third-queue scene's observer (COMPUTE) is unordered with the other two only on a host queue of its own.
    let third_observer = compute.queue != direct.queue && compute.queue != copy.queue;
    if args.plant == Some(Plant::ThirdQueue) && !third_observer {
        println!("plant-third-queue: BLOCKED, the COMPUTE guest queue shares its host queue with DIRECT or COPY");
        return Ok(Outcome::Blocked);
    }
    let run_cache = cache::from_env();
    let caches = run_cache.as_ref().map_or_else(|| work.join("cache"), |(dir, _)| dir.clone());
    let cfg = config(&dev, args, &caches)?;
    let push = cfg.backend == RootBackend::Push;
    let coherency = dev.coherency();
    println!(
        "device: {} ({}); backend {:?}; coherency: device reports {coherency:?}, guest-view publishes are staged on every device; queue families DIRECT {} COMPUTE {} COPY {}; COMPUTE host queue of its own {third_observer}",
        dev.name, dev.driver, cfg.backend, direct.family, compute.family, copy.family,
    );
    let shimmed = plant::arm(&mut dev, args.plant, args.validate)?;
    if args.gpu_time {
        if let Err(why) = gputime::arm(&mut dev, direct.queue, direct.family) {
            println!("gpu-time: unavailable: {why}");
        }
    }
    let frames = if args.plant.is_some() { args.frames.min(PLANT_FRAMES) } else { args.frames };
    if !shimmed && args.plant.is_none() {
        count::arm(&mut dev, frames)?;
    }
    if shimmed {
        causal::begin(xmem.base(), push.then_some(DESCRIPTORS))?;
    }
    if let Some(f) = switch {
        fault::arm(f, true);
    }
    biscuit_d3d12::install(dev, xmem.clone(), cfg).map_err(|e| format!("install: {e:?}"))?;
    let image = process.load(guest, "guest2.exe", &LoadOptions { base: BasePolicy::ForceRelocate })?;
    // SAFETY: our own `guest2` fixture, loaded for this purpose, attached once.
    unsafe { image.process_attach() };
    let log = host::Log { expected, drop_publish: args.plant == Some(Plant::DropPublish), stop_on_wrong: args.plant.is_some(), ..host::Log::default() };
    host::begin(log, &xmem, win.as_ref());
    let (mode, flags) = (if com { MODE2_COM_TRAP } else { MODE2_FRAMES }, (u32::from(args.swapchain) * FLAG_PRESENT) | (u32::from(args.fence_latency) * FLAG_FENCES) | (args.draws << FLAG_DRAWS_SHIFT));
    let table = host::table(mode, frames, flags);
    let sampler = args.profile.then(profile::start);
    // SAFETY: the entry of a loaded `guest2` image has exactly the `Guest2Entry` signature; the table outlives the call.
    let code = unsafe {
        let entry: Guest2Entry = std::mem::transmute::<usize, Guest2Entry>(image.entry());
        entry(&table)
    };
    if code == RESULT_STRANDED {
        // A guest2 thread did not join and may still run guest code: the image stays mapped and nothing it can reach
        // (the runtime, the window, the host log) is uninstalled or freed. The process ends here instead.
        println!("guest2: a guest thread did not join; exiting without unloading the image");
        std::process::exit(i32::from(Outcome::Fail.code()));
    }
    if let Some(s) = sampler {
        s.stop();
    }
    let (log, allocs, regions) = host::finish();
    let trace = causal::finish();
    let direct_gpu = gputime::finish();
    let counts = count::finish();
    let report = biscuit_d3d12::uninstall().ok_or("no runtime to uninstall")?;
    let hits = switch.map(|f| {
        fault::arm(f, false);
        fault::hits(f)
    });
    // SAFETY: the guest returned and joined every thread it started (a stranded thread exited the process above).
    unsafe { image.process_detach() };
    // SAFETY: no thread runs or returns into the image any more.
    unsafe { image.unload() }?;
    let books = xmem.stats();
    drop(win);

    println!("guest2: result {code}, checks {:?}, HRESULT failures {:?}", log.result, log.hresults);
    println!("frames: {} of {frames} compared, {} differ{}", log.frames, log.wrong_frames, log.first_wrong.as_ref().map_or(String::new(), |w| format!(" ({w})")));
    println!("frontend: {report:?}");
    println!(
        "runtime: presents {} presents_dropped {} fatal {}; readback_lists {} (the guest's own parity copies: epilogue and the two third-queue readers; the runtime reads nothing back); teardown {:?}",
        report.presents, report.presents_dropped, report.fatal, report.readback_lists, report.teardown
    );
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
    telemetry(&log, &report, frames, native_gpu, direct_gpu);
    h0(&log, &report, counts.as_ref(), launch);
    profile::report(30);
    let storage = if push { "mirror slot offsets" } else { "driver descriptor addresses" };
    if let Some((alias, desc, overflow)) = &trace {
        println!(
            "alias tracker: {} cross-queue accesses through another address checked, {} unordered{}",
            alias.checked,
            alias.violations,
            alias.first.as_ref().map_or(String::new(), |f| format!(" (first: {f})"))
        );
        println!(
            "descriptor tracker ({storage}): {} index reads pinned, {} identity changes in flight, {} writes into storage in flight, recorded pushes confirmed {} unconfirmed {}, unattributed {}, overflow {overflow}{}",
            desc.reads,
            desc.mutations,
            desc.violations,
            desc.confirmed,
            desc.unconfirmed,
            desc.unattributed,
            desc.first.as_ref().map_or(String::new(), |f| format!(" (first: {f})"))
        );
    }
    let (alias, desc, overflow) = trace.unwrap_or_default();

    if let Some(p) = args.plant {
        if matches!(p, Plant::SkipAliasBarrier | Plant::QfotDropRelease) {
            println!("{}: {} barrier recordings dropped", p.name(), plant::dropped());
            if plant::dropped() == 0 || (p == Plant::SkipAliasBarrier && plant::placed() == 0) {
                println!("{}: PLANT NOT EXERCISED", p.name());
                return Ok(Outcome::Fail);
            }
        }
        if let Some(n) = hits {
            let what = match p {
                Plant::ThirdQueue => "foreign waits skipped by the production tracker",
                _ if push => "in-flight slots rewritten in place by the mirror table; production push takes no slot",
                _ => "in-flight slots rewritten in place by the production table",
            };
            println!("{}: the fault switch changed {n} outcomes ({what})", p.name());
            if n == 0 {
                println!("{}: PLANT NOT EXERCISED", p.name());
                return Ok(Outcome::Fail);
            }
        }
        if p == Plant::DropPublish {
            println!("{}: {} publishes accepted and dropped", p.name(), log.dropped_publishes);
        }
        let parity = if log.wrong_frames > 0 { "differs from the native render" } else { "is byte exact with the native render" };
        if p == Plant::DescInPlace && push && log.wrong_frames > 0 {
            println!("{}: push descriptors are snapshots, so no byte may differ: unexpected failure", p.name());
            return Ok(Outcome::Fail);
        }
        // SyncVal cannot see cross-alias hazards in the sparse window, nor a descriptor mutated in flight: the causal
        // trackers are the evidence of those plants.
        let causal = match p {
            Plant::SkipAliasBarrier => hazards.is_some_and(|n| n > 0),
            Plant::ThirdQueue => !overflow && alias.violations > 0,
            Plant::DescInPlace => !overflow && desc.violations > 0 && desc.mutations > 0 && desc.unattributed == 0 && (!push || (desc.confirmed > 0 && desc.unconfirmed == 0)),
            _ => false,
        };
        let seen = match p {
            Plant::ThirdQueue => {
                println!("{}: observer region differs in {} frames", p.name(), log.observer_wrong);
                causal || log.observer_wrong > 0
            }
            Plant::DescInPlace => causal,
            _ => log.wrong_frames > 0 || causal,
        };
        println!("{}: readback {parity}; causal detector {causal}: {}", p.name(), if seen { "PLANT DETECTED" } else { "PLANT NOT DETECTED by readback or causal detector" });
        return Ok(if seen { Outcome::Detected } else { Outcome::NotDetected });
    }
    let mut problems = Vec::new();
    // Spec 21 R1a (this point is reached only by clean runs): every sample; then, in a `--gate-r1` run (layers off,
    // enforced by the command line), every list of the gate workload and the p50.
    let dropped = dropped_samples(&log, frames);
    let list_draws = log.records.last().map_or(0, |r| r.1);
    let other = log.records.iter().filter(|r| r.1 != u64::from(cli::GATE_DRAWS)).count();
    if let Some(why) = &dropped {
        problems.push(why.clone());
    } else if !args.gate_r1 {
        println!("gate R1: not evaluated (lists of {list_draws} draws, report only; the gate run is --gate-r1)");
    } else if other > 0 {
        problems.push(format!("the R1 gate workload did not run: {other} lists of other than {} draws", cli::GATE_DRAWS));
    } else {
        let p50 = percentile(&mut record_ns_per_draw(&log), 50);
        println!("gate R1: record p50 {p50:.0} ns/draw (limit {RECORD_P50_MAX_NS:.0}) over {} lists of {list_draws} draws", log.records.len());
        if p50 > RECORD_P50_MAX_NS {
            problems.push(format!("record p50 {p50:.0} ns/draw is above the {RECORD_P50_MAX_NS:.0} ns/draw of spec 21 R1"));
        }
    }
    let mut expect = |ok: bool, what: &str| {
        if !ok {
            problems.push(what.to_owned());
        }
    };
    expect(code == 0, "the guest reported a failed check");
    expect(log.frames == frames && log.wrong_frames == 0, "not every frame was byte exact");
    expect(report.lists_refused == 0 && report.refused_calls == 0, "the frontend refused a list or a call");
    expect(report.presents == if args.swapchain { u64::from(frames) } else { 0 }, "present count");
    expect(args.swapchain || report.presents_dropped == 0, "the offscreen twin dropped a present");
    expect(report.fatal == 0, "a fatal Vulkan failure");
    expect(report.submit_waits == 0 && report.record_locks == 0, "a CPU wait in submission or a lock in recording");
    expect(report.calls_skipped == 0 && report.unsignalled_waits == 0, "a recording call was skipped or a queue wait refused");
    expect(report.readback_lists == u64::from(frames) * READBACK_LISTS, "a readback list beyond the guest's own parity copies");
    let t = report.teardown;
    expect(t.destroyed && t.objects == 0 && t.queues == 0 && t.slot_tables == 0 && t.images == 0 && t.ring_bytes == 0, "uninstall left host objects behind");
    expect(allocs == 0, "the recording or descriptor path allocated");
    expect(frames <= 8 || regions > 0, "the allocation probe never armed");
    expect(books.views == 0 && books.placeholders == 0 && books.sections == 0 && books.pending_binds == 0, "window records leaked");
    expect(process.traps() == 0 && process.probes() == 0, "a loader trap or probe");
    expect(bind_fails == 0, "a validation-only bind wait did not complete");
    expect(!shimmed || hazards == Some(0), "the causal alias detector saw an unordered cross-alias head (or overflowed)");
    if shimmed {
        expect(!overflow, "a causal tracker overflowed: its counts are unknown");
        expect(alias.violations == 0, "the alias tracker saw an unordered cross-alias access");
        expect(!third_observer || alias.checked >= u64::from(log.frames), "the alias tracker did not check every frame's observer");
        expect(desc.violations == 0 && desc.unattributed == 0, "the descriptor tracker saw storage rewritten in flight (or lost a write)");
        expect(desc.mutations > 0, "no descriptor identity changed while a reader was in flight");
        expect(!push || (desc.confirmed > 0 && desc.unconfirmed == 0), "the recorded pushes did not hold the declared identities");
    }
    if let Some((_, pass)) = &run_cache {
        problems.extend(cache::check(*pass, &report));
    }
    for p in &problems {
        println!("problem: {p}");
    }
    Ok(if problems.is_empty() { Outcome::Pass } else { Outcome::Fail })
}

/// Runs this command for one device in this process.
fn child(args: &Args) -> Res<Outcome> {
    let path = args.guest.clone().unwrap_or_else(|| GUEST2_EXE.into());
    let guest = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    // Guarded and resolved before anything is created; created here, so nothing already there is removed.
    let work = create_owned(&outside_source_tree(std::env::temp_dir(), PathRole::Overlay)?, "biscuit-slice7-load")?;
    let mut registry = biscuit_svc::registry(&biscuit_svc::SvcConfig::default()).map_err(|e| format!("registry: {e:?}"))?;
    biscuit_d3d12::register(&mut registry).map_err(|e| format!("register: {e:?}"))?;
    let process = biscuit_os::loader::install(registry, ProcessOptions { scratch: work.join("scratch"), trap_log: None, on_trap: None }).map_err(|e| format!("loader: {e}"))?;
    let (_, c) = select(&args.device)?.into_iter().next().ok_or("no device")?;
    println!("== {} ==", c.name);
    let outcome = run_device(args, &c, process, &guest, &work);
    let cleanup = remove_created(&work);
    let outcome = outcome?;
    cleanup?;
    Ok(outcome)
}

/// Creates a new directory `<prefix>-<pid>-<nanos>-<try>` under `parent` (guarded and resolved by the caller) and
/// returns it. `create_dir` fails on any existing entry, so a reused process id never adopts an old directory: the
/// caller owns exactly what this returns and removes only that.
fn create_owned(parent: &Path, prefix: &str) -> Res<std::path::PathBuf> {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    for attempt in 0..64 {
        let dir = parent.join(format!("{prefix}-{}-{nonce}-{attempt}", std::process::id()));
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", dir.display()).into()),
        }
    }
    Err(format!("{}: no free {prefix} name after 64 tries", parent.display()).into())
}

/// Removes `dir`, a directory this process created under a guarded root, only while it still resolves to itself.
fn remove_created(dir: &Path) -> Res<()> {
    if dir.canonicalize()? != dir {
        return Err(format!("{} resolved to a different path: not removed", dir.display()).into());
    }
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

/// One device: one child, or a cold and a warm child over one cache directory (`--two-pass`).
fn device(args: &Args, index: usize) -> Res<Outcome> {
    if !args.two_pass {
        return spawn(args, index, None);
    }
    // The source-tree guard resolves the root before anything is created (the frontend refuses the same path later,
    // which would be too late for `device-N`).
    let Some(dir) = &args.cache_dir else {
        // A root this run creates itself (never one already there): the only directory it removes.
        let root = create_owned(&outside_source_tree(std::env::temp_dir(), PathRole::Cache)?, "biscuit-slice7-cache")?;
        let outcome = passes(args, index, &root.join(format!("device-{index}")));
        let cleanup = remove_created(&root);
        let outcome = outcome?;
        cleanup?;
        return Ok(outcome);
    };
    let root = outside_source_tree(dir, PathRole::Cache).map_err(|e| format!("--cache-dir {}: {e}", dir.display()))?;
    passes(args, index, &root.join(format!("device-{index}")))
}

/// The cold and the warm child over `dir`, which must be empty or absent.
fn passes(args: &Args, index: usize, dir: &Path) -> Res<Outcome> {
    // Never emptied here: whatever is already there is the caller's.
    if dir.exists() && std::fs::read_dir(dir)?.next().is_some() {
        return Err(format!("{} is not empty: the cold pass needs an empty cache", dir.display()).into());
    }
    std::fs::create_dir_all(dir)?;
    let mut outcome = Outcome::Pass;
    for pass in [cache::Pass::Cold, cache::Pass::Warm] {
        println!("-- {} pass over {} --", pass.name(), dir.display());
        outcome = spawn(args, index, Some((dir, pass)))?;
        if outcome != Outcome::Pass {
            break;
        }
    }
    Ok(outcome)
}

/// One device in a child process, under the validation layer when asked, and the verdict on its output.
fn spawn(args: &Args, index: usize, cache_pass: Option<(&std::path::Path, cache::Pass)>) -> Res<Outcome> {
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    if let Some(i) = argv.iter().position(|a| a == "--device") {
        argv.drain(i..(i + 2).min(argv.len()));
    }
    argv.extend(["--device".into(), index.to_string()]);
    let mut cmd = std::process::Command::new(std::env::current_exe()?);
    cmd.args(argv).env(CHILD, "1").env("VK_LOADER_LAYERS_DISABLE", "~implicit~").env_remove(cache::DIR).env_remove(cache::PASS);
    if let Some((dir, pass)) = cache_pass {
        cmd.env(cache::DIR, dir).env(cache::PASS, pass.name());
    }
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
                    Plant::SkipAliasBarrier => hazard > 0,
                    Plant::QfotDropRelease => unmatched,
                    _ => false,
                };
            let witnessed = if p == Plant::QfotDropRelease {
                let dropped_release = text.lines().filter_map(|line| {
                    line.strip_prefix("plant-qfot-drop-release: ")?.strip_suffix(" barrier recordings dropped")?.parse::<u64>().ok()
                }).any(|count| count > 0);
                dropped_release && layer
            } else {
                child || layer
            };
            let seen = exercised && matches!(status, Some(1 | 3)) && witnessed;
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
        let o = device(args, index)?;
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
