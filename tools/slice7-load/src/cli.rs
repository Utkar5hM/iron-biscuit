//! Hand-rolled command line (no dependencies), consistent with `slice6-load`.

use biscuit_guests::slice7::MAX_DRAWS;
use std::path::PathBuf;

/// The planted faults of spec 19 §7.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    DropPublish,
    SkipAliasBarrier,
    QfotDropRelease,
    ThirdQueue,
    DescInPlace,
    ComSlot,
}

impl Plant {
    pub fn name(self) -> &'static str {
        match self {
            Self::DropPublish => "plant-drop-publish",
            Self::SkipAliasBarrier => "plant-skip-alias-barrier",
            Self::QfotDropRelease => "plant-qfot-drop-release",
            Self::ThirdQueue => "plant-third-queue",
            Self::DescInPlace => "plant-desc-inplace",
            Self::ComSlot => "plant-com-slot",
        }
    }
}

/// Descriptor backend choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Heap where the device has `VK_EXT_descriptor_heap`, else push.
    Auto,
    Heap,
    Push,
}

/// Parsed arguments.
#[derive(Clone, Debug)]
pub struct Args {
    pub frames: u32,
    pub swapchain: bool,
    pub backend: Backend,
    pub validate: bool,
    /// Part of a device name (`nvidia`, `amd`, ...), a position, or empty for every device in turn.
    pub device: String,
    pub guest: Option<PathBuf>,
    pub plant: Option<Plant>,
    /// Run each device twice over one persistent cache directory, cold then warm.
    pub two_pass: bool,
    /// That directory (kept); a temporary one otherwise.
    pub cache_dir: Option<PathBuf>,
    /// Bracket every submission on the DIRECT host queue with GPU timestamps (layers off, no plant).
    pub gpu_time: bool,
    /// Draws each recording thread records per list (0: the scene's three).
    pub draws: u32,
    /// `--gate-r1`: the spec 21 R1 gate run ([`GATE_DRAWS`] draws per list, layers off, no plant).
    pub gate_r1: bool,
    /// `--fence-latency`: after the frames, time the three fence wait paths (spec 24 H0 item 4).
    pub fence_latency: bool,
    /// `--profile`: sample every thread while the guest runs and print the hottest frames (spec 24 B2).
    pub profile: bool,
}

/// Draws per list of the spec 21 R1 gate workload (owner amendment R1a).
pub const GATE_DRAWS: u32 = 1000;

/// Result of parsing.
pub enum Cli {
    Run(Args),
    List,
    Help,
}

pub const USAGE: &str = "usage: slice7-load [--frames N] [--no-swapchain] [--backend heap|push] [--coherency staged]
                   [--device <index|nvidia|amd|name>] [--guest PATH] [--validate] [--list]
                   [--two-pass [--cache-dir PATH]] [--gpu-time] [--draws N] [--gate-r1] [--fence-latency] [--profile]
                   [--plant-drop-publish | --plant-skip-alias-barrier | --plant-qfot-drop-release |
                    --plant-third-queue | --plant-desc-inplace | --plant-com-slot]
defaults: --frames 2000, presenting through a window, heap backend where the device has the extension, every device
--coherency  guest-view publishes are staged on every device; `device` is refused (no device-coherent view path)
--validate   re-run under the Khronos validation layer with synchronization validation (implicit layers off) and the
             device shim with its causal trackers
--two-pass   each device runs twice over one L1/L2 cache directory, cold then warm (clean runs only); with
             --cache-dir the directory is kept and its per-device subdirectory must be empty
--gpu-time   layers-off measurement: a harness shim brackets each vkQueueSubmit2 on the DIRECT host queue with GPU
             timestamps (the production path has no timestamp); this run's submit CPU times include the shim
--draws      each recording thread records N draws per list instead of 3 (4 to 16384): the scene's three, then repeats
             of them with both root constant buffers rebound before every draw; the frame is unchanged (depth test)
--gate-r1    the spec 21 R1 gate run (R1a): implies --draws 1000, layers off, no plant; fails unless every list
             recorded 1,000 draws and the record p50 is at most 250 ns/draw. Without it the record times (3 draws per
             list by default, the Gate 7 workload) are reported, not gated
--fence-latency after the frames, the last COPY list is submitted 500 times per fence wait path (GetCompletedValue
             polled, SetEventOnCompletion blocking, SetEventOnCompletion with an event), the paths taking turns; each
             is timed from ExecuteCommandLists to the waiter's return (report only)
--profile    sample every thread every 250 us while the guest runs (a harness profiler: suspend, read the
             instruction pointer, resume) and print the hottest inline-aware frames (report only)
clean layers-off runs also count the steady-state calls (frame 200 on) to vkAllocateMemory, vkCreateBuffer,
vkCreateImage, vkAllocateCommandBuffers and vkCreateDescriptorPool through a harness device-table shim (spec 24 H0)
a clean run fails when any telemetry sample of a list or a frame is missing (R1 is computed over complete samples)
exit codes: 0 clean pass; 1 failure, or a planted fault reported as PLANT DETECTED; 2 usage; 3 plant not detected;
            4 plant blocked (the core has no hook for it)";

/// Parses `argv` without the program name.
pub fn parse(mut argv: impl Iterator<Item = String>) -> Result<Cli, String> {
    let mut a = Args {
        frames: 2000,
        swapchain: true,
        backend: Backend::Auto,
        validate: false,
        device: String::new(),
        guest: None,
        plant: None,
        two_pass: false,
        cache_dir: None,
        gpu_time: false,
        draws: 0,
        gate_r1: false,
        fence_latency: false,
        profile: false,
    };
    while let Some(arg) = argv.next() {
        let mut value = || argv.next().ok_or(format!("{arg} needs a value"));
        let plant = match arg.as_str() {
            "--frames" => {
                a.frames = value()?.parse().ok().filter(|&n| n > 0).ok_or("--frames needs a positive number")?;
                continue;
            }
            "--no-swapchain" => {
                a.swapchain = false;
                continue;
            }
            "--backend" => {
                a.backend = match value()?.as_str() {
                    "heap" => Backend::Heap,
                    "push" => Backend::Push,
                    other => return Err(format!("unknown backend `{other}`")),
                };
                continue;
            }
            "--coherency" => {
                // Guest views are CPU sections separate from the window's GPU pages: every publish is a staged copy,
                // whatever `Device::coherency()` reports. `device` would claim a path that does not exist.
                match value()?.as_str() {
                    "staged" => {}
                    "device" => return Err("--coherency device is refused: guest-view publishes are staged on every device".into()),
                    other => return Err(format!("unknown coherency `{other}`")),
                }
                continue;
            }
            "--device" => {
                a.device = value()?.to_ascii_lowercase();
                continue;
            }
            "--guest" => {
                a.guest = Some(value()?.into());
                continue;
            }
            "--validate" => {
                a.validate = true;
                continue;
            }
            "--two-pass" => {
                a.two_pass = true;
                continue;
            }
            "--cache-dir" => {
                a.cache_dir = Some(value()?.into());
                continue;
            }
            "--gpu-time" => {
                a.gpu_time = true;
                continue;
            }
            "--draws" => {
                a.draws = value()?.parse().ok().filter(|n| (4..=MAX_DRAWS).contains(n)).ok_or("--draws needs a number from 4 to 16384")?;
                continue;
            }
            "--gate-r1" => {
                a.gate_r1 = true;
                continue;
            }
            "--fence-latency" => {
                a.fence_latency = true;
                continue;
            }
            "--profile" => {
                a.profile = true;
                continue;
            }
            "--list" => return Ok(Cli::List),
            "--help" | "-h" => return Ok(Cli::Help),
            "--plant-drop-publish" => Plant::DropPublish,
            "--plant-skip-alias-barrier" => Plant::SkipAliasBarrier,
            "--plant-qfot-drop-release" => Plant::QfotDropRelease,
            "--plant-third-queue" => Plant::ThirdQueue,
            "--plant-desc-inplace" => Plant::DescInPlace,
            "--plant-com-slot" => Plant::ComSlot,
            other => return Err(format!("unknown argument `{other}`")),
        };
        if a.plant.replace(plant).is_some() {
            return Err("one plant per run".into());
        }
    }
    // These run under the validation layer and the shim with its causal trackers.
    if matches!(a.plant, Some(Plant::SkipAliasBarrier | Plant::QfotDropRelease | Plant::ThirdQueue | Plant::DescInPlace)) {
        a.validate = true;
    }
    if a.two_pass && a.plant.is_some() {
        return Err("--two-pass runs clean passes only".into());
    }
    if a.gpu_time && (a.validate || a.plant.is_some()) {
        return Err("--gpu-time measures layers-off clean runs only".into());
    }
    if a.cache_dir.is_some() && !a.two_pass {
        return Err("--cache-dir needs --two-pass".into());
    }
    if a.gate_r1 {
        if a.validate || a.plant.is_some() {
            return Err("--gate-r1 is a layers-off clean run".into());
        }
        if a.draws != 0 && a.draws != GATE_DRAWS {
            return Err(format!("--gate-r1 records {GATE_DRAWS} draws per list"));
        }
        a.draws = GATE_DRAWS;
    }
    Ok(Cli::Run(a))
}
