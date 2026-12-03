//! Hand-rolled command line (no dependencies), consistent with `slice6-load`.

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
}

/// Result of parsing.
pub enum Cli {
    Run(Args),
    List,
    Help,
}

pub const USAGE: &str = "usage: slice7-load [--frames N] [--no-swapchain] [--backend heap|push] [--coherency staged]
                   [--device <index|nvidia|amd|name>] [--guest PATH] [--validate] [--list]
                   [--plant-drop-publish | --plant-skip-alias-barrier | --plant-qfot-drop-release |
                    --plant-third-queue | --plant-desc-inplace | --plant-com-slot]
defaults: --frames 2000, presenting through a window, heap backend where the device has the extension, every device
--coherency  guest-view publishes are staged on every device; `device` is refused (no device-coherent view path)
--validate   re-run under the Khronos validation layer with synchronization validation (implicit layers off)
exit codes: 0 clean pass; 1 failure, or a planted fault reported as PLANT DETECTED; 2 usage; 3 plant not detected;
            4 plant blocked (the core has no hook for it)";

/// Parses `argv` without the program name.
pub fn parse(mut argv: impl Iterator<Item = String>) -> Result<Cli, String> {
    let mut a = Args { frames: 2000, swapchain: true, backend: Backend::Auto, validate: false, device: String::new(), guest: None, plant: None };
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
    // These run under the validation layer (and the shim's causal alias detector).
    if matches!(a.plant, Some(Plant::SkipAliasBarrier | Plant::QfotDropRelease | Plant::ThirdQueue)) {
        a.validate = true;
    }
    // Only the heap backend renames slots: the push backend resolves descriptors at record time.
    if a.plant == Some(Plant::DescInPlace) {
        if a.backend == Backend::Push {
            return Err("--plant-desc-inplace needs the heap backend".into());
        }
        a.backend = Backend::Heap;
    }
    Ok(Cli::Run(a))
}
