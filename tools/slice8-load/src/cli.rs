//! Hand-rolled command line (no dependencies), consistent with `slice7-load`.

use std::path::PathBuf;

/// The planted faults of spec 21 §8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    CorruptStream,
    SourceTreePath,
    QfotDropRelease,
    SwizzleEq,
}

impl Plant {
    pub fn name(self) -> &'static str {
        match self {
            Self::CorruptStream => "plant-corrupt-stream",
            Self::SourceTreePath => "plant-source-tree-path",
            Self::QfotDropRelease => "plant-qfot-drop-release",
            Self::SwizzleEq => "plant-swizzle-eq",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        let s = s.strip_prefix("plant-").unwrap_or(s);
        [Self::CorruptStream, Self::SourceTreePath, Self::QfotDropRelease, Self::SwizzleEq].into_iter().find(|p| p.name().strip_prefix("plant-") == Some(s))
    }
}

/// Parsed arguments.
#[derive(Clone, Debug)]
pub struct Args {
    pub validate: bool,
    /// `rtx`, `amd`, part of a device name, a position, a UUID, or empty for every device in turn.
    pub device: String,
    pub guest: Option<PathBuf>,
    pub plant: Option<Plant>,
    /// Draws per R1 list (0: the guest's default).
    pub draws: u32,
    /// `--gate-r1`: the spec 21 R1 gate run ([`GATE_DRAWS`] draws per list, layers off, no plant).
    pub gate_r1: bool,
    /// `--profile`: sample every thread while the guest runs and print the hottest frames (spec 24 B2).
    pub profile: bool,
}

/// Draws per list of the spec 21 R1 gate workload (owner amendment R1a).
pub const GATE_DRAWS: u32 = 1000;

/// Result of parsing.
pub enum Cli {
    Run(Args),
    Help,
}

pub const USAGE: &str = "usage: slice8-load [--device <rtx|amd|index|name|uuid>] [--validate] [--guest PATH]
                   [--plant <corrupt-stream|source-tree-path|qfot-drop-release|swizzle-eq>] [--draws N] [--gate-r1] [--profile]
defaults: every device in turn (the discrete GPU first), no validation layer
--validate   run under the Khronos validation layer with synchronization validation (implicit layers off)
--draws      the recording thread records N draws per R1 list instead of 3 (4 to 16384)
--gate-r1    the spec 21 R1 gate run (R1a): implies --draws 1000, layers off, no plant; fails unless every draw list
             recorded 1,000 draws, no sample is missing and the record p50 is at most 250 ns/draw. Without it the
             record times (3 draws per list by default) are reported, not gated
--profile    sample every thread every 250 us while the guest runs and print the hottest frames (report only)
--plant      also accepted as --plant-<name>; qfot-drop-release implies --validate
MSAA parity (spec 21 §10 B4) is `slice4-load --mode parity8`: a clean run invokes it from this executable's directory.
exit codes: 0 clean pass; 1 failure, or a planted fault reported as PLANT DETECTED; 2 usage; 3 plant not detected";

/// Parses `argv` without the program name.
pub fn parse(mut argv: impl Iterator<Item = String>) -> Result<Cli, String> {
    let mut a = Args { validate: false, device: String::new(), guest: None, plant: None, draws: 0, gate_r1: false, profile: false };
    while let Some(arg) = argv.next() {
        let mut value = || argv.next().ok_or(format!("{arg} needs a value"));
        let plant = match arg.as_str() {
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
            "--draws" => {
                a.draws = value()?.parse().ok().filter(|n| (4..=biscuit_guests::slice8::MAX_DRAWS).contains(n)).ok_or("--draws needs a number from 4 to 16384")?;
                continue;
            }
            "--gate-r1" => {
                a.gate_r1 = true;
                continue;
            }
            "--profile" => {
                a.profile = true;
                continue;
            }
            "--help" | "-h" => return Ok(Cli::Help),
            "--plant" => value()?,
            other => other.strip_prefix("--plant-").ok_or_else(|| format!("unknown argument `{other}`"))?.to_owned(),
        };
        let plant = Plant::parse(&plant).ok_or_else(|| format!("unknown plant `{plant}`"))?;
        if a.plant.replace(plant).is_some() {
            return Err("one plant per run".into());
        }
    }
    a.validate |= a.plant == Some(Plant::QfotDropRelease);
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
