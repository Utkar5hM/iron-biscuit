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
}

/// Result of parsing.
pub enum Cli {
    Run(Args),
    Help,
}

pub const USAGE: &str = "usage: slice8-load [--device <rtx|amd|index|name|uuid>] [--validate] [--guest PATH]
                   [--plant <corrupt-stream|source-tree-path|qfot-drop-release|swizzle-eq>] [--draws N]
defaults: every device in turn (the discrete GPU first), no validation layer
--validate   run under the Khronos validation layer with synchronization validation (implicit layers off)
--draws      the recording thread records N draws per R1 list instead of 3 (4 to 4096)
--plant      also accepted as --plant-<name>; qfot-drop-release implies --validate
MSAA parity (spec 21 §10 B4) is `slice4-load --mode parity8`: a clean run invokes it from this executable's directory.
exit codes: 0 clean pass; 1 failure, or a planted fault reported as PLANT DETECTED; 2 usage; 3 plant not detected";

/// Parses `argv` without the program name.
pub fn parse(mut argv: impl Iterator<Item = String>) -> Result<Cli, String> {
    let mut a = Args { validate: false, device: String::new(), guest: None, plant: None, draws: 0 };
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
                a.draws = value()?.parse().ok().filter(|n| (4..=biscuit_guests::slice8::MAX_DRAWS).contains(n)).ok_or("--draws needs a number from 4 to 4096")?;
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
    Ok(Cli::Run(a))
}
