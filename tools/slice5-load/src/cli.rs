//! Hand-rolled command line (no dependencies), consistent with `slice4-load` (spec 15 §7).

use std::path::PathBuf;

/// Which GPU to run on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceSel {
    /// Every device that can present.
    Auto,
    /// Position in the enumeration of qualifying devices.
    Index(usize),
    /// `deviceUUID` as 32 lowercase hex digits.
    Uuid(String),
    /// The NVIDIA device.
    Nvidia,
    /// The AMD device.
    Amd,
}

/// Gate to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Windowed swapchain, resizes, minimize / restore (check 9).
    Present,
    /// 256-pipeline storm (check 8).
    Storm,
    /// L1 and L2 corruption faults (check 10).
    CacheFaults,
    /// Warm lookup microbenchmark (check 7).
    WarmLookup,
    /// Every mode in turn.
    All,
}

/// Parsed arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Args {
    pub frames: u32,
    pub device: DeviceSel,
    pub validate: bool,
    pub cache_dir: Option<PathBuf>,
    pub mode: Mode,
    pub plant_wsi_semaphore: bool,
}

/// Result of parsing.
#[derive(Debug, PartialEq, Eq)]
pub enum Cli {
    Run(Args),
    Help,
}

/// Usage text.
pub const USAGE: &str = "usage: slice5-load [--device <index|uuid|nvidia|amd>] [--frames N] [--validate] [--cache-dir PATH]
                   [--mode <all|present|storm|cache-faults|warm-lookup>] [--plant-wsi-semaphore]
defaults: --frames 2000 --mode present, all devices that can present, a temporary cache directory
--cache-dir keeps the L1 and L2 files: a second run against it verifies the warm caches (spec 15 §7 check 11)
--plant-wsi-semaphore needs --validate and the present mode: the frame submit omits the acquire wait (check 13)";

fn parse_device(s: &str) -> Result<DeviceSel, String> {
    let lower = s.to_ascii_lowercase();
    let uuid: String = lower.chars().filter(|&c| c != '-').collect();
    Ok(match lower.as_str() {
        "nvidia" | "rtx" => DeviceSel::Nvidia,
        "amd" => DeviceSel::Amd,
        // A UUID first: 32 hex digits may all be decimal digits, which must not parse as an index.
        _ if uuid.len() == 32 && uuid.bytes().all(|b| b.is_ascii_hexdigit()) => DeviceSel::Uuid(uuid),
        _ if !lower.is_empty() && lower.bytes().all(|b| b.is_ascii_digit()) => {
            DeviceSel::Index(lower.parse().map_err(|_| format!("bad device index `{s}`"))?)
        }
        _ => return Err(format!("bad --device `{s}` (index, uuid, nvidia or amd)")),
    })
}

fn parse_mode(s: &str) -> Result<Mode, String> {
    match s {
        "present" => Ok(Mode::Present),
        "storm" => Ok(Mode::Storm),
        "cache-faults" => Ok(Mode::CacheFaults),
        "warm-lookup" => Ok(Mode::WarmLookup),
        "all" => Ok(Mode::All),
        _ => Err(format!("bad --mode `{s}` (all, present, storm, cache-faults or warm-lookup)")),
    }
}

/// Parses `args` (without the program name). Values may follow as `--flag value` or `--flag=value`.
pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Cli, String> {
    let mut a = Args { frames: 2000, device: DeviceSel::Auto, validate: false, cache_dir: None, mode: Mode::Present, plant_wsi_semaphore: false };
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) => (f.to_string(), Some(v.to_string())),
            None => (arg, None),
        };
        let mut value = |name: &str| inline.clone().or_else(|| it.next()).ok_or_else(|| format!("{name} needs a value"));
        match flag.as_str() {
            "--frames" => {
                let v = value("--frames")?;
                a.frames = v.parse().map_err(|_| format!("bad --frames `{v}`"))?;
            }
            "--device" => a.device = parse_device(&value("--device")?)?,
            "--mode" => a.mode = parse_mode(&value("--mode")?)?,
            "--cache-dir" => a.cache_dir = Some(PathBuf::from(value("--cache-dir")?)),
            "--validate" => a.validate = true,
            "--plant-wsi-semaphore" => a.plant_wsi_semaphore = true,
            "-h" | "--help" => return Ok(Cli::Help),
            _ => return Err(format!("unknown argument `{flag}`")),
        }
        if inline.is_some() && matches!(flag.as_str(), "--validate" | "--plant-wsi-semaphore") {
            return Err(format!("{flag} takes no value"));
        }
    }
    if a.plant_wsi_semaphore && !a.validate {
        return Err("--plant-wsi-semaphore needs --validate (nothing else observes the missing wait)".into());
    }
    if a.plant_wsi_semaphore && !matches!(a.mode, Mode::Present | Mode::All) {
        return Err("--plant-wsi-semaphore applies to the present mode".into());
    }
    Ok(Cli::Run(a))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Result<Cli, String> {
        parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn defaults_and_flags() {
        let want = Args { frames: 2000, device: DeviceSel::Auto, validate: false, cache_dir: None, mode: Mode::Present, plant_wsi_semaphore: false };
        assert_eq!(p(""), Ok(Cli::Run(want)));
        let want = Args {
            frames: 50,
            device: DeviceSel::Nvidia,
            validate: true,
            cache_dir: Some(PathBuf::from("c:/tmp/x")),
            mode: Mode::CacheFaults,
            plant_wsi_semaphore: false,
        };
        assert_eq!(p("--frames 50 --device=NVIDIA --validate --cache-dir c:/tmp/x --mode cache-faults"), Ok(Cli::Run(want)));
        let planted = p("--validate --plant-wsi-semaphore --mode all");
        assert!(matches!(planted, Ok(Cli::Run(Args { plant_wsi_semaphore: true, mode: Mode::All, .. }))));
    }

    #[test]
    fn devices_modes_and_errors() {
        assert_eq!(parse_device("1"), Ok(DeviceSel::Index(1)));
        assert_eq!(parse_device("AMD"), Ok(DeviceSel::Amd));
        assert_eq!(parse_device("00000000130000000000000000000000"), Ok(DeviceSel::Uuid("00000000130000000000000000000000".into())));
        assert_eq!(parse_device("00112233-4455-6677-8899-AABBCCDDEEFF"), Ok(DeviceSel::Uuid("00112233445566778899aabbccddeeff".into())));
        assert!(parse_device("geforce").is_err());
        for m in ["all", "present", "storm", "cache-faults", "warm-lookup"] {
            assert!(parse_mode(m).is_ok(), "{m}");
        }
        assert!(p("--frames").is_err() && p("--frames x").is_err() && p("--mode foo").is_err() && p("--bogus").is_err());
        assert!(p("--validate=1").is_err());
        assert!(p("--plant-wsi-semaphore").is_err(), "needs --validate");
        assert!(p("--validate --plant-wsi-semaphore --mode storm").is_err(), "present only");
        assert_eq!(p("--help"), Ok(Cli::Help));
    }
}
