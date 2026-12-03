//! Hand-rolled command line (no dependencies).

/// Which GPU to run on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceSel {
    /// Every usable device.
    Auto,
    /// Position in `vkEnumeratePhysicalDevices` order.
    Index(usize),
    /// `deviceUUID` as 32 lowercase hex digits.
    Uuid(String),
    /// The NVIDIA device.
    Rtx,
    /// The AMD device.
    Amd,
}

/// Gate to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// GPU detile == CPU `tile::detile` (T1).
    Parity,
    /// T1 over the spec 21 §6 rows (1 B / 2 B, `Z_X`, 3D, MSAA) on the detiled buffer (not part of `all`).
    Parity8,
    /// End-to-end frames, RT_A == RT_B.
    Render,
    /// Stage 4D tables.
    Bench,
    /// Slab image allocator, image shapes and root layouts under validation (not part of `all`).
    Alloc,
    /// All of the above.
    All,
}

/// Parsed arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Args {
    pub frames: u32,
    pub device: DeviceSel,
    pub validate: bool,
    pub async_queue: bool,
    pub mode: Mode,
    pub plant_transfer_hazard: bool,
    pub plant_staging_reuse: bool,
    pub plant_bad_swizzle: bool,
    pub plant_sample_swap: bool,
}

/// Result of parsing.
#[derive(Debug, PartialEq, Eq)]
pub enum Cli {
    Run(Args),
    Help,
}

/// Usage text.
pub const USAGE: &str = "usage: slice4-load [--frames N] [--device <uuid|index|rtx|amd>] [--validate] [--async-queue]
                   [--mode <parity|parity8|render|bench|alloc|all>] [--plant-transfer-hazard] [--plant-staging-reuse]
                   [--plant-bad-swizzle] [--plant-sample-swap (with --mode parity8 only)]
defaults: --frames 2000 --mode all, all devices";

fn parse_device(s: &str) -> Result<DeviceSel, String> {
    let lower = s.to_ascii_lowercase();
    let uuid: String = lower.chars().filter(|&c| c != '-').collect();
    Ok(match lower.as_str() {
        "rtx" => DeviceSel::Rtx,
        "amd" => DeviceSel::Amd,
        // A UUID first: 32 hex digits may all be decimal digits, which must not parse as an index.
        _ if uuid.len() == 32 && uuid.bytes().all(|b| b.is_ascii_hexdigit()) => DeviceSel::Uuid(uuid),
        _ if lower.bytes().all(|b| b.is_ascii_digit()) && !lower.is_empty() => {
            DeviceSel::Index(lower.parse().map_err(|_| format!("bad device index `{s}`"))?)
        }
        _ => return Err(format!("bad --device `{s}` (uuid, index, rtx or amd)")),
    })
}

fn parse_mode(s: &str) -> Result<Mode, String> {
    match s {
        "parity" => Ok(Mode::Parity),
        "parity8" => Ok(Mode::Parity8),
        "render" => Ok(Mode::Render),
        "bench" => Ok(Mode::Bench),
        "alloc" => Ok(Mode::Alloc),
        "all" => Ok(Mode::All),
        _ => Err(format!("bad --mode `{s}` (parity, parity8, render, bench, alloc or all)")),
    }
}

/// Parses `args` (without the program name). Values may follow as `--flag value` or `--flag=value`.
pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Cli, String> {
    let mut a = Args {
        frames: 2000,
        device: DeviceSel::Auto,
        validate: false,
        async_queue: false,
        mode: Mode::All,
        plant_transfer_hazard: false,
        plant_staging_reuse: false,
        plant_bad_swizzle: false,
        plant_sample_swap: false,
    };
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
            "--validate" => a.validate = true,
            "--async-queue" => a.async_queue = true,
            "--plant-transfer-hazard" => a.plant_transfer_hazard = true,
            "--plant-staging-reuse" => a.plant_staging_reuse = true,
            "--plant-bad-swizzle" => a.plant_bad_swizzle = true,
            "--plant-sample-swap" => a.plant_sample_swap = true,
            "-h" | "--help" => return Ok(Cli::Help),
            _ => return Err(format!("unknown argument `{flag}`")),
        }
        if inline.is_some() && matches!(flag.as_str(), "--validate" | "--async-queue" | "--plant-transfer-hazard" | "--plant-staging-reuse" | "--plant-bad-swizzle" | "--plant-sample-swap") {
            return Err(format!("{flag} takes no value"));
        }
    }
    if a.plant_sample_swap && a.mode != Mode::Parity8 {
        return Err("--plant-sample-swap needs --mode parity8".into());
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
        let d = match p("") {
            Ok(Cli::Run(d)) => d,
            other => return assert_eq!(other, Ok(Cli::Help), "empty command line must run with defaults"),
        };
        assert_eq!((d.frames, d.device, d.mode, d.validate), (2000, DeviceSel::Auto, Mode::All, false));
        let want = Args {
            frames: 50,
            device: DeviceSel::Rtx,
            validate: true,
            async_queue: true,
            mode: Mode::Render,
            plant_transfer_hazard: true,
            plant_staging_reuse: true,
            plant_bad_swizzle: true,
            plant_sample_swap: false,
        };
        let line = "--frames 50 --device=RTX --validate --async-queue --mode render --plant-transfer-hazard --plant-staging-reuse --plant-bad-swizzle";
        assert_eq!(p(line), Ok(Cli::Run(want)));
    }

    #[test]
    fn devices_and_errors() {
        assert_eq!(parse_device("1"), Ok(DeviceSel::Index(1)));
        assert_eq!(parse_device("AMD"), Ok(DeviceSel::Amd));
        let u = "00112233-4455-6677-8899-AABBCCDDEEFF";
        assert_eq!(parse_device(u), Ok(DeviceSel::Uuid("00112233445566778899aabbccddeeff".into())));
        // The AMD iGPU's UUID is all decimal digits: still a UUID, not an index.
        assert_eq!(parse_device("00000000130000000000000000000000"), Ok(DeviceSel::Uuid("00000000130000000000000000000000".into())));
        assert!(parse_device("nvidia").is_err());
        assert!(p("--frames").is_err() && p("--frames x").is_err() && p("--mode foo").is_err());
        assert!(p("--bogus").is_err() && p("--validate=1").is_err());
        assert_eq!(p("--help"), Ok(Cli::Help));
        assert!(matches!(p("--mode parity8"), Ok(Cli::Run(Args { mode: Mode::Parity8, .. }))));
        assert!(matches!(p("--plant-sample-swap --mode parity8"), Ok(Cli::Run(Args { plant_sample_swap: true, .. }))));
        assert!(p("--plant-sample-swap").is_err() && p("--mode render --plant-sample-swap").is_err());
    }
}
