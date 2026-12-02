//! Hand-rolled command line (no dependencies), consistent with `slice4-load` and `slice5-load` (spec 15 §7).

use std::path::PathBuf;

/// Which GPU to run on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceSel {
    /// Every device (the swapchain needs one that can present).
    Auto,
    /// Position in the enumeration.
    Index(usize),
    /// `deviceUUID` as 32 lowercase hex digits.
    Uuid(String),
    /// The NVIDIA device.
    Nvidia,
    /// The AMD device.
    Amd,
    /// A case-insensitive part of the device name.
    Name(String),
}

/// Parsed arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Args {
    pub device: DeviceSel,
    pub guest: Option<PathBuf>,
    pub frames: u32,
    /// `--boots N`: run N one-process boots of the guest instead of the GPU pass.
    pub boots: Option<u32>,
    /// Internal: one boot in this process, one result line on stdout (the child of `--boots`).
    pub boot_once: bool,
    pub plant_drop_publish: bool,
    pub plant_drop_epoch: bool,
    pub no_swapchain: bool,
    pub validate: bool,
}

/// Result of parsing.
#[derive(Debug, PartialEq, Eq)]
pub enum Cli {
    Run(Args),
    List,
    Help,
}

/// Usage text.
pub const USAGE: &str = "usage: slice6-load [--device <index|uuid|nvidia|amd|name>] [--guest PATH] [--frames N] [--boots N]
                   [--plant-drop-publish] [--plant-drop-epoch] [--no-swapchain] [--validate] [--list]
defaults: --frames 120, the guest is the guest1.exe built with this executable, a presenting window unless --no-swapchain
--boots N      N boots of the guest, one fresh process each (no GPU): identical results, 0 traps, load time p50 / p99
--validate     re-run under the Khronos validation layer with synchronization validation (implicit layers off)
--plant-drop-publish   the guest's publish calls are accepted and dropped: the readback must detect it (exit 1)
--plant-drop-epoch     the submissions omit the bind-epoch wait while a bind is held back: the readback must detect it (exit 1)
a planted run that is NOT detected exits 3";

fn parse_device(s: &str) -> DeviceSel {
    let lower = s.to_ascii_lowercase();
    let uuid: String = lower.chars().filter(|&c| c != '-').collect();
    match lower.as_str() {
        "nvidia" | "rtx" => DeviceSel::Nvidia,
        "amd" => DeviceSel::Amd,
        _ if uuid.len() == 32 && uuid.bytes().all(|b| b.is_ascii_hexdigit()) => DeviceSel::Uuid(uuid),
        _ if !lower.is_empty() && lower.bytes().all(|b| b.is_ascii_digit()) => lower.parse().map_or(DeviceSel::Name(lower), DeviceSel::Index),
        _ => DeviceSel::Name(lower),
    }
}

/// Parses `args` (without the program name). Values may follow as `--flag value` or `--flag=value`.
pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Cli, String> {
    let mut a = Args {
        device: DeviceSel::Auto,
        guest: None,
        frames: 120,
        boots: None,
        boot_once: false,
        plant_drop_publish: false,
        plant_drop_epoch: false,
        no_swapchain: false,
        validate: false,
    };
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) => (f.to_string(), Some(v.to_string())),
            None => (arg, None),
        };
        let mut value = |name: &str| inline.clone().or_else(|| it.next()).ok_or_else(|| format!("{name} needs a value"));
        let boolean = matches!(flag.as_str(), "--plant-drop-publish" | "--plant-drop-epoch" | "--no-swapchain" | "--validate" | "--boot-once" | "--list");
        match flag.as_str() {
            "--device" => a.device = parse_device(&value("--device")?),
            "--guest" => a.guest = Some(PathBuf::from(value("--guest")?)),
            "--frames" => {
                let v = value("--frames")?;
                a.frames = v.parse().map_err(|_| format!("bad --frames `{v}`"))?;
            }
            "--boots" => {
                let v = value("--boots")?;
                a.boots = Some(v.parse().ok().filter(|n| *n > 0).ok_or_else(|| format!("bad --boots `{v}`"))?);
            }
            "--plant-drop-publish" => a.plant_drop_publish = true,
            "--plant-drop-epoch" => a.plant_drop_epoch = true,
            "--no-swapchain" => a.no_swapchain = true,
            "--validate" => a.validate = true,
            "--boot-once" => a.boot_once = true,
            "--list" => return Ok(Cli::List),
            "-h" | "--help" => return Ok(Cli::Help),
            _ => return Err(format!("unknown argument `{flag}`")),
        }
        if boolean && inline.is_some() {
            return Err(format!("{flag} takes no value"));
        }
    }
    if a.boots.is_some() && (a.plant_drop_publish || a.plant_drop_epoch) {
        return Err("the plants apply to the GPU run, not to --boots".into());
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
        let Ok(Cli::Run(a)) = p("") else { unreachable!("defaults parse") };
        assert_eq!((a.frames, a.boots, a.device.clone()), (120, None, DeviceSel::Auto));
        let Ok(Cli::Run(a)) = p("--device=nvidia --frames 5 --plant-drop-epoch --no-swapchain --guest c:/x/guest1.exe") else { unreachable!("flags parse") };
        assert!(a.plant_drop_epoch && a.no_swapchain && !a.plant_drop_publish);
        assert_eq!((a.device, a.frames, a.guest), (DeviceSel::Nvidia, 5, Some(PathBuf::from("c:/x/guest1.exe"))));
        assert!(matches!(p("--boots 100"), Ok(Cli::Run(Args { boots: Some(100), .. }))));
    }

    #[test]
    fn devices_and_errors() {
        assert_eq!(parse_device("1"), DeviceSel::Index(1));
        assert_eq!(parse_device("RTX"), DeviceSel::Nvidia);
        assert_eq!(parse_device("Radeon"), DeviceSel::Name("radeon".into()));
        assert!(p("--boots 0").is_err() && p("--boots x").is_err() && p("--frames").is_err() && p("--bogus").is_err());
        assert!(p("--validate=1").is_err() && p("--boots 3 --plant-drop-publish").is_err());
        assert_eq!(p("--help"), Ok(Cli::Help));
    }
}
