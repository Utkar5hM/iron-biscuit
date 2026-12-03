//! `biscuit`: the guest command line (spec 24 A2, A3).
//!
//! - `biscuit inspect <guest-dir|exe>`: one header line (machine, optional header magic, image size), then the
//!   `dll,kind,symbol,coverage` CSV and totals line of `biscuit-inspect`. The file is read as bytes, never mapped or
//!   run. Coverage is against the services registry and the two `biscuit_d3d12.dll` exports.
//! - `biscuit run <guest-dir> --overlay <dir> [--device <sel>]`: boots the guest (`run.rs`).
//!
//! A guest directory holds exactly one `.exe`. Exit codes: 0 done (for `run`, the guest's entry returned and its code
//! is on the `exited` line), 2 usage, I/O, parse or host error; a trap ends the process with `TRAP_EXIT`.

mod run;

use biscuit_os::Registry;
use biscuit_os::loader::inspect;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Command result type.
pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "usage: biscuit inspect <guest-dir|exe>
       biscuit run <guest-dir> --overlay <dir> [--device <rtx|amd|index|name|uuid>]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.split_first() {
        Some((cmd, rest)) if cmd == "inspect" => inspect(rest),
        Some((cmd, rest)) if cmd == "run" => run::run(rest),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("biscuit: {e}");
            ExitCode::from(2)
        }
    }
}

/// The one `.exe` of a guest directory, or `path` itself when it is a file.
fn guest_exe(path: &Path) -> Res<PathBuf> {
    if !path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let is_exe = |p: &PathBuf| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe"));
    let mut exes = std::fs::read_dir(path)?.filter_map(|e| e.ok().map(|e| e.path())).filter(is_exe);
    match (exes.next(), exes.next()) {
        (Some(exe), None) => Ok(exe),
        (None, _) => Err(format!("{}: no .exe in the guest directory", path.display()).into()),
        _ => Err(format!("{}: more than one .exe in the guest directory", path.display()).into()),
    }
}

/// Reads and parses the guest image.
fn parse(exe: &Path) -> Res<(Vec<u8>, inspect::ImportReport)> {
    let bytes = std::fs::read(exe).map_err(|e| format!("{}: {e}", exe.display()))?;
    let report = inspect::imports(&bytes).map_err(|e| format!("{}: not a loadable PE32+ image: {e:?}", exe.display()))?;
    Ok((bytes, report))
}

/// The services registry over `cfg` plus the `biscuit_d3d12.dll` exports.
fn registry(cfg: &biscuit_svc::SvcConfig) -> Res<Registry> {
    let mut reg = biscuit_svc::registry(cfg).map_err(|e| format!("registry: {e:?}"))?;
    biscuit_d3d12::register(&mut reg).map_err(|e| format!("register: {e:?}"))?;
    Ok(reg)
}

fn inspect(args: &[String]) -> Res<()> {
    let [path] = args else { return Err(USAGE.into()) };
    let exe = guest_exe(Path::new(path))?;
    let (_, report) = parse(&exe)?;
    // `inspect::imports` refuses any other machine or optional header magic.
    println!("image machine=0x8664 (x64) magic=0x20b (PE32+) size={:#x} file={}", report.image_size, exe.display());
    println!("dll,kind,symbol,coverage");
    // `inspect` never runs guest code, so the default save root is never touched.
    println!("{}", inspect::audit(&report, &registry(&biscuit_svc::SvcConfig::default())?));
    Ok(())
}
