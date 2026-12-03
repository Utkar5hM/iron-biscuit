//! `biscuit-inspect <path> [--deny-trap]`: static import audit of a PE32+ file against the full services registry
//! (spec 17 §4.5) and the synthetic D3D12 import contract (spec 19 §5 C1).
//! The file is read as bytes, never mapped as an image, executed or written.
//!
//! Prints `dll,kind,symbol,coverage` CSV rows, then one totals line. Exit 0: audited; 1: `--deny-trap` and at least
//! one `trap` row; 2: usage, I/O or parse error. R4: the project never runs it on a proprietary executable and its
//! output is never a provenance source.
//! Slice 7 provenance annotations go to stderr so the CSV format remains stable.

use biscuit_os::loader::inspect;
use biscuit_os::{Coverage, ExportKey};
use std::process::ExitCode;

const USAGE: &str = "usage: biscuit-inspect <path> [--deny-trap]";

// Spec 19 C1 is an audit-only allowlist here. Runtime addresses come from
// biscuit_d3d12::register in the runner, keeping biscuit-svc independent of the frontend.
const SYNTHETIC_D3D12_DLL: &str = "biscuit_d3d12.dll";
const SYNTHETIC_D3D12_EXPORTS: &[&str] = &["BiscuitD3D12CreateDevice", "BiscuitD3D12Shutdown"];

// E1 names are evidenced only in source. Their binary ABI is unevidenced.
const XBOX_D3D12_NAMES: &[&str] = &[
    "D3D12XboxCreateDevice",
    "PresentX",
    "WaitFrameEventX",
    "ScheduleFrameEventX",
    "SetFrameIntervalX",
    "RegisterFrameEvents",
    "SuspendX",
    "ResumeX",
];

fn main() -> ExitCode {
    let mut path = None;
    let mut deny_trap = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--deny-trap" => deny_trap = true,
            _ if arg.starts_with('-') || path.is_some() => {
                eprintln!("biscuit-inspect: unexpected argument `{arg}`\n{USAGE}");
                return ExitCode::from(2);
            }
            _ => path = Some(arg),
        }
    }
    let Some(path) = path else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("biscuit-inspect: {path}: {e}");
            return ExitCode::from(2);
        }
    };
    let report = match inspect::imports(&bytes) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("biscuit-inspect: {path}: not a loadable PE32+ image: {e:?}");
            return ExitCode::from(2);
        }
    };
    let reg = match biscuit_svc::registry(&biscuit_svc::SvcConfig::default()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("biscuit-inspect: registry: {e:?}");
            return ExitCode::from(2);
        }
    };
    let audit = inspect::audit(&report, &reg);
    let mut totals = [0usize; 3];
    println!("dll,kind,symbol,coverage");
    for row in &audit.rows {
        let mut coverage = row.coverage;
        if let ExportKey::Name(name) = &row.key {
            if row.dll.as_ref() == SYNTHETIC_D3D12_DLL && SYNTHETIC_D3D12_EXPORTS.contains(&name.as_ref()) {
                coverage = Coverage::Shim;
                eprintln!("biscuit-inspect: {}!{} [synthetic D3D12 export]", row.dll, row.key);
            } else if coverage == Coverage::Trap && XBOX_D3D12_NAMES.contains(&name.as_ref()) {
                eprintln!("biscuit-inspect: {}!{} [unevidenced Xbox D3D12 binary ABI]", row.dll, row.key);
            }
        }
        let i = match coverage {
            Coverage::Shim => 0,
            Coverage::Forward => 1,
            Coverage::Trap => 2,
        };
        totals[i] += 1;
        println!("{},{},{},{coverage}", row.dll, row.kind, row.key);
    }
    let [shim, forward, trap] = totals;
    println!("total={} shim={shim} forward={forward} trap={trap}", audit.rows.len());
    if deny_trap && trap > 0 { ExitCode::from(1) } else { ExitCode::SUCCESS }
}
