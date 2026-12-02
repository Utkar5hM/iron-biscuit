//! `biscuit-inspect <path> [--deny-trap]`: static import audit of a PE32+ file against the full services registry
//! (spec 17 §4.5). The file is read as bytes, never mapped as an image, executed or written.
//!
//! Prints `dll,kind,symbol,coverage` CSV rows, then one totals line. Exit 0: audited; 1: `--deny-trap` and at least
//! one `trap` row; 2: usage, I/O or parse error. R4: the project never runs it on a proprietary executable and its
//! output is never a provenance source.

use biscuit_os::loader::inspect::{self, ImportKind};
use biscuit_os::{Coverage, ExportKey};
use std::process::ExitCode;

const USAGE: &str = "usage: biscuit-inspect <path> [--deny-trap]";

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
        let kind = match row.kind {
            ImportKind::Static => "static",
            ImportKind::Delay => "delay",
        };
        let symbol = match &row.key {
            ExportKey::Name(n) => n.to_string(),
            ExportKey::Ordinal(o) => format!("#{o}"),
        };
        let (i, coverage) = match row.coverage {
            Coverage::Shim => (0, "shim"),
            Coverage::Forward => (1, "forward"),
            Coverage::Trap => (2, "trap"),
        };
        totals[i] += 1;
        println!("{},{kind},{symbol},{coverage}", row.dll);
    }
    let [shim, forward, trap] = totals;
    println!("total={} shim={shim} forward={forward} trap={trap}", audit.rows.len());
    if deny_trap && trap > 0 { ExitCode::from(1) } else { ExitCode::SUCCESS }
}
