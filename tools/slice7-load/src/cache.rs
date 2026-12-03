//! The two-pass persistent cache check (`--two-pass`; spec 19 §8, a second warm run). The parent runs each device twice
//! over one L1/L2 directory, cold then warm, each pass a process of its own; each pass is judged on its `Report`.
//!
//! - L1 (lifts): the cold pass lifts and reads nothing from disk; the warm pass reads from disk and lifts nothing.
//! - L2 (`VkPipelineCache`): the warm pass loads the bytes the cold pass saved. A load is not a hit: `Report` has no
//!   pipeline cache hit or miss count, so "0 PSO misses on a second warm run" is not asserted.

use biscuit_d3d12::rt::Report;
use std::path::PathBuf;

/// A child's cache directory.
pub const DIR: &str = "BISCUIT_SLICE7_CACHE";
/// A child's pass: [`Pass::name`].
pub const PASS: &str = "BISCUIT_SLICE7_PASS";

/// Which pass over the directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Cold,
    Warm,
}

impl Pass {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Warm => "warm",
        }
    }
}

/// This child's cache directory and pass, when its parent runs two passes.
pub fn from_env() -> Option<(PathBuf, Pass)> {
    let dir = std::env::var_os(DIR)?;
    let pass = if std::env::var(PASS).is_ok_and(|p| p == Pass::Warm.name()) { Pass::Warm } else { Pass::Cold };
    Some((dir.into(), pass))
}

/// Prints one pass and returns what it fails.
pub fn check(pass: Pass, r: &Report) -> Vec<&'static str> {
    println!(
        "cache {} pass: l1_lifted {} l1_disk {} l1_memory {} pipelines_compiled {} l2_loaded_bytes {} (a load, not a hit); record_pso_waits {}",
        pass.name(),
        r.l1_lifted,
        r.l1_disk,
        r.l1_memory,
        r.pipelines_compiled,
        r.l2_loaded_bytes,
        r.record_pso_waits
    );
    let (ok, what) = match pass {
        Pass::Cold => ([r.l1_lifted > 0 && r.l1_disk == 0, r.l2_loaded_bytes == 0], ["the cold pass did not lift from an empty L1", "the cold pass loaded an L2 file"]),
        Pass::Warm => ([r.l1_lifted == 0 && r.l1_disk > 0, r.l2_loaded_bytes > 0], ["the warm pass lifted cold or read no L1 entry", "the warm pass loaded no L2 bytes"]),
    };
    let mut problems: Vec<&'static str> = what.into_iter().zip(ok).filter(|&(_, ok)| !ok).map(|(w, _)| w).collect();
    if r.pipelines_compiled == 0 {
        problems.push("no pipeline was built");
    }
    problems
}
