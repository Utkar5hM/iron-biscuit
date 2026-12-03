//! The two-pass persistent cache check (`--two-pass`; spec 19 §8, "0 PSO misses on a second warm run"). The parent runs
//! each device twice over one L1/L2 directory, cold then warm, each pass a process of its own; each pass is judged on
//! its `Report`.
//!
//! - L1 (lifts): the cold pass lifts and reads nothing from disk; the warm pass reads from disk and lifts nothing.
//! - L2 (`VkPipelineCache`): the cold pass starts with no file and writes one at uninstall; the warm pass loads it.
//!   Loaded bytes are not hits: a warm PSO hit is only the driver's own creation feedback (Vulkan 1.3 core), `VALID`
//!   with `APPLICATION_PIPELINE_CACHE_HIT`. Every warm creation must report exactly that: a creation without valid
//!   feedback leaves the hit unproven and fails, and a valid creation without the hit bit is a warm miss and fails.
//!   The cold pass's feedback is reported only (a repeated description may hit the cache within one run).

use biscuit_d3d12::rt::Report;
use biscuit_gpu::L2Status;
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
pub fn check(pass: Pass, r: &Report) -> Vec<String> {
    let f = r.feedback;
    println!(
        "cache {} pass: l1_lifted {} l1_disk {} l1_memory {}; L2 {:?}, {} saves, {} save errors; pipelines_compiled {}; creation feedback hit {} miss {} unknown {}; record_pso_waits {}",
        pass.name(),
        r.l1_lifted,
        r.l1_disk,
        r.l1_memory,
        r.l2_status,
        r.l2_saves,
        r.l2_save_errors,
        r.pipelines_compiled,
        f.hits,
        f.misses,
        f.unknown,
        r.record_pso_waits
    );
    let mut problems = Vec::new();
    let mut expect = |ok: bool, what: String| {
        if !ok {
            problems.push(what);
        }
    };
    let built = r.pipelines_compiled;
    expect(built > 0, "no pipeline was built".into());
    expect(f.hits + f.misses + f.unknown == built, format!("creation feedback covers {} of {built} built pipelines", f.hits + f.misses + f.unknown));
    expect(
        r.l2_saves > 0 && r.l2_save_errors == 0,
        format!("the L2 file was not written cleanly ({} saves, {} errors): the next pass cannot load it", r.l2_saves, r.l2_save_errors),
    );
    match pass {
        Pass::Cold => {
            expect(r.l1_lifted > 0 && r.l1_disk == 0, "the cold pass did not lift from an empty L1".into());
            expect(r.l2_status == L2Status::Cold, format!("the cold pass found an L2 file: {:?}", r.l2_status));
        }
        Pass::Warm => {
            expect(r.l1_lifted == 0 && r.l1_disk > 0, "the warm pass lifted cold or read no L1 entry".into());
            expect(matches!(r.l2_status, L2Status::Loaded(n) if n > 0), format!("the warm pass loaded no L2 bytes: {:?}", r.l2_status));
            expect(f.unknown == 0, format!("the driver gave no valid creation feedback for {} of {built} warm creations: warm hits unproven", f.unknown));
            expect(f.misses == 0, format!("{} of {built} warm creations reported valid feedback without the application-cache hit bit (warm PSO misses)", f.misses));
            expect(r.record_pso_waits == 0, format!("{} warm draws or dispatches found their pipeline pending (spec 21 R5)", r.record_pso_waits));
        }
    }
    problems
}
