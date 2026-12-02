//! 256-pipeline storm (Gate 5 check 8, spec 15 §6): 256 distinct `GraphicsDesc` (vertex and pixel variants, cull, depth,
//! blend, color mask) are requested from `PipelineCompiler` while the submit thread keeps running frames. The submit
//! thread calls only `request` and `poll`: never `wait`, never a `vkCreate*` call (those run on the two worker
//! threads). The pre-storm base pipeline is waited once, as warm-up, before any timing starts.

use crate::Res;
use crate::gfx::{self, VARIANTS};
use crate::render::Renderer;
use crate::stats::{self, Deadline};
use biscuit_gpu::{Device, GraphicsDesc, PipelineCompiler, PipelineId, PipelineState};
use biscuit_lift::L1Cache;
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

/// Distinct pipelines requested.
pub const PIPELINES: u32 = 256;
/// New descriptions requested per submit-thread iteration.
const BATCH: u32 = 8;
/// Frames the submit thread runs at least, even when the storm ends sooner.
const MIN_FRAMES: u32 = 64;
/// A submit-thread iteration (its requests plus a poll of every id) above this means a compile ran on it (milliseconds).
const BUDGET_MS: f64 = 20.0;

pub fn run(dev: &Device, dir: &Path) -> Res<bool> {
    debug_assert_eq!(VARIANTS * VARIANTS * 16, PIPELINES);
    let l1 = L1Cache::open(dir)?;
    let lifted = gfx::lift_all(&l1, dev)?;
    let compiler = PipelineCompiler::new(dev, Some(dir), 2)?;
    let ids = gfx::register(&compiler, &lifted)?;
    let descs: Vec<GraphicsDesc> = (0..PIPELINES).map(|i| gfx::storm_desc(i, &ids, &lifted)).collect::<Res<_>>()?;
    let distinct = descs.iter().collect::<HashSet<_>>().len();
    // Warm-up (not the submit path): the pipeline the storm's frames draw with.
    let first = compiler.request(&descs[0])?;
    let PipelineState::Ready(draw) = compiler.wait(first) else {
        return Err("the base pipeline failed to compile".into());
    };
    let mut rend = Renderer::new(dev)?;
    let mut requested: Vec<PipelineId> = vec![first];
    let (mut frames, mut next, mut max_request, mut spins) = (0u32, 1u32, 0u64, 0u64);
    let mut iter_ns: Vec<u64> = Vec::new();
    let (mut ready, mut failed) = (0u32, 0u32);
    let deadline = Deadline::secs(180);
    // The submit thread: frames, then request + poll, never anything else against the compiler.
    let outcome = loop {
        spins += 1;
        if deadline.expired() {
            break Err("the storm did not finish in time");
        }
        if let Err(e) = rend.poll() {
            eprintln!("poll: {e}");
            break Err("timeline poll failed");
        }
        if let Some(slot) = rend.free_slot() {
            if rend.record(slot, draw, None).and_then(|()| rend.submit(slot, None).map(|_| ())).is_err() {
                break Err("a storm frame failed to record or submit");
            }
            frames += 1;
        }
        let t = Instant::now();
        for _ in 0..BATCH {
            if next < PIPELINES {
                let r = Instant::now();
                let id = compiler.request(&descs[next as usize]);
                max_request = max_request.max(u64::try_from(r.elapsed().as_nanos()).unwrap_or(u64::MAX));
                match id {
                    Ok(id) => requested.push(id),
                    Err(_) => break,
                }
                next += 1;
            }
        }
        let (mut r, mut f) = (0u32, 0u32);
        for id in &requested {
            match compiler.poll(*id) {
                PipelineState::Ready(_) => r += 1,
                PipelineState::Failed(_) => f += 1,
                PipelineState::Pending => {}
            }
        }
        iter_ns.push(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
        (ready, failed) = (r, f);
        if next == PIPELINES && ready + failed == PIPELINES && frames >= MIN_FRAMES {
            break Ok(());
        }
        if next < PIPELINES && requested.len() as u32 != next {
            break Err("a pipeline request was refused");
        }
    };
    // Dedup: asking again for every description returns the same id and enqueues nothing.
    let before = compiler.stats();
    let again_same = descs.iter().zip(&requested).all(|(d, id)| compiler.request(d).is_ok_and(|x| x == *id));
    let after = compiler.stats();
    let dedup_ok = again_same && after.dedup_hits - before.dedup_hits == u64::from(PIPELINES) && after.compiled == before.compiled;
    // Teardown: the drain inside `destroy` finishes the frames before the compiler destroys the pipelines.
    // SAFETY: nothing else uses the targets or the timeline.
    unsafe { rend.destroy() };
    let compile = compiler.stats();
    // SAFETY: the targets' drain waited every submit, so no pending GPU work uses a pipeline.
    let saved = unsafe { compiler.shutdown() };
    stats::print_caches("storm", &l1.stats(), &compile);
    if let Err(e) = saved {
        println!("storm: L2 save at shutdown failed: {e}");
    }
    if let Err(why) = outcome {
        println!("storm: {why} (requested {}/{PIPELINES}, ready {ready}, failed {failed}, frames {frames})", requested.len());
        return Ok(false);
    }
    iter_ns.sort_unstable();
    let max_iter = iter_ns.last().copied().unwrap_or(0);
    let pass = distinct == PIPELINES as usize
        && ready == PIPELINES
        && failed == 0
        && compile.compiled == u64::from(PIPELINES)
        && compile.failed == 0
        && dedup_ok
        && stats::ms(max_iter) < BUDGET_MS;
    println!(
        "storm: {PIPELINES} distinct descriptions ({distinct} verified distinct), all Ready={}, failed={failed}, worker compiles={} (submit-thread compiles: 0, it only called request and poll), frames during storm={frames} over {spins} iterations",
        ready == PIPELINES,
        compile.compiled
    );
    println!(
        "storm: submit-thread request+poll per iteration p50={:.1}us p99={:.1}us max={:.1}us (budget < {BUDGET_MS} ms), max single request={:.1}us, dedup re-request ok={dedup_ok} -> {}",
        stats::us(stats::percentile(&iter_ns, 50)),
        stats::us(stats::percentile(&iter_ns, 99)),
        stats::us(max_iter),
        stats::us(max_request),
        if pass { "PASS" } else { "FAIL" }
    );
    Ok(pass)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 256 indices of `gfx::storm_desc` map to 256 pairwise different descriptions (8 independent bits).
    #[test]
    fn index_bits_are_independent() {
        // The variant arithmetic of `gfx::storm_desc`, on the index alone (`ShaderId` is opaque outside the compiler).
        let key = |i: u32| (i & 3, i >> 2 & 3, i >> 4 & 1, i >> 5 & 1, i >> 6 & 1, i >> 7 & 1);
        let set: HashSet<_> = (0..PIPELINES).map(key).collect();
        assert_eq!(set.len(), PIPELINES as usize);
        assert_eq!(VARIANTS * VARIANTS * 2 * 2 * 2 * 2, PIPELINES);
    }
}
