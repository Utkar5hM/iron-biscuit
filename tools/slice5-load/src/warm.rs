//! Warm lookup microbenchmark (Gate 5 check 7, spec 15 §7): with the L1 cache and the pipeline compiler warm, one
//! iteration is `L1Cache::get` (a memory hit) for the vertex and the pixel module, `PipelineCompiler::request` of a known
//! description (a dedup hit) and `poll` of it. n = 200 timed iterations after a short untimed warm-up; budget p99 < 50 us.
//! The `get` keys are built once outside the timed region (a caller holds the key of a shader it already lifted); a
//! second series also times building both keys per iteration, as a conservative bound.

use crate::Res;
use crate::gfx;
use crate::stats;
use biscuit_gpu::{Device, PipelineCompiler, PipelineState};
use biscuit_lift::{L1Cache, ShaderKey};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

/// Timed iterations.
const N: usize = 200;
/// Untimed iterations before each series.
const WARMUP: usize = 16;
/// Budget for the p99 of the main series, microseconds.
const BUDGET_US: f64 = 50.0;

fn ns(t: Instant) -> u64 {
    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

pub fn run(dev: &Device, dir: &Path) -> Res<bool> {
    let l1 = L1Cache::open(dir)?;
    let lifted = gfx::lift_all(&l1, dev)?;
    let compiler = PipelineCompiler::new(dev, Some(dir), 1)?;
    let ids = gfx::register(&compiler, &lifted)?;
    let desc = gfx::base_desc(&ids, &lifted)?;
    let id = compiler.request(&desc)?;
    // Harness warm-up: wait for the pipeline so `poll` answers `Ready` (never the submit thread's path).
    let ready = matches!(compiler.wait(id), PipelineState::Ready(_));
    let (vcfg, pcfg) = (crate::shaders::vertex_cfg(dev), crate::shaders::pixel_cfg(dev));
    let (vcode, pcode) = (crate::shaders::vertex(0), crate::shaders::pixel(0));
    let (vkey, pkey) = (ShaderKey::new(&vcode, &vcfg), ShaderKey::new(&pcode, &pcfg));
    let before = l1.stats();
    let (mut warm, mut with_keys, mut wrong) = (Vec::with_capacity(N), Vec::with_capacity(N), 0u32);
    for i in 0..WARMUP + N {
        let t = Instant::now();
        let (a, b) = (l1.get(&vkey), l1.get(&pkey));
        let again = compiler.request(&desc);
        let state = compiler.poll(id);
        let dt = ns(t);
        let good = a.is_some() && b.is_some() && again.is_ok_and(|x| x == id) && matches!(state, PipelineState::Ready(_));
        wrong += u32::from(!black_box(good));
        if i >= WARMUP {
            warm.push(dt);
        }
    }
    for i in 0..WARMUP + N {
        let t = Instant::now();
        let (vk, pk) = (ShaderKey::new(&vcode, &vcfg), ShaderKey::new(&pcode, &pcfg));
        let (a, b) = (l1.get(&vk), l1.get(&pk));
        let again = compiler.request(&desc);
        let state = compiler.poll(id);
        let dt = ns(t);
        let good = a.is_some() && b.is_some() && again.is_ok_and(|x| x == id) && matches!(state, PipelineState::Ready(_));
        wrong += u32::from(!black_box(good));
        if i >= WARMUP {
            with_keys.push(dt);
        }
    }
    let after = l1.stats();
    let compile = compiler.stats();
    // SAFETY: no GPU work ever used the pipeline.
    let saved = unsafe { compiler.shutdown() };
    stats::print_caches("warm-lookup", &after, &compile);
    if let Err(e) = saved {
        println!("warm-lookup: L2 save at shutdown failed: {e}");
    }
    warm.sort_unstable();
    with_keys.sort_unstable();
    // Every `get` was a memory hit: no disk read, no lift, in either series.
    let memory_only = after.disk == before.disk && after.lifted == before.lifted && after.memory - before.memory == 4 * (WARMUP + N) as u64;
    let p99 = stats::us(stats::percentile(&warm, 99));
    let pass = ready && wrong == 0 && memory_only && compile.dedup_hits >= 2 * (WARMUP + N) as u64 && p99 < BUDGET_US;
    println!(
        "warm-lookup: n={N} get x2 (memory) + request (known desc) + poll: p50={:.2}us p99={p99:.2}us max={:.2}us (budget p99 < {BUDGET_US} us)",
        stats::us(stats::percentile(&warm, 50)),
        stats::us(warm.last().copied().unwrap_or(0))
    );
    println!(
        "warm-lookup: with both ShaderKey::new per iteration: p50={:.2}us p99={:.2}us; all gets memory hits={memory_only}, wrong answers={wrong} -> {}",
        stats::us(stats::percentile(&with_keys, 50)),
        stats::us(stats::percentile(&with_keys, 99)),
        if pass { "PASS" } else { "FAIL" }
    );
    Ok(pass)
}
