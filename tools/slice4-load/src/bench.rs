//! `--mode bench` (spec 12 §12, Stage 4D tables), run without validation:
//!
//! - GPU detile GB/s: a 4096² full chain, swizzle modes {0 LINEAR, 9 64KB_S, 10 64KB_D, 27 64KB_R_X} × bpe {4, 8, 16}
//!   (RGBA8, BC1, BC7), classic `DetilePipeline`, bracketed by timestamps (p50 over reps; bytes = packed output).
//! - CPU `tile::detile_mip` GB/s on one thread over the same chains.
//! - The frame loop (`render::run`, `--frames N`): stream-to-sample latency, frame GPU ms and CPU submit ms (p50/p99),
//!   `ring_full` per 1,000 frames, staging MiB/frame, lift µs.
//!
//! Correctness of these paths is T1 / the render gate's job; here the tiled bytes are an arbitrary pattern.

use crate::cli::Args;
use crate::ctx::{self, Ctx, MAIN};
use crate::isa::CodeObject;
use crate::payload::{self, Format};
use crate::render::{self, Stats};
use crate::stats::{self, Series};
use crate::Res;
use ash::vk;
use biscuit_gpu::{DetileMode, DetilePipeline, StagingBuffer};
use biscuit_mem::timeline::Point;
use biscuit_stream::tile::{ChipCfg, Dim, Surface, SwizzleMode};
use std::time::Instant;

const SIZE: u32 = 4096;
const MODES: [SwizzleMode; 4] = [SwizzleMode::Linear, SwizzleMode::Sw64KbS, SwizzleMode::Sw64KbD, SwizzleMode::Sw64KbRX];
const FORMATS: [Format; 3] = [Format::Rgba8, Format::Bc1, Format::Bc7];
/// Timed repetitions of each chain (GPU) / passes (CPU).
const GPU_REPS: u32 = 8;
const CPU_REPS: u32 = 2;
/// Staging and W budget: the largest chain (RGBA8 4096², tiled with padding) fits.
const STAGING: u64 = 128 << 20;
const W_BYTES: u64 = 112 << 20;
const OUT_ALIGN: u64 = 256;

/// Runs the benchmarks; `true` when every leg ran.
pub fn run(ctx: &mut Ctx<'_>, a: &Args, obj: &CodeObject) -> Res<bool> {
    detile(ctx)?;
    let mut st = Stats::default();
    let ok = render::run(ctx, a, obj, Some(&mut st))?;
    let n = f64::from(st.frames.max(1));
    println!("bench: frame loop {} frames -> {}", st.frames, if ok { "PASS" } else { "FAIL" });
    println!("bench:   stream-to-sample latency {} / {}", st.latency_frames.summary("frames"), st.latency_ms.summary("ms"));
    println!("bench:   frame GPU {}", st.gpu_ms.summary("ms"));
    println!("bench:   frame CPU submit {}", st.cpu_ms.summary("ms"));
    println!("bench:   ring_full {:.2} per 1,000 frames, staging {:.2} MiB/frame", st.ring_full as f64 * 1000.0 / n, st.staged_bytes as f64 / f64::from(1 << 20) / n);
    println!("bench:   lift {}", st.lift_us.summary("us"));
    Ok(ok)
}

/// GPU and CPU detile throughput tables.
fn detile(ctx: &mut Ctx<'_>) -> Res<()> {
    let dev = ctx.dev;
    let bits = dev.binding.timestamp_bits;
    if bits == 0 {
        return Err("bench: the queue has no timestamps".into());
    }
    let w_pages = ctx::pages(W_BYTES);
    if !ctx.map_pages(0, w_pages, true)? {
        return Err("bench: cannot allocate the W pages".into());
    }
    let staging = StagingBuffer::new(dev, STAGING)?;
    let pipe = DetilePipeline::new(dev, DetileMode::Classic)?;
    // SAFETY: valid create info; destroyed below after an idle wait.
    let qpool = unsafe { dev.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * GPU_REPS), None)? };
    let cb = *ctx.command_buffers(1)?.first().ok_or("no command buffer")?;
    let res = (|| -> Res<()> {
        println!("bench: detile {SIZE}x{SIZE} full chain, 1 slice ({} GPU reps classic, {CPU_REPS} CPU passes on 1 thread)", GPU_REPS);
        for mode in MODES {
            for fmt in FORMATS {
                let surf = Surface { mode, format: fmt.tile(), width_px: SIZE, height_px: SIZE, slices: 1, mips: payload::mip_count(SIZE, SIZE), pbx: 0, chip: ChipCfg::NAVI21_0X444, dim: Dim::D2, samples: 1 };
                let size = surf.layout()?.surf_size;
                if size > STAGING {
                    return Err(format!("bench: {mode:?} {fmt:?} needs {size} staging bytes").into());
                }
                let tiled: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(0x9E37_79B9) >> 13) as u8).collect();
                // SAFETY: every earlier bench pass waited for its submission (`ctx.wait` below), so nothing reads
                // the staging buffer during the write.
                unsafe { staging.write_span(0, &tiled)? };
                // SAFETY: as above; the span starts at 0, so its atom-widened range is this pass's own.
                unsafe { staging.flush_span(dev, 0, size)? };
                // Per mip: push words, extent, packed bytes, region.
                let mut out = 0u64;
                let mut mips = Vec::new();
                for mip in 0..surf.mips {
                    let ext = surf.copy_extent(mip);
                    let pitch = ext.0 * fmt.bpe() as u32;
                    let bytes = u64::from(pitch) * u64::from(ext.1);
                    let rs = surf.region_span(mip, 0)?;
                    let words = surf.push_words(mip, 0, staging.bda() + rs.offset, ctx.w_addr(out), pitch)?;
                    mips.push((mip, ext, pitch, bytes, rs, words));
                    out += bytes.next_multiple_of(OUT_ALIGN);
                }
                if out > W_BYTES {
                    return Err(format!("bench: {mode:?} {fmt:?} needs {out} W bytes").into());
                }
                let packed: u64 = mips.iter().map(|m| m.3).sum();
                ctx.begin(cb)?;
                // SAFETY: `cb` is recording on the work queue; the staging span and the W pages are live and bound
                // (the submit waits for the bind epochs); reps are ordered by the compute → compute barrier.
                unsafe {
                    dev.device.cmd_reset_query_pool(cb, qpool, 0, 2 * GPU_REPS);
                    for r in 0..GPU_REPS {
                        let mb = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)];
                        dev.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
                        dev.device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::COMPUTE_SHADER, qpool, 2 * r);
                        for (_, ext, _, _, _, words) in &mips {
                            pipe.record_dispatch(cb, words, *ext)?;
                        }
                        dev.device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::COMPUTE_SHADER, qpool, 2 * r + 1);
                    }
                }
                ctx.end(cb)?;
                let waits = ctx.epochs(0, w_pages)?;
                let v = ctx.submit(dev.queue, &[cb], &waits, &[], MAIN)?;
                ctx.used(0, w_pages, Point { queue: MAIN, value: v })?;
                ctx.wait(MAIN, v)?;
                let mut t = vec![0u64; 2 * GPU_REPS as usize];
                // SAFETY: the submission completed; the pool holds `2 * GPU_REPS` 64-bit results.
                unsafe { dev.device.get_query_pool_results(qpool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
                let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                let mut gpu = Series::default();
                for p in t.chunks_exact(2) {
                    let ticks = p[1].wrapping_sub(p[0]) & mask;
                    let secs = ticks as f64 * f64::from(dev.binding.timestamp_period) / 1e9;
                    gpu.push(stats::gb_per_s(packed, secs));
                }
                // CPU leg: every mip of the chain, one thread.
                let mut cpu = Series::default();
                let mut lin = Vec::new();
                for _ in 0..CPU_REPS {
                    let t0 = Instant::now();
                    for (mip, _, pitch, bytes, rs, _) in &mips {
                        lin.resize(usize::try_from(*bytes)?, 0);
                        let region = tiled.get(rs.offset as usize..(rs.offset + rs.size) as usize).ok_or("span outside the surface")?;
                        surf.detile_mip(*mip, 0, region, &mut lin, *pitch)?;
                    }
                    cpu.push(stats::gb_per_s(packed, t0.elapsed().as_secs_f64()));
                }
                println!(
                    "bench:   mode {:>2} {:<10} bpe {:>2}: {:.1} MiB packed, GPU p50 {:.2} GB/s (p99-low {:.2}), CPU 1T p50 {:.3} GB/s",
                    mode.addr(),
                    format!("{mode:?}"),
                    fmt.bpe(),
                    packed as f64 / f64::from(1 << 20),
                    gpu.p50().unwrap_or(0.0),
                    gpu.percentile(1).unwrap_or(0.0),
                    cpu.p50().unwrap_or(0.0)
                );
            }
        }
        Ok(())
    })();
    ctx.idle()?;
    // SAFETY: idle; nothing uses them.
    unsafe {
        dev.device.destroy_query_pool(qpool, None);
        staging.destroy(dev);
    }
    drop(pipe);
    if !ctx.map_pages(0, w_pages, false)? {
        return Err("bench: cannot unbind the W pages".into());
    }
    res
}
