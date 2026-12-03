//! `--mode parity` (spec 12 §4 T1): GPU detile == `tile::detile_mip` == the generated linear payload, byte for byte,
//! over 6 swizzle variants (`LINEAR`, `64KB_S`, `64KB_D`, `64KB_R_X` with pbx {0, 0x5A, 0xFF}) × 6 formats × 7 NPOT
//! sizes × slices {1, 2, 6} × full mip chains including GFX10 tails.
//!
//! Tiled regions go through `StagingBuffer` + `StagingRing` (one span per (mip, slice) region; all tail mips of a
//! slice share their tail-block span), `DetilePipeline` writes packed rows into statically `Alloc`'d W pages of the
//! Slice 1 window, W is copied to a host readback and compared. On descriptor-heap devices the heaps are bound and
//! dispatches alternate `DetileMode::Classic` / `DetileMode::Heap` in the same command buffer (the §11 mix cell).
//! `--plant-bad-swizzle` corrupts every 64KB-mode dispatch whose output the corruption changes (checked by a CPU
//! emulation of `detile.comp` on the push words) and requires a T1 mismatch on each one.

use crate::ctx::{self, Ctx, MAIN};
use crate::payload::{self, Format};
use crate::Res;
use ash::vk;
use biscuit_gpu::{DescriptorHeaps, DetileMode, DetilePipeline, StagingBuffer};
use biscuit_mem::timeline::{Point, RetireAt};
use biscuit_stream::stream::{StagingRing, StreamError};
use biscuit_stream::tile::{ChipCfg, Dim, Surface, SwizzleMode};

/// Surface sizes of the sweep (pixels).
const DIMS: [(u32, u32); 7] = [(1, 1), (3, 5), (17, 17), (65, 129), (250, 127), (512, 256), (1023, 513)];
const SLICES: [u32; 3] = [1, 2, 6];
/// Swizzle variants: mode and pbx.
const VARIANTS: [(SwizzleMode, u32); 6] =
    [(SwizzleMode::Linear, 0), (SwizzleMode::Sw64KbS, 0), (SwizzleMode::Sw64KbD, 0), (SwizzleMode::Sw64KbRX, 0), (SwizzleMode::Sw64KbRX, 0x5A), (SwizzleMode::Sw64KbRX, 0xFF)];
const STAGING: u64 = 128 << 20;
/// W pages statically allocated for detile outputs.
const W_BYTES: u64 = 64 << 20;
const OUT_ALIGN: u64 = 256;

/// One dispatch awaiting readback.
struct Pending {
    label: String,
    rb: u64,
    expected: Vec<u8>,
    row: usize,
    bpe: usize,
    planted: bool,
}

/// Totals.
#[derive(Default)]
pub struct Report {
    pub surfaces: u32,
    pub dispatches: u64,
    pub mismatches: u64,
    pub planted: u64,
    pub planted_detected: u64,
    pub classic: u64,
    pub heap: u64,
    pub bytes: u64,
}

impl Report {
    /// Pass: no unplanted mismatch, every planted dispatch mismatched.
    pub fn pass(&self) -> bool {
        self.mismatches == self.planted_detected && self.planted_detected == self.planted
    }
}

/// CPU emulation of `detile.comp` for one dispatch: reads `region` (the staging span) through push words `w` into
/// rows of `w[5]` bytes. `None` if an address falls outside the region.
pub fn emulate(w: &[u32; 32], region: &[u8]) -> Option<Vec<u8>> {
    let (ex, ey) = (w[6] & 0xFFFF, w[6] >> 16);
    let bpe_log2 = w[10] & 0xF;
    let bpe = 1usize << bpe_log2;
    let pitch = w[5] as usize;
    let mut out = vec![0u8; pitch * ey as usize];
    for y in 0..ey {
        for x in 0..ex {
            let addr = if w[10] & 0x1000 != 0 {
                u64::from(w[4]) + ((u64::from(y) * u64::from(w[8]) + u64::from(x)) << bpe_log2)
            } else {
                let (cx, cy) = (x + (w[7] & 0xFFFF), y + (w[7] >> 16));
                let (bx, by) = (cx >> ((w[10] >> 4) & 0xF), cy >> ((w[10] >> 8) & 0xF));
                let mut in_blk = 0u32;
                for k in bpe_log2..16 {
                    let e = w[16 + k as usize];
                    let bit = ((cx & (e & 0xFFFF)).count_ones() ^ (cy & (e >> 16)).count_ones()) & 1;
                    in_blk |= bit << k;
                }
                in_blk ^= w[9];
                u64::from(w[4]) + ((u64::from(by) * u64::from(w[8]) + u64::from(bx)) << 16) + u64::from(in_blk)
            };
            let a = usize::try_from(addr).ok()?;
            let o = y as usize * pitch + ((x as usize) << bpe_log2);
            out.get_mut(o..o + bpe)?.copy_from_slice(region.get(a..a + bpe)?);
        }
    }
    Some(out)
}

/// The sweep's surfaces.
fn surfaces() -> Vec<(Surface, Format)> {
    let mut out = Vec::new();
    for &(mode, pbx) in &VARIANTS {
        for fmt in payload::ALL {
            for &(w, h) in &DIMS {
                for &slices in &SLICES {
                    let mips = payload::mip_count(w, h);
                    out.push((Surface { mode, format: fmt.tile(), width_px: w, height_px: h, slices, mips, pbx, chip: ChipCfg::NAVI21_0X444, dim: Dim::D2, samples: 1 }, fmt));
                }
            }
        }
    }
    out
}

struct Batch {
    pending: Vec<Pending>,
    copies: Vec<vk::BufferCopy>,
    w_used: u64,
}

/// Runs the sweep; `plant` = `--plant-bad-swizzle`.
pub fn run(ctx: &mut Ctx<'_>, plant: bool) -> Res<Report> {
    let dev = ctx.dev;
    let w_pages = ctx::pages(W_BYTES);
    if !ctx.map_pages(0, w_pages, true)? {
        return Err("cannot allocate the W pages".into());
    }
    let staging = StagingBuffer::new(dev, STAGING)?;
    let mut ring = StagingRing::new(STAGING, staging.non_coherent_atom_size()).map_err(|e| format!("{e}"))?;
    let readback = ctx.host_buffer(W_BYTES, vk::BufferUsageFlags::TRANSFER_DST)?;
    let classic = DetilePipeline::new(dev, DetileMode::Classic)?;
    let heaps = match dev.binding.heap {
        Some(c) => {
            let s_res = c.min_sampler_reserved_embedded.max(c.min_sampler_reserved);
            Some((DescriptorHeaps::new(dev, c.min_resource_reserved + 64 * c.image_size.max(c.buffer_size), s_res + 16 * c.sampler_size)?, DetilePipeline::new(dev, DetileMode::Heap)?))
        }
        None => None,
    };
    let cb = *ctx.command_buffers(1)?.first().ok_or("no command buffer")?;
    let mut rep = Report::default();
    let mut batch = Batch { pending: Vec::new(), copies: Vec::new(), w_used: 0 };
    ctx.begin(cb)?;
    if let Some((h, _)) = &heaps {
        // SAFETY: `cb` is recording.
        unsafe { h.bind(cb) };
    }
    let all = surfaces();
    for (si, (surf, fmt)) in all.iter().enumerate() {
        let layout = surf.layout()?;
        let bpe = fmt.bpe();
        // Tiled surface from the generated payloads (CPU tile), and the CPU leg of T1.
        let mut tiled = vec![0u8; usize::try_from(layout.surf_size)?];
        let mut expected = Vec::new();
        for slice in 0..surf.slices {
            for mip in 0..surf.mips {
                let (w, h) = (payload::mip_extent(surf.width_px, mip), payload::mip_extent(surf.height_px, mip));
                let lin = payload::linear_payload(0x7A11 + si as u64, *fmt, mip, slice, w, h);
                let (ex, _) = surf.copy_extent(mip);
                let pitch = ex * bpe as u32;
                let span = surf.region_span(mip, slice)?;
                let region = tiled.get_mut(span.offset as usize..(span.offset + span.size) as usize).ok_or("span outside the surface")?;
                surf.tile_mip(mip, slice, &lin, pitch, region)?;
                expected.push((mip, slice, lin, pitch));
            }
        }
        rep.surfaces += 1;
        // One staging span per distinct region (non-tail mip, or the slice's tail block).
        let mut spans: Vec<(u64, u64, u64)> = Vec::new(); // (surface offset, size, staging offset)
        for (mip, slice, lin, pitch) in expected {
            let rs = surf.region_span(mip, slice)?;
            let region = tiled.get(rs.offset as usize..(rs.offset + rs.size) as usize).ok_or("span outside the surface")?;
            let mut cpu = vec![0u8; lin.len()];
            surf.detile_mip(mip, slice, region, &mut cpu, pitch)?;
            if cpu != lin {
                return Err(format!("CPU tile/detile round trip differs: {surf:?} mip {mip} slice {slice}").into());
            }
            let out_len = (lin.len() as u64).next_multiple_of(OUT_ALIGN);
            let staged = spans.iter().find(|s| s.0 == rs.offset).map(|s| s.2);
            let need_flush = batch.w_used + out_len > W_BYTES;
            let span_off = match (staged, need_flush) {
                (Some(off), false) => off,
                _ => loop {
                    if batch.w_used + out_len > W_BYTES {
                        flush(ctx, cb, &mut batch, &mut ring, &readback, &mut rep)?;
                        ctx.begin(cb)?;
                        if let Some((h, _)) = &heaps {
                            // SAFETY: `cb` is recording.
                            unsafe { h.bind(cb) };
                        }
                        spans.clear();
                    }
                    match ring.reserve(rs.size) {
                        Ok(sp) => {
                            // SAFETY: `sp` was just reserved from the ring, which reuses bytes only after their last
                            // GPU read retired (`ring.retire` in `flush`); only this thread writes the staging buffer.
                            unsafe { staging.write_span(sp.offset, region)? };
                            // SAFETY: as above; ring spans are `span_align`-aligned, so the widened range is `sp`'s.
                            unsafe { staging.flush_span(dev, sp.offset, sp.len)? };
                            spans.push((rs.offset, rs.size, sp.offset));
                            break sp.offset;
                        }
                        Err(StreamError::RingFull(_)) => {
                            flush(ctx, cb, &mut batch, &mut ring, &readback, &mut rep)?;
                            ctx.begin(cb)?;
                            if let Some((h, _)) = &heaps {
                                // SAFETY: `cb` is recording.
                                unsafe { h.bind(cb) };
                            }
                            spans.clear();
                        }
                        Err(e) => return Err(format!("staging: {e}").into()),
                    }
                },
            };
            let out = batch.w_used;
            batch.w_used += out_len;
            let mut words = surf.push_words(mip, slice, staging.bda() + span_off, ctx.w_addr(out), pitch)?;
            let mut planted = false;
            if plant && surf.mode != SwizzleMode::Linear {
                let mut bad = words;
                surf.corrupt_push_words_for_plant(&mut bad);
                let visible = emulate(&bad, region).is_none_or(|o| o != lin);
                if visible {
                    words = bad;
                    planted = true;
                    rep.planted += 1;
                }
            }
            let ext = surf.copy_extent(mip);
            let use_heap = heaps.is_some() && rep.dispatches % 2 == 1;
            let pipe = match (&heaps, use_heap) {
                (Some((_, hp)), true) => hp,
                _ => &classic,
            };
            // SAFETY: `cb` is recording on the work queue (compute-capable); heaps are bound for the heap variant;
            // the span and the W output are live and ordered by the submit / the barrier recorded in `flush`.
            unsafe { pipe.record_dispatch(cb, &words, ext)? };
            if use_heap {
                rep.heap += 1;
            } else {
                rep.classic += 1;
            }
            rep.dispatches += 1;
            rep.bytes += lin.len() as u64;
            batch.copies.push(vk::BufferCopy { src_offset: out, dst_offset: out, size: lin.len() as u64 });
            let label = format!("{:?} pbx {:#x} {:?} {}x{}x{} mip {mip} slice {slice}", surf.mode, surf.pbx, fmt, surf.width_px, surf.height_px, surf.slices);
            batch.pending.push(Pending { label, rb: out, expected: lin, row: pitch as usize, bpe, planted });
        }
    }
    flush(ctx, cb, &mut batch, &mut ring, &readback, &mut rep)?;
    ctx.idle()?;
    drop(heaps);
    drop(classic);
    // SAFETY: idle; nothing uses them.
    unsafe {
        readback.destroy(dev);
        staging.destroy(dev);
    }
    if !ctx.map_pages(0, w_pages, false)? {
        return Err("cannot unbind the W pages".into());
    }
    Ok(rep)
}

/// Ends `cb` (B1 + copy W → readback + host barrier), submits, waits, compares and retires the staging ring.
fn flush(ctx: &mut Ctx<'_>, cb: vk::CommandBuffer, batch: &mut Batch, ring: &mut StagingRing, readback: &biscuit_gpu::BoundBuffer, rep: &mut Report) -> Res<()> {
    let dev = ctx.dev;
    if !batch.copies.is_empty() {
        // SAFETY: `cb` is recording outside a render pass; the window and readback are live; the ranges lie in them.
        unsafe {
            biscuit_gpu::barrier_detile_to_copy(dev, cb, ctx.window.buffer, 0, batch.w_used);
            dev.device.cmd_copy_buffer(cb, ctx.window.buffer, readback.buffer, &batch.copies);
            biscuit_gpu::barrier_readback_to_host(dev, cb, readback.buffer, 0, batch.w_used);
        }
    }
    ctx.end(cb)?;
    let waits = ctx.epochs(0, ctx::pages(W_BYTES))?;
    let v = ctx.submit(dev.queue, &[cb], &waits, &[], MAIN)?;
    let at = RetireAt::NOW.after(Point { queue: MAIN, value: v });
    ring.close(at);
    ctx.used(0, ctx::pages(W_BYTES), Point { queue: MAIN, value: v })?;
    ctx.wait(MAIN, v)?;
    for p in batch.pending.drain(..) {
        // SAFETY: `readback` is live and mapped; the copy into this range was followed by a `HOST / HOST_READ` barrier
        // and its submission waited for just above; no submission writes `readback` until the next batch is recorded.
        let got = unsafe { ctx::read(readback, p.rb, p.expected.len())? };
        match crate::verify::compare(&p.expected, got, p.row, p.bpe) {
            Ok(()) => {
                if p.planted {
                    eprintln!("parity: planted dispatch NOT detected: {}", p.label);
                }
            }
            Err(diff) => {
                rep.mismatches += 1;
                if p.planted {
                    rep.planted_detected += 1;
                } else {
                    eprintln!("parity: T1 mismatch: {}: {diff}", p.label);
                }
            }
        }
    }
    batch.copies.clear();
    batch.w_used = 0;
    ring.retire(&ctx.done);
    Ok(())
}
