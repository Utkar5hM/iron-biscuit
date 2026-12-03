//! `--mode parity8` (spec 21 §6 W4, T1 extended): GPU detile == `tile::detile_mip` == the generated linear planes, byte
//! for byte, over rows T-a (2D 1 B / 2 B; `LINEAR`, `64KB_S`, `64KB_D`, `64KB_R_X`), T-b (2D `64KB_Z_X`), T-c (3D
//! `64KB_R_X` / `64KB_Z_X`, one ext dispatch per level over every z) and T-d (2D `64KB_Z_X`, 2, 4 and 8 samples), on
//! the detiled W buffer. 1 B / 2 B rows go through `record_dispatch_subdword`.
//!
//! MSAA population path (spec 21 §10 A1): the tiled MSAA bytes are staged like any region and one ext dispatch
//! (`shape` bit 14) writes one plane per sample into W; no multisampled image is involved (Vulkan cannot copy a
//! buffer into one). Every element of sample `s` carries the tag `s` in its top bits, so a sample swap changes every
//! element: the readback checks the tags as well as the bytes. `--plant-sample-swap` XORs the in-block address of
//! sample 1 into word 9 of every MSAA dispatch (samples 0 and 1, 2 and 3, ... trade places) and must be detected on
//! each; `--plant-bad-swizzle` corrupts the swizzled words as in `parity`.

use crate::Res;
use crate::ctx::{self, Ctx, MAIN};
use ash::vk;
use biscuit_gpu::{BoundBuffer, DetileMode, DetilePipeline, StagingBuffer};
use biscuit_mem::timeline::Point;
use biscuit_stream::tile::{self, ChipCfg, Coord, Dim, Format, Surface, SwizzleMode};

const STAGING: u64 = 128 << 20;
const W_BYTES: u64 = 64 << 20;
const OUT_ALIGN: u64 = 256;
const DIMS: [(u32, u32); 6] = [(1, 1), (3, 5), (17, 17), (65, 129), (250, 127), (1023, 513)];
const DIMS_3D: [(u32, u32); 4] = [(1, 1), (17, 17), (65, 129), (250, 127)];
const PBX: [u32; 3] = [0, 0x5A, 0xFF];

/// Totals.
#[derive(Default)]
pub struct Report {
    pub surfaces: u32,
    pub dispatches: u64,
    pub ext_dispatches: u64,
    pub subdword_dispatches: u64,
    pub mismatches: u64,
    pub planted: u64,
    pub planted_detected: u64,
    /// MSAA elements whose GPU output carries the right sample tag, and those that do not.
    pub msaa_tags: u64,
    pub msaa_tag_errors: u64,
    pub bytes: u64,
}

impl Report {
    /// Pass: no unplanted mismatch, every planted dispatch mismatched, and (unplanted) every MSAA tag right.
    pub fn pass(&self, planting: bool) -> bool {
        self.mismatches == self.planted_detected && self.planted_detected == self.planted && (planting || (self.msaa_tag_errors == 0 && self.msaa_tags > 0))
    }
}

/// One dispatch awaiting readback.
struct Pending {
    label: String,
    out: u64,
    expected: Vec<u8>,
    row: usize,
    bpe: usize,
    samples: u32,
    planted: bool,
}

fn surface(mode: SwizzleMode, format: Format, (w, h): (u32, u32), slices: u32, pbx: u32, dim: Dim, samples: u32) -> Surface {
    let depth = if dim == Dim::D3 { slices } else { 1 };
    let mips = if samples > 1 { 1 } else { 32 - w.max(h).max(depth).leading_zeros() };
    Surface { mode, format, width_px: w, height_px: h, slices, mips, pbx, chip: ChipCfg::NAVI21_0X444, dim, samples }
}

/// The spec 21 §6 rows of the sweep.
fn surfaces() -> Vec<Surface> {
    use Format::{Bc1RgbaUnorm, Bc7Unorm, D16Unorm, D32Sfloat, R8G8B8A8Unorm, R8G8Unorm, R8Unorm, R16G16B16A16Sfloat};
    use SwizzleMode::{Linear, Sw64KbD, Sw64KbRX, Sw64KbS, Sw64KbZX};
    let mut v = Vec::new();
    for mode in [Linear, Sw64KbS, Sw64KbD, Sw64KbRX, Sw64KbZX] {
        let formats: &[Format] = if mode == Sw64KbZX { &[R8Unorm, D16Unorm, R8G8B8A8Unorm, R16G16B16A16Sfloat] } else { &[R8Unorm, R8G8Unorm, D16Unorm] };
        for &pbx in if mode.xor() { &PBX[..] } else { &PBX[..1] } {
            for &f in formats {
                for d in DIMS {
                    v.extend([1, 6].map(|slices| surface(mode, f, d, slices, pbx, Dim::D2, 1)));
                }
            }
        }
    }
    for (mode, formats) in [(Sw64KbRX, &[R8Unorm, R8G8Unorm, R8G8B8A8Unorm, R16G16B16A16Sfloat, Bc1RgbaUnorm, Bc7Unorm][..]), (Sw64KbZX, &[R8Unorm, D16Unorm, D32Sfloat, R16G16B16A16Sfloat][..])] {
        for &f in formats {
            for d in DIMS_3D {
                v.extend([1, 3, 17, 64].map(|depth| surface(mode, f, d, depth, 0x5A, Dim::D3, 1)));
            }
        }
    }
    for f in [R8Unorm, D16Unorm, D32Sfloat] {
        for samples in [2, 4, 8] {
            for pbx in [0, 0x5A] {
                for d in DIMS {
                    v.extend([1, 6].map(|slices| surface(Sw64KbZX, f, d, slices, pbx, Dim::D2, samples)));
                }
            }
        }
    }
    v
}

/// Packed planes of `ex` × `ey` elements; with `samples` > 1, sample `p` tags every element: bits 5..8 of a 1 B
/// element, else its top byte `0xA0 | p`.
fn planes(seed: u64, bpe: usize, (ex, ey): (u32, u32), planes: u32, samples: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(bpe * (ex * ey * planes) as usize);
    for p in 0..planes {
        for y in 0..ey {
            for x in 0..ex {
                let mut h = seed ^ (u64::from(p) << 48 | u64::from(y) << 24 | u64::from(x));
                let start = v.len();
                for i in 0..bpe {
                    if i % 8 == 0 {
                        // splitmix64
                        h = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        h ^= h >> 31;
                    }
                    v.push((h >> (8 * (i % 8))) as u8);
                }
                if samples > 1 {
                    match &mut v[start..] {
                        [b] => *b = (*b & 0x1F) | (p as u8) << 5,
                        e => e[bpe - 1] = 0xA0 | p as u8,
                    }
                }
            }
        }
    }
    v
}

/// Sample tag of one element (see [`planes`]).
fn tag(e: &[u8]) -> u8 {
    match e {
        [b] => b >> 5,
        _ => e[e.len() - 1] ^ 0xA0,
    }
}

struct Batch {
    pending: Vec<Pending>,
    copies: Vec<vk::BufferCopy>,
    w_used: u64,
    staged: u64,
}

/// Runs the sweep; `bad_swizzle` = `--plant-bad-swizzle`, `sample_swap` = `--plant-sample-swap`.
pub fn run(ctx: &mut Ctx<'_>, bad_swizzle: bool, sample_swap: bool) -> Res<Report> {
    let dev = ctx.dev;
    let w_pages = ctx::pages(W_BYTES);
    if !ctx.map_pages(0, w_pages, true)? {
        return Err("cannot allocate the W pages".into());
    }
    let staging = StagingBuffer::new(dev, STAGING)?;
    let readback = ctx.host_buffer(W_BYTES, vk::BufferUsageFlags::TRANSFER_DST)?;
    let words: Vec<u8> = tile::ext_table().iter().flat_map(|w| w.to_le_bytes()).collect();
    let ext = ctx.host_buffer(words.len() as u64, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    if ext.address % 64 != 0 {
        return Err("ext table address is not 64 B aligned".into());
    }
    // SAFETY: fresh host-coherent mapping, no GPU work uses it yet; the first submit makes the write visible.
    unsafe { ext.write(0, &words)? };
    let pipe = DetilePipeline::new(dev, DetileMode::Classic)?;
    let cb = *ctx.command_buffers(1)?.first().ok_or("no command buffer")?;
    let mut rep = Report::default();
    let mut batch = Batch { pending: Vec::new(), copies: Vec::new(), w_used: 0, staged: 0 };
    ctx.begin(cb)?;
    for (si, surf) in surfaces().iter().enumerate() {
        let bpe = surf.format.bpe() as usize;
        let mut tiled = vec![0u8; usize::try_from(surf.layout()?.surf_size)?];
        let regions = if surf.dim == Dim::D3 { 1 } else { surf.slices };
        let mut work = Vec::new();
        for slice in 0..regions {
            for mip in 0..surf.mips {
                let extent = surf.copy_extent(mip);
                let lin = planes(0x8A11 ^ (si as u64) << 20 ^ u64::from(mip) << 8 ^ u64::from(slice), bpe, extent, surf.copy_planes(mip), surf.samples);
                let span = surf.region_span(mip, slice)?;
                let region = tiled.get_mut(span.offset as usize..(span.offset + span.size) as usize).ok_or("span outside the surface")?;
                surf.tile_mip(mip, slice, &lin, extent.0 * bpe as u32, region)?;
                work.push((mip, slice, lin));
            }
        }
        rep.surfaces += 1;
        for (mip, slice, lin) in work {
            let (ex, ey) = surf.copy_extent(mip);
            let pitch = ex * bpe as u32;
            let span = surf.region_span(mip, slice)?;
            let region = tiled.get(span.offset as usize..(span.offset + span.size) as usize).ok_or("span outside the surface")?;
            let mut cpu = vec![0u8; lin.len()];
            surf.detile_mip(mip, slice, region, &mut cpu, pitch)?;
            if cpu != lin {
                return Err(format!("CPU tile/detile round trip differs: {surf:?} mip {mip} slice {slice}").into());
            }
            let out_len = (lin.len() as u64).next_multiple_of(OUT_ALIGN);
            let st_len = span.size.next_multiple_of(staging.span_align());
            if out_len > W_BYTES || st_len > STAGING {
                return Err(format!("{surf:?} mip {mip}: region larger than the harness buffers").into());
            }
            if batch.w_used + out_len > W_BYTES || batch.staged + st_len > STAGING {
                flush(ctx, cb, &mut batch, &readback, &mut rep)?;
                ctx.begin(cb)?;
            }
            let (st, out) = (batch.staged, batch.w_used);
            (batch.staged, batch.w_used) = (st + st_len, out + out_len);
            // SAFETY: `[st, st + st_len)` is not read by any pending GPU work (every earlier batch was waited for in
            // `flush` before the offsets restarted) and starts at a multiple of `span_align`.
            unsafe {
                staging.write_span(st, region)?;
                staging.flush_span(dev, st, span.size)?;
            }
            let (src, dst) = (staging.bda() + st, ctx.w_addr(out));
            let mut w = surf.push_words_ext(mip, slice, src, dst, pitch, ext.address)?;
            let mut planted = false;
            if bad_swizzle && surf.mode != SwizzleMode::Linear && (ex > 1 || ey > 1) {
                surf.corrupt_push_words_for_plant(&mut w);
                planted = true;
            }
            if sample_swap && surf.samples > 1 {
                let a = surf.addresses(&[Coord { slice, mip, ..Coord::default() }, Coord { slice, sample: 1, mip, ..Coord::default() }])?;
                w[9] ^= (a[0] ^ a[1]) as u32;
                planted = true;
            }
            rep.planted += u64::from(planted);
            // SAFETY: `cb` is recording on the work queue (compute-capable); the staging span, the W output and the ext
            // table are live until the batch's submission is waited for in `flush`, which also orders the W reads.
            unsafe {
                if bpe < 4 {
                    pipe.record_dispatch_subdword(cb, &w, (ex, ey), src..src + st_len, dst..dst + out_len)?;
                    rep.subdword_dispatches += 1;
                } else {
                    pipe.record_dispatch(cb, &w, (ex, ey))?;
                }
            }
            rep.dispatches += 1;
            rep.ext_dispatches += u64::from(w[10] >> 13 & 1);
            rep.bytes += lin.len() as u64;
            batch.copies.push(vk::BufferCopy { src_offset: out, dst_offset: out, size: lin.len() as u64 });
            let label = format!("{:?} {:?} {:?} {}x{}x{} s{} pbx {:#x} mip {mip} slice {slice}", surf.mode, surf.format, surf.dim, surf.width_px, surf.height_px, surf.slices, surf.samples, surf.pbx);
            batch.pending.push(Pending { label, out, expected: lin, row: pitch as usize, bpe, samples: surf.samples, planted });
        }
    }
    flush(ctx, cb, &mut batch, &readback, &mut rep)?;
    ctx.idle()?;
    drop(pipe);
    // SAFETY: idle; nothing uses them.
    unsafe {
        ext.destroy(dev);
        readback.destroy(dev);
        staging.destroy(dev);
    }
    if !ctx.map_pages(0, w_pages, false)? {
        return Err("cannot unbind the W pages".into());
    }
    Ok(rep)
}

/// Ends `cb` (B1 + copy W → readback + host barrier), submits, waits and compares.
fn flush(ctx: &mut Ctx<'_>, cb: vk::CommandBuffer, batch: &mut Batch, readback: &BoundBuffer, rep: &mut Report) -> Res<()> {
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
    ctx.used(0, ctx::pages(W_BYTES), Point { queue: MAIN, value: v })?;
    ctx.wait(MAIN, v)?;
    for p in batch.pending.drain(..) {
        // SAFETY: `readback` is live and mapped; the copy into this range was followed by a `HOST / HOST_READ` barrier
        // and its submission waited for just above; no submission writes `readback` until the next batch is recorded.
        let got = unsafe { ctx::read(readback, p.out, p.expected.len())? };
        if p.samples > 1 {
            let plane = p.expected.len() / p.samples as usize;
            for (i, e) in got.chunks(p.bpe).enumerate() {
                let ok = u32::from(tag(e)) == (i * p.bpe / plane) as u32;
                rep.msaa_tags += u64::from(ok);
                rep.msaa_tag_errors += u64::from(!ok);
            }
        }
        match crate::verify::compare(&p.expected, got, p.row, p.bpe) {
            Ok(()) if p.planted => eprintln!("parity8: planted dispatch NOT detected: {}", p.label),
            Ok(()) => {}
            Err(diff) => {
                rep.mismatches += 1;
                if p.planted {
                    rep.planted_detected += 1;
                } else {
                    eprintln!("parity8: T1 mismatch: {}: {diff}", p.label);
                }
            }
        }
    }
    batch.copies.clear();
    (batch.w_used, batch.staged) = (0, 0);
    Ok(())
}
