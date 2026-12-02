//! `--mode render` (spec 12 §9): the P0–P5 frame loop over the deterministic schedule, two paths per frame.
//!
//! - **Path A** (under test): staging ring (`Streamer`) → GPU detile into per-frame W pages (`Remap` `Alloc` /
//!   `Unbind` on the W bind timeline) → B1 → B2 → copy into image A (sparse tiles bound on the image bind timeline) →
//!   B3; instgen = the **lifted** AMD code object.
//! - **Path B** (reference, same device, own RT): CPU `tile::detile_mip` rows copied from a second staging ring into
//!   plain image B; instgen compiled by glslc from the same GLSL.
//!
//! P4 draws 256 instgen quads per draw batch with `vkCmdDrawIndexedIndirect` from W into 1024×576 RGBA8 + D32 (LESS),
//! frame constants on the Slice 2 path, textures by heap slot (RTX) or `PushImages` ≤ 8 per batch (iGPU). P5 reads
//! back both RTs (RT_A == RT_B byte-exact every frame) and a W-check of this frame's detile outputs against the CPU.
//! Two frames in flight; a slot is verified when it is reused. `--async-queue` moves detile + non-D32 copies to the
//! async queue (signals AUX; the graphics submit waits at `COPY | FRAGMENT_SHADER`).

use crate::cli::Args;
use crate::ctx::{self, AUX, Ctx, IBIND, MAIN};
use crate::isa::CodeObject;
use crate::schedule::{self, Schedule};
use crate::shaders::{self, Binding, Pipe, Pipes, Plain};
use crate::stats::{self, Series};
use crate::tex::{self, Region, Tex};
use crate::{PLANT_MARK, Res, abi, isa};
use ash::vk;
use biscuit_frame::slots::SlotSpace;
use biscuit_gpu::{
    BoundBuffer, ConstantBinder, ConstantSource, DescriptorHeaps, DetileMode, DetilePipeline, ImageUse, PushImage, PushImages, PushTarget, ResidentImage,
    StagingBuffer, TextureDesc, layout_for,
};
use biscuit_mem::ring::Span;
use biscuit_mem::timeline::{Point, RetireAt};
use biscuit_stream::stream::{RequestId, StagingRing, StreamError, Streamer};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::Range;
use std::time::Instant;

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

const IN_FLIGHT: usize = 2;
/// Instgen outputs per (slot, path, batch): instances 8 KiB, indices 6 KiB, indirect command.
const GROUP_BYTES: u64 = 16 << 10;
const IDX_OFF: u64 = 8192;
const DRAW_OFF: u64 = 8192 + 6144;
const GROUPS: usize = 8;
const STATIC_BYTES: u64 = IN_FLIGHT as u64 * 2 * GROUPS as u64 * GROUP_BYTES;
/// Per-frame detile outputs: a FIFO of window pages after the static ones.
const DYN_FIRST: u32 = 16;
const DYN_PAGES: u32 = 6144;
const FRAME_W_CAP: u64 = 96 << 20;
const STAGING: u64 = 128 << 20;
/// Host bank per (path, batch): FrameRef header @0 with the live table inline @32 (≤ 64 × 32 B), UBO constants @3072.
const BANK_GROUP: u64 = 4096;
const UBO_OFF: u64 = 3072;
const LIVE_OFF: u64 = 32;
const RT_BYTES: u64 = abi::RT_W as u64 * abi::RT_H as u64 * 4;
const WCHECK: u64 = 24 << 20;
const WC_BASE: u64 = 4 * RT_BYTES;

/// Frame-loop statistics (`bench`).
#[derive(Default)]
pub struct Stats {
    pub gpu_ms: Series,
    pub cpu_ms: Series,
    pub latency_frames: Series,
    pub latency_ms: Series,
    pub lift_us: Series,
    pub ring_full: u64,
    pub staged_bytes: u64,
    pub frames: u32,
}

enum Images {
    Heap { heaps: Box<DescriptorHeaps>, space: SlotSpace },
    Push { push: Box<PushImages> },
}

struct Check {
    rb: u64,
    cpu: Vec<u8>,
    row: usize,
    bpe: usize,
    planted: bool,
    label: String,
}

struct Pend {
    frame: u32,
    main: u64,
    live: usize,
    checks: Vec<Check>,
    decoded: Vec<Instant>,
}

struct Slot {
    cb: vk::CommandBuffer,
    acb: vk::CommandBuffer,
    bank: BoundBuffer,
    rb: BoundBuffer,
    /// [path][colour, depth].
    rt: [[Plain; 2]; 2],
    pend: Option<Pend>,
}

/// One accepted upload of this frame.
struct Up {
    id: u32,
    mips: Range<u32>,
    streams: Vec<(RequestId, Span)>,
    b_spans: Vec<Span>,
    tiles: Vec<biscuit_gpu::ImageTile>,
    tail: Vec<biscuit_gpu::TailPage>,
    taken: Vec<biscuit_mem::page::Slot>,
    w_off: u64,
    regions: Vec<Region>,
}

#[derive(Default)]
struct Counters {
    rt_bad: u32,
    wc_ok: u64,
    wc_bad: u64,
    planted: u64,
    planted_hit: u64,
    deferred: u64,
    uploads: u64,
    hazard_frames: u32,
    /// Pixels covered by quads (depth written) over all frames, and frames with live textures but no coverage.
    covered: u64,
    empty: u32,
}

fn hash(a: u32, b: u32) -> u32 {
    let mut x = a.wrapping_mul(0x9E37_79B9) ^ b.wrapping_mul(0x85EB_CA6B) ^ 0x5EED;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

fn words_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Image barrier (sync2), all mips/layers of `range`.
///
/// # Safety
/// `cb` is recording outside a render pass; `image` is live.
unsafe fn image_barrier(dev: &biscuit_gpu::Device, cb: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, (old, new): (vk::ImageLayout, vk::ImageLayout), src: (S, A), dst: (S, A)) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)];
    // SAFETY: caller contract.
    unsafe { dev.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

/// The FIFO of per-frame W page ranges.
#[derive(Default)]
struct Dyn {
    /// (frame, first page relative to `DYN_FIRST`, pages, outstanding A requests).
    live: VecDeque<(u32, u32, u32, usize)>,
    head: u32,
}

impl Dyn {
    /// Start of a free contiguous run of `n` pages, if any.
    fn fit(&self, n: u32) -> Option<u32> {
        let Some(&(_, tail, _, _)) = self.live.front() else { return (n <= DYN_PAGES).then_some(0) };
        if self.head > tail || (self.head == tail && self.live.is_empty()) {
            if self.head + n <= DYN_PAGES {
                Some(self.head)
            } else {
                (n <= tail).then_some(0)
            }
        } else {
            (self.head + n <= tail).then_some(self.head)
        }
    }
    /// Largest run `fit` can return now.
    fn max_fit(&self) -> u32 {
        let Some(&(_, tail, _, _)) = self.live.front() else { return DYN_PAGES };
        if self.head > tail { (DYN_PAGES - self.head).max(tail) } else { tail.saturating_sub(self.head) }
    }
}

struct R<'a, 'd> {
    ctx: &'a mut Ctx<'d>,
    a: &'a Args,
    sched: Schedule,
    streamer: Streamer,
    ring_b: StagingRing,
    stage_a: StagingBuffer,
    stage_b: StagingBuffer,
    detile: DetilePipeline,
    pipes: Pipes,
    instgen: [Pipe; 2],
    gfx: Pipe,
    /// `None` (transfer-hazard plant on a heap device): the UBO goes in the push set directly, at its bank offset.
    binder: Option<ConstantBinder>,
    images: Images,
    /// Push path: the image behind unused bindings.
    dummy: Option<ResidentImage>,
    slots: Vec<Slot>,
    texs: BTreeMap<u32, Tex>,
    active: BTreeSet<u32>,
    dyn_: Dyn,
    stream_frame: HashMap<RequestId, u32>,
    qpool: vk::QueryPool,
    c: Counters,
    stats: Stats,
    use_async: bool,
    /// A is sparse-resident when the device allows (off for `--plant-transfer-hazard`, which SyncVal must see).
    sparse_a: bool,
    /// `--plant-staging-reuse`: AUX value a submitted frame waits on that the host has not signalled yet.
    gate: Option<u64>,
    /// `shutdown` waited for every timeline: memory the GPU used may be freed.
    drained: bool,
}

/// Runs the frame loop; `out` receives the statistics (bench). Returns the pass verdict.
pub fn run(ctx: &mut Ctx<'_>, a: &Args, obj: &CodeObject, out: Option<&mut Stats>) -> Res<bool> {
    let dev = ctx.dev;
    let use_async = a.async_queue && dev.async_queue.is_some();
    if a.async_queue && !use_async {
        println!("render: --async-queue requested but the device has no async queue; running single-queue");
    }
    if use_async && (a.plant_staging_reuse || a.plant_transfer_hazard) {
        return Err("--async-queue cannot be combined with --plant-staging-reuse or --plant-transfer-hazard (they use the AUX timeline / the main queue's B3)".into());
    }
    let lifted = isa::lift(obj, dev)?;
    let mut pipes = Pipes::new(dev);
    let glsl = shaders::glslc("instgen", "comp", abi::INSTGEN_COMP, &[])?;
    let instgen = [pipes.compute(&lifted.spirv, lifted.push_bytes, lifted.subgroup, lifted.full)?, pipes.compute(&glsl, abi::INSTGEN_PUSH_BYTES as u32, None, false)?];
    let mut dummy = None;
    // Spec 12 §10: SyncVal (SDK 1.4.363) tracks neither descriptor-heap sampling nor sparse-resident images, so the
    // transfer-hazard plant runs on push descriptors with plain A images on every device.
    let plant_push = a.plant_transfer_hazard && dev.binding.heap.is_some();
    if plant_push {
        println!("render: --plant-transfer-hazard on a descriptor-heap device: push descriptors + plain A images (SDK 1.4.363 SyncVal tracks neither heap sampling nor sparse images)");
    }
    let heap = if plant_push { None } else { dev.binding.heap };
    let (images, binding) = match heap {
        Some(c) => {
            let s_res = c.min_sampler_reserved_embedded.max(c.min_sampler_reserved);
            let slot = c.image_size.max(c.buffer_size).next_multiple_of(c.image_align.max(c.buffer_align).max(1));
            let heaps = DescriptorHeaps::new(dev, c.min_resource_reserved + 4 * slot + 256 * slot, s_res + 16 * c.sampler_size)?;
            let l = heaps.resource_layout();
            let space = SlotSpace::new(l).map_err(|e| format!("{e:?}"))?;
            let b = Binding::Heap { slots: space.capacity(), first: l.reserved.next_multiple_of(l.align.max(1)), stride: l.size.next_multiple_of(l.align.max(1)) };
            (Images::Heap { heaps: Box::new(heaps), space }, b)
        }
        None => {
            let desc = TextureDesc { format: vk::Format::R8G8B8A8_UNORM, width: 1, height: 1, mips: 1, layers: 1, array_view: true };
            dummy = Some(ResidentImage::new(dev, desc, false)?);
            (Images::Push { push: Box::new(PushImages::new(dev)?) }, Binding::Push)
        }
    };
    let gfx = pipes.graphics(binding)?;
    let binder = if plant_push {
        // The heap device's `minUniformBufferOffsetAlignment` may exceed the 16 B `PushUbo` needs; the bank offsets
        // (`UBO_OFF` + multiples of `BANK_GROUP`) are legal UBO offsets as they are.
        let align = dev.binding.min_ubo_align.max(1);
        if dev.push_descriptor.is_none() || UBO_OFF % align != 0 || BANK_GROUP % align != 0 {
            return Err("--plant-transfer-hazard needs push descriptors with a UBO offset alignment dividing 1 KiB".into());
        }
        None
    } else {
        Some(ConstantBinder::new(dev, None)?)
    };
    let path = binder.as_ref().map_or("push-descriptor UBO".to_owned(), |b| format!("{:?}", b.path()));
    println!("render: binding {binding:?}, constant path {path}, async {use_async}, {} frames", a.frames);
    if !ctx.map_pages(0, ctx::pages(STATIC_BYTES), true)? {
        return Err("cannot allocate the static W pages".into());
    }
    let stage_a = StagingBuffer::new(dev, STAGING)?;
    let stage_b = StagingBuffer::new(dev, STAGING)?;
    let atom = stage_a.non_coherent_atom_size();
    let streamer = Streamer::new(StagingRing::new(STAGING, atom).map_err(|e| format!("{e}"))?);
    let ring_b = StagingRing::new(STAGING, atom).map_err(|e| format!("{e}"))?;
    let mut slots = Vec::new();
    for _ in 0..IN_FLIGHT {
        let cbs = ctx.command_buffers(2)?;
        let (cb, acb) = (*cbs.first().ok_or("cb")?, *cbs.get(1).ok_or("cb")?);
        let bank = ctx.host_buffer(2 * GROUPS as u64 * BANK_GROUP, vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let rb = ctx.host_buffer(WC_BASE + WCHECK, vk::BufferUsageFlags::TRANSFER_DST)?;
        let rt = [[Plain::target(dev, shaders::COLOR)?, Plain::target(dev, shaders::DEPTH)?], [Plain::target(dev, shaders::COLOR)?, Plain::target(dev, shaders::DEPTH)?]];
        slots.push(Slot { cb, acb, bank, rb, rt, pend: None });
    }
    // SAFETY: valid create info; destroyed at the end.
    let qpool = unsafe { dev.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * IN_FLIGHT as u32), None)? };
    let mut r = R {
        ctx,
        a,
        sched: Schedule::generate(schedule::SEED, a.frames)?,
        streamer,
        ring_b,
        stage_a,
        stage_b,
        detile: DetilePipeline::new(dev, DetileMode::Classic)?,
        pipes,
        instgen,
        gfx,
        binder,
        images,
        dummy,
        slots,
        texs: BTreeMap::new(),
        active: BTreeSet::new(),
        dyn_: Dyn::default(),
        stream_frame: HashMap::new(),
        qpool,
        c: Counters::default(),
        stats: Stats { lift_us: lifted.lift_us, ..Stats::default() },
        use_async,
        sparse_a: !a.plant_transfer_hazard,
        gate: None,
        drained: false,
    };
    let res = r.frames();
    let shutdown = r.shutdown();
    if let Some(o) = out {
        *o = std::mem::take(&mut r.stats);
    }
    let R { stage_a, stage_b, dummy, detile, images, binder, drained, .. } = r;
    if drained {
        drop((detile, images, binder));
        // SAFETY: `shutdown` waited for every timeline; nothing pending uses these.
        unsafe {
            stage_a.destroy(dev);
            stage_b.destroy(dev);
            if let Some(d) = dummy {
                d.destroy(dev);
            }
        }
    } else {
        let _leaked = std::mem::ManuallyDrop::new((detile, images, binder));
        println!("render: device not drained; staging buffers, pipelines, heaps and the dummy image are leaked, not freed under the GPU");
    }
    Ok(res? && shutdown?)
}

impl R<'_, '_> {
    fn frames(&mut self) -> Res<bool> {
        for f in 0..self.a.frames {
            self.frame(f)?;
        }
        for s in 0..IN_FLIGHT {
            self.retire_slot(s)?;
        }
        let c = &self.c;
        let plant = self.a.plant_bad_swizzle || self.a.plant_staging_reuse;
        println!(
            "render: {} frames (avg {:.1}% pixels covered, {} empty), {} uploads ({} deferred), RT_A != RT_B in {} frames, W-check {} ok / {} bad, planted regions {} detected {}, ring_full {}",
            self.a.frames,
            c.covered as f64 * 100.0 / (f64::from(self.a.frames.max(1)) * f64::from(abi::RT_W * abi::RT_H)),
            c.empty,
            c.uploads,
            c.deferred,
            c.rt_bad,
            c.wc_ok,
            c.wc_bad,
            c.planted,
            c.planted_hit,
            self.streamer.ring_full_count()
        );
        let rt_ok = c.rt_bad == 0 || plant || self.a.plant_transfer_hazard;
        let plant_ok = !plant || (c.planted > 0 && c.planted_hit == c.planted);
        if self.a.plant_transfer_hazard && c.hazard_frames == 0 {
            println!("render: no frame carried a SyncVal-checkable planted transfer hazard");
            return Ok(false);
        }
        Ok(rt_ok && c.wc_bad == 0 && c.empty == 0 && plant_ok)
    }

    /// Waits for slot `s`'s frame and verifies it.
    fn retire_slot(&mut self, s: usize) -> Res<()> {
        let Some(p) = self.slots.get_mut(s).and_then(|x| x.pend.take()) else { return Ok(()) };
        self.ctx.wait(MAIN, p.main)?;
        let slot = self.slots.get(s).ok_or("slot")?;
        let rb = &slot.rb;
        // SAFETY: `rb` is live and mapped; P5 copied both RTs into these ranges, then `barrier_readback_to_host`; the
        // submission completed (waited above) and this slot's next frame is recorded only after these borrows end.
        let (ca, da, cbb, db) = unsafe { (ctx::read(rb, 0, RT_BYTES as usize)?, ctx::read(rb, RT_BYTES, RT_BYTES as usize)?, ctx::read(rb, 2 * RT_BYTES, RT_BYTES as usize)?, ctx::read(rb, 3 * RT_BYTES, RT_BYTES as usize)?) };
        let row = abi::RT_W as usize * 4;
        let mut bad = Vec::new();
        if let Err(d) = crate::verify::compare(cbb, ca, row, 4) {
            bad.push(format!("colour: {d}"));
        }
        if let Err(d) = crate::verify::compare(db, da, row, 4) {
            bad.push(format!("depth: {d}"));
        }
        if p.frame + 1 == self.a.frames {
            let colours: std::collections::HashSet<&[u8]> = ca.chunks_exact(4).collect();
            println!("frame {}: {} distinct RT_A colours", p.frame, colours.len());
        }
        let one = 1.0f32.to_bits().to_le_bytes();
        let covered = da.chunks_exact(4).filter(|px| *px != one).count();
        self.c.covered += covered as u64;
        if covered == 0 && p.live > 0 {
            self.c.empty += 1;
            println!("frame {}: {} live textures but nothing drawn", p.frame, p.live);
        }
        if !bad.is_empty() {
            self.c.rt_bad += 1;
            if self.c.rt_bad <= 4 {
                println!("frame {}: RT_A != RT_B: {}", p.frame, bad.join("; "));
            }
        }
        for c in &p.checks {
            // SAFETY: as above; the W-check copy wrote this range before the same host barrier.
            let got = unsafe { ctx::read(rb, WC_BASE + c.rb, c.cpu.len())? };
            match (crate::verify::compare(&c.cpu, got, c.row, c.bpe), c.planted) {
                (Ok(()), false) => self.c.wc_ok += 1,
                (Ok(()), true) => println!("frame {}: planted region NOT detected: {}", p.frame, c.label),
                (Err(_), true) => self.c.planted_hit += 1,
                (Err(d), false) => {
                    self.c.wc_bad += 1;
                    if self.c.wc_bad <= 8 {
                        println!("frame {}: W-check mismatch {}: {d}", p.frame, c.label);
                    }
                }
            }
        }
        if self.ctx.dev.binding.timestamp_bits > 0 {
            let mut t = [0u64; 2];
            let q = 2 * s as u32;
            // SAFETY: both queries were written by the retired submission.
            if unsafe { self.ctx.dev.device.get_query_pool_results(self.qpool, q, &mut t, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                let bits = self.ctx.dev.binding.timestamp_bits;
                let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                let ticks = (t[1] & mask).wrapping_sub(t[0] & mask) & mask;
                self.stats.gpu_ms.push(ticks as f64 * f64::from(self.ctx.dev.binding.timestamp_period) / 1e6);
            }
        }
        for d in p.decoded {
            self.stats.latency_ms.push(stats::ms(d.elapsed()));
        }
        Ok(())
    }

    /// P0 bookkeeping after a poll: W outputs, image slots, texture destruction, heap slots.
    fn housekeeping(&mut self) -> Res<()> {
        self.ctx.poll()?;
        let done = self.ctx.done;
        let polled = self.streamer.poll(&done);
        self.ring_b.retire(&done);
        if let Images::Heap { space, .. } = &mut self.images {
            space.retire_completed(&done);
        }
        for id in polled.w_outputs {
            if let Some(f) = self.stream_frame.remove(&id) {
                if let Some(e) = self.dyn_.live.iter_mut().find(|e| e.0 == f) {
                    e.3 = e.3.saturating_sub(1);
                }
            }
        }
        while let Some(&(_, start, n, 0)) = self.dyn_.live.front() {
            if !self.ctx.map_pages(DYN_FIRST + start, n, false)? {
                break;
            }
            self.dyn_.live.pop_front();
        }
        if self.dyn_.live.is_empty() {
            self.dyn_.head = 0;
        }
        for t in polled.slots {
            if let Some(x) = self.texs.get_mut(&t) {
                x.pending = x.pending.saturating_sub(1);
            }
        }
        let dead: Vec<u32> = self.texs.iter().filter(|(_, t)| t.evicting && t.pending == 0 && t.last_use.is_retired(&done)).map(|(k, _)| *k).collect();
        for k in dead {
            if let Some(t) = self.texs.remove(&k) {
                t.destroy(self.ctx)?;
            }
        }
        Ok(())
    }

    fn evict(&mut self, id: u32) -> Res<()> {
        self.active.remove(&id);
        let Some(t) = self.texs.get_mut(&id) else { return Ok(()) };
        if t.evicting {
            return Ok(());
        }
        t.evicting = true;
        for s in t.streams.drain(..) {
            self.streamer.evict(s).map_err(|e| format!("evict: {e}"))?;
            t.pending += 1;
        }
        if let (Images::Heap { space, .. }, Some((sa, sb))) = (&mut self.images, t.slots) {
            space.retire(sa).map_err(|e| format!("{e:?}"))?;
            space.retire(sb).map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    }

    /// Creates the texture of request `id` (heap descriptors written). `None` when no heap slot is free (defer).
    fn create(&mut self, id: u32) -> Res<Option<Tex>> {
        let r = self.sched.requests.get(id as usize).ok_or("request")?;
        let mut t = Tex::new(self.ctx, r, self.sparse_a)?;
        if let Images::Heap { heaps, space } = &mut self.images {
            let (sa, sb) = match (space.alloc(), space.alloc()) {
                (Ok(a), Ok(b)) => (a, b),
                (a, b) => {
                    for s in [a, b].into_iter().flatten() {
                        space.retire(s).map_err(|e| format!("{e:?}"))?;
                    }
                    t.destroy(self.ctx)?;
                    return Ok(None);
                }
            };
            let layout = layout_for(self.ctx.dev.binding.unified_layouts, ImageUse::Sampled);
            for (s, img) in [(sa, &t.a), (sb, &t.b)] {
                let off = space.offset(s).map_err(|e| format!("{e:?}"))?;
                // SAFETY: live image; the slot was just allocated (writable, not in flight).
                unsafe { heaps.write_image(off, vk::DescriptorType::SAMPLED_IMAGE, &img.view_info(), layout)? };
            }
            t.slots = Some((sa, sb));
        }
        Ok(Some(t))
    }

    /// Rolls back an upload that never reached the GPU. Its `b_spans` stay reserved in `ring_b` (a FIFO cannot free
    /// a middle span): the frame's `ring_b.close(at_main)` closes them with the frame's submit, and `shutdown` closes
    /// anything still open after the drain, so `ring_b` is empty at shutdown.
    fn rollback(&mut self, up: Up) -> Res<()> {
        for (s, _) in up.streams {
            self.streamer.cancel(s).map_err(|e| format!("cancel: {e}"))?;
        }
        for s in up.taken {
            self.ctx.pool.cancel(s)?;
        }
        Ok(())
    }

    /// P0 upload selection: at most one due upload per texture, in request order, until a budget refuses (deferred).
    fn select(&mut self, f: u32, new_tex: &mut Vec<u32>) -> Res<Vec<Up>> {
        let cap = FRAME_W_CAP.min(u64::from(self.dyn_.max_fit()) * biscuit_gpu::WINDOW_PAGE);
        let mut w = 0u64;
        let mut ups = Vec::new();
        let ids: Vec<u32> = self.active.iter().copied().collect();
        for id in ids {
            let r = self.sched.requests.get(id as usize).ok_or("request")?.clone();
            let k = self.texs.get(&id).map_or(0, |t| t.next);
            let list = r.uploads();
            let Some(mips) = list.get(k).cloned() else { continue };
            if f < r.start + k as u32 {
                continue;
            }
            let need = tex::w_bytes(&r, &mips);
            if w + need > cap {
                self.c.deferred += 1;
                break;
            }
            if !self.texs.contains_key(&id) {
                match self.create(id)? {
                    Some(t) => {
                        self.texs.insert(id, t);
                        new_tex.push(id);
                    }
                    None => {
                        self.c.deferred += 1;
                        break;
                    }
                }
            }
            let t = self.texs.get(&id).ok_or("tex")?;
            let Some((tiles, tail, taken)) = t.alloc_tiles(self.ctx, &mips)? else {
                self.c.deferred += 1;
                break;
            };
            let mut up = Up { id, mips: mips.clone(), streams: Vec::new(), b_spans: Vec::new(), tiles, tail, taken, w_off: w, regions: Vec::new() };
            let surf = r.surface();
            let mut full = false;
            for slice in 0..r.slices {
                let len = surf.region_span(mips.start, slice)?.size;
                let sid = self.streamer.decoded(len).map_err(|e| format!("decoded: {e}"))?;
                match self.streamer.stage(sid) {
                    Ok(sp) => up.streams.push((sid, sp)),
                    Err(StreamError::RingFull(_)) => {
                        self.streamer.cancel(sid).map_err(|e| format!("cancel: {e}"))?;
                        full = true;
                        break;
                    }
                    Err(e) => return Err(format!("stage: {e}").into()),
                }
                let blen: u64 = mips.clone().map(|m| tex::region_bytes(&surf, r.fmt.bpe(), m)).sum();
                match self.ring_b.reserve(blen) {
                    Ok(sp) => up.b_spans.push(sp),
                    Err(StreamError::RingFull(_)) => {
                        full = true;
                        break;
                    }
                    Err(e) => return Err(format!("B staging: {e}").into()),
                }
            }
            if full {
                self.rollback(up)?;
                self.c.deferred += 1;
                break;
            }
            w += need;
            ups.push(up);
        }
        Ok(ups)
    }

    fn frame(&mut self, f: u32) -> Res<()> {
        let s = f as usize % IN_FLIGHT;
        self.retire_slot(s)?;
        let t0 = Instant::now();
        self.housekeeping()?;
        let fr = self.sched.frames.get(f as usize).ok_or("frame")?.clone();
        for &id in &fr.evict {
            self.evict(id)?;
        }
        for &id in &fr.new {
            self.active.insert(id);
        }
        let plant_staging = self.a.plant_staging_reuse && f % 16 == 4;
        if plant_staging {
            // Spec 06 check 3: an empty ring, so the planted frame's first span starts at offset 0.
            self.ctx.idle()?;
            self.housekeeping()?;
        }
        let mut new_tex = Vec::new();
        let mut ups = self.select(f, &mut new_tex)?;
        // W pages of this frame's detile outputs.
        let w_total: u64 = ups.iter().map(|u| self.sched.requests.get(u.id as usize).map_or(0, |r| tex::w_bytes(r, &u.mips))).sum();
        let n = ctx::pages(w_total);
        let mut dyn_start = 0;
        if n > 0 {
            match self.dyn_.fit(n) {
                Some(st) if self.ctx.map_pages(DYN_FIRST + st, n, true)? => dyn_start = st,
                _ => {
                    for u in ups.drain(..) {
                        self.rollback(u)?;
                        self.c.deferred += 1;
                    }
                }
            }
        }
        let n = if ups.is_empty() { 0 } else { n };
        let w_base = u64::from(DYN_FIRST + dyn_start) * biscuit_gpu::WINDOW_PAGE;
        // Build the CPU data, staging writes and push words; bind sparse tiles.
        let mut planted_span: Option<(Span, Vec<u8>)> = None;
        let plant_bad = self.a.plant_bad_swizzle;
        for u in &mut ups {
            let r = self.sched.requests.get(u.id as usize).ok_or("request")?;
            let surf = r.surface();
            let mut w_off = u.w_off;
            for (slice, ((_, sp), bsp)) in (0..r.slices).zip(u.streams.iter().zip(&u.b_spans)) {
                let mut tiled = vec![0u8; sp.len as usize];
                let mut b_off = bsp.offset;
                let src = self.stage_a.bda() + sp.offset;
                let window = self.ctx.window.address;
                let mut regs = tex::build_slice(r, &u.mips, slice, &mut tiled, src, |o| window + w_base + o, &mut w_off, &mut b_off, plant_bad)?;
                let span = surf.region_span(u.mips.start, slice)?;
                if span.size != sp.len {
                    return Err("staging span size differs from the region".into());
                }
                // SAFETY: `sp` and `bsp` were just staged from their rings, which reuse bytes only after the last
                // GPU read of them retired (R1); only this thread writes the staging buffers.
                unsafe { self.stage_a.write_span(sp.offset, &tiled)? };
                // SAFETY: as above; ring spans are `span_align`-aligned, so the widened range is `sp`'s.
                unsafe { self.stage_a.flush_span(self.ctx.dev, sp.offset, sp.len)? };
                for reg in &regs {
                    // SAFETY: as above, inside `bsp`.
                    unsafe { self.stage_b.write_span(reg.b_off, &reg.cpu)? };
                }
                // SAFETY: as above, for `bsp`.
                unsafe { self.stage_b.flush_span(self.ctx.dev, bsp.offset, bsp.len)? };
                if plant_staging && planted_span.is_none() && sp.offset == 0 {
                    for reg in &mut regs {
                        reg.planted = true;
                    }
                    planted_span = Some((*sp, tiled));
                }
                self.stats.staged_bytes += sp.len + bsp.len;
                u.regions.append(&mut regs);
            }
            if !u.tiles.is_empty() || !u.tail.is_empty() {
                let t = self.texs.get_mut(&u.id).ok_or("tex")?;
                // After every submission that used A (its all-mip init transition, copies, sampling).
                self.ctx.bind_image(&t.a, &u.tiles, &u.tail, t.last_use)?;
                t.tiles.append(&mut u.taken);
                t.tail_bound |= !u.tail.is_empty();
            }
        }
        if plant_staging && planted_span.is_none() {
            println!("frame {f}: staging plant skipped (no upload staged at offset 0)");
        }
        self.c.uploads += ups.len() as u64;
        for u in &ups {
            let t = self.texs.get_mut(&u.id).ok_or("tex")?;
            t.next += 1;
            t.resident_min = t.resident_min.min(u.mips.start);
            if t.decoded.is_none() {
                t.decoded = Some((f, t0));
            }
        }
        // Live table (request order) and draw batches.
        let live: Vec<u32> = self.active.iter().copied().filter(|id| self.texs.get(id).is_some_and(Tex::sampleable)).collect();
        let batches: Vec<Vec<u32>> = match self.images {
            Images::Heap { .. } => vec![live.clone()],
            Images::Push { .. } => {
                let mut b: Vec<Vec<u32>> = live.chunks(abi::TEXTURES_PER_DRAW).map(<[u32]>::to_vec).collect();
                if b.is_empty() {
                    b.push(Vec::new());
                }
                b
            }
        };
        let mut decoded = Vec::new();
        for id in &live {
            let t = self.texs.get_mut(id).ok_or("tex")?;
            if !t.sampled {
                t.sampled = true;
                if let Some((df, dt)) = t.decoded {
                    self.stats.latency_frames.push(f64::from(f - df));
                    decoded.push(dt);
                }
            }
        }
        self.write_bank(s, f, &batches)?;
        let checks = self.record(s, f, &ups, &new_tex, &batches, w_base, n, planted_span.is_some())?;
        // Submit.
        let dev = self.ctx.dev;
        let (cb, acb) = {
            let sl = self.slots.get(s).ok_or("slot")?;
            (sl.cb, sl.acb)
        };
        let static_pages = ctx::pages(STATIC_BYTES);
        let mut waits = self.ctx.epochs(0, static_pages)?.merge(self.ctx.epochs(DYN_FIRST + dyn_start, n)?);
        let ib = self.ctx.last(IBIND);
        if ib > 0 {
            waits = waits.after(Point { queue: IBIND, value: ib });
        }
        let mut aux_pt = None;
        if self.use_async {
            let prev = self.ctx.last(MAIN);
            let aw = if prev > 0 { waits.after(Point { queue: MAIN, value: prev }) } else { waits };
            let q = dev.async_queue.ok_or("async queue")?;
            let v = self.ctx.submit(q, &[acb], &aw, &[], AUX)?;
            aux_pt = Some(Point { queue: AUX, value: v });
            waits = waits.after(Point { queue: AUX, value: v });
        }
        let gate = self.ctx.peek(AUX);
        if planted_span.is_some() {
            waits = waits.after(Point { queue: AUX, value: gate });
        }
        let stages = [(AUX, S::COPY | S::FRAGMENT_SHADER)];
        let mv = self.ctx.submit(dev.queue, &[cb], &waits, if self.use_async { &stages } else { &[] }, MAIN)?;
        if planted_span.is_some() {
            // Until host-signalled below; `shutdown` opens it on any error exit so the drain never blocks on it.
            self.gate = Some(gate);
        }
        let main_pt = Point { queue: MAIN, value: mv };
        let at_main = RetireAt::NOW.after(main_pt);
        let at_all = aux_pt.map_or(at_main, |p| at_main.after(p));
        let at_detile = aux_pt.map_or(at_main, |p| RetireAt::NOW.after(p));
        self.streamer.submit_detile(at_detile);
        self.ring_b.close(at_main);
        let mut outstanding = 0;
        for u in &ups {
            let t = self.texs.get_mut(&u.id).ok_or("tex")?;
            for (sid, _) in &u.streams {
                self.streamer.copied(*sid, at_all).map_err(|e| format!("copied: {e}"))?;
                self.streamer.resident(*sid, u.id).map_err(|e| format!("resident: {e}"))?;
                t.streams.push(*sid);
                self.stream_frame.insert(*sid, f);
                outstanding += 1;
            }
        }
        for id in new_tex.iter().chain(ups.iter().map(|u| &u.id)).chain(live.iter()) {
            if let Some(t) = self.texs.get_mut(id) {
                t.last_use = t.last_use.merge(at_all);
            }
        }
        for id in &live {
            let t = self.texs.get(id).ok_or("tex")?;
            for sid in &t.streams {
                self.streamer.sampled(*sid, at_main).map_err(|e| format!("sampled: {e}"))?;
            }
            if let (Images::Heap { space, .. }, Some((sa, sb))) = (&mut self.images, t.slots) {
                space.used_at(sa, main_pt).map_err(|e| format!("{e:?}"))?;
                space.used_at(sb, main_pt).map_err(|e| format!("{e:?}"))?;
            }
        }
        self.ctx.used(0, static_pages, main_pt)?;
        if n > 0 {
            self.ctx.used(DYN_FIRST + dyn_start, n, main_pt)?;
            if let Some(p) = aux_pt {
                self.ctx.used(DYN_FIRST + dyn_start, n, p)?;
            }
            self.dyn_.live.push_back((f, dyn_start, n, outstanding));
            self.dyn_.head = dyn_start + n;
        }
        if let Some((sp, tiled)) = planted_span {
            // Spec 06 check 3 / spec 12 §10: retire the ring against a forged completion of the gated submit, stage a
            // decoy over the planted span and overwrite it, then open the gate.
            let mut forged = self.ctx.done;
            forged.observe(MAIN, mv);
            forged.observe(AUX, gate);
            self.streamer.plant_staging_reuse(&forged);
            let decoy = self.streamer.decoded(sp.len).map_err(|e| format!("decoy: {e}"))?;
            let dsp = self.streamer.stage(decoy).map_err(|e| format!("decoy stage: {e}"))?;
            if dsp.offset != sp.offset {
                return Err(format!("decoy span at {} instead of {}", dsp.offset, sp.offset).into());
            }
            let bad: Vec<u8> = tiled.iter().map(|b| !b).collect();
            // SAFETY: planted fault: the work that reads this span is still gated on the unsignalled AUX gate, so
            // no GPU access overlaps the write; the overwrite itself is the staging reuse the check must catch.
            unsafe { self.stage_a.write_span(dsp.offset, &bad)? };
            // SAFETY: as above; the decoy span is `span_align`-aligned and no GPU work has touched it yet.
            unsafe { self.stage_a.flush_span(dev, dsp.offset, dsp.len)? };
            self.streamer.cancel(decoy).map_err(|e| format!("decoy cancel: {e}"))?;
            self.open_gate()?;
            println!("frame {f}: staging-reuse planted ({} bytes at offset {})", sp.len, sp.offset);
        }
        self.stats.cpu_ms.push(stats::ms(t0.elapsed()));
        self.stats.frames += 1;
        self.stats.ring_full = self.streamer.ring_full_count();
        let sl = self.slots.get_mut(s).ok_or("slot")?;
        sl.pend = Some(Pend { frame: f, main: mv, live: live.len(), checks, decoded });
        Ok(())
    }

    /// Host-signals the pending `--plant-staging-reuse` gate, if any.
    fn open_gate(&mut self) -> Res<()> {
        if let Some(g) = self.gate {
            self.ctx.host_signal(AUX, g)?;
            self.ctx.claim(AUX);
            self.gate = None;
        }
        Ok(())
    }

    /// FrameRef, live table and UBO constants of every (path, batch) of slot `s`.
    fn write_bank(&self, s: usize, f: u32, batches: &[Vec<u32>]) -> Res<()> {
        let bank = &self.slots.get(s).ok_or("slot")?.bank;
        for (p, path_static) in [(0usize, 0u64), (1, 1)] {
            for (g, ids) in batches.iter().enumerate() {
                let base = (p * GROUPS + g) as u64 * BANK_GROUP;
                let mut table = Vec::new();
                for (k, id) in ids.iter().enumerate() {
                    let t = self.texs.get(id).ok_or("tex")?;
                    let r = self.sched.requests.get(*id as usize).ok_or("request")?;
                    let slot = match (&self.images, t.slots) {
                        (Images::Heap { .. }, Some((sa, sb))) => if p == 0 { sa.index() } else { sb.index() },
                        _ => k as u32,
                    };
                    table.extend_from_slice(&[slot, t.resident_min, r.mips - 1, r.width, r.height, r.slices, r.fmt.kind(), 0]);
                }
                let fr = [f, ids.len() as u32, 0, 0, hash(f, g as u32), hash(g as u32, 7), hash(f ^ 0xA5A5, 3), hash(11, f)];
                // SAFETY: slot `s`'s bank is read only by slot `s`'s submission, which `frame` retired before
                // calling this (`retire_slot`); only this thread writes it.
                unsafe { bank.write(base, &words_bytes(&fr))? };
                // SAFETY: as above.
                unsafe { bank.write(base + LIVE_OFF, &words_bytes(&table))? };
                let inst = self.ctx.w_addr(static_off(s, path_static as usize, g));
                // SAFETY: as above.
                unsafe { bank.write(base + UBO_OFF, &words_bytes(&[inst as u32, (inst >> 32) as u32, g as u32 * 256, 0]))? };
            }
        }
        Ok(())
    }

    /// Records the frame's command buffers; returns the W-check list.
    #[allow(clippy::too_many_arguments)]
    fn record(&mut self, s: usize, f: u32, ups: &[Up], new_tex: &[u32], batches: &[Vec<u32>], w_base: u64, n: u32, gated: bool) -> Res<Vec<Check>> {
        let dev = self.ctx.dev;
        let d = &dev.device;
        let unified = dev.binding.unified_layouts;
        let sampled = layout_for(unified, ImageUse::Sampled);
        let (cb, acb) = {
            let sl = self.slots.get(s).ok_or("slot")?;
            (sl.cb, sl.acb)
        };
        self.ctx.begin(cb)?;
        if self.use_async {
            self.ctx.begin(acb)?;
        }
        let q = 2 * s as u32;
        let (sched, ua) = (&self.sched, self.use_async);
        let on_async = |id: u32| ua && sched.requests.get(id as usize).is_some_and(|r| r.fmt != crate::payload::Format::D32);
        let dcb = if self.use_async { acb } else { cb };
        // SAFETY: (whole block) `cb`/`acb` are recording outside any render pass on queues of the work family (graphics +
        // compute); every buffer, image and pipeline used is live until this frame's slot retires; ranges lie in their
        // objects; ordering follows spec 12 §7 (B1–B4, semaphores between queues).
        unsafe {
            d.cmd_reset_query_pool(cb, self.qpool, q, 2);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, self.qpool, q);
            if let (0, Some(dummy)) = (f, &self.dummy) {
                biscuit_gpu::barrier_image_init(dev, cb, dummy);
            }
            for id in new_tex {
                let t = self.texs.get(id).ok_or("tex")?;
                biscuit_gpu::barrier_image_init(dev, if on_async(*id) { acb } else { cb }, &t.a);
                biscuit_gpu::barrier_image_init(dev, cb, &t.b);
            }
            if gated {
                // `--plant-staging-reuse`: the host rewrites (and flushes) staging after this submit and before
                // signalling the gate it waits on; make those host writes visible to the detile reads.
                let b = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(S::HOST)
                    .src_access_mask(A::HOST_WRITE)
                    .dst_stage_mask(S::COMPUTE_SHADER)
                    .dst_access_mask(A::SHADER_STORAGE_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.stage_a.buffer())
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                d.cmd_pipeline_barrier2(dcb, &vk::DependencyInfo::default().buffer_memory_barriers(&b));
            }
            // P2: detile (A) and B1.
            for u in ups {
                for reg in &u.regions {
                    self.detile.record_dispatch(dcb, &reg.words, reg.ext)?;
                }
            }
            if n > 0 {
                biscuit_gpu::barrier_detile_to_copy(dev, dcb, self.ctx.window.buffer, w_base, u64::from(n) * biscuit_gpu::WINDOW_PAGE);
            }
            // P3: copies into A (B2 → copy → B3) and B.
            let (mut ups_n, mut sparse_n) = (0, 0);
            for u in ups {
                let t = self.texs.get(&u.id).ok_or("tex")?;
                let qcb = if on_async(u.id) { acb } else { cb };
                let range = t.a.subresource_range(u.mips.start, u.mips.len() as u32);
                biscuit_gpu::barrier_image_prep(dev, qcb, t.a.image, range, sampled, true);
                let regions: Vec<_> = u.regions.iter().map(|g| biscuit_gpu::CopyRegion { buffer_offset: w_base + g.w_off, row_bytes: g.pitch, mip: g.mip, layer: g.slice }).collect();
                biscuit_gpu::copy_buffer_to_image(dev, qcb, self.ctx.window.buffer, &t.a, &regions)?;
                if self.a.plant_transfer_hazard {
                    // Spec 12 §10: B3 dropped. The layout still changes (no VUID), but nothing orders the sampling after
                    // the copy: SyncVal must report READ-AFTER-WRITE at the draw sampling A.
                    ups_n += 1;
                    sparse_n += usize::from(t.a.sparse().is_some());
                    let copy = biscuit_gpu::copy_dst_layout(unified);
                    if copy != sampled {
                        image_barrier(dev, qcb, t.a.image, range, (copy, sampled), (S::COPY, A::TRANSFER_WRITE), (S::NONE, A::NONE));
                    }
                } else {
                    biscuit_gpu::barrier_copy_to_sample(dev, qcb, t.a.image, range);
                }
                let range_b = t.b.subresource_range(u.mips.start, u.mips.len() as u32);
                biscuit_gpu::barrier_image_prep(dev, cb, t.b.image, range_b, sampled, true);
                let regions: Vec<_> = u.regions.iter().map(|g| biscuit_gpu::CopyRegion { buffer_offset: g.b_off, row_bytes: g.pitch, mip: g.mip, layer: g.slice }).collect();
                biscuit_gpu::copy_buffer_to_image(dev, cb, self.stage_b.buffer(), &t.b, &regions)?;
                biscuit_gpu::barrier_copy_to_sample(dev, cb, t.b.image, range_b);
            }
            if ups_n > 0 {
                // SyncVal (SDK 1.4.363) tracks neither sparse-resident images nor descriptor-heap sampling [M]: only
                // push-descriptor frames with an upload into a plain A carry a checkable hazard; the parent requires
                // a READ-AFTER-WRITE after each mark.
                if matches!(self.images, Images::Push { .. }) && sparse_n < ups_n {
                    self.c.hazard_frames += 1;
                    println!("{PLANT_MARK} {f}: {ups_n} uploads, {} into fully bound A", ups_n - sparse_n);
                } else {
                    println!("planted transfer hazard frame {f}: {ups_n} uploads, not SyncVal-checkable (sparse A or heap sampling)");
                }
            }
        }
        // W-check: planted regions first, then everything else within the budget.
        let mut checks = Vec::new();
        let mut copies = Vec::new();
        let mut used = 0u64;
        let mut order: Vec<(&Up, &Region)> = ups.iter().flat_map(|u| u.regions.iter().map(move |g| (u, g))).collect();
        order.sort_by_key(|(_, g)| !g.planted);
        for (u, g) in order {
            let len = g.cpu.len() as u64;
            if used + len > WCHECK {
                if g.planted {
                    return Err("planted region exceeded W-check budget".into());
                }
                continue;
            }
            let r = self.sched.requests.get(u.id as usize).ok_or("request")?;
            if g.planted {
                self.c.planted += 1;
            }
            copies.push(vk::BufferCopy { src_offset: w_base + g.w_off, dst_offset: WC_BASE + used, size: len });
            checks.push(Check { rb: used, cpu: g.cpu.clone(), row: g.pitch as usize, bpe: r.fmt.bpe(), planted: g.planted, label: format!("request {} {:?} {:?} mip {} slice {}", u.id, r.fmt, r.swizzle, g.mip, g.slice) });
            used = (used + len).next_multiple_of(tex::ALIGN);
        }
        let sl = self.slots.get(s).ok_or("slot")?;
        let static_base = static_off(s, 0, 0);
        let layouts_rt = [vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL];
        // SAFETY: as above.
        unsafe {
            if !copies.is_empty() {
                d.cmd_copy_buffer(cb, self.ctx.window.buffer, sl.rb.buffer, &copies);
            }
            // P1: instgen (A lifted, B glslc), then B4.
            for (p, pipe) in self.instgen.iter().enumerate() {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe);
                for g in 0..batches.len() {
                    let fr = sl.bank.address + (p * GROUPS + g) as u64 * BANK_GROUP;
                    let o = self.ctx.w_addr(static_off(s, p, g));
                    let push = [fr, o, o + IDX_OFF, o + DRAW_OFF];
                    let bytes: Vec<u8> = push.iter().flat_map(|a| a.to_le_bytes()).collect();
                    d.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    d.cmd_dispatch(cb, abi::QUADS / 64, 1, 1);
                }
            }
            biscuit_gpu::barrier_compute_to_draw(dev, cb, self.ctx.window.buffer, static_base, 2 * GROUPS as u64 * GROUP_BYTES);
            // P4: render targets → attachments (WAR against the previous readback of this slot).
            for (k, aspect) in [vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH].into_iter().enumerate() {
                let dst = if k == 0 {
                    (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE)
                } else {
                    (S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE)
                };
                for rt in &sl.rt {
                    image_barrier(dev, cb, rt[k].image, shaders::range(aspect), (vk::ImageLayout::UNDEFINED, layouts_rt[k]), (S::COPY, A::NONE), dst);
                }
            }
            if let Images::Heap { heaps, .. } = &self.images {
                heaps.bind(cb);
            }
            let target = PushTarget { bind_point: vk::PipelineBindPoint::GRAPHICS, layout: self.gfx.layout, set: 0, stages: vk::ShaderStageFlags::VERTEX };
            for (p, rt) in sl.rt.iter().enumerate() {
                let color = [vk::RenderingAttachmentInfo::default()
                    .image_view(rt[0].view)
                    .image_layout(layouts_rt[0])
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
                let depth = vk::RenderingAttachmentInfo::default()
                    .image_view(rt[1].view)
                    .image_layout(layouts_rt[1])
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
                let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: abi::RT_W, height: abi::RT_H } };
                let info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color).depth_attachment(&depth);
                d.cmd_begin_rendering(cb, &info);
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.gfx.pipe);
                for (g, ids) in batches.iter().enumerate() {
                    let src = ConstantSource {
                        buffer: sl.bank.buffer,
                        buffer_size: sl.bank.bytes,
                        address: sl.bank.address,
                        offset: (p * GROUPS + g) as u64 * BANK_GROUP + UBO_OFF,
                        range: 16,
                    };
                    match (&self.binder, &dev.push_descriptor) {
                        (Some(b), _) => b.bind(cb, 0, &src, &target)?,
                        (None, Some(pd)) => {
                            let info = [vk::DescriptorBufferInfo { buffer: src.buffer, offset: src.offset, range: src.range }];
                            let w = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&info)];
                            pd.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::GRAPHICS, self.gfx.layout, 0, &w);
                        }
                        (None, None) => return Err("no constant binder".into()),
                    }
                    if let (Images::Push { push }, Some(dummy)) = (&self.images, &self.dummy) {
                        let mut imgs = Vec::new();
                        for k in 0..abi::TEXTURES_PER_DRAW {
                            let view = match ids.get(k).and_then(|id| self.texs.get(id)) {
                                Some(t) => if p == 0 { t.a.view } else { t.b.view },
                                None => dummy.view,
                            };
                            let info = vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: sampled };
                            imgs.push(PushImage { binding: k as u32 + 1, ty: vk::DescriptorType::SAMPLED_IMAGE, info });
                        }
                        push.push(cb, &target, &imgs)?;
                    }
                    let o = static_off(s, p, g);
                    d.cmd_bind_index_buffer(cb, self.ctx.window.buffer, o + IDX_OFF, vk::IndexType::UINT32);
                    d.cmd_draw_indexed_indirect(cb, self.ctx.window.buffer, o + DRAW_OFF, 1, 20);
                }
                d.cmd_end_rendering(cb);
            }
            // P5: readback.
            for (p, rt) in sl.rt.iter().enumerate() {
                for (k, aspect) in [vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH].into_iter().enumerate() {
                    biscuit_gpu::barrier_rt_to_readback(dev, cb, rt[k].image, shaders::range(aspect), layouts_rt[k]);
                    let region = [vk::BufferImageCopy::default()
                        .buffer_offset((2 * p + k) as u64 * RT_BYTES)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: abi::RT_W, height: abi::RT_H, depth: 1 })];
                    d.cmd_copy_image_to_buffer(cb, rt[k].image, biscuit_gpu::copy_src_layout(unified), sl.rb.buffer, &region);
                }
            }
            biscuit_gpu::barrier_readback_to_host(dev, cb, sl.rb.buffer, 0, vk::WHOLE_SIZE);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.qpool, q + 1);
        }
        self.ctx.end(cb)?;
        if self.use_async {
            self.ctx.end(acb)?;
        }
        Ok(checks)
    }

    /// Evicts everything, drains the GPU and frees every resource; checks for leaks.
    fn shutdown(&mut self) -> Res<bool> {
        // An error between a gated submit and its host signal leaves the gate closed: open it before draining.
        self.open_gate()?;
        self.ctx.idle()?;
        // Spans reserved by a frame that failed before its submit never reached the GPU (drained above).
        self.ring_b.close(RetireAt::NOW);
        let ids: Vec<u32> = self.texs.keys().copied().collect();
        for id in ids {
            self.evict(id)?;
        }
        self.ctx.idle()?;
        for _ in 0..4 {
            self.housekeeping()?;
            self.ctx.idle()?;
        }
        let dev = self.ctx.dev;
        let heap_live = match &self.images {
            Images::Heap { space, .. } => space.live() + space.retiring(),
            Images::Push { .. } => 0,
        };
        let leaks = [
            ("textures", self.texs.len()),
            ("streamer records", self.streamer.live()),
            ("staging A bytes", self.streamer.ring().used() as usize),
            ("staging B bytes", self.ring_b.used() as usize),
            ("W frame ranges", self.dyn_.live.len()),
            ("heap slots", heap_live),
        ];
        let leaked: Vec<String> = leaks.iter().filter(|(_, n)| *n > 0).map(|(k, n)| format!("{k} {n}")).collect();
        println!("render shutdown: {}", if leaked.is_empty() { "no leaks (textures, streamer records, staging rings, W ranges, heap slots)".to_owned() } else { format!("LEAKS: {}", leaked.join(", ")) });
        if !self.ctx.map_pages(0, ctx::pages(STATIC_BYTES), false)? {
            return Err("cannot unbind the static W pages".into());
        }
        self.ctx.idle()?;
        self.drained = true;
        // SAFETY: the device is idle; each object is destroyed once.
        unsafe {
            for sl in self.slots.drain(..) {
                sl.bank.destroy(dev);
                sl.rb.destroy(dev);
                for rt in sl.rt.iter().flatten() {
                    rt.destroy(dev);
                }
            }
            dev.device.destroy_query_pool(self.qpool, None);
            self.pipes.destroy();
        }
        Ok(leaked.is_empty())
    }
}

/// Window offset of the instgen outputs of (slot, path, batch).
fn static_off(s: usize, p: usize, g: usize) -> u64 {
    ((s * 2 + p) * GROUPS + g) as u64 * GROUP_BYTES
}
