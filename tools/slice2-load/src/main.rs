//! `slice2-load`: the Slice 2 gate harness (Stage 2D). Drives the production binding code of `biscuit-frame` and
//! `biscuit-gpu` against a real device and checks every result by GPU readback. Not runtime code: it lives outside
//! `crates/` and is the only Slice 2 code allowed to wait on the GPU (to verify, to wait out `Exhausted`, to hold a
//! gated bind, at shutdown).
//!
//! ```text
//! slice2-load [--frames N] [--draws N] [--seed S] [--uuid HEX32] [--list] [--gate N] [--gate-ms MS] [--separate-queue]
//!             [--plant-hazard] [--plant-stale] [--plant-slot-rewrite]
//! ```
//! Each constant path (the device's chosen one, then explicit `Bda`) runs `--frames` frames, up to 3 in flight. A frame:
//! 1. **Remaps**: odd frames move the alias set to a fresh slot: `SlotWriters::refresh(C)` (C shares the slot of A and
//!    B and was never written itself, so only the refresh carries the writes made through A and B), `D -> AliasOf(C)`,
//!    `A -> Alloc`, `B, C -> AliasOf(A)`. Then (I3) two of the 8 constant pages move to fresh slots, filled with a
//!    per-slot tag through a plain buffer over the slab. `--gate N` holds every Nth constant bind behind a host-signalled
//!    timeline until the frame has had `--gate-ms` (default 20) to finish: a frame finishing first overtook its bind.
//!    The submission waits on `Batch::wait` (merged `required_epoch`); `--plant-stale` (implies `--gate 1` and
//!    `--separate-queue`) drops the constant pages remapped in the frame from that wait, and the readback must then show
//!    stale constants. Binds go to the work queue unless `--separate-queue`: both drivers run a bind on the work queue
//!    before later submits, which hides a skipped wait, so only the separate bind queue makes the fault observable.
//! 2. **I10** (transfer, outside the render pass; `Batch::new` seeds the writes earlier submissions left unsynchronised):
//!    lead: odd frames read the previous frame's tail write through D (cross-submission RAW: barrier asked), even frames
//!    write through A first (cross-submission WAW: `AliasWriteHazard`, then the guest barrier). Then write via A; a write
//!    via B must be rejected; guest barrier; write via B; read via A (barrier asked) and via B to readback; tail write
//!    via B (write after read: barrier asked), left unsynchronised for the next frame. Only the tracker's answers emit
//!    barriers: no frame-wide barrier touches the window. `--plant-hazard` omits them (seen by readback: SyncVal does
//!    not track sparse buffers) and copies both reads into one readback range unsynchronised (seen by SyncVal).
//! 3. **Constants**: `--draws` one-point draws, each binding bank 0 with `ConstantBinder::bind` at a random 16 B-aligned
//!    base in the constant pages (+0/+16/+32/+48 mod 64), its fragment writing the block it read to pixel `i`. The
//!    encode loop (`Batch::draw` + `ConstantBinder::bind` + `vkCmdDraw`) is timed per 1,000 draws (Gate 8.6).
//! 4. **Images/samplers**: `ImageBackend` draws sampling 6 images through 3 sampler states (repeat / clamp / mirror,
//!    nearest) at out-of-range texel coordinates. Heap: image descriptors in recycled resource-heap slots (14 slots for 6
//!    per frame, so `Exhausted` occurs), samplers embedded in pipelines and in recycled sampler-heap slots, layouts
//!    `GENERAL` (`VK_KHR_unified_image_layouts`). Push fallback: push descriptors, `SHADER_READ_ONLY_OPTIMAL` layout.
//!    `--plant-slot-rewrite` (heap): after each submit, `SlotSpace` must refuse every in-flight slot; the harness then
//!    rewrites them anyway with another image, and the readback must show it.
//!
//! Validation messages are counted from the layer output by the caller (`VK_INSTANCE_LAYERS`, `VK_LAYER_VALIDATE_SYNC`).

mod gfx;

use ash::vk;
use biscuit_frame::slots::{DescSlot, EmbeddedSamplers, SamplerKey, SlotError, SlotSpace};
use biscuit_frame::track::{Batch, DrawError, SlotWriters, Use};
use biscuit_gpu::{
    BoundBuffer, Choice, ConstantBinder, ConstantPath, ConstantSource, DescriptorHeaps, Device, ImageBackend, ImageUse, PushImage, PushImages,
    PushTarget, Slab, SparseBinder, SparseWindow, Submitter, Timeline, WINDOW_PAGE, alias_barrier, ext, layout_for,
};
use biscuit_mem::page::{GuestPage, PageTable, Slot};
use biscuit_mem::pool::PagePool;
use biscuit_mem::remap::{Remap, RemapOp, Target};
use biscuit_mem::timeline::{Completed, Point, QueueId, RetireAt};
use gfx::{Gfx, Pipe, TEX, W};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Guest pages 0..8 hold constant buffers.
const CONST_PAGES: u32 = 8;
/// The alias set (guest pages on one physical slot): A and B carry the I10 sequence, C is the refreshed alias source,
/// D re-aliases the previous slot through C.
const ALIAS_A: u32 = 16;
const ALIAS_B: u32 = 17;
const ALIAS_C: u32 = 18;
const ALIAS_D: u32 = 19;
/// Window size in pages.
const WINDOW_PAGES: u32 = 32;
/// Frames in flight.
const IN_FLIGHT: usize = 3;
/// Sampled images and their sampler states.
const NI: usize = 6;
const MODES: [vk::SamplerAddressMode; 3] = [vk::SamplerAddressMode::REPEAT, vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::SamplerAddressMode::MIRRORED_REPEAT];
/// Texel coordinates sampled per (image, sampler), most outside `0..TEX`.
const COORDS: [(i32, i32); 4] = [(-3, 1), (5, 2), (6, -2), (9, 7)];
/// Heap slots: resource (6 images per frame, 3 frames in flight) and sampler (3 per frame).
const RES_SLOTS: u64 = 14;
const SMP_SLOTS: u64 = 5;
/// Bytes of each I10 readback (two 64 B writes), and of the tail write / lead read.
const I10_BYTES: u64 = 128;
const TAIL_BYTES: u64 = 64;
/// End of each readback slot: read via A, read via B, lead read.
const I10_AREA: u64 = 2 * I10_BYTES + TAIL_BYTES;
/// Draws per Gate 8.6 timing sample.
const ENCODE_CHUNK: usize = 1000;

/// xorshift64*: deterministic, seedable, dependency-free.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

fn pg(n: u32) -> Res<GuestPage> {
    GuestPage::new(n).ok_or_else(|| "guest page".into())
}

fn dbg<E: std::fmt::Debug>(e: E) -> Box<dyn std::error::Error> {
    format!("{e:?}").into()
}

/// Word `w` (0..16384) of a constant page whose slot carries `tag`: unique per (tag, word).
fn word(tag: u32, w: u64) -> u32 {
    (tag << 16) | w as u32
}

/// The 16 B block a constant read at guest `base` must return when its page's slot carries `tag`.
fn block(tag: u32, base: u64) -> [u32; 4] {
    let w = (base % WINDOW_PAGE) / 4;
    [word(tag, w), word(tag, w + 1), word(tag, w + 2), word(tag, w + 3)]
}

/// Texel (x, y) of sampled image `k`.
fn texel(k: usize, x: u32, y: u32) -> [u32; 4] {
    [k as u32 * 1000 + y * TEX + x, k as u32, x, y]
}

/// Nearest-filter addressing of integer texel coordinate `n` (Vulkan spec "Wrapping Operation").
fn address(mode: vk::SamplerAddressMode, n: i32) -> u32 {
    let s = TEX as i32;
    let t = match mode {
        vk::SamplerAddressMode::REPEAT => n.rem_euclid(s),
        vk::SamplerAddressMode::MIRRORED_REPEAT => {
            let t = n.rem_euclid(2 * s);
            if t < s { t } else { 2 * s - 1 - t }
        }
        _ => n.clamp(0, s - 1),
    };
    t as u32
}

/// Bytes `len` of the I10 write `k` of frame `f`.
fn pattern(f: u64, k: u64, len: usize) -> Vec<u8> {
    let mut x = (f << 8) ^ k ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (x >> 56) as u8
        })
        .collect()
}

/// Percentile `p` (0..=1) of sorted `v`.
fn pct(v: &[f64], p: f64) -> f64 {
    v.get(((v.len() as f64 - 1.0) * p).round() as usize).copied().unwrap_or(0.0)
}

struct Opts {
    frames: u64,
    draws: u32,
    seed: u64,
    gate_every: u64,
    gate_ms: u64,
    separate_queue: bool,
    plant_hazard: bool,
    plant_stale: bool,
    plant_slot_rewrite: bool,
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn parse_uuid(hex: &str) -> Res<[u8; 16]> {
    let mut out = [0u8; 16];
    if hex.len() != 32 {
        return Err("--uuid takes 32 hex digits".into());
    }
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(hex.get(2 * i..2 * i + 2).ok_or("bad uuid")?, 16)?;
    }
    Ok(out)
}

/// What the I10 sequence of a frame starts with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lead {
    /// First frame: nothing earlier to synchronise with.
    None,
    /// Odd frames: read the previous frame's tail write through D (cross-submission read after write).
    Raw,
    /// Even frames: write through A while the previous tail write through B may be in flight.
    Waw,
}

/// Counters of one constant-path run.
#[derive(Default)]
struct Stats {
    frames: u64,
    draws: u64,
    /// Wrong constant reads by base mod 64: +0/+16/+32/+48.
    cbv_bad: [u64; 4],
    /// Wrong constant reads of a page remapped in the same frame (I3).
    stale: u64,
    /// Reads of pages remapped in the same frame.
    fresh_reads: u64,
    remaps: u64,
    /// Frames whose `Batch::wait` was below a bind epoch of a page they touch.
    merge_miss: u64,
    /// `DrawSync::barrier` where none was expected (constant reads, first writes).
    unexpected_sync: u64,
    img_draws: u64,
    img_bad: u64,
    i10_rejected: u64,
    i10_not_rejected: u64,
    i10_barriers: u64,
    i10_no_barrier: u64,
    i10_tail_barriers: u64,
    i10_reads: u64,
    i10_bad: u64,
    /// Cross-submission leads: barrier asked (RAW), write rejected (WAW), earlier writer already completed, wrong answer.
    xsub_raw: u64,
    xsub_waw: u64,
    xsub_retired: u64,
    xsub_missed: u64,
    refreshes: u64,
    /// `refresh` copied an in-flight writer of the slot into C; the writer had completed; refresh result wrong.
    refresh_propagated: u64,
    refresh_pruned: u64,
    refresh_bad: u64,
    planted: u64,
    slot_writes: u64,
    slot_reuse: u64,
    exhausted: u64,
    inflight_rewrites: u64,
    /// `--plant-slot-rewrite`: in-flight slots `SlotSpace` refused, and rewritten anyway.
    slot_refused: u64,
    slot_forced: u64,
    gated: u64,
    gate_held: u64,
    gate_overtook: u64,
    verify_waits: u64,
    /// Gate 8.6: microseconds per `ENCODE_CHUNK` constant draws.
    encode_us: Vec<f64>,
}

impl Stats {
    /// Every check passed, except the faults a planted run expects (checked by its own verdict).
    fn clean(&self, o: &Opts) -> bool {
        let stale_ok = o.plant_stale || (self.cbv_bad.iter().sum::<u64>() == 0 && self.stale == 0 && self.gate_overtook == 0);
        let leads = self.xsub_raw + self.xsub_waw + self.xsub_retired;
        // With frames in flight the previous frame is normally still running; a planted stale run lets it finish.
        let in_flight_seen = o.plant_stale || ((leads == 0 || self.xsub_raw + self.xsub_waw > 0) && (self.refreshes == 0 || self.refresh_propagated > 0));
        stale_ok
            && self.merge_miss == 0
            && self.unexpected_sync == 0
            && (o.plant_slot_rewrite || self.img_bad == 0)
            && (o.plant_hazard || self.i10_bad == 0)
            && self.i10_not_rejected == 0
            && self.i10_no_barrier == 0
            && self.i10_rejected == self.frames
            && self.i10_tail_barriers == self.frames
            && self.xsub_missed == 0
            && in_flight_seen
            && self.refresh_bad == 0
            && self.refresh_propagated + self.refresh_pruned == self.refreshes
            && self.inflight_rewrites == 0
            && self.draws > 0
            && self.img_draws > 0
    }
}

/// One submitted frame's expectations, checked once it retires.
struct Pending {
    value: u64,
    slot: usize,
    /// Constant draws: (guest base, expected block, page remapped this frame).
    cbv: Vec<(u64, [u32; 4], bool)>,
    /// Image draws, after the constant draws.
    img: Vec<[u32; 4]>,
    /// Expected bytes of both I10 reads, and of the lead read (odd frames).
    i10: Vec<u8>,
    lead: Option<Vec<u8>>,
}

/// The image/sampler backend with its harness state.
#[allow(clippy::large_enum_variant, reason = "exactly one value per run")]
enum Images {
    Heap { heaps: Box<DescriptorHeaps>, res: SlotSpace, smp: SlotSpace, embedded: Vec<Pipe>, dynamic: Pipe },
    Push { push: Box<PushImages>, pipe: Pipe },
}

/// Harness state: guest memory model, Vulkan objects, frames in flight.
struct H<'a> {
    dev: &'a Device,
    o: &'a Opts,
    rng: Rng,
    timeline: Timeline,
    bind_tl: Timeline,
    bind_q: QueueId,
    /// Host-signalled timeline holding gated binds (`--gate`).
    gate: Timeline,
    gate_q: QueueId,
    submitter: Submitter,
    binder: SparseBinder,
    window: SparseWindow,
    slab_buf: vk::Buffer,
    table: PageTable,
    pool: PagePool,
    remap: Remap,
    writers: SlotWriters,
    tags: HashMap<Slot, u32>,
    next_tag: u32,
    done: Completed,
    gfx: Gfx,
    images: Images,
    readback: BoundBuffer,
    rb_slot: u64,
    staging: BoundBuffer,
    stage_slot: u64,
    cbs: Vec<vk::CommandBuffer>,
    pending: [Option<Pending>; IN_FLIGHT],
    frame: u64,
    setup: bool,
    uploaded: bool,
    /// The previous frame's tail write through B: (256 B block offset in the page, bytes at block + 128).
    prev_tail: Option<(u64, Vec<u8>)>,
    /// (sampler heap, slot index) -> last main-timeline value that read it (independent of `SlotSpace`).
    shadow: HashMap<(bool, u32), u64>,
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("slice2-load: {e}");
            std::process::exit(2);
        }
    }
}

fn run() -> Res<bool> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--list") {
        for c in biscuit_gpu::list()? {
            let hex: String = c.uuid.iter().map(|b| format!("{b:02x}")).collect();
            println!("{hex}  {}{}", c.name, if c.discrete { " (discrete)" } else { "" });
        }
        return Ok(true);
    }
    let plant_stale = args.iter().any(|a| a == "--plant-stale");
    let o = Opts {
        frames: arg(&args, "--frames").map(|s| s.parse()).transpose()?.unwrap_or(6),
        draws: arg(&args, "--draws").map(|s| s.parse()).transpose()?.unwrap_or(10_000),
        seed: arg(&args, "--seed").map(|s| s.parse()).transpose()?.unwrap_or(1),
        gate_every: arg(&args, "--gate").map(|s| s.parse()).transpose()?.unwrap_or(u64::from(plant_stale)),
        gate_ms: arg(&args, "--gate-ms").map(|s| s.parse()).transpose()?.unwrap_or(20),
        separate_queue: plant_stale || args.iter().any(|a| a == "--separate-queue"),
        plant_hazard: args.iter().any(|a| a == "--plant-hazard"),
        plant_stale,
        plant_slot_rewrite: args.iter().any(|a| a == "--plant-slot-rewrite"),
    };
    if o.frames == 0 || o.draws == 0 {
        return Err("--frames and --draws must be positive".into());
    }
    if o.plant_stale && o.gate_every == 0 {
        return Err("--plant-stale needs gated binds (--gate N, N > 0)".into());
    }
    let choice = match arg(&args, "--uuid") {
        Some(h) => Choice::Uuid(parse_uuid(&h)?),
        None => Choice::Best,
    };
    let dev = Device::new(choice)?;
    println!("device: {} | driver {}", dev.name, dev.driver);
    println!("binding: {:?}", dev.binding);
    if o.plant_slot_rewrite && dev.binding.heap.is_none() {
        return Err("--plant-slot-rewrite needs descriptor-heap slots (VK_EXT_descriptor_heap)".into());
    }
    exercise(&dev, &o)
}

fn exercise(dev: &Device, o: &Opts) -> Res<bool> {
    let d = &dev.device;
    let timeline = Timeline::new(dev)?;
    let bind_tl = Timeline::new(dev)?;
    let gate = Timeline::new(dev)?;
    let bind_q = QueueId::new(1).ok_or("queue id")?;
    let gate_q = QueueId::new(2).ok_or("queue id")?;
    let mut submitter = Submitter::new(dev, QueueId::MAIN);
    submitter.set_timeline(QueueId::MAIN, timeline.semaphore());
    submitter.set_timeline(bind_q, bind_tl.semaphore());
    submitter.set_timeline(gate_q, gate.semaphore());
    let hvc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let host = biscuit_gpu::caps::pick(&dev.memory, u32::MAX, &[(hvc | vk::MemoryPropertyFlags::HOST_CACHED, vk::MemoryPropertyFlags::empty()), (hvc, vk::MemoryPropertyFlags::empty())])
        .ok_or("no host-coherent memory type")?;
    let slab = Slab::new(dev)?;
    let window = SparseWindow::new(dev, u64::from(WINDOW_PAGES) * WINDOW_PAGE)?;
    // A plain buffer over the slab memory: slot contents are written through it, never through the window.
    // SAFETY: valid create info; destroyed at the end.
    let slab_buf = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(slab.bytes).usage(vk::BufferUsageFlags::TRANSFER_DST), None)? };
    // SAFETY: live buffer.
    if unsafe { d.get_buffer_memory_requirements(slab_buf) }.memory_type_bits & (1 << dev.caps.window_type) == 0 {
        return Err("a plain buffer cannot use the window memory type".into());
    }
    // SAFETY: the memory is at least as large as the buffer.
    unsafe { d.bind_buffer_memory(slab_buf, slab.memory, 0)? };
    let mut binder = SparseBinder::new(dev, &window, pg(0)?);
    binder.set_slab(0, slab.memory, slab.bytes);
    binder.set_timeline(QueueId::MAIN, timeline.semaphore());
    binder.set_timeline(gate_q, gate.semaphore());
    binder.set_bind_timeline(bind_q, bind_tl.semaphore());
    if o.separate_queue {
        if !dev.separate_bind_queue {
            return Err("--separate-queue: the queue family has only one queue".into());
        }
        binder.set_queue(dev.bind_queue);
    }
    println!("sparse binds on {}", if o.separate_queue { "a separate queue of the work family" } else { "the work queue" });
    let mut pool = PagePool::new();
    pool.add_slab(slab.pages())?;

    let heap = dev.binding.heap.is_some();
    let img_draws = (MODES.len() * NI * COORDS.len()) as u32 * if heap { 2 } else { 1 };
    let h = (o.draws + img_draws).div_ceil(W);
    let mut gfx = Gfx::new(dev, h)?;
    gfx.sampled_images(NI)?;
    gfx.render_target()?;
    let rb_slot = (u64::from(W * h) * 16 + I10_AREA).next_multiple_of(256);
    let readback = BoundBuffer::new(dev, rb_slot * IN_FLIGHT as u64, host)?;
    let stage_slot = u64::from(CONST_PAGES + 1) * WINDOW_PAGE;
    let staging = BoundBuffer::new(dev, stage_slot * IN_FLIGHT as u64, host)?;
    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(dev.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    // SAFETY: valid create info; destroyed at the end.
    let cmd_pool = unsafe { d.create_command_pool(&pool_info, None)? };
    // SAFETY: valid allocate info; freed with the pool.
    let cbs = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).command_buffer_count(IN_FLIGHT as u32))? };

    // Image/sampler backend, chosen once by the production selector. Sampler states are interned once.
    let mut interned = EmbeddedSamplers::new(dev.binding.heap.map_or(u32::MAX, |c| c.max_embedded_samplers));
    let images = match dev.binding.heap {
        Some(c) => {
            let ImageBackend::Heap(mut heaps) = ImageBackend::new(dev, c.min_resource_reserved + RES_SLOTS * c.image_size, c.min_sampler_reserved_embedded.max(c.min_sampler_reserved) + SMP_SLOTS * c.sampler_size)? else {
                return Err("heap caps but no heap backend".into());
            };
            let mut embedded = Vec::new();
            for m in MODES {
                let (i, new) = interned.intern(SamplerKey([m.as_raw() as u32, 0, 0, 0])).map_err(dbg)?;
                if new {
                    heaps.set_embedded(i, gfx::sampler_info(m))?;
                }
                let info = heaps.embedded(i).copied().ok_or("embedded sampler")?;
                embedded.push(gfx.heap_image_pipeline(Some(&info))?);
            }
            let res = SlotSpace::new(heaps.resource_layout()).map_err(dbg)?;
            let smp = SlotSpace::new(heaps.sampler_layout()).map_err(dbg)?;
            println!("image backend: descriptor heap, {} resource slots, {} sampler slots, {} embedded samplers, layout {:?}", res.capacity(), smp.capacity(), interned.len(), layout_for(dev.binding.unified_layouts, ImageUse::Sampled));
            let dynamic = gfx.heap_image_pipeline(None)?;
            Images::Heap { heaps, res, smp, embedded, dynamic }
        }
        None => {
            let ImageBackend::Push(mut push) = ImageBackend::new(dev, 0, 0)? else { return Err("no push backend".into()) };
            for m in MODES {
                let (i, new) = interned.intern(SamplerKey([m.as_raw() as u32, 0, 0, 0])).map_err(dbg)?;
                if new {
                    // SAFETY: plain sampler state, no pNext.
                    unsafe { push.add_sampler(i, &gfx::sampler_info(m))? };
                }
            }
            println!("image backend: push descriptors, {} samplers, layout {:?}", interned.len(), layout_for(dev.binding.unified_layouts, ImageUse::Sampled));
            let pipe = gfx.push_image_pipeline()?;
            Images::Push { push, pipe }
        }
    };

    let mut hs = H {
        dev,
        o,
        rng: Rng(o.seed | 1),
        timeline,
        bind_tl,
        bind_q,
        gate,
        gate_q,
        submitter,
        binder,
        window,
        slab_buf,
        table: PageTable::new(),
        pool,
        remap: Remap::new(bind_q),
        writers: SlotWriters::new(),
        tags: HashMap::new(),
        next_tag: 1,
        done: Completed::default(),
        gfx,
        images,
        readback,
        rb_slot,
        staging,
        stage_slot,
        cbs,
        pending: Default::default(),
        frame: 0,
        setup: false,
        uploaded: false,
        prev_tail: None,
        shadow: HashMap::new(),
    };

    let mut pass = true;
    if !ConstantBinder::supports(&dev.binding, ConstantPath::PushUbo) {
        let refused = ConstantBinder::new(dev, Some(ConstantPath::PushUbo)).is_err();
        println!("explicit PushUbo: unsupported here (min_ubo_align {}), ConstantBinder::new refused it: {refused}", dev.binding.min_ubo_align);
        pass &= refused;
    }
    let mut paths = vec![None];
    if dev.binding.path != ConstantPath::Bda {
        paths.push(Some(ConstantPath::Bda));
    }
    // Planted faults, summed over the paths: (stale reads, wrong image draws, refused slots, forced rewrites, wrong I10 reads).
    let mut planted = (0u64, 0u64, 0u64, 0u64, 0u64);
    let result = paths.iter().try_for_each(|&p| -> Res<()> {
        let st = hs.run_path(p)?;
        pass &= st.clean(o);
        planted = (planted.0 + st.stale, planted.1 + st.img_bad, planted.2 + st.slot_refused, planted.3 + st.slot_forced, planted.4 + st.i10_bad);
        Ok(())
    });
    let shutdown = hs.shutdown();
    // SAFETY: the device is idle (waited in `shutdown`, or now); objects destroyed children-first.
    unsafe {
        d.device_wait_idle()?;
        d.destroy_command_pool(cmd_pool, None);
        hs.gfx.destroy();
        drop(hs.images);
        d.destroy_buffer(hs.slab_buf, None);
        hs.window.destroy(dev);
        hs.readback.destroy(dev);
        hs.staging.destroy(dev);
        slab.destroy(dev);
        hs.timeline.destroy(dev);
        hs.bind_tl.destroy(dev);
        hs.gate.destroy(dev);
    }
    result?;
    let leak_free = shutdown?;
    pass &= leak_free;
    println!("shaders accepted by spirv-val: {}", hs.gfx.spirv_val);
    let others = if pass { "PASS" } else { "FAIL" };
    let mut verdict = pass;
    if o.plant_hazard {
        println!("PLANT-HAZARD: {} I10 reads wrong with the barriers omitted (SyncVal must also report SYNC-HAZARD); other checks {others}", planted.4);
    }
    if o.plant_stale {
        let seen = planted.0 > 0;
        verdict &= seen;
        println!("PLANT-STALE RESULT: {} ({} stale constant reads in GPU readback with the I3 wait skipped for gated constant pages); other checks {others}", if seen { "DETECTED" } else { "BLIND" }, planted.0);
    }
    if o.plant_slot_rewrite {
        let seen = planted.2 == planted.3 && planted.3 > 0 && planted.1 > 0;
        verdict &= seen;
        println!(
            "PLANT-SLOT-REWRITE RESULT: {} (SlotSpace refused {} of {} in-flight slots; the {} forced rewrites gave {} wrong image draws); other checks {others}",
            if seen { "DETECTED" } else { "BLIND" }, planted.2, planted.3, planted.3, planted.1
        );
    }
    if !(o.plant_hazard || o.plant_stale || o.plant_slot_rewrite) {
        println!("SLICE2-LOAD RESULT: {others}");
    }
    Ok(verdict)
}

impl H<'_> {
    /// Runs `o.frames` frames on `path` (the device's choice when `None`) and verifies all of them.
    fn run_path(&mut self, path: Option<ConstantPath>) -> Res<Stats> {
        let cbin = ConstantBinder::new(self.dev, path)?;
        let cpipe = self.gfx.constant_pipeline(cbin.path())?;
        let mut st = Stats::default();
        for _ in 0..self.o.frames {
            self.frame_once(&cbin, cpipe, &mut st)?;
        }
        for s in 0..IN_FLIGHT {
            if let Some(p) = self.pending[s].take() {
                self.verify(&p, &mut st)?;
            }
        }
        let label = if path.is_none() { "default" } else { "explicit" };
        let cp = cbin.path();
        println!(
            "[{label} {cp:?}] {} frames | constant draws {} (banks {}) | wrong by base +0/+16/+32/+48: {:?} | I3: {} remaps, {} reads of freshly remapped pages, {} stale, {} wait-merge misses | sync asked where none due {}",
            st.frames, st.draws, cbin.banks(), st.cbv_bad, st.remaps, st.fresh_reads, st.stale, st.merge_miss, st.unexpected_sync
        );
        if st.gated > 0 {
            println!("[{label} {cp:?}] gated constant binds (held {} ms by the host): {} frames; frame held behind its bind {}, finished first {}", self.o.gate_ms, st.gated, st.gate_held, st.gate_overtook);
        }
        println!(
            "[{label} {cp:?}] images: {} sampled draws, {} wrong | slots: {} descriptor writes, {} into recycled slots, {} Exhausted (waited out), {} in-flight rewrites | verifier waits {}",
            st.img_draws, st.img_bad, st.slot_writes, st.slot_reuse, st.exhausted, st.inflight_rewrites, st.verify_waits
        );
        if st.slot_forced > 0 {
            println!("[{label} {cp:?}] PLANTED slot rewrite: SlotSpace refused {} in-flight slots; {} rewritten anyway", st.slot_refused, st.slot_forced);
        }
        println!(
            "[{label} {cp:?}] I10: {} AliasWriteHazard rejections ({} missed), {} read-after-write and {} write-after-read barriers ({} missing), {} synced reads, {} wrong{}",
            st.i10_rejected, st.i10_not_rejected, st.i10_barriers, st.i10_tail_barriers, st.i10_no_barrier, st.i10_reads, st.i10_bad,
            if st.planted > 0 { format!(" (expected with the barriers omitted) | PLANTED: {} barriers omitted", st.planted) } else { String::new() }
        );
        println!(
            "[{label} {cp:?}] I10 across submissions: {} RAW barriers, {} WAW rejections (then barrier), {} without an unsynchronised writer, {} wrong | refresh: {} calls, {} propagated an in-flight writer through C, {} writer completed, {} wrong",
            st.xsub_raw, st.xsub_waw, st.xsub_retired, st.xsub_missed, st.refreshes, st.refresh_propagated, st.refresh_pruned, st.refresh_bad
        );
        let mut us = st.encode_us.clone();
        us.sort_by(f64::total_cmp);
        println!(
            "[{label} {cp:?}] Gate 8.6 bind-encode (Batch::draw + ConstantBinder::bind + vkCmdDraw) per 1,000 draws: p50 {:.1} us, p99 {:.1} us, max {:.1} us ({} samples)",
            pct(&us, 0.5), pct(&us, 0.99), pct(&us, 1.0), us.len()
        );
        Ok(st)
    }

    /// Polls the timelines and frees what completed. Never waits.
    fn poll(&mut self) -> Res<()> {
        self.done = self.submitter.completed()?;
        // P0-5: a reclaimed slot starts a new life; its old owner's alias hazards must not follow it.
        let writers = &mut self.writers;
        self.pool.reclaim_with(&self.done, |s| writers.forget_slot(s));
        self.remap.prune(&self.done);
        self.writers.prune(&self.done);
        if let Images::Heap { res, smp, .. } = &mut self.images {
            res.retire_completed(&self.done);
            smp.retire_completed(&self.done);
        }
        Ok(())
    }

    /// stage, seal, enqueue (signals the bind timeline), publish. Returns the bind epoch value.
    fn apply(&mut self, ops: &[RemapOp]) -> Res<u64> {
        let tx = self.remap.stage(ops, &mut self.pool, &self.table)?;
        self.remap.seal(tx, &mut self.table)?;
        let signal = Point { queue: self.bind_q, value: self.bind_tl.peek_next() };
        self.remap.enqueue(tx, &mut self.binder, signal)?;
        self.bind_tl.next_value();
        self.remap.publish(tx, &mut self.table, &mut self.pool)?;
        Ok(signal.value)
    }

    /// Moves the alias set to a fresh slot. After the first frame, C (on the current slot, never written itself) is
    /// refreshed and D aliases it first, so D's bind waits for the writes made through A and B.
    fn move_alias(&mut self, epochs: &mut Vec<(GuestPage, u64)>, st: &mut Stats) -> Res<()> {
        let (a, b, c, d) = (pg(ALIAS_A)?, pg(ALIAS_B)?, pg(ALIAS_C)?, pg(ALIAS_D)?);
        if self.setup {
            let slot = self.table.get(c).and_then(|r| r.slot).ok_or("C unbound")?;
            let before = self.table.get(c).and_then(|r| r.last_writer);
            let writer = self.writers.last_writer(slot);
            self.writers.refresh(&mut self.table, c);
            let after = self.table.get(c).and_then(|r| r.last_writer);
            st.refreshes += 1;
            match writer {
                Some(w) if after == Some(w) && before != Some(w) => st.refresh_propagated += 1,
                None if after == before => st.refresh_pruned += 1,
                _ => st.refresh_bad += 1,
            }
            epochs.push((d, self.apply(&[RemapOp { page: d, to: Target::AliasOf(c) }])?));
            st.remaps += 1;
        }
        epochs.push((a, self.apply(&[RemapOp { page: a, to: Target::Alloc }])?));
        let e = self.apply(&[RemapOp { page: b, to: Target::AliasOf(a) }, RemapOp { page: c, to: Target::AliasOf(a) }])?;
        epochs.extend([(b, e), (c, e)]);
        st.remaps += 2;
        Ok(())
    }

    /// Takes a heap slot; on `Exhausted` waits (tool only) for the returned condition and retries.
    fn alloc(&mut self, sampler: bool, st: &mut Stats) -> Res<DescSlot> {
        loop {
            let Images::Heap { res, smp, .. } = &mut self.images else { return Err("no heap".into()) };
            let space = if sampler { smp } else { res };
            match space.alloc() {
                Ok(slot) => {
                    if !space.is_writable(slot) {
                        return Err("fresh slot not writable".into());
                    }
                    if let Some(&v) = self.shadow.get(&(sampler, slot.index())) {
                        st.slot_reuse += 1;
                        if self.done.get(QueueId::MAIN) < v {
                            st.inflight_rewrites += 1;
                        }
                    }
                    st.slot_writes += 1;
                    return Ok(slot);
                }
                Err(SlotError::Exhausted(front)) if !front.is_empty() => {
                    st.exhausted += 1;
                    // Slots are used on the main queue only: its earliest nondominated condition frees one.
                    let at = front.iter().map(|r| r.value(QueueId::MAIN)).min().unwrap_or(0);
                    self.timeline.wait(self.dev, at, u64::MAX)?;
                    self.done = self.submitter.completed()?;
                    if space.retire_completed(&self.done) == 0 {
                        return Err("Exhausted condition met but nothing freed".into());
                    }
                }
                Err(e) => return Err(dbg(e)),
            }
        }
    }

    fn frame_once(&mut self, cbin: &ConstantBinder, cpipe: Pipe, st: &mut Stats) -> Res<()> {
        let s = (self.frame % IN_FLIGHT as u64) as usize;
        if let Some(p) = self.pending[s].take() {
            self.verify(&p, st)?;
        }
        self.poll()?;
        let (dev, f) = (self.dev, self.frame);
        let d = &dev.device;
        let unified = dev.binding.unified_layouts;
        let sampled = layout_for(unified, ImageUse::Sampled);

        // ---- 1. remaps: the alias set first, then the constant pages (I3), so only the latter can be gated ----
        let mut epochs: Vec<(GuestPage, u64)> = Vec::new();
        let lead = match (self.setup, f % 2) {
            (false, _) => Lead::None,
            (true, 1) => Lead::Raw,
            (true, _) => Lead::Waw,
        };
        if lead != Lead::Waw {
            self.move_alias(&mut epochs, st)?;
        }
        let fresh: Vec<GuestPage> = if !self.setup {
            (0..CONST_PAGES).map(pg).collect::<Res<_>>()?
        } else {
            let p0 = self.rng.below(u64::from(CONST_PAGES)) as u32;
            let p1 = (p0 + 1 + self.rng.below(u64::from(CONST_PAGES) - 1) as u32) % CONST_PAGES;
            vec![pg(p0)?, pg(p1)?]
        };
        let gated = self.o.gate_every > 0 && self.setup && f % self.o.gate_every == 0;
        let gate_value = if gated { self.gate.next_value() } else { 0 };
        if gated {
            // The bind waits for every old use of these pages, including this host-signalled point.
            for &page in &fresh {
                self.table.entry(page).used_at(Point { queue: self.gate_q, value: gate_value });
            }
        }
        let ops: Vec<_> = fresh.iter().map(|&page| RemapOp { page, to: Target::Alloc }).collect();
        let e = self.apply(&ops)?;
        epochs.extend(fresh.iter().map(|&p| (p, e)));
        st.remaps += 1;
        self.setup = true;
        let mut fills = Vec::new();
        for &page in &fresh {
            let slot = self.table.get(page).and_then(|r| r.slot).ok_or("remapped page unbound")?;
            let tag = self.next_tag;
            self.next_tag += 1;
            self.tags.insert(slot, tag);
            fills.push((slot, tag));
        }

        // ---- 2. descriptors for this frame (heap: recycled slots; image k's slot holds image (k + f) % NI) ----
        let mut res_slots = Vec::new();
        let mut smp_slots = Vec::new();
        if let Images::Heap { .. } = self.images {
            for k in 0..NI {
                let slot = self.alloc(false, st)?;
                res_slots.push((slot, (k + f as usize) % NI));
            }
            for j in 0..MODES.len() {
                let slot = self.alloc(true, st)?;
                smp_slots.push((slot, (j + f as usize) % MODES.len()));
            }
            let Images::Heap { heaps, res, smp, .. } = &self.images else { return Err("heap".into()) };
            for &(slot, img) in &res_slots {
                let view = gfx::view_info(self.gfx.images[img].image, vk::Format::R32G32B32A32_SFLOAT);
                // SAFETY: live image; the slot is `Written` (never used by a submission since `alloc`).
                unsafe { heaps.write_image(res.offset(slot).map_err(dbg)?, vk::DescriptorType::SAMPLED_IMAGE, &view, sampled)? };
            }
            for &(slot, m) in &smp_slots {
                // SAFETY: plain sampler state; the slot is `Written`.
                unsafe { heaps.write_sampler(smp.offset(slot).map_err(dbg)?, &gfx::sampler_info(MODES[m]))? };
            }
        }

        // ---- 3. record ----
        let cb = self.cbs[s];
        let stage_base = s as u64 * self.stage_slot;
        let rb_base = s as u64 * self.rb_slot;
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        // Frame boundary for the plain (non-window) buffers only: earlier frames' readback copies and slot fills come
        // first. The window is never in a frame-wide barrier: only the I10 tracker's answers order its aliases.
        let boundary = [self.readback.buffer, self.slab_buf].map(|buffer| {
            vk::BufferMemoryBarrier2::default().src_stage_mask(all).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(all).dst_access_mask(rw).buffer(buffer).size(vk::WHOLE_SIZE)
        });
        // SAFETY: slot `s`'s previous submission retired (verified above), so its command buffer is free.
        unsafe {
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().buffer_memory_barriers(&boundary));
        }
        if !self.uploaded {
            let mut bytes = Vec::new();
            for k in 0..NI {
                for y in 0..TEX {
                    for x in 0..TEX {
                        texel(k, x, y).iter().for_each(|&v| bytes.extend_from_slice(&(v as f32).to_ne_bytes()));
                    }
                }
            }
            let off = stage_base + u64::from(CONST_PAGES) * WINDOW_PAGE;
            // SAFETY: the staging region of slot `s` belongs to its previous submission alone, which retired
            // (verified above); only this thread writes it.
            unsafe { self.staging.write(off, &bytes)? };
            // SAFETY: recording outside a render pass; the staging region holds the texels.
            unsafe { self.gfx.upload(cb, self.staging.buffer, off, unified, sampled) };
            self.uploaded = true;
        }
        for (i, &(slot, tag)) in fills.iter().enumerate() {
            let data: Vec<u8> = (0..WINDOW_PAGE / 4).flat_map(|w| word(tag, w).to_ne_bytes()).collect();
            let off = stage_base + i as u64 * WINDOW_PAGE;
            // SAFETY: as above: slot `s`'s staging region, idle since its previous submission retired.
            unsafe { self.staging.write(off, &data)? };
            let region = vk::BufferCopy::default().src_offset(off).dst_offset(slot.offset()).size(WINDOW_PAGE);
            // SAFETY: recording; the regions lie inside the staging buffer and the slab.
            unsafe { d.cmd_copy_buffer(cb, self.staging.buffer, self.slab_buf, &[region]) };
        }
        // Slot fills (through the slab buffer) before the constant reads (through the constant pages of the window).
        let (copy, wr) = (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE);
        let reads = vk::AccessFlags2::UNIFORM_READ | vk::AccessFlags2::SHADER_STORAGE_READ;
        let fill_done = [(self.slab_buf, vk::WHOLE_SIZE), (self.window.buffer, u64::from(CONST_PAGES) * WINDOW_PAGE)].map(|(buffer, size)| {
            vk::BufferMemoryBarrier2::default().src_stage_mask(copy).src_access_mask(wr).dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER | copy).dst_access_mask(reads | wr).buffer(buffer).size(size)
        });
        // SAFETY: recording outside a render pass.
        unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().buffer_memory_barriers(&fill_done)) };

        // The batch borrows the slot writers until `finish`; they go back to `self` after it.
        let mut writers = std::mem::take(&mut self.writers);
        let mut batch = Batch::new(QueueId::MAIN, &mut writers);
        let mut touched: HashSet<GuestPage> = HashSet::new();
        let (i10, lead_bytes) = self.record_i10(cb, &mut batch, rb_base, lead, st)?;
        touched.extend([pg(ALIAS_A)?, pg(ALIAS_B)?]);
        if lead == Lead::Raw {
            touched.insert(pg(ALIAS_D)?);
        }

        let target = self.gfx.target.as_ref().ok_or("target")?;
        let (att, src_layout) = if unified { (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL) } else { (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL) };
        let to_att = gfx::image_barrier(target.image, vk::ImageLayout::UNDEFINED, att, (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::NONE), (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
        let to_src = gfx::image_barrier(target.image, att, src_layout, (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE), (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ));
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(target.view)
            .image_layout(att)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { uint32: [0; 4] } })];
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: self.gfx.h } };
        let gfxp = vk::PipelineBindPoint::GRAPHICS;
        // SAFETY: recording; the target is live.
        unsafe {
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&[to_att]));
            d.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color));
            if let Images::Heap { heaps, .. } = &self.images {
                heaps.bind(cb);
            }
            d.cmd_bind_pipeline(cb, gfxp, cpipe.pipe);
        }

        // Constant draws: bank 0 at a random 16 B-aligned base of the constant pages. Expectations first (harness only),
        // then the timed encode loop (production calls only).
        let ctarget = PushTarget { bind_point: gfxp, layout: cpipe.layout, set: 0, stages: vk::ShaderStageFlags::FRAGMENT };
        let span = u64::from(CONST_PAGES) * WINDOW_PAGE / 16;
        let bases: Vec<u64> = (0..self.o.draws).map(|_| 16 * self.rng.below(span)).collect();
        let mut cbv = Vec::with_capacity(bases.len());
        for &base in &bases {
            let page = GuestPage::containing(base).ok_or("page")?;
            touched.insert(page);
            let slot = self.table.get(page).and_then(|r| r.slot).ok_or("constant page unbound")?;
            let tag = *self.tags.get(&slot).ok_or("untagged slot")?;
            cbv.push((base, block(tag, base), fresh.contains(&page)));
        }
        let (buffer, address, buffer_size) = (self.window.buffer, self.window.address, self.window.bytes);
        for (k, chunk) in bases.chunks(ENCODE_CHUNK).enumerate() {
            let t = Instant::now();
            for (j, &base) in chunk.iter().enumerate() {
                let sync = batch.draw(&[Use::read(base, 16)], &self.table, &self.remap).map_err(dbg)?;
                st.unexpected_sync += u64::from(sync.barrier);
                let src = ConstantSource { buffer, buffer_size, address, offset: base, range: 16 };
                // SAFETY: recording; the window has UNIFORM_BUFFER usage and `cpipe` matches the path's layout.
                unsafe {
                    cbin.bind(cb, 0, &src, &ctarget)?;
                    d.cmd_draw(cb, 1, 1, 0, (k * ENCODE_CHUNK + j) as u32);
                }
            }
            if chunk.len() == ENCODE_CHUNK {
                st.encode_us.push(t.elapsed().as_secs_f64() * 1e6);
            }
        }
        st.draws += u64::from(self.o.draws);

        // Image draws.
        let img = self.record_images(cb, &res_slots, &smp_slots, f)?;
        st.img_draws += img.len() as u64;
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let region = vk::BufferImageCopy::default()
            .buffer_offset(rb_base)
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width: W, height: self.gfx.h, depth: 1 });
        // SAFETY: recording; the region lies inside the readback buffer.
        unsafe {
            d.cmd_end_rendering(cb);
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&[to_src]));
            d.cmd_copy_image_to_buffer(cb, target.image, src_layout, self.readback.buffer, &[region]);
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
            d.end_command_buffer(cb)?;
        }

        // ---- 4. submit with the I3 wait ----
        let point = Point { queue: QueueId::MAIN, value: self.timeline.peek_next() };
        let wait = batch.wait(&self.remap);
        st.merge_miss += epochs.iter().filter(|(p, e)| touched.contains(p) && wait.value(self.bind_q) < *e).count() as u64;
        // `--plant-stale`: the gated frame skips the epochs of the constant pages it remapped (the I3 fault).
        let wait = if self.o.plant_stale && gated {
            touched.iter().filter(|p| !fresh.contains(p)).fold(RetireAt::NOW, |w, &p| w.merge(self.remap.required_epoch(p)))
        } else {
            wait
        };
        // SAFETY: executable command buffer; the signal value is the timeline's next.
        unsafe { self.submitter.submit(&[cb], &wait, point)? };
        self.timeline.next_value();
        let _ = batch.finish(point, &mut self.table);
        self.writers = writers;
        if let Images::Heap { res, smp, .. } = &mut self.images {
            for (space, slots, sampler) in [(res, &res_slots, false), (smp, &smp_slots, true)] {
                for &(slot, _) in slots {
                    space.used_at(slot, point).map_err(dbg)?;
                    space.retire(slot).map_err(dbg)?;
                    self.shadow.insert((sampler, slot.index()), point.value);
                }
            }
        }
        if self.o.plant_slot_rewrite {
            self.plant_slot_rewrite(&res_slots, point, sampled, st)?;
        }
        if gated {
            // Test-only: give the frame a head start over its gated bind, then release the gate.
            let finished = self.timeline.wait(dev, point.value, self.o.gate_ms * 1_000_000)?;
            st.gated += 1;
            if finished {
                st.gate_overtook += 1;
            } else {
                st.gate_held += 1;
            }
            // SAFETY: live semaphore; the value is above its current payload (claimed with `next_value`).
            unsafe { d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(self.gate.semaphore()).value(gate_value))? };
        }
        st.fresh_reads += cbv.iter().filter(|c| c.2).count() as u64;
        self.pending[s] = Some(Pending { value: point.value, slot: s, cbv, img, i10, lead: lead_bytes });
        st.frames += 1;
        self.frame += 1;
        Ok(())
    }

    /// `--plant-slot-rewrite`: every resource slot of the frame just submitted is in flight. `SlotSpace` must refuse it
    /// (not writable, no further use); the descriptor is then overwritten anyway with another image.
    fn plant_slot_rewrite(&mut self, slots: &[(DescSlot, usize)], point: Point, sampled: vk::ImageLayout, st: &mut Stats) -> Res<()> {
        let Images::Heap { heaps, res, .. } = &mut self.images else { return Err("no heap".into()) };
        for &(slot, img) in slots {
            if !res.is_writable(slot) && res.used_at(slot, point) == Err(SlotError::NotLive(slot)) {
                st.slot_refused += 1;
            }
            let view = gfx::view_info(self.gfx.images[(img + 1) % NI].image, vk::Format::R32G32B32A32_SFLOAT);
            // SAFETY: live image and heap; the in-flight rewrite is the planted fault (a CPU write, no UB on the host).
            unsafe { heaps.write_image(res.offset(slot).map_err(dbg)?, vk::DescriptorType::SAMPLED_IMAGE, &view, sampled)? };
            st.slot_forced += 1;
        }
        Ok(())
    }

    /// The I10 sequence on the alias set (transfer, outside any render pass). Returns the expected bytes of the two
    /// reads and of the lead read.
    fn record_i10(&mut self, cb: vk::CommandBuffer, batch: &mut Batch<'_>, rb_base: u64, lead: Lead, st: &mut Stats) -> Res<(Vec<u8>, Option<Vec<u8>>)> {
        let dev = self.dev;
        let d = &dev.device;
        let (a, b, dd) = (pg(ALIAS_A)?, pg(ALIAS_B)?, pg(ALIAS_D)?);
        // A 256 B block distinct from the previous frame's, whose copies may still be reading it.
        let prev = self.prev_tail.take();
        let mut off = 256 * self.rng.below(WINDOW_PAGE / 256);
        while prev.as_ref().is_some_and(|(p, _)| *p == off) {
            off = 256 * self.rng.below(WINDOW_PAGE / 256);
        }
        let (d1, d2, d3) = (pattern(self.frame, 1, 64), pattern(self.frame, 2, 64), pattern(self.frame, 3, TAIL_BYTES as usize));
        let (wa, wb) = (Use::write(a.addr() + off, 64), Use::write(b.addr() + off + 64, 64));
        let plant = self.o.plant_hazard;
        let sync_barrier = |st: &mut Stats| {
            if plant {
                st.planted += 1;
            } else {
                // SAFETY: recording outside a render pass.
                unsafe { alias_barrier(d, cb) };
            }
        };
        let rb = rb_base + self.rb_slot - I10_AREA;
        let slot_of = |p: GuestPage| self.table.get(p).and_then(|r| r.slot);
        let mut lead_bytes = None;
        // Lead: the previous frame's tail write through B is unsynchronised (no barrier after it) and maybe in flight.
        let mut first_write_done = false;
        match lead {
            Lead::None => {}
            Lead::Raw => {
                let (prev_off, bytes) = prev.ok_or("no previous tail write")?;
                let seed = slot_of(dd).and_then(|s| batch.writers().unsynced(s, QueueId::MAIN));
                let src = dd.addr() + prev_off + I10_BYTES;
                let sync = batch.draw(&[Use::read(src, TAIL_BYTES)], &self.table, &self.remap).map_err(dbg)?;
                match (seed, sync.barrier) {
                    (Some((w, _)), true) if w != dd => st.xsub_raw += 1,
                    (None, false) => st.xsub_retired += 1,
                    _ => st.xsub_missed += 1,
                }
                if sync.barrier {
                    sync_barrier(st);
                }
                let region = [vk::BufferCopy::default().src_offset(src).dst_offset(rb + 2 * I10_BYTES).size(TAIL_BYTES)];
                // SAFETY: recording; the region lies inside the window and the readback buffer.
                unsafe { d.cmd_copy_buffer(cb, self.window.buffer, self.readback.buffer, &region) };
                lead_bytes = Some(bytes);
            }
            Lead::Waw => {
                let seed = slot_of(a).and_then(|s| batch.writers().unsynced(s, QueueId::MAIN));
                match batch.draw(&[wa], &self.table, &self.remap) {
                    Err(DrawError::AliasWriteHazard { first, second, .. }) if seed.is_some_and(|(w, _)| w == first) && first != a && second == a => {
                        st.xsub_waw += 1;
                        // The guest's barrier, then the write via A again.
                        batch.barrier();
                        sync_barrier(st);
                    }
                    Ok(sync) => {
                        first_write_done = true;
                        st.unexpected_sync += u64::from(sync.barrier);
                        if seed.is_some_and(|(w, _)| w != a) { st.xsub_missed += 1 } else { st.xsub_retired += 1 }
                    }
                    Err(e) => return Err(dbg(e)),
                }
            }
        }
        // Write via A.
        if !first_write_done {
            st.unexpected_sync += u64::from(batch.draw(&[wa], &self.table, &self.remap).map_err(dbg)?.barrier);
        }
        // SAFETY: recording; 64 B inside the window, a multiple of 4.
        unsafe { d.cmd_update_buffer(cb, self.window.buffer, a.addr() + off, &d1) };
        // Unsynchronised write via B: must be refused (and is not recorded).
        match batch.draw(&[wb], &self.table, &self.remap) {
            Err(DrawError::AliasWriteHazard { first, second, .. }) if first == a && second == b => st.i10_rejected += 1,
            _ => st.i10_not_rejected += 1,
        }
        // The guest's barrier, then the write via B.
        batch.barrier();
        sync_barrier(st);
        st.unexpected_sync += u64::from(batch.draw(&[wb], &self.table, &self.remap).map_err(dbg)?.barrier);
        // SAFETY: as above.
        unsafe { d.cmd_update_buffer(cb, self.window.buffer, b.addr() + off + 64, &d2) };
        // Read via A after the write via B: the tracker must ask for the barrier.
        if batch.draw(&[Use::read(a.addr() + off, I10_BYTES)], &self.table, &self.remap).map_err(dbg)?.barrier {
            st.i10_barriers += 1;
            sync_barrier(st);
        } else {
            st.i10_no_barrier += 1;
        }
        let ra = [vk::BufferCopy::default().src_offset(a.addr() + off).dst_offset(rb).size(I10_BYTES)];
        // Read via B: no further barrier needed (read after read).
        st.unexpected_sync += u64::from(batch.draw(&[Use::read(b.addr() + off, I10_BYTES)], &self.table, &self.remap).map_err(dbg)?.barrier);
        // SyncVal does not track the sparse window, so the omitted alias barriers above show only in the readback.
        // The planted run also lands both reads in one (non-sparse) readback range with no barrier: SyncVal must see that.
        let rbb = [vk::BufferCopy::default().src_offset(b.addr() + off).dst_offset(if plant { rb } else { rb + I10_BYTES }).size(I10_BYTES)];
        // SAFETY: recording; the regions lie inside the window and the readback buffer.
        unsafe {
            d.cmd_copy_buffer(cb, self.window.buffer, self.readback.buffer, &ra);
            d.cmd_copy_buffer(cb, self.window.buffer, self.readback.buffer, &rbb);
        }
        // Tail write via B after the reads via A and B (write after read: barrier), left unsynchronised for the next frame.
        if batch.draw(&[Use::write(b.addr() + off + I10_BYTES, TAIL_BYTES)], &self.table, &self.remap).map_err(dbg)?.barrier {
            st.i10_tail_barriers += 1;
            sync_barrier(st);
        } else {
            st.i10_no_barrier += 1;
        }
        // SAFETY: as above.
        unsafe { d.cmd_update_buffer(cb, self.window.buffer, b.addr() + off + I10_BYTES, &d3) };
        self.prev_tail = Some((off, d3));
        Ok(([d1, d2].concat(), lead_bytes))
    }

    /// Image draws after the constant draws, inside the render pass. Returns each draw's expected texel.
    fn record_images(&self, cb: vk::CommandBuffer, res_slots: &[(DescSlot, usize)], smp_slots: &[(DescSlot, usize)], f: u64) -> Res<Vec<[u32; 4]>> {
        let d = &self.dev.device;
        let gfxp = vk::PipelineBindPoint::GRAPHICS;
        let first = self.o.draws;
        let mut out = Vec::new();
        let uv = |c: i32| (c as f32 + 0.5) / TEX as f32;
        match &self.images {
            Images::Heap { heaps, res, smp, embedded, dynamic } => {
                let fns = self.dev.heap_fns.ok_or("heap functions")?;
                // Heap state again: push constants of a non-heap constant path invalidate it.
                // SAFETY: recording primary command buffer.
                unsafe { heaps.bind(cb) };
                // Embedded samplers (one pipeline each), then sampler-heap slots (one pipeline).
                let dynamic_passes = smp_slots.iter().map(|&(slot, m)| smp.offset(slot).map(|o| (*dynamic, m, o as u32))).collect::<Result<Vec<_>, _>>().map_err(dbg)?;
                let passes = embedded.iter().enumerate().map(|(m, p)| (*p, m, 0u32)).chain(dynamic_passes);
                for (pipe, m, smp_off) in passes {
                    // SAFETY: recording inside the render pass; heap pipeline.
                    unsafe { d.cmd_bind_pipeline(cb, gfxp, pipe.pipe) };
                    for &(slot, img) in res_slots {
                        let res_off = res.offset(slot).map_err(dbg)? as u32;
                        for (cx, cy) in COORDS {
                            let data = [res_off, smp_off, uv(cx).to_bits(), uv(cy).to_bits()];
                            let info = ext::PushDataInfo {
                                s_type: ext::STRUCTURE_TYPE_PUSH_DATA_INFO,
                                p_next: std::ptr::null(),
                                offset: gfx::IMG_PUSH,
                                data: ext::HostAddressRangeConst { address: data.as_ptr().cast::<c_void>(), size: biscuit_gpu::IMAGE_PUSH_BYTES as usize },
                            };
                            // SAFETY: recording; the image region of push data (below the constant banks); `data`
                            // outlives the call.
                            unsafe {
                                (fns.cmd_push_data)(cb, &info);
                                d.cmd_draw(cb, 1, 1, 0, first + out.len() as u32);
                            }
                            out.push(texel(img, address(MODES[m], cx), address(MODES[m], cy)));
                        }
                    }
                }
            }
            Images::Push { push, pipe } => {
                let target = PushTarget { bind_point: gfxp, layout: pipe.layout, set: 0, stages: vk::ShaderStageFlags::FRAGMENT };
                // SAFETY: recording inside the render pass.
                unsafe { d.cmd_bind_pipeline(cb, gfxp, pipe.pipe) };
                let sampled = layout_for(false, ImageUse::Sampled);
                for j in 0..MODES.len() {
                    let m = (j + f as usize) % MODES.len();
                    let sampler = push.sampler(m as u32).ok_or("sampler")?;
                    for k in 0..NI {
                        let img = (k + f as usize) % NI;
                        let view = self.gfx.images[img].view;
                        let writes = [
                            PushImage { binding: 1, ty: vk::DescriptorType::SAMPLED_IMAGE, info: vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: sampled } },
                            PushImage { binding: 2, ty: vk::DescriptorType::SAMPLER, info: vk::DescriptorImageInfo { sampler, ..Default::default() } },
                        ];
                        // SAFETY: recording; the view and sampler are live; the image is in `sampled` (uploaded in frame 0).
                        unsafe { push.push(cb, &target, &writes)? };
                        for (cx, cy) in COORDS {
                            let pc: Vec<u8> = [0u32, 0, uv(cx).to_bits(), uv(cy).to_bits()].iter().flat_map(|v| v.to_ne_bytes()).collect();
                            // SAFETY: recording; the image region of push constants is in the pipeline layout.
                            unsafe {
                                d.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::FRAGMENT, gfx::IMG_PUSH, &pc);
                                d.cmd_draw(cb, 1, 1, 0, first + out.len() as u32);
                            }
                            out.push(texel(img, address(MODES[m], cx), address(MODES[m], cy)));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Waits (tool only) for a frame and compares its readback.
    fn verify(&mut self, p: &Pending, st: &mut Stats) -> Res<()> {
        if self.timeline.completed(self.dev)? < p.value {
            st.verify_waits += 1;
            self.timeline.wait(self.dev, p.value, u64::MAX)?;
        }
        let base = p.slot as u64 * self.rb_slot;
        let n = p.cbv.len() + p.img.len();
        // SAFETY: the producing submission completed; host-coherent memory; `n` texels lie inside the slot.
        let px = unsafe { std::slice::from_raw_parts(self.readback.ptr.add(base as usize).cast::<[u32; 4]>(), n) };
        for (got, (b, want, fresh)) in px.iter().zip(&p.cbv) {
            if got != want {
                st.cbv_bad[((b % 64) / 16) as usize] += 1;
                st.stale += u64::from(*fresh);
            }
        }
        st.img_bad += px[p.cbv.len()..].iter().zip(&p.img).filter(|(g, w)| g != w).count() as u64;
        let rb = base + self.rb_slot - I10_AREA;
        // SAFETY: as above; the I10 reads lie at the end of the slot.
        let got = unsafe { std::slice::from_raw_parts(self.readback.ptr.add(rb as usize), I10_AREA as usize) };
        for half in got[..2 * I10_BYTES as usize].chunks(I10_BYTES as usize) {
            st.i10_reads += 1;
            st.i10_bad += u64::from(half != p.i10.as_slice());
        }
        if let Some(want) = &p.lead {
            st.i10_reads += 1;
            st.i10_bad += u64::from(&got[2 * I10_BYTES as usize..] != want.as_slice());
        }
        Ok(())
    }

    /// Waits for everything, unbinds every page through `Remap`, and checks pool, epochs and slots drained.
    fn shutdown(&mut self) -> Res<bool> {
        self.timeline.wait(self.dev, self.timeline.last_value(), u64::MAX)?;
        self.poll()?;
        let pages = (0..CONST_PAGES).chain([ALIAS_A, ALIAS_B, ALIAS_C, ALIAS_D]).filter_map(GuestPage::new);
        let ops: Vec<_> = pages.filter(|p| self.table.get(*p).is_some_and(|r| r.slot.is_some())).map(|page| RemapOp { page, to: Target::Unbind }).collect();
        if !ops.is_empty() {
            self.apply(&ops)?;
        }
        self.bind_tl.wait(self.dev, self.bind_tl.last_value(), u64::MAX)?;
        self.poll()?;
        let pool_ok = self.pool.free_pages() == self.pool.total_pages() && self.remap.pending_epochs() == 0 && self.remap.open_transactions() == 0;
        let slots_ok = match &self.images {
            Images::Heap { res, smp, .. } => res.live() == 0 && res.retiring() == 0 && smp.live() == 0 && smp.retiring() == 0,
            Images::Push { .. } => true,
        };
        println!("shutdown: pool drained {pool_ok} | heap slots drained (no leak) {slots_ok}");
        Ok(pool_ok && slots_ok)
    }
}
