//! `slice1-load`: the Slice 1 load generator (D7). Drives `biscuit-mem` Parts A, B and C against a real device and checks
//! every result externally. Not runtime code: it lives outside `crates/` and is the only place in Slice 1 allowed to
//! wait on the GPU (to verify, and at shutdown).
//!
//! ```text
//! slice1-load [--frames N] [--seed S] [--uuid HEX32] [--list] [--plant-hazard] [--plant-stale]
//!             [--gate N] [--gate-ms MS] [--separate-queue] [--serialize 1|2]
//! ```
//! `--gate N` makes every Nth remap bind wait on a timeline value that only the host signals, and the host signals it
//! only after the frame's command buffer has had `--gate-ms` (default 100) to finish. A command buffer that finishes
//! first overtook the bind: with the epoch wait that is a violation of I2/I3; with `--plant-stale` it is the race the
//! `--serialize 1` makes the host wait for each bind to finish before anything else is submitted; `--serialize 2`
//! also waits for all earlier work before the bind starts, so nothing runs concurrently with a bind (a diagnostic to
//! separate ordering bugs from driver races; never combine with `--gate`).
//! data check must then see (this makes the race window deterministic instead of hoped-for). Binds go to the work queue by
//! default, where both drivers tested run a bind before later submits (so a skipped epoch wait is invisible there).
//! `--separate-queue` binds on a second queue of the family, where only the timeline waits order them: that is the
//! configuration in which `--plant-stale` is detectable (and where the AMD driver showed rare wrong reads).
//! What is checked, by readback from the GPU (never by the layers alone):
//! - ring spans (Part C): every byte the CPU wrote is read back through a copy;
//! - remaps (Part B): every Alloc'd slot is tagged by a GPU fill; each frame reads sampled guest pages through the
//!   sparse window and compares with the tag the CPU model expects for the page's current slot (0 when unbound);
//! - pool accounting (Part A) against a shadow model, edge-case rejections, aborts and the shutdown leak check.
//!
//! `--plant-hazard` records the ring copies twice with no barrier between them (proves synchronisation validation
//! is active). `--plant-stale` skips the epoch wait (spec 06 I3) on the frame submission: the run then PASSES only if
//! the GPU readback shows stale mappings, proving the data check is not blind.

use ash::vk;
use std::collections::{HashMap, HashSet};
use std::time::Instant;
use biscuit_gpu::{BoundBuffer, Choice, Device, Slab, SparseBinder, SparseWindow, Timeline, WINDOW_PAGE};
use biscuit_mem::page::{GuestPage, PageTable, Slot};
use biscuit_mem::policy::{Coherency, Publish};
use biscuit_mem::pool::PagePool;
use biscuit_mem::remap::{BindBatch, BindError, BindQueue, Remap, RemapError, RemapOp, Target};
use biscuit_mem::ring::{Ring, RingError};
use biscuit_mem::timeline::{Completed, Point, QueueId, RetireAt};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const MIB: u64 = 1 << 20;
/// Frames in flight (readback slots).
const SLOTS: usize = 4;
/// Ring readback bytes per slot.
const SLOT_BYTES: u64 = 16 * MIB;
/// Guest pages in the window (1 GiB).
const MODEL_PAGES: u32 = 16_384;
/// Pages read back per frame, and bytes read per page.
const MAX_CHECK: usize = 256;
const CHECK_BYTES: u64 = 16;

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

/// Bytes of ring span `k` written in frame `f`: a pattern the verifier can regenerate.
fn pattern(seed: u64, f: u64, k: u64, len: u64) -> Vec<u8> {
    let mut x = seed ^ (f << 20) ^ (k << 8) ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (x >> 56) as u8
        })
        .collect()
}

struct Opts {
    frames: u64,
    seed: u64,
    plant_hazard: bool,
    plant_stale: bool,
    gate_every: u64,
    gate_ms: u64,
    separate_queue: bool,
    serialize: u8,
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

/// One frame's verification work, kept until its slot retires.
struct Pending {
    value: u64,
    /// Ring spans: (frame, span index, length, readback offset).
    spans: Vec<(u64, u64, u64, u64)>,
    /// Remap reads: (offset in `rb2`, expected tag, guest page, frame, frames since the page was last remapped).
    checks: Vec<(u64, u32, u32, u64, u64, bool)>,
}

#[derive(Default)]
struct Stats {
    frames: u64,
    spans: u64,
    bytes: u64,
    ring_full: u64,
    verify_waits: u64,
    mismatched_spans: u64,
    submit_us: Vec<f64>,
    peak_used: u64,
    // Part B
    remaps: u64,
    ops: u64,
    ranges: u64,
    range_pages: u64,
    exhausted: u64,
    no_change: u64,
    bind_oom: u64,
    reads: u64,
    stale_reads: u64,
    reject_ok: u64,
    reject_bad: u64,
    abort_ok: u64,
    abort_bad: u64,
    model_errors: u64,
    bind_us: Vec<f64>,
    samples: Vec<String>,
    wrong_zero: u64,
    wrong_other: u64,
    /// Wrong reads by frames since the page's last remap: [0, 1, 2-3, 4+].
    wrong_age: [u64; 4],
    /// All reads by the same buckets.
    read_age: [u64; 4],
    /// Reads of pages untouched for 4+ frames: [near a remap in the same 2 MiB block within 1 frame, elsewhere],
    /// as (wrong, reads).
    old_near: [(u64, u64); 2],
    gated: u64,
    gate_held: u64,
    gate_overtook: u64,
}

/// Counts ranges while forwarding to the real binder.
struct Counting<'a> {
    inner: &'a mut SparseBinder,
    ranges: u64,
    pages: u64,
}

impl BindQueue for Counting<'_> {
    fn enqueue(&mut self, batch: &BindBatch, waits: &RetireAt, signal: Point) -> Result<(), BindError> {
        self.ranges += batch.ranges.len() as u64;
        self.pages += batch.ranges.iter().map(|r| u64::from(r.pages)).sum::<u64>();
        self.inner.enqueue(batch, waits, signal)
    }
}

/// CPU-side world: Part A structures, Part B, and the model of what each slot holds.
struct Sim {
    table: PageTable,
    pool: PagePool,
    remap: Remap,
    /// Unique tag the GPU wrote into each live slot.
    tags: HashMap<Slot, u32>,
    next_tag: u32,
    bound: Vec<GuestPage>,
    bound_set: HashSet<GuestPage>,
    /// Frame number and the frame each page was last remapped in.
    frame: u64,
    last_remap: HashMap<GuestPage, u64>,
    /// Frame each 2 MiB block (32 pages) last had a page remapped.
    leaf_remap: HashMap<u32, u64>,
    /// Unbound pages read back as zero (`residencyNonResidentStrict`).
    strict: bool,
    stats: Stats,
}

fn pg(n: u32) -> Option<GuestPage> {
    GuestPage::new(n)
}

impl Sim {
    fn new(slab_pages: u32, strict: bool, bind_q: QueueId) -> Res<Self> {
        let mut pool = PagePool::new();
        pool.add_slab(slab_pages)?;
        Ok(Self {
            table: PageTable::new(),
            pool,
            remap: Remap::new(bind_q),
            tags: HashMap::new(),
            next_tag: 1,
            bound: Vec::new(),
            bound_set: HashSet::new(),
            frame: 0,
            last_remap: HashMap::new(),
            leaf_remap: HashMap::new(),
            strict,
            stats: Stats::default(),
        })
    }

    /// Random distinct-page ops: scattered Alloc / Unbind / AliasOf / Bind, plus contiguous runs (so coalescing runs).
    fn gen_ops(&self, rng: &mut Rng) -> Vec<RemapOp> {
        let mut ops = Vec::new();
        let (mut targets, mut sources) = (HashSet::new(), HashSet::new());
        let want = 1 + rng.below(48) as usize;
        for _ in 0..200 {
            if ops.len() >= want {
                break;
            }
            if rng.below(4) == 0 {
                let len = 2 + rng.below(30) as u32;
                let start = rng.below(u64::from(MODEL_PAGES - len)) as u32;
                let unbind = rng.below(2) == 0;
                for n in start..start + len {
                    let Some(page) = pg(n) else { continue };
                    let bound = self.bound_set.contains(&page);
                    if targets.contains(&page) || sources.contains(&page) || (unbind && !bound) {
                        continue;
                    }
                    targets.insert(page);
                    ops.push(RemapOp { page, to: if unbind { Target::Unbind } else { Target::Alloc } });
                }
                continue;
            }
            let Some(page) = pg(rng.below(u64::from(MODEL_PAGES)) as u32) else { continue };
            if targets.contains(&page) || sources.contains(&page) {
                continue;
            }
            let bound = self.bound_set.contains(&page);
            let to = match rng.below(10) {
                0..=3 => Target::Alloc,
                4..=5 => match self.pick_bound(rng, &targets) {
                    Some(g) => {
                        sources.insert(g);
                        Target::AliasOf(g)
                    }
                    None => Target::Alloc,
                },
                6 => match self.pick_bound(rng, &HashSet::new()).and_then(|g| self.table.get(g)).and_then(|r| r.slot) {
                    Some(slot) => Target::Bind(slot),
                    None => Target::Alloc,
                },
                _ if bound => Target::Unbind,
                _ => Target::Alloc,
            };
            targets.insert(page);
            ops.push(RemapOp { page, to });
        }
        ops
    }

    fn pick_bound(&self, rng: &mut Rng, avoid: &HashSet<GuestPage>) -> Option<GuestPage> {
        (0..8).find_map(|_| {
            let g = *self.bound.get(rng.below(self.bound.len() as u64) as usize)?;
            (!avoid.contains(&g)).then_some(g)
        })
    }

    /// Edge-case rejections, tried while a transaction is in flight. Each must fail with exactly this error.
    fn battery(&mut self, ops: &[RemapOp]) {
        let Some(busy) = ops.iter().map(|o| o.page).find(|p| self.remap.is_in_flight(*p)) else { return };
        let Some(free) = (0..MODEL_PAGES).filter_map(pg).find(|p| !self.remap.is_in_flight(*p)) else { return };
        let alloc = |page| RemapOp { page, to: Target::Alloc };
        let cases: [(Vec<RemapOp>, RemapError); 4] = [
            (vec![], RemapError::Empty),
            (vec![alloc(free), alloc(free)], RemapError::DuplicatePage(free)),
            (vec![alloc(busy)], RemapError::InFlight(busy)),
            (vec![RemapOp { page: free, to: Target::AliasOf(busy) }], RemapError::InFlight(busy)),
        ];
        let free_before = (self.pool.free_pages(), self.pool.pending_pages());
        for (ops, want) in cases {
            match self.remap.stage(&ops, &mut self.pool, &self.table) {
                Err(e) if e == want => self.stats.reject_ok += 1,
                _ => self.stats.reject_bad += 1,
            }
        }
        // A rejected stage must not leak or take a reference.
        if (self.pool.free_pages(), self.pool.pending_pages()) != free_before {
            self.stats.reject_bad += 1;
        }
    }

    /// Stage + seal + abort must leave pool, table slots and page users exactly as they were.
    fn abort_probe(&mut self, ops: &[RemapOp]) {
        let before_pool = (self.pool.free_pages(), self.pool.pending_pages());
        let before: Vec<_> = ops.iter().map(|o| self.table.get(o.page).map(|r| (r.slot, r.users)).unwrap_or_default()).collect();
        let Ok(tx) = self.remap.stage(ops, &mut self.pool, &self.table) else { return };
        let sealed = self.remap.seal(tx, &mut self.table);
        let aborted = self.remap.abort(tx, &mut self.pool, &mut self.table);
        let after: Vec<_> = ops.iter().map(|o| self.table.get(o.page).map(|r| (r.slot, r.users)).unwrap_or_default()).collect();
        let clean = sealed.is_ok()
            && aborted.is_ok()
            && before == after
            && before_pool == (self.pool.free_pages(), self.pool.pending_pages())
            && self.remap.open_transactions() == 0
            && ops.iter().all(|o| !self.remap.is_in_flight(o.page));
        if clean { self.stats.abort_ok += 1 } else { self.stats.abort_bad += 1 }
    }

    /// stage, (battery), seal, enqueue, publish. `Ok(Some(fills))` = applied; `Ok(None)` = skipped (pool full, nothing to
    /// change, or the bind ran out of memory and was aborted).
    fn apply(&mut self, ops: &[RemapOp], binder: &mut SparseBinder, tl: &mut Timeline, bq: QueueId, excl: &mut f64) -> Res<Option<Vec<(Slot, u32)>>> {
        let tx = match self.remap.stage(ops, &mut self.pool, &self.table) {
            Ok(tx) => tx,
            Err(RemapError::PoolExhausted(_)) => {
                self.stats.exhausted += 1;
                return Ok(None);
            }
            Err(RemapError::NoChange) => {
                self.stats.no_change += 1;
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
        };
        let g = Instant::now();
        self.battery(ops);
        *excl += g.elapsed().as_secs_f64() * 1e6;
        self.remap.seal(tx, &mut self.table)?;
        let signal = Point { queue: bq, value: tl.peek_next() };
        let mut q = Counting { inner: binder, ranges: 0, pages: 0 };
        let t = Instant::now();
        let queued = self.remap.enqueue(tx, &mut q, signal);
        let bind_us = t.elapsed().as_secs_f64() * 1e6;
        match queued {
            Ok(_) => {
                self.stats.bind_us.push(bind_us);
                // Claim the value only now that the signalling bind has been accepted: no unsignaled point exists.
                tl.next_value();
                self.stats.ranges += q.ranges;
                self.stats.range_pages += q.pages;
            }
            Err(RemapError::Bind(BindError::OutOfMemory)) => {
                self.remap.abort(tx, &mut self.pool, &mut self.table)?;
                self.stats.bind_oom += 1;
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
        }
        self.remap.publish(tx, &mut self.table, &mut self.pool)?;
        self.stats.remaps += 1;
        self.stats.ops += ops.len() as u64;
        for op in ops {
            self.last_remap.insert(op.page, self.frame);
            self.leaf_remap.insert(op.page.number() >> 5, self.frame);
        }
        let mut fills = Vec::new();
        for op in ops {
            let slot = self.table.get(op.page).and_then(|r| r.slot);
            match (slot, self.bound_set.contains(&op.page)) {
                (Some(_), false) => {
                    self.bound_set.insert(op.page);
                    self.bound.push(op.page);
                }
                (None, true) => {
                    self.bound_set.remove(&op.page);
                    self.bound.retain(|p| *p != op.page);
                }
                _ => {}
            }
            if let (Target::Alloc, Some(slot)) = (op.to, slot) {
                let tag = self.next_tag;
                self.next_tag += 1;
                self.tags.insert(slot, tag);
                fills.push((slot, tag));
            }
        }
        Ok(Some(fills))
    }

    /// The word the GPU must read at the start of `page`, or `None` when it is not checkable.
    fn expected(&self, page: GuestPage) -> Option<u32> {
        match self.table.get(page).and_then(|r| r.slot) {
            Some(slot) => self.tags.get(&slot).copied(),
            None => self.strict.then_some(0),
        }
    }

    /// Pool accounting against the table: each live slot's reference count equals the number of pages bound to it.
    fn check_model(&self) -> u64 {
        let mut counts: HashMap<Slot, u16> = HashMap::new();
        for page in &self.bound {
            if let Some(slot) = self.table.get(*page).and_then(|r| r.slot) {
                *counts.entry(slot).or_insert(0) += 1;
            }
        }
        let wrong = counts.iter().filter(|(s, n)| self.pool.refs(**s) != Some(**n)).count() as u64;
        let accounted = self.pool.free_pages() + self.pool.pending_pages() + counts.len() == self.pool.total_pages();
        wrong + u64::from(!accounted)
    }
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("slice1-load: {e}");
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
    let o = Opts {
        frames: arg(&args, "--frames").map(|s| s.parse()).transpose()?.unwrap_or(600),
        seed: arg(&args, "--seed").map(|s| s.parse()).transpose()?.unwrap_or(1),
        plant_hazard: args.iter().any(|a| a == "--plant-hazard"),
        plant_stale: args.iter().any(|a| a == "--plant-stale"),
        gate_every: arg(&args, "--gate").map(|s| s.parse()).transpose()?.unwrap_or(0),
        serialize: arg(&args, "--serialize").map(|s| s.parse()).transpose()?.unwrap_or(0),
        separate_queue: args.iter().any(|a| a == "--separate-queue"),
        gate_ms: arg(&args, "--gate-ms").map(|s| s.parse()).transpose()?.unwrap_or(100),
    };
    let choice = match arg(&args, "--uuid") {
        Some(h) => Choice::Uuid(parse_uuid(&h)?),
        None => Choice::Best,
    };

    // Gate 2 decision 3: guest windows are reserved before the Vulkan device exists.
    #[cfg(windows)]
    let windows = reserve_windows()?;

    let dev = Device::new(choice)?;
    let caps = dev.caps;
    let coherency = if caps.direct { Coherency::Direct } else { Coherency::Staged };
    println!("device: {} | driver {}", dev.name, dev.driver);
    println!(
        "caps: uma {} | coherency {coherency:?} (publish {:?}) | window type {} | slab {} MiB | ring {:?} | aliasing {} | unbound reads zero {} | import align {:?}",
        caps.uma, coherency.publish(), caps.window_type, caps.slab_bytes / MIB, caps.ring, caps.sparse_aliased, caps.non_resident_zero, caps.import_alignment
    );
    println!("binding: {:?}", dev.binding);
    if caps.uma && (caps.ring.is_some() || coherency.publish() != Publish::Nothing) {
        println!("FAIL: UMA device with a write ring or a non-trivial publish");
        return Ok(false);
    }
    let ok = exercise(&dev, &o)?;
    #[cfg(windows)]
    drop(windows);
    Ok(ok)
}

#[cfg(windows)]
fn reserve_windows() -> Res<[biscuit_mem::win::Window; 2]> {
    use biscuit_mem::win::Window;
    // Sizes are the load generator's choice (D1 = A: the guest layout belongs to the empty `bind`).
    let low = Window::reserve(256 * MIB, 256 * MIB, (1 << 32) - 1)?;
    let high = Window::reserve(4096 * MIB, 1 << 32, (1 << 40) - 1)?;
    println!(
        "windows reserved before vkCreateDevice: {:#x}+{} MiB (below 4 GiB), {:#x}+{} MiB (below 2^40)",
        low.base(), low.bytes() / MIB, high.base(), high.bytes() / MIB
    );
    Ok([low, high])
}

fn exercise(dev: &Device, o: &Opts) -> Res<bool> {
    let d = &dev.device;
    let (seed, frames) = (o.seed, o.frames);
    let mut timeline = Timeline::new(dev)?;
    // A second timeline that only the host signals: gates binds for `--gate` (queue 1 in `RetireAt`).
    let mut gate = Timeline::new(dev)?;
    let gate_q = QueueId::new(1).ok_or("queue id")?;
    // Binds signal their own timeline (queue 2), even on the work queue: binds are not ordered against submits.
    let mut bind_tl = Timeline::new(dev)?;
    let bind_q = QueueId::new(2).ok_or("queue id")?;
    let hvc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let host = biscuit_gpu::caps::pick(&dev.memory, u32::MAX, &[(hvc | vk::MemoryPropertyFlags::HOST_CACHED, vk::MemoryPropertyFlags::empty()), (hvc, vk::MemoryPropertyFlags::empty())])
        .ok_or("no host-coherent memory type")?;
    let readback = BoundBuffer::new(dev, SLOT_BYTES * SLOTS as u64, host)?;
    let rb2 = BoundBuffer::new(dev, (SLOTS * MAX_CHECK) as u64 * CHECK_BYTES, host)?;
    let ring_mem = match &dev.caps.ring {
        Some(plan) => Some(biscuit_gpu::memory::ring_memory(dev, plan)?),
        None => None,
    };
    let mut ring = match &ring_mem {
        Some(m) => Some(Ring::new(m.bytes).ok_or("ring size is not a power of two")?),
        None => None,
    };
    let slab = Slab::new(dev)?;
    let window = SparseWindow::new(dev, u64::from(MODEL_PAGES) * WINDOW_PAGE)?;
    // A plain buffer over the slab memory: the GPU writes each slot's tag through it.
    let sb_info = vk::BufferCreateInfo::default().size(slab.bytes).usage(vk::BufferUsageFlags::TRANSFER_DST);
    // SAFETY: valid create info; destroyed at the end.
    let slab_buf = unsafe { d.create_buffer(&sb_info, None)? };
    // SAFETY: live buffer.
    if unsafe { d.get_buffer_memory_requirements(slab_buf) }.memory_type_bits & (1 << dev.caps.window_type) == 0 {
        return Err("a plain buffer cannot use the window memory type".into());
    }
    // SAFETY: the memory is at least as large as the buffer and unbound to any other buffer at offset 0.
    unsafe { d.bind_buffer_memory(slab_buf, slab.memory, 0)? };
    let mut binder = SparseBinder::new(dev, &window, pg(0).ok_or("page")?);
    if o.separate_queue {
        if !dev.separate_bind_queue {
            return Err("--separate-queue: the queue family has only one queue".into());
        }
        binder.set_queue(dev.bind_queue);
    }
    println!("sparse binds on {}", if o.separate_queue { "a separate queue of the same family" } else { "the work queue" });
    binder.set_slab(0, slab.memory, slab.bytes);
    binder.set_timeline(QueueId::MAIN, timeline.semaphore());
    binder.set_timeline(gate_q, gate.semaphore());
    binder.set_bind_timeline(bind_q, bind_tl.semaphore());
    let mut sim = Sim::new(slab.pages(), dev.caps.non_resident_zero, bind_q)?;

    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(dev.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    // SAFETY: valid create info; destroyed at the end.
    let cmd_pool = unsafe { d.create_command_pool(&pool_info, None)? };
    // SAFETY: valid allocate info; freed with the pool.
    let cbs = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).command_buffer_count(SLOTS as u32))? };

    let mut rng = Rng(seed | 1);
    let mut done = Completed::default();
    let mut pending: [Option<Pending>; SLOTS] = Default::default();
    let all = vk::PipelineStageFlags::ALL_COMMANDS;

    for f in 0..frames {
        let s = (f % SLOTS as u64) as usize;
        // Verification (outside the submit path): this slot's previous frame must have retired.
        if let Some(p) = pending[s].take() {
            if timeline.completed(dev)? < p.value {
                sim.stats.verify_waits += 1;
                timeline.wait(dev, p.value, u64::MAX)?;
            }
            sim.stats.mismatched_spans += verify_spans(&readback, &p, seed);
            note_wrong(&mut sim.stats, &verify_reads(&rb2, &p));
            sim.stats.reads += p.checks.len() as u64;
            for c in &p.checks {
                sim.stats.read_age[age_bucket(c.4)] += 1;
                if age_bucket(c.4) == 3 {
                    sim.stats.old_near[usize::from(!c.5)].1 += 1;
                }
            }
        }

        // ---- submit path: poll, retire, remap, reserve, write, record, close, submit. Never waits. ----
        let t0 = Instant::now();
        let mut excl = 0.0f64; // test-only work inside the window (op generation, rejection batteries, patterns)
        done.observe(QueueId::MAIN, timeline.completed(dev)?);
        done.observe(gate_q, gate.completed(dev)?);
        done.observe(bind_q, bind_tl.completed(dev)?);
        sim.pool.reclaim(&done);
        sim.remap.prune(&done);
        let cb = cbs[s];
        // SAFETY: the slot's previous submission retired (verified above), so its command buffer is free.
        unsafe {
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        }
        sim.frame = f;
        let g = Instant::now();
        let ops = sim.gen_ops(&mut rng);
        if f % 7 == 3 {
            sim.abort_probe(&ops);
        }
        excl += g.elapsed().as_secs_f64() * 1e6;
        let gated = o.gate_every > 0 && f % o.gate_every == o.gate_every - 1;
        let gate_value = if gated { gate.next_value() } else { 0 };
        if gated {
            // The bind will wait for every old use of these pages, including this host-signalled point.
            for op in &ops {
                sim.table.entry(op.page).used_at(Point { queue: gate_q, value: gate_value });
            }
        }
        let mut fills = Vec::new();
        let mut check_pages: Vec<GuestPage> = Vec::new();
        let mut applied = false;
        if o.serialize >= 2 {
            timeline.wait(dev, timeline.last_value(), u64::MAX)?;
        }
        if let Some(fl) = sim.apply(&ops, &mut binder, &mut bind_tl, bind_q, &mut excl)? {
            fills = fl;
            check_pages = ops.iter().map(|o| o.page).collect();
            applied = true;
            if o.serialize >= 1 {
                bind_tl.wait(dev, bind_tl.last_value(), u64::MAX)?;
            }
        }
        let g = Instant::now();
        for _ in 0..32 {
            if let Some(p) = sim.pick_bound(&mut rng, &check_pages.iter().copied().collect()) {
                check_pages.push(p);
            }
            if let Some(p) = pg(rng.below(u64::from(MODEL_PAGES)) as u32) {
                check_pages.push(p);
            }
        }
        check_pages.truncate(MAX_CHECK);
        excl += g.elapsed().as_secs_f64() * 1e6;

        let value = timeline.next_value();
        let point = Point { queue: QueueId::MAIN, value };
        // Remap reads: tag the new slots, then read sampled pages back through the sparse window.
        let barrier = |src: vk::PipelineStageFlags, sa, dst: vk::PipelineStageFlags, da| {
            let mb = [vk::MemoryBarrier::default().src_access_mask(sa).dst_access_mask(da)];
            // SAFETY: recording.
            unsafe { d.cmd_pipeline_barrier(cb, src, dst, vk::DependencyFlags::empty(), &mb, &[], &[]) };
        };
        barrier(all, vk::AccessFlags::MEMORY_WRITE, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        for (slot, tag) in &fills {
            // SAFETY: recording; the page lies inside the slab buffer and is a multiple of 4 bytes.
            unsafe { d.cmd_fill_buffer(cb, slab_buf, slot.offset(), WINDOW_PAGE, *tag) };
        }
        barrier(vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
        let mut wait = RetireAt::NOW;
        let (mut regions, mut checks) = (Vec::new(), Vec::new());
        for page in &check_pages {
            let Some(exp) = sim.expected(*page) else { continue };
            let dst = (s * MAX_CHECK + regions.len()) as u64 * CHECK_BYTES;
            regions.push(vk::BufferCopy::default().src_offset(u64::from(page.number()) * WINDOW_PAGE).dst_offset(dst).size(CHECK_BYTES));
            let age = sim.last_remap.get(page).map_or(u64::MAX, |r| f - r);
            let near = sim.leaf_remap.get(&(page.number() >> 5)).is_some_and(|lf| f - lf <= 1);
            checks.push((dst, exp, page.number(), f, age, near));
            wait = wait.merge(sim.remap.required_epoch(*page));
            sim.table.entry(*page).used_at(point);
        }
        if !regions.is_empty() {
            // SAFETY: recording; regions lie inside both buffers.
            unsafe { d.cmd_copy_buffer(cb, window.buffer, rb2.buffer, &regions) };
        }

        let mut spans = Vec::new();
        if let (Some(ring), Some(mem)) = (ring.as_mut(), ring_mem.as_ref()) {
            ring.retire(&done);
            let mut rb_off = s as u64 * SLOT_BYTES;
            let mut copies = Vec::new();
            for k in 0..1 + rng.below(8) {
                let len = 256 + rng.below(2 * MIB);
                if rb_off + len > (s as u64 + 1) * SLOT_BYTES {
                    break;
                }
                let span = match ring.reserve(len, 256) {
                    Ok(span) => span,
                    Err(RingError::Full(_) | RingError::FullOpen) => {
                        sim.stats.ring_full += 1;
                        break;
                    }
                    Err(e) => return Err(e.into()),
                };
                let g = Instant::now();
                let data = pattern(seed, f, k, len);
                excl += g.elapsed().as_secs_f64() * 1e6;
                // SAFETY: `span` was just reserved from the ring, which handed it out only after every earlier GPU
                // use of those bytes retired (`ring.retire(&done)` above); only this thread writes the ring memory.
                unsafe { mem.write(span.offset, &data)? };
                copies.push(vk::BufferCopy::default().src_offset(span.offset).dst_offset(rb_off).size(len));
                spans.push((f, k, len, rb_off));
                rb_off = (rb_off + len).next_multiple_of(256);
                sim.stats.spans += 1;
                sim.stats.bytes += len;
            }
            if !copies.is_empty() {
                // SAFETY: recording; copies lie inside both buffers; host writes before submit need no barrier.
                unsafe { d.cmd_copy_buffer(cb, mem.buffer, readback.buffer, &copies) };
                if o.plant_hazard {
                    // SAFETY: as above; deliberately unsynchronised with the previous copy.
                    unsafe { d.cmd_copy_buffer(cb, mem.buffer, readback.buffer, &copies) };
                }
            }
            sim.stats.peak_used = sim.stats.peak_used.max(ring.used());
            ring.close(RetireAt::NOW.after(point));
        }

        barrier(vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
        // I3: the submission waits for the epoch of every remapped page it reads. `--plant-stale` skips this.
        let wait_value = if o.plant_stale { 0 } else { wait.value(bind_q) };
        let (wait_sems, wait_vals, wait_stages) = ([bind_tl.semaphore()], [wait_value], [vk::PipelineStageFlags::TRANSFER]);
        let (one, sems, vals) = ([cb], [timeline.semaphore()], [value]);
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let mut submit = vk::SubmitInfo::default().command_buffers(&one).signal_semaphores(&sems);
        if wait_value > 0 {
            tl = tl.wait_semaphore_values(&wait_vals);
            submit = submit.wait_semaphores(&wait_sems).wait_dst_stage_mask(&wait_stages);
        }
        let submit = submit.push_next(&mut tl);
        // SAFETY: recording ends and is submitted; the semaphore value is strictly increasing.
        unsafe {
            d.end_command_buffer(cb)?;
            d.queue_submit(dev.queue, &[submit], vk::Fence::null())?;
        }
        sim.stats.submit_us.push(t0.elapsed().as_secs_f64() * 1e6 - excl);
        pending[s] = Some(Pending { value, spans, checks });
        if gated {
            // Test-only: give the command buffer a head start over the gated bind, then release the gate.
            let finished = applied && timeline.wait(dev, value, o.gate_ms * 1_000_000)?;
            if applied {
                sim.stats.gated += 1;
                if finished { sim.stats.gate_overtook += 1 } else { sim.stats.gate_held += 1 }
            }
            // SAFETY: the semaphore is live; the value is above its current payload.
            unsafe { d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate.semaphore()).value(gate_value))? };
        }
        sim.stats.model_errors += sim.check_model();
        sim.stats.frames += 1;
    }

    // Shutdown (tool only): wait for everything, verify the last slots, then unbind every page through Remap.
    timeline.wait(dev, timeline.last_value(), u64::MAX)?;
    for p in pending.iter_mut().filter_map(Option::take) {
        sim.stats.mismatched_spans += verify_spans(&readback, &p, seed);
        note_wrong(&mut sim.stats, &verify_reads(&rb2, &p));
        sim.stats.reads += p.checks.len() as u64;
            for c in &p.checks {
                sim.stats.read_age[age_bucket(c.4)] += 1;
                if age_bucket(c.4) == 3 {
                    sim.stats.old_near[usize::from(!c.5)].1 += 1;
                }
            }
    }
    done.observe(QueueId::MAIN, timeline.completed(dev)?);
    done.observe(gate_q, gate.completed(dev)?);
    done.observe(bind_q, bind_tl.completed(dev)?);
    sim.pool.reclaim(&done);
    sim.remap.prune(&done);
    let mut excl = 0.0;
    while !sim.bound.is_empty() {
        let chunk: Vec<RemapOp> = sim.bound.iter().take(4096).map(|p| RemapOp { page: *p, to: Target::Unbind }).collect();
        if sim.apply(&chunk, &mut binder, &mut bind_tl, bind_q, &mut excl)?.is_none() {
            return Err("shutdown unbind was skipped".into());
        }
    }
    timeline.wait(dev, timeline.last_value(), u64::MAX)?;
    bind_tl.wait(dev, bind_tl.last_value(), u64::MAX)?;
    done.observe(QueueId::MAIN, timeline.completed(dev)?);
    done.observe(gate_q, gate.completed(dev)?);
    done.observe(bind_q, bind_tl.completed(dev)?);
    sim.pool.reclaim(&done);
    sim.remap.prune(&done);
    let leak = sim.pool.free_pages() != sim.pool.total_pages() || sim.remap.pending_epochs() != 0 || sim.remap.open_transactions() != 0;
    if let Some(r) = ring.as_mut() {
        r.retire(&done);
    }
    let ring_drained = ring.as_ref().is_none_or(|r| r.used() == 0);

    let pass = report(&sim, leak, ring_drained, o);
    // SAFETY: the GPU is idle (waited above); objects destroyed children-first.
    unsafe {
        d.device_wait_idle()?;
        d.destroy_command_pool(cmd_pool, None);
        d.destroy_buffer(slab_buf, None);
        window.destroy(dev);
        if let Some(m) = ring_mem {
            m.destroy(dev);
        }
        rb2.destroy(dev);
        readback.destroy(dev);
        slab.destroy(dev);
        timeline.destroy(dev);
        gate.destroy(dev);
        bind_tl.destroy(dev);
    }
    Ok(pass)
}

/// Compares a retired slot's ring readback with the regenerated patterns; returns mismatched spans.
fn verify_spans(readback: &BoundBuffer, p: &Pending, seed: u64) -> u64 {
    p.spans
        .iter()
        .filter(|(f, k, len, off)| {
            // SAFETY: the producing submission completed, the memory is host-coherent and `[off, off + len)` lies
            // inside the readback buffer.
            let got = unsafe { std::slice::from_raw_parts(readback.ptr.add(*off as usize), *len as usize) };
            got != pattern(seed, *f, *k, *len).as_slice()
        })
        .count() as u64
}

/// Compares the sparse-window reads of a retired frame with the tags the model expects; returns the wrong reads as
/// (guest page, frame, expected, first word read).
fn verify_reads(rb2: &BoundBuffer, p: &Pending) -> Vec<(u32, u64, u32, u32, u64, bool)> {
    p.checks
        .iter()
        .filter_map(|(off, want, page, frame, age, near)| {
            // SAFETY: the producing submission completed, the memory is host-coherent and the 16 bytes lie inside `rb2`.
            let got = unsafe { std::slice::from_raw_parts(rb2.ptr.add(*off as usize).cast::<u32>(), (CHECK_BYTES / 4) as usize) };
            got.iter().any(|w| w != want).then_some((*page, *frame, *want, got[0], *age, *near))
        })
        .collect()
}

/// Adds wrong reads to the statistics and keeps the first few as samples.
fn age_bucket(age: u64) -> usize {
    match age {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        _ => 3,
    }
}

fn note_wrong(stats: &mut Stats, wrong: &[(u32, u64, u32, u32, u64, bool)]) {
    stats.stale_reads += wrong.len() as u64;
    for (page, frame, want, got, age, near) in wrong {
        stats.wrong_age[age_bucket(*age)] += 1;
        if age_bucket(*age) == 3 {
            stats.old_near[usize::from(!*near)].0 += 1;
        }
        if *got == 0 { stats.wrong_zero += 1 } else { stats.wrong_other += 1 }
        if stats.samples.len() < 8 {
            stats.samples.push(format!("frame {frame} page {page} (remapped {} frames before): expected {want:#x}, read {got:#x}", if *age == u64::MAX { "never".to_string() } else { age.to_string() }));
        }
    }
}

/// Prints the summary; returns whether the run passed (for `--plant-stale`: whether the stale reads were detected).
fn report(sim: &Sim, leak: bool, ring_drained: bool, o: &Opts) -> bool {
    let s = &sim.stats;
    let mut us = s.submit_us.clone();
    us.sort_by(f64::total_cmp);
    let pct = |p: f64| us.get(((us.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(0.0);
    println!("frames {} | ring spans {} ({} MiB) | ring full {} | peak ring use {} MiB", s.frames, s.spans, s.bytes / MIB, s.ring_full, s.peak_used / MIB);
    println!(
        "submit path (poll+retire+remap+copy into ring+record+submit, test-only work excluded): p50 {:.0} us, p99 {:.0} us, max {:.0} us; waits inside it: 0 by construction",
        pct(0.5), pct(0.99), pct(1.0)
    );
    let mut bu = s.bind_us.clone();
    bu.sort_by(f64::total_cmp);
    let bp = |p: f64| bu.get(((bu.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(0.0);
    println!(
        "Remap::enqueue CPU time (coalesce + vkQueueBindSparse), {:.1} ops/transaction: p50 {:.0} us, p99 {:.0} us, max {:.0} us",
        s.ops as f64 / s.remaps.max(1) as f64, bp(0.5), bp(0.99), bp(1.0)
    );
    println!("verifier waits (outside the submit path): {}", s.verify_waits);
    println!(
        "remap: {} transactions, {} ops, {} bind ranges for {} pages ({:.1} pages/range); skipped: pool full {}, no change {}, bind OOM {}",
        s.remaps, s.ops, s.ranges, s.range_pages, s.range_pages as f64 / s.ranges.max(1) as f64, s.exhausted, s.no_change, s.bind_oom
    );
    println!(
        "edge cases: rejections {} ok / {} wrong; aborts {} clean / {} dirty; pool model errors {}; leak at shutdown {leak}; ring drained {ring_drained}",
        s.reject_ok, s.reject_bad, s.abort_ok, s.abort_bad, s.model_errors
    );
    if s.gated > 0 {
        println!("gated binds (host holds the bind {} ms): {} frames; command buffer held behind the bind {}, finished first {}", o.gate_ms, s.gated, s.gate_held, s.gate_overtook);
    }
    println!("GPU readback of the sparse window: {} page reads, {} stale/wrong; ring: {} mismatched spans", s.reads, s.stale_reads, s.mismatched_spans);
    // Without the planted fault, a command buffer finishing before its gated bind violates I2 or I3.
    let ordered = o.plant_stale || s.gate_overtook == 0;
    if s.stale_reads > 0 {
        println!("wrong reads: {} read zero, {} read another value", s.wrong_zero, s.wrong_other);
        println!("  untouched pages (4+ frames): near a remap in the same 2 MiB block (wrong, reads) {:?}; elsewhere {:?}", s.old_near[0], s.old_near[1]);
        println!("  by frames since the page was remapped [0 | 1 | 2-3 | 4+]: wrong {:?} of reads {:?}", s.wrong_age, s.read_age);
        for line in &s.samples {
            println!("  {line}");
        }
    }
    let clean = ordered && s.mismatched_spans == 0 && s.model_errors == 0 && !leak && ring_drained && s.reject_bad == 0 && s.abort_bad == 0 && s.reject_ok > 0 && s.abort_ok > 0;
    if o.plant_stale {
        let detected = s.stale_reads > 0 && clean;
        println!("PLANT-STALE RESULT: {} ({} stale reads seen in GPU readback with the epoch wait skipped)", if detected { "DETECTED" } else { "BLIND (data check did not catch it)" }, s.stale_reads);
        detected
    } else {
        let pass = clean && s.stale_reads == 0 && s.reads > 0;
        println!("SLICE1-LOAD RESULT: {} ({} mismatched spans, {} wrong page reads)", if pass { "PASS" } else { "FAIL" }, s.mismatched_spans, s.stale_reads);
        pass
    }
}
