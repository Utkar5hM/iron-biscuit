//! The submission owner (spec 19 D5, D6): guest queues, the visibility boundary, the execute-time merge, queue
//! family ownership transfers, the present blit, and the graveyard that frees objects behind the GPU.
//!
//! Everything here runs under [`Runtime::owner`]; recording threads never reach it. No step waits on the CPU: a bind
//! batch whose pages are still in flight, a full staging ring or a refused upload stays queued for the next boundary.

use crate::com::{
    Com, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, Guid, Hresult, IID_BISCUIT_PRESENT, IID_COMMAND_QUEUE, IID_PAGEABLE, Interface, S_OK,
    child_iids, query_interface,
};
use crate::descriptors::Heap;
use crate::list::ops::Stream;
use crate::list::{Allocator, List, Rec};
use crate::resource::{Place, Res, ResKind, Texture};
use crate::rt::{Config, Runtime, Section, Stats, Teardown, lock};
use crate::sync::{Fence, Reach, Watch};
use ash::vk;
use ash::vk::Handle;
use biscuit_frame::cbv::PageSpan;
use biscuit_frame::family::{FamilyMap, Owned, Transfer};
use biscuit_frame::record::RecordList;
use biscuit_frame::slots::GuestSlotTable;
use biscuit_frame::track::{DrawSync, MergeOut, SlotWriters, Use};
use biscuit_gpu::swapchain::Frame;
use biscuit_gpu::{Acquire, BoundBuffer, Device, GuestQueue, Qfot, QfotRange, Slab, SparseBinder, SparseWindow, Submitter, Swapchain, Timeline};
use biscuit_mem::page::{GuestPage, PAGE_SHIFT, PAGE_SIZE, PageTable};
use biscuit_mem::pool::PagePool;
use biscuit_mem::remap::{Remap, RemapError, RemapOp, Target};
use biscuit_mem::ring::Ring;
use biscuit_mem::timeline::{Completed, MAX_QUEUES, Point, QueueId, RetireAt};
use biscuit_os::Xmem;
use biscuit_os::xmem::Boundary;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::Ordering;

mod stream;
pub use stream::Lanes;
use stream::{image_range, init_image};
#[cfg(feature = "fault-injection")]
pub use stream::{arm_drop_storage_release, dropped_storage_releases};

/// Guest queues (spec 19 D6 as amended by spec 21 L3: `MAX_QUEUES` less the bind queue and the two storage lanes).
pub const MAX_GUEST_QUEUES: usize = 5;
/// The bind timeline's queue id.
pub const BIND_Q: QueueId = match QueueId::new(7) {
    Some(q) => q,
    None => QueueId::MAIN,
};
/// Staging ring bytes (uploads of guest-published pages).
const RING_BYTES: u64 = 8 << 20;
/// Longest upload run.
const MAX_RUN: u32 = 64;
/// Encode times kept for the report's percentiles.
const ENCODE_SAMPLES: usize = 1 << 16;
/// Longest present acquire (a bounded CPU wait taken with the owner unlocked; a timeout drops the frame).
const ACQUIRE_NS: u64 = 1_000_000_000;

type S2 = vk::PipelineStageFlags2;
type A2 = vk::AccessFlags2;
const SRC: (S2, A2) = (S2::ALL_COMMANDS, A2::MEMORY_WRITE);
const DST: (S2, A2) = (S2::ALL_COMMANDS, A2::from_raw(A2::MEMORY_READ.as_raw() | A2::MEMORY_WRITE.as_raw()));

/// The outcome of one bind batch at a boundary.
enum Applied {
    /// Published (or nothing to change).
    Done,
    /// Nothing changed; it stays queued.
    Deferred,
    /// Enqueued on the GPU but not published: the runtime cannot continue.
    Fatal,
}

/// An object whose last guest reference went away: freed once every submission made before that retired.
pub enum Grave {
    /// A descriptor heap (its slot table and host partition).
    Heap(Box<Com<Heap>>),
    /// A heap's placement.
    Place(Arc<Place>),
    /// A resource (a texture's image and id).
    Resource(Box<Com<Res>>),
    /// A command allocator (its pool).
    Allocator(Box<Com<Allocator>>),
    /// A command list.
    List(Box<Com<List>>),
    /// A command queue: its slot becomes reusable by a queue of the same type.
    Queue(Box<Com<Queue>>),
}

/// Hands `grave` to the owner (any thread; the owner sweeps it at its next poll). Never takes the owner lock.
pub fn bury(rt: &Runtime, grave: Grave) {
    lock(&rt.morgue).push(grave);
}

/// One guest queue.
pub struct GuestQ {
    /// Type.
    pub kind: GuestQueue,
    /// Timeline id.
    pub id: QueueId,
    sub: Submitter,
    tl: Timeline,
    /// Host queue family.
    pub family: u32,
    /// Latest submitted point (value 0: none).
    pub last: Point,
    pool: vk::CommandPool,
    spare: Vec<vk::CommandBuffer>,
    pending: VecDeque<(u64, vk::CommandBuffer)>,
    /// Buffers begun since the last present: one frame's demand ([`GuestQ::frame_end`]).
    frame: usize,
    /// GPU waits for the next submission (queue `Wait`).
    pub waits: RetireAt,
    /// Its `ID3D12CommandQueue` was released: a new queue of the same type takes this slot and its timeline.
    released: bool,
}

impl GuestQ {
    /// An owner command buffer (pre copies, transfer halves, present blit), begun.
    fn cb(&mut self, d: &ash::Device) -> Option<vk::CommandBuffer> {
        if self.spare.is_empty() {
            // `done` can predate a blocking acquire (present blit): reuse what retired since. Else the pool doubles (as
            // many as are in flight): the fallback for demand `frame_end` has not sized it for.
            // SAFETY: a query (never a wait) of this queue's live timeline semaphore.
            self.recycle(unsafe { d.get_semaphore_counter_value(self.tl.semaphore()) }.unwrap_or(0));
            if self.spare.is_empty() {
                self.grow(d, self.pending.len().max(1));
            }
        }
        let cb = self.spare.pop()?;
        self.frame += 1;
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: a buffer of a `RESET_COMMAND_BUFFER` pool that is not pending (spare); begin resets it.
        if unsafe { d.begin_command_buffer(cb, &begin) }.is_err() {
            self.spare.push(cb);
            return None;
        }
        Some(cb)
    }

    /// Adds `n` buffers to the pool (none when the host cannot allocate them).
    fn grow(&mut self, d: &ash::Device, n: usize) {
        let info = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(n as u32);
        // SAFETY: owner-only pool (owner lock).
        self.spare.extend(unsafe { d.allocate_command_buffers(&info) }.unwrap_or_default());
    }

    /// A present ends a frame: sizes the pool for `frames` frames as heavy as this one, the most a guest pacing itself
    /// by presents alone has in flight ([`Swapchain::frames_in_flight`]), so the steady state never allocates. Nothing
    /// else bounds it (`ExecuteCommandLists` never waits; the guest's fence waits only lower it), so a stretch with no
    /// present counts as one frame, and one call at most doubles the pool: a load is not sized as if it were a frame.
    fn frame_end(&mut self, d: &ash::Device, frames: usize) {
        let have = self.spare.len() + self.pending.len();
        let more = (frames * std::mem::take(&mut self.frame)).saturating_sub(have).min(have);
        if more > 0 {
            self.grow(d, more);
        }
    }

    /// Submits `cbs` signalling this queue's next point; claims it on success. A failure keeps its exact error.
    fn submit(&mut self, cbs: &[vk::CommandBuffer], waits: &RetireAt) -> Result<Point, biscuit_gpu::Error> {
        let point = Point { queue: self.id, value: self.tl.peek_next() };
        // SAFETY: executable buffers of this queue's family; registered timelines are live; the point is fresh.
        unsafe { self.sub.submit(cbs, waits, point) }?;
        self.tl.next_value();
        self.last = point;
        Ok(point)
    }

    fn retire(&mut self, cb: vk::CommandBuffer, point: Point) {
        self.pending.push_back((point.value, cb));
    }

    fn recycle(&mut self, done: u64) {
        let n = self.pending.iter().take_while(|&&(v, _)| v <= done).count();
        self.spare.extend(self.pending.drain(..n).map(|(_, cb)| cb));
    }
}

/// The submission owner's state (spec 19 D5).
pub struct Owner {
    /// Guest queues by creation order (index = `QueueId`).
    pub queues: Vec<GuestQ>,
    binder: SparseBinder,
    slab: Slab,
    table: PageTable,
    pool: PagePool,
    remap: Remap,
    bind_tl: Timeline,
    ring: Ring,
    ring_mem: BoundBuffer,
    writers: SlotWriters,
    families: FamilyMap,
    merge: MergeOut,
    /// Shader-visible slot tables (`retire_completed` at every poll).
    pub tables: Vec<Arc<GuestSlotTable>>,
    done: Completed,
    seq: u64,
    inflight: VecDeque<(u64, Point)>,
    graves: Vec<(RetireAt, Grave)>,
    img_users: Vec<RetireAt>,
    free_ids: Vec<u32>,
    swapchain: Option<Swapchain>,
    first_page: u32,
    up: RecordList,
    /// The command buffers of one submission's lists in order, those of them the owner began, and which take the
    /// alias barrier.
    segs: Vec<vk::CommandBuffer>,
    owned: Vec<vk::CommandBuffer>,
    before: Vec<u32>,
    barriers: Vec<u32>,
    /// What the deferred lists cost the submission path (spec 21 R6): nanoseconds of replay and of encoding per
    /// submission with lists (the first `ENCODE_SAMPLES`), and over all of them the sums, the submissions, the
    /// rendering instances merged and the command buffers begun.
    times: [Vec<u32>; 2],
    encode: [u64; 5],
    /// Latest acquire per queue, used to seed waits on new or reused queues of its family.
    acquires: RetireAt,
    /// A Vulkan failure left state that cannot be undone ([`Stats::fatal`]): all GPU work is refused.
    broken: bool,
}

// SAFETY: every raw pointer reachable from the owner (graves, tables) is only touched under the owner mutex.
unsafe impl Send for Owner {}

/// The host-coherent memory type of the staging ring.
fn host_memory_type(dev: &Device) -> (Option<u32>, Option<u32>) {
    let hvc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let none = vk::MemoryPropertyFlags::empty();
    let local = biscuit_gpu::caps::pick(&dev.memory, u32::MAX, &[(hvc | vk::MemoryPropertyFlags::DEVICE_LOCAL, none)]);
    let fallback = biscuit_gpu::caps::pick(&dev.memory, u32::MAX, &[(hvc | vk::MemoryPropertyFlags::HOST_CACHED, none), (hvc, none)]);
    (local, fallback)
}

impl Owner {
    /// The owner over `window` (the sparse buffer of `xmem`'s guest window).
    pub fn new(dev: &Device, window: &SparseWindow, xmem: &Xmem, cfg: &Config) -> biscuit_gpu::Result<Self> {
        let invalid = biscuit_gpu::Error::Invalid;
        let first = GuestPage::containing(xmem.base()).ok_or(invalid("the guest window is above 2^40"))?;
        let end = u32::try_from((xmem.base() + xmem.bytes()) >> PAGE_SHIFT).map_err(|_| invalid("window end"))?;
        let ring = Ring::new(RING_BYTES).ok_or(invalid("ring size"))?;
        let (local_ty, host_ty) = host_memory_type(dev);
        let host_ty = host_ty.ok_or(invalid("no host-coherent memory"))?;
        let slab = Slab::new(dev)?;
        let mut pool = PagePool::new();
        if pool.add_slab(slab.pages()).is_err() {
            // SAFETY: the slab has never been bound.
            unsafe { slab.destroy(dev) };
            return Err(invalid("page pool"));
        }
        let bind_tl = match Timeline::new(dev) {
            Ok(timeline) => timeline,
            Err(err) => {
                // SAFETY: the slab has never been bound.
                unsafe { slab.destroy(dev) };
                return Err(err);
            }
        };
        let mut binder = SparseBinder::new(dev, window, first);
        if dev.separate_bind_queue {
            binder.set_queue(dev.bind_queue);
        }
        binder.set_slab(0, slab.memory, slab.bytes);
        binder.set_bind_timeline(BIND_Q, bind_tl.semaphore());
        // Upload copies run on whichever guest queue executes: `CONCURRENT` over the guest families.
        let (families, n) = dev.guest_families();
        let alloc_ring = |ty| BoundBuffer::concurrent(dev, RING_BYTES, ty, &families[..n]);
        let ring_alloc = match local_ty.filter(|&ty| ty != host_ty) {
            Some(ty) => alloc_ring(ty).or_else(|_| alloc_ring(host_ty)),
            None => alloc_ring(host_ty),
        };
        let ring_mem = match ring_alloc {
            Ok(buffer) => buffer,
            Err(err) => {
                // SAFETY: no GPU work has been submitted.
                unsafe {
                    bind_tl.destroy(dev);
                    slab.destroy(dev);
                }
                return Err(err);
            }
        };
        let swapchain = match cfg.present.map(|extent| Swapchain::new(dev, extent)).transpose() {
            Ok(swapchain) => swapchain,
            Err(err) => {
                // SAFETY: no GPU work has been submitted.
                unsafe {
                    ring_mem.destroy(dev);
                    bind_tl.destroy(dev);
                    slab.destroy(dev);
                }
                return Err(err);
            }
        };
        Ok(Self {
            queues: Vec::with_capacity(MAX_QUEUES),
            binder,
            slab,
            table: PageTable::new(),
            pool,
            remap: Remap::new(BIND_Q),
            bind_tl,
            ring,
            ring_mem,
            writers: SlotWriters::new(),
            families: FamilyMap::new(end, cfg.max_images),
            merge: MergeOut::new(),
            tables: Vec::new(),
            done: Completed::default(),
            seq: 0,
            inflight: VecDeque::new(),
            graves: Vec::new(),
            img_users: vec![RetireAt::NOW; cfg.max_images as usize],
            free_ids: (0..cfg.max_images).rev().collect(),
            swapchain,
            first_page: first.number(),
            up: RecordList::new(),
            segs: Vec::new(),
            owned: Vec::new(),
            before: Vec::new(),
            barriers: Vec::new(),
            times: [Vec::with_capacity(ENCODE_SAMPLES), Vec::with_capacity(ENCODE_SAMPLES)],
            encode: [0; 5],
            acquires: RetireAt::NOW,
            broken: false,
        })
    }

    /// Free pages of the window's page pool: what `Xmem` admits binds against (spec 19 X8).
    pub fn pool_free(&self) -> u64 {
        self.pool.free_pages() as u64
    }

    /// A free image id.
    pub fn take_image_id(&mut self) -> Option<u32> {
        self.free_ids.pop()
    }

    /// Returns image `id` (its next use is a first use).
    pub fn free_image_id(&mut self, id: u32) {
        self.families.forget_image(id);
        if let Some(u) = self.img_users.get_mut(id as usize) {
            *u = RetireAt::NOW;
        }
        self.free_ids.push(id);
    }

    /// Adds a guest queue of `kind`; returns its index. `E_OUTOFMEMORY` past [`MAX_GUEST_QUEUES`].
    /// A released slot of the same type is reused (its timeline keeps counting, so fence points stay ordered); a
    /// released slot of another type is not, since its submitter and family differ (refusal seam).
    pub fn add_queue(&mut self, rt: &Runtime, kind: GuestQueue) -> Result<usize, Hresult> {
        if let Some(i) = self.queues.iter().position(|q| q.released && q.kind == kind) {
            let waits = self.acquire_waits(self.queues[i].family, self.queues[i].sub.queue());
            let q = &mut self.queues[i];
            q.released = false;
            q.waits = waits;
            return Ok(i);
        }
        let n = self.queues.iter().filter(|q| q.id.index() < MAX_GUEST_QUEUES).count();
        if n == MAX_GUEST_QUEUES {
            return Err(E_OUTOFMEMORY);
        }
        self.new_queue(rt, kind, QueueId::new(n as u8).ok_or(E_OUTOFMEMORY)?)
    }

    /// Creates the host side of a queue of `kind` signalling `id` and appends it; returns its index.
    fn new_queue(&mut self, rt: &Runtime, kind: GuestQueue, id: QueueId) -> Result<usize, Hresult> {
        let (mut sub, tl) = rt.dev.guest_submitter(kind, id).map_err(|_| E_OUTOFMEMORY)?;
        let family = sub.family();
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create info; destroyed by `destroy`.
        let Ok(pool) = (unsafe { rt.dev.device.create_command_pool(&info, None) }) else {
            // SAFETY: never submitted.
            unsafe { tl.destroy(&rt.dev) };
            return Err(E_OUTOFMEMORY);
        };
        let sem = tl.semaphore();
        for q in &mut self.queues {
            q.sub.set_timeline(id, sem);
            sub.set_timeline(q.id, q.tl.semaphore());
        }
        sub.set_timeline(BIND_Q, self.bind_tl.semaphore());
        self.binder.set_timeline(id, sem);
        rt.timelines[id.index()].store(sem.as_raw(), Ordering::Release);
        self.swapchain.iter_mut().for_each(|sc| sc.set_timeline(id, sem));
        let waits = self.acquire_waits(family, sub.queue());
        let i = self.queues.len();
        self.queues.push(GuestQ {
            kind,
            id,
            sub,
            tl,
            family,
            last: Point { queue: id, value: 0 },
            pool,
            spare: Vec::new(),
            pending: VecDeque::new(),
            frame: 0,
            waits,
            released: false,
        });
        Ok(i)
    }

    /// Step 1: completed points, reclaims, slot-table retirement, command buffer recycling, the graveyard.
    pub fn poll(&mut self, rt: &Runtime) {
        let mut done = Completed::default();
        for q in &self.queues {
            if let Ok(v) = rt.watch.observe(q.tl.completed(&rt.dev)) {
                done.observe(q.id, v);
                rt.seen[q.id.index()].fetch_max(v, Ordering::Release);
            }
        }
        if let Ok(v) = rt.watch.observe(self.bind_tl.completed(&rt.dev)) {
            done.observe(BIND_Q, v);
        }
        self.done = done;
        let writers = &mut self.writers;
        self.pool.reclaim_with(&done, |s| writers.forget_slot(s));
        // Only pages really back on the free list are admitted against again (X8); a reclaim only raises the count.
        rt.xmem.set_pool_free(self.pool_free());
        self.writers.prune(&done);
        self.remap.prune(&done);
        self.ring.retire(&done);
        while self.inflight.front().is_some_and(|&(_, p)| done.get(p.queue) >= p.value) {
            self.inflight.pop_front();
        }
        let done_seq = self.inflight.front().map_or(self.seq, |f| f.0 - 1);
        for t in &self.tables {
            t.retire_completed(done_seq);
        }
        for q in &mut self.queues {
            q.recycle(done.get(q.id));
        }
        if let Some(s) = &mut self.swapchain {
            s.collect(&done);
        }
        self.sweep(rt);
    }

    fn sweep(&mut self, rt: &Runtime) {
        let all = self.queues.iter().fold(RetireAt::NOW, |r, q| r.after(q.last));
        let fresh = std::mem::take(&mut *lock(&rt.morgue));
        self.graves.extend(fresh.into_iter().map(|g| (all, g)));
        let mut i = 0;
        while i < self.graves.len() {
            if self.graves[i].0.is_retired(&self.done) {
                let (_, g) = self.graves.swap_remove(i);
                self.free(rt, g);
            } else {
                i += 1;
            }
        }
    }

    /// Frees one grave whose submissions all retired.
    fn free(&mut self, rt: &Runtime, g: Grave) {
        match g {
            Grave::Heap(obj) => {
                let h = obj.body;
                if let Some(t) = &h.slots {
                    self.tables.retain(|x| !Arc::ptr_eq(x, t));
                }
                h.free_partition();
            }
            Grave::Resource(obj) => {
                if let ResKind::Texture(t) = obj.body.kind {
                    // SAFETY: every submission that used the image retired (graveyard contract).
                    unsafe { t.image.destroy(&rt.dev) };
                    self.free_image_id(t.id);
                }
            }
            Grave::Place(p) => drop(p),
            Grave::Allocator(a) => drop(a),
            Grave::List(l) => drop(l),
            Grave::Queue(q) => {
                if let Some(g) = self.queues.get_mut(q.body.index) {
                    g.released = true;
                }
            }
        }
    }

    /// Frees every grave regardless of the GPU (uninstall, after the device went idle).
    pub fn drain(&mut self, rt: &Runtime) {
        loop {
            let fresh = std::mem::take(&mut *lock(&rt.morgue));
            if fresh.is_empty() && self.graves.is_empty() {
                break;
            }
            let old = std::mem::take(&mut self.graves);
            for g in old.into_iter().map(|(_, g)| g).chain(fresh) {
                self.free(rt, g);
            }
        }
    }

    /// One bind batch through `stage -> seal -> enqueue -> publish`, folding alias changes into the recorders' view
    /// (F3). `Deferred` changed nothing and waits for a later boundary (pages in flight, pool exhausted, bind refused);
    /// `Fatal` reached the GPU but could not become the table's truth.
    fn apply(&mut self, rt: &Runtime, ops: &[RemapOp]) -> Applied {
        for op in ops {
            if let Target::AliasOf(src) = op.to {
                self.writers.refresh(&mut self.table, src);
            }
        }
        let tx = match self.remap.stage(ops, &mut self.pool, &self.table) {
            Ok(tx) => tx,
            Err(RemapError::NoChange) => return Applied::Done,
            Err(_) => return Applied::Deferred,
        };
        let abort = |o: &mut Self| if o.remap.abort(tx, &mut o.pool, &mut o.table).is_ok() { Applied::Deferred } else { Applied::Fatal };
        if self.remap.seal(tx, &mut self.table).is_err() {
            return abort(self);
        }
        let signal = Point { queue: BIND_Q, value: self.bind_tl.peek_next() };
        if self.remap.enqueue(tx, &mut self.binder, signal).is_err() {
            return abort(self);
        }
        self.bind_tl.next_value();
        if self.remap.publish(tx, &mut self.table, &mut self.pool).is_err() {
            return Applied::Fatal;
        }
        for op in ops {
            match op.to {
                Target::AliasOf(src) => {
                    rt.aliases.set(op.page);
                    rt.aliases.set(src);
                }
                _ if rt.aliases.get(op.page) => rt.aliases.refresh(op.page, &self.table, &self.pool, &self.writers),
                _ => {}
            }
        }
        Applied::Done
    }

    /// Applies the boundary's queued binds in order; `Some(true)` when one stayed queued (with every later one), `None`
    /// when one failed fatally.
    fn apply_binds(&mut self, rt: &Runtime, b: &mut Boundary<'_>) -> Option<bool> {
        for i in 0..b.binds().len() {
            let applied = self.apply(rt, &b.binds()[i]);
            // The pages the batch took, reported while the boundary still holds the engine mutex (X8).
            rt.xmem.set_pool_free(self.pool_free());
            match applied {
                Applied::Done => b.ack_binds(1),
                Applied::Deferred => return Some(true),
                Applied::Fatal => {
                    // Enqueued on the GPU but not published: never re-enqueue it.
                    b.ack_binds(1);
                    self.fail(rt);
                    return None;
                }
            }
        }
        Some(false)
    }

    /// `ExecuteCommandLists` on queue `qi` (spec 19 C6, D5). Every list either runs whole or is refused whole, and
    /// every refusal is counted. A list is refused when it is not closed cleanly, holds a refused call, is of another
    /// type, appears twice in the call, still runs from an earlier execution, or names buffers its allocator's
    /// `Reset` recycled.
    pub fn execute(&mut self, rt: &Runtime, qi: usize, lists: &[&List]) {
        let _submit = Section::enter(Section::SUBMIT, &rt.stats);
        self.poll(rt);
        let mut pinned: Vec<&Allocator> = Vec::with_capacity(lists.len());
        let mut cand: Vec<&List> = Vec::with_capacity(lists.len());
        if let Some(q) = self.queues.get(qi).filter(|_| !self.broken) {
            for (i, &l) in lists.iter().enumerate() {
                if lists[..i].iter().any(|&p| std::ptr::eq(p, l)) {
                    continue;
                }
                // SAFETY: owner lock held; every claim is ended below.
                let Some(f) = (unsafe { l.claim() }) else { continue };
                let last = l.last_exec();
                let ok = f.error == S_OK && l.kind == q.kind && last.value <= self.done.get(last.queue);
                // A direct list names command buffers of its allocator: pinned against that allocator's `Reset`. A
                // deferred list names nothing of it (the owner never reads its allocator).
                let pin = (ok && f.direct).then(|| f.allocator().filter(|a| a.pin(f.generation))).flatten();
                if !ok || (f.direct && pin.is_none()) {
                    l.unclaim();
                    continue;
                }
                pinned.extend(pin);
                cand.push(l);
            }
        }
        let executed = if cand.is_empty() { 0 } else { self.submit_lists(rt, qi, &cand) };
        for a in pinned {
            a.unpin();
        }
        for l in cand {
            l.unclaim();
        }
        for _ in executed..lists.len() {
            Stats::bump(&rt.stats.lists_refused);
        }
    }

    /// Steps 2 to 6 of D5 for the candidate lists; returns how many were submitted. Every command buffer is recorded
    /// and ended before the first release half is submitted, so a refusal before that leaves no trace on the GPU.
    fn submit_lists(&mut self, rt: &Runtime, qi: usize, lists: &[&List]) -> usize {
        let (qid, family) = (self.queues[qi].id, self.queues[qi].family);
        // Step 2: binds in order. One that cannot apply stays queued with every later one, and the lists that touch
        // `W` wait for a later boundary (refused): they would read the old mapping.
        let mut b = rt.xmem.boundary(MAX_RUN);
        let Some(mut blocked) = self.apply_binds(rt, &mut b) else { return 0 };
        // Published uploads: ring space, bytes and the synthetic list of write uses, before any merge. An upload
        // that does not fit stays published for a later boundary and blocks `W` lists like a deferred bind. Behind a
        // deferred bind none is copied: it could land in a slot that bind is about to replace.
        self.up.clear();
        let mut regions: Vec<vk::BufferCopy> = Vec::with_capacity(b.uploads().len());
        for u in b.uploads().iter().filter(|_| !blocked) {
            let len = u64::from(u.pages) * PAGE_SIZE;
            let Ok(span) = self.ring.reserve(len, 256) else { break };
            // SAFETY: `u.src` is readable for `len` bytes while the boundary lives.
            let bytes = unsafe { std::slice::from_raw_parts(u.src, len as usize) };
            let va = u64::from(u.page.number()) << PAGE_SHIFT;
            // SAFETY: the span lies in the mapped ring; earlier GPU reads of it retired (ring contract).
            if unsafe { self.ring_mem.write(span.offset, bytes) }.is_err() || self.up.record(&[Use::write(va, len)], &rt.aliases).is_err() {
                break;
            }
            rt.stats.staged_bytes.fetch_add(len, Ordering::Relaxed);
            let dst = (u64::from(u.page.number()) - u64::from(self.first_page)) * PAGE_SIZE;
            regions.push(vk::BufferCopy::default().src_offset(span.offset).dst_offset(dst).size(len));
        }
        blocked |= regions.len() < b.uploads().len();
        // The recordings. A deferred list is replayed here (spec 21 R6): after this boundary's binds, so its alias
        // tags and placements are the ones this submission runs with. A refused call refuses its list (C6).
        let from = std::time::Instant::now();
        // SAFETY: every list is claimed by `execute` until this returns, and each appears once.
        let cand: Vec<(&List, &Rec)> = lists.iter().map(|&l| (l, unsafe { l.recording() })).collect();
        let replay_ns = from.elapsed().as_nanos() as u64;
        let touches_w = |r: &Rec| r.rl.runs() > 0;
        // Step 3: merge, refusing lists whose barrier lands inside a segment (D3) and merging again without them.
        // `stale` stamps descriptor slots with `seq` (I9), so the attempt consumes it whatever happens next: a stamp
        // of an attempt that never reached the GPU retires with the in-flight prefix (`poll`'s `done_seq`) instead of
        // pinning its slots until some later accepted submission happens to reuse the number.
        let seq = self.seq + 1;
        self.seq = seq;
        let mut keep: Vec<usize> = (0..cand.len()).filter(|&i| cand[i].1.error == S_OK && !(blocked && touches_w(cand[i].1))).collect();
        let batch = loop {
            let mut rls: Vec<&RecordList> = Vec::with_capacity(keep.len() + 1);
            rls.push(&self.up);
            rls.extend(keep.iter().map(|&i| &cand[i].1.rl));
            let stale = |li: u32, _: &RecordList| li > 0 && keep.get(li as usize - 1).is_some_and(|&i| stale(cand[i].1, seq));
            let batch = self.writers.merge_recorded(qid, family as u8, &rls, &self.table, &self.remap, &rt.aliases, &self.families, stale, &mut self.merge);
            let merge = &self.merge;
            if merge.refused(0) && !regions.is_empty() {
                // The uploads cannot run now: they stay published, and the `W` lists go with them.
                drop(batch);
                regions.clear();
                self.up.clear();
                keep.retain(|&i| !touches_w(cand[i].1));
                continue;
            }
            self.barriers.clear();
            let mut drop_list = None;
            let mut base = vec![0u32; keep.len() + 1];
            for (k, &i) in keep.iter().enumerate() {
                base[k + 1] = base[k] + if merge.refused(k as u32 + 1) { 0 } else { cand[i].1.heads.len() as u32 };
            }
            for s in &merge.syncs {
                if s.list == 0 || merge.refused(s.list) || s.result != Ok(DrawSync { barrier: true }) {
                    continue;
                }
                let k = s.list as usize - 1;
                match cand[keep[k]].1.heads.iter().position(|&h| h == s.command) {
                    Some(seg) => self.barriers.push(base[k] + seg as u32),
                    None => {
                        drop_list = Some(k);
                        break;
                    }
                }
            }
            match drop_list {
                Some(k) => {
                    drop(batch);
                    keep.remove(k);
                }
                None => break batch,
            }
        };
        self.barriers.sort_unstable();
        self.barriers.dedup();
        let merge = &self.merge;
        let accepted: Vec<(&List, &Rec)> = keep.iter().enumerate().filter(|&(k, _)| !merge.refused(k as u32 + 1)).map(|(_, &i)| cand[i]).collect();
        if accepted.is_empty() && regions.is_empty() {
            abandon_ring(&mut self.ring, &self.done);
            return 0;
        }
        let mut waits = batch.wait(&self.remap);
        // Images: first use initializes the layout; another family's image needs a transfer. `H` writes (READBACK
        // destinations): the placement's last writes on any queue.
        let mut imgs: Vec<&Texture> = Vec::new();
        let mut host_writes: Vec<&Place> = Vec::new();
        let mut readbacks = 0;
        for (_, r) in &accepted {
            let mut reads_back = false;
            for e in &r.ext {
                // SAFETY: resources a list touches are kept alive by the guest until the list completes (PC rule).
                let Some(res) = (unsafe { e.res.as_ref() }) else { continue };
                if let Some(t) = res.texture() {
                    if !imgs.iter().any(|x| x.id == t.id) {
                        imgs.push(t);
                    }
                } else if let Some(p) = res.place.as_deref().filter(|p| e.write && p.host.is_some()) {
                    reads_back = true;
                    if !host_writes.iter().any(|x| std::ptr::eq(*x, p)) {
                        waits = waits.merge(p.written());
                        host_writes.push(p);
                    }
                }
            }
            readbacks += usize::from(reads_back);
        }
        // A transfer that cannot be expressed refuses the batch (fail closed): running without it would use another
        // family's range. `xf_pages` and `xf_imgs` name exactly what the acquire halves move.
        let mut xf: Vec<(u8, Qfot, RetireAt)> = Vec::new();
        let mut xf_pages: Vec<PageSpan> = Vec::new();
        for t in &merge.transfers {
            let Some((x, span)) = page_qfot(rt, self.first_page, t) else {
                abandon_ring(&mut self.ring, &self.done);
                return 0;
            };
            xf.push(x);
            xf_pages.push(span);
        }
        let mut xf_imgs: Vec<u32> = Vec::new();
        for t in &imgs {
            let users = self.img_users.get(t.id as usize).copied().unwrap_or(RetireAt::NOW);
            waits = waits.merge(users);
            if t.initialized.load(Ordering::Acquire) {
                if let Ok(Some(tr)) = self.families.image_transfer(t.id, family as u8, users) {
                    let Ok(qf) = Qfot::new(image_range(t), u32::from(tr.from), family) else {
                        abandon_ring(&mut self.ring, &self.done);
                        return 0;
                    };
                    xf.push((tr.from, qf, users));
                    xf_imgs.push(t.id);
                }
            }
        }
        // Preflight: release halves, then `pre` (acquire halves, first-use layouts, the alias barrier, the uploads).
        let d = &rt.dev.device;
        let Some(rel) = record_releases(&mut self.queues, rt, &xf) else {
            abandon_ring(&mut self.ring, &self.done);
            return 0;
        };
        let q = &mut self.queues[qi];
        let pre = q.cb(d);
        if let Some(pre) = pre {
            // SAFETY: `pre` is recording, outside rendering, for a queue of the destination family; every region lies
            // in the ring buffer and the sparse window.
            unsafe {
                for (_, qf, _) in &xf {
                    qf.acquire(&rt.dev, pre, DST);
                }
                for t in imgs.iter().filter(|t| !t.initialized.load(Ordering::Acquire)) {
                    init_image(d, pre, t);
                }
                biscuit_gpu::alias_barrier(d, pre);
                if !regions.is_empty() {
                    d.cmd_copy_buffer(pre, self.ring_mem.buffer, rt.window.buffer, &regions);
                    biscuit_gpu::alias_barrier(d, pre);
                }
            }
        }
        // The lists (spec 21 R6): the deferred ones are encoded here from their host ops, after `pre`'s own commands in
        // `pre` itself or, when a segment takes the alias barrier, in buffers of their own (`pre`, lists, barrier,
        // lists: the order `submit_segments` builds); a direct list's buffers go in as they are. Timed: this is the
        // driver cost a deferred list's recording does not pay.
        let from = std::time::Instant::now();
        self.segs.clear();
        self.before.clear();
        let streams = accepted.iter().map(|(_, r)| if r.cbs.is_empty() { Stream::Deferred(&r.ops) } else { Stream::Encoded(&r.cbs) });
        let fold = pre.filter(|_| self.barriers.is_empty()).unwrap_or_default();
        let out = (&mut self.segs, &mut self.owned, &mut self.before);
        let merged = pre.and_then(|_| crate::list::ops::encode(rt, fold, streams, &self.barriers, || q.cb(d), out));
        // SAFETY: `pre` was begun by `cb` and the encoder left it outside rendering.
        let ended = pre.filter(|&pre| merged.is_some() && unsafe { d.end_command_buffer(pre) }.is_ok());
        let (Some(pre), Some(merged)) = (ended, merged) else {
            q.spare.extend(pre);
            q.spare.append(&mut self.owned);
            give_back(&mut self.queues, &rel);
            abandon_ring(&mut self.ring, &self.done);
            return 0;
        };
        if !accepted.is_empty() {
            let ns = [replay_ns, from.elapsed().as_nanos() as u64];
            for (samples, ns) in self.times.iter_mut().zip(ns) {
                if samples.len() < ENCODE_SAMPLES {
                    samples.push(ns.min(u64::from(u32::MAX)) as u32);
                }
            }
            for (total, n) in self.encode.iter_mut().zip([ns[0], ns[1], 1, merged, self.owned.len() as u64]) {
                *total += n;
            }
        }
        // Step 4: release halves. A failure after the first leaves ownership split between families: fatal.
        let released = match submit_releases(&mut self.queues, &rel, &rt.watch) {
            Ok(r) => r,
            Err((sent, _)) => {
                self.queues[qi].spare.push(pre);
                self.queues[qi].spare.append(&mut self.owned);
                if sent > 0 {
                    self.fail(rt);
                }
                abandon_ring(&mut self.ring, &self.done);
                return 0;
            }
        };
        // Step 5.
        let q = &mut self.queues[qi];
        let point = Point { queue: qid, value: q.tl.peek_next() };
        let all = waits.merge(released).merge(q.waits);
        // SAFETY: every buffer ended outside rendering, allocated for this queue's family; timelines are registered.
        if rt.watch.observe(unsafe { q.sub.submit_segments(&[pre], &self.segs, &self.before, &all, &[], point) }).is_err() {
            q.spare.push(pre);
            q.spare.append(&mut self.owned);
            drop(batch);
            abandon_ring(&mut self.ring, &self.done);
            if !xf.is_empty() {
                self.roll_forward(rt, qi, &xf, &xf_pages, &xf_imgs, released);
            }
            return 0;
        }
        // Step 6.
        q.tl.next_value();
        q.last = point;
        q.waits = RetireAt::NOW;
        q.retire(pre, point);
        for cb in self.owned.drain(..) {
            q.retire(cb, point);
        }
        self.ring.close(RetireAt::NOW.after(point));
        batch.finish(point, &mut self.table);
        for p in &host_writes {
            p.wrote_at(point);
        }
        self.families.commit(&self.merge);
        if !xf_pages.is_empty() {
            self.order_after_acquire(family, point);
        }
        for t in &imgs {
            let _ = self.families.claim_image(t.id, family as u8);
            t.initialized.store(true, Ordering::Release);
            if let Some(u) = self.img_users.get_mut(t.id as usize) {
                *u = u.after(point);
            }
        }
        b.ack_uploads(regions.len());
        for (l, r) in &accepted {
            // Only a direct list ran buffers of its allocator.
            if let Some(a) = r.allocator().filter(|_| !r.cbs.is_empty()) {
                a.last[qid.index()].fetch_max(point.value, Ordering::AcqRel);
            }
            l.executed(point);
            Stats::bump(&rt.stats.lists_executed);
        }
        for _ in 0..readbacks {
            Stats::bump(&rt.stats.readback_lists);
        }
        self.inflight.push_back((seq, point));
        Stats::bump(&rt.stats.submits);
        accepted.len()
    }

    /// After a failed submission whose release halves are queued: submits the matching acquire halves alone on queue
    /// `qi` after `released` and records the new ownership, so no release stays unmatched or is issued twice. Only the
    /// acquired `pages` and `imgs` change owner (the failed batch's first-use ranges stay unowned), and the acquire
    /// point orders every later submit touching them (see [`Owner::order_after_acquire`]). Fatal when it fails too.
    fn roll_forward(&mut self, rt: &Runtime, qi: usize, xf: &[(u8, Qfot, RetireAt)], pages: &[PageSpan], imgs: &[u32], released: RetireAt) {
        let d = &rt.dev.device;
        let q = &mut self.queues[qi];
        let family = q.family;
        let point = q.cb(d).and_then(|cb| {
            // SAFETY: recording for a queue of the destination family; the releases were submitted and are waited.
            unsafe {
                for (_, qf, _) in xf {
                    qf.acquire(&rt.dev, cb, DST);
                }
            }
            // SAFETY: begun by `cb`.
            let p = if unsafe { d.end_command_buffer(cb) }.is_ok() { rt.watch.observe(q.submit(&[cb], &released)).ok() } else { None };
            match p {
                Some(p) => q.retire(cb, p),
                None => q.spare.push(cb),
            }
            p
        });
        let Some(point) = point else { return self.fail(rt) };
        for &span in pages {
            let _ = self.families.claim_pages(span, family as u8);
            // The page users order a rebind and the next release of these pages (`FamilyMap::transfers`) after it.
            for p in span.pages() {
                if let Some(r) = self.table.get_mut(p) {
                    r.used_at(point);
                }
            }
        }
        for &id in imgs {
            let _ = self.families.claim_image(id, family as u8);
            if let Some(u) = self.img_users.get_mut(id as usize) {
                *u = u.after(point);
            }
        }
        self.order_after_acquire(family, point);
        Stats::bump(&rt.stats.submits);
    }

    /// Distinct host queues in the destination family wait before any later use can observe the ownership acquire.
    /// The submission tracker can otherwise treat a read after a read on another queue as independent.
    fn order_after_acquire(&mut self, family: u32, point: Point) {
        let Some(source) = self.queues.iter().find(|q| q.id == point.queue).map(|q| q.sub.queue()) else { return };
        for o in self.queues.iter_mut().filter(|o| o.family == family && o.sub.queue() != source) {
            o.waits = o.waits.after(point);
        }
        self.acquires = self.acquires.after(point);
    }

    fn acquire_waits(&self, family: u32, queue: vk::Queue) -> RetireAt {
        self.queues.iter().filter(|q| q.family == family && q.sub.queue() != queue).fold(RetireAt::NOW, |waits, q| {
            waits.after(Point { queue: q.id, value: self.acquires.value(q.id) })
        })
    }

    /// Marks the runtime unusable after a Vulkan failure it cannot undo: every later list, signal and present is
    /// refused, and nothing is resubmitted.
    fn fail(&mut self, rt: &Runtime) {
        self.broken = true;
        Stats::bump(&rt.stats.fatal);
        // If this was device loss, one timeline query latches it now for fences and storage (spec 21 T1).
        let _ = rt.timeline_values();
    }

    /// Submits the queue's pending waits with no work so a later signal is ordered after them (`Signal` after `Wait`).
    pub fn flush_waits(&mut self, rt: &Runtime, qi: usize) -> Result<Point, Hresult> {
        if self.broken || rt.watch.lost() {
            return Err(E_FAIL);
        }
        let q = self.queues.get_mut(qi).ok_or(E_INVALIDARG)?;
        if q.waits == RetireAt::NOW {
            return Ok(q.last);
        }
        let w = q.waits;
        let p = rt.watch.observe(q.submit(&[], &w)).map_err(|_| E_FAIL)?;
        q.waits = RetireAt::NOW;
        Ok(p)
    }

    /// The blit and present of an acquired `frame` (`Present` step 2, owner locked). Every path gives the frame back
    /// to the swapchain: presented, or retired by [`Owner::retire_frame`].
    fn blit_present(&mut self, rt: &Runtime, qi: usize, t: &Texture, src: vk::Extent2D, sc: &mut Swapchain, frame: Frame) -> Hresult {
        let src = vk::Extent2D { width: src.width.min(t.extent.width), height: src.height.min(t.extent.height) };
        let family = self.queues[qi].family;
        let users = self.img_users.get(t.id as usize).copied().unwrap_or(RetireAt::NOW);
        let mut xf = Vec::new();
        if let Ok(Some(tr)) = self.families.image_transfer(t.id, family as u8, users) {
            if let Ok(qf) = Qfot::new(image_range(t), u32::from(tr.from), family) {
                xf.push((tr.from, qf, users));
            }
        }
        let d = &rt.dev.device;
        let QfotRange::Image { range, .. } = image_range(t) else { return self.retire_frame(rt, qi, sc, frame, None) };
        let Some(rel) = record_releases(&mut self.queues, rt, &xf) else { return self.retire_frame(rt, qi, sc, frame, None) };
        let q = &mut self.queues[qi];
        let barrier = |old, new, s: (S2, A2), dst: (S2, A2)| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(s.0)
                .src_access_mask(s.1)
                .dst_stage_mask(dst.0)
                .dst_access_mask(dst.1)
                .old_layout(old)
                .new_layout(new)
                .image(t.image.image)
                .subresource_range(range)
        };
        let to_src = [barrier(vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, SRC, (S2::BLIT, A2::TRANSFER_READ))];
        let back = [barrier(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL, (S2::BLIT, A2::NONE), DST)];
        let cb = q.cb(d).filter(|&cb| {
            // SAFETY: recording on the presenting queue's family; the image is live, in `GENERAL`, owned by this
            // family once the acquire halves ran; the swapchain image was just acquired.
            unsafe {
                for (_, qf, _) in &xf {
                    qf.acquire(&rt.dev, cb, DST);
                }
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_src));
                frame.record_blit(d, cb, t.image.image, src);
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&back));
                d.end_command_buffer(cb).is_ok() || {
                    q.spare.push(cb);
                    false
                }
            }
        });
        let Some(cb) = cb else {
            give_back(&mut self.queues, &rel);
            return self.retire_frame(rt, qi, sc, frame, None);
        };
        let released = match submit_releases(&mut self.queues, &rel, &rt.watch) {
            Ok(r) => r,
            Err((sent, _)) => {
                self.queues[qi].spare.push(cb);
                if sent > 0 {
                    self.fail(rt);
                }
                return self.retire_frame(rt, qi, sc, frame, None);
            }
        };
        let q = &mut self.queues[qi];
        let point = Point { queue: q.id, value: q.tl.peek_next() };
        let waits = users.merge(released).merge(q.waits);
        // SAFETY: the frame was acquired and not submitted; the DIRECT submitter is on the presenting main queue.
        if rt.watch.observe(unsafe { q.sub.submit_frame(&[cb], &waits, &[], point, frame.sync(S2::BLIT)) }).is_err() {
            q.spare.push(cb);
            let carry = (!xf.is_empty()).then_some((xf.as_slice(), t.id, released));
            return self.retire_frame(rt, qi, sc, frame, carry);
        }
        q.tl.next_value();
        q.last = point;
        q.waits = RetireAt::NOW;
        q.retire(cb, point);
        sc.submitted(&frame, point);
        let _ = self.families.claim_image(t.id, family as u8);
        if let Some(u) = self.img_users.get_mut(t.id as usize) {
            *u = u.after(point);
        }
        Stats::bump(&rt.stats.submits);
        match rt.watch.observe(sc.present(&mut q.sub, frame)) {
            Ok(true) => {
                Stats::bump(&rt.stats.presents);
                S_OK
            }
            // Suboptimal or out of date: maybe not shown; counted as dropped (recreated at the next acquire).
            Ok(false) => {
                Stats::bump(&rt.stats.presents_dropped);
                S_OK
            }
            Err(_) => {
                Stats::bump(&rt.stats.presents_dropped);
                E_FAIL
            }
        }
    }

    /// Gives an acquired `frame` back without its blit: a submit that waits its acquire, moves it to
    /// `PRESENT_SRC_KHR` (and runs `carry`'s acquire halves after their releases: the roll forward), then a present.
    /// When that cannot be submitted the swapchain drops the frame unpresented after an empty batch that waits its
    /// acquire ([`Swapchain::abandon`]) and a carried transfer is fatal. Always counted as a dropped present.
    fn retire_frame(&mut self, rt: &Runtime, qi: usize, sc: &mut Swapchain, frame: Frame, carry: Carry<'_>) -> Hresult {
        Stats::bump(&rt.stats.presents_dropped);
        let d = &rt.dev.device;
        let q = &mut self.queues[qi];
        let family = q.family;
        let after = carry.map_or(RetireAt::NOW, |c| c.2);
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let show = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(S2::BLIT)
            .dst_stage_mask(S2::NONE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .image(frame.image)
            .subresource_range(range)];
        let submitted = if self.broken {
            None
        } else {
            q.cb(d).and_then(|cb| {
                // SAFETY: recording on the presenting queue; the frame was acquired and is waited at `BLIT`.
                unsafe {
                    for (_, qf, _) in carry.map_or(&[][..], |c| c.0) {
                        qf.acquire(&rt.dev, cb, DST);
                    }
                    d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&show));
                }
                let point = Point { queue: q.id, value: q.tl.peek_next() };
                // SAFETY: begun by `cb`; the frame was acquired and not submitted.
                let ok = unsafe { d.end_command_buffer(cb).is_ok() && rt.watch.observe(q.sub.submit_frame(&[cb], &after, &[], point, frame.sync(S2::BLIT))).is_ok() };
                if !ok {
                    q.spare.push(cb);
                    return None;
                }
                q.tl.next_value();
                q.last = point;
                q.retire(cb, point);
                Some(point)
            })
        };
        if let Some(point) = submitted {
            sc.submitted(&frame, point);
            if let Some((_, id, _)) = carry {
                let _ = self.families.claim_image(id, family as u8);
                if let Some(u) = self.img_users.get_mut(id as usize) {
                    *u = u.after(point);
                }
                self.order_after_acquire(family, point);
            }
            Stats::bump(&rt.stats.submits);
        } else if carry.is_some() {
            self.fail(rt);
        }
        let q = &mut self.queues[qi];
        if submitted.is_none() {
            // SAFETY: the DIRECT submitter is on the presenting main queue, signalling `tl`; the frame was not submitted.
            q.last = rt.watch.observe(unsafe { sc.abandon(&mut q.sub, &mut q.tl, frame) }).unwrap_or(q.last);
        } else {
            let _ = rt.watch.observe(sc.present(&mut q.sub, frame));
        }
        E_FAIL
    }

    /// What the deferred lists cost the submission path (spec 21 R6), over the submissions with lists: replay
    /// `[p50, p99, total]` nanoseconds, encode `[p50, p99, total]` nanoseconds, then those submissions, the rendering
    /// instances merged and the command buffers begun beyond `pre`.
    pub fn encode_report(&mut self) -> [u64; 9] {
        let [replay, encode] = &mut self.times;
        let at = |v: &mut Vec<u32>, p: usize| {
            v.sort_unstable();
            v.get((v.len() * p).div_ceil(100).saturating_sub(1)).map_or(0, |&v| u64::from(v))
        };
        let [replay_total, encode_total, n, merged, cbs] = self.encode;
        [at(replay, 50), at(replay, 99), replay_total, at(encode, 50), at(encode, 99), encode_total, n, merged, cbs]
    }

    /// Leaks per class after the GPU idled and the graveyard drained (uninstall).
    pub fn leaks(&self, t: &mut Teardown) {
        t.queues = self.queues.iter().filter(|q| !q.released && q.id.index() < MAX_GUEST_QUEUES).count() as u64;
        t.slot_tables = self.tables.len() as u64;
        t.images = self.img_users.len().saturating_sub(self.free_ids.len()) as u64;
        t.ring_bytes = self.ring.used();
    }

    /// Destroys every host object after the device went idle (uninstall).
    ///
    /// # Safety
    /// The device is idle and nothing of the owner is used again.
    pub unsafe fn destroy(mut self, dev: &Device) {
        // SAFETY: caller contract.
        unsafe {
            // The device's presenting main queue (the DIRECT queue's), whether or not the guest created a DIRECT queue.
            if let Some(sc) = self.swapchain.take() {
                sc.destroy(&mut Submitter::new(dev, BIND_Q));
            }
            for q in self.queues.drain(..) {
                dev.device.destroy_command_pool(q.pool, None);
                drop(q.sub);
                q.tl.destroy(dev);
            }
            self.ring_mem.destroy(dev);
            self.bind_tl.destroy(dev);
            self.slab.destroy(dev);
        }
    }
}

/// A transfer whose release a failed present already submitted: its acquire halves, image id and release points.
type Carry<'a> = Option<(&'a [(u8, Qfot, RetireAt)], u32, RetireAt)>;

/// Release halves recorded for submission: (queue index, ended command buffer, what the release waits for).
type Releases = Vec<(usize, vk::CommandBuffer, RetireAt)>;

/// Records and ends the release half of every transfer on a queue of its source family (nothing is submitted).
/// `None` when a family has no queue or a buffer cannot be recorded; every buffer is given back then.
fn record_releases(queues: &mut [GuestQ], rt: &Runtime, xf: &[(u8, Qfot, RetireAt)]) -> Option<Releases> {
    let mut fams: Vec<u8> = xf.iter().map(|x| x.0).collect();
    fams.sort_unstable();
    fams.dedup();
    let mut out = Vec::with_capacity(fams.len());
    for f in fams {
        let rq = queues.iter().position(|q| q.family == u32::from(f));
        let cb = rq.and_then(|i| queues[i].cb(&rt.dev.device).map(|cb| (i, cb)));
        let Some((i, cb)) = cb else {
            give_back(queues, &out);
            return None;
        };
        let mut after = RetireAt::NOW;
        for (_, qf, a) in xf.iter().filter(|x| x.0 == f) {
            // SAFETY: `cb` is for a queue of the source family, which owns the range.
            unsafe { qf.release(&rt.dev, cb, SRC) };
            after = after.merge(*a);
        }
        out.push((i, cb, after));
        // SAFETY: begun by `cb`.
        if unsafe { rt.dev.device.end_command_buffer(cb) }.is_err() {
            give_back(queues, &out);
            return None;
        }
    }
    Some(out)
}

/// Returns unsubmitted release buffers to their queues.
fn give_back(queues: &mut [GuestQ], rel: &[(usize, vk::CommandBuffer, RetireAt)]) {
    for &(i, cb, _) in rel {
        queues[i].spare.push(cb);
    }
}

/// Submits recorded release halves in order; returns their points, or how many were submitted before one failed
/// and its exact error (the failed one and the rest are given back).
fn submit_releases(queues: &mut [GuestQ], rel: &[(usize, vk::CommandBuffer, RetireAt)], w: &Watch) -> Result<RetireAt, (usize, biscuit_gpu::Error)> {
    let mut waits = RetireAt::NOW;
    for (n, &(i, cb, after)) in rel.iter().enumerate() {
        let all = after.merge(queues[i].waits);
        let p = w.observe(queues[i].submit(&[cb], &all)).map_err(|e| {
            give_back(queues, &rel[n..]);
            (n, e)
        })?;
        queues[i].retire(cb, p);
        waits = waits.after(p);
    }
    Ok(waits)
}

/// Drops the ring spans reserved for a batch that was not submitted (nothing reads them).
fn abandon_ring(ring: &mut Ring, done: &Completed) {
    ring.close(RetireAt::NOW);
    ring.retire(done);
}

/// True when list `rec` reads a descriptor whose guest contents changed since it was recorded; stamps the uses with
/// submission `seq` otherwise (a later overwrite then renames).
fn stale(rec: &Rec, seq: u64) -> bool {
    rec.rl.descs().iter().zip(&rec.desc_heap).any(|(u, &h)| {
        // SAFETY: shader-visible heaps a list binds outlive its executions (PC rule).
        let heap = rec.heaps.get(usize::from(h)).and_then(|p| unsafe { p.as_ref() });
        heap.and_then(|h| h.slots.as_ref()).is_none_or(|t| t.used_at(u.desc, seq).is_err())
    })
}

/// A page-run transfer of the sparse window and its span.
fn page_qfot(rt: &Runtime, first_page: u32, t: &Transfer) -> Option<((u8, Qfot, RetireAt), PageSpan)> {
    let Owned::Pages(span) = t.what else { return None };
    let offset = u64::from(span.first.checked_sub(first_page)?) * PAGE_SIZE;
    let range = QfotRange::Buffer { buffer: rt.window.buffer, offset, size: u64::from(span.count) * PAGE_SIZE };
    Qfot::new(range, u32::from(t.from), u32::from(t.to)).ok().map(|q| ((t.from, q, t.after), span))
}

/// `ID3D12CommandQueue`: an index into the owner's queues (which outlive it until uninstall).
pub struct Queue {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// Index in [`Owner::queues`].
    pub index: usize,
    /// Type.
    pub kind: GuestQueue,
    /// The `IBiscuitPresent` tear-off (answered by DIRECT queues only): part of this object, so it shares its
    /// reference count and lifetime and holds no reference of its own (no cycle).
    present: PresentTear,
}

impl Interface for Queue {
    const NAME: &'static str = "ID3D12CommandQueue";
    const TRAP: usize = 1;
    const IIDS: &'static [Guid] = child_iids!(IID_PAGEABLE, IID_COMMAND_QUEUE);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        let set = [(0, queue_qi as *const () as usize), (10, execute_lists as *const () as usize), (14, signal as *const () as usize), (15, wait as *const () as usize)];
        crate::com::build::<Self, 1>(&V, 19, &set)
    }
    fn last_release(obj: Box<Com<Self>>) {
        let rt = obj.body.rt.clone();
        bury(&rt, Grave::Queue(obj));
    }
}

/// `D3D12_COMMAND_LIST_TYPE` **[A]**: DIRECT 0, COMPUTE 2, COPY 3 (bundles are not a queue type).
pub fn list_type(ty: u32) -> Option<GuestQueue> {
    match ty {
        0 => Some(GuestQueue::Direct),
        2 => Some(GuestQueue::Compute),
        3 => Some(GuestQueue::Copy),
        _ => None,
    }
}

/// `CreateCommandQueue` body (`D3D12_COMMAND_QUEUE_DESC` {type, priority, flags, node mask}).
pub fn create_queue(rt: &Arc<Runtime>, desc: [u32; 4]) -> Result<*mut c_void, Hresult> {
    let kind = list_type(desc[0]).ok_or(E_INVALIDARG)?;
    let index = lock(&rt.owner).add_queue(rt, kind)?;
    Ok(Com::create(Queue { rt: rt.clone(), index, kind, present: PresentTear { vtbl: &PRESENT_VTBL } }))
}

/// `QueryInterface`: the PC IIDs, plus [`IID_BISCUIT_PRESENT`] on a DIRECT queue (its embedded tear-off, counted on
/// the queue). The tear-off's own `QueryInterface` lands here too, so both return the same `IUnknown`.
unsafe extern "system" fn queue_qi(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract: `riid` is null or a GUID.
    if out.is_null() || riid.is_null() || unsafe { *riid } != IID_BISCUIT_PRESENT {
        // SAFETY: COM contract.
        return unsafe { query_interface::<Queue>(this, riid, out) };
    }
    // SAFETY: `out` is writable (COM contract).
    unsafe { *out = std::ptr::null_mut() };
    // SAFETY: COM contract.
    let Some(q) = (unsafe { Com::<Queue>::from(this) }) else { return E_POINTER };
    if q.body.kind != GuestQueue::Direct {
        return E_NOINTERFACE;
    }
    q.add_ref();
    // SAFETY: as above.
    unsafe { *out = std::ptr::from_ref(&q.body.present).cast_mut().cast() };
    S_OK
}

unsafe extern "system" fn execute_lists(this: *mut c_void, n: u32, lists: *const *mut c_void) {
    // SAFETY: COM contract.
    let Some(q) = (unsafe { Com::<Queue>::from(this) }) else { return };
    let rt = &q.body.rt;
    if lists.is_null() || n == 0 {
        return;
    }
    // SAFETY: the guest passes `n` list pointers.
    let ptrs = unsafe { std::slice::from_raw_parts(lists, n as usize) };
    let mut v: Vec<&List> = Vec::with_capacity(ptrs.len());
    for &p in ptrs {
        // SAFETY: COM contract: live list pointers.
        match unsafe { Com::<List>::from(p) } {
            Some(l) => v.push(&l.body),
            None => Stats::bump(&rt.stats.lists_refused),
        }
    }
    lock(&rt.owner).execute(rt, q.body.index, &v);
}

unsafe extern "system" fn signal(this: *mut c_void, fence: *mut c_void, value: u64) -> Hresult {
    // SAFETY: COM contract.
    let (Some(q), Some(f)) = (unsafe { Com::<Queue>::from(this) }, unsafe { Com::<Fence>::from(fence) }) else { return E_INVALIDARG };
    let rt = &q.body.rt;
    let mut o = lock(&rt.owner);
    let _submit = Section::enter(Section::SUBMIT, &rt.stats);
    o.poll(rt);
    match o.flush_waits(rt, q.body.index) {
        Ok(p) => {
            f.body.core.signal(value, p, rt.timelines[p.queue.index()].load(Ordering::Acquire));
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe extern "system" fn wait(this: *mut c_void, fence: *mut c_void, value: u64) -> Hresult {
    // SAFETY: COM contract.
    let (Some(q), Some(f)) = (unsafe { Com::<Queue>::from(this) }, unsafe { Com::<Fence>::from(fence) }) else { return E_INVALIDARG };
    let rt = &q.body.rt;
    // A completed value still names its signal points: the GPU wait (already satisfied, never a stall) is what makes
    // the producer queue's writes visible here, also between distinct queues of one family.
    let after = match f.body.core.point_for(&rt.watch, &rt.dev.device, value) {
        Reach::Done(seen) if seen == RetireAt::NOW => return S_OK,
        Reach::Done(seen) | Reach::At(seen, ..) => seen,
        // Wait-before-signal seam (refused, counted): a fence value maps to a queue timeline point only when a
        // `Signal` binds it, so a GPU wait for a value no `Signal` reached yet has no point to wait on. Accepting it
        // would need the queue's later submissions held on the CPU until that `Signal`, which D5 forbids.
        Reach::Unsignalled => {
            Stats::bump(&rt.stats.unsignalled_waits);
            return E_INVALIDARG;
        }
    };
    let mut o = lock(&rt.owner);
    let _submit = Section::enter(Section::SUBMIT, &rt.stats);
    match o.queues.get_mut(q.body.index) {
        Some(gq) => {
            gq.waits = gq.waits.merge(after);
            S_OK
        }
        None => E_INVALIDARG,
    }
}

/// `BiscuitPlane`: our own layout, declared once in `tools/guests` (spec 19 C3). 32 bytes on x64.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BiscuitPlane {
    /// The `ID3D12Resource` to show (a 2D texture).
    pub resource: *mut c_void,
    /// Source rectangle `{left, top, right, bottom}`; the origin must be 0.
    pub src: [i32; 4],
    /// Sync interval (recorded, not paced in Slice 7).
    pub interval: u32,
}

const _: () = assert!(std::mem::size_of::<BiscuitPlane>() == 32);

/// The `IBiscuitPresent` vtable (our IID and layout, spec 19 C3): `IUnknown` delegating to the owning queue, then
/// `Present`.
#[repr(C)]
struct PresentVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    present: unsafe extern "system" fn(*mut c_void, *const BiscuitPlane, u32) -> Hresult,
}

static PRESENT_VTBL: PresentVtbl = PresentVtbl { qi: tear_qi, add_ref: tear_add_ref, release: tear_release, present };

/// `IBiscuitPresent`: a tear-off embedded in its DIRECT [`Queue`] (COM identity and reference count are the queue's).
#[repr(C)]
struct PresentTear {
    vtbl: &'static PresentVtbl,
}

/// The owning queue's COM pointer of a tear-off pointer; null for null or a foreign vtable.
///
/// # Safety
/// COM contract: `this` is null or a live COM object pointer.
unsafe fn tear_owner(this: *mut c_void) -> *mut c_void {
    // SAFETY: caller contract: a live object starts with its vtable pointer.
    if this.is_null() || !std::ptr::eq(unsafe { *this.cast::<*const PresentVtbl>() }, &PRESENT_VTBL) {
        return std::ptr::null_mut();
    }
    let at = std::mem::offset_of!(Com<Queue>, body) + std::mem::offset_of!(Queue, present);
    this.cast::<u8>().wrapping_sub(at).cast()
}

unsafe extern "system" fn tear_qi(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    unsafe { queue_qi(tear_owner(this), riid, out) }
}

unsafe extern "system" fn tear_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: COM contract.
    unsafe { crate::com::add_ref::<Queue>(tear_owner(this)) }
}

unsafe extern "system" fn tear_release(this: *mut c_void) -> u32 {
    // SAFETY: COM contract: the caller gives up one reference, which is the queue's.
    unsafe { crate::com::release::<Queue>(tear_owner(this)) }
}

/// `Present(planes, count)`: one plane in Slice 7 (a second is refused, spec 19 §2).
unsafe extern "system" fn present(this: *mut c_void, planes: *const BiscuitPlane, count: u32) -> Hresult {
    // SAFETY: COM contract.
    let Some(q) = (unsafe { Com::<Queue>::from(tear_owner(this)) }) else { return E_INVALIDARG };
    if count != 1 || planes.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the guest passes `count` planes.
    let plane = unsafe { *planes };
    // SAFETY: COM contract: a live resource pointer.
    let Some(res) = (unsafe { Com::<Res>::from(plane.resource) }) else { return E_INVALIDARG };
    let [l, t, r, b] = plane.src;
    if l != 0 || t != 0 || r <= 0 || b <= 0 {
        return E_INVALIDARG;
    }
    present_on(&q.body.rt, q.body.index, &res.body, vk::Extent2D { width: r as u32, height: b as u32 })
}

/// `IBiscuitPresent::Present` of `res` (source extent `src`) on queue `qi` (spec 19 C3). The owner lock is dropped
/// for the blocking acquire (step 1 takes the swapchain out of the owner, step 2 puts it back), so submissions on
/// other threads never wait behind presentation. The offscreen twin has no swapchain: nothing is shown or counted.
fn present_on(rt: &Runtime, qi: usize, res: &Res, src: vk::Extent2D) -> Hresult {
    let Some(t) = res.texture() else { return E_INVALIDARG };
    if src.width == 0 || src.height == 0 {
        return E_INVALIDARG;
    }
    if rt.cfg.present.is_none() {
        return S_OK;
    }
    let (mut sc, done) = {
        let mut o = lock(&rt.owner);
        let _submit = Section::enter(Section::SUBMIT, &rt.stats);
        o.poll(rt);
        if o.queues.get(qi).is_none() || !t.initialized.load(Ordering::Acquire) {
            return E_INVALIDARG;
        }
        if o.broken {
            Stats::bump(&rt.stats.presents_dropped);
            return E_FAIL;
        }
        // Another thread is presenting: this frame is dropped rather than queued behind it.
        let Some(sc) = o.swapchain.take() else {
            Stats::bump(&rt.stats.presents_dropped);
            return S_OK;
        };
        o.queues.iter_mut().for_each(|q| q.frame_end(&rt.dev.device, sc.frames_in_flight()));
        (sc, o.done)
    };
    crate::rt::cpu_wait();
    let acquired = rt.watch.observe(sc.acquire(&done, ACQUIRE_NS));
    let mut o = lock(&rt.owner);
    let _submit = Section::enter(Section::SUBMIT, &rt.stats);
    let hr = match acquired {
        // The runtime broke while this thread waited in acquire: hand the image back, submit no blit.
        Ok(Acquire::Frame(frame)) if o.broken => {
            let _ = o.retire_frame(rt, qi, &mut sc, frame, None);
            E_FAIL
        }
        Ok(Acquire::Frame(frame)) => o.blit_present(rt, qi, t, src, &mut sc, frame),
        Ok(Acquire::Minimized | Acquire::Busy) => {
            Stats::bump(&rt.stats.presents_dropped);
            S_OK
        }
        Err(_) => {
            Stats::bump(&rt.stats.presents_dropped);
            E_FAIL
        }
    };
    o.swapchain = Some(sc);
    hr
}
