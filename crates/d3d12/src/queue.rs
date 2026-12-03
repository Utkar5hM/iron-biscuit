//! The submission owner (spec 19 D5, D6): guest queues, the visibility boundary, the execute-time merge, queue
//! family ownership transfers, the present blit, and the graveyard that frees objects behind the GPU.
//!
//! Everything here runs under [`Runtime::owner`]; recording threads never reach it. No step waits on the CPU: a bind
//! batch whose pages are still in flight, a full staging ring or a refused upload stays queued for the next boundary.

use crate::com::{
    Com, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, Guid, Hresult, IID_BISCUIT_PRESENT, IID_COMMAND_QUEUE, IID_IUNKNOWN, IID_PAGEABLE, Interface,
    S_OK, child_iids, query_interface,
};
use crate::descriptors::Heap;
use crate::list::{Allocator, List, Rec};
use crate::resource::{Place, Res, ResKind, Texture};
use crate::rt::{Config, Runtime, Stats, lock};
use crate::sync::{Fence, Reach};
use ash::vk;
use ash::vk::Handle;
use biscuit_frame::family::{FamilyMap, Owned, Transfer};
use biscuit_frame::record::RecordList;
use biscuit_frame::slots::GuestSlotTable;
use biscuit_frame::track::{DrawSync, MergeOut, SlotWriters, Use};
use biscuit_gpu::{Acquire, BoundBuffer, Device, GuestQueue, Qfot, QfotRange, Slab, SparseBinder, SparseWindow, Submitter, Swapchain, Timeline};
use biscuit_mem::page::{GuestPage, PAGE_SHIFT, PAGE_SIZE, PageTable};
use biscuit_mem::pool::PagePool;
use biscuit_mem::remap::{Remap, RemapError, RemapOp, Target};
use biscuit_mem::ring::{Ring, RingError};
use biscuit_mem::timeline::{Completed, Point, QueueId, RetireAt};
use biscuit_os::Xmem;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::Ordering;

/// Guest queues (spec 19 D6: `MAX_QUEUES` less the bind queue and the async stream).
pub const MAX_GUEST_QUEUES: usize = 6;
/// The bind timeline's queue id.
pub const BIND_Q: QueueId = match QueueId::new(7) {
    Some(q) => q,
    None => QueueId::MAIN,
};
/// Staging ring bytes (uploads of guest-published pages).
const RING_BYTES: u64 = 8 << 20;
/// Longest upload run.
const MAX_RUN: u32 = 64;
/// Longest present acquire (the only bounded CPU wait of the owner; a timeout drops the frame).
const ACQUIRE_NS: u64 = 1_000_000_000;

type S2 = vk::PipelineStageFlags2;
type A2 = vk::AccessFlags2;
const SRC: (S2, A2) = (S2::ALL_COMMANDS, A2::MEMORY_WRITE);
const DST: (S2, A2) = (S2::ALL_COMMANDS, A2::from_raw(A2::MEMORY_READ.as_raw() | A2::MEMORY_WRITE.as_raw()));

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
    /// GPU waits for the next submission (queue `Wait`).
    pub waits: RetireAt,
}

impl GuestQ {
    /// An owner command buffer (pre copies, transfer halves, present blit), begun.
    fn cb(&mut self, d: &ash::Device) -> Option<vk::CommandBuffer> {
        let cb = match self.spare.pop() {
            Some(cb) => cb,
            None => {
                let info = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
                // SAFETY: owner-only pool (owner lock).
                unsafe { d.allocate_command_buffers(&info) }.ok()?.pop()?
            }
        };
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: a buffer of a `RESET_COMMAND_BUFFER` pool that is not pending (spare); begin resets it.
        if unsafe { d.begin_command_buffer(cb, &begin) }.is_err() {
            self.spare.push(cb);
            return None;
        }
        Some(cb)
    }

    /// Submits `cbs` signalling this queue's next point; claims it on success.
    fn submit(&mut self, cbs: &[vk::CommandBuffer], waits: &RetireAt) -> Option<Point> {
        let point = Point { queue: self.id, value: self.tl.peek_next() };
        // SAFETY: executable buffers of this queue's family; registered timelines are live; the point is fresh.
        unsafe { self.sub.submit(cbs, waits, point) }.ok()?;
        self.tl.next_value();
        self.last = point;
        Some(point)
    }

    fn retire(&mut self, cb: vk::CommandBuffer, point: Point) {
        self.pending.push_back((point.value, cb));
    }

    fn recycle(&mut self, done: &Completed) {
        while self.pending.front().is_some_and(|&(v, _)| v <= done.get(self.id)) {
            if let Some((_, cb)) = self.pending.pop_front() {
                self.spare.push(cb);
            }
        }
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
    segs: Vec<vk::CommandBuffer>,
    barriers: Vec<u32>,
}

// SAFETY: every raw pointer reachable from the owner (graves, tables) is only touched under the owner mutex.
unsafe impl Send for Owner {}

/// The host-coherent memory type of the staging ring.
fn host_memory_type(dev: &Device) -> Option<u32> {
    let hvc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let none = vk::MemoryPropertyFlags::empty();
    biscuit_gpu::caps::pick(&dev.memory, u32::MAX, &[(hvc | vk::MemoryPropertyFlags::HOST_CACHED, none), (hvc, none)])
}

impl Owner {
    /// The owner over `window` (the sparse buffer of `xmem`'s guest window).
    pub fn new(dev: &Device, window: &SparseWindow, xmem: &Xmem, cfg: &Config) -> biscuit_gpu::Result<Self> {
        let invalid = biscuit_gpu::Error::Invalid;
        let first = GuestPage::containing(xmem.base()).ok_or(invalid("the guest window is above 2^40"))?;
        let end = u32::try_from((xmem.base() + xmem.bytes()) >> PAGE_SHIFT).map_err(|_| invalid("window end"))?;
        let bind_tl = Timeline::new(dev)?;
        let slab = Slab::new(dev)?;
        let mut binder = SparseBinder::new(dev, window, first);
        if dev.separate_bind_queue {
            binder.set_queue(dev.bind_queue);
        }
        binder.set_slab(0, slab.memory, slab.bytes);
        binder.set_bind_timeline(BIND_Q, bind_tl.semaphore());
        let mut pool = PagePool::new();
        pool.add_slab(slab.pages()).map_err(|_| invalid("page pool"))?;
        // Upload copies run on whichever guest queue executes: `CONCURRENT` over the guest families.
        let (families, n) = dev.guest_families();
        let ring_mem = BoundBuffer::concurrent(dev, RING_BYTES, host_memory_type(dev).ok_or(invalid("no host-coherent memory"))?, &families[..n])?;
        let swapchain = match cfg.present {
            Some(extent) => Some(Swapchain::new(dev, extent)?),
            None => None,
        };
        Ok(Self {
            queues: Vec::with_capacity(MAX_GUEST_QUEUES),
            binder,
            slab,
            table: PageTable::new(),
            pool,
            remap: Remap::new(BIND_Q),
            bind_tl,
            ring: Ring::new(RING_BYTES).ok_or(invalid("ring size"))?,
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
            barriers: Vec::new(),
        })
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
    pub fn add_queue(&mut self, rt: &Runtime, kind: GuestQueue) -> Result<usize, Hresult> {
        let i = self.queues.len();
        if i == MAX_GUEST_QUEUES {
            return Err(E_OUTOFMEMORY);
        }
        let id = QueueId::new(i as u8).ok_or(E_OUTOFMEMORY)?;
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
            waits: RetireAt::NOW,
        });
        Ok(i)
    }

    /// Step 1: completed points, reclaims, slot-table retirement, command buffer recycling, the graveyard.
    pub fn poll(&mut self, rt: &Runtime) {
        let mut done = Completed::default();
        for q in &self.queues {
            if let Ok(v) = q.tl.completed(&rt.dev) {
                done.observe(q.id, v);
            }
        }
        if let Ok(v) = self.bind_tl.completed(&rt.dev) {
            done.observe(BIND_Q, v);
        }
        self.done = done;
        let writers = &mut self.writers;
        self.pool.reclaim_with(&done, |s| writers.forget_slot(s));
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
            q.recycle(&done);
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
    /// (F3). False when it must wait for a later boundary (pages in flight, pool exhausted, bind refused).
    fn apply(&mut self, rt: &Runtime, ops: &[RemapOp]) -> bool {
        for op in ops {
            if let Target::AliasOf(src) = op.to {
                self.writers.refresh(&mut self.table, src);
            }
        }
        let tx = match self.remap.stage(ops, &mut self.pool, &self.table) {
            Ok(tx) => tx,
            Err(RemapError::NoChange) => return true,
            Err(_) => return false,
        };
        if self.remap.seal(tx, &mut self.table).is_err() {
            let _ = self.remap.abort(tx, &mut self.pool, &mut self.table);
            return false;
        }
        let signal = Point { queue: BIND_Q, value: self.bind_tl.peek_next() };
        if self.remap.enqueue(tx, &mut self.binder, signal).is_err() {
            let _ = self.remap.abort(tx, &mut self.pool, &mut self.table);
            return false;
        }
        self.bind_tl.next_value();
        if self.remap.publish(tx, &mut self.table, &mut self.pool).is_err() {
            return false;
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
        true
    }

    /// `ExecuteCommandLists` on queue `qi` (spec 19 D5). Refused lists are skipped whole and counted.
    pub fn execute(&mut self, rt: &Runtime, qi: usize, lists: &[&List]) {
        self.poll(rt);
        let Some(q) = self.queues.get(qi) else { return };
        let (kind, qid, family) = (q.kind, q.id, q.family);
        let mut recs: Vec<&Rec> = Vec::with_capacity(lists.len());
        for l in lists {
            // SAFETY: owner lock held; the guest does not record into a list it executes (PC rule).
            match unsafe { l.rec() } {
                Some(r) if r.closed && r.error == S_OK && l.kind == kind => recs.push(r),
                _ => Stats::bump(&rt.stats.lists_refused),
            }
        }
        // Step 2: binds, then the published uploads as the batch's first (synthetic) list of write uses.
        let mut b = rt.xmem.boundary(MAX_RUN);
        for i in 0..b.binds().len() {
            if !self.apply(rt, &b.binds()[i]) {
                break;
            }
            b.ack_binds(1);
        }
        self.up.clear();
        let mut n_up = 0;
        for u in b.uploads() {
            let va = u64::from(u.page.number()) << PAGE_SHIFT;
            if self.up.record(&[Use::write(va, u64::from(u.pages) * PAGE_SIZE)], &rt.aliases).is_err() {
                break;
            }
            n_up += 1;
        }
        // Step 3: merge, refusing lists whose barrier lands inside a segment (D3) and merging again without them.
        let seq = self.seq + 1;
        let mut keep: Vec<usize> = (0..recs.len()).collect();
        let batch = loop {
            let mut rls: Vec<&RecordList> = Vec::with_capacity(keep.len() + 1);
            rls.push(&self.up);
            rls.extend(keep.iter().map(|&i| &recs[i].rl));
            let stale = |li: u32, _: &RecordList| li > 0 && keep.get(li as usize - 1).is_some_and(|&i| stale(recs[i], seq));
            let batch = self.writers.merge_recorded(qid, family as u8, &rls, &self.table, &self.remap, &rt.aliases, &self.families, stale, &mut self.merge);
            let merge = &self.merge;
            self.barriers.clear();
            let mut drop_list = None;
            let mut base = vec![0u32; keep.len() + 1];
            for (k, &i) in keep.iter().enumerate() {
                base[k + 1] = base[k] + if merge.refused(k as u32 + 1) { 0 } else { recs[i].segs.len() as u32 };
            }
            for s in &merge.syncs {
                if s.list == 0 || merge.refused(s.list) || s.result != Ok(DrawSync { barrier: true }) {
                    continue;
                }
                let k = s.list as usize - 1;
                match recs[keep[k]].heads.iter().position(|&h| h == s.command) {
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
                    Stats::bump(&rt.stats.lists_refused);
                }
                None => break batch,
            }
        };
        self.barriers.sort_unstable();
        self.barriers.dedup();
        let merge = &self.merge;
        let accepted: Vec<&Rec> = keep.iter().enumerate().filter(|&(k, _)| !merge.refused(k as u32 + 1)).map(|(_, &i)| recs[i]).collect();
        for _ in accepted.len()..keep.len() {
            Stats::bump(&rt.stats.lists_refused);
        }
        if merge.refused(0) {
            n_up = 0;
        }
        if accepted.is_empty() && n_up == 0 {
            return;
        }
        let mut waits = batch.wait(&self.remap);
        // Images: first use initializes the layout; another family's image needs a transfer. `H` writes (READBACK
        // destinations): the placement's last writes on any queue.
        let mut imgs: Vec<&Texture> = Vec::new();
        let mut host_writes: Vec<&Place> = Vec::new();
        for r in &accepted {
            for e in &r.ext {
                // SAFETY: resources a list touches are kept alive by the guest until the list completes (PC rule).
                let Some(res) = (unsafe { e.res.as_ref() }) else { continue };
                if let Some(t) = res.texture() {
                    if !imgs.iter().any(|x| x.id == t.id) {
                        imgs.push(t);
                    }
                } else if let Some(p) = res.place.as_deref().filter(|p| e.write && p.host.is_some()) {
                    if !host_writes.iter().any(|x| std::ptr::eq(*x, p)) {
                        waits = waits.merge(p.written());
                        host_writes.push(p);
                    }
                }
            }
        }
        let mut xf: Vec<(u8, Qfot, RetireAt)> = Vec::new();
        for t in &merge.transfers {
            if let Some(x) = page_qfot(rt, self.first_page, t) {
                xf.push(x);
            }
        }
        for t in &imgs {
            let users = self.img_users.get(t.id as usize).copied().unwrap_or(RetireAt::NOW);
            waits = waits.merge(users);
            if t.initialized.load(Ordering::Acquire) {
                if let Ok(Some(tr)) = self.families.image_transfer(t.id, family as u8, users) {
                    if let Ok(qf) = Qfot::new(image_range(t), u32::from(tr.from), family) {
                        xf.push((tr.from, qf, users));
                    }
                }
            }
        }
        // Step 4: release halves on a queue of each source family.
        let Some(released) = release(&mut self.queues, rt, &xf) else {
            Stats::bump(&rt.stats.lists_refused);
            return;
        };
        waits = waits.merge(released);
        let q = &mut self.queues[qi];
        let d = &rt.dev.device;
        let Some(pre) = q.cb(d) else { return };
        for (_, qf, _) in &xf {
            // SAFETY: `pre` is for a queue of the destination family; the release was submitted and is waited.
            unsafe { qf.acquire(&rt.dev, pre, DST) };
        }
        for t in imgs.iter().filter(|t| !t.initialized.load(Ordering::Acquire)) {
            init_image(d, pre, t);
        }
        // SAFETY: `pre` is recording, outside rendering.
        unsafe { biscuit_gpu::alias_barrier(d, pre) };
        let mut copied = 0;
        let mut regions: Vec<vk::BufferCopy> = Vec::with_capacity(n_up);
        for u in &b.uploads()[..n_up] {
            let len = u64::from(u.pages) * PAGE_SIZE;
            let span = match self.ring.reserve(len, 256) {
                Ok(s) => s,
                Err(RingError::Full(_) | RingError::FullOpen) => break,
                Err(_) => break,
            };
            // SAFETY: `u.src` is readable for `len` bytes while the boundary lives.
            let bytes = unsafe { std::slice::from_raw_parts(u.src, len as usize) };
            // SAFETY: the span lies in the mapped ring; earlier GPU reads of it retired (ring contract).
            if unsafe { self.ring_mem.write(span.offset, bytes) }.is_err() {
                break;
            }
            let dst = (u64::from(u.page.number()) - u64::from(self.first_page)) * PAGE_SIZE;
            regions.push(vk::BufferCopy::default().src_offset(span.offset).dst_offset(dst).size(len));
            copied += 1;
        }
        // SAFETY: recording; every region lies in the ring buffer and the sparse window.
        unsafe {
            if !regions.is_empty() {
                d.cmd_copy_buffer(pre, self.ring_mem.buffer, rt.window.buffer, &regions);
                biscuit_gpu::alias_barrier(d, pre);
            }
        }
        // SAFETY: `pre` was begun by `cb`.
        let ended = unsafe { d.end_command_buffer(pre) }.is_ok();
        self.segs.clear();
        for r in &accepted {
            self.segs.extend_from_slice(&r.segs);
        }
        let point = Point { queue: qid, value: q.tl.peek_next() };
        let all = waits.merge(q.waits);
        // SAFETY: every buffer ended outside rendering, allocated for this queue's family; timelines are registered.
        let ok = ended && unsafe { q.sub.submit_segments(&[pre], &self.segs, &self.barriers, &all, &[], point) }.is_ok();
        if !ok {
            q.spare.push(pre);
            drop(batch);
            self.ring.close(RetireAt::NOW);
            self.ring.retire(&self.done);
            for _ in &accepted {
                Stats::bump(&rt.stats.lists_refused);
            }
            return;
        }
        // Step 6.
        q.tl.next_value();
        q.last = point;
        q.waits = RetireAt::NOW;
        q.retire(pre, point);
        if copied > 0 {
            self.ring.close(RetireAt::NOW.after(point));
        }
        batch.finish(point, &mut self.table);
        for p in &host_writes {
            p.wrote_at(point);
        }
        self.families.commit(&self.merge);
        for t in &imgs {
            let _ = self.families.claim_image(t.id, family as u8);
            t.initialized.store(true, Ordering::Release);
            if let Some(u) = self.img_users.get_mut(t.id as usize) {
                *u = u.after(point);
            }
        }
        b.ack_uploads(copied);
        for r in &accepted {
            if let Some(a) = r.allocator() {
                a.last[qid.index()].fetch_max(point.value, Ordering::AcqRel);
            }
            Stats::bump(&rt.stats.lists_executed);
        }
        self.seq = seq;
        self.inflight.push_back((seq, point));
        Stats::bump(&rt.stats.submits);
    }

    /// Submits the queue's pending waits with no work so a later signal is ordered after them (`Signal` after `Wait`).
    pub fn flush_waits(&mut self, qi: usize) -> Result<Point, Hresult> {
        let q = self.queues.get_mut(qi).ok_or(E_INVALIDARG)?;
        if q.waits == RetireAt::NOW {
            return Ok(q.last);
        }
        let w = q.waits;
        let p = q.submit(&[], &w).ok_or(E_FAIL)?;
        q.waits = RetireAt::NOW;
        Ok(p)
    }

    /// `IBiscuitPresent::Present` of `res` (source extent `src`) on queue `qi` (spec 19 C3).
    pub fn present(&mut self, rt: &Runtime, qi: usize, res: &Res, src: vk::Extent2D) -> Hresult {
        self.poll(rt);
        let Some(t) = res.texture() else { return E_INVALIDARG };
        if !t.initialized.load(Ordering::Acquire) || src.width == 0 || src.height == 0 {
            return E_INVALIDARG;
        }
        let src = vk::Extent2D { width: src.width.min(t.extent.width), height: src.height.min(t.extent.height) };
        Stats::bump(&rt.stats.presents);
        let Some(q) = self.queues.get(qi) else { return E_INVALIDARG };
        let family = q.family;
        let Some(sc) = self.swapchain.as_mut() else { return S_OK };
        let frame = match sc.acquire(&self.done, ACQUIRE_NS) {
            Ok(Acquire::Frame(f)) => f,
            Ok(Acquire::Minimized | Acquire::Busy) => return S_OK,
            Err(_) => return E_FAIL,
        };
        let users = self.img_users.get(t.id as usize).copied().unwrap_or(RetireAt::NOW);
        let mut xf = Vec::new();
        if let Ok(Some(tr)) = self.families.image_transfer(t.id, family as u8, users) {
            if let Ok(qf) = Qfot::new(image_range(t), u32::from(tr.from), family) {
                xf.push((tr.from, qf, users));
            }
        }
        let Some(released) = release(&mut self.queues, rt, &xf) else { return E_FAIL };
        let q = &mut self.queues[qi];
        let d = &rt.dev.device;
        let Some(cb) = q.cb(d) else { return E_FAIL };
        let range = image_range(t);
        let QfotRange::Image { range, .. } = range else { return E_FAIL };
        let to_src = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(SRC.0)
            .src_access_mask(SRC.1)
            .dst_stage_mask(S2::BLIT)
            .dst_access_mask(A2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(t.image.image)
            .subresource_range(range)];
        let back = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(S2::BLIT)
            .src_access_mask(A2::NONE)
            .dst_stage_mask(DST.0)
            .dst_access_mask(DST.1)
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(t.image.image)
            .subresource_range(range)];
        // SAFETY: recording on the presenting queue's family; the image is live, in `GENERAL`, owned by this family
        // once the acquire half below ran; the swapchain image was just acquired.
        unsafe {
            for (_, qf, _) in &xf {
                qf.acquire(&rt.dev, cb, DST);
            }
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_src));
            frame.record_blit(d, cb, t.image.image, src);
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&back));
        }
        // SAFETY: begun by `cb`.
        if unsafe { d.end_command_buffer(cb) }.is_err() {
            q.spare.push(cb);
            return E_FAIL;
        }
        let point = Point { queue: q.id, value: q.tl.peek_next() };
        let waits = users.merge(released).merge(q.waits);
        // SAFETY: the frame was acquired and not submitted; the DIRECT submitter is on the presenting main queue.
        if unsafe { q.sub.submit_frame(&[cb], &waits, &[], point, frame.sync(S2::BLIT)) }.is_err() {
            q.spare.push(cb);
            return E_FAIL;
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
        match sc.present(&mut q.sub, frame) {
            Ok(_) => S_OK,
            Err(_) => E_FAIL,
        }
    }

    /// Destroys every host object after the device went idle (uninstall).
    ///
    /// # Safety
    /// The device is idle and nothing of the owner is used again.
    pub unsafe fn destroy(mut self, dev: &Device) {
        // SAFETY: caller contract.
        unsafe {
            if let (Some(sc), Some(q)) = (self.swapchain.take(), self.queues.iter_mut().find(|q| q.kind == GuestQueue::Direct)) {
                sc.destroy(&mut q.sub);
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

/// Submits the release half of every transfer on a queue of its source family; returns their points.
fn release(queues: &mut [GuestQ], rt: &Runtime, xf: &[(u8, Qfot, RetireAt)]) -> Option<RetireAt> {
    let mut waits = RetireAt::NOW;
    let mut fams: Vec<u8> = xf.iter().map(|x| x.0).collect();
    fams.sort_unstable();
    fams.dedup();
    for f in fams {
        let rq = queues.iter_mut().find(|q| q.family == u32::from(f))?;
        let cb = rq.cb(&rt.dev.device)?;
        let mut after = RetireAt::NOW;
        for (_, qf, a) in xf.iter().filter(|x| x.0 == f) {
            // SAFETY: `cb` is for a queue of the source family, which owns the range.
            unsafe { qf.release(&rt.dev, cb, SRC) };
            after = after.merge(*a);
        }
        // SAFETY: begun by `cb`.
        if unsafe { rt.dev.device.end_command_buffer(cb) }.is_err() {
            rq.spare.push(cb);
            return None;
        }
        let all = after.merge(rq.waits);
        let Some(p) = rq.submit(&[cb], &all) else {
            rq.spare.push(cb);
            return None;
        };
        rq.retire(cb, p);
        waits = waits.after(p);
    }
    Some(waits)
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

/// A page-run transfer of the sparse window.
fn page_qfot(rt: &Runtime, first_page: u32, t: &Transfer) -> Option<(u8, Qfot, RetireAt)> {
    let Owned::Pages(span) = t.what else { return None };
    let offset = u64::from(span.first.checked_sub(first_page)?) * PAGE_SIZE;
    let range = QfotRange::Buffer { buffer: rt.window.buffer, offset, size: u64::from(span.count) * PAGE_SIZE };
    Qfot::new(range, u32::from(t.from), u32::from(t.to)).ok().map(|q| (t.from, q, t.after))
}

/// Every subresource of a texture, staying in `GENERAL`.
fn image_range(t: &Texture) -> QfotRange {
    let range = vk::ImageSubresourceRange {
        aspect_mask: t.image.aspect(),
        base_mip_level: 0,
        level_count: vk::REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: vk::REMAINING_ARRAY_LAYERS,
    };
    QfotRange::Image { image: t.image.image, range, old: vk::ImageLayout::GENERAL, new: vk::ImageLayout::GENERAL }
}

/// The first-use transition `UNDEFINED -> GENERAL`.
fn init_image(d: &ash::Device, cb: vk::CommandBuffer, t: &Texture) {
    let QfotRange::Image { range, .. } = image_range(t) else { return };
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(S2::NONE)
        .src_access_mask(A2::NONE)
        .dst_stage_mask(DST.0)
        .dst_access_mask(DST.1)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(t.image.image)
        .subresource_range(range)];
    // SAFETY: `cb` is recording outside rendering; the image is live and never used before.
    unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

/// `ID3D12CommandQueue`: an index into the owner's queues (which outlive it until uninstall).
pub struct Queue {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// Index in [`Owner::queues`].
    pub index: usize,
    /// Type.
    pub kind: GuestQueue,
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
    Ok(Com::create(Queue { rt: rt.clone(), index, kind }))
}

/// `QueryInterface`: the PC IIDs, plus [`IID_BISCUIT_PRESENT`] on a DIRECT queue (a new present object).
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
    unsafe { *out = Com::create(PresentObj { rt: q.body.rt.clone(), queue: std::ptr::from_ref(q) }) };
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
    o.poll(rt);
    match o.flush_waits(q.body.index) {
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
    match f.body.core.point_for(&rt.dev.device, value) {
        Reach::Done => S_OK,
        Reach::At(p, _) => {
            let mut o = lock(&rt.owner);
            match o.queues.get_mut(q.body.index) {
                Some(gq) => {
                    gq.waits = gq.waits.after(p);
                    S_OK
                }
                None => E_INVALIDARG,
            }
        }
        // A wait before the matching signal: not ordered by any submitted point (seam, refused).
        Reach::Unsignalled => E_INVALIDARG,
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

/// `IBiscuitPresent`, reached from a DIRECT queue.
pub struct PresentObj {
    rt: Arc<Runtime>,
    queue: *const Com<Queue>,
}

// SAFETY: `queue` is a counted reference to a `Sync` COM object, released in `Drop`.
unsafe impl Send for PresentObj {}
// SAFETY: as above.
unsafe impl Sync for PresentObj {}

impl Drop for PresentObj {
    fn drop(&mut self) {
        // SAFETY: the reference taken in `queue_qi`.
        if let Some(q) = unsafe { self.queue.as_ref() } {
            // SAFETY: we own that reference.
            unsafe { q.release() };
        }
    }
}

impl Interface for PresentObj {
    const NAME: &'static str = "IBiscuitPresent";
    const TRAP: usize = 10;
    const IIDS: &'static [Guid] = &[IID_IUNKNOWN, IID_BISCUIT_PRESENT];
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        crate::com::build::<Self, 10>(&V, 4, &[(3, present as *const () as usize)])
    }
}

/// `Present(planes, count)`: one plane in Slice 7 (a second is refused, spec 19 §2).
unsafe extern "system" fn present(this: *mut c_void, planes: *const BiscuitPlane, count: u32) -> Hresult {
    // SAFETY: COM contract.
    let Some(p) = (unsafe { Com::<PresentObj>::from(this) }) else { return E_INVALIDARG };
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
    // SAFETY: the present object holds a reference on its queue.
    let Some(q) = (unsafe { p.body.queue.as_ref() }) else { return E_INVALIDARG };
    let rt = &p.body.rt;
    lock(&rt.owner).present(rt, q.body.index, &res.body, vk::Extent2D { width: r as u32, height: b as u32 })
}
