//! The GPU half of the visibility boundary (spec 17 §5.1 V1), driven by the harness in Slice 6 (from Slice 7 by
//! `biscuit-d3d12` at submission): every bind batch of an `Xmem` boundary goes through `Remap::stage -> seal -> enqueue
//! -> publish` and a real `SparseBinder` on a sparse window buffer; every `Upload` goes through a `Ring` (the write-only
//! staging ring) into one recorded ring-to-window copy; the submission waits `Remap::required_epoch_span` (I3).
//!
//! The slab starts filled with a sentinel, so a page that was never uploaded reads back as the sentinel (never as
//! stale data from an earlier run): the byte-exact readback then tells a dropped publish from a delivered one.
//! The two plants: `plan.drop_epoch` omits the epoch wait of the I3 probe (`Gpu::i3_probe`), whose bind is held back
//! behind a host-signalled gate; `--plant-drop-publish` lives in `boot::set_drop_publish`.

use crate::Res;
use crate::boot::{self, Views};
use ash::vk;
use biscuit_gpu::{BoundBuffer, Device, Slab, SparseBinder, SparseWindow, Submitter, Timeline, WINDOW_PAGE};
use biscuit_mem::page::{GuestPage, PageTable};
use biscuit_mem::pool::PagePool;
use biscuit_mem::remap::{Remap, RemapError, RemapOp, Target};
use biscuit_mem::ring::{Ring, RingError};
use biscuit_mem::timeline::{Completed, Point, QueueId, RetireAt};
use biscuit_os::Xmem;
use std::collections::BTreeSet;
use std::time::Duration;

/// Value the slab is filled with before anything is bound: a page nobody uploaded reads back as this.
pub const SENTINEL: u32 = 0xC3C3_C3C3;
/// Queue ids of the three timelines (spec 14: the work timeline, a host-signalled gate, the bind timeline).
pub const GATE_Q: QueueId = match QueueId::new(1) {
    Some(q) => q,
    None => QueueId::MAIN,
};
/// The bind timeline's queue id.
pub const BIND_Q: QueueId = match QueueId::new(2) {
    Some(q) => q,
    None => QueueId::MAIN,
};
const WAIT_NS: u64 = 20_000_000_000;
/// How long a submission that must be held back by a gated bind is given to prove it was (clean) or was not (plant).
const HOLD: Duration = Duration::from_millis(150);
const RING_BYTES: u64 = 8 << 20;
const PAGE: u64 = WINDOW_PAGE;

/// What the planted submissions do.
#[derive(Clone, Copy, Default)]
pub struct Plan {
    /// Omit the epoch wait of every submission (`--plant-drop-epoch`); the I3 probe then reads before its bind ran.
    pub drop_epoch: bool,
}

/// What one boundary did.
#[derive(Default, Debug)]
pub struct BoundaryStats {
    pub batches: usize,
    pub uploads: usize,
    pub pages: u32,
}

/// The live device state of the harness.
pub struct Gpu<'d> {
    pub dev: &'d Device,
    pub sub: Submitter,
    pub tl: Timeline,
    pub bind_tl: Timeline,
    pub gate: Timeline,
    pub done: Completed,
    pub window: SparseWindow,
    slab: Slab,
    slab_buf: vk::Buffer,
    binder: SparseBinder,
    table: PageTable,
    pool: PagePool,
    remap: Remap,
    ring: Ring,
    ring_mem: BoundBuffer,
    pub rb_a: BoundBuffer,
    pub rb_b: BoundBuffer,
    cmd_pool: vk::CommandPool,
    pub first_page: u32,
    plan: Plan,
}

/// The host-visible, host-coherent memory type of the staging ring and the readbacks (cached when there is one).
pub fn host_memory_type(dev: &Device) -> Res<u32> {
    let hvc = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    biscuit_gpu::caps::pick(&dev.memory, u32::MAX, &[(hvc | vk::MemoryPropertyFlags::HOST_CACHED, vk::MemoryPropertyFlags::empty()), (hvc, vk::MemoryPropertyFlags::empty())])
        .ok_or_else(|| "no host-coherent memory type".into())
}

impl<'d> Gpu<'d> {
    /// Builds the sparse window over `xmem`'s guest window, the slab (filled with [`SENTINEL`]), the ring and the
    /// readback buffers.
    pub fn new(dev: &'d Device, xmem: &Xmem, plan: Plan) -> Res<Self> {
        let first = GuestPage::containing(xmem.base()).ok_or("the guest window is above 2^40")?;
        let tl = Timeline::new(dev)?;
        let bind_tl = Timeline::new(dev)?;
        let gate = Timeline::new(dev)?;
        let mut sub = Submitter::new(dev, QueueId::MAIN);
        for (q, t) in [(QueueId::MAIN, &tl), (GATE_Q, &gate), (BIND_Q, &bind_tl)] {
            sub.set_timeline(q, t.semaphore());
        }
        let slab = Slab::new(dev)?;
        let window = SparseWindow::new(dev, xmem.bytes())?;
        let d = &dev.device;
        let info = vk::BufferCreateInfo::default().size(slab.bytes).usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: valid create info; destroyed by `destroy`.
        let slab_buf = unsafe { d.create_buffer(&info, None)? };
        // SAFETY: live buffer.
        if unsafe { d.get_buffer_memory_requirements(slab_buf) }.memory_type_bits & (1 << dev.caps.window_type) == 0 {
            return Err("a plain buffer cannot use the window memory type".into());
        }
        // SAFETY: the memory is at least as large as the buffer and nothing else is bound to it at offset 0.
        unsafe { d.bind_buffer_memory(slab_buf, slab.memory, 0)? };
        let mut binder = SparseBinder::new(dev, &window, first);
        // With a second queue a held-back bind cannot stall the work queue, so the plant can overtake it.
        if dev.separate_bind_queue {
            binder.set_queue(dev.bind_queue);
        }
        binder.set_slab(0, slab.memory, slab.bytes);
        binder.set_timeline(QueueId::MAIN, tl.semaphore());
        binder.set_timeline(GATE_Q, gate.semaphore());
        binder.set_bind_timeline(BIND_Q, bind_tl.semaphore());
        let mut pool = PagePool::new();
        pool.add_slab(slab.pages())?;
        let host = host_memory_type(dev)?;
        let ring_mem = BoundBuffer::new(dev, RING_BYTES, host)?;
        let rb_a = BoundBuffer::new(dev, 5 << 20, host)?;
        let rb_b = BoundBuffer::new(dev, 5 << 20, host)?;
        let cp = vk::CommandPoolCreateInfo::default().queue_family_index(dev.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create info; destroyed by `destroy`.
        let cmd_pool = unsafe { d.create_command_pool(&cp, None)? };
        let mut gpu = Self {
            dev,
            sub,
            tl,
            bind_tl,
            gate,
            done: Completed::default(),
            window,
            slab,
            slab_buf,
            binder,
            table: PageTable::new(),
            pool,
            remap: Remap::new(BIND_Q),
            ring: Ring::new(RING_BYTES).ok_or("ring size")?,
            ring_mem,
            rb_a,
            rb_b,
            cmd_pool,
            first_page: first.number(),
            plan,
        };
        gpu.fill_sentinel()?;
        Ok(gpu)
    }

    fn cb(&self) -> Res<vk::CommandBuffer> {
        let info = vk::CommandBufferAllocateInfo::default().command_pool(self.cmd_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        // SAFETY: live pool; freed with it.
        let cb = unsafe { self.dev.device.allocate_command_buffers(&info)? }[0];
        // SAFETY: a fresh command buffer.
        unsafe { self.dev.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))? };
        Ok(cb)
    }

    fn fill_sentinel(&mut self) -> Res<()> {
        let cb = self.cb()?;
        // SAFETY: recording; the fill covers exactly the slab buffer (a multiple of 4 bytes).
        unsafe {
            self.dev.device.cmd_fill_buffer(cb, self.slab_buf, 0, self.slab.bytes, SENTINEL);
            self.dev.device.end_command_buffer(cb)?;
        }
        let point = self.submit(cb, &RetireAt::NOW)?;
        self.wait(point)
    }

    /// Submits `cb` on the work queue, claiming the next main timeline point after the submit was accepted.
    pub fn submit(&mut self, cb: vk::CommandBuffer, waits: &RetireAt) -> Res<Point> {
        let point = Point { queue: QueueId::MAIN, value: self.tl.peek_next() };
        // SAFETY: `cb` is an executable command buffer of this device; the point exceeds every value signalled or pending.
        unsafe { self.sub.submit(&[cb], waits, point)? };
        self.tl.next_value();
        Ok(point)
    }

    /// Host wait for `point` (the harness is the verifier: waits live outside the submit path), then poll and retire.
    pub fn wait(&mut self, point: Point) -> Res<()> {
        if !self.tl.wait(self.dev, point.value, WAIT_NS)? {
            return Err("the GPU did not finish within 20 s".into());
        }
        self.refresh()
    }

    /// Polls every timeline, reclaims pool pages and prunes finished epochs.
    pub fn refresh(&mut self) -> Res<()> {
        self.done = self.sub.completed()?;
        self.pool.reclaim(&self.done);
        self.remap.prune(&self.done);
        self.ring.retire(&self.done);
        Ok(())
    }

    /// The wait a submission touching `pages` pages from guest page `first` must carry (I3), or nothing when planted.
    pub fn epoch(&self, first: u32, pages: u32) -> RetireAt {
        if self.plan.drop_epoch { RetireAt::NOW } else { self.remap.required_epoch_span(first, pages) }
    }

    fn apply(&mut self, ops: &[RemapOp], settle: bool) -> Res<()> {
        let tx = match self.remap.stage(ops, &mut self.pool, &self.table) {
            Ok(tx) => tx,
            Err(RemapError::NoChange) => return Ok(()),
            Err(e) => return Err(format!("Remap::stage: {e}").into()),
        };
        self.remap.seal(tx, &mut self.table)?;
        let signal = Point { queue: BIND_Q, value: self.bind_tl.peek_next() };
        self.remap.enqueue(tx, &mut self.binder, signal).map_err(|e| format!("Remap::enqueue: {e}"))?;
        self.bind_tl.next_value();
        self.remap.publish(tx, &mut self.table, &mut self.pool)?;
        if settle {
            if !self.bind_tl.wait(self.dev, self.bind_tl.last_value(), WAIT_NS)? {
                return Err("the bind did not complete within 20 s".into());
            }
            // The next batch may alias a page this one made: a transaction in flight blocks it until retired.
            self.refresh()?;
        }
        Ok(())
    }

    /// One visibility boundary (V1): binds, then uploads, then one submission that waits the pages' bind epochs (I3).
    /// Uploads are acknowledged only once the submission that reads them was accepted: on a full ring the rest stays
    /// un-acked (the boundary marks it dirty again for the next one), and a failed recording or submit releases the
    /// unsubmitted ring spans and acknowledges nothing.
    pub fn boundary(&mut self, xmem: &Xmem) -> Res<BoundaryStats> {
        let mut b = xmem.boundary(64);
        let mut stats = BoundaryStats { batches: b.binds().len(), ..BoundaryStats::default() };
        for i in 0..b.binds().len() {
            let ops = b.binds()[i].clone();
            self.apply(&ops, true)?;
            b.ack_binds(1);
        }
        let cb = self.cb()?;
        let (mut regions, mut waits) = (Vec::new(), RetireAt::NOW);
        let mut recorded = 0;
        for i in 0..b.uploads().len() {
            let u = b.uploads()[i];
            let len = u64::from(u.pages) * PAGE;
            let span = match self.ring.reserve(len, 256) {
                Ok(span) => span,
                Err(RingError::Full(_) | RingError::FullOpen) if recorded > 0 => break,
                Err(e) => return Err(self.abort_ring(format!("ring: {e}").into())),
            };
            // SAFETY: `u.src` is readable for `len` bytes while the boundary lives; the span was just reserved from the
            // ring, which hands it out only after every earlier GPU use of those bytes retired (`refresh`).
            let bytes = unsafe { std::slice::from_raw_parts(u.src, len as usize) };
            // SAFETY: the span lies inside the mapped ring memory; only this thread writes it.
            if let Err(e) = unsafe { self.ring_mem.write(span.offset, bytes) } {
                return Err(self.abort_ring(e.into()));
            }
            regions.push(vk::BufferCopy::default().src_offset(span.offset).dst_offset((u64::from(u.page.number()) - u64::from(self.first_page)) * PAGE).size(len));
            waits = waits.merge(self.epoch(u.page.number(), u.pages));
            recorded += 1;
        }
        let point = match self.record_copy(cb, &regions, &waits) {
            Ok(point) => point,
            Err(e) => return Err(self.abort_ring(e)),
        };
        self.ring.close(RetireAt::NOW.after(point));
        for u in &b.uploads()[..recorded] {
            for k in 0..u.pages {
                if let Some(page) = GuestPage::new(u.page.number() + k) {
                    self.table.entry(page).written_at(point);
                }
                stats.pages += 1;
            }
        }
        b.ack_uploads(recorded);
        stats.uploads = recorded;
        drop(b);
        self.wait(point)?;
        Ok(stats)
    }

    /// Ends `cb` with the ring-to-window copies and submits it behind `waits`.
    fn record_copy(&mut self, cb: vk::CommandBuffer, regions: &[vk::BufferCopy], waits: &RetireAt) -> Res<Point> {
        // SAFETY: recording; the regions lie inside the ring buffer and inside the sparse window.
        unsafe {
            if !regions.is_empty() {
                self.dev.device.cmd_copy_buffer(cb, self.ring_mem.buffer, self.window.buffer, regions);
            }
            self.dev.device.end_command_buffer(cb)?;
        }
        self.submit(cb, waits)
    }

    /// Releases the ring spans reserved since the last close (nothing on the GPU reads them) and passes `e` on.
    fn abort_ring(&mut self, e: Box<dyn std::error::Error>) -> Box<dyn std::error::Error> {
        self.ring.close(RetireAt::NOW);
        self.ring.retire(&self.done);
        e
    }

    /// The I3 probe (spec 17 §5.1 V1 step 4): a harness-owned page of the window is bound by a bind that waits for a
    /// host-signalled gate, a pattern is uploaded to it through the ring and read back. A submission that waits the page's
    /// bind epoch is held back by the gate and reads the pattern; one that does not (`plant_drop_epoch`) runs before the bind
    /// and reads nothing of it. Returns `(the readback submission finished while the bind was held, the pattern read back)`.
    /// Run after the frame path: SyncVal cannot follow a host-signalled wait, so presents must not come after it.
    pub fn i3_probe(&mut self) -> Res<(bool, bool)> {
        let pages = (self.window.bytes / PAGE) as u32;
        let page = GuestPage::new(self.first_page + pages - 1).ok_or("probe page")?;
        let gate_value = self.gate.next_value();
        self.table.entry(page).used_at(Point { queue: GATE_Q, value: gate_value });
        self.apply(&[RemapOp { page, to: Target::Alloc }], false)?;
        let pattern: Vec<u8> = (0..PAGE).map(|i| (i as u8).wrapping_mul(31) ^ 0x5A).collect();
        let span = self.ring.reserve(PAGE, 256).map_err(|e| format!("ring: {e}"))?;
        // SAFETY: the span was just reserved from the ring (earlier uses retired by `refresh`); only this thread writes it.
        unsafe { self.ring_mem.write(span.offset, &pattern)? };
        let window_at = (u64::from(page.number()) - u64::from(self.first_page)) * PAGE;
        let waits = self.epoch(page.number(), 1);
        let d = &self.dev.device;
        let host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
        let mid = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        let cb = self.cb()?;
        // SAFETY: recording; the page lies inside the sparse window (bound once the epoch is waited) and the ring and readback buffers.
        unsafe {
            d.cmd_copy_buffer(cb, self.ring_mem.buffer, self.window.buffer, &[vk::BufferCopy::default().src_offset(span.offset).dst_offset(window_at).size(PAGE)]);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mid, &[], &[]);
            d.cmd_copy_buffer(cb, self.window.buffer, self.rb_a.buffer, &[vk::BufferCopy::default().src_offset(window_at).dst_offset(0).size(PAGE)]);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &host, &[], &[]);
            d.end_command_buffer(cb)?;
        }
        let point = self.submit(cb, &waits)?;
        self.ring.close(RetireAt::NOW.after(point));
        let overtook = self.tl.wait(self.dev, point.value, HOLD.as_nanos() as u64)?;
        // SAFETY: the gate semaphore is live and `gate_value` is above its current payload.
        unsafe { d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(self.gate.semaphore()).value(gate_value))? };
        self.wait(point)?;
        if !self.bind_tl.wait(self.dev, self.bind_tl.last_value(), WAIT_NS)? {
            return Err("the held bind did not complete after the gate was released".into());
        }
        // SAFETY: the readback buffer is a mapped host-coherent buffer of 5 MiB, read after the submission retired.
        let read = unsafe { std::slice::from_raw_parts(self.rb_a.ptr, PAGE as usize) };
        let ok = read == pattern.as_slice();
        self.refresh()?;
        self.apply(&[RemapOp { page, to: Target::Unbind }], true)?;
        Ok((overtook, ok))
    }

    /// Copies the whole big view and the small view of both aliases out of the sparse window into `rb_a` / `rb_b`.
    pub fn read_windows(&mut self, views: &Views) -> Res<Point> {
        let cb = self.cb()?;
        let page_of = |addr: u64| (addr >> 16) as u32;
        let mut waits = RetireAt::NOW;
        let mut copies = [Vec::new(), Vec::new()];
        for (k, (big, small)) in [(views.a, views.sa), (views.b, views.sb)].into_iter().enumerate() {
            for (at, len, dst) in [(big, biscuit_guests::BIG, 0), (small, biscuit_guests::SMALL, biscuit_guests::BIG)] {
                copies[k].push(vk::BufferCopy::default().src_offset((u64::from(page_of(at)) - u64::from(self.first_page)) * PAGE).dst_offset(dst).size(len));
                waits = waits.merge(self.epoch(page_of(at), (len / PAGE) as u32));
            }
        }
        let d = &self.dev.device;
        let host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
        let to_transfer = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
        // SAFETY: recording; every region lies inside the sparse window (bound pages) and the readback buffer.
        unsafe {
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &to_transfer, &[], &[]);
            d.cmd_copy_buffer(cb, self.window.buffer, self.rb_a.buffer, &copies[0]);
            d.cmd_copy_buffer(cb, self.window.buffer, self.rb_b.buffer, &copies[1]);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &host, &[], &[]);
            d.end_command_buffer(cb)?;
        }
        self.submit(cb, &waits)
    }

    /// Compares the readbacks with what the guest wrote: every page that was published (and so uploaded) holds its
    /// bytes, every other page still holds the sentinel, and alias B reads the same as alias A. Returns
    /// `(pages wrong, pages where A and B differ)` over the 65 pages of each alias.
    pub fn compare_windows(&self, visible: &BTreeSet<(bool, u32)>, phase1: bool) -> (u32, u32) {
        let (mut wrong, mut parity) = (0, 0);
        let pages = (biscuit_guests::BIG / PAGE) as u32;
        for idx in 0..=pages {
            let (small, page) = if idx == pages { (true, 0) } else { (false, idx) };
            let at = if small { biscuit_guests::BIG } else { u64::from(page) * PAGE } as usize;
            // SAFETY: both readbacks are mapped host-coherent buffers of 5 MiB, and `at + 64 KiB` is inside them.
            let (a, b) = unsafe { (std::slice::from_raw_parts(self.rb_a.ptr.add(at), PAGE as usize), std::slice::from_raw_parts(self.rb_b.ptr.add(at), PAGE as usize)) };
            let want = |w: u64| if visible.contains(&(small, page)) { boot::expected_word(small, page, w, phase1 && !small && boot::mutated_in_phase1(page)) } else { u64::from(SENTINEL) << 32 | u64::from(SENTINEL) };
            let right = |bytes: &[u8]| bytes.chunks_exact(8).enumerate().all(|(w, c)| u64::from_le_bytes(c.try_into().unwrap_or([0; 8])) == want(w as u64));
            wrong += u32::from(!right(a)) + u32::from(!right(b));
            parity += u32::from(a != b);
        }
        (wrong, parity)
    }

    /// Pool and epoch bookkeeping after teardown: everything returned, nothing in flight.
    pub fn bookkeeping_clean(&self) -> bool {
        self.pool.free_pages() == self.pool.total_pages() && self.remap.pending_epochs() == 0 && self.remap.open_transactions() == 0
    }

    pub fn pool_pages(&self) -> (usize, usize) {
        (self.pool.free_pages(), self.pool.total_pages())
    }

    /// Allocates a command buffer for the graphics pass (from this pool).
    pub fn new_cb(&self) -> Res<vk::CommandBuffer> {
        self.cb()
    }

    /// Destroys every object (children first) after the GPU is idle.
    ///
    /// # Safety
    /// Nothing still uses a swapchain or image that was created on this device's queues and not drained.
    pub unsafe fn destroy(self) -> Res<()> {
        let d = &self.dev.device;
        // SAFETY: the caller drained its own work; the device is idle before anything is destroyed.
        unsafe {
            d.device_wait_idle()?;
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_buffer(self.slab_buf, None);
            self.window.destroy(self.dev);
            self.ring_mem.destroy(self.dev);
            self.rb_a.destroy(self.dev);
            self.rb_b.destroy(self.dev);
            self.slab.destroy(self.dev);
            self.tl.destroy(self.dev);
            self.bind_tl.destroy(self.dev);
            self.gate.destroy(self.dev);
        }
        Ok(())
    }
}
