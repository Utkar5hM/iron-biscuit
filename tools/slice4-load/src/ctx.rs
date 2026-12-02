//! GPU context shared by the modes: the device, four timelines, the Slice 1 W window (sparse buffer + page pool +
//! `Remap`) with its bind timeline, a second binder for sparse texture tiles on its own bind timeline, a command pool
//! and production `Submitter`s with per-wait stage masks (the async-queue graphics submit waits at
//! `COPY | FRAGMENT_SHADER`, spec 12 §7): one on the work queue signalling `MAIN`, one on the async queue signalling
//! `AUX` when the device has that queue.
//!
//! Timelines: `MAIN` (work queue), `WBIND` (W remaps), `IBIND` (texture tile binds), `AUX` (async queue, or the
//! host-signalled gate of `--plant-staging-reuse`). Each `SparseBinder` chains its binds on its own bind timeline.

use crate::Res;
use ash::vk;
use biscuit_gpu::{BoundBuffer, Device, Slab, SparseBinder, SparseWindow, Submitter, Timeline, WINDOW_PAGE};
use biscuit_mem::page::{GuestPage, PageTable, Slot};
use biscuit_mem::pool::PagePool;
use biscuit_mem::remap::{Remap, RemapError, RemapOp, Target};
use biscuit_mem::timeline::{Completed, Point, QueueId, RetireAt};

const fn qid(i: u8) -> QueueId {
    match QueueId::new(i) {
        Some(q) => q,
        None => QueueId::MAIN,
    }
}
/// Work-queue timeline.
pub const MAIN: QueueId = QueueId::MAIN;
/// W remap bind timeline.
pub const WBIND: QueueId = qid(1);
/// Texture tile bind timeline.
pub const IBIND: QueueId = qid(2);
/// Async queue (or plant gate) timeline.
pub const AUX: QueueId = qid(3);
const QUEUES: [QueueId; 4] = [MAIN, WBIND, IBIND, AUX];

/// Guest page of window byte 0.
const FIRST_PAGE: u32 = 0x100;
/// Slabs the pool may grow to (`PoolExhausted(None)` adds one).
const MAX_SLABS: usize = 16;

/// Bytes → whole 64 KiB pages.
pub fn pages(bytes: u64) -> u32 {
    bytes.div_ceil(WINDOW_PAGE) as u32
}

/// The context.
pub struct Ctx<'d> {
    pub dev: &'d Device,
    tl: [Timeline; 4],
    pub window: SparseWindow,
    slabs: Vec<Slab>,
    pub pool: PagePool,
    pub table: PageTable,
    pub remap: Remap,
    wbinder: SparseBinder,
    ibinder: SparseBinder,
    main_sub: Submitter,
    aux_sub: Option<Submitter>,
    pub cmd_pool: vk::CommandPool,
    pub done: Completed,
    /// Memory type for host readback (host-visible, cached when available, coherent).
    pub host_type: u32,
}

impl<'d> Ctx<'d> {
    /// Opens the shared state with a `window_bytes` W window and one slab.
    pub fn new(dev: &'d Device, window_bytes: u64) -> Res<Self> {
        let tl = [Timeline::new(dev)?, Timeline::new(dev)?, Timeline::new(dev)?, Timeline::new(dev)?];
        let window = SparseWindow::new(dev, window_bytes)?;
        let first = GuestPage::new(FIRST_PAGE).ok_or("first page")?;
        let mut wbinder = SparseBinder::new(dev, &window, first);
        let mut ibinder = SparseBinder::new(dev, &window, first);
        for q in QUEUES {
            wbinder.set_timeline(q, tl[q.index()].semaphore());
            ibinder.set_timeline(q, tl[q.index()].semaphore());
        }
        wbinder.set_bind_timeline(WBIND, tl[WBIND.index()].semaphore());
        ibinder.set_bind_timeline(IBIND, tl[IBIND.index()].semaphore());
        let mut main_sub = Submitter::new(dev, MAIN);
        let mut aux_sub = dev.async_queue.map(|q| Submitter::with_queue(dev, q, AUX));
        for q in QUEUES {
            main_sub.set_timeline(q, tl[q.index()].semaphore());
            if let Some(a) = aux_sub.as_mut() {
                a.set_timeline(q, tl[q.index()].semaphore());
            }
        }
        type F = vk::MemoryPropertyFlags;
        let hvc = F::HOST_VISIBLE | F::HOST_COHERENT;
        let host_type = biscuit_gpu::caps::pick(&dev.memory, u32::MAX, &[(hvc | F::HOST_CACHED, F::empty()), (hvc, F::empty())]).ok_or("no host-coherent memory type")?;
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(dev.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create info; destroyed in `destroy`.
        let cmd_pool = unsafe { dev.device.create_command_pool(&info, None)? };
        let mut ctx = Self {
            dev,
            tl,
            window,
            slabs: Vec::new(),
            pool: PagePool::new(),
            table: PageTable::new(),
            remap: Remap::new(WBIND),
            wbinder,
            ibinder,
            main_sub,
            aux_sub,
            cmd_pool,
            done: Completed::default(),
            host_type,
        };
        ctx.add_slab()?;
        Ok(ctx)
    }

    /// Adds one slab to the pool and both binders; `false` at the cap.
    pub fn add_slab(&mut self) -> Res<bool> {
        if self.slabs.len() >= MAX_SLABS {
            return Ok(false);
        }
        let slab = Slab::new(self.dev)?;
        let id = self.pool.add_slab(slab.pages())?;
        self.wbinder.set_slab(id, slab.memory, slab.bytes);
        self.ibinder.set_slab(id, slab.memory, slab.bytes);
        self.slabs.push(slab);
        Ok(true)
    }

    /// Guest page `i` of the window.
    pub fn page(&self, i: u32) -> Res<GuestPage> {
        Ok(GuestPage::new(FIRST_PAGE + i).ok_or("page")?)
    }

    /// Device address of window byte `off`.
    pub fn w_addr(&self, off: u64) -> u64 {
        self.window.address + off
    }

    /// Claims the next value of `q` (after a successful submit or bind).
    pub fn claim(&mut self, q: QueueId) -> u64 {
        self.tl[q.index()].next_value()
    }

    /// The value the next signal of `q` will use.
    pub fn peek(&self, q: QueueId) -> u64 {
        self.tl[q.index()].peek_next()
    }

    /// Last value handed out on `q` (0 = none).
    pub fn last(&self, q: QueueId) -> u64 {
        self.tl[q.index()].last_value()
    }

    /// Polls every timeline into `done` and retires pool pages and remap epochs. Never waits.
    pub fn poll(&mut self) -> Res<()> {
        for q in QUEUES {
            self.done.observe(q, self.tl[q.index()].completed(self.dev)?);
        }
        self.pool.reclaim(&self.done);
        self.remap.prune(&self.done);
        Ok(())
    }

    /// Host wait until `q` reaches `value` (frame pacing and shutdown only, never on a full resource).
    pub fn wait(&mut self, q: QueueId, value: u64) -> Res<()> {
        if value > 0 && !self.tl[q.index()].wait(self.dev, value, 20_000_000_000)? {
            return Err(format!("timeline {} did not reach {value} in 20 s", q.index()).into());
        }
        self.poll()
    }

    /// Waits for everything handed out on every timeline.
    pub fn idle(&mut self) -> Res<()> {
        for q in QUEUES {
            let v = self.last(q);
            self.wait(q, v)?;
        }
        Ok(())
    }

    /// Host-signals `q` to `value` (the plant gate).
    pub fn host_signal(&self, q: QueueId, value: u64) -> Res<()> {
        let info = vk::SemaphoreSignalInfo::default().semaphore(self.tl[q.index()].semaphore()).value(value);
        // SAFETY: live timeline semaphore; `value` is larger than its current and pending values (caller).
        unsafe { self.dev.device.signal_semaphore(&info)? };
        Ok(())
    }

    /// One `Remap` transaction over `ops` (stage, seal, enqueue on the W bind timeline, publish). A full pool with
    /// nothing pending adds a slab and retries; a full pool waiting on the GPU returns `Ok(false)` (never waits, I9).
    pub fn remap_pages(&mut self, ops: &[RemapOp]) -> Res<bool> {
        let tx = loop {
            match self.remap.stage(ops, &mut self.pool, &self.table) {
                Ok(tx) => break tx,
                Err(RemapError::PoolExhausted(None)) => {
                    if !self.add_slab()? {
                        return Ok(false);
                    }
                }
                Err(RemapError::PoolExhausted(Some(_)) | RemapError::InFlight(_)) => return Ok(false),
                Err(e) => return Err(format!("remap stage: {e}").into()),
            }
        };
        self.remap.seal(tx, &mut self.table).map_err(|e| format!("remap seal: {e}"))?;
        let signal = Point { queue: WBIND, value: self.peek(WBIND) };
        self.remap.enqueue(tx, &mut self.wbinder, signal).map_err(|e| format!("remap enqueue: {e}"))?;
        self.claim(WBIND);
        self.remap.publish(tx, &mut self.table, &mut self.pool).map_err(|e| format!("remap publish: {e}"))?;
        Ok(true)
    }

    /// `Alloc` (or `Unbind`) window pages `first .. first + n`.
    pub fn map_pages(&mut self, first: u32, n: u32, alloc: bool) -> Res<bool> {
        let to = if alloc { Target::Alloc } else { Target::Unbind };
        let ops = (first..first + n).map(|i| Ok(RemapOp { page: self.page(i)?, to })).collect::<Res<Vec<_>>>()?;
        self.remap_pages(&ops)
    }

    /// I3: the merged bind epochs a submission touching pages `first .. first + n` must wait.
    pub fn epochs(&self, first: u32, n: u32) -> Res<RetireAt> {
        let mut at = RetireAt::NOW;
        for i in first..first + n {
            at = at.merge(self.remap.required_epoch(self.page(i)?));
        }
        Ok(at)
    }

    /// Records a submission at `point` as a user of pages `first .. first + n` (frozen by a later remap's seal).
    pub fn used(&mut self, first: u32, n: u32, point: Point) -> Res<()> {
        for i in first..first + n {
            let p = self.page(i)?;
            self.table.entry(p).used_at(point);
        }
        Ok(())
    }

    /// Binds (`Some`) or unbinds texture tiles / tail pages of `image` on the image bind timeline, after `waits` and
    /// the previous image bind (chained by the binder). Returns the bind's value.
    pub fn bind_image(&mut self, image: &biscuit_gpu::ResidentImage, tiles: &[biscuit_gpu::ImageTile], tail: &[biscuit_gpu::TailPage], waits: RetireAt) -> Res<u64> {
        let signal = Point { queue: IBIND, value: self.peek(IBIND) };
        self.ibinder.bind_image(image, tiles, tail, &waits, signal).map_err(|e| format!("image bind: {e:?}"))?;
        Ok(self.claim(IBIND))
    }

    /// A pool slot for a texture tile; adds a slab when the pool is empty with nothing pending. `None` = defer.
    pub fn alloc_tile(&mut self) -> Res<Option<Slot>> {
        loop {
            if let Some(s) = self.pool.alloc() {
                return Ok(Some(s));
            }
            if self.pool.pending_pages() > 0 || !self.add_slab()? {
                return Ok(None);
            }
        }
    }

    /// Allocates `n` primary command buffers.
    pub fn command_buffers(&self, n: u32) -> Res<Vec<vk::CommandBuffer>> {
        let info = vk::CommandBufferAllocateInfo::default().command_pool(self.cmd_pool).command_buffer_count(n);
        // SAFETY: valid allocate info; freed with the pool.
        Ok(unsafe { self.dev.device.allocate_command_buffers(&info)? })
    }

    /// Begins one-time recording of `cb` (reset first).
    pub fn begin(&self, cb: vk::CommandBuffer) -> Res<()> {
        let d = &self.dev.device;
        // SAFETY: `cb` is from this pool (resettable) and not pending (its last submission retired: caller).
        unsafe {
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        }
        Ok(())
    }

    /// Ends recording.
    pub fn end(&self, cb: vk::CommandBuffer) -> Res<()> {
        // SAFETY: `cb` is recording.
        unsafe { self.dev.device.end_command_buffer(cb)? };
        Ok(())
    }

    /// Submits `cbs` on `queue` through the `Submitter` that signals `signal` (`MAIN` on the work queue, `AUX` on the
    /// async queue), waiting `waits` (each timeline at `ALL_COMMANDS` unless overridden in `stages`) and signalling
    /// the next value of `signal` at `ALL_COMMANDS`; returns that value.
    pub fn submit(&mut self, queue: vk::Queue, cbs: &[vk::CommandBuffer], waits: &RetireAt, stages: &[(QueueId, vk::PipelineStageFlags2)], signal: QueueId) -> Res<u64> {
        let point = Point { queue: signal, value: self.peek(signal) };
        let sub = match signal {
            MAIN => &mut self.main_sub,
            AUX => self.aux_sub.as_mut().ok_or("no async queue for an AUX submit")?,
            _ => return Err("work never signals a bind timeline".into()),
        };
        if sub.queue() != queue {
            return Err("submit queue differs from the queue of the signalled timeline".into());
        }
        // SAFETY: executable command buffers of this device; live semaphores; `point.value` is the next value of its
        // timeline (strictly increasing, only this thread submits); every stage mask is a graphics/compute stage of
        // the main family, which both queues belong to.
        unsafe { sub.submit_with_stages(cbs, waits, stages, point)? };
        Ok(self.claim(signal))
    }

    /// A host-visible readback / host bank buffer.
    pub fn host_buffer(&self, bytes: u64, usage: vk::BufferUsageFlags) -> Res<BoundBuffer> {
        let b = BoundBuffer::with_usage(self.dev, bytes, self.host_type, usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)?;
        if b.ptr.is_null() {
            // SAFETY: never used.
            unsafe { b.destroy(self.dev) };
            return Err("host buffer not mapped".into());
        }
        Ok(b)
    }

    /// Unbinds every page still bound, waits for it and frees everything. The pool must then be empty.
    pub fn destroy(mut self, bound_pages: &[(u32, u32)]) -> Res<()> {
        for &(first, n) in bound_pages {
            if n > 0 && !self.map_pages(first, n, false)? {
                return Err("shutdown unbind refused".into());
            }
        }
        self.idle()?;
        let leaked = self.pool.total_pages() - self.pool.free_pages();
        let d = &self.dev.device;
        // SAFETY: the device is idle for everything created here; each object is destroyed once.
        unsafe {
            d.destroy_command_pool(self.cmd_pool, None);
            self.window.destroy(self.dev);
            for s in self.slabs.drain(..) {
                s.destroy(self.dev);
            }
            for t in self.tl {
                t.destroy(self.dev);
            }
        }
        if leaked > 0 {
            return Err(format!("{leaked} pool pages still live or pending at shutdown").into());
        }
        Ok(())
    }
}

/// Reads `len` bytes at `off` of a mapped host buffer (range checked against `buf.bytes`).
///
/// # Safety
/// - `buf` is live and persistently mapped (`buf.ptr` valid for `buf.bytes` bytes) for the borrow's lifetime.
/// - Every byte of the range is initialized: written by the host, or by a GPU copy into it.
/// - Every GPU write to the range was made available to the host (`… → HOST / HOST_READ` barrier recorded after it)
///   and its submission has completed (the caller waited for, or polled, its timeline value).
/// - Nothing writes the range (no host write, no pending or new submission writing it) while the slice is borrowed.
pub unsafe fn read(buf: &BoundBuffer, off: u64, len: usize) -> Res<&[u8]> {
    if off.checked_add(len as u64).is_none_or(|e| e > buf.bytes) {
        return Err("readback range outside the buffer".into());
    }
    // SAFETY: in bounds of the mapping (checked above); initialized, visible and unaliased by the caller's contract.
    Ok(unsafe { std::slice::from_raw_parts(buf.ptr.add(off as usize), len) })
}
