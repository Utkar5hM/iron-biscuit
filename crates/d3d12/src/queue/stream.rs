//! The frontend side of storage streaming (spec 21 S7, L3, L4): [`Lanes`] implements `biscuit_gpu::StreamSink` over
//! the installed runtime. The two storage lanes are owner queues of their own (lane T takes the queue id spec 19 D6
//! reserved for the async stream, lane C one guest id), on the host queues of the guest COPY and COMPUTE picks, so
//! every submit is serialized by the owner lock like any other.
//!
//! A lane submission is the fifth taker of that lock: poll, apply the queued window binds, merge the batch's writes as
//! one recorded list of the lane, submit the release halves of every ownership transfer on a queue of the source
//! family, then the storage command buffers after the acquire halves (and the first-use layout of images nothing has
//! used). Every wait is a timeline wait.
//!
//! Errors (spec 21 T1): a failed Vulkan call keeps its exact result. Only `VK_ERROR_DEVICE_LOST` is device loss, and
//! [`Lanes`] latches it on the runtime (`Watch::lose`, the one latch fences read too) before the observing call
//! returns; every other failure, and a runtime broken by an earlier one, is a refusal that submitted nothing and
//! leaves earlier lane points to complete. A refused fence signal still publishes its value behind those points.

use super::*;
use biscuit_frame::track::Use as PageUse;
use biscuit_gpu::{Place as SinkPlace, SinkError, SinkWrite, StreamSink};
use biscuit_gpu::Lane;
use crate::com::Com;
use crate::sync::Fence;

/// Lane T's queue id (spec 19 D6's async stream id).
const LANE_T: QueueId = match QueueId::new(6) {
    Some(q) => q,
    None => QueueId::MAIN,
};
/// Lane C's queue id.
const LANE_C: QueueId = match QueueId::new(5) {
    Some(q) => q,
    None => QueueId::MAIN,
};

const fn lane_id(lane: Lane) -> QueueId {
    match lane {
        Lane::Transfer => LANE_T,
        Lane::Compute => LANE_C,
    }
}

#[cfg(feature = "fault-injection")]
mod plant {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    static ARMED: AtomicBool = AtomicBool::new(false);
    static DROPPED: AtomicU64 = AtomicU64::new(0);

    /// `--plant-qfot-drop-release` of the Slice 8 gate: while armed, a storage lane submission records no release half
    /// (its acquire halves and waits stay). Arming resets the count.
    pub fn arm_drop_storage_release(on: bool) {
        if on {
            DROPPED.store(0, Ordering::Relaxed);
        }
        ARMED.store(on, Ordering::Release);
    }

    /// Release halves dropped since the plant was armed.
    pub fn dropped_storage_releases() -> u64 {
        DROPPED.load(Ordering::Relaxed)
    }

    pub(super) fn drops(n: usize) -> bool {
        let armed = ARMED.load(Ordering::Acquire);
        if armed {
            DROPPED.fetch_add(n as u64, Ordering::Relaxed);
        }
        armed
    }
}
#[cfg(feature = "fault-injection")]
pub use plant::{arm_drop_storage_release, dropped_storage_releases};

/// Every subresource of a texture, staying in `GENERAL`.
pub(super) fn image_range(t: &Texture) -> QfotRange {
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
pub(super) fn init_image(d: &ash::Device, cb: vk::CommandBuffer, t: &Texture) {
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

impl Owner {
    fn lane_index(&self, lane: Lane) -> Option<usize> {
        self.queues.iter().position(|q| q.id == lane_id(lane))
    }

    /// Creates the two lane queues once.
    pub(crate) fn ensure_lanes(&mut self, rt: &Runtime) -> Result<(), Hresult> {
        for lane in [Lane::Transfer, Lane::Compute] {
            if self.lane_index(lane).is_none() {
                self.new_queue(rt, lane.guest_queue(), lane_id(lane))?;
            }
        }
        Ok(())
    }

    /// Submits the lane batch `cbs` writing `writes` (spec 21 L4). Nothing reaches the GPU on a refusal before the
    /// release halves. A failed submit returns its exact Vulkan error.
    fn stream_submit(&mut self, rt: &Runtime, lane: Lane, cbs: &[vk::CommandBuffer], writes: &[SinkWrite]) -> Result<Point, SinkError> {
        let _submit = Section::enter(Section::SUBMIT, &rt.stats);
        self.poll(rt);
        if rt.watch.lost() {
            return Err(SinkError::DeviceLost);
        }
        if self.broken {
            return Err(SinkError::Refused("the runtime is broken"));
        }
        let qi = self.lane_index(lane).ok_or(SinkError::Refused("no lane queue"))?;
        let (qid, family) = (self.queues[qi].id, self.queues[qi].family);
        // A destination heap may have no memory behind it yet: its bind applies at this boundary.
        let blocked = {
            let mut b = rt.xmem.boundary(MAX_RUN);
            self.apply_binds(rt, &mut b).ok_or(SinkError::Refused("a window bind failed"))?
        };
        self.up.clear();
        let mut imgs: Vec<&Texture> = Vec::new();
        for w in writes {
            match *w {
                SinkWrite::Buffer { resource: handle, offset, len } => {
                    // SAFETY: `place` validated the handle; the guest keeps it alive until the request completes.
                    let r = unsafe { resource(rt, handle) }?;
                    if blocked {
                        return Err(SinkError::Refused("a window bind is deferred"));
                    }
                    self.up.record(&[PageUse::write(r.va + offset, len)], &rt.aliases).map_err(|_| SinkError::Refused("destination range"))?;
                }
                SinkWrite::Image { resource: handle, .. } => {
                    // SAFETY: as above.
                    let t = unsafe { resource(rt, handle) }?.texture().ok_or(SinkError::Refused("not a texture"))?;
                    if !imgs.iter().any(|x| x.id == t.id) {
                        imgs.push(t);
                    }
                }
            }
        }
        let batch = self.writers.merge_recorded(qid, family as u8, &[&self.up], &self.table, &self.remap, &rt.aliases, &self.families, |_, _| false, &mut self.merge);
        if self.merge.refused(0) {
            return Err(SinkError::Refused("destination pages are in flight"));
        }
        // The lane buffers are ordered inside by their own barriers: one alias barrier ahead of them covers the rest.
        let barriers: &[u32] = if self.merge.syncs.iter().any(|s| s.result == Ok(DrawSync { barrier: true })) { &[0] } else { &[] };
        let mut waits = batch.wait(&self.remap);
        let mut xf: Vec<(u8, Qfot, RetireAt)> = Vec::new();
        let mut xf_pages: Vec<PageSpan> = Vec::new();
        for t in &self.merge.transfers {
            let (x, span) = page_qfot(rt, self.first_page, t).ok_or(SinkError::Refused("page transfer"))?;
            xf.push(x);
            xf_pages.push(span);
        }
        let mut xf_imgs: Vec<u32> = Vec::new();
        for t in &imgs {
            let users = self.img_users.get(t.id as usize).copied().unwrap_or(RetireAt::NOW);
            waits = waits.merge(users);
            if t.initialized.load(Ordering::Acquire)
                && let Ok(Some(tr)) = self.families.image_transfer(t.id, family as u8, users)
            {
                let qf = Qfot::new(image_range(t), u32::from(tr.from), family).map_err(|_| SinkError::Refused("image transfer"))?;
                xf.push((tr.from, qf, users));
                xf_imgs.push(t.id);
            }
        }
        #[cfg(feature = "fault-injection")]
        let dropped = !xf.is_empty() && plant::drops(xf.len());
        #[cfg(not(feature = "fault-injection"))]
        let dropped = false;
        let rel = if dropped {
            // The planted fault: the releases are never recorded, their waits stay.
            waits = xf.iter().fold(waits, |w, x| w.merge(x.2));
            Vec::new()
        } else {
            record_releases(&mut self.queues, rt, &xf).ok_or(SinkError::Refused("release halves"))?
        };
        let d = &rt.dev.device;
        let q = &mut self.queues[qi];
        let pre = q.cb(d);
        if let Some(pre) = pre {
            // SAFETY: `pre` is recording, outside rendering, for the lane's family.
            unsafe {
                for (_, qf, _) in &xf {
                    qf.acquire(&rt.dev, pre, DST);
                }
                for t in imgs.iter().filter(|t| !t.initialized.load(Ordering::Acquire)) {
                    init_image(d, pre, t);
                }
            }
        }
        // SAFETY: `pre` was begun by `cb`.
        let Some(pre) = pre.filter(|&pre| unsafe { d.end_command_buffer(pre) }.is_ok() || { q.spare.push(pre); false }) else {
            give_back(&mut self.queues, &rel);
            return Err(SinkError::Refused("acquire halves"));
        };
        let released = match submit_releases(&mut self.queues, &rel, &rt.watch) {
            Ok(r) => r,
            Err((sent, e)) => {
                self.queues[qi].spare.push(pre);
                if sent > 0 {
                    self.fail(rt);
                }
                return Err(e.into());
            }
        };
        let q = &mut self.queues[qi];
        let point = Point { queue: qid, value: q.tl.peek_next() };
        let all = waits.merge(released).merge(q.waits);
        // SAFETY: storage ended its buffers outside rendering and allocated them for the lane's family; timelines are
        // registered.
        if let Err(e) = unsafe { q.sub.submit_segments(&[pre], cbs, barriers, &all, &[], point) } {
            q.spare.push(pre);
            drop(batch);
            if !xf.is_empty() {
                self.roll_forward(rt, qi, &xf, &xf_pages, &xf_imgs, released);
            }
            // The exact error: a lost device must reach storage as loss, before it publishes anything (spec 21 T1).
            return Err(e.into());
        }
        q.tl.next_value();
        q.last = point;
        q.waits = RetireAt::NOW;
        q.retire(pre, point);
        batch.finish(point, &mut self.table);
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
        Stats::bump(&rt.stats.storage_submits);
        rt.stats.storage_transfers.fetch_add(xf.len() as u64, Ordering::Relaxed);
        Ok(point)
    }

    /// An empty lane C batch waiting for `after`: the one point a guest fence value can name. A failed submit returns
    /// its exact Vulkan error (an out-of-memory result is not device loss).
    fn stream_point(&mut self, rt: &Runtime, after: &RetireAt) -> Result<Point, SinkError> {
        let _submit = Section::enter(Section::SUBMIT, &rt.stats);
        self.poll(rt);
        if rt.watch.lost() {
            return Err(SinkError::DeviceLost);
        }
        let qi = self.lane_index(Lane::Compute).filter(|_| !self.broken).ok_or(SinkError::Refused("no lane queue, or the runtime is broken"))?;
        let q = &mut self.queues[qi];
        let all = after.merge(q.waits);
        let p = q.submit(&[], &all)?;
        q.waits = RetireAt::NOW;
        Ok(p)
    }
}

/// The resource behind a storage handle: a live resource of `rt`.
///
/// # Safety
/// `handle` is null or a live COM object pointer.
unsafe fn resource<'a>(rt: &Runtime, handle: u64) -> Result<&'a Res, SinkError> {
    // SAFETY: caller contract.
    let r = unsafe { Com::<Res>::from(handle as *mut c_void) }.ok_or(SinkError::Refused("not a resource"))?;
    if !std::ptr::eq(Arc::as_ptr(&r.body.rt), rt) {
        return Err(SinkError::Refused("a resource of another runtime"));
    }
    Ok(&r.body)
}

/// The storage sink of one installed runtime.
pub struct Lanes {
    rt: Arc<Runtime>,
}

impl Lanes {
    /// The sink over `rt`, whose lane queues exist.
    pub(crate) fn new(rt: Arc<Runtime>) -> Self {
        Self { rt }
    }

    /// Settles the result of a lane call (spec 21 T1). `VK_ERROR_DEVICE_LOST` latches the loss before the call
    /// returns, so [`StreamSink::lost`] and every later fence see it. Any other failure asks the timelines once: a
    /// loss another path of the frontend met first (which left the runtime broken) is reported as loss, and a failure
    /// on a live device stays what it is and latches nothing.
    fn settle<T>(&self, r: Result<T, SinkError>) -> Result<T, SinkError> {
        match r {
            Ok(v) => return Ok(v),
            Err(SinkError::DeviceLost) => self.rt.watch.lose(),
            Err(_) => drop(self.completed()),
        }
        if self.lost() { Err(SinkError::DeviceLost) } else { r }
    }

    /// Reports a refusal before publishing its fallback. With no recorder (a shutdown refusal), the queue has
    /// recorded the error and drained its own entries, so bind directly to their points without a lane submission.
    pub(crate) fn publish_fence(&self, fence: u64, value: u64, after: RetireAt, report: Option<&mut dyn FnMut(SinkError)>) {
        // SAFETY: guest contract: the fence named by `EnqueueSignal` is live until it was signalled.
        let Some(f) = (unsafe { Com::<Fence>::from(fence as *mut c_void) }).filter(|f| Arc::ptr_eq(&f.body.rt, &self.rt)) else {
            if let Some(report) = report {
                report(SinkError::Refused("not a fence of this runtime"));
            }
            return;
        };
        let sem = |q: QueueId| self.rt.timelines[q.index()].load(Ordering::Acquire);
        let Some(report) = report else {
            if self.lost() {
                f.body.core.lose();
            } else {
                f.body.core.signal_retired(value, after);
            }
            return;
        };
        let point = if self.lost() {
            Err(SinkError::DeviceLost)
        } else if after == RetireAt::NOW {
            Ok(Point { queue: QueueId::MAIN, value: 0 })
        } else {
            // A point even when `after` already retired, so a later queue Wait carries the lanes' writes.
            let p = lock(&self.rt.owner).stream_point(&self.rt, &after);
            self.settle(p)
        };
        f.body.core.publish(&self.rt.watch, value, after, point, sem, report);
    }
}

impl StreamSink for Lanes {
    fn device(&self) -> &Device {
        &self.rt.dev
    }

    fn place(&self, handle: u64) -> Result<SinkPlace, SinkError> {
        // SAFETY: guest contract: a destination is a live resource until its request completes.
        let r = unsafe { resource(&self.rt, handle) }?;
        match &r.kind {
            ResKind::Texture(t) => {
                let d = &t.image.desc;
                let spec = t.image.spec();
                let extent = vk::Extent3D { width: t.extent.width, height: t.extent.height, depth: spec.depth };
                let volume = spec.image_type == vk::ImageType::TYPE_3D;
                Ok(SinkPlace::Image { id: t.id, image: t.image.image, format: d.format, extent, mips: d.mips, layers: d.layers, volume, layout: vk::ImageLayout::GENERAL })
            }
            ResKind::Buffer => {
                let h = self.rt.host(r.va, r.bytes).ok_or(SinkError::Refused("unplaced buffer"))?;
                Ok(if h.window {
                    SinkPlace::Buffer { buffer: h.buffer, offset: h.offset, bda: h.bda, bytes: r.bytes }
                } else {
                    SinkPlace::Host { ptr: r.va as *mut u8, bytes: r.bytes }
                })
            }
        }
    }

    fn submit(&self, lane: Lane, cbs: &[vk::CommandBuffer], writes: &[SinkWrite]) -> Result<Point, SinkError> {
        // Nothing is submitted on a lost device: none of its points would complete.
        if self.lost() {
            return Err(SinkError::DeviceLost);
        }
        let r = lock(&self.rt.owner).stream_submit(&self.rt, lane, cbs, writes);
        self.settle(r)
    }

    fn fence(&self, fence: u64, value: u64, after: RetireAt) -> Result<(), SinkError> {
        let mut result = Ok(());
        self.publish_fence(fence, value, after, Some(&mut |e| result = Err(e)));
        result
    }

    fn completed(&self) -> Completed {
        self.rt.timeline_values()
    }

    fn lost(&self) -> bool {
        self.rt.watch.lost()
    }
}
