//! Work submission with the I3 wait (spec 08 section 6): a submission waits on the GPU for the merged bind-timeline
//! values of every page it touches (`biscuit_frame::track::Batch::wait`) and signals its queue's timeline. A
//! submitter is bound to one queue and one queue timeline at construction and refuses to signal any other, so work
//! can never signal the bind timeline (specs 06, 07: only binds signal it). Nothing here blocks (I9):
//! [`Submitter::completed`] polls the timelines for slot and page retirement.
//!
//! Slice 4.5 (audit P1-9): any queue ([`Submitter::with_queue`]), per-timeline wait stage masks
//! ([`Submitter::submit_with_stages`]), and no heap allocation per submit (waits live in a `MAX_QUEUES` array, the
//! command-buffer infos in a scratch vector reused across submits).
//!
//! Slice 5 (spec 15 §5): [`Submitter::submit_frame`] adds one binary wait (the swapchain acquire semaphore at its
//! stage) and one binary signal (the image's present semaphore) to the same single batch, still without allocating.
//! With the `fault-injection` feature, [`Submitter::plant_wsi_semaphore`] drops the acquire wait (`--plant-wsi-semaphore`,
//! Gate 5 check 13: VVL / SyncVal must report it).
//!
//! Slice 7 (spec 19 G4, G5): a submitter knows its queue family ([`Submitter::family`]) for ownership transfers, and
//! [`Submitter::submit_segments`] submits one guest list's host segments in one batch with the submitter's own
//! [`alias_barrier`] command buffer placed before each flagged segment ([`Submitter::prepare_segments`] records it).

use crate::device::{Device, DeviceOwner, Error, Result};
use crate::wsi::WsiSync;
use ash::vk;
use biscuit_mem::timeline::{Completed, MAX_QUEUES, Point, QueueId, RetireAt};
use std::sync::Arc;

/// Submits command buffers on one queue with timeline waits and one timeline signal, on that queue's own timeline.
pub struct Submitter {
    _owner: Arc<DeviceOwner>,
    device: ash::Device,
    queue: vk::Queue,
    queue_id: QueueId,
    /// Family of `queue` (`QUEUE_FAMILY_IGNORED` when `dev` does not know the queue).
    family: u32,
    /// Command pool of `family` and its one [`alias_barrier`] buffer (simultaneous use), once prepared.
    segments: Option<(vk::CommandPool, vk::CommandBuffer)>,
    timelines: [vk::Semaphore; MAX_QUEUES],
    cbs: Vec<vk::CommandBufferSubmitInfo<'static>>,
    /// `--plant-wsi-semaphore`: `submit_frame` omits the acquire wait.
    #[cfg(feature = "fault-injection")]
    plant_wsi: bool,
}

// SAFETY: every field is a handle, a function table or plain data; `CommandBufferSubmitInfo` holds a raw `p_next`
// pointer that is always null here (only command-buffer handles are stored). Queue use is externally synchronized
// by `&mut self` on every submit.
unsafe impl Send for Submitter {}
// SAFETY: as above; `&self` methods only read handles and query semaphores (no external synchronization needed);
// the scratch vector is touched only through `&mut self`.
unsafe impl Sync for Submitter {}

impl Submitter {
    /// Submits on the device's work queue, whose timeline is `queue_id`: the only timeline `submit` signals.
    pub fn new(dev: &Device, queue_id: QueueId) -> Self {
        Self::with_queue(dev, dev.queue, queue_id)
    }

    /// Submits on `queue` (any queue of `dev`: `async_queue`, `dedicated_compute`, ...), signalling only `queue_id`.
    pub fn with_queue(dev: &Device, queue: vk::Queue, queue_id: QueueId) -> Self {
        Self {
            _owner: dev.owner.clone(),
            device: dev.device.clone(),
            queue,
            queue_id,
            family: dev.family_of(queue).unwrap_or(vk::QUEUE_FAMILY_IGNORED),
            segments: None,
            timelines: [vk::Semaphore::null(); MAX_QUEUES],
            cbs: Vec::with_capacity(4),
            #[cfg(feature = "fault-injection")]
            plant_wsi: false,
        }
    }

    /// `--plant-wsi-semaphore` (spec 15 §7 check 13; feature `fault-injection`): while set, `submit_frame` omits the
    /// acquire-semaphore wait, so the frame writes the swapchain image unordered against the acquire and the acquire
    /// semaphore is never waited. VVL / SyncVal must report it.
    #[cfg(feature = "fault-injection")]
    pub fn plant_wsi_semaphore(&mut self, on: bool) {
        self.plant_wsi = on;
    }

    /// The timeline this submitter signals.
    pub fn queue_id(&self) -> QueueId {
        self.queue_id
    }

    /// The queue this submitter submits on.
    pub fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// The queue family of [`Submitter::queue`] (the source or destination family of an ownership transfer), or
    /// `QUEUE_FAMILY_IGNORED` for a queue its device did not hand out (`biscuit_gpu::qfot` then refuses it).
    pub fn family(&self) -> u32 {
        self.family
    }

    /// Records this submitter's [`alias_barrier`] command buffer (`SIMULTANEOUS_USE`, so one buffer may sit before
    /// several segments of one batch and stay pending across batches), from a pool of its own family. Idempotent; not
    /// for the submit path. Dropping the submitter then waits for its queue to go idle before freeing the pool
    /// (teardown only; the queue is externally synchronized by the caller, as for every submit).
    pub fn prepare_segments(&mut self) -> Result<()> {
        if self.segments.is_some() {
            return Ok(());
        }
        if self.family == vk::QUEUE_FAMILY_IGNORED {
            return Err(Error::Invalid("segments need a queue of a known family"));
        }
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(self.family);
        // SAFETY: valid create info; destroyed in `Drop` or below.
        let pool = unsafe { self.device.create_command_pool(&info, None)? };
        let alloc = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
        // SAFETY: `pool` is live; the buffer is recorded once, outside any render pass, and freed with the pool.
        let recorded = unsafe {
            self.device.allocate_command_buffers(&alloc).and_then(|cbs| {
                let cb = cbs[0];
                self.device.begin_command_buffer(cb, &begin)?;
                alias_barrier(&self.device, cb);
                self.device.end_command_buffer(cb)?;
                Ok(cb)
            })
        };
        match recorded {
            Ok(cb) => {
                self.segments = Some((pool, cb));
                Ok(())
            }
            Err(e) => {
                // SAFETY: nothing from `pool` was submitted.
                unsafe { self.device.destroy_command_pool(pool, None) };
                Err(e.into())
            }
        }
    }

    /// One guest list execution (spec 19 G5, D3): one `vkQueueSubmit2` batch of `pre` (upload copies, acquire halves),
    /// then `segments` in list order with this submitter's [`alias_barrier`] buffer before each segment whose index is
    /// in `barrier_before` (strictly increasing, in range). Waits and the signal as [`Submitter::submit_with_stages`].
    /// No heap allocation after warm-up, no CPU wait.
    ///
    /// # Safety
    /// As [`Submitter::submit_with_stages`]; every buffer of `pre` and `segments` was allocated for this submitter's
    /// family and ends outside any render pass instance.
    pub unsafe fn submit_segments(
        &mut self,
        pre: &[vk::CommandBuffer],
        segments: &[vk::CommandBuffer],
        barrier_before: &[u32],
        waits: &RetireAt,
        stages: &[(QueueId, vk::PipelineStageFlags2)],
        signal: Point,
    ) -> Result<()> {
        let sorted = barrier_before.windows(2).all(|w| w[0] < w[1]) && barrier_before.last().is_none_or(|&i| (i as usize) < segments.len());
        if !sorted {
            return Err(Error::Invalid("barrier_before must be strictly increasing segment indices"));
        }
        let barrier = match (self.segments, barrier_before.is_empty()) {
            (Some((_, cb)), _) => cb,
            (None, true) => vk::CommandBuffer::null(),
            (None, false) => return Err(Error::Invalid("segment barriers need prepare_segments")),
        };
        self.cbs.clear();
        self.cbs.extend(pre.iter().map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb)));
        let mut flagged = barrier_before.iter().peekable();
        for (i, &cb) in segments.iter().enumerate() {
            if flagged.next_if(|&&f| f as usize == i).is_some() {
                self.cbs.push(vk::CommandBufferSubmitInfo::default().command_buffer(barrier));
            }
            self.cbs.push(vk::CommandBufferSubmitInfo::default().command_buffer(cb));
        }
        // SAFETY: caller contract.
        unsafe { self.submit_prepared(waits, stages, signal, None) }
    }

    /// Registers the timeline semaphore of `queue` (the work timeline, the bind timeline, ...).
    pub fn set_timeline(&mut self, queue: QueueId, semaphore: vk::Semaphore) {
        self.timelines[queue.index()] = semaphore;
    }

    /// Submits `cbs`, waiting (on the GPU, at all stages) for `waits` and signalling `signal`, which must be on this
    /// submitter's own timeline (`Invalid` otherwise). Claim `signal.value` from its timeline only after this returns `Ok`.
    ///
    /// # Safety
    /// `cbs` are executable command buffers of this device; registered semaphores are live; `signal.value` exceeds
    /// every value already signalled or pending on its timeline.
    pub unsafe fn submit(&mut self, cbs: &[vk::CommandBuffer], waits: &RetireAt, signal: Point) -> Result<()> {
        // SAFETY: caller contract.
        unsafe { self.submit_with_stages(cbs, waits, &[], signal) }
    }

    /// As [`Submitter::submit`], waiting each timeline in `stages` at its stage mask instead of `ALL_COMMANDS` (e.g.
    /// `COPY | FRAGMENT_SHADER` for a draw that samples what an async queue copied). The signal is at `ALL_COMMANDS`.
    ///
    /// # Safety
    /// As [`Submitter::submit`]; every stage mask is supported by this submitter's queue.
    pub unsafe fn submit_with_stages(&mut self, cbs: &[vk::CommandBuffer], waits: &RetireAt, stages: &[(QueueId, vk::PipelineStageFlags2)], signal: Point) -> Result<()> {
        // SAFETY: caller contract.
        unsafe { self.submit_inner(cbs, waits, stages, signal, None) }
    }

    /// As [`Submitter::submit_with_stages`], plus the swapchain frame's binary semaphores (spec 15 §5): one more wait,
    /// `wsi.acquire` at `wsi.acquire_stage`, and one more signal, `wsi.present` (at `ALL_COMMANDS`, with the timeline).
    /// One batch, no heap allocation after warm-up. Report `signal` with `Swapchain::submitted` after `Ok`.
    ///
    /// # Safety
    /// As [`Submitter::submit_with_stages`]; `wsi` comes from a frame of a live swapchain of this device, acquired and
    /// not yet submitted (the acquire semaphore has a pending signal, the present semaphore is unsignalled with no
    /// pending wait), and this submitter's queue is the device's presenting main queue.
    pub unsafe fn submit_frame(&mut self, cbs: &[vk::CommandBuffer], waits: &RetireAt, stages: &[(QueueId, vk::PipelineStageFlags2)], signal: Point, wsi: WsiSync) -> Result<()> {
        if wsi.acquire == vk::Semaphore::null() || wsi.present == vk::Semaphore::null() || wsi.acquire_stage.is_empty() {
            return Err(Error::Invalid("frame submit needs both WSI semaphores and an acquire stage"));
        }
        // SAFETY: caller contract.
        unsafe { self.submit_inner(cbs, waits, stages, signal, Some(wsi)) }
    }

    /// One `vkQueueSubmit2` batch: the listed timeline waits (+ the acquire wait), the command buffers, the timeline
    /// signal (+ the present signal).
    ///
    /// # Safety
    /// As [`Submitter::submit_frame`] (with `wsi`) or [`Submitter::submit_with_stages`] (without).
    unsafe fn submit_inner(&mut self, cbs: &[vk::CommandBuffer], waits: &RetireAt, stages: &[(QueueId, vk::PipelineStageFlags2)], signal: Point, wsi: Option<WsiSync>) -> Result<()> {
        self.cbs.clear();
        self.cbs.extend(cbs.iter().map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb)));
        // SAFETY: caller contract.
        unsafe { self.submit_prepared(waits, stages, signal, wsi) }
    }

    /// [`Submitter::submit_inner`] over the command buffers already in `self.cbs`.
    ///
    /// # Safety
    /// As [`Submitter::submit_inner`], for the buffers in `self.cbs`.
    unsafe fn submit_prepared(&mut self, waits: &RetireAt, stages: &[(QueueId, vk::PipelineStageFlags2)], signal: Point, wsi: Option<WsiSync>) -> Result<()> {
        if signal.queue != self.queue_id {
            return Err(Error::Invalid("signal on foreign queue timeline"));
        }
        let mut wait = [vk::SemaphoreSubmitInfo::default(); MAX_QUEUES + 1];
        let mut n = 0;
        for (i, sem) in self.timelines.iter().enumerate() {
            let Some(q) = u8::try_from(i).ok().and_then(QueueId::new) else { continue };
            let v = waits.value(q);
            if v == 0 {
                continue;
            }
            if *sem == vk::Semaphore::null() {
                return Err(Error::Invalid("wait on a queue with no timeline"));
            }
            let stage = stages.iter().find(|(s, _)| *s == q).map_or(vk::PipelineStageFlags2::ALL_COMMANDS, |(_, s)| *s);
            wait[n] = vk::SemaphoreSubmitInfo::default().semaphore(*sem).value(v).stage_mask(stage);
            n += 1;
        }
        let sig = self.timelines[signal.queue.index()];
        if sig == vk::Semaphore::null() {
            return Err(Error::Invalid("signal on a queue with no timeline"));
        }
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let mut signals = [vk::SemaphoreSubmitInfo::default().semaphore(sig).value(signal.value).stage_mask(all), vk::SemaphoreSubmitInfo::default()];
        let mut m = 1;
        if let Some(w) = wsi {
            #[cfg(feature = "fault-injection")]
            let skip = self.plant_wsi;
            #[cfg(not(feature = "fault-injection"))]
            let skip = false;
            if !skip {
                // Binary semaphores: the value is ignored.
                wait[n] = vk::SemaphoreSubmitInfo::default().semaphore(w.acquire).stage_mask(w.acquire_stage);
                n += 1;
            }
            signals[1] = vk::SemaphoreSubmitInfo::default().semaphore(w.present).stage_mask(all);
            m = 2;
        }
        let info = vk::SubmitInfo2::default().wait_semaphore_infos(&wait[..n]).command_buffer_infos(&self.cbs).signal_semaphore_infos(&signals[..m]);
        // SAFETY: caller contract; synchronization2 is enabled at device creation; every array outlives the call.
        unsafe { self.device.queue_submit2(self.queue, &[info], vk::Fence::null())? };
        Ok(())
    }

    /// Completed values of every registered timeline. A query, never a wait.
    pub fn completed(&self) -> Result<Completed> {
        let mut done = Completed::default();
        for (i, sem) in self.timelines.iter().enumerate() {
            let Some(q) = u8::try_from(i).ok().and_then(QueueId::new) else { continue };
            if *sem != vk::Semaphore::null() {
                // SAFETY: registered live timeline semaphore.
                done.observe(q, unsafe { self.device.get_semaphore_counter_value(*sem)? });
            }
        }
        Ok(done)
    }
}

impl Drop for Submitter {
    /// Frees the segment pool, once the queue is idle (its barrier buffer may still be pending). Teardown only.
    fn drop(&mut self) {
        if let Some((pool, _)) = self.segments.take() {
            // SAFETY: the caller externally synchronizes the queue (as for every submit); after the idle wait no
            // buffer of `pool` is pending.
            unsafe {
                let _ = self.device.queue_wait_idle(self.queue);
                self.device.destroy_command_pool(pool, None);
            }
        }
    }
}

/// The I10 barrier (`DrawSync::barrier` or the guest's barrier): all prior memory writes made available and visible
/// to all later accesses. Record it outside a render pass instance (dynamic rendering included).
///
/// # Safety
/// `cb` is a recording command buffer of `device`, outside any render pass instance.
pub unsafe fn alias_barrier(device: &ash::Device, cb: vk::CommandBuffer) {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(all)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(all)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: caller contract; synchronization2 is enabled.
    unsafe { device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
}
