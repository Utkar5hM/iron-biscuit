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
        self.cbs.clear();
        self.cbs.extend(cbs.iter().map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb)));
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
