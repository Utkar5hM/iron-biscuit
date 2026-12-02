//! Work submission with the I3 wait (spec 08 section 6): a submission waits on the GPU for the merged bind-timeline
//! values of every page it touches (`biscuit_frame::track::Batch::wait`) and signals its queue's timeline. A
//! submitter is bound to one queue timeline at construction and refuses to signal any other, so work can never signal
//! the bind timeline (specs 06, 07: only binds signal it). Nothing here blocks (I9): [`Submitter::completed`] polls
//! the timelines for slot and page retirement.

use crate::device::{Device, DeviceOwner, Error, Result};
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
}

impl Submitter {
    /// Submits on the device's work queue, whose timeline is `queue_id`: the only timeline `submit` signals.
    pub fn new(dev: &Device, queue_id: QueueId) -> Self {
        Self { _owner: dev.owner.clone(), device: dev.device.clone(), queue: dev.queue, queue_id, timelines: [vk::Semaphore::null(); MAX_QUEUES] }
    }

    /// The timeline this submitter signals.
    pub fn queue_id(&self) -> QueueId {
        self.queue_id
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
    pub unsafe fn submit(&self, cbs: &[vk::CommandBuffer], waits: &RetireAt, signal: Point) -> Result<()> {
        if signal.queue != self.queue_id {
            return Err(Error::Invalid("signal on foreign queue timeline"));
        }
        let mut wait = Vec::new();
        for (i, sem) in self.timelines.iter().enumerate() {
            let Some(q) = u8::try_from(i).ok().and_then(QueueId::new) else { continue };
            let v = waits.value(q);
            if v == 0 {
                continue;
            }
            if *sem == vk::Semaphore::null() {
                return Err(Error::Invalid("wait on a queue with no timeline"));
            }
            wait.push(vk::SemaphoreSubmitInfo::default().semaphore(*sem).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        let sig = self.timelines[signal.queue.index()];
        if sig == vk::Semaphore::null() {
            return Err(Error::Invalid("signal on a queue with no timeline"));
        }
        let signal = [vk::SemaphoreSubmitInfo::default().semaphore(sig).value(signal.value).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let cbs: Vec<_> = cbs.iter().map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb)).collect();
        let info = vk::SubmitInfo2::default().wait_semaphore_infos(&wait).command_buffer_infos(&cbs).signal_semaphore_infos(&signal);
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
