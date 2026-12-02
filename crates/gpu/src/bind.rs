//! `biscuit_mem::remap::BindQueue` over `vkQueueBindSparse`.
//!
//! One binder serves one sparse window. It submits on the device's work queue by default. Binds are ordered against
//! work and against each other only through timeline waits, on any queue (`vkQueueBindSparse` has no implicit order
//! with `vkQueueSubmit` or other binds), so binds signal a dedicated bind timeline (`set_bind_timeline`) that no submit
//! signals, and `Remap` chains each bind to the previous one. A separate queue (`Device::bind_queue`, via
//! `set_queue`) is otherwise the same; on the AMD driver
//! tested (25.10.30.02) that configuration returned rare wrong reads (spec 06 §6), so it is opt-in. It holds non-owning handles (window buffer, slab memories, queue timelines);
//! the owners destroy those, after the GPU is done with them. A bind waits on timeline values and signals one, the
//! way a submit does, so Part B's epochs are ordinary timeline points. It never blocks.

use crate::device::{Device, DeviceOwner};
use crate::memory::{SparseWindow, WINDOW_PAGE};
use ash::vk;
use biscuit_mem::page::GuestPage;
use biscuit_mem::remap::{BindBatch, BindError, BindQueue};
use biscuit_mem::timeline::{MAX_QUEUES, Point, QueueId, RetireAt};
use std::sync::Arc;

/// Sparse-bind submitter for one window.
pub struct SparseBinder {
    _owner: Arc<DeviceOwner>,
    device: ash::Device,
    queue: vk::Queue,
    window: vk::Buffer,
    first_page: u32,
    window_pages: u32,
    slabs: Vec<(vk::DeviceMemory, u64)>,
    timelines: [vk::Semaphore; MAX_QUEUES],
    bind_timeline: Option<QueueId>,
}

impl SparseBinder {
    /// A binder for `window`, whose byte 0 is guest page `first_page`.
    pub fn new(dev: &Device, window: &SparseWindow, first_page: GuestPage) -> Self {
        Self {
            _owner: dev.owner.clone(),
            device: dev.device.clone(),
            queue: dev.queue,
            window: window.buffer,
            first_page: first_page.number(),
            window_pages: (window.bytes / WINDOW_PAGE) as u32,
            slabs: Vec::new(),
            timelines: [vk::Semaphore::null(); MAX_QUEUES],
            bind_timeline: None,
        }
    }

    /// Submits binds on `queue` instead of the work queue (it must support sparse binding), e.g. `Device::bind_queue`.
    pub fn set_queue(&mut self, queue: vk::Queue) {
        self.queue = queue;
    }

    /// Registers slab `id` (the id `PagePool::add_slab` returned) with its memory and size in bytes.
    pub fn set_slab(&mut self, id: u16, memory: vk::DeviceMemory, bytes: u64) {
        let id = usize::from(id);
        if self.slabs.len() <= id {
            self.slabs.resize(id + 1, (vk::DeviceMemory::null(), 0));
        }
        self.slabs[id] = (memory, bytes);
    }

    /// Registers the timeline semaphore of `queue`.
    pub fn set_timeline(&mut self, queue: QueueId, semaphore: vk::Semaphore) {
        self.timelines[queue.index()] = semaphore;
    }

    /// Registers the bind timeline: the only one binds signal. Binds alone may signal it (never a `vkQueueSubmit`).
    pub fn set_bind_timeline(&mut self, queue: QueueId, semaphore: vk::Semaphore) {
        self.set_timeline(queue, semaphore);
        self.bind_timeline = Some(queue);
    }
}

fn map_err(e: vk::Result) -> BindError {
    match e {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => BindError::OutOfMemory,
        _ => BindError::DeviceLost,
    }
}

impl BindQueue for SparseBinder {
    fn enqueue(&mut self, batch: &BindBatch, waits: &RetireAt, signal: Point) -> Result<(), BindError> {
        let mut binds = Vec::with_capacity(batch.ranges.len());
        if Some(signal.queue) != self.bind_timeline {
            return Err(BindError::Invalid("signal not on the bind timeline"));
        }
        for r in &batch.ranges {
            if r.pages == 0 {
                return Err(BindError::Invalid("empty range"));
            }
            let first = r.page.number().checked_sub(self.first_page).ok_or(BindError::Invalid("page below the window"))?;
            if u64::from(first) + u64::from(r.pages) > u64::from(self.window_pages) {
                return Err(BindError::Invalid("range beyond the window"));
            }
            // Fits: both are below window_pages (u32) times 64 KiB.
            let size = u64::from(r.pages) * WINDOW_PAGE;
            let b = vk::SparseMemoryBind::default().resource_offset(u64::from(first) * WINDOW_PAGE).size(size);
            binds.push(match r.slot {
                Some(s) => {
                    let (memory, bytes) = self.slabs.get(usize::from(s.slab())).copied().filter(|(m, _)| *m != vk::DeviceMemory::null()).ok_or(BindError::Invalid("slab not registered"))?;
                    if s.offset().checked_add(size).is_none_or(|end| end > bytes) {
                        return Err(BindError::Invalid("range beyond the slab"));
                    }
                    b.memory(memory).memory_offset(s.offset())
                }
                None => b,
            });
        }
        let (mut wait_sems, mut wait_vals) = (Vec::new(), Vec::new());
        for (q, sem) in self.timelines.iter().enumerate() {
            let Some(id) = u8::try_from(q).ok().and_then(QueueId::new) else { continue };
            let v = waits.value(id);
            if v > 0 {
                if *sem == vk::Semaphore::null() {
                    return Err(BindError::Invalid("wait on a queue with no timeline"));
                }
                wait_sems.push(*sem);
                wait_vals.push(v);
            }
        }
        let signal_sem = self.timelines[signal.queue.index()];
        if signal_sem == vk::Semaphore::null() {
            return Err(BindError::Invalid("signal on a queue with no timeline"));
        }
        let (sig_sems, sig_vals) = ([signal_sem], [signal.value]);
        let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(self.window).binds(&binds)];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals).signal_semaphore_values(&sig_vals);
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(&wait_sems)
            .buffer_binds(&buffer_binds)
            .signal_semaphores(&sig_sems)
            .push_next(&mut tl);
        // SAFETY: the queue supports sparse binding (device selection); the window, slab memories and semaphores are
        // live and owned by the caller; every offset is 64 KiB-aligned and inside its object (checked above).
        unsafe { self.device.queue_bind_sparse(self.queue, &[info], vk::Fence::null()) }.map_err(map_err)
    }
}
