//! `biscuit_mem::remap::BindQueue` over `vkQueueBindSparse`, plus sparse texture binds ([`SparseBinder::bind_image`],
//! spec 12 §8) from the same slab registry and bind timeline.
//!
//! One binder serves one sparse window (and any number of sparse texture images). It submits on the device's work queue by default. Binds are ordered against
//! work and against each other only through timeline waits, on any queue (`vkQueueBindSparse` has no implicit order
//! with `vkQueueSubmit` or other binds), so binds signal a dedicated bind timeline (`set_bind_timeline`) that no submit
//! signals, and `Remap` chains each bind to the previous one. A separate queue (`Device::bind_queue`, via
//! `set_queue`) is otherwise the same; on the AMD driver
//! tested (25.10.30.02) that configuration returned rare wrong reads (spec 06 §6), so it is opt-in. It holds non-owning handles (window buffer, slab memories, queue timelines);
//! the owners destroy those, after the GPU is done with them. A bind waits on timeline values and signals one, the
//! way a submit does, so Part B's epochs are ordinary timeline points. It never blocks.
//!
//! Chaining (Slice 4.5, audit P1-9): the binder remembers its last signalled bind-timeline value and every bind,
//! buffer ([`BindQueue::enqueue`]) or image ([`SparseBinder::bind_image`]), also waits for it, so binds sharing the
//! binder's bind timeline execute in submission order whatever the caller's waits say. Use one binder per bind
//! timeline: two binders signalling the same timeline do not see each other's binds.

use crate::device::{Device, DeviceOwner};
use crate::memory::{SparseWindow, WINDOW_PAGE};
use crate::texture::{ImageTile, ResidentImage, TailPage};
use ash::vk;
use biscuit_mem::page::{GuestPage, Slot};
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
    last_bind: u64,
}

/// Wait semaphores and values (the first `n` entries), and the signal semaphore of one bind.
struct BindSems {
    sems: [vk::Semaphore; MAX_QUEUES],
    vals: [u64; MAX_QUEUES],
    n: usize,
    signal: vk::Semaphore,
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
            last_bind: 0,
        }
    }

    /// The last bind-timeline value a bind of this binder signalled (0 before the first bind).
    pub fn last_bind(&self) -> u64 {
        self.last_bind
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

    /// Memory and offset of `size` bytes at `slot` in its registered slab.
    fn slab_range(&self, slot: Slot, size: u64) -> Result<(vk::DeviceMemory, u64), BindError> {
        let (memory, bytes) = self.slabs.get(usize::from(slot.slab())).copied().filter(|(m, _)| *m != vk::DeviceMemory::null()).ok_or(BindError::Invalid("slab not registered"))?;
        if slot.offset().checked_add(size).is_none_or(|end| end > bytes) {
            return Err(BindError::Invalid("range beyond the slab"));
        }
        Ok((memory, slot.offset()))
    }

    /// Wait semaphores and values for `waits` merged with this binder's previous bind, and the signal semaphore of
    /// `signal` (which must be the bind timeline, above the previous bind's value).
    fn semaphores(&self, waits: &RetireAt, signal: Point) -> Result<BindSems, BindError> {
        check_signal(self.bind_timeline, self.last_bind, waits, signal)?;
        let waits = if self.last_bind > 0 { waits.after(Point { queue: signal.queue, value: self.last_bind }) } else { *waits };
        let mut out = BindSems { sems: [vk::Semaphore::null(); MAX_QUEUES], vals: [0; MAX_QUEUES], n: 0, signal: vk::Semaphore::null() };
        for (q, sem) in self.timelines.iter().enumerate() {
            let Some(id) = u8::try_from(q).ok().and_then(QueueId::new) else { continue };
            let v = waits.value(id);
            if v > 0 {
                if *sem == vk::Semaphore::null() {
                    return Err(BindError::Invalid("wait on a queue with no timeline"));
                }
                (out.sems[out.n], out.vals[out.n]) = (*sem, v);
                out.n += 1;
            }
        }
        out.signal = self.timelines[signal.queue.index()];
        if out.signal == vk::Semaphore::null() {
            return Err(BindError::Invalid("signal on a queue with no timeline"));
        }
        Ok(out)
    }

    /// Binds (`slot`) or unbinds (`None`) 64 KiB `tiles` of non-tail mips and `tail` pages of the Vulkan mip tail of a
    /// sparse `image`, waiting for `waits` (an unbind waits the image's last-use `RetireAt`) and signalling `signal` on
    /// the bind timeline (I2), after this binder's previous bind. Work that copies into or samples the image waits
    /// that point (I3). Never blocks.
    pub fn bind_image(&mut self, image: &ResidentImage, tiles: &[ImageTile], tail: &[TailPage], waits: &RetireAt, signal: Point) -> Result<(), BindError> {
        if image.sparse().is_none() {
            return Err(BindError::Invalid("image is not sparse-resident"));
        }
        let mut image_binds = Vec::with_capacity(tiles.len());
        for t in tiles {
            let b = image.tile_bind(t).ok_or(BindError::Invalid("tile outside the image's tiled mips"))?;
            image_binds.push(match t.slot {
                Some(s) => {
                    let (memory, offset) = self.slab_range(s, WINDOW_PAGE)?;
                    b.memory(memory).memory_offset(offset)
                }
                None => b,
            });
        }
        let mut opaque_binds = Vec::with_capacity(tail.len());
        for p in tail {
            let off = image.tail_offset(p).ok_or(BindError::Invalid("page outside the image's mip tail"))?;
            let b = vk::SparseMemoryBind::default().resource_offset(off).size(WINDOW_PAGE);
            opaque_binds.push(match p.slot {
                Some(s) => {
                    let (memory, offset) = self.slab_range(s, WINDOW_PAGE)?;
                    b.memory(memory).memory_offset(offset)
                }
                None => b,
            });
        }
        let s = self.semaphores(waits, signal)?;
        let (wait_sems, wait_vals) = (&s.sems[..s.n], &s.vals[..s.n]);
        let (sig_sems, sig_vals) = ([s.signal], [signal.value]);
        let img = [vk::SparseImageMemoryBindInfo::default().image(image.image).binds(&image_binds)];
        let opaque = [vk::SparseImageOpaqueMemoryBindInfo::default().image(image.image).binds(&opaque_binds)];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(wait_vals).signal_semaphore_values(&sig_vals);
        let mut info = vk::BindSparseInfo::default().wait_semaphores(wait_sems).signal_semaphores(&sig_sems).push_next(&mut tl);
        if !image_binds.is_empty() {
            info = info.image_binds(&img);
        }
        if !opaque_binds.is_empty() {
            info = info.image_opaque_binds(&opaque);
        }
        // SAFETY: the queue supports sparse binding; the image is a live sparse-resident image (checked above); slab
        // memories and semaphores are live and owned by the caller; tile offsets/extents are granularity-aligned or
        // reach the mip edge, tail offsets are 64 KiB pages inside the tail, memory offsets inside their slab (checked).
        unsafe { self.device.queue_bind_sparse(self.queue, &[info], vk::Fence::null()) }.map_err(map_err)?;
        self.last_bind = signal.value;
        Ok(())
    }
}

/// The signal rules of one bind: `signal` is on the bind timeline, above the previous bind (`last_bind`), and no wait
/// names the bind timeline at or above `signal.value` (the bind would wait for its own signal, or a later one only a
/// bind after it can make: a deadlock of the bind chain).
fn check_signal(bind_timeline: Option<QueueId>, last_bind: u64, waits: &RetireAt, signal: Point) -> Result<(), BindError> {
    if Some(signal.queue) != bind_timeline {
        return Err(BindError::Invalid("signal not on the bind timeline"));
    }
    if signal.value <= last_bind {
        return Err(BindError::Invalid("bind signal not above the previous bind"));
    }
    if waits.value(signal.queue) >= signal.value {
        return Err(BindError::Invalid("wait on the bind timeline at or above the bind's own signal"));
    }
    Ok(())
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
                    let (memory, offset) = self.slab_range(s, size)?;
                    b.memory(memory).memory_offset(offset)
                }
                None => b,
            });
        }
        let s = self.semaphores(waits, signal)?;
        let (wait_sems, wait_vals) = (&s.sems[..s.n], &s.vals[..s.n]);
        let (sig_sems, sig_vals) = ([s.signal], [signal.value]);
        let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(self.window).binds(&binds)];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(wait_vals).signal_semaphore_values(&sig_vals);
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(wait_sems)
            .buffer_binds(&buffer_binds)
            .signal_semaphores(&sig_sems)
            .push_next(&mut tl);
        // SAFETY: the queue supports sparse binding (device selection); the window, slab memories and semaphores are
        // live and owned by the caller; every offset is 64 KiB-aligned and inside its object (checked above).
        unsafe { self.device.queue_bind_sparse(self.queue, &[info], vk::Fence::null()) }.map_err(map_err)?;
        self.last_bind = signal.value;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_never_waits_on_its_own_signal() -> Result<(), BindError> {
        let (work, bind) = (QueueId::MAIN, QueueId::new(1).ok_or(BindError::Invalid("queue"))?);
        let at = |queue, value| Point { queue, value };
        let waits = RetireAt::NOW.after(at(work, 9)).after(at(bind, 4));
        check_signal(Some(bind), 4, &waits, at(bind, 5))?;
        assert!(check_signal(Some(bind), 4, &waits.after(at(bind, 5)), at(bind, 5)).is_err(), "waits for itself");
        assert!(check_signal(Some(bind), 4, &waits.after(at(bind, 7)), at(bind, 5)).is_err(), "waits for a later bind");
        assert!(check_signal(Some(bind), 4, &waits, at(bind, 4)).is_err(), "not above the previous bind");
        assert!(check_signal(Some(bind), 0, &waits, at(work, 10)).is_err(), "not the bind timeline");
        Ok(())
    }
}
