//! Window-system integration types (Slice 5, spec 15 §5): the caller's window handle, the surface and swapchain
//! functions of a presenting [`crate::Device`], the per-frame binary semaphores a frame submit uses ([`WsiSync`]), and
//! the pure bookkeeping behind [`crate::Swapchain`]: acquire-semaphore slots retired against polled timeline values
//! ([`AcquireSlots`]) and retired swapchain generations ([`RetiredList`]). Nothing here waits (I9).
//!
//! Binary semaphores only, never the queue timelines. A present semaphore is per swapchain image and reused only when
//! that image is acquired again [A Vulkan Guide, "Swapchain Semaphore Reuse"]. An acquire semaphore is reusable only
//! once the submit that waited it has completed (VUID-vkAcquireNextImageKHR-semaphore-01779): a polled `Completed`
//! reaching that submit's `Point`.

use crate::device::{Error, Result};
use ash::vk;
use biscuit_mem::timeline::{Completed, Point, RetireAt};

/// The window a presenting device draws into. Plain handles: this crate creates no window and has no windowing
/// dependency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// A Win32 window: `HINSTANCE` and `HWND` as integers.
    Win32 {
        /// `HINSTANCE` of the module that registered the window class.
        hinstance: isize,
        /// `HWND`.
        hwnd: isize,
    },
}

impl Window {
    /// Creates the `VkSurfaceKHR` for this window.
    ///
    /// # Safety
    /// `instance` enables `VK_KHR_win32_surface`; the handles name a live window of this process.
    pub(crate) unsafe fn create_surface(&self, entry: &ash::Entry, instance: &ash::Instance) -> Result<vk::SurfaceKHR> {
        match *self {
            Self::Win32 { hinstance, hwnd } => {
                if hwnd == 0 {
                    return Err(Error::Invalid("null window handle"));
                }
                let fns = ash::khr::win32_surface::Instance::new(entry, instance);
                let info = vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance).hwnd(hwnd);
                // SAFETY: caller contract; valid create info; destroyed by the device owner or the caller on failure.
                Ok(unsafe { fns.create_win32_surface(&info, None)? })
            }
        }
    }
}

/// Surface and swapchain functions of a presenting device (`Device::wsi`). The surface belongs to the device: it is
/// destroyed after the device, before the instance.
#[derive(Clone)]
pub struct Wsi {
    /// The surface created by `Device::new_presenting`.
    pub surface: vk::SurfaceKHR,
    /// `VK_KHR_surface` instance functions.
    pub surface_fns: ash::khr::surface::Instance,
    /// `VK_KHR_swapchain` device functions.
    pub swapchain_fns: ash::khr::swapchain::Device,
    /// `VK_EXT_swapchain_maintenance1` enabled: `Swapchain` tracks present completion with non-blocking present fences.
    pub swapchain_maintenance1: bool,
}

/// The two binary semaphores of one frame submit (`Submitter::submit_frame`): wait `acquire` at `acquire_stage` (the
/// stage of the first access to the swapchain image, `BLIT` / `COPY` for the blit frame path), signal `present`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WsiSync {
    /// Signalled by `vkAcquireNextImageKHR`; waited by the frame submit.
    pub acquire: vk::Semaphore,
    /// The stage that waits `acquire`.
    pub acquire_stage: vk::PipelineStageFlags2,
    /// Signalled by the frame submit; waited by `vkQueuePresentKHR`.
    pub present: vk::Semaphore,
}

/// State of one acquire-semaphore slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// Unsignalled, no pending operation: free for the next acquire.
    Free,
    /// Handed to `vkAcquireNextImageKHR` and returned in a frame; the frame's submit has not been recorded yet.
    Acquired,
    /// Waited by the submit at this condition; free once both presented and retired.
    Waited { at: RetireAt, presented: bool },
}

/// Acquire-semaphore slots of one swapchain generation (`image_count + 1` of them). A slot is handed out only when it
/// is `Free` or its waiting submit has completed per the polled `Completed`: a query, never a fence wait.
#[derive(Clone, Debug)]
pub struct AcquireSlots {
    slots: Vec<Slot>,
}

impl AcquireSlots {
    /// `count` free slots.
    pub fn new(count: usize) -> Self {
        Self { slots: vec![Slot::Free; count] }
    }

    /// Number of slots.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// True when there are no slots.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// A slot whose semaphore may be signalled by the next acquire, or `None` (the caller reports `Acquire::Busy`).
    /// The slot is not taken until [`AcquireSlots::acquired`].
    pub fn find_free(&mut self, done: &Completed) -> Option<usize> {
        self.slots.iter_mut().position(|s| match *s {
            Slot::Free => true,
            Slot::Waited { at, presented: true } if at.is_retired(done) => {
                *s = Slot::Free;
                true
            }
            _ => false,
        })
    }

    /// The acquire signalled slot `i`'s semaphore.
    pub fn acquired(&mut self, i: usize) {
        if let Some(s) = self.slots.get_mut(i) {
            *s = Slot::Acquired;
        }
    }

    /// The frame of slot `i` was submitted (its semaphore is waited) by the submit signalling `point`. False when the
    /// slot was not acquired (a second `submitted` for one frame keeps the larger point).
    pub fn submitted(&mut self, i: usize, point: Point) -> bool {
        match self.slots.get_mut(i) {
            Some(s @ Slot::Acquired) => {
                *s = Slot::Waited { at: RetireAt::NOW.after(point), presented: false };
                true
            }
            Some(Slot::Waited { at, .. }) => {
                *at = at.after(point);
                true
            }
            _ => false,
        }
    }

    /// Marks slot `i`'s frame as handed to `vkQueuePresentKHR`, so it may recycle once its submit also retires.
    pub fn presented(&mut self, i: usize) {
        if let Some(Slot::Waited { presented, .. }) = self.slots.get_mut(i) {
            *presented = true;
        }
    }

    /// Slot `i` was acquired and its submit recorded (and not yet presented).
    pub fn is_waited(&self, i: usize) -> bool {
        matches!(self.slots.get(i), Some(Slot::Waited { presented: false, .. }))
    }
}

/// Retired items (swapchain generations) waiting for their merged `RetireAt`, destroyed by [`RetiredList::collect`].
#[derive(Debug)]
pub struct RetiredList<T> {
    items: Vec<(RetireAt, T)>,
}

impl<T> Default for RetiredList<T> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<T> RetiredList<T> {
    /// Parks `item` until `at` is retired.
    pub fn push(&mut self, at: RetireAt, item: T) {
        self.items.push((at, item));
    }

    /// Number of parked items.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// True when nothing is parked.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Hands every item whose condition `done` has reached to `destroy`, in parking order; returns how many.
    pub fn collect(&mut self, done: &Completed, destroy: impl FnMut(T)) -> usize {
        self.collect_if(done, |_| true, destroy)
    }

    /// Like [`RetiredList::collect`], requiring an additional non-blocking `ready(&item)` predicate (present fences).
    pub fn collect_if(&mut self, done: &Completed, mut ready: impl FnMut(&T) -> bool, mut destroy: impl FnMut(T)) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < self.items.len() {
            if self.items[i].0.is_retired(done) && ready(&self.items[i].1) {
                destroy(self.items.remove(i).1);
                n += 1;
            } else {
                i += 1;
            }
        }
        n
    }

    /// Every parked item, whatever its condition (teardown after `vkQueueWaitIdle`).
    pub fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.items.drain(..).map(|(_, t)| t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use biscuit_mem::timeline::QueueId;

    fn at(v: u64) -> Point {
        Point { queue: QueueId::MAIN, value: v }
    }

    fn done(v: u64) -> Completed {
        let mut c = Completed::default();
        c.observe(QueueId::MAIN, v);
        c
    }

    /// `image_count + 1` slots; a waited slot comes back only once its submit's point is polled complete, and an
    /// acquired-but-unsubmitted slot never does.
    #[test]
    fn acquire_slots_retire_on_completed_point() {
        let mut s = AcquireSlots::new(4);
        for (i, v) in (1..=4).enumerate() {
            assert_eq!(s.find_free(&done(0)), Some(i));
            s.acquired(i);
            assert!(s.submitted(i, at(v)));
        }
        assert_eq!(s.find_free(&done(9)), None, "submitted but not yet presented: must not recycle before present");
        for i in 0..3 {
            s.presented(i);
        }
        assert_eq!(s.find_free(&done(0)), None, "all four waited, nothing completed: Busy");
        assert_eq!(s.find_free(&done(2)), Some(0), "point 1 completed");
        s.acquired(0);
        assert_eq!(s.find_free(&done(2)), Some(1), "point 2 completed");
        s.acquired(1);
        assert_eq!(s.find_free(&done(2)), None, "slot 0 and 1 acquired, not yet submitted");
        assert!(s.submitted(3, at(9)) && s.is_waited(3), "a second submit of one frame keeps the larger point");
        s.presented(3);
        assert_eq!(s.find_free(&done(8)), Some(2));
        s.acquired(2);
        assert_eq!(s.find_free(&done(8)), None, "slot 3 now waits point 9");
        assert_eq!(s.find_free(&done(9)), Some(3));
        assert!(!AcquireSlots::new(1).submitted(0, at(1)), "a free slot cannot be submitted");
    }

    /// A slot left free by a failed acquire (`TIMEOUT`, `OUT_OF_DATE`: semaphore untouched) is handed out again.
    #[test]
    fn untouched_slot_stays_free() {
        let mut s = AcquireSlots::new(2);
        assert_eq!(s.find_free(&done(0)), Some(0));
        assert_eq!(s.find_free(&done(0)), Some(0), "not taken until `acquired`");
    }

    /// Retired generations go in parking order once their merged condition is reached.
    #[test]
    fn retired_generations_collect_in_order() {
        let mut r = RetiredList::default();
        r.push(RetireAt::NOW.after(at(5)).after(at(7)), "gen0");
        r.push(RetireAt::NOW.after(at(3)), "gen1");
        r.push(RetireAt::NOW, "gen2");
        let mut out = Vec::new();
        assert_eq!(r.collect(&done(4), |g| out.push(g)), 2);
        assert_eq!(out, ["gen1", "gen2"]);
        assert_eq!(r.collect(&done(6), |g| out.push(g)), 0, "merged 7 not reached");
        assert_eq!(r.collect(&done(7), |g| out.push(g)), 1);
        assert!(r.is_empty() && out == ["gen1", "gen2", "gen0"]);
    }
}
