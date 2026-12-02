//! Part A, second half: the physical page pool.
//!
//! Physical memory comes in slabs (one `VkDeviceMemory` block each, 256 MiB–1 GiB, allocated by the GPU layer and
//! registered here by page count). The pool hands out 64 KiB [`Slot`]s, counts how many guest pages alias each
//! slot, and returns a slot to the free list only after its last reference is released **and** the release's
//! [`RetireAt`] has passed.
//!
//! Invariant: every registered slot is in exactly one state:
//! - **free**: on the free list, reference count 0;
//! - **live**: reference count ≥ 1 (bound at that many guest pages);
//! - **pending**: reference count 0, waiting for its retire condition.
//!
//! The pending condition is the **union of every release's condition** since the slot was allocated, so a slot
//! aliased at several guest pages retires only after the last use through any of them, whatever the release order.
//!
//! Nothing here waits. [`PagePool::reclaim`] is called with freshly polled completed values.

use crate::page::Slot;
use crate::timeline::{Completed, RetireAt};

/// Largest slab, in pages (page indices are 16-bit): 4 GiB.
pub const MAX_SLAB_PAGES: u32 = 1 << 16;
/// Largest number of slabs (slab ids are 16-bit).
pub const MAX_SLABS: usize = 1 << 16;

/// Pool misuse, reported instead of corrupting state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolError {
    /// `add_slab` with 0 pages or more than [`MAX_SLAB_PAGES`].
    BadSlabSize(u32),
    /// More than [`MAX_SLABS`] slabs.
    TooManySlabs,
    /// The slot does not exist.
    UnknownSlot(Slot),
    /// `share` or `release` of a slot that is not live (double free, or use after release).
    NotLive(Slot),
    /// More than 65,535 guest pages alias one slot.
    AliasOverflow(Slot),
}

impl std::fmt::Display for PoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadSlabSize(n) => write!(f, "slab of {n} pages (must be 1..={MAX_SLAB_PAGES})"),
            Self::TooManySlabs => write!(f, "more than {MAX_SLABS} slabs"),
            Self::UnknownSlot(s) => write!(f, "slot {s:?} does not exist"),
            Self::NotLive(s) => write!(f, "slot {s:?} is not live"),
            Self::AliasOverflow(s) => write!(f, "slot {s:?} has 65535 aliases"),
        }
    }
}

impl std::error::Error for PoolError {}

/// The physical page pool for one memory kind (for Option A: the VRAM window's device-local slabs).
#[derive(Default)]
pub struct PagePool {
    /// Reference count per page, per slab.
    refs: Vec<Box<[u16]>>,
    /// Union of the retire conditions of the releases since allocation, per page, per slab.
    holds: Vec<Box<[RetireAt]>>,
    /// Free slots; popped from the end (lowest pages of the newest slab first).
    free: Vec<Slot>,
    /// Released slots waiting for their retire condition.
    pending: Vec<(Slot, RetireAt)>,
}

impl PagePool {
    /// An empty pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a slab of `pages` pages; returns its id. Its pages become free.
    pub fn add_slab(&mut self, pages: u32) -> Result<u16, PoolError> {
        if pages == 0 || pages > MAX_SLAB_PAGES {
            return Err(PoolError::BadSlabSize(pages));
        }
        if self.refs.len() >= MAX_SLABS {
            return Err(PoolError::TooManySlabs);
        }
        let id = self.refs.len() as u16;
        self.refs.push(vec![0u16; pages as usize].into_boxed_slice());
        self.holds.push(vec![RetireAt::NOW; pages as usize].into_boxed_slice());
        self.free.extend((0..pages).rev().map(|p| Slot::new(id, p as u16)));
        Ok(id)
    }

    /// Takes a free slot (reference count 1), or `None` when every page is live or pending.
    pub fn alloc(&mut self) -> Option<Slot> {
        let slot = self.free.pop()?;
        if let Some(r) = self.count_mut(slot) {
            *r = 1;
        }
        Some(slot)
    }

    /// Adds an alias: one more guest page is bound to the live `slot`.
    pub fn share(&mut self, slot: Slot) -> Result<(), PoolError> {
        let r = self.count_mut(slot).ok_or(PoolError::UnknownSlot(slot))?;
        match *r {
            0 => Err(PoolError::NotLive(slot)),
            u16::MAX => Err(PoolError::AliasOverflow(slot)),
            _ => {
                *r += 1;
                Ok(())
            }
        }
    }

    /// Drops one reference; `after` covers every use made through the alias being released (its record's
    /// `users`). At zero references the slot becomes pending until the union of all its releases has retired.
    pub fn release(&mut self, slot: Slot, after: RetireAt) -> Result<(), PoolError> {
        let (slab, page) = (slot.slab() as usize, slot.page() as usize);
        let r = self.refs.get_mut(slab).and_then(|s| s.get_mut(page)).ok_or(PoolError::UnknownSlot(slot))?;
        if *r == 0 {
            return Err(PoolError::NotLive(slot));
        }
        *r -= 1;
        let last = *r == 0;
        let hold = self.holds.get_mut(slab).and_then(|s| s.get_mut(page)).ok_or(PoolError::UnknownSlot(slot))?;
        *hold = hold.merge(after);
        if last {
            self.pending.push((slot, *hold));
            *hold = RetireAt::NOW;
        }
        Ok(())
    }

    /// Undoes an `alloc` or `share` whose binding was never published: drops one reference and, at zero, returns the
    /// slot straight to the free list (it was never visible to the GPU, so nothing has to retire).
    pub fn cancel(&mut self, slot: Slot) -> Result<(), PoolError> {
        let r = self.count_mut(slot).ok_or(PoolError::UnknownSlot(slot))?;
        if *r == 0 {
            return Err(PoolError::NotLive(slot));
        }
        *r -= 1;
        if *r == 0 {
            self.free.push(slot);
        }
        Ok(())
    }

    /// The retire condition of the oldest released page, i.e. what to wait for when `alloc` returns `None`.
    /// `None` when nothing is pending (every page is live: register another slab).
    pub fn next_release(&self) -> Option<RetireAt> {
        self.pending.first().map(|(_, at)| *at)
    }

    /// Moves every pending slot whose condition has retired back to the free list; returns how many.
    pub fn reclaim(&mut self, done: &Completed) -> usize {
        let before = self.free.len();
        let free = &mut self.free;
        self.pending.retain(|(slot, after)| {
            let ready = after.is_retired(done);
            if ready {
                free.push(*slot);
            }
            !ready
        });
        self.free.len() - before
    }

    /// Reference count of `slot` (number of guest pages bound to it); `None` if the slot does not exist.
    pub fn refs(&self, slot: Slot) -> Option<u16> {
        self.refs.get(slot.slab() as usize)?.get(slot.page() as usize).copied()
    }

    /// Free pages.
    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// Released pages still waiting to retire.
    pub fn pending_pages(&self) -> usize {
        self.pending.len()
    }

    /// All registered pages.
    pub fn total_pages(&self) -> usize {
        self.refs.iter().map(|s| s.len()).sum()
    }

    /// Number of registered slabs.
    pub fn slabs(&self) -> usize {
        self.refs.len()
    }

    fn count_mut(&mut self, slot: Slot) -> Option<&mut u16> {
        self.refs.get_mut(slot.slab() as usize)?.get_mut(slot.page() as usize)
    }
}
