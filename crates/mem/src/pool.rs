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
//! That holds whether the last reference goes by [`PagePool::release`] or by [`PagePool::cancel`] (an aborted
//! `Bind` share after another alias was released behind the GPU).
//!
//! Pending slots are *watched* on one queue each: the first queue whose listed value is not yet complete. Each queue
//! keeps its watched slots in a min-heap by that value, so [`PagePool::reclaim`] pops only what the new completed
//! values satisfy (a slot moves to its next unmet queue at most [`MAX_QUEUES`] times), never scanning the rest.
//!
//! Nothing here waits. [`PagePool::reclaim`] is called with freshly polled completed values.

use crate::page::Slot;
use crate::timeline::{Completed, MAX_QUEUES, QueueId, RetireAt};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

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

/// A pending slot watched on one queue: ordered by the value that queue must reach, then by slot.
#[derive(Clone, Copy, Debug)]
struct Watch {
    need: u64,
    slot: Slot,
    at: RetireAt,
}

impl PartialEq for Watch {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Watch {}
impl PartialOrd for Watch {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Watch {
    fn cmp(&self, o: &Self) -> Ordering {
        (self.need, self.slot).cmp(&(o.need, o.slot))
    }
}

/// The first queue whose listed value `done` has not reached, with that value.
fn first_unmet(at: &RetireAt, done: &Completed) -> Option<(usize, u64)> {
    (0..MAX_QUEUES as u8).filter_map(QueueId::new).find(|&q| at.value(q) > done.get(q)).map(|q| (q.index(), at.value(q)))
}

/// Sum of a condition's values: a condition with the smallest total is dominated by no other.
fn total(at: &RetireAt) -> u128 {
    (0..MAX_QUEUES as u8).filter_map(QueueId::new).map(|q| u128::from(at.value(q))).sum()
}

/// The physical page pool for one memory kind (for Option A: the VRAM window's device-local slabs).
#[derive(Default)]
pub struct PagePool {
    /// Reference count per page, per slab.
    refs: Vec<Box<[u16]>>,
    /// Union of the retire conditions of the releases since allocation, per page, per slab: `None` while no alias
    /// was released (even a `release(.., RetireAt::NOW)` makes it `Some`).
    holds: Vec<Box<[Option<RetireAt>]>>,
    /// Free slots; popped from the end (lowest pages of the newest slab first).
    free: Vec<Slot>,
    /// Pending slots with no listed value (`RetireAt::NOW`): freed by the next reclaim.
    ready: Vec<Slot>,
    /// Per queue: pending slots whose first unmet value is on that queue, as a min-heap by that value.
    watch: [BinaryHeap<Reverse<Watch>>; MAX_QUEUES],
    /// Number of pending slots (`ready` plus every heap).
    pending: usize,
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
        self.holds.push(vec![None; pages as usize].into_boxed_slice());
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
        self.drop_ref(slot, Some(after))
    }

    /// Undoes an `alloc` or `share` whose binding was never published: drops one reference. At zero, a slot no
    /// alias ever released goes straight back to the free list (it was never visible to the GPU through this
    /// reference). If another alias was released while this reference was held (an aborted `Bind` share racing an
    /// unbind), the slot waits for the union of those releases like any released slot.
    pub fn cancel(&mut self, slot: Slot) -> Result<(), PoolError> {
        self.drop_ref(slot, None)
    }

    fn drop_ref(&mut self, slot: Slot, after: Option<RetireAt>) -> Result<(), PoolError> {
        let (slab, page) = (slot.slab() as usize, slot.page() as usize);
        let r = self.refs.get_mut(slab).and_then(|s| s.get_mut(page)).ok_or(PoolError::UnknownSlot(slot))?;
        if *r == 0 {
            return Err(PoolError::NotLive(slot));
        }
        *r -= 1;
        let last = *r == 0;
        let hold = self.holds.get_mut(slab).and_then(|s| s.get_mut(page)).ok_or(PoolError::UnknownSlot(slot))?;
        if let Some(a) = after {
            *hold = Some(hold.map_or(a, |h| h.merge(a)));
        }
        if !last {
            return Ok(());
        }
        // A released slot is always parked, even at `RetireAt::NOW`, so `reclaim_with` reports it as freed.
        match hold.take() {
            Some(at) => self.park(slot, at),
            None => self.free.push(slot),
        }
        Ok(())
    }

    /// Makes `slot` pending until `at`, watched on its first listed queue.
    fn park(&mut self, slot: Slot, at: RetireAt) {
        self.pending += 1;
        match first_unmet(&at, &Completed::default()) {
            Some((q, need)) => self.watch[q].push(Reverse(Watch { need, slot, at })),
            None => self.ready.push(slot),
        }
    }

    /// A pending slot's retire condition that no other pending condition dominates (the smallest total), i.e. what
    /// to wait for when `alloc` returns `None`; `RetireAt::NOW` when one is already met. `None` when nothing is
    /// pending (every page is live: register another slab). O(pending): called on exhaustion only.
    pub fn next_release(&self) -> Option<RetireAt> {
        if !self.ready.is_empty() {
            return Some(RetireAt::NOW);
        }
        self.watch.iter().flat_map(|h| h.iter().map(|w| w.0.at)).min_by_key(total)
    }

    /// Moves every pending slot whose condition has retired back to the free list; returns how many. Visits only the
    /// heap tops `done` satisfies.
    pub fn reclaim(&mut self, done: &Completed) -> usize {
        self.reclaim_with(done, |_| {})
    }

    /// [`PagePool::reclaim`], calling `freed` with each slot returned to the free list (e.g. so the encoder's
    /// per-slot hazard tracker forgets the slot's previous life before it is reallocated).
    pub fn reclaim_with(&mut self, done: &Completed, mut freed: impl FnMut(Slot)) -> usize {
        let before = self.free.len();
        self.free.append(&mut self.ready);
        for q in 0..MAX_QUEUES {
            let have = QueueId::new(q as u8).map_or(0, |id| done.get(id));
            while self.watch[q].peek().is_some_and(|w| w.0.need <= have) {
                let Some(Reverse(w)) = self.watch[q].pop() else { break };
                match first_unmet(&w.at, done) {
                    Some((nq, need)) => self.watch[nq].push(Reverse(Watch { need, ..w })),
                    None => self.free.push(w.slot),
                }
            }
        }
        for &s in &self.free[before..] {
            freed(s);
        }
        let n = self.free.len() - before;
        self.pending -= n;
        n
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
        self.pending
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::Point;

    fn at(q: u8, v: u64) -> RetireAt {
        QueueId::new(q).map_or(RetireAt::NOW, |queue| RetireAt::NOW.after(Point { queue, value: v }))
    }

    fn done(pairs: &[(u8, u64)]) -> Completed {
        let mut c = Completed::default();
        for &(q, v) in pairs {
            if let Some(q) = QueueId::new(q) {
                c.observe(q, v);
            }
        }
        c
    }

    #[test]
    fn cancel_after_alias_release_waits_for_the_release() -> Result<(), PoolError> {
        let mut pool = PagePool::new();
        pool.add_slab(1)?;
        let slot = pool.alloc().ok_or(PoolError::TooManySlabs)?;
        pool.share(slot)?;
        pool.release(slot, at(0, 5))?;
        pool.cancel(slot)?;
        assert_eq!((pool.free_pages(), pool.pending_pages(), pool.alloc()), (0, 1, None), "still read by the GPU");
        assert_eq!(pool.next_release(), Some(at(0, 5)));
        assert_eq!(pool.reclaim(&done(&[(0, 4)])), 0);
        assert_eq!(pool.reclaim(&done(&[(0, 5)])), 1);
        // The hold was reset: a never-released cancel after reallocation frees at once.
        let again = pool.alloc().ok_or(PoolError::TooManySlabs)?;
        pool.cancel(again)?;
        assert_eq!((pool.free_pages(), pool.pending_pages()), (1, 0));
        Ok(())
    }

    /// A `release(NOW)` is still a release: the last `cancel` parks the slot in `ready`, and `reclaim_with` reports it
    /// (so the hazard tracker forgets the slot) instead of it slipping straight onto the free list.
    #[test]
    fn release_now_then_cancel_parks_and_reports() -> Result<(), PoolError> {
        let mut pool = PagePool::new();
        pool.add_slab(1)?;
        let slot = pool.alloc().ok_or(PoolError::TooManySlabs)?;
        pool.share(slot)?;
        pool.release(slot, RetireAt::NOW)?;
        pool.cancel(slot)?;
        assert_eq!((pool.free_pages(), pool.pending_pages(), pool.next_release()), (0, 1, Some(RetireAt::NOW)));
        let mut freed = Vec::new();
        assert_eq!(pool.reclaim_with(&Completed::default(), |s| freed.push(s)), 1);
        assert_eq!((freed, pool.free_pages(), pool.pending_pages()), (vec![slot], 1, 0));
        Ok(())
    }

    #[test]
    fn reclaim_follows_every_queue_and_next_release_is_nondominated()-> Result<(), PoolError> {
        let mut pool = PagePool::new();
        pool.add_slab(4)?;
        let s: Vec<Slot> = (0..4).filter_map(|_| pool.alloc()).collect();
        pool.release(s[0], at(0, 100))?;
        pool.release(s[1], at(0, 120).merge(at(1, 20)))?;
        pool.release(s[2], at(1, 10))?;
        pool.release(s[3], at(7, 30))?;
        // The oldest (Q0:100) is not the answer: Q1:10 has the smallest total and nothing dominates it.
        assert_eq!(pool.next_release(), Some(at(1, 10)));
        assert_eq!(pool.reclaim(&done(&[(0, 200), (1, 15)])), 2, "Q0:100 and Q1:10; Q0:120+Q1:20 moves to queue 1");
        assert_eq!(pool.reclaim(&done(&[(1, 20)])), 0, "an older Q0 value does not satisfy Q0:120");
        assert_eq!(pool.reclaim(&done(&[(0, 200), (1, 20), (7, 30)])), 2);
        assert_eq!((pool.pending_pages(), pool.free_pages(), pool.next_release()), (0, 4, None));
        pool.alloc().map(|x| pool.release(x, RetireAt::NOW)).transpose()?;
        assert_eq!(pool.next_release(), Some(RetireAt::NOW));
        assert_eq!(pool.reclaim(&Completed::default()), 1);
        Ok(())
    }
}
