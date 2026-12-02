//! Descriptor-heap slots (spec 08 section 5) and embedded-sampler interning.
//!
//! A [`SlotSpace`] is one heap's array of equal-sized descriptor slots above the driver's reserved range. Lifetime:
//!
//! ```text
//! Free --alloc--> Written --used_at--> Live --retire--> Retiring --retire_completed--> Free
//!                    \___________________retire___________/
//! ```
//!
//! A slot is written only between `alloc` and its first `used_at` ([`SlotSpace::is_writable`]), so a descriptor in
//! flight is never rewritten. `Retiring` ends only when the polled [`Completed`] values reach every submission that
//! used the slot; freeing bumps the slot's generation, so a handle kept past its recycling is refused everywhere
//! (including [`SlotSpace::offset`]). A full space returns [`SlotError::Exhausted`] with the conditions that free a
//! slot: nothing waits (I9).

use biscuit_mem::timeline::{Completed, MAX_QUEUES, Point, QueueId, RetireAt};
use std::collections::HashMap;

/// Where a heap's slots lie: `reserved` bytes belong to the driver, then slots of `size` bytes at `align`, up to
/// `heap_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceLayout {
    /// Bytes reserved at the start of the heap (e.g. `minResourceHeapReservedRange`).
    pub reserved: u64,
    /// Descriptor size (e.g. 32 B image, 16 B buffer, 32 B sampler).
    pub size: u64,
    /// Descriptor alignment (a power of two).
    pub align: u64,
    /// Size of the heap (at most the device's `max*HeapSize`).
    pub heap_bytes: u64,
}

/// A slot handle inside one [`SlotSpace`]: its index and the generation it was allocated in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DescSlot {
    index: u32,
    generation: u32,
}

impl DescSlot {
    /// The index.
    pub const fn index(self) -> u32 {
        self.index
    }
}

/// Slot or sampler-table failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotError {
    /// The layout leaves no slot, or its alignment is not a power of two.
    Layout,
    /// Every slot is taken. The nondominated conditions after any one of which `retire_completed` frees at least one
    /// slot (no entry is met before another on every queue; `[NOW]` when one is met already); empty when nothing is
    /// retiring.
    Exhausted(Vec<RetireAt>),
    /// The slot is not allocated (free, retiring, out of range, or a stale handle of an earlier generation).
    NotLive(DescSlot),
    /// The embedded-sampler table holds `maxDescriptorHeapEmbeddedSamplers` states: use a heap sampler slot.
    EmbeddedFull,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Free,
    Written,
    Live(RetireAt),
    Retiring,
}

/// One heap's slots with epoch-gated recycling.
pub struct SlotSpace {
    first: u64,
    stride: u64,
    state: Vec<State>,
    /// Per slot: bumped each time the slot is freed.
    gens: Vec<u32>,
    fresh: u32,
    free: Vec<u32>,
    retiring: Vec<(u32, RetireAt)>,
}

impl SlotSpace {
    /// Slots of `layout`: slot `i` is at byte `align_up(reserved) + i * align_up(size)`.
    pub fn new(layout: SpaceLayout) -> Result<Self, SlotError> {
        let SpaceLayout { reserved, size, align, heap_bytes } = layout;
        if !align.is_power_of_two() || size == 0 {
            return Err(SlotError::Layout);
        }
        let first = reserved.checked_next_multiple_of(align).ok_or(SlotError::Layout)?;
        let stride = size.checked_next_multiple_of(align).ok_or(SlotError::Layout)?;
        let n = heap_bytes.checked_sub(first).ok_or(SlotError::Layout)? / stride;
        let n = u32::try_from(n).unwrap_or(u32::MAX);
        if n == 0 {
            return Err(SlotError::Layout);
        }
        Ok(Self { first, stride, state: vec![State::Free; n as usize], gens: vec![0; n as usize], fresh: 0, free: Vec::new(), retiring: Vec::new() })
    }

    /// Takes a free slot, in state `Written`: write its descriptor now, before the first submission using it.
    pub fn alloc(&mut self) -> Result<DescSlot, SlotError> {
        let i = match self.free.pop() {
            Some(i) => i,
            None if (self.fresh as usize) < self.state.len() => {
                self.fresh += 1;
                self.fresh - 1
            }
            None => return Err(SlotError::Exhausted(self.nondominated())),
        };
        self.state[i as usize] = State::Written;
        Ok(DescSlot { index: i, generation: self.gens[i as usize] })
    }

    /// The Pareto-minimal retirement conditions: `A` dominates `B` when `A.value(q) <= B.value(q)` on every queue.
    /// Timelines of different queues are not comparable, so every condition no other one dominates is returned,
    /// deduplicated, by ascending total; `NOW` dominates everything.
    fn nondominated(&self) -> Vec<RetireAt> {
        let queues = || (0..MAX_QUEUES as u8).filter_map(QueueId::new);
        let total = |r: &RetireAt| queues().map(|q| u128::from(r.value(q))).sum::<u128>();
        let mut all: Vec<RetireAt> = self.retiring.iter().map(|r| r.1).collect();
        all.sort_by_key(total);
        // A dominator of `r` other than `r` itself has a strictly smaller total, so it is already in `front`.
        let mut front: Vec<RetireAt> = Vec::new();
        for r in all {
            if !front.iter().any(|f| queues().all(|q| f.value(q) <= r.value(q))) {
                front.push(r);
            }
        }
        front
    }

    /// The index of `slot` when it is a current handle (in range, same generation).
    fn current(&self, slot: DescSlot) -> Option<usize> {
        let i = slot.index as usize;
        (self.gens.get(i) == Some(&slot.generation)).then_some(i)
    }

    /// Byte offset of `slot` inside the heap; `NotLive` for a stale or out-of-range handle.
    pub fn offset(&self, slot: DescSlot) -> Result<u64, SlotError> {
        self.current(slot).map(|_| self.first + u64::from(slot.index) * self.stride).ok_or(SlotError::NotLive(slot))
    }

    /// True while the slot may be (re)written: a current handle, allocated and not yet used by any submission.
    pub fn is_writable(&self, slot: DescSlot) -> bool {
        self.current(slot).is_some_and(|i| self.state[i] == State::Written)
    }

    /// Records that the submission signalling `point` reads the slot.
    pub fn used_at(&mut self, slot: DescSlot, point: Point) -> Result<(), SlotError> {
        let i = self.current(slot).ok_or(SlotError::NotLive(slot))?;
        let s = &mut self.state[i];
        *s = match *s {
            State::Written => State::Live(RetireAt::NOW.after(point)),
            State::Live(r) => State::Live(r.after(point)),
            State::Free | State::Retiring => return Err(SlotError::NotLive(slot)),
        };
        Ok(())
    }

    /// Gives the slot back; it becomes free once every submission that used it has completed. Returns that condition.
    pub fn retire(&mut self, slot: DescSlot) -> Result<RetireAt, SlotError> {
        let i = self.current(slot).ok_or(SlotError::NotLive(slot))?;
        let s = &mut self.state[i];
        let at = match *s {
            State::Written => RetireAt::NOW,
            State::Live(r) => r,
            State::Free | State::Retiring => return Err(SlotError::NotLive(slot)),
        };
        *s = State::Retiring;
        self.retiring.push((slot.index, at));
        Ok(at)
    }

    /// Frees every retiring slot whose condition `done` meets; returns how many. A query, never a wait.
    pub fn retire_completed(&mut self, done: &Completed) -> usize {
        let before = self.free.len();
        let (state, gens, free) = (&mut self.state, &mut self.gens, &mut self.free);
        self.retiring.retain(|&(i, at)| {
            if !at.is_retired(done) {
                return true;
            }
            state[i as usize] = State::Free;
            gens[i as usize] = gens[i as usize].wrapping_add(1);
            free.push(i);
            false
        });
        self.free.len() - before
    }

    /// Number of slots.
    pub fn capacity(&self) -> u32 {
        self.state.len() as u32
    }

    /// Allocated slots (written or live).
    pub fn live(&self) -> usize {
        self.fresh as usize - self.free.len() - self.retiring.len()
    }

    /// Slots waiting for the GPU.
    pub fn retiring(&self) -> usize {
        self.retiring.len()
    }

    /// Bytes the heap needs for every slot.
    pub fn heap_bytes(&self) -> u64 {
        self.first + u64::from(self.capacity()) * self.stride
    }
}

/// A guest sampler state: the 128-bit sampler descriptor words. Interning key; translation lives in `biscuit-gpu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerKey(pub [u32; 4]);

/// Embedded (static) samplers, deduplicated by state. Indices are stable for the device's lifetime: the driver counts
/// unique embedded samplers across every pipeline ever created (VUID-vkCreateGraphicsPipelines-pCreateInfos-11429).
pub struct EmbeddedSamplers {
    index: HashMap<SamplerKey, u32>,
    keys: Vec<SamplerKey>,
    cap: u32,
}

impl EmbeddedSamplers {
    /// A table for at most `cap` states (`maxDescriptorHeapEmbeddedSamplers`).
    pub fn new(cap: u32) -> Self {
        Self { index: HashMap::new(), keys: Vec::new(), cap }
    }

    /// The index of `key`, adding it if new; the bool is true when it was added. `EmbeddedFull` beyond the cap.
    pub fn intern(&mut self, key: SamplerKey) -> Result<(u32, bool), SlotError> {
        if let Some(&i) = self.index.get(&key) {
            return Ok((i, false));
        }
        if self.keys.len() >= self.cap as usize {
            return Err(SlotError::EmbeddedFull);
        }
        let i = self.keys.len() as u32;
        self.keys.push(key);
        self.index.insert(key, i);
        Ok((i, true))
    }

    /// The state at `index`.
    pub fn key(&self, index: u32) -> Option<SamplerKey> {
        self.keys.get(index as usize).copied()
    }

    /// Number of distinct states.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use biscuit_mem::timeline::QueueId;

    fn done(v: u64) -> Completed {
        let mut c = Completed::default();
        c.observe(QueueId::MAIN, v);
        c
    }

    #[test]
    fn epoch_gated_recycling() -> Result<(), SlotError> {
        // RTX 5070 resource heap shape: 0x17A00 reserved, 32 B image slots; a small heap of 4 slots.
        let mut s = SlotSpace::new(SpaceLayout { reserved: 0x17A00, size: 32, align: 32, heap_bytes: 0x17A00 + 4 * 32 })?;
        assert_eq!(s.capacity(), 4);
        let slots: Vec<_> = (0..4).map(|_| s.alloc()).collect::<Result<_, _>>()?;
        assert_eq!(s.offset(slots[1]), Ok(0x17A20));
        let p = Point { queue: QueueId::MAIN, value: 5 };
        s.used_at(slots[0], p)?;
        assert!(!s.is_writable(slots[0]) && s.is_writable(slots[1]));
        assert_eq!(s.retire(slots[0])?, RetireAt::NOW.after(p));
        assert_eq!(s.alloc(), Err(SlotError::Exhausted(vec![RetireAt::NOW.after(p)])));
        assert_eq!(s.used_at(slots[0], p), Err(SlotError::NotLive(slots[0])));
        assert_eq!(s.retire_completed(&done(4)), 0);
        assert!(s.alloc().is_err());
        assert_eq!(s.retire_completed(&done(5)), 1);
        let again = s.alloc()?;
        assert_eq!((again.index(), s.offset(again)), (slots[0].index(), Ok(0x17A00)));
        // The handle from before retirement + recycling is stale: refused everywhere, even for its heap offset.
        let stale = slots[0];
        assert_ne!(stale, again);
        assert!(!s.is_writable(stale) && s.is_writable(again));
        assert_eq!(s.offset(stale), Err(SlotError::NotLive(stale)));
        assert_eq!(s.used_at(stale, p), Err(SlotError::NotLive(stale)));
        assert_eq!(s.retire(stale), Err(SlotError::NotLive(stale)));
        assert!(s.is_writable(again), "refused stale calls leave the current handle untouched");
        // Never used: free on the next poll.
        s.retire(slots[1])?;
        assert_eq!(s.retire_completed(&Completed::default()), 1);
        assert_eq!((s.live(), s.retiring()), (3, 0));
        Ok(())
    }

    #[test]
    fn exhausted_names_earliest_condition() -> Result<(), SlotError> {
        let mut s = SlotSpace::new(SpaceLayout { reserved: 0, size: 32, align: 32, heap_bytes: 3 * 32 })?;
        let slots: Vec<_> = (0..3).map(|_| s.alloc()).collect::<Result<_, _>>()?;
        assert_eq!(s.alloc(), Err(SlotError::Exhausted(Vec::new())), "nothing retiring");
        let at = |v| Point { queue: QueueId::MAIN, value: v };
        s.used_at(slots[0], at(10))?;
        s.used_at(slots[1], at(2))?;
        // slots[2] is never used: its condition is NOW.
        s.retire(slots[0])?;
        assert_eq!(s.alloc(), Err(SlotError::Exhausted(vec![RetireAt::NOW.after(at(10))])));
        s.retire(slots[1])?;
        assert_eq!(s.alloc(), Err(SlotError::Exhausted(vec![RetireAt::NOW.after(at(2))])), "2 dominates 10 on one queue");
        s.retire(slots[2])?;
        assert_eq!(s.alloc(), Err(SlotError::Exhausted(vec![RetireAt::NOW])));
        Ok(())
    }

    #[test]
    fn exhausted_nondominated_across_queues() -> Result<(), SlotError> {
        let mut s = SlotSpace::new(SpaceLayout { reserved: 0, size: 32, align: 32, heap_bytes: 5 * 32 })?;
        let slots: Vec<_> = (0..5).map(|_| s.alloc()).collect::<Result<_, _>>()?;
        let q1 = QueueId::new(1).ok_or(SlotError::Layout)?;
        let (q0_100, q1_10) = (Point { queue: QueueId::MAIN, value: 100 }, Point { queue: q1, value: 10 });
        s.used_at(slots[0], q0_100)?;
        s.used_at(slots[1], q1_10)?;
        s.used_at(slots[2], Point { queue: QueueId::MAIN, value: 120 })?;
        s.used_at(slots[2], Point { queue: q1, value: 20 })?;
        s.used_at(slots[3], q1_10)?;
        for &slot in &slots[..4] {
            s.retire(slot)?;
        }
        // Q0:100 and Q1:10 are incomparable; Q0:120 + Q1:20 is dominated by both; the second Q1:10 is a duplicate.
        let Err(SlotError::Exhausted(front)) = s.alloc() else { return Err(SlotError::Layout) };
        let (a, b) = (RetireAt::NOW.after(q0_100), RetireAt::NOW.after(q1_10));
        assert_eq!((front.len(), front.contains(&a), front.contains(&b)), (2, true, true), "{front:?}");
        s.retire(slots[4])?;
        assert_eq!(s.alloc(), Err(SlotError::Exhausted(vec![RetireAt::NOW])), "NOW dominates everything");
        Ok(())
    }

    #[test]
    fn embedded_samplers_2032() -> Result<(), SlotError> {
        // RTX 5070 sampler heap: 64 KiB embedded reserve, 32 B samplers, 128 KiB heap.
        let heap = SlotSpace::new(SpaceLayout { reserved: 0x10000, size: 32, align: 32, heap_bytes: 0x20000 })?;
        let first = DescSlot { index: 0, generation: 0 };
        assert_eq!((heap.capacity(), heap.offset(first)), (2048, Ok(0x10000)));
        assert!(heap.offset(first)? >= 2032 * 32, "2,032 embedded samplers fit the reserve");
        let mut t = EmbeddedSamplers::new(2032);
        for i in 0..2032u32 {
            assert_eq!(t.intern(SamplerKey([i, 0, 0, 0]))?, (i, true));
        }
        assert_eq!(t.intern(SamplerKey([7, 0, 0, 0]))?, (7, false));
        assert_eq!(t.intern(SamplerKey([2032, 0, 0, 0])), Err(SlotError::EmbeddedFull));
        assert_eq!(t.intern(SamplerKey([2031, 0, 0, 0]))?, (2031, false));
        assert_eq!((t.len(), t.key(5)), (2032, Some(SamplerKey([5, 0, 0, 0]))));
        Ok(())
    }
}
