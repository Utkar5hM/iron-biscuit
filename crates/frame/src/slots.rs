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
//!
//! A [`GuestSlotTable`] puts guest-owned indices (a guest descriptor heap the guest may overwrite at any time) over a
//! preallocated, lock-free host slot array (spec 19 F2): overwriting an in-flight index renames it to a fresh slot,
//! and stale handles are refused.

use biscuit_mem::timeline::{Completed, MAX_QUEUES, Point, QueueId, RetireAt};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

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
    /// A guest heap index out of range, never written, or a copy onto itself ([`GuestSlotTable`]).
    GuestIndex(u32),
    /// A guest handle whose index was overwritten or cleared since it was resolved.
    GuestStale(GuestDesc),
    /// Another thread changed the guest index between the read and the compare-exchange; nothing changed.
    Race,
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
    ///
    /// Cost: O(N log N) to sort and deduplicate, then each distinct condition is checked against the front found so
    /// far only (O(N·F), F the front size: 1 when every slot was used on one queue). Many slots retire behind the
    /// same submission, so deduplication usually leaves a handful of candidates.
    fn nondominated(&self) -> Vec<RetireAt> {
        nondominated(self.retiring.iter().map(|r| r.1))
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

/// The Pareto-minimal conditions of `conds`, deduplicated, by ascending total (see `SlotSpace::nondominated`).
fn nondominated(conds: impl Iterator<Item = RetireAt>) -> Vec<RetireAt> {
    let queues = || (0..MAX_QUEUES as u8).filter_map(QueueId::new);
    let key = |r: &RetireAt| -> (u128, [u64; MAX_QUEUES]) {
        let mut v = [0u64; MAX_QUEUES];
        for q in queues() {
            v[q.index()] = r.value(q);
        }
        (v.iter().map(|&x| u128::from(x)).sum(), v)
    };
    let mut all: Vec<((u128, [u64; MAX_QUEUES]), RetireAt)> = conds.map(|r| (key(&r), r)).collect();
    all.sort_unstable_by_key(|a| a.0);
    all.dedup_by(|a, b| a.0 == b.0);
    if all.first().is_some_and(|(k, _)| k.0 == 0) {
        return vec![RetireAt::NOW];
    }
    // A dominator of `r` other than `r` itself has a strictly smaller total, so it is already in `front`.
    let mut front: Vec<([u64; MAX_QUEUES], RetireAt)> = Vec::new();
    for ((_, v), r) in all {
        if !front.iter().any(|(f, _)| f.iter().zip(&v).all(|(a, b)| a <= b)) {
            front.push((v, r));
        }
    }
    front.into_iter().map(|(_, r)| r).collect()
}

/// A guest descriptor handle: a guest-owned heap index and the version of its contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GuestDesc {
    index: u32,
    generation: u32,
}

impl GuestDesc {
    /// The guest heap index.
    pub const fn index(self) -> u32 {
        self.index
    }
}

/// Where a guest descriptor write lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct GuestWrite {
    /// The new contents' handle (the old handle of this index becomes stale).
    pub handle: GuestDesc,
    /// The host slot to write the translated descriptor into.
    pub slot: DescSlot,
    /// Its byte offset in the host heap.
    pub offset: u64,
    /// `Some(seq)` when the previous host slot was in flight: the write went to a fresh slot (rename) and the old one
    /// frees once submission `seq` completed. `None` when the slot was rewritten in place.
    pub renamed: Option<u64>,
}

/// Packs a guest entry: generation in the high half, host slot plus one in the low half (0 = none).
fn pack(generation: u32, host: Option<u32>) -> u64 {
    (u64::from(generation) << 32) | host.map_or(0, |h| u64::from(h) + 1)
}

/// Set in a guest entry while one writer decides between rewriting its host slot in place and renaming (the claim of
/// [`GuestSlotTable::write`]). Host slots stay below `2^31 - 1`, so the bit never belongs to a slot number.
const CLAIM: u64 = 1 << 31;

fn unpack(v: u64) -> (u32, Option<u32>) {
    ((v >> 32) as u32, ((v & !CLAIM) as u32).checked_sub(1))
}

fn claimed(v: u64) -> bool {
    v & CLAIM != 0
}

/// A bounded multi-producer ring of host slot indices (one sequence word per cell). Capacity is a power of two at
/// least the slot count, and a slot is in the ring at most once, so a push never finds it full.
struct SlotRing {
    seq: Box<[AtomicU64]>,
    val: Box<[AtomicU32]>,
    mask: u64,
    enq: AtomicU64,
    deq: AtomicU64,
}

impl SlotRing {
    fn new(slots: u32) -> Self {
        let cap = u64::from(slots.max(1)).next_power_of_two();
        Self {
            seq: (0..cap).map(AtomicU64::new).collect(),
            val: (0..cap).map(|_| AtomicU32::new(0)).collect(),
            mask: cap - 1,
            enq: AtomicU64::new(0),
            deq: AtomicU64::new(0),
        }
    }

    fn push(&self, slot: u32) -> bool {
        loop {
            let pos = self.enq.load(Ordering::Relaxed);
            let i = (pos & self.mask) as usize;
            let seq = self.seq[i].load(Ordering::Acquire);
            if seq == pos {
                if self.enq.compare_exchange_weak(pos, pos + 1, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                    self.val[i].store(slot, Ordering::Relaxed);
                    self.seq[i].store(pos + 1, Ordering::Release);
                    return true;
                }
            } else if seq < pos {
                return false;
            }
        }
    }

    fn pop(&self) -> Option<u32> {
        loop {
            let pos = self.deq.load(Ordering::Relaxed);
            let i = (pos & self.mask) as usize;
            let seq = self.seq[i].load(Ordering::Acquire);
            if seq == pos + 1 {
                if self.deq.compare_exchange_weak(pos, pos + 1, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                    let v = self.val[i].load(Ordering::Relaxed);
                    self.seq[i].store(pos + self.mask + 1, Ordering::Release);
                    return Some(v);
                }
            } else if seq < pos + 1 {
                return None;
            }
        }
    }

    fn len(&self) -> u64 {
        self.enq.load(Ordering::Acquire).saturating_sub(self.deq.load(Ordering::Acquire))
    }
}

/// A guest-indexed descriptor heap (`ID3D12DescriptorHeap`-style), preallocated and lock-free (spec 19 F2): the guest
/// owns the indices and may overwrite any of them from any thread (`Create*View`, `CopyDescriptors`), while
/// submissions may still read the old contents.
///
/// Storage, all sized in [`GuestSlotTable::new`]: one word per guest index (generation high, host slot plus one low);
/// one word per host slot holding the highest submission sequence that read it (0 = never); the free host slots as a
/// lock-free stack with an ABA tag in its head word; a bounded multi-producer ring of retired slots.
///
/// An overwrite rewrites its host slot in place when no submission read it or every reader completed (the owner's
/// `done_seq`), else renames to a fresh slot and retires the old one (I9: never a wait, never a rewrite of what the
/// GPU may read). Every write bumps the index's generation, so a [`GuestDesc`] resolved earlier is refused afterwards
/// (`GuestStale`). One writer per index at a time is the guest's contract [A]\*: a lost compare-exchange returns
/// [`SlotError::Race`] and changes nothing. [`GuestSlotTable::used_at`] and [`GuestSlotTable::retire_completed`] are
/// owner-only (the submission thread); the owner stamps a slot before re-checking its handle, so a write racing an
/// execute is seen as a stale handle there.
pub struct GuestSlotTable {
    first: u64,
    stride: u64,
    entries: Box<[AtomicU64]>,
    reads: Box<[AtomicU64]>,
    links: Box<[AtomicU32]>,
    head: AtomicU64,
    free: AtomicU32,
    retired: SlotRing,
    done: AtomicU64,
}

impl GuestSlotTable {
    /// `guest_len` guest indices over host slots of `layout` (which should hold at least `guest_len` slots plus
    /// headroom for renames in flight). Every buffer is allocated here; nothing allocates afterwards.
    pub fn new(guest_len: u32, layout: SpaceLayout) -> Result<Self, SlotError> {
        let SpaceLayout { reserved, size, align, heap_bytes } = layout;
        if guest_len == 0 || !align.is_power_of_two() || size == 0 {
            return Err(SlotError::Layout);
        }
        let first = reserved.checked_next_multiple_of(align).ok_or(SlotError::Layout)?;
        let stride = size.checked_next_multiple_of(align).ok_or(SlotError::Layout)?;
        let n = heap_bytes.checked_sub(first).ok_or(SlotError::Layout)? / stride;
        let n = u32::try_from(n).unwrap_or(u32::MAX).min((CLAIM - 2) as u32);
        if n == 0 {
            return Err(SlotError::Layout);
        }
        // Slot i links to i + 1 (stored plus one; 0 ends the stack); the head holds slot 0.
        let links = (0..n).map(|i| AtomicU32::new(if i + 1 < n { i + 2 } else { 0 })).collect();
        Ok(Self {
            first,
            stride,
            entries: (0..guest_len).map(|_| AtomicU64::new(0)).collect(),
            reads: (0..n).map(|_| AtomicU64::new(0)).collect(),
            links,
            head: AtomicU64::new(1),
            free: AtomicU32::new(n),
            retired: SlotRing::new(n),
            done: AtomicU64::new(0),
        })
    }

    /// Number of guest indices.
    pub fn len(&self) -> u32 {
        self.entries.len() as u32
    }

    /// Always false: a table has at least one index.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of host slots.
    pub fn capacity(&self) -> u32 {
        self.reads.len() as u32
    }

    /// Free host slots now.
    pub fn free_slots(&self) -> u32 {
        self.free.load(Ordering::Acquire)
    }

    /// Retired host slots waiting for their readers.
    pub fn retiring(&self) -> u64 {
        self.retired.len()
    }

    fn pop_free(&self) -> Option<u32> {
        let mut h = self.head.load(Ordering::Acquire);
        loop {
            let top = (h as u32).checked_sub(1)?;
            let next = self.links.get(top as usize)?.load(Ordering::Relaxed);
            let new = ((h >> 32).wrapping_add(1) << 32) | u64::from(next);
            match self.head.compare_exchange_weak(h, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    self.free.fetch_sub(1, Ordering::AcqRel);
                    return Some(top);
                }
                Err(now) => h = now,
            }
        }
    }

    fn push_free(&self, slot: u32) {
        let Some(link) = self.links.get(slot as usize) else { return };
        let mut h = self.head.load(Ordering::Acquire);
        loop {
            link.store(h as u32, Ordering::Relaxed);
            let new = ((h >> 32).wrapping_add(1) << 32) | (u64::from(slot) + 1);
            match self.head.compare_exchange_weak(h, new, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    self.free.fetch_add(1, Ordering::AcqRel);
                    return;
                }
                Err(now) => h = now,
            }
        }
    }

    fn entry(&self, index: u32) -> Result<&AtomicU64, SlotError> {
        self.entries.get(index as usize).ok_or(SlotError::GuestIndex(index))
    }

    fn slot_offset(&self, slot: u32) -> u64 {
        self.first + u64::from(slot) * self.stride
    }

    /// The guest writes `index` (any thread): returns where the new descriptor goes. On error (`Exhausted`, `Race`,
    /// `GuestIndex`) the index keeps its old contents and handle. Wait-free apart from the free-stack pop.
    ///
    /// I9 against the owner's stamp ([`GuestSlotTable::used_at`]): the writer first claims the entry (sets [`CLAIM`]
    /// with a compare-exchange), only then reads the slot's last reader, then publishes the new contents. The owner
    /// stamps the slot first, then re-checks the entry and refuses a claimed or changed one. In the single total
    /// order of these `SeqCst` operations either the owner's re-check precedes the claim, so the writer sees the
    /// stamp and renames, or it follows it, so the owner refuses the handle (`GuestStale`): a slot a submission may
    /// still read is never rewritten in place. While claimed, `resolve` still returns the old contents (a list
    /// recorded against them is refused at execute), and every other writer, `copy` and `clear` see `Race`.
    pub fn write(&self, index: u32) -> Result<GuestWrite, SlotError> {
        let entry = self.entry(index)?;
        let cur = entry.load(Ordering::SeqCst);
        if claimed(cur) {
            return Err(SlotError::Race);
        }
        let (generation, host) = unpack(cur);
        entry.compare_exchange(cur, cur | CLAIM, Ordering::SeqCst, Ordering::Relaxed).map_err(|_| SlotError::Race)?;
        let done = self.done.load(Ordering::SeqCst);
        #[allow(unused_mut)]
        let mut in_place = host.filter(|&h| self.reads.get(h as usize).is_some_and(|r| r.load(Ordering::SeqCst) <= done));
        #[cfg(feature = "fault-injection")]
        if in_place.is_none() && host.is_some() && crate::fault::armed(crate::fault::Fault::DescInPlace) {
            crate::fault::hit(crate::fault::Fault::DescInPlace);
            in_place = host;
        }
        let (slot, old) = match in_place {
            Some(h) => (h, None),
            None => match self.pop_free() {
                Some(s) => (s, host),
                None => {
                    // Only the claimer stores a claimed entry: the old contents and handle come back unchanged.
                    entry.store(cur, Ordering::SeqCst);
                    return Err(SlotError::Exhausted(Vec::new()));
                }
            },
        };
        let generation = generation.wrapping_add(1);
        entry.store(pack(generation, Some(slot)), Ordering::SeqCst);
        let renamed = old.map(|o| self.retire(o));
        Ok(GuestWrite { handle: GuestDesc { index, generation }, slot: DescSlot { index: slot, generation: 0 }, offset: self.slot_offset(slot), renamed })
    }

    /// Puts `slot` in the retired ring; returns the submission it waits for.
    fn retire(&self, slot: u32) -> u64 {
        let seq = self.reads.get(slot as usize).map_or(0, |r| r.load(Ordering::SeqCst));
        // Each slot is in the ring at most once and the ring holds every slot: the push cannot fail.
        let _ = self.retired.push(slot);
        seq
    }

    /// `CopyDescriptors` of one index: `dst` is written (see [`GuestSlotTable::write`]); returns the host slot to copy
    /// from (still holding `src`'s contents: a rename only retires behind the GPU) and the write. `src == dst` and an
    /// unwritten `src` are `GuestIndex`.
    pub fn copy(&self, src: u32, dst: u32) -> Result<(DescSlot, GuestWrite), SlotError> {
        let v = self.entry(src)?.load(Ordering::Acquire);
        if claimed(v) {
            return Err(SlotError::Race);
        }
        let (_, from) = unpack(v);
        let from = from.filter(|_| src != dst).ok_or(SlotError::GuestIndex(src))?;
        Ok((DescSlot { index: from, generation: 0 }, self.write(dst)?))
    }

    /// The current contents of `index`: its handle and host slot; `None` when never written or cleared. One
    /// `Acquire` load, wait-free, any thread.
    pub fn resolve(&self, index: u32) -> Option<(GuestDesc, DescSlot)> {
        let (generation, host) = unpack(self.entries.get(index as usize)?.load(Ordering::Acquire));
        host.map(|h| (GuestDesc { index, generation }, DescSlot { index: h, generation: 0 }))
    }

    fn current(&self, h: GuestDesc) -> Result<u32, SlotError> {
        let v = self.entry(h.index)?.load(Ordering::SeqCst);
        let (generation, host) = unpack(v);
        host.filter(|_| generation == h.generation && !claimed(v)).ok_or(SlotError::GuestStale(h))
    }

    /// Host heap offset of `h`'s contents; `GuestStale` once the index was overwritten or cleared.
    pub fn offset(&self, h: GuestDesc) -> Result<u64, SlotError> {
        self.current(h).map(|s| self.slot_offset(s))
    }

    /// Host heap offset of a slot handed out by this table.
    pub fn slot_offset_of(&self, slot: DescSlot) -> u64 {
        self.slot_offset(slot.index)
    }

    /// Owner only: records that submission `seq` (from 1, increasing) reads `h`, so a later overwrite renames.
    /// Stamps first, then re-checks the handle: a write that raced in (claimed or published) is `GuestStale`.
    pub fn used_at(&self, h: GuestDesc, seq: u64) -> Result<(), SlotError> {
        let slot = self.current(h)?;
        if let Some(r) = self.reads.get(slot as usize) {
            r.fetch_max(seq, Ordering::SeqCst);
        }
        if self.current(h)? != slot {
            return Err(SlotError::GuestStale(h));
        }
        Ok(())
    }

    /// The guest drops `index`'s contents; its host slot retires behind its readers. Returns the submission it waits
    /// for (0: free at the next poll).
    pub fn clear(&self, index: u32) -> Result<u64, SlotError> {
        let entry = self.entry(index)?;
        let cur = entry.load(Ordering::SeqCst);
        if claimed(cur) {
            return Err(SlotError::Race);
        }
        let (generation, host) = unpack(cur);
        entry.compare_exchange(cur, pack(generation.wrapping_add(1), None), Ordering::SeqCst, Ordering::Relaxed).map_err(|_| SlotError::Race)?;
        Ok(host.map_or(0, |h| self.retire(h)))
    }

    /// Owner only: publishes `done_seq` (every submission up to it completed), so a later overwrite of a slot whose
    /// readers all completed rewrites it in place, and frees the retired slots whose readers completed. Returns how
    /// many were freed. A query, never a wait; no allocation.
    pub fn retire_completed(&self, done_seq: u64) -> usize {
        self.done.fetch_max(done_seq, Ordering::AcqRel);
        let done = self.done.load(Ordering::Acquire);
        let mut freed = 0;
        for _ in 0..self.retired.len() {
            let Some(slot) = self.retired.pop() else { break };
            let read = self.reads.get(slot as usize).map_or(0, |r| r.load(Ordering::SeqCst));
            if read <= done {
                if let Some(r) = self.reads.get(slot as usize) {
                    r.store(0, Ordering::SeqCst);
                }
                self.push_free(slot);
                freed += 1;
            } else {
                let _ = self.retired.push(slot);
            }
        }
        freed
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
    fn nondominated_scales_and_deduplicates() -> Result<(), SlotError> {
        // 50,000 retiring slots used on two queues (the old pairwise loop compared every pair of an anti-chain).
        let q1 = QueueId::new(1).ok_or(SlotError::Layout)?;
        let mut s = SlotSpace::new(SpaceLayout { reserved: 0, size: 32, align: 32, heap_bytes: 50_000 * 32 })?;
        for i in 0..50_000u64 {
            let slot = s.alloc()?;
            s.used_at(slot, Point { queue: QueueId::MAIN, value: 1_000 + i % 64 })?;
            s.used_at(slot, Point { queue: q1, value: 2_000 - i % 64 })?;
            s.retire(slot)?;
        }
        let Err(SlotError::Exhausted(front)) = s.alloc() else { return Err(SlotError::Layout) };
        assert_eq!(front.len(), 64, "64 distinct incomparable conditions survive deduplication");
        Ok(())
    }

    #[test]
    fn guest_indexed_overwrite_renames_in_flight_slots() -> Result<(), SlotError> {
        let t = GuestSlotTable::new(4, SpaceLayout { reserved: 0, size: 32, align: 32, heap_bytes: 6 * 32 })?;
        assert_eq!((t.len(), t.resolve(2), t.write(4).err()), (4, None, Some(SlotError::GuestIndex(4))));
        let w0 = t.write(2)?;
        assert_eq!((w0.renamed, t.resolve(2)), (None, Some((w0.handle, w0.slot))));
        // Rewritten before any submission read it: same host slot, new version; the old handle is stale.
        let w1 = t.write(2)?;
        assert_eq!((w1.slot, w1.renamed), (w0.slot, None));
        assert_eq!(t.offset(w0.handle), Err(SlotError::GuestStale(w0.handle)));
        t.used_at(w1.handle, 5)?;
        // In flight: the overwrite goes to a fresh host slot; the old one retires behind 5.
        let w2 = t.write(2)?;
        assert_ne!(w2.slot, w1.slot);
        assert_eq!((w2.renamed, t.retiring()), (Some(5), 1));
        assert_eq!(t.used_at(w1.handle, 5), Err(SlotError::GuestStale(w1.handle)));
        // CopyDescriptors 2 -> 3 reads 2's host slot; a self-copy or an unwritten source is refused.
        let (from, w3) = t.copy(2, 3)?;
        assert_eq!((from, w3.handle.index()), (w2.slot, 3));
        assert_eq!(t.copy(1, 0).err(), Some(SlotError::GuestIndex(1)));
        assert_eq!(t.copy(3, 3).err(), Some(SlotError::GuestIndex(3)));
        assert_eq!(t.retire_completed(4), 0);
        assert_eq!(t.retire_completed(5), 1);
        assert_eq!(t.clear(3)?, 0);
        assert_eq!((t.resolve(3), t.offset(w3.handle)), (None, Err(SlotError::GuestStale(w3.handle))));
        Ok(())
    }

    /// A heap at 100 %: every guest index live and used. Once every submission completed, overwriting each index
    /// reuses its host slot in place instead of failing with `Exhausted`; a slot still in flight renames as before.
    #[test]
    fn full_heap_overwrites_in_place_after_completion() -> Result<(), SlotError> {
        let t = GuestSlotTable::new(4, SpaceLayout { reserved: 0, size: 32, align: 32, heap_bytes: 4 * 32 })?;
        let mut slots = Vec::new();
        for i in 0..4 {
            let w = t.write(i)?;
            t.used_at(w.handle, 5)?;
            slots.push(w.slot);
        }
        assert_eq!(t.free_slots(), 0);
        assert!(matches!(t.write(0), Err(SlotError::Exhausted(_))), "in flight, nothing free: a rename cannot fit");
        assert_eq!(t.retire_completed(5), 0, "nothing was retiring");
        for i in 0..4 {
            let w = t.write(i)?;
            assert_eq!((w.slot, w.renamed), (slots[i as usize], None));
            t.used_at(w.handle, 6)?;
        }
        assert!(matches!(t.write(1), Err(SlotError::Exhausted(_))), "reused slots are in flight again at 6");
        assert_eq!((t.free_slots(), t.retiring()), (0, 0));
        Ok(())
    }

    /// Writers on several threads never lose or share a slot: every rename retires, and all slots come back.
    #[test]
    fn concurrent_writers_keep_every_slot() -> Result<(), SlotError> {
        let t = GuestSlotTable::new(64, SpaceLayout { reserved: 0, size: 32, align: 32, heap_bytes: 256 * 32 })?;
        std::thread::scope(|s| {
            for k in 0..4u32 {
                let t = &t;
                s.spawn(move || {
                    for round in 0..200u64 {
                        for i in (k * 16)..(k * 16 + 16) {
                            if let Ok(w) = t.write(i) {
                                let _ = t.used_at(w.handle, round + 1);
                            }
                        }
                        if k == 0 {
                            t.retire_completed(round.saturating_sub(2));
                        }
                    }
                });
            }
        });
        t.retire_completed(u64::MAX);
        let mut live: Vec<u32> = (0..64).filter_map(|i| t.resolve(i)).map(|(_, s)| s.index()).collect();
        let n = live.len() as u32;
        live.sort_unstable();
        live.dedup();
        assert_eq!((live.len() as u32, t.free_slots() + n, t.retiring()), (n, t.capacity(), 0), "no slot shared, none lost");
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
