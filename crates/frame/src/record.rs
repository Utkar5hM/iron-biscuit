//! Lock-free, thread-local command recording summaries (the recording half of spec 08 section 6 tracking).
//!
//! Recording threads (one per guest command list) build a [`RecordList`] each, holding only `&AliasBitmap`: no
//! `&mut SlotWriters`, no page table, no remap state. A command's guest ranges are stored as sorted, coalesced
//! [`PageRun`]s (one entry per range, never one per 64 KiB page), each tagged with whether any of its pages may
//! alias another guest page ([`AliasBitmap::any_in`], a word-wise scan of atomics).
//!
//! At execute time the owner thread merges the lists of one submission in order with
//! [`crate::track::SlotWriters::merge_recorded`]: un-aliased runs only feed the I3 epoch merge and the page-table
//! usage (once per submission, coalesced), and only aliased runs are resolved page by page to physical slots for the
//! I10 hazard machine. A sequential cross-alias write after write asks for a barrier there instead of skipping the
//! command; two aliases written within one command are still refused.
//!
//! The bitmap is conservative: a set bit only costs the slow path, a clear bit must mean "no cross-alias hazard is
//! possible". The memory owner sets both pages' bits when it publishes an alias, and clears a page's bit only through
//! [`AliasBitmap::refresh`] (slot bound once and no hazard entry left). A run's tag is a recording-time snapshot:
//! the merge re-checks it against the bitmap, so an alias published after recording is never missed.
//!
//! Slice 7 (spec 19 F1): a list is preallocated once ([`RecordList::with_caps`]); [`RecordList::record`],
//! [`RecordList::barrier`] and [`RecordList::desc`] never allocate, lock or touch shared mutable state, and a full
//! list returns [`DrawError::Full`] with nothing recorded. Between stretches of commands the recorder may call
//! [`RecordList::grow`] (spec 24 B1): capacity grows in fixed chunks up to [`RecordCaps::MAX`] and is kept by
//! [`RecordList::clear`], so a list that recorded as much before grows no more. A command with an aliased run is a *cut*
//! ([`RecordList::is_cut`]): the recorder starts a new host segment before it, so an execute-time barrier has a
//! place to go (spec 19 D3).

use crate::cbv::PageSpan;
use crate::slots::GuestDesc;
use crate::track::{Access, DrawError, SlotWriters, Use};
use biscuit_mem::page::{GuestPage, PageTable};
use biscuit_mem::pool::PagePool;
use std::collections::TryReserveError;
use std::sync::atomic::{AtomicU64, Ordering};

/// One bit per guest page: "this page may share its physical slot with another guest page". Shared by reference
/// between recording threads; reads and writes are relaxed atomics (the owner publishes before recording starts).
pub struct AliasBitmap {
    words: Box<[AtomicU64]>,
}

impl AliasBitmap {
    /// A bitmap covering page numbers `0..pages` (2^24 pages, the whole guest space, is 2 MiB), all clear.
    pub fn new(pages: u32) -> Self {
        Self { words: (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect() }
    }

    /// Marks `page` as aliased (call for the source and the new page when an alias is published). Pages beyond the
    /// bitmap are ignored (and read as aliased by [`AliasBitmap::any_in`]).
    pub fn set(&self, page: GuestPage) {
        if let Some(w) = self.words.get((page.number() / 64) as usize) {
            w.fetch_or(1 << (page.number() % 64), Ordering::Relaxed);
        }
    }

    /// Re-derives `page`'s bit: set while its slot is bound at several guest pages, or while `writers` still holds
    /// a hazard entry for the slot (an unsynchronised access through a former alias); clear otherwise.
    pub fn refresh(&self, page: GuestPage, table: &PageTable, pool: &PagePool, writers: &SlotWriters) {
        let Some(w) = self.words.get((page.number() / 64) as usize) else { return };
        let slot = table.get(page).and_then(|r| r.slot);
        let aliased = slot.is_some_and(|s| pool.refs(s).is_some_and(|n| n > 1) || writers.has_entries(s));
        let bit = 1 << (page.number() % 64);
        if aliased {
            w.fetch_or(bit, Ordering::Relaxed);
        } else {
            w.fetch_and(!bit, Ordering::Relaxed);
        }
    }

    /// True when `page` is marked.
    pub fn get(&self, page: GuestPage) -> bool {
        self.any_in(PageSpan { first: page.number(), count: 1 })
    }

    /// True when any page of `span` is marked (or lies beyond the bitmap). One word per 64 pages.
    pub fn any_in(&self, span: PageSpan) -> bool {
        let (first, end) = (u64::from(span.first), u64::from(span.first) + u64::from(span.count));
        let mut p = first;
        while p < end {
            let Some(w) = self.words.get((p / 64) as usize) else { return true };
            let lo = p % 64;
            let hi = (end - (p - lo)).min(64);
            let mask = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
            if w.load(Ordering::Relaxed) & mask != 0 {
                return true;
            }
            p += hi - lo;
        }
        false
    }
}

/// A run of guest pages one command accesses the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRun {
    /// The pages.
    pub span: PageSpan,
    /// Written (possibly also read).
    pub write: bool,
    /// Some page of the run was marked in the [`AliasBitmap`] when recorded.
    pub aliased: bool,
}

impl PageRun {
    /// The access.
    pub fn access(&self) -> Access {
        if self.write { Access::Write } else { Access::Read }
    }

    fn end(&self) -> u32 {
        self.span.first + self.span.count
    }
}

/// One recorded item of a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Item {
    /// A command: its runs are `runs[start..end]`.
    Draw { start: u32, end: u32 },
    /// The guest's barrier.
    Barrier,
}

/// Capacities of one [`RecordList`], fixed at creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordCaps {
    /// Commands and barriers.
    pub items: u32,
    /// Page runs across every command (a command needs at most one per use before coalescing).
    pub runs: u32,
    /// Descriptor handles ([`RecordList::desc`]).
    pub descs: u32,
    /// Commands that start a new segment.
    pub cuts: u32,
}

impl RecordCaps {
    /// The capacities of [`RecordList::new`], and the chunk [`RecordList::grow`] adds per step. Each is at least the
    /// headroom one D3D12 replay reserves, so a new list does not grow on its first replay.
    pub const DEFAULT: Self = Self { items: 16384, runs: 65536, descs: 32768, cuts: 4096 };
    /// The most [`RecordList::grow`] reaches (the documented cap): 32,768 commands and barriers, 8 guest ranges and 4
    /// descriptor handles per entry on average (a list past it is refused whole). About 5 MiB of buffers at the cap.
    pub const MAX: Self = Self { items: 32768, runs: 262_144, descs: 131_072, cuts: 4096 };
}

/// A descriptor handle a command read, resolved at record time (spec 19 D2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescUse {
    /// Item index of the command that reads it (the next command when recorded before it).
    pub item: u32,
    /// The handle.
    pub desc: GuestDesc,
}

/// The access summary of one guest command list, recorded on its own thread. Storage is allocated once.
#[derive(Clone, Debug)]
pub struct RecordList {
    pub(crate) items: Vec<Item>,
    pub(crate) runs: Vec<PageRun>,
    pub(crate) descs: Vec<DescUse>,
    pub(crate) cuts: Vec<u32>,
    caps: RecordCaps,
}

impl Default for RecordList {
    fn default() -> Self {
        Self::new()
    }
}

impl RecordList {
    /// Empty, with [`RecordCaps::DEFAULT`].
    pub fn new() -> Self {
        Self::with_caps(RecordCaps::DEFAULT)
    }

    /// Empty, with every buffer allocated once at `caps`. Nothing allocates afterwards.
    pub fn with_caps(caps: RecordCaps) -> Self {
        let n = |c: u32| c as usize;
        Self {
            items: Vec::with_capacity(n(caps.items)),
            runs: Vec::with_capacity(n(caps.runs)),
            descs: Vec::with_capacity(n(caps.descs)),
            cuts: Vec::with_capacity(n(caps.cuts)),
            caps,
        }
    }

    /// The capacities.
    pub fn caps(&self) -> RecordCaps {
        self.caps
    }

    /// Makes room for at least `headroom` more of each kind, in [`RecordCaps::DEFAULT`] chunks, never past
    /// [`RecordCaps::MAX`]: the only call that allocates, made outside the per-command path. Returns the new
    /// capacities (a kind already at its cap stays there and refuses with [`DrawError::Full`] once full). An
    /// allocation failure is returned, never an abort; a kind's capacity changes only after its reservation succeeded.
    pub fn grow(&mut self, headroom: RecordCaps) -> Result<RecordCaps, TryReserveError> {
        fn to(v: &mut Vec<impl Sized>, cap: &mut u32, need: u32, chunk: u32, max: u32) -> Result<(), TryReserveError> {
            // Clamped to `max` before rounding, so a huge `need` cannot overflow.
            let want = (v.len() as u32).saturating_add(need).min(max);
            if want > *cap && *cap < max {
                let next = (want.div_ceil(chunk) * chunk).min(max);
                v.try_reserve_exact(next as usize - v.len())?;
                *cap = next;
            }
            Ok(())
        }
        let (c, d, m) = (&mut self.caps, RecordCaps::DEFAULT, RecordCaps::MAX);
        to(&mut self.items, &mut c.items, headroom.items, d.items, m.items)?;
        to(&mut self.runs, &mut c.runs, headroom.runs, d.runs, m.runs)?;
        to(&mut self.descs, &mut c.descs, headroom.descs, d.descs, m.descs)?;
        to(&mut self.cuts, &mut c.cuts, headroom.cuts, d.cuts, m.cuts)?;
        Ok(self.caps)
    }

    /// Empties the list, keeping its allocations (command-list reset).
    pub fn clear(&mut self) {
        self.items.clear();
        self.runs.clear();
        self.descs.clear();
        self.cuts.clear();
    }

    /// Items recorded (commands and barriers).
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// True when nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Runs recorded across every command.
    pub fn runs(&self) -> usize {
        self.runs.len()
    }

    /// Every descriptor handle recorded, in order.
    pub fn descs(&self) -> &[DescUse] {
        &self.descs
    }

    /// Item indices of the commands that start a new segment (ascending).
    pub fn cuts(&self) -> &[u32] {
        &self.cuts
    }

    /// True when the command at `item` starts a new segment.
    pub fn is_cut(&self, item: u32) -> bool {
        self.cuts.last() == Some(&item) || self.cuts.binary_search(&item).is_ok()
    }

    /// Records one command's `uses`; returns its item index (what [`crate::track::CommandSync`] reports). A bad range
    /// or a full list records nothing ([`DrawError::Range`], [`DrawError::Full`]). When a run is aliased the command
    /// is a cut ([`RecordList::is_cut`]). Costs O(uses log uses) plus one bitmap word per 64 pages: no map lookups
    /// and no allocation.
    pub fn record(&mut self, uses: &[Use], aliases: &AliasBitmap) -> Result<u32, DrawError> {
        let start = self.runs.len();
        let index = self.items.len();
        if index >= self.caps.items as usize || start + uses.len() > self.caps.runs as usize {
            return Err(DrawError::Full);
        }
        let index = u32::try_from(index).map_err(|_| DrawError::Full)?;
        for u in uses {
            match PageSpan::of(u.addr, u.len) {
                Ok(span) => self.runs.push(PageRun { span, write: u.access == Access::Write, aliased: aliases.any_in(span) }),
                Err(e) => {
                    self.runs.truncate(start);
                    return Err(DrawError::Range(e));
                }
            }
        }
        let cut = self.runs[start..].iter().any(|r| r.aliased);
        if cut && self.cuts.len() >= self.caps.cuts as usize {
            self.runs.truncate(start);
            return Err(DrawError::Full);
        }
        let cmd = &mut self.runs[start..];
        cmd.sort_unstable_by_key(|r| (r.write, r.aliased, r.span.first));
        // Coalesce overlapping or adjacent runs of the same access and alias tag, in place.
        let mut kept = 0usize;
        for i in 0..cmd.len() {
            let r = cmd[i];
            match kept.checked_sub(1).map(|k| &mut cmd[k]) {
                Some(last) if last.write == r.write && last.aliased == r.aliased && r.span.first <= last.end() => {
                    last.span.count = last.end().max(r.end()) - last.span.first;
                }
                _ => {
                    cmd[kept] = r;
                    kept += 1;
                }
            }
        }
        self.runs.truncate(start + kept);
        self.items.push(Item::Draw { start: start as u32, end: self.runs.len() as u32 });
        if cut {
            self.cuts.push(index);
        }
        Ok(index)
    }

    /// Records that the next command reads `desc` (call before that command's [`RecordList::record`]). A full list
    /// records nothing and returns [`DrawError::Full`].
    pub fn desc(&mut self, desc: GuestDesc) -> Result<(), DrawError> {
        if self.descs.len() >= self.caps.descs as usize {
            return Err(DrawError::Full);
        }
        let item = u32::try_from(self.items.len()).map_err(|_| DrawError::Full)?;
        self.descs.push(DescUse { item, desc });
        Ok(())
    }

    /// Drops the descriptor handles recorded after the last command (the command that would read them was refused).
    pub fn drop_pending_descs(&mut self) {
        let next = self.items.len() as u32;
        while self.descs.last().is_some_and(|d| d.item >= next) {
            self.descs.pop();
        }
    }

    /// Records the guest's barrier between the commands before and after it; false (nothing recorded) when the
    /// list is full, which the recorder treats as [`DrawError::Full`].
    pub fn barrier(&mut self) -> bool {
        if self.items.len() >= self.caps.items as usize {
            return false;
        }
        self.items.push(Item::Barrier);
        true
    }
}

/// Sorts `runs` by (access, first page) and merges overlapping or adjacent runs of the same access. A page may stay
/// in one read run and one write run: usage recording is idempotent per submission point.
pub(crate) fn coalesce(runs: &mut Vec<PageRun>) {
    runs.sort_unstable_by_key(|r| (r.write, r.span.first));
    let mut kept = 0usize;
    for i in 0..runs.len() {
        let r = runs[i];
        match kept.checked_sub(1).map(|k| &mut runs[k]) {
            Some(last) if last.write == r.write && r.span.first <= last.end() => {
                last.span.count = last.end().max(r.end()) - last.span.first;
                last.aliased |= r.aliased;
            }
            _ => {
                runs[kept] = r;
                kept += 1;
            }
        }
    }
    runs.truncate(kept);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(first: u32, count: u32, write: bool) -> PageRun {
        PageRun { span: PageSpan { first, count }, write, aliased: false }
    }

    #[test]
    fn bitmap_spans_words() {
        let b = AliasBitmap::new(256);
        assert!(!b.any_in(PageSpan { first: 0, count: 256 }));
        b.set(GuestPage::new(130).unwrap_or_else(|| unreachable!()));
        assert!(b.any_in(PageSpan { first: 0, count: 256 }) && b.any_in(PageSpan { first: 130, count: 1 }));
        assert!(!b.any_in(PageSpan { first: 0, count: 130 }) && !b.any_in(PageSpan { first: 131, count: 125 }));
        assert!(b.any_in(PageSpan { first: 64, count: 67 }) && b.any_in(PageSpan { first: 250, count: 10 }), "beyond = aliased");
    }

    #[test]
    fn record_coalesces_per_command() -> Result<(), DrawError> {
        let (mut l, b) = (RecordList::new(), AliasBitmap::new(1 << 10));
        // A 64 MiB buffer read twice plus an overlapping constant read: one run of 1024 pages.
        let big = Use::read(0, 64 << 20);
        assert_eq!(l.record(&[big, Use::read(0x10, 32), big], &b)?, 0);
        assert_eq!((l.runs(), l.runs[0].span), (1, PageSpan { first: 0, count: 1024 }));
        assert!(l.barrier());
        assert_eq!(l.record(&[Use::write(0x2_0000, 16), Use::read(0x1_0000, 0x2_0000)], &b)?, 2);
        assert_eq!(l.runs(), 3, "a read run and a write run");
        assert!(l.record(&[Use::read(0, 0)], &b).is_err());
        assert_eq!((l.len(), l.runs()), (3, 3));
        // Preallocated: a full list refuses and stays valid.
        let mut f = RecordList::with_caps(RecordCaps { items: 1, runs: 1, descs: 0, cuts: 0 });
        assert_eq!((f.record(&[big, big], &b), f.record(&[big], &b), f.record(&[big], &b)), (Err(DrawError::Full), Ok(0), Err(DrawError::Full)));
        b.set(GuestPage::new(0).unwrap_or_else(|| unreachable!()));
        f.clear();
        assert_eq!((f.record(&[big], &b), f.len()), (Err(DrawError::Full), 0), "an aliased command needs a cut slot");
        let huge = RecordCaps { items: u32::MAX, runs: u32::MAX, descs: u32::MAX, cuts: u32::MAX };
        assert_eq!(RecordList::with_caps(RecordCaps { items: 0, runs: 0, descs: 0, cuts: 0 }).grow(huge).ok(), Some(RecordCaps::MAX));
        Ok(())
    }

    #[test]
    fn submission_coalesce_per_access() {
        let mut v = vec![run(10, 10, false), run(12, 2, true), run(0, 5, true), run(5, 3, true), run(19, 4, false)];
        coalesce(&mut v);
        assert_eq!(v, [run(10, 13, false), run(0, 8, true), run(12, 2, true)]);
    }
}
