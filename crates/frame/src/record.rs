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

use crate::cbv::PageSpan;
use crate::track::{Access, DrawError, SlotWriters, Use};
use biscuit_mem::page::{GuestPage, PageTable};
use biscuit_mem::pool::PagePool;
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

/// The access summary of one guest command list, recorded on its own thread.
#[derive(Clone, Debug, Default)]
pub struct RecordList {
    pub(crate) items: Vec<Item>,
    pub(crate) runs: Vec<PageRun>,
}

impl RecordList {
    /// Empty.
    pub fn new() -> Self {
        Self::default()
    }

    /// Empties the list, keeping its allocations (command-list reset).
    pub fn clear(&mut self) {
        self.items.clear();
        self.runs.clear();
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

    /// Records one command's `uses`; returns its item index (what [`crate::track::CommandSync`] reports). A bad range
    /// records nothing. Costs O(uses log uses) plus one bitmap word per 64 pages: no map lookups.
    pub fn record(&mut self, uses: &[Use], aliases: &AliasBitmap) -> Result<u32, DrawError> {
        let start = self.runs.len();
        for u in uses {
            match PageSpan::of(u.addr, u.len) {
                Ok(span) => self.runs.push(PageRun { span, write: u.access == Access::Write, aliased: aliases.any_in(span) }),
                Err(e) => {
                    self.runs.truncate(start);
                    return Err(DrawError::Range(e));
                }
            }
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
        let index = u32::try_from(self.items.len()).map_err(|_| DrawError::Range(crate::cbv::CbvError::OutOfRange))?;
        self.items.push(Item::Draw { start: start as u32, end: self.runs.len() as u32 });
        Ok(index)
    }

    /// Records the guest's barrier between the commands before and after it.
    pub fn barrier(&mut self) {
        self.items.push(Item::Barrier);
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
        l.barrier();
        assert_eq!(l.record(&[Use::write(0x2_0000, 16), Use::read(0x1_0000, 0x2_0000)], &b)?, 2);
        assert_eq!(l.runs(), 3, "a read run and a write run");
        assert!(l.record(&[Use::read(0, 0)], &b).is_err());
        assert_eq!((l.len(), l.runs()), (3, 3));
        Ok(())
    }

    #[test]
    fn submission_coalesce_per_access() {
        let mut v = vec![run(10, 10, false), run(12, 2, true), run(0, 5, true), run(5, 3, true), run(19, 4, false)];
        coalesce(&mut v);
        assert_eq!(v, [run(10, 13, false), run(0, 8, true), run(12, 2, true)]);
    }
}
