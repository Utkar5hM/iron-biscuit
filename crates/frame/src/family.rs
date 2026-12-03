//! Queue family ownership of guest pages and tracked images (spec 19 F5).
//!
//! The sparse `W` buffer and guest images are `VK_SHARING_MODE_EXCLUSIVE` **[A]**: a range one queue family wrote
//! keeps its contents on another family only through a queue family ownership transfer (a release on the source
//! family, then an acquire on the destination family ordered after it by a semaphore). Taking ownership without a
//! transfer leaves the contents undefined, which is right only for the first use of a range (`None` owner).
//!
//! [`FamilyMap`] is owned by the submission owner alone (spec 19 §6 D5) and preallocated: one byte per page of the
//! window it covers and one per tracked image id. Lookups never allocate. It is only read while a submission is merged
//! (`SlotWriters::merge_recorded` lists the [`Transfer`]s) and written once that submission was accepted
//! ([`FamilyMap::commit`], [`FamilyMap::claim_image`]), so a refused or failed submit leaves it untouched.
//! Queues of one family never transfer: a timeline wait is the whole dependency (spec 12 §7).

use crate::cbv::PageSpan;
use crate::track::MergeOut;
use biscuit_mem::page::{GuestPage, PageTable};
use biscuit_mem::timeline::RetireAt;

/// The owner byte of a page or image nothing has used yet. Never a family a caller may pass.
pub const NO_FAMILY: u8 = u8::MAX;

/// What changes family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owned {
    /// A run of guest pages of the `W` buffer.
    Pages(PageSpan),
    /// A tracked image id.
    Image(u32),
}

/// One queue family ownership transfer a submission needs before it runs: release on a queue of `from` once
/// everything in `after` is submitted, acquire on the submission's queue (family `to`) after the release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    /// The range.
    pub what: Owned,
    /// Current owning family (the release half's queue family).
    pub from: u8,
    /// The submission's family (the acquire half's queue family).
    pub to: u8,
    /// Every recorded use of the range: the release is submitted waiting on these (a GPU wait).
    pub after: RetireAt,
}

/// Why a family request was refused. Nothing changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FamilyError {
    /// The page or image id lies beyond the map.
    Range,
    /// `NO_FAMILY` was passed as a family.
    Family,
}

/// Owning queue family per page of the window and per tracked image id (`None` until first use).
pub struct FamilyMap {
    pages: Box<[u8]>,
    images: Box<[u8]>,
}

impl FamilyMap {
    /// A map of `pages` window pages (page numbers `0..pages`) and `images` image ids, every owner `None`.
    pub fn new(pages: u32, images: u32) -> Self {
        Self { pages: vec![NO_FAMILY; pages as usize].into_boxed_slice(), images: vec![NO_FAMILY; images as usize].into_boxed_slice() }
    }

    /// True when every page of `span` lies in the map.
    pub fn covers(&self, span: PageSpan) -> bool {
        (span.first as usize).checked_add(span.count as usize).is_some_and(|end| end <= self.pages.len())
    }

    /// Owning family of `page`; `None` before its first use or beyond the map.
    pub fn page(&self, page: GuestPage) -> Option<u8> {
        self.pages.get(page.number() as usize).copied().filter(|&f| f != NO_FAMILY)
    }

    /// Owning family of image `id`; `None` before its first use or beyond the map.
    pub fn image(&self, id: u32) -> Option<u8> {
        self.images.get(id as usize).copied().filter(|&f| f != NO_FAMILY)
    }

    /// Appends one [`Transfer`] per maximal run of `span` owned by a family other than `to` (pages with no owner, or
    /// owned by `to`, need none). `after` merges the recorded users of the run's pages and of window-wide commands.
    /// The merge refuses a span the map does not cover before calling this; such a span appends nothing.
    pub(crate) fn transfers(&self, span: PageSpan, to: u8, table: &PageTable, out: &mut Vec<Transfer>) {
        if !self.covers(span) {
            return;
        }
        let (first, end) = (span.first as usize, span.first as usize + span.count as usize);
        let mut i = first;
        while i < end {
            let from = self.pages[i];
            let start = i;
            while i < end && self.pages[i] == from {
                i += 1;
            }
            if from == NO_FAMILY || from == to {
                continue;
            }
            let run = PageSpan { first: start as u32, count: (i - start) as u32 };
            let after = run.pages().fold(table.window_users(), |w, p| table.get(p).map_or(w, |r| w.merge(r.users)));
            out.push(Transfer { what: Owned::Pages(run), from, to, after });
        }
    }

    /// The transfer image `id` needs before a submission of family `to` uses it (`after`: its recorded users, which
    /// the caller tracks); `None` on first use or when `to` owns it. Commit with [`FamilyMap::claim_image`].
    pub fn image_transfer(&self, id: u32, to: u8, after: RetireAt) -> Result<Option<Transfer>, FamilyError> {
        if to == NO_FAMILY {
            return Err(FamilyError::Family);
        }
        let from = *self.images.get(id as usize).ok_or(FamilyError::Range)?;
        Ok((from != NO_FAMILY && from != to).then_some(Transfer { what: Owned::Image(id), from, to, after }))
    }

    /// Image `id` is owned by `family` (call once the submission that used it, after any acquire, was accepted).
    pub fn claim_image(&mut self, id: u32, family: u8) -> Result<(), FamilyError> {
        if family == NO_FAMILY {
            return Err(FamilyError::Family);
        }
        *self.images.get_mut(id as usize).ok_or(FamilyError::Range)? = family;
        Ok(())
    }

    /// The pages of `span` are owned by `family`: only for a range whose acquire half was accepted on its own (a
    /// submission that failed after its releases), so pages that submission would have used first stay unowned.
    pub fn claim_pages(&mut self, span: PageSpan, family: u8) -> Result<(), FamilyError> {
        if family == NO_FAMILY {
            return Err(FamilyError::Family);
        }
        let run = (span.first as usize).checked_add(span.count as usize).and_then(|end| self.pages.get_mut(span.first as usize..end));
        run.ok_or(FamilyError::Range)?.fill(family);
        Ok(())
    }

    /// Image `id` is released (destroyed or recreated): its next use is a first use again.
    pub fn forget_image(&mut self, id: u32) {
        if let Some(f) = self.images.get_mut(id as usize) {
            *f = NO_FAMILY;
        }
    }

    /// Every page the merged submission `out` touched is owned by its family (call once that submission, with the
    /// acquire halves of `out.transfers`, was accepted). A merge whose family was `NO_FAMILY` claims nothing.
    pub fn commit(&mut self, out: &MergeOut) {
        if out.family == NO_FAMILY {
            return;
        }
        for s in &out.spans {
            if let Some(run) = self.pages.get_mut(s.first as usize..s.first as usize + s.count as usize) {
                run.fill(out.family);
            }
        }
    }
}
