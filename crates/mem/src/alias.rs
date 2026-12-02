//! Alias and dirty planes over a run of guest pages (spec 17 §3, B1 to B4).
//!
//! One bit per 64 KiB guest page in two planes:
//! - `ALIASED`: the page's physical page is mapped at two or more guest pages. Written by the memory owner under
//!   its own lock, read lock-free by anyone ([`AliasBitmap::is_aliased`]).
//! - `DIRTY`: the CPU bytes of the page were published and are not yet GPU-visible. It changes only through
//!   [`AliasBitmap::mark_dirty_range`] (set), [`AliasBitmap::take_dirty`] and [`AliasBitmap::clear_dirty`] (clear).
//!   Nothing here watches memory: no OS write tracking, no page protection, no fault handler, no hashing.
//!
//! `DIRTY` has three levels so a take never visits clean words: L0 is one bit per page, L1 one bit per L0 word, L2
//! one bit per L1 word (at most 64 L2 words for 2^24 pages).
//!
//! Ordering (B3). A mark writes its L0 words, then one unconditional `fetch_or` per touched L1 word, then L2. A take
//! swaps a parent word to zero before it reads the words under it. So a child bit set after the taker passed its
//! word is followed by a parent bit the taker has not consumed yet: a mark is returned by the take that races it or
//! by the next one, never dropped. A parent bit over an empty child is legal and costs one word visit.
//!
//! Cost (B4). `mark_dirty_range` is wait-free, O(words in range), with no lock and no allocation. `take_dirty` is
//! O(L2 words + set parent bits + dirty L0 words). Markers may run on any thread; there is one taker at a time.

#![forbid(unsafe_code)]

use crate::page::{GUEST_PAGES, GuestPage};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};

/// A run of consecutive dirty guest pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRun {
    /// First page of the run.
    pub page: GuestPage,
    /// Number of pages (at least 1).
    pub pages: u32,
}

/// The `ALIASED` and `DIRTY` planes of the guest pages `[first, first + pages)`.
pub struct AliasBitmap {
    first: GuestPage,
    pages: u32,
    aliased: Box<[AtomicU64]>,
    l0: Box<[AtomicU64]>,
    l1: Box<[AtomicU64]>,
    l2: Box<[AtomicU64]>,
}

fn words(bits: usize) -> Box<[AtomicU64]> {
    std::iter::repeat_with(|| AtomicU64::new(0)).take(bits.div_ceil(64)).collect()
}

/// The bits `[lo, hi)` of word `w` that fall inside the bit range `[i0, i1)`.
fn mask(w: usize, i0: usize, i1: usize) -> u64 {
    let lo = i0.max(w * 64) - w * 64;
    let hi = i1.min(w * 64 + 64) - w * 64;
    (u64::MAX >> (64 - (hi - lo))) << lo
}

fn push_run(out: &mut Vec<DirtyRun>, run: Option<(u32, u32)>) {
    if let Some((start, pages)) = run
        && let Some(page) = GuestPage::new(start)
    {
        out.push(DirtyRun { page, pages });
    }
}

impl AliasBitmap {
    /// Both planes clear for `pages` pages from `first`. `None`: zero pages, or the run passes the last guest page.
    pub fn new(first: GuestPage, pages: u32) -> Option<Self> {
        if pages == 0 || u64::from(first.number()) + u64::from(pages) > GUEST_PAGES {
            return None;
        }
        let n0 = (pages as usize).div_ceil(64);
        let n1 = n0.div_ceil(64);
        Some(Self { first, pages, aliased: words(pages as usize), l0: words(pages as usize), l1: words(n0), l2: words(n1) })
    }

    /// First page covered.
    pub fn first(&self) -> GuestPage {
        self.first
    }

    /// Number of pages covered.
    pub fn pages(&self) -> u32 {
        self.pages
    }

    /// The bit range of `[first, first + pages)` relative to this bitmap; `None` when any of it lies outside.
    fn range(&self, first: GuestPage, pages: u32) -> Option<(usize, usize)> {
        let i0 = first.number().checked_sub(self.first.number())?;
        let i1 = i0.checked_add(pages)?;
        (i1 <= self.pages).then_some((i0 as usize, i1 as usize))
    }

    /// Sets or clears `ALIASED` on a run. `false`: out of range, nothing changed.
    pub fn set_aliased(&self, first: GuestPage, pages: u32, on: bool) -> bool {
        let Some((i0, i1)) = self.range(first, pages) else { return false };
        if i0 == i1 {
            return true;
        }
        for w in i0 / 64..=(i1 - 1) / 64 {
            let m = mask(w, i0, i1);
            if on {
                self.aliased[w].fetch_or(m, Relaxed);
            } else {
                self.aliased[w].fetch_and(!m, Relaxed);
            }
        }
        true
    }

    /// Whether `page` has `ALIASED` set; `false` out of range.
    pub fn is_aliased(&self, page: GuestPage) -> bool {
        self.range(page, 1).is_some_and(|(i, _)| self.aliased[i / 64].load(Relaxed) >> (i % 64) & 1 == 1)
    }

    /// Marks a run `DIRTY`. `None`: out of range, nothing marked. `Some(a)`: marked; `a` is whether any page of the
    /// run is `ALIASED`. Wait-free; any thread.
    pub fn mark_dirty_range(&self, first: GuestPage, pages: u32) -> Option<bool> {
        let (i0, i1) = self.range(first, pages)?;
        if i0 == i1 {
            return Some(false);
        }
        let (w0, w1) = (i0 / 64, (i1 - 1) / 64);
        let mut aliased = 0;
        for w in w0..=w1 {
            let m = mask(w, i0, i1);
            self.l0[w].fetch_or(m, SeqCst);
            aliased |= self.aliased[w].load(Relaxed) & m;
        }
        // Parents after children, unconditionally (B3): the taker may have consumed an earlier parent bit already.
        for p in w0 / 64..=w1 / 64 {
            self.l1[p].fetch_or(mask(p, w0, w1 + 1), SeqCst);
        }
        let (p0, p1) = (w0 / 64, w1 / 64);
        for g in p0 / 64..=p1 / 64 {
            self.l2[g].fetch_or(mask(g, p0, p1 + 1), SeqCst);
        }
        Some(aliased != 0)
    }

    /// Appends every dirty run to `out`, ascending, each at most `max_run` pages (0 counts as 1), and clears them.
    /// Returns the number of pages taken. One taker at a time; markers may race it (see the module notes).
    pub fn take_dirty(&self, max_run: u32, out: &mut Vec<DirtyRun>) -> u64 {
        let max_run = max_run.max(1);
        let (mut taken, mut open) = (0u64, None::<(u32, u32)>);
        for (g, top) in self.l2.iter().enumerate() {
            let mut b2 = top.swap(0, SeqCst);
            while b2 != 0 {
                let p = g * 64 + b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                let Some(mid) = self.l1.get(p) else { continue };
                let mut b1 = mid.swap(0, SeqCst);
                while b1 != 0 {
                    let w = p * 64 + b1.trailing_zeros() as usize;
                    b1 &= b1 - 1;
                    let Some(leaf) = self.l0.get(w) else { continue };
                    let mut bits = leaf.swap(0, SeqCst);
                    taken += u64::from(bits.count_ones());
                    let mut at = 0u32;
                    while bits != 0 {
                        let skip = bits.trailing_zeros();
                        bits >>= skip;
                        at += skip;
                        let mut ones = bits.trailing_ones();
                        bits = bits.checked_shr(ones).unwrap_or(0);
                        let mut start = self.first.number() + w as u32 * 64 + at;
                        at += ones;
                        // Extend the open run when this one continues it, then cut at `max_run`.
                        while ones != 0 {
                            match open {
                                Some((s, len)) if s + len == start && len < max_run => {
                                    let add = ones.min(max_run - len);
                                    open = Some((s, len + add));
                                    (start, ones) = (start + add, ones - add);
                                }
                                _ => {
                                    push_run(out, open.take());
                                    let add = ones.min(max_run);
                                    open = Some((start, add));
                                    (start, ones) = (start + add, ones - add);
                                }
                            }
                        }
                    }
                }
            }
        }
        push_run(out, open);
        taken
    }

    /// Drops the `DIRTY` marks of a run (the unmap path). Returns the number of pages that were dirty; 0 when the
    /// run is out of range. Parent bits stay set: an empty child is legal.
    pub fn clear_dirty(&self, first: GuestPage, pages: u32) -> u64 {
        let Some((i0, i1)) = self.range(first, pages) else { return 0 };
        if i0 == i1 {
            return 0;
        }
        (i0 / 64..=(i1 - 1) / 64)
            .map(|w| {
                let m = mask(w, i0, i1);
                u64::from((self.l0[w].fetch_and(!m, SeqCst) & m).count_ones())
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn page(n: u32) -> GuestPage {
        GuestPage::new(n).unwrap_or_else(|| unreachable!())
    }

    /// Ranges, word and level boundaries, run cutting, and marks racing one taker: every mark is taken exactly once.
    #[test]
    fn ranges_runs_and_racing_marks() {
        const FIRST: u32 = 0x1_0000;
        const PAGES: u32 = 64 * 64 * 3 + 17;
        assert!(AliasBitmap::new(page(FIRST), 0).is_none());
        assert!(AliasBitmap::new(page(GUEST_PAGES as u32 - 1), 2).is_none());
        let Some(b) = AliasBitmap::new(page(FIRST), PAGES) else { unreachable!() };
        assert_eq!(b.mark_dirty_range(page(FIRST - 1), 1), None);
        assert_eq!(b.mark_dirty_range(page(FIRST + PAGES - 1), 2), None);
        assert!(!b.set_aliased(page(FIRST + PAGES), 1, true) && !b.is_aliased(page(FIRST - 1)));
        assert!(b.set_aliased(page(FIRST + 70), 1, true) && b.is_aliased(page(FIRST + 70)));
        // A run across an L0 word, an L1 word (4096 pages) and the last partial word.
        assert_eq!(b.mark_dirty_range(page(FIRST + 60), 10), Some(false));
        assert_eq!(b.mark_dirty_range(page(FIRST + 70), 1), Some(true));
        assert_eq!(b.mark_dirty_range(page(FIRST + 4090), 12), Some(false));
        assert_eq!(b.mark_dirty_range(page(FIRST + PAGES - 1), 1), Some(false));
        assert_eq!(b.clear_dirty(page(FIRST + 4095), 2), 2);
        let mut out = Vec::new();
        assert_eq!(b.take_dirty(8, &mut out), 22);
        let run = |p, pages| DirtyRun { page: page(FIRST + p), pages };
        assert_eq!(out, [run(60, 8), run(68, 3), run(4090, 5), run(4097, 5), run(PAGES - 1, 1)]);
        out.clear();
        assert_eq!(b.take_dirty(8, &mut out), 0);
        assert!(out.is_empty());

        // Four markers each mark their own pages exactly once while one taker runs: the takes sum to every page.
        let done = AtomicBool::new(false);
        let seen = std::thread::scope(|s| {
            let (b, done) = (&b, &done);
            let markers: Vec<_> = (0..4u32)
                .map(|t| s.spawn(move || (t..PAGES).step_by(4).filter(|&p| b.mark_dirty_range(page(FIRST + p), 1).is_some()).count()))
                .collect();
            let taker = s.spawn(move || {
                let (mut runs, mut seen) = (Vec::new(), 0u64);
                while !done.load(SeqCst) {
                    seen += b.take_dirty(64, &mut runs);
                    runs.clear();
                }
                seen
            });
            let marked: usize = markers.into_iter().map(|m| m.join().unwrap_or(0)).sum();
            done.store(true, SeqCst);
            assert_eq!(marked, PAGES as usize);
            taker.join().unwrap_or(0)
        });
        let rest = b.take_dirty(64, &mut out);
        assert_eq!(seen + rest, u64::from(PAGES), "a racing mark is taken once, never dropped");
        assert_eq!(b.take_dirty(64, &mut out), 0);
    }
}
