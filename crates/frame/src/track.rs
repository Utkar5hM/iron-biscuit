//! Per-submission tracking: the I3 wait merge and the I10 alias guard (spec 08 section 6).
//!
//! A [`Batch`] collects every guest range the commands of one submission on one queue touch (constant buffers,
//! buffers, image backing, vertex/index/indirect ranges):
//! - **I3:** the touched pages form one deduplicated set; [`Batch::wait`] merges `Remap::required_epoch` over it once,
//!   giving the bind-timeline values the submission waits on (a GPU wait, never a CPU one: I9).
//! - **I10:** pages resolve through the page table to their physical [`Slot`], so aliases of one slot are one
//!   resource. Since the last barrier, per slot: a write through one alias then a write through another is rejected
//!   ([`DrawError::AliasWriteHazard`], the command is skipped and counted) until [`Batch::barrier`] (the guest's
//!   barrier) intervenes; a read after a write, or a write after a read, through another alias makes
//!   [`Batch::draw`] ask for a memory barrier before the command. Within one command, a write and any other access
//!   to a slot through two aliases is rejected (no barrier fits inside a command). Same-page ordering is the guest's.
//! - **I10 across submissions:** submissions are not ordered for memory, so [`SlotWriters`] keeps, per slot and
//!   queue, the write no barrier or semaphore wait has synchronised yet and the reads not yet completed. A polled
//!   completion proves execution only, not that a write is available and visible to another alias: such a write is
//!   dropped only by a later barrier on its queue, or by a GPU wait on its point followed by a barrier. Completed
//!   reads are dropped ([`SlotWriters::prune`]: write after read needs execution order only). [`Batch::new`] seeds its
//!   queue's entries, so a cross-alias RAW / WAR asks for the barrier and a WAW is rejected, as within one submission.
//!   A cross-alias hazard against **another queue's** entry becomes a GPU wait on that queue's timeline point, merged
//!   into [`Batch::wait`] (a timeline wait orders execution and makes memory available and visible across queues).
//! - [`Batch::finish`] records the uses in the page table at slot granularity (a write through one alias marks
//!   every touched alias written) and in [`SlotWriters`], which feeds `last_writer` to `Remap::seal` for alias sources.
//!
//! A batch borrows its [`SlotWriters`] mutably until `finish` (or drop), so two batches never snapshot it at once.
//! Single owner thread; no remap may be published between the first `draw` and `finish` of a batch.

use crate::cbv::{CbvError, PageSpan};
use biscuit_mem::page::{GuestPage, PageTable, Slot};
use biscuit_mem::remap::Remap;
use biscuit_mem::timeline::{Completed, MAX_QUEUES, Point, QueueId, RetireAt};
use std::collections::{HashMap, HashSet};

/// How a command accesses a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Read only.
    Read,
    /// Written (possibly also read).
    Write,
}

/// A guest byte range a command touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Use {
    /// First guest address.
    pub addr: u64,
    /// Length in bytes.
    pub len: u64,
    /// Access.
    pub access: Access,
}

impl Use {
    /// A read of `[addr, addr + len)`, e.g. a constant buffer.
    pub const fn read(addr: u64, len: u64) -> Self {
        Self { addr, len, access: Access::Read }
    }

    /// A write of `[addr, addr + len)`.
    pub const fn write(addr: u64, len: u64) -> Self {
        Self { addr, len, access: Access::Write }
    }
}

/// Why a command was refused. Nothing in the batch changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawError {
    /// A range is empty or outside the guest address space.
    Range(CbvError),
    /// A page belongs to an open remap transaction (`Remap::is_in_flight`).
    InFlight(GuestPage),
    /// Unsynchronised cross-alias access to `slot`: written through `first`, then accessed through `second`.
    AliasWriteHazard {
        /// The physical slot.
        slot: Slot,
        /// The alias that wrote (or first touched it in this command).
        first: GuestPage,
        /// The alias of the refused access.
        second: GuestPage,
    },
}

/// What the encoder must emit before the accepted command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct DrawSync {
    /// A global memory barrier (cross-alias read-after-write or write-after-read).
    pub barrier: bool,
}

/// One slot's state on the batch's own queue since the last barrier.
#[derive(Clone, Copy, Default)]
struct Hazard {
    writer: Option<GuestPage>,
    /// The earlier submission that made `writer` (seeded from [`SlotWriters`]); `None` = written in this batch.
    since: Option<Point>,
    reader: Option<GuestPage>,
    readers: bool,
    /// A read was recorded in this batch since the last barrier.
    read_here: bool,
}

impl Hazard {
    fn read_by_other(&self, p: GuestPage) -> bool {
        self.readers || self.reader.is_some_and(|r| r != p)
    }
}

/// One page of a command, resolved: its slot (if backed) and access.
type Resolved = (GuestPage, Option<Slot>, Access);

/// Per slot within one command: the first alias, a second distinct alias, and whether any access wrote.
#[derive(Clone, Copy)]
struct Local {
    first: GuestPage,
    other: Option<GuestPage>,
    wrote: bool,
}

/// Counters of one batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchStats {
    /// Commands accepted.
    pub draws: u32,
    /// Commands refused with `AliasWriteHazard`.
    pub rejected: u32,
    /// Barriers [`Batch::draw`] asked for.
    pub barriers: u32,
    /// Commands whose cross-alias hazard against another queue raised the batch's GPU wait.
    pub foreign_waits: u32,
}

/// The tracked state of one submission being recorded on one queue.
pub struct Batch<'w> {
    queue: QueueId,
    writers: &'w mut SlotWriters,
    /// `writers` holds entries of other queues (otherwise the foreign check is skipped).
    foreign: bool,
    pages: HashMap<GuestPage, (Option<Slot>, bool)>,
    hazards: HashMap<Slot, Hazard>,
    /// Other queues' timeline points this submission waits on for cross-alias hazards.
    waits: RetireAt,
    /// A barrier was recorded: every earlier access on this queue is synchronised with what follows it.
    synced: bool,
    stats: BatchStats,
    /// Scratch of [`Batch::draw`], kept to reuse the allocations.
    resolved: Vec<Resolved>,
    local: HashMap<Slot, Local>,
}

impl<'w> Batch<'w> {
    /// An empty batch for a submission on `queue`, seeded with that queue's unsynchronised writes and pending reads
    /// (prune `writers` with the latest completed values first). Borrows `writers` until [`Batch::finish`].
    pub fn new(queue: QueueId, writers: &'w mut SlotWriters) -> Self {
        let mut hazards: HashMap<Slot, Hazard> = HashMap::new();
        for (&(s, q), &(w, value)) in &writers.live {
            if q == queue {
                let h = hazards.entry(s).or_default();
                (h.writer, h.since) = (Some(w), Some(Point { queue, value }));
            }
        }
        for (&(s, q), &(r, _)) in &writers.reads {
            if q == queue {
                let h = hazards.entry(s).or_default();
                match r {
                    Some(p) => h.reader = Some(p),
                    None => h.readers = true,
                }
            }
        }
        let foreign = writers.live.keys().chain(writers.reads.keys()).any(|&(_, q)| q != queue);
        Self {
            queue,
            writers,
            foreign,
            pages: HashMap::new(),
            hazards,
            waits: RetireAt::NOW,
            synced: false,
            stats: BatchStats::default(),
            resolved: Vec::new(),
            local: HashMap::new(),
        }
    }

    /// The tracker this batch records into (read-only while the batch is open).
    pub fn writers(&self) -> &SlotWriters {
        self.writers
    }

    /// Checks one command's `uses`; on success records them and says whether a barrier must precede it.
    pub fn draw(&mut self, uses: &[Use], table: &PageTable, remap: &Remap) -> Result<DrawSync, DrawError> {
        // The scratch buffers are moved out for the call (the check borrows `self` mutably) and put back after it.
        let (mut resolved, mut local) = (std::mem::take(&mut self.resolved), std::mem::take(&mut self.local));
        let result = self.draw_with(uses, table, remap, &mut resolved, &mut local);
        (self.resolved, self.local) = (resolved, local);
        result
    }

    fn draw_with(&mut self, uses: &[Use], table: &PageTable, remap: &Remap, resolved: &mut Vec<Resolved>, local: &mut HashMap<Slot, Local>) -> Result<DrawSync, DrawError> {
        resolved.clear();
        local.clear();
        for u in uses {
            for page in PageSpan::of(u.addr, u.len).map_err(DrawError::Range)?.pages() {
                if remap.is_in_flight(page) {
                    return Err(DrawError::InFlight(page));
                }
                resolved.push((page, table.get(page).and_then(|r| r.slot), u.access));
            }
        }
        let (mut barrier, mut wait) = (false, RetireAt::NOW);
        for &(p, slot, a) in resolved.iter() {
            let Some(s) = slot else { continue };
            let write = a == Access::Write;
            let l = local.entry(s).or_insert(Local { first: p, other: None, wrote: false });
            if p != l.first && l.other.is_none() {
                l.other = Some(p);
            }
            l.wrote |= write;
            // Two aliases of one slot in one command, one of them written (in any argument order): no barrier fits.
            if let (Some(other), true) = (l.other, l.wrote) {
                let first = l.first;
                return Err(self.reject(s, first, other));
            }
            let h = self.hazards.get(&s).copied().unwrap_or_default();
            match (h.writer, write) {
                (Some(w), true) if w != p => return Err(self.reject(s, w, p)),
                (Some(w), false) if w != p => barrier = true,
                _ => {}
            }
            barrier |= write && h.read_by_other(p);
            if self.foreign {
                wait = wait.merge(self.writers.foreign_wait(s, self.queue, p, write));
            }
        }
        if barrier {
            self.barrier();
            self.stats.barriers += 1;
        }
        let waits = self.waits.merge(wait);
        if waits != self.waits {
            self.waits = waits;
            self.stats.foreign_waits += 1;
        }
        for &(p, slot, a) in resolved.iter() {
            let e = self.pages.entry(p).or_insert((slot, false));
            e.1 |= a == Access::Write;
            let Some(s) = slot else { continue };
            let h = self.hazards.entry(s).or_default();
            match a {
                Access::Write => (h.writer, h.since) = (Some(p), None),
                Access::Read => {
                    h.read_here = true;
                    match h.reader {
                        None => h.reader = Some(p),
                        Some(r) => h.readers |= r != p,
                    }
                }
            }
        }
        self.stats.draws += 1;
        Ok(DrawSync { barrier })
    }

    fn reject(&mut self, slot: Slot, first: GuestPage, second: GuestPage) -> DrawError {
        self.stats.rejected += 1;
        DrawError::AliasWriteHazard { slot, first, second }
    }

    /// The guest's barrier (emitted by the encoder as a memory barrier): every cross-alias hazard on this queue is
    /// synchronised, including those of earlier submissions on it.
    pub fn barrier(&mut self) {
        self.hazards.clear();
        self.synced = true;
    }

    /// The submission's GPU wait: I3's merged `required_epoch` of every touched page, plus the other queues' points
    /// of the cross-alias hazards [`Batch::draw`] found.
    pub fn wait(&self, remap: &Remap) -> RetireAt {
        self.pages.keys().fold(self.waits, |w, &p| w.merge(remap.required_epoch(p)))
    }

    /// Distinct pages touched.
    pub fn pages(&self) -> usize {
        self.pages.len()
    }

    /// Counters.
    pub fn stats(&self) -> BatchStats {
        self.stats
    }

    /// Records the batch as submitted at `point` on its queue (call once the submit, waiting on [`Batch::wait`], was
    /// accepted): every touched page is used at `point`; every touched page whose slot was written through any alias
    /// is written at `point`. After a barrier, the entries it covers leave [`SlotWriters`]: those of this queue, and
    /// those of other queues at or below a point this submission waited on. No other queue's entry is touched.
    pub fn finish(self, point: Point, table: &mut PageTable) -> BatchStats {
        debug_assert_eq!(point.queue, self.queue, "a batch finishes on its own queue");
        let written: HashSet<Slot> = self.pages.values().filter(|(_, w)| *w).filter_map(|(s, _)| *s).collect();
        for (&page, &(slot, wrote)) in &self.pages {
            let rec = table.entry(page);
            if wrote || slot.is_some_and(|s| written.contains(&s)) {
                rec.written_at(point);
            } else {
                rec.used_at(point);
            }
        }
        let (q, waits, w) = (self.queue, self.waits, self.writers);
        for s in written {
            w.last.insert(s, point);
        }
        if self.synced {
            let covered = |&(_, eq): &(Slot, QueueId), v: u64| eq == q || v <= waits.value(eq);
            w.live.retain(|k, e| !covered(k, e.1));
            w.reads.retain(|k, e| !covered(k, e.1));
        }
        for (s, h) in self.hazards {
            if let (Some(p), None) = (h.writer, h.since) {
                w.live.insert((s, q), (p, point.value));
            }
            if h.read_here {
                w.reads.insert((s, q), (if h.readers { None } else { h.reader }, point.value));
            }
        }
        self.stats
    }
}

/// Per physical slot: the last submission that wrote it through any alias; and per slot and queue, the write (alias
/// page, timeline value) no barrier or semaphore wait has synchronised yet and the reads (alias page, `None` for
/// several, latest value) not yet completed.
#[derive(Default)]
pub struct SlotWriters {
    last: HashMap<Slot, Point>,
    live: HashMap<(Slot, QueueId), (GuestPage, u64)>,
    reads: HashMap<(Slot, QueueId), (Option<GuestPage>, u64)>,
}

impl SlotWriters {
    /// Empty.
    pub fn new() -> Self {
        Self::default()
    }

    /// Last writer of `slot`.
    pub fn last_writer(&self, slot: Slot) -> Option<Point> {
        self.last.get(&slot).copied()
    }

    /// Copies the slot-granular last writer into `page`'s record. Call before staging `AliasOf(page)`, so `seal` and
    /// `publish` see writes made through other aliases of the slot.
    pub fn refresh(&self, table: &mut PageTable, page: GuestPage) {
        if let Some(rec) = table.get_mut(page) {
            if let Some(w) = rec.slot.and_then(|s| self.last_writer(s)) {
                rec.last_writer = Some(w);
            }
        }
    }

    /// The unsynchronised write of `slot` on `queue` the next [`Batch`] starts from: the alias that wrote it and the
    /// submission.
    pub fn unsynced(&self, slot: Slot, queue: QueueId) -> Option<(GuestPage, Point)> {
        self.live.get(&(slot, queue)).map(|&(p, value)| (p, Point { queue, value }))
    }

    /// The not-yet-completed reads of `slot` on `queue`: the alias (`None` = several) and the latest submission.
    pub fn pending_reads(&self, slot: Slot, queue: QueueId) -> Option<(Option<GuestPage>, Point)> {
        self.reads.get(&(slot, queue)).map(|&(p, value)| (p, Point { queue, value }))
    }

    /// Other queues' points an access to `slot` through `page` on `queue` must wait for: a write through another alias
    /// (RAW / WAW), and for a write, reads through another alias (WAR).
    fn foreign_wait(&self, slot: Slot, queue: QueueId, page: GuestPage, write: bool) -> RetireAt {
        let mut wait = RetireAt::NOW;
        for q in (0..MAX_QUEUES as u8).filter_map(QueueId::new).filter(|&q| q != queue) {
            if let Some(&(w, value)) = self.live.get(&(slot, q)) {
                if w != page {
                    wait = wait.after(Point { queue: q, value });
                }
            }
            if let (true, Some(&(r, value))) = (write, self.reads.get(&(slot, q))) {
                if r != Some(page) {
                    wait = wait.after(Point { queue: q, value });
                }
            }
        }
        wait
    }

    /// Forgets what completion settles: last writers (a completed write needs no bind wait) and reads (write after read
    /// needs execution order only). Unsynchronised writes stay: completion is not availability or visibility.
    pub fn prune(&mut self, done: &Completed) {
        self.last.retain(|_, p| done.get(p.queue) < p.value);
        self.reads.retain(|&(_, q), e| done.get(q) < e.1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use biscuit_mem::pool::PagePool;
    use biscuit_mem::remap::{BindBatch, BindError, BindQueue, RemapOp, Target};

    const MAIN: QueueId = QueueId::MAIN;

    struct Accept;
    impl BindQueue for Accept {
        fn enqueue(&mut self, _: &BindBatch, _: &RetireAt, _: Point) -> Result<(), BindError> {
            Ok(())
        }
    }

    fn page(n: u32) -> GuestPage {
        GuestPage::new(n).unwrap_or_else(|| unreachable!())
    }

    fn at(value: u64) -> Point {
        Point { queue: MAIN, value }
    }

    #[test]
    fn i3_merge_over_constant_span() -> Result<(), Box<dyn std::error::Error>> {
        let bind = QueueId::new(1).ok_or("queue")?;
        let (mut pool, mut table, mut remap) = (PagePool::new(), PageTable::new(), Remap::new(bind));
        pool.add_slab(16)?;
        for (n, v) in [(1, 1), (2, 2), (3, 3)] {
            let tx = remap.stage(&[RemapOp { page: page(n), to: Target::Alloc }], &mut pool, &table)?;
            remap.seal(tx, &mut table)?;
            remap.enqueue(tx, &mut Accept, Point { queue: bind, value: v })?;
            remap.publish(tx, &mut table, &mut pool)?;
        }
        let mut writers = SlotWriters::new();
        let mut b = Batch::new(MAIN, &mut writers);
        // A 32 B constant buffer straddling pages 1 and 2, read twice, plus untouched-by-remap page 9.
        let cbv = Use::read(0x1_FFF0, 32);
        assert_eq!(b.draw(&[cbv, Use::read(0x9_0000, 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(b.draw(&[cbv], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(b.pages(), 3);
        assert_eq!(b.wait(&remap), RetireAt::NOW.after(Point { queue: bind, value: 2 }));
        let mut done = Completed::default();
        done.observe(bind, 2);
        remap.prune(&done);
        assert_eq!(b.wait(&remap), RetireAt::NOW);
        Ok(())
    }

    /// Slot 3 behind pages 4 (A) and 5 (B).
    fn aliased() -> (PageTable, Remap, Slot) {
        let (mut table, slot) = (PageTable::new(), Slot::new(0, 3));
        table.entry(page(4)).slot = Some(slot);
        table.entry(page(5)).slot = Some(slot);
        (table, Remap::new(MAIN), slot)
    }

    #[test]
    fn i10_alias_guard() {
        let (mut table, remap, slot) = aliased();
        let (a, b) = (page(4), page(5));
        let (wa, wb, rb) = (Use::write(a.addr(), 64), Use::write(b.addr() + 128, 64), Use::read(b.addr(), 16));
        let hazard = |first, second| Err(DrawError::AliasWriteHazard { slot, first, second });
        let mut writers = SlotWriters::new();
        let mut t = Batch::new(MAIN, &mut writers);
        assert_eq!(t.draw(&[wa], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(t.draw(&[wa], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(t.draw(&[wb], &table, &remap), hazard(a, b));
        assert_eq!(t.draw(&[rb], &table, &remap), Ok(DrawSync { barrier: true }));
        assert_eq!(t.draw(&[wa], &table, &remap), Ok(DrawSync { barrier: true }));
        assert_eq!(t.draw(&[wb], &table, &remap), hazard(a, b));
        t.barrier();
        assert_eq!(t.draw(&[wb], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(t.draw(&[Use::read(a.addr(), 16), wb], &table, &remap), hazard(a, b));
        assert_eq!(t.stats(), BatchStats { draws: 5, rejected: 3, barriers: 2, foreign_waits: 0 });
        let p = at(7);
        let _ = t.finish(p, &mut table);
        assert_eq!((table.get(a).and_then(|r| r.last_writer), table.get(b).and_then(|r| r.last_writer)), (Some(p), Some(p)));
        assert_eq!(writers.last_writer(slot), Some(p));
        // The barrier before the last write through B orders it; that write itself stays unsynchronised.
        assert_eq!(writers.unsynced(slot, MAIN), Some((b, p)));
    }

    #[test]
    fn i10_single_command_two_aliases() {
        let (table, remap, slot) = aliased();
        let (a, b) = (page(4), page(5));
        let (ra, rb, wa, wb) = (Use::read(a.addr(), 16), Use::read(b.addr(), 16), Use::write(a.addr() + 64, 16), Use::write(b.addr() + 64, 16));
        let mut writers = SlotWriters::new();
        let mut t = Batch::new(MAIN, &mut writers);
        assert_eq!(t.draw(&[ra, rb, wa], &table, &remap), Err(DrawError::AliasWriteHazard { slot, first: a, second: b }));
        assert_eq!(t.draw(&[ra, wb], &table, &remap), Err(DrawError::AliasWriteHazard { slot, first: a, second: b }));
        assert_eq!(t.draw(&[wa, rb], &table, &remap), Err(DrawError::AliasWriteHazard { slot, first: a, second: b }));
        assert_eq!((t.pages(), t.stats()), (0, BatchStats { draws: 0, rejected: 3, barriers: 0, foreign_waits: 0 }), "a refused command leaves nothing behind");
        assert_eq!(t.draw(&[ra, rb], &table, &remap), Ok(DrawSync { barrier: false }), "two reads through two aliases are fine");
    }

    /// Slot 3 behind pages 4 (A) and 5 (B), written through A by submission 7 with no barrier after the write.
    fn written_through_a() -> (PageTable, Remap, Slot, SlotWriters, Point) {
        let (mut table, remap, slot) = aliased();
        let (mut writers, p) = (SlotWriters::new(), at(7));
        let mut t = Batch::new(MAIN, &mut writers);
        assert_eq!(t.draw(&[Use::write(page(4).addr(), 64)], &table, &remap), Ok(DrawSync { barrier: false }));
        let _ = t.finish(p, &mut table);
        assert_eq!(writers.unsynced(slot, MAIN), Some((page(4), p)));
        (table, remap, slot, writers, p)
    }

    #[test]
    fn i10_cross_submission_raw() {
        let (mut table, remap, slot, mut writers, _) = written_through_a();
        let (a, b) = (page(4), page(5));
        let mut n = Batch::new(MAIN, &mut writers);
        // Through the same alias: the guest's ordering. Through another alias: the barrier, once.
        assert_eq!(n.draw(&[Use::read(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(n.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: true }));
        assert_eq!(n.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        let _ = n.finish(at(8), &mut table);
        assert_eq!(writers.unsynced(slot, MAIN), None, "the barrier in 8 synchronised the write of 7");
        assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    }

    #[test]
    fn i10_cross_submission_waw() {
        let (mut table, remap, slot, mut writers, _) = written_through_a();
        let (a, b) = (page(4), page(5));
        let wb = Use::write(b.addr() + 128, 64);
        let mut n = Batch::new(MAIN, &mut writers);
        assert_eq!(n.draw(&[wb], &table, &remap), Err(DrawError::AliasWriteHazard { slot, first: a, second: b }));
        n.barrier();
        assert_eq!(n.draw(&[wb], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(n.stats(), BatchStats { draws: 1, rejected: 1, barriers: 0, foreign_waits: 0 });
        let p8 = at(8);
        let _ = n.finish(p8, &mut table);
        assert_eq!((writers.unsynced(slot, MAIN), writers.last_writer(slot)), (Some((b, p8)), Some(p8)));
        // Without a barrier the seed survives a batch that does not touch the slot.
        let _ = Batch::new(MAIN, &mut writers).finish(at(9), &mut table);
        assert_eq!(writers.unsynced(slot, MAIN), Some((b, p8)));
        assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::write(a.addr(), 64)], &table, &remap), Err(DrawError::AliasWriteHazard { slot, first: b, second: a }));
    }

    #[test]
    fn i10_completed_write_still_needs_barrier() {
        let (mut table, remap, slot, mut writers, p) = written_through_a();
        let b = page(5);
        let mut done = Completed::default();
        done.observe(MAIN, p.value);
        writers.prune(&done);
        // Completion settles the bind wait (`last`) but not availability / visibility to another alias.
        assert_eq!((writers.unsynced(slot, MAIN), writers.last_writer(slot)), (Some((page(4), p)), None));
        assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::write(b.addr(), 64)], &table, &remap), Err(DrawError::AliasWriteHazard { slot, first: page(4), second: b }));
        let mut n = Batch::new(MAIN, &mut writers);
        assert_eq!(n.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: true }));
        let _ = n.finish(at(8), &mut table);
        assert_eq!(writers.unsynced(slot, MAIN), None, "only the barrier synchronised it");
        assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::write(b.addr(), 64)], &table, &remap), Ok(DrawSync { barrier: false }));
    }

    #[test]
    fn i10_cross_submission_war() {
        let (mut table, remap, slot) = aliased();
        let (a, b) = (page(4), page(5));
        let mut writers = SlotWriters::new();
        let mut t = Batch::new(MAIN, &mut writers);
        assert_eq!(t.draw(&[Use::read(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        let _ = t.finish(at(7), &mut table);
        assert_eq!(writers.pending_reads(slot, MAIN), Some((Some(a), at(7))));
        // Submission 8: a write through B after 7's read through A asks for the barrier; through A it does not.
        assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::write(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        let mut n = Batch::new(MAIN, &mut writers);
        assert_eq!(n.draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: true }));
        let _ = n.finish(at(8), &mut table);
        assert_eq!(writers.pending_reads(slot, MAIN), None, "the barrier in 8 covered 7's read");
        // A completed read needs nothing: execution order is all write-after-read asks for.
        let mut t = Batch::new(MAIN, &mut writers);
        assert_eq!(t.draw(&[Use::read(a.addr(), 16), Use::read(page(9).addr(), 16)], &table, &remap), Ok(DrawSync { barrier: true }));
        let _ = t.finish(at(9), &mut table);
        assert!(writers.pending_reads(slot, MAIN).is_some());
        let mut done = Completed::default();
        done.observe(MAIN, 9);
        writers.prune(&done);
        assert_eq!(writers.pending_reads(slot, MAIN), None);
        assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    }

    #[test]
    fn i10_cross_queue() -> Result<(), Box<dyn std::error::Error>> {
        let q1 = QueueId::new(1).ok_or("queue")?;
        let (mut table, remap, s3) = aliased();
        let (a, b, c, e, f) = (page(4), page(5), page(6), page(8), page(9));
        let (s4, s5) = (Slot::new(0, 4), Slot::new(0, 5));
        table.entry(c).slot = Some(s4);
        table.entry(page(7)).slot = Some(s4);
        table.entry(e).slot = Some(s5);
        table.entry(f).slot = Some(s5);
        let q1_at = |value| Point { queue: q1, value };
        // Queue 1: write via A (slot 3) at 5, write via C (slot 4) at 9, read via E (slot 5) at 12; no barriers.
        let mut writers = SlotWriters::new();
        for (u, v) in [(Use::write(a.addr(), 16), 5), (Use::write(c.addr(), 16), 9), (Use::read(e.addr(), 16), 12)] {
            let mut t = Batch::new(q1, &mut writers);
            assert_eq!(t.draw(&[u], &table, &remap), Ok(DrawSync { barrier: false }));
            let _ = t.finish(q1_at(v), &mut table);
        }
        // Main queue: same alias needs nothing; cross-alias RAW and WAW on slot 3 become a GPU wait on Q1:5, no
        // rejection; cross-alias WAR on slot 5 a wait on Q1:12.
        let mut m = Batch::new(MAIN, &mut writers);
        assert_eq!(m.draw(&[Use::read(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(m.wait(&remap), RetireAt::NOW);
        assert_eq!(m.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        // (The barrier is main's own WAR: its read via A above.)
        assert_eq!(m.draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: true }));
        assert_eq!(m.wait(&remap), RetireAt::NOW.after(q1_at(5)));
        assert_eq!(m.draw(&[Use::write(f.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(m.wait(&remap), RetireAt::NOW.after(q1_at(12)));
        assert_eq!(m.stats(), BatchStats { draws: 4, rejected: 0, barriers: 1, foreign_waits: 2 });
        m.barrier();
        let _ = m.finish(at(1), &mut table);
        // Waited up to Q1:12 then a barrier: Q1's entries at or below 12 are covered, Q1:9 on slot 4 too (the wait
        // covers all of Q1 up to 12); the barrier also covered main's own earlier writes.
        assert_eq!((writers.unsynced(s3, q1), writers.unsynced(s4, q1), writers.pending_reads(s5, q1)), (None, None, None));
        assert_eq!((writers.unsynced(s3, MAIN), writers.unsynced(s5, MAIN)), (None, None));
        // Without a barrier, or past the waited point, a foreign hazard is never cleared.
        let mut t = Batch::new(q1, &mut writers);
        assert_eq!(t.draw(&[Use::write(c.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(t.wait(&remap), RetireAt::NOW, "slot 4 has no main-queue entry");
        let _ = t.finish(q1_at(20), &mut table);
        let mut m = Batch::new(MAIN, &mut writers);
        assert_eq!(m.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        let _ = m.finish(at(2), &mut table);
        assert_eq!(writers.unsynced(s4, q1), Some((c, q1_at(20))), "an unrelated foreign write survives a batch without a barrier");
        let mut m = Batch::new(MAIN, &mut writers);
        assert_eq!(m.draw(&[Use::read(page(7).addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(m.wait(&remap), RetireAt::NOW.after(q1_at(20)));
        m.barrier();
        let _ = m.finish(at(3), &mut table);
        assert_eq!(writers.unsynced(s4, q1), None);
        Ok(())
    }
}
