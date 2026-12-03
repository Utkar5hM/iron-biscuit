//! Tests of the per-submission tracker (I3 merge, I10 alias guard, window and un-aliased run ordering).

use super::*;
use crate::family::FamilyMap;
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

/// Every exposed entry `from` holds for `slot` was waited for by `by` (spec 19 F4: it stays exposed to other queues).
fn covered(w: &SlotWriters, slot: Slot, from: QueueId, by: QueueId) -> bool {
    let st = &w.queues[from.index()];
    [st.exposed_writes.get(&slot), st.exposed_reads.get(&slot)].into_iter().flatten().all(|e| e.waited & bit(by) != 0)
}

/// `merge_recorded` on family 0 over a 1024-page family map with no stale lists: the batch and its syncs.
fn merge<'w>(w: &'w mut SlotWriters, queue: QueueId, lists: &[&RecordList], table: &PageTable, remap: &Remap, aliases: &AliasBitmap) -> (Batch<'w>, Vec<CommandSync>) {
    let mut out = MergeOut::new();
    let b = w.merge_recorded(queue, 0, lists, table, remap, aliases, &FamilyMap::new(1 << 12, 0), |_, _| false, &mut out);
    (b, out.syncs)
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
    // Waited up to Q1:12 then a barrier: Q1's exposed entries at or below 12 are covered for main, Q1:9 on slot 4
    // too (the wait covers all of Q1 up to 12); they stay exposed to other queues. Q1's own entries stay: main's
    // wait does not order Q1's later accesses. The barrier covered main's own earlier writes, which stay exposed to Q1.
    assert!(covered(&writers, s3, q1, MAIN) && covered(&writers, s4, q1, MAIN) && covered(&writers, s5, q1, MAIN));
    assert_eq!((writers.unsynced(s3, q1), writers.pending_reads(s5, q1)), (Some((a, q1_at(5))), Some((Some(e), q1_at(12)))));
    assert_eq!((writers.unsynced(s3, MAIN), writers.unsynced(s5, MAIN)), (None, None));
    assert_eq!(writers.exposed_write(s5, MAIN), Some((Some(f), at(1))));
    // Without a barrier, or past the waited point, a foreign hazard is never cleared.
    let mut t = Batch::new(q1, &mut writers);
    assert_eq!(t.draw(&[Use::write(c.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(t.wait(&remap), RetireAt::NOW, "slot 4 has no main-queue entry");
    let _ = t.finish(q1_at(20), &mut table);
    let mut m = Batch::new(MAIN, &mut writers);
    assert_eq!(m.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    let _ = m.finish(at(2), &mut table);
    assert_eq!(writers.exposed_write(s4, q1), Some((Some(c), q1_at(20))), "an unrelated foreign write survives a batch without a barrier");
    let mut m = Batch::new(MAIN, &mut writers);
    assert_eq!(m.draw(&[Use::read(page(7).addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(m.wait(&remap), RetireAt::NOW.after(q1_at(20)));
    m.barrier();
    let _ = m.finish(at(3), &mut table);
    assert!(covered(&writers, s4, q1, MAIN));
    Ok(())
}

fn commit(remap: &mut Remap, pool: &mut PagePool, table: &mut PageTable, ops: &[RemapOp], at: Point) -> Result<(), Box<dyn std::error::Error>> {
    let tx = remap.stage(ops, pool, table)?;
    remap.seal(tx, table)?;
    remap.enqueue(tx, &mut Accept, at)?;
    remap.publish(tx, table, pool)?;
    Ok(())
}

/// P0-5: a slot written through alias A with no trailing barrier, then unbound, retired, reclaimed and reallocated
/// at page C. The stale entry would reject C's first write; `forget_slot` on reclaim clears it.
#[test]
fn recycled_slot_forgets_old_alias_hazards() -> Result<(), Box<dyn std::error::Error>> {
    let bind = QueueId::new(1).ok_or("queue")?;
    let bp = |value| Point { queue: bind, value };
    let (mut pool, mut table, mut remap) = (PagePool::new(), PageTable::new(), Remap::new(bind));
    pool.add_slab(1)?;
    let (a, b, c) = (page(4), page(5), page(9));
    commit(&mut remap, &mut pool, &mut table, &[RemapOp { page: a, to: Target::Alloc }], bp(1))?;
    commit(&mut remap, &mut pool, &mut table, &[RemapOp { page: b, to: Target::AliasOf(a) }], bp(2))?;
    let slot = table.get(a).and_then(|r| r.slot).ok_or("slot")?;
    let mut writers = SlotWriters::new();
    let mut t = Batch::new(MAIN, &mut writers);
    assert_eq!(t.draw(&[Use::write(a.addr(), 64)], &table, &remap), Ok(DrawSync { barrier: false }));
    let _ = t.finish(at(7), &mut table);
    let unbind = [RemapOp { page: a, to: Target::Unbind }, RemapOp { page: b, to: Target::Unbind }];
    commit(&mut remap, &mut pool, &mut table, &unbind, bp(3))?;
    let mut done = Completed::default();
    done.observe(MAIN, 7);
    done.observe(bind, 3);
    remap.prune(&done);
    writers.prune(&done);
    let mut freed = Vec::new();
    assert_eq!(pool.reclaim_with(&done, |s| freed.push(s)), 1);
    assert_eq!(freed, [slot]);
    commit(&mut remap, &mut pool, &mut table, &[RemapOp { page: c, to: Target::Alloc }], bp(4))?;
    assert_eq!(table.get(c).and_then(|r| r.slot), Some(slot), "the same physical slot, new owner");
    // Without forgetting: the old owner's write through A (now unbound) refuses C's valid write.
    let stale = Batch::new(MAIN, &mut writers).draw(&[Use::write(c.addr(), 64)], &table, &remap);
    assert_eq!(stale, Err(DrawError::AliasWriteHazard { slot, first: a, second: c }));
    assert!(writers.has_entries(slot));
    for s in freed {
        writers.forget_slot(s);
    }
    assert!(!writers.has_entries(slot) && writers.last_writer(slot).is_none());
    let mut t = Batch::new(MAIN, &mut writers);
    assert_eq!(t.draw(&[Use::write(c.addr(), 64)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(t.stats().rejected, 0);
    Ok(())
}

/// P1-6: with the barrier policy a sequential cross-alias WAW asks for a barrier; a write and another access
/// through two aliases inside one command are still refused.
#[test]
fn i10_sequential_waw_requests_barrier() {
    let (table, remap, slot) = aliased();
    let (a, b) = (page(4), page(5));
    let (wa, wb, rb) = (Use::write(a.addr(), 64), Use::write(b.addr() + 128, 64), Use::read(b.addr(), 16));
    let mut writers = SlotWriters::new();
    let mut t = Batch::with_policy(MAIN, &mut writers, WawPolicy::Barrier);
    assert_eq!(t.draw(&[wa], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(t.draw(&[wb], &table, &remap), Ok(DrawSync { barrier: true }), "WAW: barrier, not a skipped draw");
    assert_eq!(t.draw(&[wb], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(t.draw(&[rb], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(t.draw(&[wa], &table, &remap), Ok(DrawSync { barrier: true }));
    assert_eq!(t.draw(&[Use::read(a.addr(), 16), wb], &table, &remap), Err(DrawError::AliasWriteHazard { slot, first: a, second: b }));
    assert_eq!(t.stats(), BatchStats { draws: 5, rejected: 1, barriers: 2, foreign_waits: 0 });
}

/// P1-6: two lists recorded on two threads with only `&AliasBitmap`, merged at execute time.
#[test]
fn recorded_lists_merge_across_threads() -> Result<(), Box<dyn std::error::Error>> {
    let bind = QueueId::new(1).ok_or("queue")?;
    let (mut table, _, slot) = aliased();
    let mut remap = Remap::new(bind);
    let (a, b) = (page(4), page(5));
    // A 64 MiB un-aliased buffer at pages 64..1088, one page of which carries a pending bind epoch.
    let big = Use::read(64 << 16, 64 << 20);
    let mut pool = PagePool::new();
    pool.add_slab(4)?;
    commit(&mut remap, &mut pool, &mut table, &[RemapOp { page: page(100), to: Target::Alloc }], Point { queue: bind, value: 3 })?;
    let bitmap = AliasBitmap::new(1 << 12);
    bitmap.set(a);
    bitmap.set(b);
    let record0 = |bm: &AliasBitmap| -> Result<RecordList, DrawError> {
        let mut l = RecordList::new();
        for _ in 0..10_000 {
            l.record(&[big, Use::read(0x9_0000, 16)], bm)?;
        }
        l.record(&[Use::write(a.addr(), 64)], bm)?;
        Ok(l)
    };
    let record1 = |bm: &AliasBitmap| -> Result<RecordList, DrawError> {
        let mut l = RecordList::new();
        l.record(&[Use::write(b.addr(), 64)], bm)?;
        l.record(&[Use::write(b.addr(), 64), Use::read(a.addr(), 16)], bm)?;
        l.barrier();
        l.record(&[Use::write(a.addr(), 64)], bm)?;
        Ok(l)
    };
    let (l0, l1) = std::thread::scope(|s| {
        let (t0, t1) = (s.spawn(|| record0(&bitmap)), s.spawn(|| record1(&bitmap)));
        (t0.join(), t1.join())
    });
    let dbg = |e: DrawError| format!("{e:?}");
    let (l0, l1) = (l0.map_err(|_| "thread")?.map_err(dbg)?, l1.map_err(|_| "thread")?.map_err(dbg)?);
    assert_eq!(l0.runs(), 20_001, "one run per range, never one entry per page");
    let mut writers = SlotWriters::new();
    let (batch, syncs) = merge(&mut writers, MAIN, &[&l0, &l1], &table, &remap, &bitmap);
    let hazard = Err(DrawError::AliasWriteHazard { slot, first: a, second: b });
    // Two aliases written in one command refuse list 1 whole (spec 19 C6): none of it is tracked.
    assert_eq!(syncs, [CommandSync { list: 1, command: 1, result: hazard }]);
    assert_eq!(batch.stats(), BatchStats { draws: 10_001, rejected: 1, barriers: 0, foreign_waits: 0 });
    // I3 over the coalesced runs: page 100's bind epoch. Pages: one alias (list 0), 1024 + 1 un-aliased.
    assert_eq!(batch.wait(&remap), RetireAt::NOW.after(Point { queue: bind, value: 3 }));
    assert_eq!(batch.pages(), 1 + 1024 + 1);
    let p = at(9);
    let _ = batch.finish(p, &mut table);
    assert_eq!(table.get(page(100)).map(|r| r.users.value(MAIN)), Some(9));
    assert_eq!((writers.unsynced(slot, MAIN), writers.last_writer(slot)), (Some((a, p)), Some(p)));
    Ok(())
}

/// Fix 3a: a write merged from an un-aliased run (no hazard entry) is promoted by `mark_aliased` (via `refresh`)
/// when its slot gains a second alias, so the first read through the new alias asks for the barrier.
#[test]
fn unaliased_write_promoted_when_aliased() {
    let (mut table, slot) = (PageTable::new(), Slot::new(0, 3));
    let (a, b, remap) = (page(4), page(5), Remap::new(MAIN));
    table.entry(a).slot = Some(slot);
    let bitmap = AliasBitmap::new(64);
    let mut l = RecordList::new();
    assert_eq!(l.record(&[Use::write(a.addr(), 64)], &bitmap), Ok(0));
    let mut writers = SlotWriters::new();
    let (batch, syncs) = merge(&mut writers, MAIN, &[&l], &table, &remap, &bitmap);
    assert!(syncs.is_empty());
    let _ = batch.finish(at(7), &mut table);
    assert_eq!((writers.unsynced(slot, MAIN), writers.has_entries(slot), writers.last_writer(slot)), (None, false, Some(at(7))));
    // Publish B as an alias of A: refresh the source before staging, then mark both pages.
    writers.refresh(&mut table, a);
    table.entry(b).slot = Some(slot);
    bitmap.set(a);
    bitmap.set(b);
    assert_eq!(writers.unsynced(slot, MAIN), Some((a, at(7))), "the quiet write became a hazard entry");
    assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: true }));
    // A barrier on the queue before the alias exists covers the quiet write: nothing is promoted.
    writers.forget_slot(slot);
    let mut t = Batch::new(MAIN, &mut writers);
    t.runs.push(PageRun { span: PageSpan { first: a.number(), count: 1 }, write: true, aliased: false });
    let _ = t.finish(at(8), &mut table);
    let mut t = Batch::new(MAIN, &mut writers);
    t.barrier();
    let _ = t.finish(at(9), &mut table);
    writers.mark_aliased(slot);
    assert_eq!(writers.unsynced(slot, MAIN), None);
}

/// Fix 3b: an alias published after `RecordList::record` tagged the runs un-aliased is caught at merge time by
/// re-checking the bitmap.
#[test]
fn alias_published_after_record_is_rechecked() -> Result<(), DrawError> {
    let (table, remap, _) = aliased();
    let (a, b) = (page(4), page(5));
    let bitmap = AliasBitmap::new(64);
    let mut l = RecordList::new();
    l.record(&[Use::write(a.addr(), 64)], &bitmap)?;
    l.record(&[Use::read(b.addr(), 16)], &bitmap)?;
    assert!(l.runs.iter().all(|r| !r.aliased), "recorded before the alias existed");
    bitmap.set(a);
    bitmap.set(b);
    let mut writers = SlotWriters::new();
    let (batch, syncs) = merge(&mut writers, MAIN, &[&l], &table, &remap, &bitmap);
    assert_eq!(syncs, [CommandSync { list: 0, command: 1, result: Ok(DrawSync { barrier: true }) }]);
    assert_eq!(batch.stats().barriers, 1);
    Ok(())
}

/// Fix 4: a submission that may touch any page of the window (`allow_unrooted_bda`) waits for every pending bind
/// epoch, including pages no `Use` listed.
#[test]
fn draw_window_waits_for_every_pending_bind() -> Result<(), Box<dyn std::error::Error>> {
    let bind = QueueId::new(1).ok_or("queue")?;
    let (mut pool, mut table, mut remap) = (PagePool::new(), PageTable::new(), Remap::new(bind));
    pool.add_slab(4)?;
    commit(&mut remap, &mut pool, &mut table, &[RemapOp { page: page(100), to: Target::Alloc }], Point { queue: bind, value: 3 })?;
    commit(&mut remap, &mut pool, &mut table, &[RemapOp { page: page(200), to: Target::Alloc }], Point { queue: bind, value: 4 })?;
    let mut writers = SlotWriters::new();
    let mut b = Batch::new(MAIN, &mut writers);
    assert_eq!(b.draw(&[Use::read(page(9).addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(b.wait(&remap), RetireAt::NOW, "page 9 has no epoch");
    assert_eq!(b.draw_window(&[], Access::Read, &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(b.wait(&remap), RetireAt::NOW.after(Point { queue: bind, value: 4 }));
    let mut done = Completed::default();
    done.observe(bind, 4);
    remap.prune(&done);
    assert_eq!(b.wait(&remap), RetireAt::NOW);
    Ok(())
}

/// Window gap (a)+(b): a window command is refused while a remap is open, and once submitted it is a user of every
/// page, so unbinding a page it never listed waits for it and frees the slot only behind it.
#[test]
fn draw_window_is_a_user_of_every_page() -> Result<(), Box<dyn std::error::Error>> {
    let bind = QueueId::new(1).ok_or("queue")?;
    let bp = |value| Point { queue: bind, value };
    let (mut pool, mut table, mut remap) = (PagePool::new(), PageTable::new(), Remap::new(bind));
    pool.add_slab(1)?;
    let a = page(40);
    commit(&mut remap, &mut pool, &mut table, &[RemapOp { page: a, to: Target::Alloc }], bp(1))?;
    let mut writers = SlotWriters::new();
    let tx = remap.stage(&[RemapOp { page: page(77), to: Target::Unbind }, RemapOp { page: a, to: Target::Unbind }], &mut pool, &table)?;
    let mut b = Batch::new(MAIN, &mut writers);
    assert_eq!(b.draw_window(&[], Access::Write, &table, &remap), Err(DrawError::InFlight(a)), "an open remap may be under it");
    remap.abort(tx, &mut pool, &mut table)?;
    assert_eq!(b.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: false }));
    let _ = b.finish(at(9), &mut table);
    assert_eq!((table.window_users().value(MAIN), table.get(a).map(|r| r.users.value(MAIN))), (9, Some(0)));
    commit(&mut remap, &mut pool, &mut table, &[RemapOp { page: a, to: Target::Unbind }], bp(2))?;
    let mut done = Completed::default();
    done.observe(bind, 2);
    done.observe(MAIN, 8);
    assert_eq!(pool.reclaim(&done), 0, "the window shader at 9 may still touch the old slot");
    done.observe(MAIN, 9);
    assert_eq!(pool.reclaim(&done), 1);
    Ok(())
}

/// Window gap (b): a window write may go through any alias of any slot, so on its queue the next access to a
/// resolved slot asks for the barrier (also in the next submission), a window access after an unsynchronised
/// write asks for one, and another queue waits for it.
#[test]
fn draw_window_alias_hazards() -> Result<(), Box<dyn std::error::Error>> {
    let q1 = QueueId::new(1).ok_or("queue")?;
    let (mut table, remap, slot) = aliased();
    let (a, b) = (page(4), page(5));
    let mut writers = SlotWriters::new();
    let mut t = Batch::new(MAIN, &mut writers);
    assert_eq!(t.draw(&[Use::write(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(t.draw_window(&[], Access::Read, &table, &remap), Ok(DrawSync { barrier: true }), "RAW through an unknown alias");
    assert_eq!(t.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: true }), "WAR through an unknown alias");
    assert_eq!(t.draw(&[Use::read(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: true }));
    assert_eq!(t.draw(&[Use::read(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(t.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: true }), "the read of A");
    let _ = t.finish(at(7), &mut table);
    assert!(!writers.has_entries(Slot::new(0, 9)), "window accesses are checked by un-aliased runs too");
    // Next submission on the same queue: the unsynchronised window write is seeded.
    let mut n = Batch::new(MAIN, &mut writers);
    assert_eq!(n.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: true }));
    // Another queue waits for it, for a slot access and for a window access.
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(7)));
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw_window(&[], Access::Read, &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(7)));
    // A barrier on the queue synchronises it on that queue; another queue still waits for it.
    let mut n = Batch::new(MAIN, &mut writers);
    n.barrier();
    let _ = n.finish(at(8), &mut table);
    assert_eq!((writers.unsynced(slot, MAIN), writers.pending_reads(slot, MAIN)), (None, None));
    assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(7)));
    // Q1 waited for it, then a barrier: covered for other queues.
    o.barrier();
    let _ = o.finish(Point { queue: q1, value: 1 }, &mut table);
    assert!(covered(&writers, slot, MAIN, q1));
    let mut done = Completed::default();
    done.observe(q1, 1);
    writers.prune(&done);
    assert_eq!(writers.pending_reads(slot, q1), None, "Q1's own read through B completed");
    assert!(writers.has_entries(slot), "main's write stays exposed to queues that never waited for it");
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(7)), "Q1's slot-level wait does not cover main's window write");
    Ok(())
}

/// One list of `(runs, aliased)` commands (bypassing `RecordList::record`, which tags runs from the bitmap).
fn list(commands: &[&[(GuestPage, bool, bool)]]) -> RecordList {
    let mut l = RecordList::new();
    for cmd in commands {
        let start = l.runs.len() as u32;
        for &(p, write, aliased) in cmd.iter() {
            l.runs.push(PageRun { span: PageSpan { first: p.number(), count: 1 }, write, aliased });
        }
        l.items.push(Item::Draw { start, end: l.runs.len() as u32 });
    }
    l
}

/// Finding 2: un-aliased runs and window accesses order each other in both directions: a run after a window access
/// asks for a barrier (same queue) or waits (other queue); a window access after a run, also an earlier
/// submission's run no barrier covered (`quiet`), likewise.
#[test]
fn window_and_unaliased_runs_order_each_other() -> Result<(), Box<dyn std::error::Error>> {
    let q1 = QueueId::new(1).ok_or("queue")?;
    let (mut table, remap, _) = aliased();
    let (c, s7) = (page(20), Slot::new(0, 7));
    table.entry(c).slot = Some(s7);
    let bitmap = AliasBitmap::new(64);
    let mut writers = SlotWriters::new();
    // Window write on main, then an un-aliased read run on main (barrier) and on Q1 (wait).
    let mut t = Batch::new(MAIN, &mut writers);
    assert_eq!(t.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: false }));
    let _ = t.finish(at(7), &mut table);
    let reads = list(&[&[(c, false, false)]]);
    let (b, syncs) = merge(&mut writers, MAIN, &[&reads], &table, &remap, &bitmap);
    assert_eq!(syncs, [CommandSync { list: 0, command: 0, result: Ok(DrawSync { barrier: true }) }]);
    drop(b);
    let (b, syncs) = merge(&mut writers, q1, &[&reads], &table, &remap, &bitmap);
    assert_eq!((syncs.len(), b.wait(&remap)), (0, RetireAt::NOW.after(at(7))));
    drop(b);
    // Within one merge: an un-aliased write run, then (after the window barrier) a window access sees it.
    let mut fresh = SlotWriters::new();
    let writes = list(&[&[(c, true, false)]]);
    let (b, syncs) = merge(&mut fresh, MAIN, &[&writes], &table, &remap, &bitmap);
    assert!(syncs.is_empty());
    let _ = b.finish(at(8), &mut table);
    // Next submission on main: the quiet write is seeded, so a window read asks for the barrier; Q1 waits for it.
    assert_eq!(Batch::new(MAIN, &mut fresh).draw_window(&[], Access::Read, &table, &remap), Ok(DrawSync { barrier: true }));
    let mut o = Batch::new(q1, &mut fresh);
    assert_eq!(o.draw_window(&[], Access::Read, &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(8)));
    // An un-aliased run then a window write in one direct batch: the run's own record asks for the barrier.
    let mut d = Batch::new(MAIN, &mut fresh);
    d.barrier();
    assert_eq!(d.apply(&[], &mut HashMap::new(), None, Plain { write: false, read: true }), Ok(DrawSync { barrier: false }));
    assert_eq!(d.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: true }), "WAR through an unknown alias");
    Ok(())
}

/// Finding 3: an un-aliased write run on a page the same submission also read through a resolved alias is recorded
/// as a write (page table, last writer, own quiet entry), not dropped.
#[test]
fn unaliased_write_on_resolved_read_page_is_recorded() {
    let (mut table, remap, slot) = aliased();
    let a = page(4);
    let bitmap = AliasBitmap::new(64);
    let l = list(&[&[(a, false, true)], &[(a, true, false)]]);
    let mut writers = SlotWriters::new();
    let (batch, syncs) = merge(&mut writers, MAIN, &[&l], &table, &remap, &bitmap);
    assert!(syncs.is_empty());
    let _ = batch.finish(at(7), &mut table);
    assert_eq!(table.get(a).and_then(|r| r.last_writer), Some(at(7)));
    assert_eq!(table.get(page(5)).map(|r| r.users.value(MAIN)), Some(0), "B was not touched");
    assert_eq!(writers.last_writer(slot), Some(at(7)));
    assert_eq!(writers.exposed_write(slot, MAIN), Some((Some(a), at(7))));
    writers.mark_aliased(slot);
    assert_eq!(writers.unsynced(slot, MAIN), Some((a, at(7))), "the quiet write is promoted");
}

/// Finding 4: an in-flight read through an un-aliased run is kept (`quiet_read`) and promoted when the slot gains
/// an alias, so a write through the new alias asks for the barrier (same queue) or waits (other queue) until the
/// read completes.
#[test]
fn unaliased_read_promoted_when_aliased() -> Result<(), Box<dyn std::error::Error>> {
    let q1 = QueueId::new(1).ok_or("queue")?;
    let (mut table, slot) = (PageTable::new(), Slot::new(0, 3));
    let (a, b, remap) = (page(4), page(5), Remap::new(MAIN));
    table.entry(a).slot = Some(slot);
    let bitmap = AliasBitmap::new(64);
    let mut writers = SlotWriters::new();
    let (batch, _) = merge(&mut writers, MAIN, &[&list(&[&[(a, false, false)]])], &table, &remap, &bitmap);
    let _ = batch.finish(at(7), &mut table);
    assert_eq!((writers.pending_reads(slot, MAIN), writers.has_entries(slot)), (None, false));
    writers.refresh(&mut table, a);
    table.entry(b).slot = Some(slot);
    assert_eq!(writers.pending_reads(slot, MAIN), Some((Some(a), at(7))));
    assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: true }));
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(7)));
    drop(o);
    let mut done = Completed::default();
    done.observe(MAIN, 7);
    writers.prune(&done);
    assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW, "a completed read needs execution order only");
    Ok(())
}

/// Finding 5: a barrier on the producing queue orders that queue only. Queue 0 writes the slot through A, then
/// records a barrier (in the same submission or the next one); queue 1 reading or writing through B still waits
/// on queue 0's point.
#[test]
fn own_barrier_keeps_write_exposed_to_other_queues() -> Result<(), Box<dyn std::error::Error>> {
    let q1 = QueueId::new(1).ok_or("queue")?;
    let (mut table, remap, slot) = aliased();
    let (a, b) = (page(4), page(5));
    let mut writers = SlotWriters::new();
    let mut t = Batch::new(MAIN, &mut writers);
    assert_eq!(t.draw(&[Use::write(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    t.barrier();
    let _ = t.finish(at(7), &mut table);
    let mut t = Batch::new(MAIN, &mut writers);
    t.barrier();
    let _ = t.finish(at(8), &mut table);
    assert_eq!((writers.unsynced(slot, MAIN), writers.exposed_write(slot, MAIN)), (None, Some((Some(a), at(7)))));
    let mut done = Completed::default();
    done.observe(MAIN, 8);
    writers.prune(&done);
    assert!(writers.has_entries(slot), "completion is not visibility to another queue");
    assert_eq!(Batch::new(MAIN, &mut writers).draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    for u in [Use::read(b.addr(), 16), Use::write(b.addr(), 16)] {
        let mut o = Batch::new(q1, &mut writers);
        assert_eq!(o.draw(&[u], &table, &remap), Ok(DrawSync { barrier: false }));
        assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(7)), "{u:?}");
    }
    // Q1 waits for it and records a barrier: covered.
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    o.barrier();
    let _ = o.finish(Point { queue: q1, value: 1 }, &mut table);
    assert!(covered(&writers, slot, MAIN, q1));
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW);
    Ok(())
}

/// Spec 19 F4: a wait by one queue (then its barrier) covers an exposed entry for that queue only. Q0 writes the slot
/// through A; Q1 reads through B (waits, barrier); Q2, first used afterwards, reading through B still waits for Q0.
/// Q0 write, Q1 write through the other alias, Q2 read waits for Q1. `prune` and `forget_slot` keep their rules.
#[test]
fn third_queue_still_waits_after_another_queue_waited() -> Result<(), Box<dyn std::error::Error>> {
    let (q1, q2) = (QueueId::new(1).ok_or("queue")?, QueueId::new(2).ok_or("queue")?);
    let (mut table, remap, slot) = aliased();
    let (a, b) = (page(4), page(5));
    let q_at = |queue, value| Point { queue, value };
    let mut writers = SlotWriters::new();
    let mut t = Batch::new(MAIN, &mut writers);
    assert_eq!(t.draw(&[Use::write(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    let _ = t.finish(at(7), &mut table);
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(7)));
    o.barrier();
    let _ = o.finish(q_at(q1, 1), &mut table);
    let mut n = Batch::new(q2, &mut writers);
    assert_eq!(n.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(n.wait(&remap), RetireAt::NOW.after(at(7)), "Q1's wait does not order Q2");
    drop(n);
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW, "Q1 already waited for Q0:7");
    drop(o);
    // Completion is not visibility: the write stays exposed to Q2; a reclaimed slot forgets it.
    let mut done = Completed::default();
    done.observe(MAIN, 7);
    writers.prune(&done);
    let mut n = Batch::new(q2, &mut writers);
    assert_eq!(n.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(n.wait(&remap), RetireAt::NOW.after(at(7)));
    drop(n);
    writers.forget_slot(slot);
    let mut n = Batch::new(q2, &mut writers);
    assert_eq!(n.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(n.wait(&remap), RetireAt::NOW);
    drop(n);
    // Q0 write through A, Q1 write through B (waits for it), Q2 read through A waits for Q1.
    let mut fresh = SlotWriters::new();
    let mut t = Batch::new(MAIN, &mut fresh);
    assert_eq!(t.draw(&[Use::write(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    let _ = t.finish(at(8), &mut table);
    let mut o = Batch::new(q1, &mut fresh);
    assert_eq!(o.draw(&[Use::write(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(8)));
    o.barrier();
    let _ = o.finish(q_at(q1, 2), &mut table);
    let mut n = Batch::new(q2, &mut fresh);
    assert_eq!(n.draw(&[Use::read(a.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(n.wait(&remap), RetireAt::NOW.after(q_at(q1, 2)));
    Ok(())
}

/// Spec 19 F4, window-wide: the same two orders with `draw_window` accesses. A wait raised by slot-level accesses
/// alone never covers a window entry.
#[test]
fn third_queue_still_waits_after_another_queue_waited_window() -> Result<(), Box<dyn std::error::Error>> {
    let (q1, q2) = (QueueId::new(1).ok_or("queue")?, QueueId::new(2).ok_or("queue")?);
    let (mut table, remap, _) = aliased();
    let b = page(5);
    let mut writers = SlotWriters::new();
    let mut t = Batch::new(MAIN, &mut writers);
    assert_eq!(t.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: false }));
    let _ = t.finish(at(7), &mut table);
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw_window(&[], Access::Read, &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap), RetireAt::NOW.after(at(7)));
    o.barrier();
    let _ = o.finish(Point { queue: q1, value: 1 }, &mut table);
    let mut n = Batch::new(q2, &mut writers);
    assert_eq!(n.draw_window(&[], Access::Read, &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(n.wait(&remap).value(MAIN), 7, "Q1's wait does not order Q2");
    drop(n);
    let mut n = Batch::new(q2, &mut writers);
    assert_eq!(n.draw(&[Use::read(b.addr(), 16)], &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(n.wait(&remap).value(MAIN), 7);
    drop(n);
    let mut o = Batch::new(q1, &mut writers);
    assert_eq!(o.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap).value(MAIN), 0, "Q1's window access waited for it");
    drop(o);
    // Q0 window write, Q1 window write (waits), Q2 window read waits for Q1.
    let mut fresh = SlotWriters::new();
    let mut t = Batch::new(MAIN, &mut fresh);
    assert_eq!(t.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: false }));
    let _ = t.finish(at(8), &mut table);
    let mut o = Batch::new(q1, &mut fresh);
    assert_eq!(o.draw_window(&[], Access::Write, &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(o.wait(&remap).value(MAIN), 8);
    o.barrier();
    let _ = o.finish(Point { queue: q1, value: 2 }, &mut table);
    let mut n = Batch::new(q2, &mut fresh);
    assert_eq!(n.draw_window(&[], Access::Read, &table, &remap), Ok(DrawSync { barrier: false }));
    assert_eq!(n.wait(&remap).value(q1), 2);
    Ok(())
}
