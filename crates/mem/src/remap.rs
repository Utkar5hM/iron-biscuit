//! Part B: the remap transaction (spec 06). Changes which physical slot backs a guest page, safely.
//!
//! ```text
//! Staged --seal--> Sealed --enqueue--> Enqueued --publish--> (done)
//!    \______ abort (Staged or Sealed only) ______/
//! ```
//!
//! Remap owns every pool reference it takes (`Alloc` allocates, `Bind` and `AliasOf` share) and gives every one back
//! on abort or on publish, so rollback is symmetric. Nothing here waits and no Vulkan type appears: the sparse bind
//! goes through [`BindQueue`], implemented by `biscuit-gpu`.
//!
//! Invariants (spec 06 §3):
//! - **I1** `PageRecord.slot`/`generation` change only in `publish`, after `enqueue` succeeded.
//! - **I2** the bind waits for every old use of each page (`old_users`, frozen by `seal`), for the page's earlier
//!   epoch **and** for the previous bind's signal, so binds complete in signal order: `vkQueueBindSparse` is ordered
//!   neither against `vkQueueSubmit` nor against other binds, even on one `VkQueue`. Binds alone signal the bind
//!   timeline ([`Remap::new`]).
//! - **I3** every later submission that touches a remapped page must wait for [`Remap::required_epoch`]; until
//!   `prune` sees the epoch complete, it is non-empty.
//! - **I4** the old slot is released behind `old_users` **and** the bind's own epoch.
//! - **I6** one [`BindBatch`] per transaction: sorted, runs of consecutive pages coalesced for bound runs (same slab,
//!   consecutive offsets) and for unbind runs.
//! - **I9** no function here blocks. A full pool is [`RemapError::PoolExhausted`] with the condition that frees pages.
//!
//! - **I10** an `AliasOf` source is pinned from `stage` to `publish`/`abort` (no transaction may remap it); `seal`
//!   adds its current `last_writer` to the bind's waits and `publish` copies its `last_writer` fresh.
//!
//! After publish, aliases are separate records: a write through one page is not recorded on the others. The encoder
//! (Slice 2) must track writes per slot across aliases, or forbid unsynchronised writes through two aliases.
//!
//! Single owner thread. Between `seal` and `enqueue` no submission touching the sealed pages may be submitted.

use crate::page::{GuestPage, PageTable, Slot};
use crate::pool::{PagePool, PoolError};
use crate::timeline::{Completed, Point, QueueId, RetireAt};
use std::collections::{HashMap, HashSet};

/// The timeline point of a bind submission: when it completes, the new mapping is in effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Epoch(pub Point);

/// A transaction handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TxId(u64);

/// What a guest page should map to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// No physical page (GPU reads return zero where the device guarantees it).
    Unbind,
    /// A fresh slot from the pool.
    Alloc,
    /// An existing live slot (Remap takes its own reference).
    Bind(Slot),
    /// The slot currently bound at another guest page (an alias).
    AliasOf(GuestPage),
}

/// One page's change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemapOp {
    /// The guest page.
    pub page: GuestPage,
    /// Its new target.
    pub to: Target,
}

/// A run of consecutive guest pages bound to consecutive slots of one slab (or all unbound).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindRange {
    /// First guest page.
    pub page: GuestPage,
    /// Number of pages.
    pub pages: u32,
    /// Slot of the first page; later pages use the following slot offsets. `None` = unbind the run.
    pub slot: Option<Slot>,
}

/// The sparse binds of one transaction, sorted by page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BindBatch {
    /// Coalesced ranges, ascending and disjoint.
    pub ranges: Vec<BindRange>,
}

/// Why the GPU layer refused a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindError {
    /// Out of host or device memory: nothing was bound, the transaction may be aborted.
    OutOfMemory,
    /// The device is lost: fatal.
    DeviceLost,
    /// The batch does not fit the window, slabs or queues the binder knows (a caller bug).
    Invalid(&'static str),
}

/// Submits sparse binds to a queue (implemented by `biscuit-gpu`).
pub trait BindQueue {
    /// Enqueues `batch`; the bind waits for `waits` (timeline values per queue) and signals `signal`. Never blocks.
    fn enqueue(&mut self, batch: &BindBatch, waits: &RetireAt, signal: Point) -> Result<(), BindError>;
}

/// Remap failure. Every error leaves pool, table and in-flight set exactly as they were (except `Bind`, which
/// leaves the transaction Sealed so the caller can `abort` it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemapError {
    /// `ops` was empty.
    Empty,
    /// Every op was already the current mapping: nothing to do, no timeline value needed.
    NoChange,
    /// The same page appears twice in `ops`.
    DuplicatePage(GuestPage),
    /// The page (or an alias source) is in another transaction or is itself changed by this one.
    InFlight(GuestPage),
    /// `AliasOf` a page with no slot.
    UnboundAlias(GuestPage),
    /// No free page; `Some(at)` = it frees once `at` retires, `None` = every page is live (add a slab).
    PoolExhausted(Option<RetireAt>),
    /// A pool reference error (a caller bug, e.g. `Bind` of a slot that is not live).
    Pool(PoolError),
    /// Unknown or already finished transaction.
    UnknownTx,
    /// The call is not valid in the transaction's state.
    BadState,
    /// `signal` is not above the last value this `Remap` signalled.
    SignalNotIncreasing,
    /// `signal` is not on this `Remap`'s bind timeline.
    WrongQueue,
    /// The GPU layer refused the bind.
    Bind(BindError),
}

impl std::fmt::Display for RemapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "remap: {self:?}")
    }
}

impl std::error::Error for RemapError {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Staged,
    Sealed,
    Enqueued,
}

struct Change {
    page: GuestPage,
    old: Option<Slot>,
    new: Option<Slot>,
    /// The alias source (pinned while the transaction is open).
    alias: Option<GuestPage>,
    /// Last writer of the alias source as `seal` saw it; the bind waits for it.
    writer: Option<Point>,
    /// Uses of the old binding, frozen by `seal`.
    old_users: RetireAt,
}

struct Tx {
    state: State,
    changes: Vec<Change>,
    epoch: Option<Epoch>,
}

/// Remap transactions in flight, and the per-page epochs later submissions must wait for.
pub struct Remap {
    txs: HashMap<TxId, Tx>,
    in_flight: HashSet<GuestPage>,
    /// Alias sources of open transactions, with how many ops name each.
    pinned: HashMap<GuestPage, u32>,
    epochs: HashMap<GuestPage, RetireAt>,
    bind: QueueId,
    last_bind: u64,
    next_id: u64,
}

impl Remap {
    /// No transactions. `bind` is the timeline every bind signals: binds alone signal it, never a `vkQueueSubmit`,
    /// even when binds run on the work queue.
    pub fn new(bind: QueueId) -> Self {
        Self { txs: HashMap::new(), in_flight: HashSet::new(), pinned: HashMap::new(), epochs: HashMap::new(), bind, last_bind: 0, next_id: 0 }
    }

    /// Takes the pool references and records the intended change. Nothing is visible yet: table, pool state seen by
    /// others and the in-flight set (apart from this tx's pages) are unchanged. On any error every reference taken
    /// so far is given back.
    pub fn stage(&mut self, ops: &[RemapOp], pool: &mut PagePool, table: &PageTable) -> Result<TxId, RemapError> {
        if ops.is_empty() {
            return Err(RemapError::Empty);
        }
        let mut targets = HashSet::with_capacity(ops.len());
        for op in ops {
            if !targets.insert(op.page) {
                return Err(RemapError::DuplicatePage(op.page));
            }
            if self.in_flight.contains(&op.page) || self.pinned.contains_key(&op.page) {
                return Err(RemapError::InFlight(op.page));
            }
        }
        for op in ops {
            if let Target::AliasOf(g) = op.to
                && g != op.page
                && (targets.contains(&g) || self.in_flight.contains(&g))
            {
                return Err(RemapError::InFlight(g));
            }
        }
        // Resolve in ascending page order so `Alloc` runs take consecutive pool slots and coalesce (I6).
        let mut ordered: Vec<&RemapOp> = ops.iter().collect();
        ordered.sort_by_key(|op| op.page);
        let mut changes = Vec::with_capacity(ops.len());
        for op in ordered {
            match Self::resolve(op, pool, table) {
                Ok(Some(c)) => changes.push(c),
                Ok(None) => {}
                Err(e) => {
                    Self::give_back(&changes, pool);
                    return Err(e);
                }
            }
        }
        if changes.is_empty() {
            return Err(RemapError::NoChange);
        }
        self.in_flight.extend(changes.iter().map(|c| c.page));
        for g in changes.iter().filter_map(|c| c.alias) {
            *self.pinned.entry(g).or_default() += 1;
        }
        let id = TxId(self.next_id);
        self.next_id += 1; // u64: never wraps, so a live id is never reused
        self.txs.insert(id, Tx { state: State::Staged, changes, epoch: None });
        Ok(id)
    }

    /// Resolves one op against the current table, taking at most one pool reference (none on error or no-op).
    fn resolve(op: &RemapOp, pool: &mut PagePool, table: &PageTable) -> Result<Option<Change>, RemapError> {
        let old = table.get(op.page).and_then(|r| r.slot);
        let mk = |new: Option<Slot>, alias: Option<GuestPage>| Change { page: op.page, old, new, alias, writer: None, old_users: RetireAt::NOW };
        match op.to {
            Target::Unbind => Ok(old.map(|_| mk(None, None))),
            Target::Alloc => {
                let s = pool.alloc().ok_or_else(|| RemapError::PoolExhausted(pool.next_release()))?;
                Ok(Some(mk(Some(s), None)))
            }
            Target::Bind(s) => {
                if old == Some(s) {
                    return Ok(None);
                }
                pool.share(s).map_err(RemapError::Pool)?;
                Ok(Some(mk(Some(s), None)))
            }
            Target::AliasOf(g) => {
                let src = table.get(g).ok_or(RemapError::UnboundAlias(g))?;
                let s = src.slot.ok_or(RemapError::UnboundAlias(g))?;
                if old == Some(s) {
                    return Ok(None);
                }
                pool.share(s).map_err(RemapError::Pool)?;
                Ok(Some(mk(Some(s), Some(g))))
            }
        }
    }

    /// Gives back every reference `changes` hold on new slots (never published, so no retire wait).
    fn give_back(changes: &[Change], pool: &mut PagePool) {
        for s in changes.iter().filter_map(|c| c.new) {
            let _ = pool.cancel(s);
        }
    }

    /// Closes the old bindings: each page's current `users`, plus every window-wide use
    /// ([`PageTable::window_users`]: a shader that may reach the page without listing it), is frozen as the bind's
    /// wait set and the old slot's release condition, and later `used_at` calls on those pages count toward the new
    /// binding (I3). An alias source's current `last_writer` joins the bind's waits (I10; a window-wide write is
    /// already among the window uses).
    pub fn seal(&mut self, tx: TxId, table: &mut PageTable) -> Result<(), RemapError> {
        let t = self.txs.get_mut(&tx).ok_or(RemapError::UnknownTx)?;
        if t.state != State::Staged {
            return Err(RemapError::BadState);
        }
        let window = table.window_users();
        for c in &mut t.changes {
            c.writer = c.alias.and_then(|g| table.get(g)).and_then(|r| r.last_writer);
            c.old_users = std::mem::take(&mut table.entry(c.page).users).merge(window);
        }
        t.state = State::Sealed;
        Ok(())
    }

    /// Submits the bind. `signal` must be on the bind timeline, a value the caller will signal now (claim it from the
    /// timeline only after this returns `Ok`) and strictly above the last one signalled; the bind also waits for the
    /// previous bind's signal (I2). On `Err(Bind(_))` the transaction stays Sealed: `abort` it.
    pub fn enqueue(&mut self, tx: TxId, q: &mut impl BindQueue, signal: Point) -> Result<Epoch, RemapError> {
        let t = self.txs.get(&tx).ok_or(RemapError::UnknownTx)?;
        if t.state != State::Sealed {
            return Err(RemapError::BadState);
        }
        if signal.queue != self.bind {
            return Err(RemapError::WrongQueue);
        }
        if signal.value <= self.last_bind {
            return Err(RemapError::SignalNotIncreasing);
        }
        let mut waits = RetireAt::NOW.after(Point { queue: self.bind, value: self.last_bind });
        for c in &t.changes {
            waits = waits.merge(c.old_users).merge(self.required_epoch(c.page));
            if let Some(w) = c.writer {
                waits = waits.after(w);
            }
        }
        let batch = coalesce(&t.changes);
        q.enqueue(&batch, &waits, signal).map_err(RemapError::Bind)?;
        for c in &t.changes {
            let e = self.epochs.entry(c.page).or_default();
            *e = e.after(signal);
        }
        self.last_bind = signal.value;
        let epoch = Epoch(signal);
        if let Some(t) = self.txs.get_mut(&tx) {
            t.state = State::Enqueued;
            t.epoch = Some(epoch);
        }
        Ok(epoch)
    }

    /// Makes the new mapping the table's truth: slot and generation change, old slots are released behind their
    /// old uses and the bind's epoch (I4); an alias takes its source's current `last_writer` (I10). Valid only after
    /// `enqueue` succeeded (I1). Every old slot is checked live first, so an error changes nothing.
    pub fn publish(&mut self, tx: TxId, table: &mut PageTable, pool: &mut PagePool) -> Result<(), RemapError> {
        let t = self.txs.get(&tx).ok_or(RemapError::UnknownTx)?;
        let (State::Enqueued, Some(epoch)) = (t.state, t.epoch) else {
            return Err(RemapError::BadState);
        };
        let mut releases: HashMap<Slot, u32> = HashMap::new();
        for old in t.changes.iter().filter_map(|c| c.old) {
            *releases.entry(old).or_default() += 1;
        }
        for (&s, &n) in &releases {
            match pool.refs(s) {
                None => return Err(RemapError::Pool(PoolError::UnknownSlot(s))),
                Some(r) if u32::from(r) < n => return Err(RemapError::Pool(PoolError::NotLive(s))),
                Some(_) => {}
            }
        }
        let Some(t) = self.txs.remove(&tx) else { return Err(RemapError::UnknownTx) };
        for c in &t.changes {
            let writer = c.alias.and_then(|g| table.get(g)).and_then(|r| r.last_writer);
            let rec = table.entry(c.page);
            rec.slot = c.new;
            rec.generation = rec.generation.next();
            rec.last_writer = writer;
            self.in_flight.remove(&c.page);
            if let Some(old) = c.old {
                // Cannot fail: every old slot was checked live above and the pool has not changed since.
                let _ = pool.release(old, c.old_users.merge(RetireAt::NOW.after(epoch.0)));
            }
        }
        self.unpin(&t.changes);
        Ok(())
    }

    /// Releases the pins `changes` hold on alias sources.
    fn unpin(&mut self, changes: &[Change]) {
        for g in changes.iter().filter_map(|c| c.alias) {
            if let Some(n) = self.pinned.get_mut(&g) {
                *n -= 1;
                if *n == 0 {
                    self.pinned.remove(&g);
                }
            }
        }
    }

    /// Cancels a transaction that has not been enqueued: references are given back, frozen uses restored, pages
    /// leave the in-flight set. An Enqueued transaction cannot be aborted (the GPU may already be binding).
    pub fn abort(&mut self, tx: TxId, pool: &mut PagePool, table: &mut PageTable) -> Result<(), RemapError> {
        let t = self.txs.get(&tx).ok_or(RemapError::UnknownTx)?;
        if t.state == State::Enqueued {
            return Err(RemapError::BadState);
        }
        let Some(t) = self.txs.remove(&tx) else { return Err(RemapError::UnknownTx) };
        for c in &t.changes {
            if t.state == State::Sealed {
                let rec = table.entry(c.page);
                rec.users = c.old_users.merge(rec.users);
            }
            self.in_flight.remove(&c.page);
        }
        self.unpin(&t.changes);
        Self::give_back(&t.changes, pool);
        Ok(())
    }

    /// What a submission touching `page` must wait for: the page's latest bind epoch, per queue.
    pub fn required_epoch(&self, page: GuestPage) -> RetireAt {
        self.epochs.get(&page).copied().unwrap_or(RetireAt::NOW)
    }

    /// [`Remap::required_epoch`] merged over the `count` pages from page number `first`. Costs O(min(count, pending
    /// epochs)) map work, so a large run touched by many commands costs nothing once its epochs have completed.
    pub fn required_epoch_span(&self, first: u32, count: u32) -> RetireAt {
        let end = u64::from(first) + u64::from(count);
        if (count as usize) <= self.epochs.len() {
            (first..first.saturating_add(count)).filter_map(GuestPage::new).fold(RetireAt::NOW, |w, p| w.merge(self.required_epoch(p)))
        } else {
            let inside = |p: &GuestPage| (u64::from(first)..end).contains(&u64::from(p.number()));
            self.epochs.iter().filter(|(p, _)| inside(p)).fold(RetireAt::NOW, |w, (_, at)| w.merge(*at))
        }
    }

    /// Every pending bind epoch merged (the whole guest window): what a submission must wait for when it may touch
    /// pages it cannot list, e.g. a shader lifted with `allow_unrooted_bda` dereferencing a `WindowRelative` address.
    /// O(pending epochs); `RetireAt::NOW` once `prune` has dropped them all.
    pub fn max_pending_epoch(&self) -> RetireAt {
        self.epochs.values().fold(RetireAt::NOW, |w, at| w.merge(*at))
    }

    /// The lowest page of the `count` pages from page number `first` that is in flight ([`Remap::is_in_flight`]), in
    /// O(min(count, in-flight pages)).
    pub fn in_flight_in(&self, first: u32, count: u32) -> Option<GuestPage> {
        let end = u64::from(first) + u64::from(count);
        if (count as usize) <= self.in_flight.len() {
            (first..first.saturating_add(count)).filter_map(GuestPage::new).find(|p| self.in_flight.contains(p))
        } else {
            self.in_flight.iter().filter(|p| (u64::from(first)..end).contains(&u64::from(p.number()))).min().copied()
        }
    }

    /// Drops epochs that have completed. Call with `pool.reclaim` each frame, after polling the timelines.
    pub fn prune(&mut self, completed: &Completed) {
        self.epochs.retain(|_, at| !at.is_retired(completed));
    }

    /// The lowest page of any open transaction: a submission that may touch any page of the window must not be
    /// recorded while this is `Some`.
    pub fn first_in_flight(&self) -> Option<GuestPage> {
        self.in_flight.iter().min().copied()
    }

    /// True while `page` belongs to a staged, sealed or enqueued transaction: submit nothing that touches it
    /// before `enqueue`. (A pinned alias source is not in flight: it may be used, not remapped.)
    pub fn is_in_flight(&self, page: GuestPage) -> bool {
        self.in_flight.contains(&page)
    }

    /// Transactions not yet published or aborted.
    pub fn open_transactions(&self) -> usize {
        self.txs.len()
    }

    /// Pages that still carry an epoch.
    pub fn pending_epochs(&self) -> usize {
        self.epochs.len()
    }
}

/// Sorts by page and merges runs: bound pages on the same slab with consecutive slot offsets, and unbind runs.
fn coalesce(changes: &[Change]) -> BindBatch {
    let mut v: Vec<(GuestPage, Option<Slot>)> = changes.iter().map(|c| (c.page, c.new)).collect();
    v.sort_by_key(|(p, _)| *p);
    let mut ranges: Vec<BindRange> = Vec::new();
    for (page, slot) in v {
        if let Some(last) = ranges.last_mut() {
            let adjacent = last.page.number() + last.pages == page.number();
            let joins = match (last.slot, slot) {
                (None, None) => true,
                (Some(first), Some(s)) => first.slab() == s.slab() && u32::from(first.page()) + last.pages == u32::from(s.page()),
                _ => false,
            };
            if adjacent && joins {
                last.pages += 1;
                continue;
            }
        }
        ranges.push(BindRange { page, pages: 1, slot });
    }
    BindBatch { ranges }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::QueueId;

    type R = Result<(), Box<dyn std::error::Error>>;

    const BQ: QueueId = QueueId::MAIN;

    #[derive(Default)]
    struct Recorder(Vec<(BindBatch, RetireAt)>);
    impl BindQueue for Recorder {
        fn enqueue(&mut self, b: &BindBatch, w: &RetireAt, _: Point) -> Result<(), BindError> {
            self.0.push((b.clone(), *w));
            Ok(())
        }
    }

    fn pt(v: u64) -> Point {
        Point { queue: QueueId::MAIN, value: v }
    }
    fn pg(n: u32) -> Result<GuestPage, &'static str> {
        GuestPage::new(n).ok_or("page")
    }
    fn alloc(n: u32) -> Result<RemapOp, &'static str> {
        Ok(RemapOp { page: pg(n)?, to: Target::Alloc })
    }
    fn unbind(n: u32) -> Result<RemapOp, &'static str> {
        Ok(RemapOp { page: pg(n)?, to: Target::Unbind })
    }
    fn world(pages: u32) -> Result<(PagePool, PageTable, Remap), PoolError> {
        let mut pool = PagePool::new();
        pool.add_slab(pages)?;
        Ok((pool, PageTable::new(), Remap::new(BQ)))
    }
    fn commit(r: &mut Remap, q: &mut Recorder, pool: &mut PagePool, t: &mut PageTable, ops: &[RemapOp], at: u64) -> Result<Epoch, RemapError> {
        let tx = r.stage(ops, pool, t)?;
        r.seal(tx, t)?;
        let e = r.enqueue(tx, q, pt(at))?;
        r.publish(tx, t, pool)?;
        Ok(e)
    }

    #[test]
    fn rejects_bad_batches_and_noops() -> R {
        let (mut pool, mut table, mut r) = world(8)?;
        assert_eq!(r.stage(&[], &mut pool, &table), Err(RemapError::Empty));
        assert_eq!(r.stage(&[alloc(5)?, alloc(5)?], &mut pool, &table), Err(RemapError::DuplicatePage(pg(5)?)));
        let a = r.stage(&[alloc(5)?], &mut pool, &table)?;
        assert_eq!(r.stage(&[alloc(5)?], &mut pool, &table), Err(RemapError::InFlight(pg(5)?)));
        let alias = RemapOp { page: pg(6)?, to: Target::AliasOf(pg(5)?) };
        assert_eq!(r.stage(&[alias], &mut pool, &table), Err(RemapError::InFlight(pg(5)?)));
        assert_eq!(r.stage(&[unbind(9)?], &mut pool, &table), Err(RemapError::NoChange));
        r.abort(a, &mut pool, &mut table)?;
        assert_eq!((pool.free_pages(), r.open_transactions(), r.is_in_flight(pg(5)?)), (8, 0, false));
        Ok(())
    }

    #[test]
    fn exhaustion_rolls_back_and_abort_rejects_enqueued() -> R {
        let (mut pool, mut table, mut r) = world(2)?;
        assert_eq!(r.stage(&[alloc(0)?, alloc(1)?, alloc(2)?], &mut pool, &table), Err(RemapError::PoolExhausted(None)));
        assert_eq!((pool.free_pages(), r.open_transactions()), (2, 0));
        let mut q = Recorder::default();
        let tx = r.stage(&[alloc(0)?], &mut pool, &table)?;
        r.seal(tx, &mut table)?;
        assert_eq!(r.enqueue(tx, &mut q, pt(0)), Err(RemapError::SignalNotIncreasing));
        assert_eq!(r.enqueue(tx, &mut q, Point { queue: QueueId::new(1).ok_or("q")?, value: 1 }), Err(RemapError::WrongQueue));
        r.enqueue(tx, &mut q, pt(1))?;
        assert_eq!(r.abort(tx, &mut pool, &mut table), Err(RemapError::BadState));
        r.publish(tx, &mut table, &mut pool)?;
        assert_eq!(r.publish(tx, &mut table, &mut pool), Err(RemapError::UnknownTx));
        Ok(())
    }

    #[test]
    fn coalesces_and_orders_back_to_back_binds() -> R {
        let (mut pool, mut table, mut r) = world(8)?;
        let mut q = Recorder::default();
        commit(&mut r, &mut q, &mut pool, &mut table, &[alloc(3)?, alloc(1)?, alloc(2)?, alloc(10)?], 1)?;
        let first = q.0[0].0.ranges.clone();
        assert_eq!(first.iter().map(|x| (x.page.number(), x.pages)).collect::<Vec<_>>(), [(1, 3), (10, 1)]);
        // Back-to-back: no shader used the pages, but the second bind must wait for the first (edge case 1).
        commit(&mut r, &mut q, &mut pool, &mut table, &[unbind(1)?, unbind(2)?, unbind(3)?, alloc(10)?], 2)?;
        let (batch, waits) = &q.0[1];
        assert_eq!(batch.ranges.iter().map(|x| (x.page.number(), x.pages, x.slot.is_none())).collect::<Vec<_>>(), [(1, 3, true), (10, 1, false)]);
        assert_eq!(waits.value(QueueId::MAIN), 1);
        // Old slots retire only behind the second bind's epoch (I4): four pages, released at epoch 2.
        let mut done = Completed::default();
        done.observe(QueueId::MAIN, 1);
        assert_eq!((pool.reclaim(&done), r.pending_epochs()), (0, 4));
        done.observe(QueueId::MAIN, 2);
        r.prune(&done);
        assert_eq!((pool.reclaim(&done), r.pending_epochs()), (4, 0));
        Ok(())
    }

    #[test]
    fn aliases_share_a_slot_and_users_are_frozen_by_seal() -> R {
        let (mut pool, mut table, mut r) = world(4)?;
        let mut q = Recorder::default();
        commit(&mut r, &mut q, &mut pool, &mut table, &[alloc(0)?], 1)?;
        let slot = table.get(pg(0)?).and_then(|x| x.slot).ok_or("slot")?;
        let alias = RemapOp { page: pg(1)?, to: Target::AliasOf(pg(0)?) };
        let same = RemapOp { page: pg(0)?, to: Target::Bind(slot) };
        // The alias source may not be a target of the same transaction, even as a no-op.
        assert_eq!(r.stage(&[alias, same], &mut pool, &table), Err(RemapError::InFlight(pg(0)?)));
        commit(&mut r, &mut q, &mut pool, &mut table, &[alias], 2)?;
        assert_eq!((pool.refs(slot), r.stage(&[same], &mut pool, &table)), (Some(2), Err(RemapError::NoChange)));
        table.entry(pg(1)?).used_at(pt(7));
        let tx = r.stage(&[unbind(1)?], &mut pool, &table)?;
        r.seal(tx, &mut table)?;
        assert_eq!(table.entry(pg(1)?).users, RetireAt::NOW);
        r.abort(tx, &mut pool, &mut table)?;
        assert_eq!(table.entry(pg(1)?).users.value(QueueId::MAIN), 7);
        Ok(())
    }

    #[test]
    fn consecutive_binds_chain_on_the_bind_timeline() -> R {
        let (mut pool, mut table, mut r) = world(8)?;
        let mut q = Recorder::default();
        commit(&mut r, &mut q, &mut pool, &mut table, &[alloc(0)?], 1)?;
        // Disjoint pages, no users: the second bind still waits for the first (binds may otherwise overtake).
        commit(&mut r, &mut q, &mut pool, &mut table, &[alloc(5)?], 4)?;
        assert_eq!((q.0[0].1.value(BQ), q.0[1].1.value(BQ)), (0, 1));
        Ok(())
    }

    #[test]
    fn alias_takes_the_sources_latest_writer() -> R {
        let (mut pool, mut table, mut r) = world(4)?;
        let mut q = Recorder::default();
        commit(&mut r, &mut q, &mut pool, &mut table, &[alloc(0)?], 1)?;
        table.entry(pg(0)?).written_at(Point { queue: QueueId::new(1).ok_or("q")?, value: 3 });
        let tx = r.stage(&[RemapOp { page: pg(1)?, to: Target::AliasOf(pg(0)?) }], &mut pool, &table)?;
        // The source is pinned: no transaction may remap it while the alias is open.
        assert_eq!(r.stage(&[unbind(0)?], &mut pool, &table), Err(RemapError::InFlight(pg(0)?)));
        let w1 = Point { queue: QueueId::new(1).ok_or("q")?, value: 9 };
        table.entry(pg(0)?).written_at(w1);
        r.seal(tx, &mut table)?;
        r.enqueue(tx, &mut q, pt(2))?;
        assert_eq!(q.0[1].1.value(w1.queue), 9);
        let w2 = Point { queue: w1.queue, value: 11 };
        table.entry(pg(0)?).written_at(w2);
        r.publish(tx, &mut table, &mut pool)?;
        assert_eq!(table.get(pg(1)?).and_then(|x| x.last_writer), Some(w2));
        commit(&mut r, &mut q, &mut pool, &mut table, &[unbind(0)?], 3)?;
        Ok(())
    }

    /// P0-1: a staged `Bind(slot)` does not pin page A; A is unbound and published (`release` behind A's users), then
    /// the staged transaction aborts (`cancel` drops the last reference). The slot must wait for A's users.
    #[test]
    fn aborted_bind_share_after_unbind_waits_for_the_old_users() -> R {
        let (mut pool, mut table, mut r) = world(1)?;
        let mut q = Recorder::default();
        commit(&mut r, &mut q, &mut pool, &mut table, &[alloc(0)?], 1)?;
        let slot = table.get(pg(0)?).and_then(|x| x.slot).ok_or("slot")?;
        table.entry(pg(0)?).used_at(pt(9));
        let bind = r.stage(&[RemapOp { page: pg(3)?, to: Target::Bind(slot) }], &mut pool, &table)?;
        assert_eq!(pool.refs(slot), Some(2));
        commit(&mut r, &mut q, &mut pool, &mut table, &[unbind(0)?], 2)?;
        r.abort(bind, &mut pool, &mut table)?;
        assert_eq!((pool.refs(slot), pool.free_pages(), pool.pending_pages()), (Some(0), 0, 1));
        assert_eq!(r.stage(&[alloc(5)?], &mut pool, &table), Err(RemapError::PoolExhausted(Some(RetireAt::NOW.after(pt(9))))));
        let mut done = Completed::default();
        done.observe(BQ, 8);
        assert_eq!(pool.reclaim(&done), 0, "page A's draw at 9 still reads the slot");
        done.observe(BQ, 9);
        assert_eq!(pool.reclaim(&done), 1);
        Ok(())
    }

    /// A submission that may reach any page without listing it (unrooted BDA) is a user of every binding: unbinding a
    /// page it never listed still waits for it, and the old slot is released only behind it (no use-after-free).
    #[test]
    fn window_use_holds_every_unbind() -> R {
        let (mut pool, mut table, mut r) = world(1)?;
        let mut q = Recorder::default();
        commit(&mut r, &mut q, &mut pool, &mut table, &[alloc(0)?], 1)?;
        let gfx = QueueId::new(1).ok_or("q")?;
        table.window_used_at(Point { queue: gfx, value: 9 });
        assert_eq!(table.get(pg(0)?).map(|x| x.users), Some(RetireAt::NOW), "page 0 was never listed");
        let tx = r.stage(&[unbind(0)?], &mut pool, &table)?;
        assert_eq!(r.first_in_flight(), Some(pg(0)?));
        r.seal(tx, &mut table)?;
        r.enqueue(tx, &mut q, pt(2))?;
        r.publish(tx, &mut table, &mut pool)?;
        assert_eq!((q.0[1].1.value(gfx), r.first_in_flight()), (9, None), "the bind waits for the window user");
        let mut done = Completed::default();
        done.observe(BQ, 2);
        done.observe(gfx, 8);
        assert_eq!(pool.reclaim(&done), 0, "the unrooted shader at 9 may still touch the slot");
        done.observe(gfx, 9);
        assert_eq!(pool.reclaim(&done), 1);
        Ok(())
    }

    #[test]
    fn publish_error_changes_nothing() -> R {
        let (mut pool, mut table, mut r) = world(4)?;
        let mut q = Recorder::default();
        commit(&mut r, &mut q, &mut pool, &mut table, &[alloc(0)?, alloc(1)?], 1)?;
        let tx = r.stage(&[unbind(0)?, unbind(1)?], &mut pool, &table)?;
        r.seal(tx, &mut table)?;
        r.enqueue(tx, &mut q, pt(2))?;
        // A caller bug: slot of page 1 released behind Remap's back.
        let s1 = table.get(pg(1)?).and_then(|x| x.slot).ok_or("slot")?;
        pool.release(s1, RetireAt::NOW)?;
        let before = (table.get(pg(0)?).copied(), table.get(pg(1)?).copied(), pool.free_pages(), pool.pending_pages());
        assert_eq!(r.publish(tx, &mut table, &mut pool), Err(RemapError::Pool(PoolError::NotLive(s1))));
        let after = (table.get(pg(0)?).copied(), table.get(pg(1)?).copied(), pool.free_pages(), pool.pending_pages());
        assert_eq!((before, r.open_transactions(), r.is_in_flight(pg(0)?)), (after, 1, true));
        Ok(())
    }
}
