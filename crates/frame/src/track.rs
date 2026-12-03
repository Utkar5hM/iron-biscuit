//! Per-submission tracking: the I3 wait merge and the I10 alias guard (spec 08 section 6).
//!
//! A [`Batch`] collects every guest range the commands of one submission on one queue touch (constant buffers,
//! buffers, image backing, vertex/index/indirect ranges):
//! - **I3:** the touched pages form one deduplicated set; [`Batch::wait`] merges `Remap::required_epoch` over it once,
//!   giving the bind-timeline values the submission waits on (a GPU wait, never a CPU one: I9).
//! - **I10:** pages resolve through the page table to their physical [`Slot`], so aliases of one slot are one
//!   resource. Since the last barrier, per slot: a write through one alias then a write through another is either
//!   rejected ([`WawPolicy::Reject`], the legacy [`Batch::new`] policy: [`DrawError::AliasWriteHazard`], the command
//!   is skipped and counted) or ordered by a barrier ([`WawPolicy::Barrier`], the policy of the recording path)
//!   until [`Batch::barrier`] (the guest's barrier) intervenes; a read after a write, or a write after a read,
//!   through another alias makes [`Batch::draw`] ask for a memory barrier before the command. Within one command, a
//!   write and any other access to a slot through two aliases is always rejected (no barrier fits inside a command).
//!   Same-page ordering is the guest's.
//! - **I10 across submissions:** submissions are not ordered for memory, so [`SlotWriters`] keeps, per slot and
//!   queue, two views. **Own:** the write no barrier on that queue has synchronised yet and the reads not yet
//!   completed; [`Batch::new`] seeds its queue's own entries, so a cross-alias RAW / WAR asks for the barrier and a
//!   WAW is handled by the policy, as within one submission. **Exposed:** the latest write and pending read of the
//!   queue, with the mask of queues that waited for it (spec 19 F4: with three or more queues, one queue's wait
//!   never hides the entry from another, including a queue first used later). A barrier on the producing queue
//!   clears its own entries only: it orders that queue, never another one. A cross-alias hazard against **another queue's** exposed entry becomes a GPU wait
//!   on that queue's timeline point, merged into [`Batch::wait`] (a timeline wait orders execution and makes memory
//!   available and visible across queues). A polled completion proves execution only, not that a write is available
//!   and visible to another alias or queue: completed reads are dropped ([`SlotWriters::prune`]: write after read
//!   needs execution order only), writes never. A slot the pool reclaims starts a new life:
//!   [`SlotWriters::forget_slot`] drops its entries (feed it from `PagePool::reclaim_with`), so a recycled slot never
//!   inherits its old owner's hazards.
//! - [`Batch::finish`] records the uses in the page table at slot granularity (a write through one alias marks
//!   every touched alias written) and in [`SlotWriters`], which feeds `last_writer` to `Remap::seal` for alias sources.
//! - **Window-wide commands** ([`Batch::draw_window`], a shader lifted with `allow_unrooted_bda`): the command may reach
//!   any page through any alias. It is refused while a remap transaction is open, waits for every pending bind epoch,
//!   is recorded as a user of every page (`PageTable::window_used_at`, merged into every later `Remap::seal`), and
//!   counts as an access to every slot through an unknown alias for I10, on its queue and across queues, against
//!   resolved pages and un-aliased runs alike (in both orders).
//!
//! Two ways to fill a batch:
//! - **Direct:** [`Batch::draw`] per command on the owner thread (borrows [`SlotWriters`] mutably until `finish`).
//! - **Recorded:** recording threads build [`crate::record::RecordList`]s without touching shared state;
//!   [`SlotWriters::merge_recorded`] merges a submission's lists at execute time (un-aliased runs never go through the
//!   per-page slot maps, but are checked against window accesses), list by list (a refused list leaves no trace), and
//!   returns the batch plus a [`MergeOut`]: the commands that need a barrier, the refusals, and the queue family
//!   ownership transfers ([`crate::family`]).
//!
//! Single owner thread for `SlotWriters`; no remap may be published between the first `draw` (or the merge) and
//! `finish` of a batch.

use crate::cbv::{CbvError, PageSpan};
use crate::family::{FamilyMap, NO_FAMILY, Transfer};
use crate::record::{self, AliasBitmap, Item, PageRun, RecordList};
use biscuit_mem::page::{GuestPage, PageTable, Slot};
use biscuit_mem::remap::Remap;
use biscuit_mem::timeline::{Completed, MAX_QUEUES, Point, QueueId, RetireAt};
use std::collections::HashMap;

/// Every queue id.
fn queues() -> impl Iterator<Item = QueueId> {
    (0..MAX_QUEUES as u8).filter_map(QueueId::new)
}

/// `queue`'s bit in a waiter mask.
fn bit(queue: QueueId) -> u8 {
    1 << queue.index()
}

/// True when `queue` skips an exposed entry whose waiter mask is `waited`: it waited for it itself (spec 19 F4). With
/// the third-queue plant armed (feature `fault-injection`), the baseline two-queue rule instead: skipped by every
/// queue once any queue waited.
fn hidden(waited: u8, queue: QueueId) -> bool {
    let own = waited & bit(queue) != 0;
    #[cfg(feature = "fault-injection")]
    if !own && waited != 0 && crate::fault::armed(crate::fault::Fault::ThirdQueue) {
        crate::fault::hit(crate::fault::Fault::ThirdQueue);
        return true;
    }
    own
}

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
    /// A preallocated recording list has no room left (spec 19 F1); nothing was recorded.
    Full,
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

/// Adds one access of a command to `local`; `Some((first, second))` once the command reaches `slot` through two
/// aliases and writes it (no barrier fits inside a command). Depends on the command alone.
fn local_hazard(local: &mut HashMap<Slot, Local>, slot: Slot, page: GuestPage, write: bool) -> Option<(GuestPage, GuestPage)> {
    let l = local.entry(slot).or_insert(Local { first: page, other: None, wrote: false });
    if page != l.first && l.other.is_none() {
        l.other = Some(page);
    }
    l.wrote |= write;
    l.other.filter(|_| l.wrote).map(|o| (l.first, o))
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

/// What a sequential (inter-command) cross-alias write after write does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WawPolicy {
    /// Refuse the command with [`DrawError::AliasWriteHazard`] until the guest's barrier (legacy [`Batch::new`]).
    #[default]
    Reject,
    /// Accept it and ask for a barrier before it ([`DrawSync::barrier`]), like RAW / WAR.
    Barrier,
}

/// Window-wide accesses ([`Batch::draw_window`]) on the batch's queue since the last barrier: an access to every slot
/// through an unknown alias.
#[derive(Clone, Copy, Default)]
struct Window {
    /// An unsynchronised window write (seeded from [`SlotWriters`] or made in this batch).
    write: bool,
    /// A pending window read (seeded or made in this batch).
    read: bool,
    /// Made in this batch since its last barrier: what [`Batch::finish`] hands to [`SlotWriters`] as own entries.
    wrote_here: bool,
    read_here: bool,
}

/// Accesses through un-aliased runs ([`SlotWriters::merge_recorded`]) on the batch's queue since the last barrier
/// (seeded from [`SlotWriters`]'s own quiet entries): a later window access may reach their slots through another
/// alias.
#[derive(Clone, Copy, Default)]
struct Plain {
    write: bool,
    read: bool,
}

/// One page a batch touched: its slot (if backed) and how.
#[derive(Clone, Copy)]
struct Touch {
    slot: Option<Slot>,
    wrote: bool,
    read: bool,
}

/// The aliases one batch accessed a slot through (for its exposed entries).
#[derive(Clone, Copy)]
struct Seen {
    page: Option<GuestPage>,
    /// Through the hazard machine (a resolved page), not only an un-aliased run.
    aliased: bool,
}

impl Seen {
    fn add(map: &mut HashMap<Slot, Seen>, s: Slot, page: GuestPage, aliased: bool) {
        let e = map.entry(s).or_insert(Seen { page: Some(page), aliased });
        if e.page != Some(page) {
            e.page = None;
        }
        e.aliased |= aliased;
    }
}

/// The tracked state of one submission being recorded on one queue.
pub struct Batch<'w> {
    queue: QueueId,
    waw: WawPolicy,
    writers: &'w mut SlotWriters,
    /// Un-aliased page runs of merged recordings (coalesced at the end of the merge): I3 and usage only.
    runs: Vec<PageRun>,
    /// `writers` holds exposed entries of other queues (otherwise the foreign check is skipped).
    foreign: bool,
    pages: HashMap<GuestPage, Touch>,
    hazards: HashMap<Slot, Hazard>,
    /// Other queues' timeline points this submission waits on for cross-alias hazards.
    waits: RetireAt,
    /// The part of `waits` a window-wide command of this batch raised for other queues' window-wide accesses: only
    /// these cover their window entries (a wait raised by slot-level accesses stays conservative for them).
    win_waits: RetireAt,
    /// A barrier was recorded: every earlier access on this queue is synchronised with what follows it.
    synced: bool,
    /// Some command may touch any page of the guest window ([`Batch::draw_window`]): written, read (whole batch).
    window_wrote: bool,
    window_read: bool,
    win: Window,
    plain: Plain,
    stats: BatchStats,
    /// Scratch of [`Batch::draw`], kept to reuse the allocations.
    resolved: Vec<Resolved>,
    local: HashMap<Slot, Local>,
}

impl<'w> Batch<'w> {
    /// An empty batch for a submission on `queue`, seeded with that queue's unsynchronised writes and pending reads
    /// (prune `writers` with the latest completed values first). Borrows `writers` until [`Batch::finish`].
    /// Sequential cross-alias WAW is rejected ([`WawPolicy::Reject`]); see [`Batch::with_policy`].
    pub fn new(queue: QueueId, writers: &'w mut SlotWriters) -> Self {
        Self::with_policy(queue, writers, WawPolicy::Reject)
    }

    /// [`Batch::new`] with an explicit sequential cross-alias WAW policy.
    pub fn with_policy(queue: QueueId, writers: &'w mut SlotWriters, waw: WawPolicy) -> Self {
        let st = &writers.queues[queue.index()];
        let mut hazards: HashMap<Slot, Hazard> = HashMap::new();
        for (&s, &(w, value)) in &st.live {
            let h = hazards.entry(s).or_default();
            (h.writer, h.since) = (Some(w), Some(Point { queue, value }));
        }
        for (&s, &(r, _)) in &st.reads {
            let h = hazards.entry(s).or_default();
            match r {
                Some(p) => h.reader = Some(p),
                None => h.readers = true,
            }
        }
        let plain = Plain { write: !st.quiet.is_empty(), read: !st.quiet_reads.is_empty() };
        let win = Window { write: st.window.write.is_some(), read: st.window.read.is_some(), ..Window::default() };
        let foreign = queues().any(|q| q != queue && writers.queues[q.index()].exposed());
        Self {
            queue,
            waw,
            writers,
            runs: Vec::new(),
            foreign,
            pages: HashMap::new(),
            hazards,
            waits: RetireAt::NOW,
            win_waits: RetireAt::NOW,
            synced: false,
            window_wrote: false,
            window_read: false,
            win,
            plain,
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
        self.draw_any(uses, None, table, remap)
    }

    /// [`Batch::draw`] for a command whose shader may also access (`window`) any page of the guest window without
    /// listing it (`WindowRelative` / `DynamicBank` accesses lifted under `allow_unrooted_bda`). Refused with
    /// [`DrawError::InFlight`] while any remap transaction is open (its pages are among those the command may touch).
    /// The window access counts as an access to every slot through an unknown alias: it asks for a barrier after any
    /// unsynchronised access on this queue, waits for every other queue's unsynchronised write (and, for a write, its
    /// pending reads), and every later access to a resolved slot asks for a barrier until the next one. [`Batch::wait`]
    /// then merges every pending bind epoch and [`Batch::finish`] records the submission as a user of every page
    /// (`PageTable::window_used_at`), so no later unbind binds or frees a slot under it.
    pub fn draw_window(&mut self, uses: &[Use], window: Access, table: &PageTable, remap: &Remap) -> Result<DrawSync, DrawError> {
        if let Some(p) = remap.first_in_flight() {
            return Err(DrawError::InFlight(p));
        }
        self.draw_any(uses, Some(window), table, remap)
    }

    fn draw_any(&mut self, uses: &[Use], window: Option<Access>, table: &PageTable, remap: &Remap) -> Result<DrawSync, DrawError> {
        // The scratch buffers are moved out for the call (the check borrows `self` mutably) and put back after it.
        let (mut resolved, mut local) = (std::mem::take(&mut self.resolved), std::mem::take(&mut self.local));
        let result = self.draw_with(uses, window, table, remap, &mut resolved, &mut local);
        (self.resolved, self.local) = (resolved, local);
        result
    }

    fn draw_with(&mut self, uses: &[Use], window: Option<Access>, table: &PageTable, remap: &Remap, resolved: &mut Vec<Resolved>, local: &mut HashMap<Slot, Local>) -> Result<DrawSync, DrawError> {
        resolved.clear();
        for u in uses {
            for page in PageSpan::of(u.addr, u.len).map_err(DrawError::Range)?.pages() {
                if remap.is_in_flight(page) {
                    return Err(DrawError::InFlight(page));
                }
                resolved.push((page, table.get(page).and_then(|r| r.slot), u.access));
            }
        }
        self.apply(resolved, local, window, Plain::default())
    }

    /// The I10 check and record of one command's resolved pages, its un-aliased runs (`plain`, checked against window
    /// accesses only) and its window-wide access.
    fn apply(&mut self, resolved: &[Resolved], local: &mut HashMap<Slot, Local>, window: Option<Access>, plain: Plain) -> Result<DrawSync, DrawError> {
        local.clear();
        let (mut barrier, mut wait, mut win) = (false, RetireAt::NOW, RetireAt::NOW);
        let (mut slots, mut slot_write) = (false, false);
        for &(p, slot, a) in resolved.iter() {
            let Some(s) = slot else { continue };
            let write = a == Access::Write;
            // Two aliases of one slot in one command, one of them written (in any argument order): no barrier fits.
            if let Some((first, other)) = local_hazard(local, s, p, write) {
                return Err(self.reject(s, first, other));
            }
            (slots, slot_write) = (true, slot_write | write);
            let h = self.hazards.get(&s).copied().unwrap_or_default();
            match (h.writer, write, self.waw) {
                (Some(w), true, WawPolicy::Reject) if w != p => return Err(self.reject(s, w, p)),
                (Some(w), _, _) if w != p => barrier = true,
                _ => {}
            }
            barrier |= write && h.read_by_other(p);
            // An earlier window access may have gone through another alias of this slot.
            barrier |= self.win.write || (write && self.win.read);
            if self.foreign {
                wait = wait.merge(self.writers.foreign_wait(s, self.queue, p, write));
            }
        }
        // A window access on another queue may have gone through another alias of a resolved slot.
        if slots && self.foreign {
            wait = wait.merge(self.writers.foreign_window_only_wait(self.queue, slot_write));
        }
        // An un-aliased run may reach a slot an earlier window access went through another alias of.
        if plain.write || plain.read {
            barrier |= self.win.write || (plain.write && self.win.read);
            if self.foreign {
                wait = wait.merge(self.writers.foreign_window_only_wait(self.queue, plain.write));
            }
        }
        if let Some(a) = window {
            let write = a == Access::Write;
            barrier |= self.win.write
                || (write && self.win.read)
                || self.plain.write
                || (write && self.plain.read)
                || self.hazards.values().any(|h| h.writer.is_some() || (write && (h.readers || h.reader.is_some())));
            if self.foreign {
                wait = wait.merge(self.writers.foreign_slots_wait(self.queue, write));
                win = win.merge(self.writers.foreign_window_only_wait(self.queue, write));
            }
        }
        self.win_waits = self.win_waits.merge(win);
        let wait = wait.merge(win);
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
            let e = self.pages.entry(p).or_insert(Touch { slot, wrote: false, read: false });
            e.wrote |= a == Access::Write;
            e.read |= a == Access::Read;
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
        self.plain.write |= plain.write;
        self.plain.read |= plain.read;
        if let Some(a) = window {
            if a == Access::Write {
                (self.win.write, self.win.wrote_here, self.window_wrote) = (true, true, true);
            } else {
                (self.win.read, self.win.read_here, self.window_read) = (true, true, true);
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
    /// synchronised, including those of earlier submissions on it. Other queues are not: what this batch and earlier
    /// ones accessed stays exposed to them.
    pub fn barrier(&mut self) {
        self.hazards.clear();
        self.win = Window::default();
        self.plain = Plain::default();
        self.synced = true;
    }

    /// The submission's GPU wait: I3's merged `required_epoch` of every touched page (of every pending epoch after a
    /// [`Batch::draw_window`]: [`Remap::max_pending_epoch`]), plus the other queues' points of the cross-alias hazards
    /// [`Batch::draw`] found.
    pub fn wait(&self, remap: &Remap) -> RetireAt {
        if self.window_wrote || self.window_read {
            return self.waits.merge(remap.max_pending_epoch());
        }
        let w = self.pages.keys().fold(self.waits, |w, &p| w.merge(remap.required_epoch(p)));
        self.runs.iter().fold(w, |w, r| w.merge(remap.required_epoch_span(r.span.first, r.span.count)))
    }

    /// Distinct pages touched (pages of merged un-aliased runs counted once per access kind).
    pub fn pages(&self) -> usize {
        self.pages.len() + self.runs.iter().map(|r| r.span.count as usize).sum::<usize>()
    }

    /// Counters.
    pub fn stats(&self) -> BatchStats {
        self.stats
    }

    /// Records the batch as submitted at `point` on its queue (call once the submit, waiting on [`Batch::wait`], was
    /// accepted): every touched page is used at `point`; every touched page whose slot was written through any alias
    /// or un-aliased run is written at `point`; after a [`Batch::draw_window`], every page is used at `point`
    /// (`PageTable::window_used_at`). After a barrier, this queue's own entries leave [`SlotWriters`], and other
    /// queues' exposed slot entries at or below a point this submission waited on gain this queue's waiter bit (spec
    /// 19 F4): they stay exposed to every queue without that bit, including queues first used later. A window-wide
    /// entry gains the bit only when a window-wide command of this batch waited for it (a wait raised by slot-level
    /// accesses alone does not cover it). Other queues' own entries are never touched (this queue's wait does not order them). Every
    /// access of the batch, before or after its barriers, becomes an exposed entry of this queue.
    pub fn finish(self, point: Point, table: &mut PageTable) -> BatchStats {
        debug_assert_eq!(point.queue, self.queue, "a batch finishes on its own queue");
        if self.window_wrote || self.window_read {
            table.window_used_at(point);
        }
        // Per slot, every alias it was written / read through in this batch (resolved pages and un-aliased runs).
        let (mut wrote, mut read) = (HashMap::<Slot, Seen>::new(), HashMap::<Slot, Seen>::new());
        for (&page, t) in &self.pages {
            if let Some(s) = t.slot {
                if t.wrote {
                    Seen::add(&mut wrote, s, page, true);
                }
                if t.read {
                    Seen::add(&mut read, s, page, true);
                }
            }
        }
        // Un-aliased runs: their own entries are kept aside (`quiet`) and added after the barrier sweep below: where
        // the barrier fell among them is unknown.
        let (mut quiet, mut quiet_reads) = (Vec::new(), Vec::new());
        for r in &self.runs {
            for page in r.span.pages() {
                let Some(s) = table.get(page).and_then(|x| x.slot) else { continue };
                if r.write {
                    Seen::add(&mut wrote, s, page, false);
                    quiet.push((s, page));
                } else {
                    Seen::add(&mut read, s, page, false);
                    quiet_reads.push((s, page));
                }
            }
        }
        // Usage at slot granularity: a write through one alias (or run) marks every touched alias written.
        let slot_written = |slot: Option<Slot>| slot.is_some_and(|s| wrote.contains_key(&s));
        for (&page, t) in &self.pages {
            let rec = table.entry(page);
            if t.wrote || slot_written(t.slot) {
                rec.written_at(point);
            } else {
                rec.used_at(point);
            }
        }
        for r in &self.runs {
            for page in r.span.pages() {
                let rec = table.entry(page);
                if r.write || slot_written(rec.slot) {
                    rec.written_at(point);
                } else {
                    rec.used_at(point);
                }
            }
        }
        let (q, waits, win_waits, w) = (self.queue, self.waits, self.win_waits, self.writers);
        for &s in wrote.keys() {
            w.last.insert(s, point);
        }
        if self.synced {
            for (eq, st) in queues().zip(w.queues.iter_mut()) {
                if eq == q {
                    st.live.clear();
                    st.reads.clear();
                    st.quiet.clear();
                    st.quiet_reads.clear();
                    (st.window.write, st.window.read) = (None, None);
                    continue;
                }
                let (upto, win_upto) = (waits.value(eq), win_waits.value(eq));
                if upto != 0 {
                    for e in st.exposed_writes.values_mut().chain(st.exposed_reads.values_mut()).filter(|e| e.value <= upto) {
                        e.waited |= bit(q);
                    }
                }
                if win_upto != 0 {
                    for e in [&mut st.window.exposed_write, &mut st.window.exposed_read].into_iter().flatten().filter(|e| e.value <= win_upto) {
                        e.waited |= bit(q);
                    }
                }
            }
        }
        let (st, v) = (&mut w.queues[q.index()], point.value);
        if self.win.wrote_here {
            st.window.write = Some(v);
        }
        if self.win.read_here {
            st.window.read = Some(v);
        }
        if self.window_wrote {
            st.window.exposed_write = Some(Waited { value: v, waited: 0 });
        }
        if self.window_read {
            st.window.exposed_read = Some(Waited { value: v, waited: 0 });
        }
        for (s, page) in quiet {
            st.quiet.insert(s, (page, v));
        }
        for (s, page) in quiet_reads {
            let old = st.quiet_reads.get(&s).copied();
            st.quiet_reads.insert(s, union(old, Some(page), v));
        }
        for (s, h) in self.hazards {
            if let (Some(p), None) = (h.writer, h.since) {
                st.live.insert(s, (p, v));
            }
            if h.read_here {
                st.reads.insert(s, (if h.readers { None } else { h.reader }, v));
            }
        }
        for (map, seen) in [(&mut st.exposed_writes, wrote), (&mut st.exposed_reads, read)] {
            for (s, seen) in seen {
                let aliased = seen.aliased || map.get(&s).is_some_and(|e| e.aliased);
                map.insert(s, Exposed { page: seen.page, value: v, aliased, waited: 0 });
            }
        }
        self.stats
    }
}

/// Merges an access through `page` at `value` into reads since a barrier: the alias, `None` once several.
fn union(old: Option<(Option<GuestPage>, u64)>, page: Option<GuestPage>, value: u64) -> (Option<GuestPage>, u64) {
    match old {
        Some((p, v)) => (if p == page { page } else { None }, v.max(value)),
        None => (page, value),
    }
}

/// An access of one queue other queues must check: the aliases of its latest submission (`None` = several).
#[derive(Clone, Copy)]
struct Exposed {
    page: Option<GuestPage>,
    value: u64,
    /// Made through a resolved alias (or the slot gained one since): counts for [`SlotWriters::has_entries`].
    aliased: bool,
    /// Queues that waited for it and then recorded a barrier ([`bit`]): it is no longer a hazard for them.
    waited: u8,
}

/// A window-wide exposed access: its submission and the queues that waited for it.
#[derive(Clone, Copy)]
struct Waited {
    value: u64,
    waited: u8,
}

/// Window-wide accesses of one queue: own (since its last barrier) and exposed (to queues not in `waited`).
#[derive(Clone, Copy, Default)]
struct WindowPending {
    write: Option<u64>,
    read: Option<u64>,
    exposed_write: Option<Waited>,
    exposed_read: Option<Waited>,
}

/// What one queue left behind, per slot (see [`SlotWriters`]).
#[derive(Default)]
struct QueueState {
    /// Own, through the hazard machine: the unsynchronised write (alias, value) and the pending reads (alias, `None` =
    /// several; latest value) since the queue's last barrier.
    live: HashMap<Slot, (GuestPage, u64)>,
    reads: HashMap<Slot, (Option<GuestPage>, u64)>,
    /// Own, through un-aliased runs ([`SlotWriters::mark_aliased`] promotes them).
    quiet: HashMap<Slot, (GuestPage, u64)>,
    quiet_reads: HashMap<Slot, (Option<GuestPage>, u64)>,
    /// Exposed to other queues; not cleared by the queue's own barriers.
    exposed_writes: HashMap<Slot, Exposed>,
    exposed_reads: HashMap<Slot, Exposed>,
    window: WindowPending,
}

impl QueueState {
    /// Something another queue must check.
    fn exposed(&self) -> bool {
        !self.exposed_writes.is_empty() || !self.exposed_reads.is_empty() || self.window.exposed_write.is_some() || self.window.exposed_read.is_some()
    }
}

/// Per physical slot: the last submission that wrote it through any alias; and per slot and queue, two views:
/// - **Own** (seeds the queue's next [`Batch`]): the write (alias page, timeline value) no barrier on the queue has
///   synchronised yet and the reads (alias page, `None` for several, latest value) since its last barrier not yet
///   completed. A barrier on the queue clears them; otherwise only completion does (reads only).
/// - **Exposed** (checked by other queues): the latest write and pending reads of the queue, each with a mask of the
///   queues that waited for it (spec 19 F4). A barrier on the producing queue orders that queue only, so it leaves
///   them; a later submission of another queue that waited for them (then recorded a barrier) sets that queue's bit,
///   and the entry stays a hazard for every other queue, including one first used later. A later access of the
///   producing queue replaces it. Writes are never pruned by completion (completion is not visibility); reads are.
///
/// Accesses merged from un-aliased runs never enter the hazard machine: they are kept aside as `quiet` own entries
/// until a barrier on their queue covers them (reads also until completion), and [`SlotWriters::mark_aliased`]
/// promotes them when their slot gains a second alias, so the first access through the new alias still asks for the
/// cross-alias barrier (RAW and WAR). They do not count for [`SlotWriters::has_entries`] until then.
///
/// Window-wide accesses ([`Batch::draw_window`]) are kept per queue under the same rules: an access to every slot
/// through an unknown alias. Every access path checks them (resolved pages and un-aliased runs alike), so they do not
/// count for [`SlotWriters::has_entries`] either.
#[derive(Default)]
pub struct SlotWriters {
    last: HashMap<Slot, Point>,
    queues: [QueueState; MAX_QUEUES],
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

    /// Copies the slot-granular last writer into `page`'s record and [`SlotWriters::mark_aliased`]s its slot. Call
    /// before staging `AliasOf(page)`, so `seal` and `publish` see writes made through other aliases of the slot and
    /// the next access through the new alias is checked against an un-aliased write no barrier covered yet.
    pub fn refresh(&mut self, table: &mut PageTable, page: GuestPage) {
        if let Some(rec) = table.get_mut(page) {
            if let Some(w) = rec.slot.and_then(|s| self.last_writer(s)) {
                rec.last_writer = Some(w);
            }
            if let Some(s) = rec.slot {
                self.mark_aliased(s);
            }
        }
    }

    /// `slot` is about to be (or was just) bound at a second guest page: every access recorded through an un-aliased
    /// run that no barrier on its queue has covered (and, for reads, not yet completed) becomes an own hazard entry,
    /// unless that queue already holds a later write; exposed entries start counting for
    /// [`SlotWriters::has_entries`]. Idempotent.
    pub fn mark_aliased(&mut self, slot: Slot) {
        for st in &mut self.queues {
            if let Some(w) = st.quiet.remove(&slot) {
                let e = st.live.entry(slot).or_insert(w);
                if e.1 < w.1 {
                    *e = w;
                }
            }
            if let Some((p, v)) = st.quiet_reads.remove(&slot) {
                let old = st.reads.get(&slot).copied();
                st.reads.insert(slot, union(old, p, v));
            }
            for map in [&mut st.exposed_writes, &mut st.exposed_reads] {
                if let Some(e) = map.get_mut(&slot) {
                    e.aliased = true;
                }
            }
        }
    }

    /// The unsynchronised write of `slot` on `queue` the next [`Batch`] starts from: the alias that wrote it and the
    /// submission.
    pub fn unsynced(&self, slot: Slot, queue: QueueId) -> Option<(GuestPage, Point)> {
        self.queues[queue.index()].live.get(&slot).map(|&(p, value)| (p, Point { queue, value }))
    }

    /// The not-yet-completed reads of `slot` on `queue` since its last barrier: the alias (`None` = several) and the
    /// latest submission.
    pub fn pending_reads(&self, slot: Slot, queue: QueueId) -> Option<(Option<GuestPage>, Point)> {
        self.queues[queue.index()].reads.get(&slot).map(|&(p, value)| (p, Point { queue, value }))
    }

    /// The latest write of `slot` on `queue` exposed to other queues (whatever waited for it): its aliases (`None` =
    /// several) and the submission.
    pub fn exposed_write(&self, slot: Slot, queue: QueueId) -> Option<(Option<GuestPage>, Point)> {
        self.queues[queue.index()].exposed_writes.get(&slot).map(|e| (e.page, Point { queue, value: e.value }))
    }

    /// The latest not-yet-completed reads of `slot` on `queue` exposed to other queues.
    pub fn exposed_reads(&self, slot: Slot, queue: QueueId) -> Option<(Option<GuestPage>, Point)> {
        self.queues[queue.index()].exposed_reads.get(&slot).map(|e| (e.page, Point { queue, value: e.value }))
    }

    /// Other queues' points an access to `slot` through `page` on `queue` must wait for: a write through another alias
    /// (RAW / WAW), and for a write, reads through another alias (WAR); their own barriers notwithstanding. Entries
    /// `queue` already waited for are skipped. Window-wide entries: [`SlotWriters::foreign_window_only_wait`].
    fn foreign_wait(&self, slot: Slot, queue: QueueId, page: GuestPage, write: bool) -> RetireAt {
        let mut wait = RetireAt::NOW;
        for q in queues().filter(|&q| q != queue) {
            let st = &self.queues[q.index()];
            let reads = if write { st.exposed_reads.get(&slot) } else { None };
            for e in [st.exposed_writes.get(&slot), reads].into_iter().flatten() {
                if e.page != Some(page) && !hidden(e.waited, queue) {
                    wait = wait.after(Point { queue: q, value: e.value });
                }
            }
        }
        wait
    }

    /// Other queues' window-wide points an access on `queue` must wait for: their window writes, and for a write
    /// their window reads, unless `queue` already waited for them.
    fn foreign_window_only_wait(&self, queue: QueueId, write: bool) -> RetireAt {
        let mut wait = RetireAt::NOW;
        for q in queues().filter(|&q| q != queue) {
            let w = &self.queues[q.index()].window;
            for e in [w.exposed_write, w.exposed_read.filter(|_| write)].into_iter().flatten() {
                if !hidden(e.waited, queue) {
                    wait = wait.after(Point { queue: q, value: e.value });
                }
            }
        }
        wait
    }

    /// Other queues' slot-granular points a window access on `queue` must wait for: every exposed write (RAW / WAW
    /// through an unknown alias), and for a write every exposed pending read (WAR), resolved or un-aliased, unless
    /// `queue` already waited for it. Window-wide entries: [`SlotWriters::foreign_window_only_wait`].
    fn foreign_slots_wait(&self, queue: QueueId, write: bool) -> RetireAt {
        let mut wait = RetireAt::NOW;
        for q in queues().filter(|&q| q != queue) {
            let st = &self.queues[q.index()];
            let reads = st.exposed_reads.values().filter(|_| write);
            let value = st.exposed_writes.values().chain(reads).filter(|e| !hidden(e.waited, queue)).map(|e| e.value).max().unwrap_or(0);
            wait = wait.after(Point { queue: q, value });
        }
        wait
    }

    /// Forgets what completion settles: last writers (a completed write needs no bind wait) and reads (write after read
    /// needs execution order only), own and exposed. Writes stay: completion is not availability or visibility.
    pub fn prune(&mut self, done: &Completed) {
        self.last.retain(|_, p| done.get(p.queue) < p.value);
        for (q, st) in queues().zip(self.queues.iter_mut()) {
            let d = done.get(q);
            st.reads.retain(|_, e| e.1 > d);
            st.quiet_reads.retain(|_, e| e.1 > d);
            st.exposed_reads.retain(|_, e| e.value > d);
            st.window.read = st.window.read.filter(|&v| v > d);
            st.window.exposed_read = st.window.exposed_read.filter(|e| e.value > d);
        }
    }

    /// Forgets everything about `slot` (last writer, own and exposed entries on every queue). Call when the pool
    /// reclaims it (`PagePool::reclaim_with`): its next owner starts with no stale alias hazard.
    pub fn forget_slot(&mut self, slot: Slot) {
        self.last.remove(&slot);
        for st in &mut self.queues {
            st.live.remove(&slot);
            st.reads.remove(&slot);
            st.quiet.remove(&slot);
            st.quiet_reads.remove(&slot);
            st.exposed_writes.remove(&slot);
            st.exposed_reads.remove(&slot);
        }
    }

    /// True while `slot` has an own unsynchronised write or pending read on some queue, or an exposed access made
    /// through an alias: its pages must take the per-page path ([`crate::record::AliasBitmap::refresh`]). Window
    /// accesses do not count: un-aliased runs check them too.
    pub fn has_entries(&self, slot: Slot) -> bool {
        self.queues.iter().any(|st| {
            let aliased = |m: &HashMap<Slot, Exposed>| m.get(&slot).is_some_and(|e| e.aliased);
            st.live.contains_key(&slot) || st.reads.contains_key(&slot) || aliased(&st.exposed_writes) || aliased(&st.exposed_reads)
        })
    }

    /// Execute-time merge of one submission's recorded lists, in submission order, on `queue` of queue family
    /// `family` (prune first, as for [`Batch::new`]). Resolves I3 (the batch's [`Batch::wait`]) and I10 within and
    /// across the lists and against earlier submissions, with [`WawPolicy::Barrier`]: a sequential cross-alias write
    /// after write asks for a barrier. Fills `out` (its capacity is kept across submissions):
    /// - `stale`: every list `stale` returns true for (it holds a stale `GuestDesc`; the caller's check);
    /// - `syncs`: the first refusal of each refused list (`InFlight`, `AliasWriteHazard` for two aliases written within
    ///   one command, `Range` for a page beyond `families`), then, for the accepted lists, every command that needs a
    ///   barrier before it; every other command runs as recorded;
    /// - `transfers`: every page range the accepted lists touch that a family other than `family` owns (spec 19 F5).
    ///
    /// Transaction-safe: a refused list is skipped whole (spec 19 C6) and leaves no trace in the batch, so tracking
    /// never records part of a list. Refusals depend on the command alone (and the remap and bitmap), so they are
    /// found before any list is merged. `self` changes only in [`Batch::finish`] and `families` only in
    /// [`FamilyMap::commit`]: drop the batch without finishing it when the submit is not accepted.
    ///
    /// Un-aliased runs are checked for in-flight pages in O(min(run, in-flight)) and against window accesses (this
    /// queue's: a barrier; other queues': a wait), and kept as runs; only aliased runs resolve their pages to slots. A
    /// run's recorded tag is re-checked against `aliases` (the owner's bitmap, as published now): an alias published
    /// between `RecordList::record` and this merge sends the run down the slow path instead of being missed.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_recorded<'w>(
        &'w mut self,
        queue: QueueId,
        family: u8,
        lists: &[&RecordList],
        table: &PageTable,
        remap: &Remap,
        aliases: &AliasBitmap,
        families: &FamilyMap,
        mut stale: impl FnMut(u32, &RecordList) -> bool,
        out: &mut MergeOut,
    ) -> Batch<'w> {
        out.clear(family);
        let mut b = Batch::with_policy(queue, self, WawPolicy::Barrier);
        let (mut resolved, mut local, mut plain) = (Vec::new(), HashMap::new(), Vec::new());
        let slow = |r: &PageRun| r.aliased || aliases.any_in(r.span);
        // Refusals first: a list is merged whole or not at all.
        for (li, list) in lists.iter().enumerate() {
            let li = li as u32;
            if stale(li, list) {
                out.stale.push(li);
                out.refused.push(true);
                continue;
            }
            let refusal = list.items.iter().enumerate().find_map(|(ci, item)| {
                let &Item::Draw { start, end } = item else { return None };
                let runs = list.runs.get(start as usize..end as usize).unwrap_or_default();
                let err = if runs.iter().any(|r| !families.covers(r.span)) {
                    Some(DrawError::Range(CbvError::OutOfRange))
                } else if let Some(p) = runs.iter().find_map(|r| remap.in_flight_in(r.span.first, r.span.count)) {
                    Some(DrawError::InFlight(p))
                } else {
                    local.clear();
                    runs.iter().filter(|r| slow(r)).flat_map(|r| r.span.pages().map(move |p| (p, r.write))).find_map(|(p, write)| {
                        let s = table.get(p).and_then(|x| x.slot)?;
                        local_hazard(&mut local, s, p, write).map(|(first, second)| DrawError::AliasWriteHazard { slot: s, first, second })
                    })
                };
                err.map(|e| (ci as u32, e))
            });
            if let Some((command, e)) = refusal {
                if matches!(e, DrawError::AliasWriteHazard { .. }) {
                    b.stats.rejected += 1;
                }
                out.syncs.push(CommandSync { list: li, command, result: Err(e) });
            }
            out.refused.push(refusal.is_some());
        }
        for (li, list) in lists.iter().enumerate() {
            if out.refused[li] {
                continue;
            }
            for (ci, item) in list.items.iter().enumerate() {
                let &Item::Draw { start, end } = item else {
                    b.barrier();
                    continue;
                };
                let runs = list.runs.get(start as usize..end as usize).unwrap_or_default();
                resolved.clear();
                plain.clear();
                let mut access = Plain::default();
                for r in runs {
                    out.spans.push(r.span);
                    if slow(r) {
                        resolved.extend(r.span.pages().map(|p| (p, table.get(p).and_then(|x| x.slot), r.access())));
                    } else {
                        plain.push(*r);
                        access.write |= r.write;
                        access.read |= !r.write;
                    }
                }
                // Cannot fail: the refusal pass above checked every command of this list.
                let result = b.apply(&resolved, &mut local, None, access);
                if result.is_ok() {
                    b.runs.extend_from_slice(&plain);
                }
                if result != Ok(DrawSync { barrier: false }) {
                    out.syncs.push(CommandSync { list: li as u32, command: ci as u32, result });
                }
            }
        }
        record::coalesce(&mut b.runs);
        coalesce_spans(&mut out.spans);
        for &span in &out.spans {
            families.transfers(span, family, table, &mut out.transfers);
        }
        b
    }
}

/// Sorts `spans` and merges overlapping or adjacent ones.
fn coalesce_spans(spans: &mut Vec<PageSpan>) {
    spans.sort_unstable_by_key(|s| s.first);
    let mut kept = 0usize;
    for i in 0..spans.len() {
        let s = spans[i];
        match kept.checked_sub(1).map(|k| &mut spans[k]) {
            Some(last) if s.first <= last.first + last.count => last.count = (last.first + last.count).max(s.first + s.count) - last.first,
            _ => {
                spans[kept] = s;
                kept += 1;
            }
        }
    }
    spans.truncate(kept);
}

/// What [`SlotWriters::merge_recorded`] reports for one submission. Caller-owned: the vectors keep their capacity
/// across submissions.
#[derive(Debug, Default)]
pub struct MergeOut {
    /// Refusals of refused lists, then commands of accepted lists that need a barrier before them.
    pub syncs: Vec<CommandSync>,
    /// Queue family ownership transfers the accepted lists need before they run.
    pub transfers: Vec<Transfer>,
    /// Lists refused for holding a stale `GuestDesc`.
    pub stale: Vec<u32>,
    /// The merge's family and the coalesced page spans of the accepted lists, for [`FamilyMap::commit`].
    pub(crate) family: u8,
    pub(crate) spans: Vec<PageSpan>,
    refused: Vec<bool>,
}

impl MergeOut {
    /// Empty.
    pub fn new() -> Self {
        Self { family: NO_FAMILY, ..Self::default() }
    }

    fn clear(&mut self, family: u8) {
        self.syncs.clear();
        self.transfers.clear();
        self.stale.clear();
        self.spans.clear();
        self.refused.clear();
        self.family = family;
    }

    /// True when list `list` of the last merge is refused whole (stale descriptor or a refused command).
    pub fn refused(&self, list: u32) -> bool {
        self.refused.get(list as usize).copied().unwrap_or(false)
    }
}

/// A recorded command [`SlotWriters::merge_recorded`] did not accept as-is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandSync {
    /// Index of the list in the merged slice.
    pub list: u32,
    /// The command's item index in its list (as returned by `RecordList::record`).
    pub command: u32,
    /// `Ok` with `barrier: true` (emit a memory barrier before it), or why it is skipped.
    pub result: Result<DrawSync, DrawError>,
}

#[cfg(test)]
mod tests;
