//! Task queues and ports: submit, dispatch, monitors and termination (spec 17 Q1 to Q3).
//!
//! Layout. A [`PortCore`] is one ready list with a dispatch mode; a [`Queue`] is two port contexts (work and
//! completion), each a status and a reference to a port. `XTaskQueueCreate` makes two ports of its own;
//! `XTaskQueueCreateComposite` shares ports of other queues, so several queues may feed one ready list. A queued
//! [`Entry`] holds a reference on its queue: a queue lives until every handle is closed and nothing is queued.
//!
//! Dispatch ([`PortCore::drain_one`]). One entry is popped under the port mutex and called with no lock held; the
//! cancel flag is read at that moment (`status != Active`). The same function then signals the terminations that
//! became due on the port. Who calls it is the dispatch mode: `XTaskQueueDispatch` (manual), a pool thread per item
//! (thread pool), one thread at a time (serialized: pool threads and `XTaskQueueDispatch` share one turn), the
//! submitter (immediate).
//!
//! Unfinished work is counted per port context, not per port (`CtxSt::busy`): one count for every submit from
//! before its open check until it returns, for every waiter the scheduler is about to queue, and for every
//! [`Entry`] from its creation (delayed, ready or running) until its callback returned. A termination becomes due
//! on its port only when the count of its own context is zero. So nothing that passed the open check can be queued
//! or run after the termination was signalled, and a queue that shares a port never waits for another queue's
//! callbacks.
//!
//! Termination (Q3), per queue: both contexts become `Canceled` (new items are still taken but run canceled); the
//! work context becomes `Terminating` (new items fail with `E_ABORT`), its delayed items and waiters are queued at
//! once, and when nothing of the work context is unfinished, the same happens to the completion context; then the
//! termination callback runs. Async calls in flight hold the work context's termination back until they completed,
//! which is why the completion port keeps taking items while the work context drains.
//!
//! Lock order: a port mutex and a context mutex are leaves; no lock is held while a guest callback runs or a queue
//! reference is dropped.

use super::sched::{self, WaitReg};
use super::{
    E_ABORT, E_HANDLE, E_INVALIDARG, HRESULT, S_OK, XTaskQueueCallback, XTaskQueueDispatchMode, XTaskQueueHandle,
    XTaskQueueMonitorCallback, XTaskQueuePort, XTaskQueuePortHandle, XTaskQueueTerminatedCallback,
};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

const QUEUE_SIG: u32 = 0x5153_4942;
const PORT_SIG: u32 = 0x5053_4942;

const ACTIVE: u8 = 0;
const CANCELED: u8 = 1;
const TERMINATING: u8 = 2;
const TERMINATED: u8 = 3;

static LIVE: AtomicUsize = AtomicUsize::new(0);

/// Live queue objects.
pub(super) fn live() -> usize {
    LIVE.load(SeqCst)
}

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(super) fn wait<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(PoisonError::into_inner)
}

/// A guest value the engine stores and hands back but never dereferences (a callback context, a wait handle).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Opaque(pub *mut c_void);

// SAFETY: never dereferenced here; the guest API hands these values to callbacks on other threads by design.
unsafe impl Send for Opaque {}
// SAFETY: as above.
unsafe impl Sync for Opaque {}

/// One callback to run: delayed, ready or running. Holds its queue alive, and counts as unfinished on its port
/// context, from its creation until it is dropped (after its callback returned).
pub(super) struct Entry {
    q: Arc<Queue>,
    kind: XTaskQueuePort,
    cb: XTaskQueueCallback,
    context: Opaque,
    /// The wait registration that queued it; re-armed after the callback returned.
    waiter: Option<Arc<WaitReg>>,
}

impl Entry {
    pub fn new(q: &Arc<Queue>, kind: XTaskQueuePort, cb: XTaskQueueCallback, context: Opaque, waiter: Option<Arc<WaitReg>>) -> Self {
        q.hold(kind);
        Self { q: q.clone(), kind, cb, context, waiter }
    }

    /// Whether this entry belongs to the port context `kind` of `q`.
    pub fn is_for(&self, q: &Arc<Queue>, kind: XTaskQueuePort) -> bool {
        Arc::ptr_eq(&self.q, q) && self.kind == kind
    }

    /// The port this entry is dispatched on.
    pub fn port(&self) -> Arc<PortCore> {
        self.q.port(self.kind).clone()
    }

    /// Calls the callback once and releases the entry. `canceled` is `force_cancel` or "the queue is no longer
    /// active", read now. Call with no lock held.
    pub fn run(self, force_cancel: bool) {
        sched::guest_attach();
        let canceled = force_cancel || self.q.ctx[self.kind as usize].status.load(SeqCst) != ACTIVE;
        // SAFETY: the callback and context the submitter gave for exactly this call; no engine lock is held.
        unsafe { (self.cb)(self.context.0, canceled) };
        if let Some(reg) = &self.waiter {
            sched::waiter_rearm(reg);
        }
    }
}

impl Drop for Entry {
    /// Never run with a lock held: this may make a termination due and wake its dispatcher.
    fn drop(&mut self) {
        self.q.release(self.kind);
    }
}

/// One `XTaskQueueTerminate` call.
struct TermState {
    q: Arc<Queue>,
    context: Opaque,
    callback: Option<XTaskQueueTerminatedCallback>,
    done: Mutex<bool>,
    cv: Condvar,
}

/// A termination waiting on one port context: signalled when nothing of that context is unfinished.
struct Term {
    state: Arc<TermState>,
    kind: XTaskQueuePort,
}

impl Term {
    /// The context of `kind` is idle. Work: go on to the completion context. Completion: the queue has terminated.
    fn signal(self) {
        let q = &self.state.q;
        q.ctx[self.kind as usize].status.store(TERMINATED, SeqCst);
        match self.kind {
            XTaskQueuePort::Work => q.port_terminate(XTaskQueuePort::Completion, self.state.clone()),
            XTaskQueuePort::Completion => {
                if let Some(callback) = self.state.callback {
                    // SAFETY: the guest's termination callback with the context it gave for it, called once.
                    unsafe { callback(self.state.context.0) };
                }
                *lock(&self.state.done) = true;
                self.state.cv.notify_all();
            }
        }
    }
}

struct PortSt {
    ready: VecDeque<Entry>,
    /// Serialized mode: a thread has the port's turn (a pool thread draining it, or one `XTaskQueueDispatch`).
    serial_busy: bool,
    /// Terminations that are due: their context was idle when they were put here.
    terms: Vec<Term>,
}

/// One port: a ready list and how it is dispatched. `sig` first, so a handle check reads nothing else.
#[repr(C)]
pub(super) struct PortCore {
    sig: AtomicU32,
    pub mode: XTaskQueueDispatchMode,
    st: Mutex<PortSt>,
    cv: Condvar,
    /// Queues that use this port (their monitors hear every item queued on it).
    attached: Mutex<Vec<(Weak<Queue>, XTaskQueuePort)>>,
    /// Monitors registered on those queues: zero skips the monitor walk.
    monitors: AtomicU32,
}

impl PortCore {
    fn new(mode: XTaskQueueDispatchMode) -> Arc<Self> {
        let st = PortSt { ready: VecDeque::new(), serial_busy: false, terms: Vec::new() };
        let (sig, attached, monitors) = (AtomicU32::new(PORT_SIG), Mutex::new(Vec::new()), AtomicU32::new(0));
        Arc::new(Self { sig, mode, st: Mutex::new(st), cv: Condvar::new(), attached, monitors })
    }

    /// Queues `entry` and lets the port's dispatcher know.
    pub fn append(self: &Arc<Self>, entry: Entry) {
        lock(&self.st).ready.push_back(entry);
        self.item_queued();
    }

    fn schedule(self: &Arc<Self>, term: Term) {
        lock(&self.st).terms.push(term);
        self.item_queued();
    }

    /// Something was queued (an item or a termination): wake the dispatcher the mode names, then the monitors.
    fn item_queued(self: &Arc<Self>) {
        self.cv.notify_all();
        if matches!(self.mode, XTaskQueueDispatchMode::ThreadPool | XTaskQueueDispatchMode::SerializedThreadPool) {
            sched::pool_submit(self.clone());
        }
        if self.monitors.load(SeqCst) != 0 {
            // References are taken under the lock and dropped after it: a last release locks `attached` again.
            let queues: Vec<_> = lock(&self.attached).iter().filter_map(|(q, kind)| q.upgrade().map(|q| (q, *kind))).collect();
            for (q, kind) in &queues {
                q.notify_monitors(*kind);
            }
        }
        if self.mode == XTaskQueueDispatchMode::Immediate {
            self.drain_one();
        }
    }

    /// Runs at most one queued callback, then the terminations that are due on the port. Returns whether a
    /// callback ran. On a serialized port the caller has the turn.
    pub fn drain_one(self: &Arc<Self>) -> bool {
        let entry = lock(&self.st).ready.pop_front();
        let popped = entry.is_some();
        if let Some(entry) = entry {
            entry.run(false);
        }
        // After the entry was released: it may have been the last thing a termination waited for. Checked again
        // after every round: a signal may make the next termination due on this same port.
        loop {
            let terms = std::mem::take(&mut lock(&self.st).terms);
            if terms.is_empty() {
                break;
            }
            sched::guest_attach();
            for term in terms {
                term.signal();
            }
        }
        self.cv.notify_all();
        popped
    }

    /// Serialized mode: takes the port's turn, unless another thread has it.
    fn take_turn(&self) -> bool {
        !std::mem::replace(&mut lock(&self.st).serial_busy, true)
    }

    /// A pool thread's turn on this port.
    pub fn pool_run(self: &Arc<Self>) {
        if self.mode != XTaskQueueDispatchMode::SerializedThreadPool {
            self.drain_one();
            return;
        }
        if !self.take_turn() {
            return; // the owner of the turn drains what we were woken for, or hands it back to the pool
        }
        loop {
            if self.drain_one() {
                continue;
            }
            // Give the turn up only under the lock, and only when nothing is left to run.
            let mut st = lock(&self.st);
            if st.ready.is_empty() && st.terms.is_empty() {
                st.serial_busy = false;
                break;
            }
        }
        self.cv.notify_all(); // a dispatcher may be waiting for the turn
    }

    /// `XTaskQueueDispatch`'s turn on this port: at most one callback. On a serialized port it runs under the same
    /// turn as the pool threads, so two callbacks of the port never run at once; `false` when another thread has it.
    fn dispatch_one(self: &Arc<Self>) -> bool {
        if self.mode != XTaskQueueDispatchMode::SerializedThreadPool {
            return self.drain_one();
        }
        if !self.take_turn() {
            return false;
        }
        let ran = self.drain_one();
        self.end_turn();
        ran
    }

    /// Serialized mode: gives up a turn that ran at most one callback.
    fn end_turn(self: &Arc<Self>) {
        let more = {
            let mut st = lock(&self.st);
            st.serial_busy = false;
            !st.ready.is_empty() || !st.terms.is_empty()
        };
        if more {
            // The pool threads woken for these found the turn taken and left: wake one again.
            sched::pool_submit(self.clone());
        }
        self.cv.notify_all();
    }

    /// Calls `entry` here and now, canceled, without queueing it (engine shutdown cancels delayed items this way).
    /// On a serialized port it waits for the port's turn first, so it never runs beside another callback of the port.
    pub fn run_canceled(self: &Arc<Self>, entry: Entry) {
        let serialized = self.mode == XTaskQueueDispatchMode::SerializedThreadPool;
        if serialized {
            let mut st = lock(&self.st);
            while st.serial_busy {
                st = wait(&self.cv, st);
            }
            st.serial_busy = true;
        }
        entry.run(true);
        if serialized {
            self.end_turn();
        }
    }
}

impl Drop for PortCore {
    fn drop(&mut self) {
        self.sig.store(0, SeqCst);
    }
}

struct CtxSt {
    /// Unfinished things of this context: submits and waiter claims in progress, and entries not yet dropped.
    busy: u32,
    /// Terminations waiting for `busy == 0`.
    terms: Vec<Term>,
}

/// One queue's use of one port.
struct PortCtx {
    port: Arc<PortCore>,
    status: AtomicU8,
    /// Reasons to hold a termination back (async calls in flight); only the work context is suspended.
    suspends: AtomicU32,
    parked: Mutex<Vec<Term>>,
    st: Mutex<CtxSt>,
}

impl PortCtx {
    /// Makes `term` due on the port once nothing of this context is unfinished: now, or at the release that ends
    /// the last of it.
    fn when_idle(&self, term: Term) {
        let mut st = lock(&self.st);
        if st.busy != 0 {
            st.terms.push(term);
            return;
        }
        drop(st);
        self.port.schedule(term);
    }
}

struct Monitors {
    list: Vec<(u64, Opaque, XTaskQueueMonitorCallback)>,
    /// Threads inside monitor callbacks of this queue.
    busy: u32,
}

/// A task queue. `sig` first, so a handle check reads nothing else.
#[repr(C)]
pub(super) struct Queue {
    sig: AtomicU32,
    ctx: [PortCtx; 2],
    monitors: Mutex<Monitors>,
    monitors_cv: Condvar,
    tokens: AtomicU64,
}

impl Queue {
    /// A queue with two ports of its own.
    pub fn new(work: XTaskQueueDispatchMode, completion: XTaskQueueDispatchMode) -> Arc<Self> {
        Self::with_ports(PortCore::new(work), PortCore::new(completion))
    }

    /// A queue over existing ports (a composite).
    pub fn with_ports(work: Arc<PortCore>, completion: Arc<PortCore>) -> Arc<Self> {
        let ctx = |port| PortCtx {
            port,
            status: AtomicU8::new(ACTIVE),
            suspends: AtomicU32::new(0),
            parked: Mutex::new(Vec::new()),
            st: Mutex::new(CtxSt { busy: 0, terms: Vec::new() }),
        };
        let q = Arc::new(Self {
            sig: AtomicU32::new(QUEUE_SIG),
            ctx: [ctx(work), ctx(completion)],
            monitors: Mutex::new(Monitors { list: Vec::new(), busy: 0 }),
            monitors_cv: Condvar::new(),
            tokens: AtomicU64::new(0),
        });
        LIVE.fetch_add(1, SeqCst);
        for kind in [XTaskQueuePort::Work, XTaskQueuePort::Completion] {
            lock(&q.ctx[kind as usize].port.attached).push((Arc::downgrade(&q), kind));
        }
        q
    }

    pub fn port(&self, kind: XTaskQueuePort) -> &Arc<PortCore> {
        &self.ctx[kind as usize].port
    }

    /// The handle value of this queue (no reference is taken).
    pub fn as_handle(self: &Arc<Self>) -> XTaskQueueHandle {
        Arc::as_ptr(self).cast_mut().cast()
    }

    pub fn next_token(&self) -> u64 {
        self.tokens.fetch_add(1, SeqCst) + 1
    }

    /// Whether new items are refused (`Terminating` or later).
    pub fn closed(&self, kind: XTaskQueuePort) -> bool {
        self.ctx[kind as usize].status.load(SeqCst) > CANCELED
    }

    /// Counts one more unfinished thing on a port context. A termination of that context is not signalled before
    /// the matching [`Queue::release`]. Take it before the check that decides whether something will be queued.
    pub fn hold(&self, kind: XTaskQueuePort) {
        lock(&self.ctx[kind as usize].st).busy += 1;
    }

    /// Balances one [`Queue::hold`]; the last one makes the waiting terminations due. Call with no lock held.
    pub fn release(&self, kind: XTaskQueuePort) {
        let ctx = &self.ctx[kind as usize];
        let due = {
            let mut st = lock(&ctx.st);
            st.busy = st.busy.saturating_sub(1);
            if st.busy == 0 { std::mem::take(&mut st.terms) } else { Vec::new() }
        };
        for term in due {
            ctx.port.schedule(term);
        }
    }

    /// Queues `cb(context, canceled)` on a port, now or after `delay_ms`.
    pub fn submit(self: &Arc<Self>, kind: XTaskQueuePort, delay_ms: u32, context: *mut c_void, cb: XTaskQueueCallback) -> HRESULT {
        // Held across the open check: a termination that closes the context meanwhile waits for this submit, so
        // the item is queued (and runs, canceled) before the termination is signalled, never after.
        self.hold(kind);
        let result = if self.closed(kind) {
            E_ABORT
        } else {
            let entry = Entry::new(self, kind, cb, Opaque(context), None);
            if delay_ms == 0 {
                self.port(kind).append(entry);
            } else {
                sched::timer_add(delay_ms, entry);
            }
            // Raced with a termination: what was just added must run (canceled) rather than wait for its delay.
            if self.ctx[kind as usize].status.load(SeqCst) != ACTIVE {
                self.cancel_pending(kind);
            }
            S_OK
        };
        self.release(kind);
        result
    }

    /// Moves this queue's delayed items and waiters of one port to its ready list, to run once, canceled.
    fn cancel_pending(self: &Arc<Self>, kind: XTaskQueuePort) {
        let entries = sched::timer_take(self, kind).into_iter().chain(sched::waiters_cancel(self, kind));
        for entry in entries {
            self.port(kind).append(entry);
        }
    }

    /// `XTaskQueueDispatch`: runs one callback of the port, waiting up to `timeout_ms` (`u32::MAX`: for ever) for
    /// one to arrive (and, on a serialized port, for the port's turn).
    pub fn dispatch(self: &Arc<Self>, kind: XTaskQueuePort, timeout_ms: u32) -> bool {
        let (ctx, port) = (&self.ctx[kind as usize], self.port(kind));
        let serialized = port.mode == XTaskQueueDispatchMode::SerializedThreadPool;
        let deadline = (timeout_ms != u32::MAX).then(|| Instant::now() + Duration::from_millis(u64::from(timeout_ms)));
        loop {
            if port.dispatch_one() {
                return true;
            }
            let mut st = lock(&port.st);
            loop {
                let idle = st.ready.is_empty() && st.terms.is_empty();
                if !idle && !(serialized && st.serial_busy) {
                    break;
                }
                if idle && ctx.status.load(SeqCst) == TERMINATED {
                    return false;
                }
                let Some(deadline) = deadline else {
                    st = wait(&port.cv, st);
                    continue;
                };
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return false;
                }
                st = port.cv.wait_timeout(st, left).unwrap_or_else(PoisonError::into_inner).0;
            }
        }
    }

    /// Holds a termination of this queue back until [`Queue::resume_termination`] (one async call in flight).
    pub fn suspend_termination(&self) -> HRESULT {
        self.ctx[XTaskQueuePort::Work as usize].suspends.fetch_add(1, SeqCst);
        if self.closed(XTaskQueuePort::Work) {
            self.resume_termination(XTaskQueuePort::Work);
            return E_ABORT;
        }
        S_OK
    }

    /// Balances one suspend; the last one lets the parked terminations go on.
    pub fn resume_termination(&self, kind: XTaskQueuePort) {
        let ctx = &self.ctx[kind as usize];
        // Never below zero: an unbalanced resume is ignored.
        let mut n = ctx.suspends.load(SeqCst);
        while n != 0 {
            match ctx.suspends.compare_exchange_weak(n, n - 1, SeqCst, SeqCst) {
                Ok(_) => break,
                Err(now) => n = now,
            }
        }
        if n == 1 {
            let parked = std::mem::take(&mut *lock(&ctx.parked));
            for term in parked {
                ctx.when_idle(term);
            }
        }
    }

    /// Closes one port context to new items, queues what was pending on it, and signals `state` when nothing of
    /// the context is unfinished and no async call holds the termination back.
    fn port_terminate(self: &Arc<Self>, kind: XTaskQueuePort, state: Arc<TermState>) {
        let ctx = &self.ctx[kind as usize];
        ctx.status.store(TERMINATING, SeqCst);
        self.cancel_pending(kind);
        let term = Term { state, kind };
        // Our own suspend keeps a racing resume from missing the term between the test and the park.
        if ctx.suspends.fetch_add(1, SeqCst) == 0 {
            ctx.when_idle(term);
        } else {
            lock(&ctx.parked).push(term);
        }
        self.resume_termination(kind);
    }

    fn begin_terminate(self: &Arc<Self>, context: *mut c_void, callback: Option<XTaskQueueTerminatedCallback>) -> Arc<TermState> {
        let state = Arc::new(TermState { q: self.clone(), context: Opaque(context), callback, done: Mutex::new(false), cv: Condvar::new() });
        for ctx in &self.ctx {
            let _ = ctx.status.compare_exchange(ACTIVE, CANCELED, SeqCst, SeqCst);
        }
        self.port_terminate(XTaskQueuePort::Work, state.clone());
        state
    }

    /// `XTaskQueueTerminate`. With `wait`, returns after the termination callback returned. Every callback of
    /// this queue returned before that, and none starts afterwards; callbacks of other queues on a shared port are
    /// not waited for.
    pub fn terminate(self: &Arc<Self>, wait_done: bool, context: *mut c_void, callback: Option<XTaskQueueTerminatedCallback>) {
        let state = self.begin_terminate(context, callback);
        if wait_done {
            let mut done = lock(&state.done);
            while !*done {
                done = wait(&state.cv, done);
            }
        }
    }

    /// Engine shutdown: terminates and waits, dispatching this queue's manual ports itself (nobody else will).
    pub fn terminate_pumping(self: &Arc<Self>) {
        if self.ctx.iter().all(|ctx| ctx.status.load(SeqCst) == TERMINATED) {
            return;
        }
        let state = self.begin_terminate(std::ptr::null_mut(), None);
        loop {
            for kind in [XTaskQueuePort::Work, XTaskQueuePort::Completion] {
                while self.port(kind).mode == XTaskQueueDispatchMode::Manual && self.port(kind).drain_one() {}
            }
            let done = lock(&state.done);
            if *done || *state.cv.wait_timeout(done, Duration::from_millis(1)).unwrap_or_else(PoisonError::into_inner).0 {
                break;
            }
        }
    }

    pub fn register_monitor(&self, context: *mut c_void, callback: XTaskQueueMonitorCallback) -> u64 {
        let token = self.next_token();
        lock(&self.monitors).list.push((token, Opaque(context), callback));
        for ctx in &self.ctx {
            ctx.port.monitors.fetch_add(1, SeqCst);
        }
        token
    }

    /// Removes a monitor and blocks while monitor callbacks of this queue are still running.
    pub fn unregister_monitor(&self, token: u64) {
        let mut monitors = lock(&self.monitors);
        let before = monitors.list.len();
        monitors.list.retain(|m| m.0 != token);
        if monitors.list.len() != before {
            for ctx in &self.ctx {
                ctx.port.monitors.fetch_sub(1, SeqCst);
            }
        }
        while monitors.busy != 0 {
            monitors = wait(&self.monitors_cv, monitors);
        }
    }

    fn notify_monitors(self: &Arc<Self>, kind: XTaskQueuePort) {
        let list = {
            let mut monitors = lock(&self.monitors);
            if monitors.list.is_empty() {
                return;
            }
            monitors.busy += 1;
            monitors.list.clone()
        };
        sched::guest_attach();
        for (_, context, callback) in list {
            // SAFETY: the guest's monitor callback with its context; the queue handle is live (we hold it).
            unsafe { callback(context.0, self.as_handle(), kind) };
        }
        lock(&self.monitors).busy -= 1;
        self.monitors_cv.notify_all();
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        self.sig.store(0, SeqCst);
        let me: *const Queue = self;
        sched::waiters_forget(me as usize);
        let monitors = self.monitors.get_mut().unwrap_or_else(PoisonError::into_inner).list.len() as u32;
        for ctx in &self.ctx {
            lock(&ctx.port.attached).retain(|(q, _)| !std::ptr::eq(q.as_ptr(), me));
            ctx.port.monitors.fetch_sub(monitors, SeqCst);
        }
        LIVE.fetch_sub(1, SeqCst);
    }
}

/// A new reference to the queue behind `handle`; `None` for null, misaligned or not a live queue.
///
/// # Safety
/// `handle` is null or points to readable memory (a handle this engine returned, open or not yet reused).
pub(super) unsafe fn queue_ref(handle: XTaskQueueHandle) -> Option<Arc<Queue>> {
    let p = handle.cast::<Queue>().cast_const();
    if p.is_null() || !p.is_aligned() {
        return None;
    }
    // SAFETY: readable per the contract; `sig` is the first field and atomic, so this races with nothing.
    if unsafe { (*p).sig.load(SeqCst) } != QUEUE_SIG {
        return None;
    }
    // SAFETY: a live queue made by `Arc::into_raw` (the signature is cleared when it is dropped); the caller's
    // open handle keeps it alive across these two calls.
    unsafe {
        Arc::increment_strong_count(p);
        Some(Arc::from_raw(p))
    }
}

/// Turns a reference into a handle the guest owns (released by [`queue_close`]).
pub(super) fn queue_handle(q: Arc<Queue>) -> XTaskQueueHandle {
    Arc::into_raw(q).cast_mut().cast()
}

/// Releases the reference a handle owns.
///
/// # Safety
/// As [`queue_ref`]; a live `handle` owns one reference, which this call consumes.
pub(super) unsafe fn queue_close(handle: XTaskQueueHandle) {
    // SAFETY: forwarded contract.
    if let Some(q) = unsafe { queue_ref(handle) } {
        // SAFETY: the handle's own reference, on top of the one `queue_ref` just took.
        unsafe { Arc::decrement_strong_count(Arc::as_ptr(&q)) };
    }
}

/// The port handle of one port of `q`: valid while `q` is.
pub(super) fn port_handle(q: &Queue, kind: XTaskQueuePort) -> XTaskQueuePortHandle {
    Arc::as_ptr(q.port(kind)).cast_mut().cast()
}

/// A new reference to the port behind `handle`.
///
/// # Safety
/// `handle` is null or points to readable memory (a port handle whose queue is still open).
pub(super) unsafe fn port_ref(handle: XTaskQueuePortHandle) -> Option<Arc<PortCore>> {
    let p = handle.cast::<PortCore>().cast_const();
    if p.is_null() || !p.is_aligned() {
        return None;
    }
    // SAFETY: readable per the contract; `sig` is the first field and atomic.
    if unsafe { (*p).sig.load(SeqCst) } != PORT_SIG {
        return None;
    }
    // SAFETY: a live port inside an `Arc` that its open queue holds.
    unsafe {
        Arc::increment_strong_count(p);
        Some(Arc::from_raw(p))
    }
}

/// Which queue is the process task queue.
enum Current {
    /// Nobody chose: the default queue, made on first use (thread pool on both ports).
    Default,
    /// `XTaskQueueSetCurrentProcessTaskQueue(nullptr)`: none.
    Cleared,
    Custom(Arc<Queue>),
}

struct Process {
    current: Current,
    default: Option<Arc<Queue>>,
}

static PROCESS: Mutex<Process> = Mutex::new(Process { current: Current::Default, default: None });

/// A reference to the process task queue, if there is one.
pub(super) fn process_queue() -> Option<Arc<Queue>> {
    let mut p = lock(&PROCESS);
    let p = &mut *p;
    match &p.current {
        Current::Cleared => None,
        Current::Custom(q) => Some(q.clone()),
        Current::Default => {
            let both = XTaskQueueDispatchMode::ThreadPool;
            Some(p.default.get_or_insert_with(|| Queue::new(both, both)).clone())
        }
    }
}

/// Replaces the process task queue; the previous choice is released.
pub(super) fn set_process_queue(q: Option<Arc<Queue>>) {
    let previous = std::mem::replace(&mut lock(&PROCESS).current, q.map_or(Current::Cleared, Current::Custom));
    drop(previous);
}

/// Engine shutdown: takes the engine's references (the chosen queue and the default one) and resets the choice.
pub(super) fn take_process_queues() -> Vec<Arc<Queue>> {
    let mut p = lock(&PROCESS);
    let current = match std::mem::replace(&mut p.current, Current::Default) {
        Current::Custom(q) => Some(q),
        _ => None,
    };
    current.into_iter().chain(p.default.take()).collect()
}

/// Maps a handle check to the HRESULT the exports return for it.
pub(super) fn bad_handle<T>(q: Option<T>) -> Result<T, HRESULT> {
    q.ok_or(E_HANDLE)
}

/// Maps an ABI enum check to the HRESULT the exports return for it.
pub(super) fn bad_arg<T>(v: Option<T>) -> Result<T, HRESULT> {
    v.ok_or(E_INVALIDARG)
}
