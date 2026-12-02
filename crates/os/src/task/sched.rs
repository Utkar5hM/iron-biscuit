//! The engine threads (spec 17 Q2, Q6): the pool that runs thread-pool ports, the timer that makes delayed items
//! due, and the waiter that turns signalled wait handles into queued callbacks. All start on first use and are
//! stopped and joined by [`shutdown`].
//!
//! Every engine thread runs the loader's thread attach before each guest callback it runs ([`guest_attach`]; the
//! timer and the waiter run callbacks themselves when the target port is immediate) and the detach when it exits
//! (T2). The attach is repeated because the loader keeps it idempotent per thread and image: a thread that started
//! before an image was loaded attaches that image at its next callback.
//!
//! Lock order: each of `POOL`, `TIMER` and `WAITERS` is taken with no port mutex held, and none is held while an
//! entry is appended to a port or dropped, a callback runs or a queue reference is dropped.

use super::queue::{Entry, Opaque, PortCore, Queue, lock, take_process_queues, wait};
use super::{E_ABORT, E_FAIL, E_OUTOFMEMORY, HRESULT, XTaskQueueCallback, XTaskQueuePort};
use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::thread::{JoinHandle, ThreadId};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_ABANDONED_0, WAIT_FAILED, WAIT_OBJECT_0};
use windows_sys::Win32::System::Threading::{CreateEventW, INFINITE, SetEvent, WaitForMultipleObjects, WaitForSingleObject};

thread_local! {
    static ENGINE_THREAD: Cell<bool> = const { Cell::new(false) };
    /// This engine thread ran the loader's thread attach: it owes the detach when it ends.
    static ATTACHED: Cell<bool> = const { Cell::new(false) };
}

/// An engine thread's standing with the loader: attached before every callback, detached when the thread ends.
struct Guest;

impl Guest {
    fn enter() -> Self {
        ENGINE_THREAD.set(true);
        Self
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        if ATTACHED.get()
            && let Some(process) = biscuit_loader::installed()
        {
            process.thread_detach();
        }
    }
}

/// Before a guest callback runs on this thread. On an engine thread: the loader's thread attach, every time (no
/// one-time flag: the loader skips the images this thread already attached, and an image loaded since the last
/// callback is attached now). Guest threads were attached by whoever started them.
pub(super) fn guest_attach() {
    if ENGINE_THREAD.get()
        && let Some(process) = biscuit_loader::installed()
    {
        process.thread_attach();
        ATTACHED.set(true);
    }
}

fn spawn(name: &str, f: fn()) -> Option<JoinHandle<()>> {
    std::thread::Builder::new().name(name.into()).spawn(f).map_err(|e| eprintln!("biscuit-task: cannot start {name}: {e}")).ok()
}

// ---- Pool ------------------------------------------------------------------------------------------------------

struct Pool {
    /// One token per wake-up owed to a port.
    tokens: VecDeque<Arc<PortCore>>,
    threads: Vec<JoinHandle<()>>,
    stop: bool,
}

static POOL: Mutex<Pool> = Mutex::new(Pool { tokens: VecDeque::new(), threads: Vec::new(), stop: false });
static POOL_CV: Condvar = Condvar::new();

/// Asks a pool thread to take one turn on `port`.
pub(super) fn pool_submit(port: Arc<PortCore>) {
    let mut pool = lock(&POOL);
    if pool.stop {
        drop(pool);
        return; // shutting down: nothing runs any more (the token is dropped with no lock held)
    }
    pool.tokens.push_back(port);
    if pool.threads.is_empty() {
        let n = std::thread::available_parallelism().map_or(4, usize::from).clamp(2, 8);
        pool.threads.extend((0..n).filter_map(|i| spawn(&format!("biscuit-task-{i}"), pool_worker)));
    }
    drop(pool);
    POOL_CV.notify_one();
}

fn pool_worker() {
    let _guest = Guest::enter();
    loop {
        let port = {
            let mut pool = lock(&POOL);
            loop {
                if pool.stop {
                    return;
                }
                if let Some(port) = pool.tokens.pop_front() {
                    break port;
                }
                pool = wait(&POOL_CV, pool);
            }
        };
        port.pool_run();
    }
}

// ---- Timer -----------------------------------------------------------------------------------------------------

struct Timer {
    /// Delayed entries by due time, then by submission order.
    due: BTreeMap<(Instant, u64), Entry>,
    seq: u64,
    thread: Option<JoinHandle<()>>,
    stop: bool,
}

static TIMER: Mutex<Timer> = Mutex::new(Timer { due: BTreeMap::new(), seq: 0, thread: None, stop: false });
static TIMER_CV: Condvar = Condvar::new();

/// Queues `entry` on its port no earlier than `delay_ms` from now.
pub(super) fn timer_add(delay_ms: u32, entry: Entry) {
    let mut timer = lock(&TIMER);
    timer.seq += 1;
    let key = (Instant::now() + Duration::from_millis(u64::from(delay_ms)), timer.seq);
    timer.due.insert(key, entry);
    if timer.thread.is_none() && !timer.stop {
        timer.thread = spawn("biscuit-task-timer", timer_thread);
    }
    drop(timer);
    TIMER_CV.notify_one();
}

/// Removes the delayed entries of one port context, in due order (a termination runs them now, canceled).
pub(super) fn timer_take(q: &Arc<Queue>, kind: XTaskQueuePort) -> Vec<Entry> {
    let mut timer = lock(&TIMER);
    let keys: Vec<_> = timer.due.iter().filter(|(_, e)| e.is_for(q, kind)).map(|(k, _)| *k).collect();
    keys.into_iter().filter_map(|k| timer.due.remove(&k)).collect()
}

/// Queues each delayed entry on its port when it is due. Stopping ([`shutdown`]): every entry delayed at that
/// moment is called here, now, canceled, so no delayed callback outlives the engine. Entries added after that
/// moment are left for [`shutdown`] to drop (a callback that re-arms itself must not keep the engine alive).
fn timer_thread() {
    let _guest = Guest::enter();
    let mut timer = lock(&TIMER);
    let mut last = None;
    loop {
        if timer.stop {
            let last = *last.get_or_insert(timer.seq);
            let Some(key) = timer.due.keys().find(|k| k.1 <= last).copied() else { return };
            let Some(entry) = timer.due.remove(&key) else { continue };
            drop(timer);
            let port = entry.port();
            port.run_canceled(entry);
            timer = lock(&TIMER);
            continue;
        }
        let Some(key) = timer.due.keys().next().copied() else {
            timer = wait(&TIMER_CV, timer);
            continue;
        };
        let left = key.0.saturating_duration_since(Instant::now());
        if !left.is_zero() {
            timer = TIMER_CV.wait_timeout(timer, left).unwrap_or_else(PoisonError::into_inner).0;
            continue;
        }
        let Some(entry) = timer.due.remove(&key) else { continue };
        drop(timer);
        let port = entry.port();
        port.append(entry); // an immediate port runs the callback right here
        timer = lock(&TIMER);
    }
}

// ---- Waiters ---------------------------------------------------------------------------------------------------

/// `MAXIMUM_WAIT_OBJECTS` (64) minus the engine's own wake event.
const MAX_WAITERS: usize = 63;

/// One `XTaskQueueRegisterWaiter` registration. It does not keep its queue alive; a queued entry for it does.
pub(super) struct WaitReg {
    token: u64,
    queue: Weak<Queue>,
    /// The queue's address: its identity for unregister, cancel and forget.
    qid: usize,
    kind: XTaskQueuePort,
    handle: Opaque,
    cb: XTaskQueueCallback,
    context: Opaque,
    /// The waiter thread waits on the handle. Cleared when it fires, set again after the callback returned.
    armed: AtomicBool,
    /// An entry for this registration is queued or running.
    queued: AtomicBool,
    /// Unregistered, canceled by a termination, or its queue or handle is gone.
    removed: AtomicBool,
}

struct Waiters {
    regs: Vec<Arc<WaitReg>>,
    thread: Option<JoinHandle<()>>,
    thread_id: Option<ThreadId>,
    /// Auto-reset event that makes the waiter thread take a new snapshot.
    wake: Opaque,
    stop: bool,
    /// Bumped by every change of `regs` or of an `armed` flag; `seen` is the value of the thread's last snapshot.
    change: u64,
    seen: u64,
}

static WAITERS: Mutex<Waiters> =
    Mutex::new(Waiters { regs: Vec::new(), thread: None, thread_id: None, wake: Opaque(null_mut()), stop: false, change: 0, seen: 0 });
static WAITERS_CV: Condvar = Condvar::new();

fn changed(w: &mut Waiters) {
    w.change += 1;
    if !w.wake.0.is_null() {
        // SAFETY: our own event handle, open while it is stored.
        unsafe { SetEvent(w.wake.0) };
    }
}

/// Registers a wait handle: when it is signalled, `cb` is queued once on the port, and the wait is armed again
/// after `cb` returned.
pub(super) fn waiter_add(q: &Arc<Queue>, kind: XTaskQueuePort, handle: HANDLE, context: *mut c_void, cb: XTaskQueueCallback) -> Result<u64, HRESULT> {
    let mut w = lock(&WAITERS);
    if w.stop {
        return Err(E_FAIL);
    }
    if w.regs.len() >= MAX_WAITERS {
        return Err(E_OUTOFMEMORY);
    }
    if w.wake.0.is_null() {
        // SAFETY: an unnamed auto-reset event, closed by `shutdown`.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            return Err(E_FAIL);
        }
        w.wake = Opaque(event);
    }
    if w.thread.is_none() {
        let thread = spawn("biscuit-task-waiter", waiter_thread).ok_or(E_FAIL)?;
        w.thread_id = Some(thread.thread().id());
        w.thread = Some(thread);
    }
    // Checked under the lock a termination's cancel takes: either it sees this registration or we see it closed.
    if q.closed(kind) {
        return Err(E_ABORT);
    }
    let token = q.next_token();
    w.regs.push(Arc::new(WaitReg {
        token,
        queue: Arc::downgrade(q),
        qid: Arc::as_ptr(q) as usize,
        kind,
        handle: Opaque(handle),
        cb,
        context: Opaque(context),
        armed: AtomicBool::new(true),
        queued: AtomicBool::new(false),
        removed: AtomicBool::new(false),
    }));
    changed(&mut w);
    Ok(token)
}

/// Unregisters a waiter. Returns once the waiter thread no longer waits on the handle, so the caller may close it.
/// An entry already queued for it still runs.
pub(super) fn waiter_remove(q: &Queue, token: u64) {
    let qid = std::ptr::from_ref(q) as usize;
    let mut w = lock(&WAITERS);
    let Some(i) = w.regs.iter().position(|r| r.qid == qid && r.token == token) else { return };
    w.regs.swap_remove(i).removed.store(true, SeqCst);
    changed(&mut w);
    let target = w.change;
    if w.thread_id == Some(std::thread::current().id()) {
        return; // called from a callback on the waiter thread itself: its next snapshot is the acknowledgement
    }
    while w.thread.is_some() && !w.stop && w.seen < target {
        w = wait(&WAITERS_CV, w);
    }
}

/// A termination: drops the waiters of one port context and returns an entry for each that has none queued, to
/// run once, canceled.
pub(super) fn waiters_cancel(q: &Arc<Queue>, kind: XTaskQueuePort) -> Vec<Entry> {
    let qid = Arc::as_ptr(q) as usize;
    let mut w = lock(&WAITERS);
    let (mut out, before) = (Vec::new(), w.regs.len());
    w.regs.retain(|r| {
        if r.qid != qid || r.kind != kind {
            return true;
        }
        r.removed.store(true, SeqCst);
        if !r.queued.swap(true, SeqCst) {
            out.push(Entry::new(q, kind, r.cb, r.context, None));
        }
        false
    });
    if w.regs.len() != before {
        changed(&mut w);
    }
    out
}

/// The queue at address `qid` is gone: drop its waiters without calling them.
pub(super) fn waiters_forget(qid: usize) {
    let mut w = lock(&WAITERS);
    let before = w.regs.len();
    w.regs.retain(|r| {
        if r.qid == qid {
            r.removed.store(true, SeqCst);
        }
        r.qid != qid
    });
    if w.regs.len() != before {
        changed(&mut w);
    }
}

/// The callback of a fired waiter returned: wait on its handle again unless it was removed meanwhile.
pub(super) fn waiter_rearm(reg: &WaitReg) {
    reg.queued.store(false, SeqCst);
    if !reg.removed.load(SeqCst) {
        reg.armed.store(true, SeqCst);
        changed(&mut lock(&WAITERS));
    }
}

fn waiter_retire(reg: &Arc<WaitReg>, why: &str) {
    reg.removed.store(true, SeqCst);
    lock(&WAITERS).regs.retain(|r| !Arc::ptr_eq(r, reg));
    eprintln!("biscuit-task: waiter {} dropped: {why}", reg.token);
}

fn waiter_thread() {
    let _guest = Guest::enter();
    loop {
        let (wake, regs) = {
            let mut w = lock(&WAITERS);
            if w.stop {
                return;
            }
            w.seen = w.change;
            WAITERS_CV.notify_all();
            (w.wake, w.regs.iter().filter(|r| r.armed.load(SeqCst)).cloned().collect::<Vec<_>>())
        };
        let handles: Vec<HANDLE> = std::iter::once(wake.0).chain(regs.iter().map(|r| r.handle.0)).collect();
        // SAFETY: `handles` holds our wake event and at most 63 guest handles, alive for the call: an unregister
        // returns only after this thread took a snapshot without its handle.
        let r = unsafe { WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 0, INFINITE) };
        if r == WAIT_FAILED {
            // A registered handle was closed under us: find it and drop its registration, loudly.
            // SAFETY: a zero-timeout probe of one handle value; an invalid handle only fails the call.
            let dead: Vec<_> = regs.iter().filter(|reg| unsafe { WaitForSingleObject(reg.handle.0, 0) } == WAIT_FAILED).collect();
            dead.iter().for_each(|reg| waiter_retire(reg, "its wait handle is not valid"));
            if dead.is_empty() {
                std::thread::sleep(Duration::from_millis(10));
            }
            continue;
        }
        let n = handles.len() as u32;
        let fired = if r.wrapping_sub(WAIT_OBJECT_0) < n { r - WAIT_OBJECT_0 } else { r.wrapping_sub(WAIT_ABANDONED_0) };
        let Some(reg) = (fired as usize).checked_sub(1).and_then(|i| regs.get(i)) else { continue };
        reg.armed.store(false, SeqCst);
        if reg.removed.load(SeqCst) {
            continue;
        }
        let Some(q) = reg.queue.upgrade() else {
            waiter_retire(reg, "its queue is gone");
            continue;
        };
        // Held across the checks: a termination that cancels this waiter meanwhile waits for the entry queued
        // here (it runs canceled) instead of being signalled before it.
        q.hold(reg.kind);
        if !reg.removed.load(SeqCst) && !reg.queued.swap(true, SeqCst) {
            let port = q.port(reg.kind).clone();
            port.append(Entry::new(&q, reg.kind, reg.cb, reg.context, Some(reg.clone()))); // immediate: runs here
        }
        q.release(reg.kind);
    }
}

// ---- Shutdown --------------------------------------------------------------------------------------------------

/// Q6: terminates the process task queue (and the default one) and waits, then stops and joins every engine
/// thread. The timer goes first: it calls every item still delayed, on any queue, once, canceled, while the pool can
/// still run what those calls queue. Items still ready on other queues stay queued and keep those queues alive: the
/// leak count shows them.
pub(super) fn shutdown() {
    if ENGINE_THREAD.get() {
        eprintln!("biscuit-task: shutdown called from a task callback; ignored");
        return;
    }
    for q in take_process_queues() {
        q.terminate_pumping();
    }
    // Every `stop` stays set until all three kinds of thread are joined: whatever a late callback does meanwhile
    // (a submit, a delayed submit, a waiter) starts no engine thread again.
    let thread = {
        let mut timer = lock(&TIMER);
        timer.stop = true;
        timer.thread.take()
    };
    TIMER_CV.notify_all();
    thread.into_iter().for_each(|t| drop(t.join()));

    let threads = {
        let mut pool = lock(&POOL);
        pool.stop = true;
        std::mem::take(&mut pool.threads)
    };
    POOL_CV.notify_all();
    threads.into_iter().for_each(|t| drop(t.join()));

    let thread = {
        let mut w = lock(&WAITERS);
        w.stop = true;
        changed(&mut w);
        w.thread.take()
    };
    WAITERS_CV.notify_all();
    thread.into_iter().for_each(|t| drop(t.join()));

    // Delayed items added after the timer thread took its last look (or with no timer thread at all): nothing may
    // call them later, so they go uncalled, before the pool may start again. A restart finds none of this run.
    let stale = {
        let mut timer = lock(&TIMER);
        timer.stop = false;
        std::mem::take(&mut timer.due)
    };
    if !stale.is_empty() {
        eprintln!("biscuit-task: {} delayed items dropped at shutdown without being called", stale.len());
    }
    drop(stale);
    let tokens = {
        let mut pool = lock(&POOL);
        pool.stop = false;
        std::mem::take(&mut pool.tokens)
    };
    drop(tokens);
    let mut w = lock(&WAITERS);
    (w.stop, w.thread_id) = (false, None);
    let wake = std::mem::replace(&mut w.wake, Opaque(null_mut()));
    if !wake.0.is_null() {
        // SAFETY: our event; the only thread that waited on it has been joined.
        unsafe { CloseHandle(wake.0) };
    }
}
