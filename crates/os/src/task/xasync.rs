//! Async blocks and providers (spec 17 Q4, Q5).
//!
//! A call lives in an `AsyncState` of ours, found through a registry keyed by block address. The engine never
//! follows a pointer it stored in guest memory: the caller's `XAsyncBlock` only carries two words of ours (the
//! status and a tag), so a stale, zeroed or reused block cannot lead the engine anywhere.
//!
//! Two blocks per call. The provider never sees the caller's block: `XAsyncProviderData::async` points to a copy
//! inside the state, whose `queue` is the queue the call really runs on (the process queue when the caller gave
//! none). Both addresses are registered, and every entry point takes either.
//!
//! Lifetime of a call:
//! 1. `begin` registers the state, holds its queue's termination back, and calls the provider with `Begin`.
//! 2. `schedule` queues `DoWork` on the work port, at most one at a time. A `DoWork` that has not started when
//!    the call is canceled (`cancel`, or its queue terminating) does not run: the call completes with `E_ABORT`.
//! 3. `complete` sets the status once. With no payload, or on failure, the call is over (no longer `valid`) and
//!    the block keeps the final status; with a payload it stays until `get_result` fetched it, once: the fetch
//!    is claimed under the state lock before the provider is entered, so `GetResult` never runs twice.
//! 4. The completion callback is queued on the completion port. After it returned (or at once when there is none)
//!    status waiters wake and the queue may terminate.
//!
//! Registry keys. An over call drops its provider-copy key at once. With a completion callback its caller-block
//! key stays, pointing at the over state, until the callback returned (`finish`): a waiting `get_status` must find
//! the call to wait for it. Every other entry point sees valid states only, and `begin` replaces an over state,
//! so the callback may reuse its block.
//! 5. `Cleanup` reaches the provider exactly once: right after the `DoWork` that completed the call, else when
//!    the last reference to the state goes.

use super::queue::{Opaque, Queue, lock, process_queue, queue_ref, wait};
use super::{
    E_ABORT, E_HANDLE, E_ILLEGAL_METHOD_CALL, E_INVALIDARG, E_NO_TASK_QUEUE, E_NOT_SUFFICIENT_BUFFER, E_NOT_SUPPORTED, E_PENDING,
    E_POINTER, E_UNEXPECTED, HRESULT, S_OK, XAsyncBlock, XAsyncCompletionRoutine, XAsyncOp, XAsyncProvider, XAsyncProviderData,
    XAsyncWork, XTaskQueuePort, failed,
};
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::ThreadId;

/// Block tag: a call is attached to this block.
const TAG_LIVE: u32 = 0x4153_4942;
/// Block tag: the result of the call on this block was fetched.
const TAG_TAKEN: u32 = 0x5253_4942;

// Where `Cleanup` is owed (an `AsyncState::cleanup` value).
const AT_DROP: u8 = 0;
const AFTER_WORK: u8 = 1;
const IN_CANCEL: u8 = 2;
const CLEANED: u8 = 3;

static LIVE: AtomicUsize = AtomicUsize::new(0);
/// Live calls by block address (the caller's block and the provider's copy).
static CALLS: Mutex<Option<HashMap<usize, Arc<AsyncState>>>> = Mutex::new(None);

/// Live async calls (states not yet released).
pub(super) fn live() -> usize {
    LIVE.load(SeqCst)
}

struct Core {
    status: HRESULT,
    /// Payload size given to `XAsyncComplete`.
    size: usize,
    /// The completion callback returned (or there is none): status waiters may go.
    done: bool,
    /// A `get_result` claimed the one fetch of this call.
    fetched: bool,
    /// The thread running the completion callback: a waiting status call from it must not wait for itself.
    runner: Option<ThreadId>,
}

struct AsyncState {
    provider: XAsyncProvider,
    context: Opaque,
    identity: usize,
    /// The caller's block: handed to the completion callback, and keeps the final status.
    user: Opaque,
    callback: Option<XAsyncCompletionRoutine>,
    /// The provider's block. Only its two engine words change after `begin`, and those are atomics.
    copy: UnsafeCell<XAsyncBlock>,
    queue: Arc<Queue>,
    core: Mutex<Core>,
    cv: Condvar,
    cleanup: AtomicU8,
    scheduled: AtomicBool,
    /// Cleared when the call left the registry: a `DoWork` still queued then does nothing.
    valid: AtomicBool,
    /// The provider was asked to cancel (`XAsyncCancel`, or the queue is terminating): no `DoWork` starts any more.
    canceled: AtomicBool,
}

// SAFETY: the raw pointers are guest values handed back to guest callbacks; `copy` is written only through the
// atomics of `words` after construction.
unsafe impl Send for AsyncState {}
// SAFETY: as above; all other state is behind the mutex or atomic.
unsafe impl Sync for AsyncState {}

impl AsyncState {
    fn copy_block(&self) -> *mut XAsyncBlock {
        self.copy.get()
    }

    fn user_block(&self) -> *mut XAsyncBlock {
        self.user.0.cast()
    }

    fn call(&self, op: XAsyncOp, buffer_size: usize, buffer: *mut c_void) -> HRESULT {
        let data = XAsyncProviderData { r#async: self.copy_block(), buffer_size, buffer, context: self.context.0 };
        // SAFETY: the provider the caller of `XAsyncBegin` gave for this call, with the documented arguments; no
        // engine lock is held.
        unsafe { (self.provider)(op, &data) }
    }

    fn status(&self) -> HRESULT {
        lock(&self.core).status
    }

    /// Writes status and tag to both blocks.
    ///
    /// # Safety
    /// The caller's block is still valid (the call has not finished from the caller's side).
    unsafe fn stamp(&self, status: HRESULT, tag: u32) {
        for block in [self.user_block(), self.copy_block()] {
            // SAFETY: the copy is ours; the caller's block is valid per the contract and was checked aligned.
            let (s, t) = unsafe { words(block) };
            s.store(status, SeqCst);
            t.store(tag, SeqCst);
        }
    }

    /// Ends the call for every entry point but a waiting `get_status`. Called under the core lock (`core`). The
    /// caller-block key stays while a completion callback is still to return; `finish` removes it then.
    fn detach(&self, core: &Core) {
        self.valid.store(false, SeqCst);
        let keep_user = self.callback.is_some() && !core.done;
        let mut keys = vec![self.copy_block() as usize];
        if !keep_user {
            keys.push(self.user.0 as usize);
        }
        self.unregister(&keys);
    }

    /// Removes the keys that still map to this state (a key the callback reused for a new call stays).
    fn unregister(&self, keys: &[usize]) {
        let removed: Vec<_> = {
            let mut calls = lock(&CALLS);
            let Some(calls) = calls.as_mut() else { return };
            let mine: Vec<_> = keys.iter().filter(|k| calls.get(k).is_some_and(|s| std::ptr::eq(&**s, self))).collect();
            mine.into_iter().filter_map(|k| calls.remove(k)).collect()
        };
        drop(removed); // never the last references: the caller holds one
    }

    /// The call is over for status waiters and for the queue's termination. Idempotent.
    fn finish(&self) {
        let (first, over) = {
            let mut core = lock(&self.core);
            (!std::mem::replace(&mut core.done, true), !self.valid.load(SeqCst))
        };
        if over {
            self.unregister(&[self.user.0 as usize]); // the key `detach` kept for status waiters
        }
        self.cv.notify_all();
        if first {
            self.queue.resume_termination(XTaskQueuePort::Work);
        }
    }

    /// Queues the completion callback, or finishes at once when there is none.
    fn signal_completion(self: &Arc<Self>) {
        if self.callback.is_none() {
            self.finish();
            return;
        }
        let context = Arc::into_raw(self.clone()).cast_mut().cast::<c_void>();
        if failed(self.queue.submit(XTaskQueuePort::Completion, 0, context, completion_entry)) {
            // Cannot happen while this call holds the termination back; if it does, the callback still runs once.
            eprintln!("biscuit-task: completion port refused a completion; running it inline");
            // SAFETY: the reference made just above, consumed by the entry as if the port had run it.
            unsafe { completion_entry(context, true) };
        }
    }
}

impl Drop for AsyncState {
    fn drop(&mut self) {
        if self.cleanup.swap(CLEANED, SeqCst) != CLEANED {
            self.call(XAsyncOp::Cleanup, 0, null_mut());
        }
        LIVE.fetch_sub(1, SeqCst);
    }
}

/// The engine's two words inside a block: status at `internal[0..4]`, tag at `internal[4..8]`.
///
/// # Safety
/// `block` is valid for reads and writes and 8-byte aligned, for as long as the references are used.
unsafe fn words<'a>(block: *mut XAsyncBlock) -> (&'a AtomicI32, &'a AtomicU32) {
    // SAFETY: `internal` is 32 bytes at offset 24 of an 8-aligned block: both words are in bounds and aligned.
    unsafe {
        let p = (&raw mut (*block).internal).cast::<u8>();
        (AtomicI32::from_ptr(p.cast()), AtomicU32::from_ptr(p.add(4).cast()))
    }
}

fn usable(block: *mut XAsyncBlock) -> bool {
    !block.is_null() && block.is_aligned()
}

/// The state registered for `block`, over or not.
fn find(block: *mut XAsyncBlock) -> Option<Arc<AsyncState>> {
    lock(&CALLS).as_ref()?.get(&(block as usize)).cloned()
}

/// The live call on `block`.
fn lookup(block: *mut XAsyncBlock) -> Option<Arc<AsyncState>> {
    find(block).filter(|s| s.valid.load(SeqCst))
}

/// The status of the call on `block` and its state while it is attached.
///
/// # Safety
/// `block` passed [`usable`] and is valid for reads.
unsafe fn status_of(block: *mut XAsyncBlock) -> (HRESULT, Option<Arc<AsyncState>>) {
    match lookup(block) {
        Some(state) => (state.status(), Some(state)),
        // SAFETY: forwarded contract.
        None => (unsafe { words(block) }.0.load(SeqCst), None),
    }
}

unsafe extern "system" fn completion_entry(context: *mut c_void, _canceled: bool) {
    // A canceled completion still runs: the caller's cleanup lives in its callback.
    // SAFETY: the reference `signal_completion` leaked for exactly this call.
    let state = unsafe { Arc::from_raw(context.cast_const().cast::<AsyncState>()) };
    if let Some(callback) = state.callback {
        lock(&state.core).runner = Some(std::thread::current().id());
        // SAFETY: the caller's completion routine with the caller's block, which it keeps valid until this returns.
        unsafe { callback(state.user_block()) };
    }
    state.finish();
}

unsafe extern "system" fn work_entry(context: *mut c_void, canceled: bool) {
    // SAFETY: the reference `schedule` leaked for exactly this call.
    let state = unsafe { Arc::from_raw(context.cast_const().cast::<AsyncState>()) };
    state.scheduled.store(false, SeqCst);
    if !state.valid.load(SeqCst) {
        return;
    }
    if canceled || state.canceled.load(SeqCst) {
        // The queue is terminating or the call was canceled: this work does not run, and no more will. Let the
        // provider cancel (once per call); if it did not complete the call, we do.
        if !state.canceled.swap(true, SeqCst) {
            cancel_state(&state);
        }
        if state.status() != E_ABORT {
            // SAFETY: the provider's block of a live state.
            unsafe { complete(state.copy_block(), E_ABORT, 0) };
        }
    } else {
        let result = state.call(XAsyncOp::DoWork, 0, null_mut());
        // `E_PENDING`: more work will come. Anything else ends the call: a failure completes it with that code,
        // and a success without `XAsyncComplete` is a provider bug (a no-op here when it did complete).
        if result != E_PENDING {
            // SAFETY: the provider's block of a live state.
            unsafe { complete(state.copy_block(), if failed(result) { result } else { E_UNEXPECTED }, 0) };
        }
    }
    if state.cleanup.compare_exchange(AFTER_WORK, CLEANED, SeqCst, SeqCst).is_ok() {
        state.call(XAsyncOp::Cleanup, 0, null_mut());
    }
}

fn cancel_state(state: &AsyncState) {
    // `IN_CANCEL` keeps a completion racing us from moving the cleanup under the provider's feet.
    if state.valid.load(SeqCst) && state.cleanup.compare_exchange(AT_DROP, IN_CANCEL, SeqCst, SeqCst).is_ok() {
        state.call(XAsyncOp::Cancel, 0, null_mut());
        let _ = state.cleanup.compare_exchange(IN_CANCEL, AT_DROP, SeqCst, SeqCst);
    }
}

/// `XAsyncBegin`.
///
/// # Safety
/// `block` is null or a valid `XAsyncBlock` that stays valid until the call finished; `provider` is callable.
pub(super) unsafe fn begin(block: *mut XAsyncBlock, context: *mut c_void, identity: *const c_void, provider: XAsyncProvider) -> HRESULT {
    if !usable(block) || lookup(block).is_some() {
        return E_INVALIDARG; // null, misaligned, or already running a call
    }
    // SAFETY: valid per the contract. A reused block starts clean: all 32 engine bytes are zeroed with atomic stores
    // of the width `words` uses, since a status poll of the over call on this block may read them concurrently.
    let (user, status) = unsafe {
        let internal = (&raw mut (*block).internal).cast::<u32>();
        for i in 0..8 {
            AtomicU32::from_ptr(internal.add(i)).store(0, SeqCst);
        }
        let user = XAsyncBlock { queue: (*block).queue, context: (*block).context, callback: (*block).callback, internal: [0; 32] };
        (user, words(block).0)
    };
    let fail = |code| {
        status.store(code, SeqCst);
        code
    };
    let queue = if user.queue.is_null() {
        process_queue().ok_or(E_NO_TASK_QUEUE)
    } else {
        // SAFETY: the caller's queue handle, open per the contract.
        unsafe { queue_ref(user.queue) }.ok_or(E_HANDLE)
    };
    let queue = match queue {
        Ok(queue) => queue,
        Err(code) => return fail(code),
    };
    // The queue may not terminate under a call in flight; a queue already terminating takes no new call.
    let suspended = queue.suspend_termination();
    if failed(suspended) {
        return fail(suspended);
    }
    let copy = XAsyncBlock { queue: queue.as_handle(), context: user.context, callback: user.callback, internal: [0; 32] };
    let state = Arc::new(AsyncState {
        provider,
        context: Opaque(context),
        identity: identity as usize,
        user: Opaque(block.cast()),
        callback: user.callback,
        copy: UnsafeCell::new(copy),
        queue,
        core: Mutex::new(Core { status: E_PENDING, size: 0, done: false, fetched: false, runner: None }),
        cv: Condvar::new(),
        cleanup: AtomicU8::new(AT_DROP),
        scheduled: AtomicBool::new(false),
        valid: AtomicBool::new(true),
        canceled: AtomicBool::new(false),
    });
    LIVE.fetch_add(1, SeqCst);
    let (raced, replaced) = {
        let mut calls = lock(&CALLS);
        let calls = calls.get_or_insert_with(HashMap::new);
        // An over call whose callback has not returned yet still holds the key: the callback may reuse its block.
        let raced = calls.get(&(block as usize)).is_some_and(|s| s.valid.load(SeqCst));
        let mut replaced = None;
        if !raced {
            replaced = calls.insert(block as usize, state.clone());
            calls.insert(state.copy_block() as usize, state.clone());
        }
        (raced, replaced)
    };
    drop(replaced); // outside the registry lock; its completion entry still holds a reference
    if raced {
        // Two begins on one block at once: this one never started, so the provider owes it nothing.
        state.cleanup.store(CLEANED, SeqCst);
        state.finish();
        return E_INVALIDARG;
    }
    // SAFETY: the caller's block is valid; the state is attached to it from here on.
    unsafe { state.stamp(E_PENDING, TAG_LIVE) };
    // A failing `Begin` fails the call, not `XAsyncBegin`: the caller sees it through the normal completion.
    let begun = state.call(XAsyncOp::Begin, 0, null_mut());
    if failed(begun) {
        // SAFETY: the same valid block.
        unsafe { complete(block, begun, 0) };
    }
    S_OK
}

/// `XAsyncSchedule`.
///
/// # Safety
/// `block` is null or valid for reads: the caller's block or the provider's.
pub(super) unsafe fn schedule(block: *mut XAsyncBlock, delay_ms: u32) -> HRESULT {
    if !usable(block) {
        return E_INVALIDARG;
    }
    // SAFETY: checked usable; valid per the contract.
    let (status, state) = unsafe { status_of(block) };
    if failed(status) && status != E_PENDING {
        return status; // the call already failed
    }
    let Some(state) = state else { return E_INVALIDARG };
    if state.scheduled.swap(true, SeqCst) {
        return E_UNEXPECTED;
    }
    let context = Arc::into_raw(state.clone()).cast_mut().cast::<c_void>();
    let queued = state.queue.submit(XTaskQueuePort::Work, delay_ms, context, work_entry);
    if failed(queued) {
        // SAFETY: the port refused the entry, so the reference leaked for it is still ours.
        drop(unsafe { Arc::from_raw(context.cast_const().cast::<AsyncState>()) });
        state.scheduled.store(false, SeqCst);
    }
    queued
}

/// `XAsyncComplete`.
///
/// # Safety
/// As [`schedule`].
pub(super) unsafe fn complete(block: *mut XAsyncBlock, result: HRESULT, size: usize) {
    if result == E_PENDING || !usable(block) {
        return; // `E_PENDING` is reserved for "not finished"
    }
    let Some(state) = lookup(block) else { return };
    // No payload, or a failure: nothing to fetch later, so the call leaves its blocks now.
    let over = size == 0 || failed(result);
    {
        let mut core = lock(&state.core);
        if core.status != E_PENDING {
            return; // completed before: the first completion stands
        }
        (core.status, core.size) = (result, if over { 0 } else { size });
        // SAFETY: the call was pending until this moment, so the caller's block is still valid.
        unsafe { state.stamp(result, if over { 0 } else { TAG_LIVE }) };
        if over {
            state.detach(&core);
        }
    }
    state.signal_completion();
    if over {
        // A completion from inside `DoWork` is cleaned up right after it returns; any other at the last release.
        let _ = state.cleanup.compare_exchange(AT_DROP, AFTER_WORK, SeqCst, SeqCst);
    }
}

/// `XAsyncGetStatus`.
///
/// # Safety
/// As [`schedule`].
pub(super) unsafe fn get_status(block: *mut XAsyncBlock, wait_done: bool) -> HRESULT {
    if !usable(block) {
        return E_INVALIDARG;
    }
    if !wait_done {
        // SAFETY: checked usable; valid per the contract.
        return unsafe { status_of(block) }.0;
    }
    // Any state, over or not: an over call keeps its caller-block key until its completion callback returned.
    let Some(state) = find(block) else {
        // SAFETY: checked usable; valid per the contract.
        let status = unsafe { words(block) }.0.load(SeqCst);
        // Nothing attached and nothing finished: there is no call to wait for.
        return if status == E_PENDING { E_INVALIDARG } else { status };
    };
    let me = std::thread::current().id();
    let mut core = lock(&state.core);
    // From inside the call's own callback, waiting would never end: the status is final there already.
    while !core.done && core.runner != Some(me) {
        core = wait(&state.cv, core);
    }
    core.status
}

/// `XAsyncGetResultSize`.
///
/// # Safety
/// As [`schedule`]; `size` is null or valid for a write.
pub(super) unsafe fn get_result_size(block: *mut XAsyncBlock, size: *mut usize) -> HRESULT {
    if size.is_null() {
        return E_POINTER;
    }
    if !usable(block) {
        return E_INVALIDARG;
    }
    // SAFETY: checked usable; valid per the contract.
    let (status, state) = unsafe { status_of(block) };
    // SAFETY: checked non-null; valid per the contract.
    unsafe { size.write(state.map_or(0, |s| lock(&s.core).size)) };
    status
}

/// `XAsyncCancel`.
///
/// # Safety
/// As [`schedule`].
pub(super) unsafe fn cancel(block: *mut XAsyncBlock) {
    if let Some(state) = lookup(block).filter(|_| usable(block)) {
        // Marked before the provider hears of it: a `DoWork` that has not started completes the call with `E_ABORT`
        // instead of running (`work_entry`), whether or not the provider handles `Cancel`.
        if !state.canceled.swap(true, SeqCst) {
            cancel_state(&state);
        }
    }
}

/// `XAsyncGetResult`.
///
/// # Safety
/// As [`schedule`]; `buffer` is null or valid for `buffer_size` bytes; `used` is null or valid for a write.
pub(super) unsafe fn get_result(
    block: *mut XAsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if !usable(block) {
        return E_INVALIDARG;
    }
    let Some(state) = lookup(block) else {
        // Nothing attached: the block keeps the final status and whether a result was fetched.
        // SAFETY: checked usable; valid per the contract.
        let (status, tag) = unsafe { words(block) };
        let status = status.load(SeqCst);
        if failed(status) {
            return status;
        }
        // Fetched before: a second fetch must not read as "success, no payload".
        if tag.load(SeqCst) == TAG_TAKEN {
            return E_ILLEGAL_METHOD_CALL;
        }
        // Completed with no payload and already released: success with nothing to copy, any number of times.
        if !used.is_null() {
            // SAFETY: checked non-null; valid per the contract.
            unsafe { used.write(0) };
        }
        return status;
    };
    let need = {
        let mut core = lock(&state.core);
        let status = core.status;
        if failed(status) {
            return status; // still pending, or failed (and released) since the lookup
        }
        // The one fetch of this call is claimed here, under the lock and before the provider is entered: a second
        // reader, concurrent or later, finds the claim or the tag and never reaches `GetResult`.
        if std::mem::replace(&mut core.fetched, true) {
            return E_ILLEGAL_METHOD_CALL;
        }
        // One fetch per call, whatever its outcome: the call leaves its blocks, marked as fetched.
        // SAFETY: the call was attached until now, so the caller's block is valid.
        unsafe { state.stamp(status, TAG_TAKEN) };
        state.detach(&core);
        core.size
    };
    if identity as usize != state.identity {
        E_INVALIDARG // the result call does not match the begin call
    } else if need == 0 {
        E_NOT_SUPPORTED
    } else if buffer.is_null() {
        E_INVALIDARG
    } else if buffer_size < need {
        E_NOT_SUFFICIENT_BUFFER
    } else {
        if !used.is_null() {
            // SAFETY: checked non-null; valid per the contract.
            unsafe { used.write(need) };
        }
        state.call(XAsyncOp::GetResult, buffer_size, buffer)
    }
}

static RUN_IDENTITY: u8 = 0;

unsafe extern "system" fn run_provider(op: XAsyncOp, data: *const XAsyncProviderData) -> HRESULT {
    // SAFETY: the engine calls providers with a valid data block.
    let (block, context) = unsafe { ((*data).r#async, (*data).context) };
    match op {
        // SAFETY: the provider's block of a live call.
        XAsyncOp::Begin => unsafe { schedule(block, 0) },
        XAsyncOp::DoWork => {
            // SAFETY: `run` stored a non-null `XAsyncWork` as the context; function and data pointers have one size.
            let work = unsafe { std::mem::transmute::<*mut c_void, XAsyncWork>(context) };
            // SAFETY: the caller's work routine with the call's block; then its result completes the call.
            unsafe { complete(block, work(block), 0) };
            S_OK
        }
        _ => S_OK,
    }
}

/// `XAsyncRun`: runs `work` on the work port; its return value is the result of the call.
///
/// # Safety
/// As [`begin`]; `work` is callable.
pub(super) unsafe fn run(block: *mut XAsyncBlock, work: XAsyncWork) -> HRESULT {
    // SAFETY: forwarded contract.
    unsafe { begin(block, work as *mut c_void, (&raw const RUN_IDENTITY).cast(), run_provider) }
}

const _: () = assert!(size_of::<*mut c_void>() == size_of::<XAsyncWork>());
