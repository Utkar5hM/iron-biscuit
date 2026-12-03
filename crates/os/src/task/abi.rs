//! The 23 `XTaskQueue*` and `XAsync*` exports: the header's names and parameters, `extern "system"` (spec 17 §6).
//!
//! Each checks its arguments and calls the engine. A null or dead handle is `E_HANDLE`, a null out-pointer
//! `E_POINTER`, an unknown enum value or a null callback `E_INVALIDARG`: fail closed, never a guess. Enum
//! parameters are taken as `u32` and input `bool`s as `u8` (see the module notes of `task`).

use super::queue::{self, Queue, bad_arg, bad_handle};
use super::sched;
use super::xasync;
use super::{
    E_INVALIDARG, E_POINTER, HRESULT, S_OK, XAsyncBlock, XAsyncProvider, XAsyncWork, XTaskQueueCallback, XTaskQueueDispatchMode,
    XTaskQueueHandle, XTaskQueueMonitorCallback, XTaskQueuePort, XTaskQueuePortHandle, XTaskQueueRegistrationToken,
    XTaskQueueTerminatedCallback,
};
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;

/// Collapses the `Result` the bodies below build with `?` into the HRESULT the export returns.
fn hr(r: Result<(), HRESULT>) -> HRESULT {
    r.err().unwrap_or(S_OK)
}

/// The queue behind a handle, or `E_HANDLE`.
///
/// # Safety
/// `handle` is null or a task queue handle this engine returned.
unsafe fn open(handle: XTaskQueueHandle) -> Result<Arc<Queue>, HRESULT> {
    // SAFETY: forwarded contract.
    bad_handle(unsafe { queue::queue_ref(handle) })
}

/// Creates a task queue with its own work and completion ports. Release it with [`XTaskQueueCloseHandle`].
///
/// # Safety
/// `queue` is null or valid for a write.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueCreate(workDispatchMode: u32, completionDispatchMode: u32, queue: *mut XTaskQueueHandle) -> HRESULT {
    hr((|| {
        if queue.is_null() {
            return Err(E_POINTER);
        }
        // SAFETY: checked non-null; valid per the contract.
        unsafe { queue.write(null_mut()) };
        let work = bad_arg(XTaskQueueDispatchMode::from_raw(workDispatchMode))?;
        let completion = bad_arg(XTaskQueueDispatchMode::from_raw(completionDispatchMode))?;
        // SAFETY: as above.
        unsafe { queue.write(queue::queue_handle(Queue::new(work, completion))) };
        Ok(())
    })())
}

/// Creates a task queue over ports of other queues. Those ports stay alive while the composite does.
///
/// # Safety
/// The port handles are null or came from [`XTaskQueueGetPort`] on queues still open; `queue` is null or valid
/// for a write.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueCreateComposite(
    workPort: XTaskQueuePortHandle,
    completionPort: XTaskQueuePortHandle,
    queue: *mut XTaskQueueHandle,
) -> HRESULT {
    hr((|| {
        if queue.is_null() {
            return Err(E_POINTER);
        }
        // SAFETY: checked non-null; valid per the contract.
        unsafe { queue.write(null_mut()) };
        // SAFETY: port handles of open queues per the contract.
        let (work, completion) = unsafe { (bad_handle(queue::port_ref(workPort))?, bad_handle(queue::port_ref(completionPort))?) };
        // SAFETY: as above.
        unsafe { queue.write(queue::queue_handle(Queue::with_ports(work, completion))) };
        Ok(())
    })())
}

/// Returns the handle of one port of a queue. It is owned by the queue and is not closed.
///
/// # Safety
/// `queue` is null or a handle this engine returned; `portHandle` is null or valid for a write.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueGetPort(queue: XTaskQueueHandle, port: u32, portHandle: *mut XTaskQueuePortHandle) -> HRESULT {
    hr((|| {
        if portHandle.is_null() {
            return Err(E_POINTER);
        }
        // SAFETY: forwarded contract.
        let q = unsafe { open(queue) }?;
        // SAFETY: checked non-null; valid per the contract.
        unsafe { portHandle.write(queue::port_handle(&q, bad_arg(XTaskQueuePort::from_raw(port))?)) };
        Ok(())
    })())
}

/// Takes another reference to a queue. Release it with [`XTaskQueueCloseHandle`].
///
/// # Safety
/// `queueHandle` is null or a handle this engine returned; `duplicatedHandle` is null or valid for a write.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueDuplicateHandle(queueHandle: XTaskQueueHandle, duplicatedHandle: *mut XTaskQueueHandle) -> HRESULT {
    hr((|| {
        if duplicatedHandle.is_null() {
            return Err(E_POINTER);
        }
        // SAFETY: checked non-null; valid per the contract.
        unsafe { duplicatedHandle.write(null_mut()) };
        // SAFETY: forwarded contract; then the same checked pointer.
        unsafe { duplicatedHandle.write(queue::queue_handle(open(queueHandle)?)) };
        Ok(())
    })())
}

/// Runs one callback of a port, waiting up to `timeoutInMs` (`0xFFFFFFFF`: for ever) for one to arrive. Returns
/// whether one ran.
///
/// # Safety
/// `queue` is null or a handle this engine returned.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueDispatch(queue: XTaskQueueHandle, port: u32, timeoutInMs: u32) -> bool {
    // SAFETY: forwarded contract.
    match (unsafe { open(queue) }, XTaskQueuePort::from_raw(port)) {
        (Ok(q), Some(port)) => q.dispatch(port, timeoutInMs),
        _ => false,
    }
}

/// Releases one reference to a queue. The queue is destroyed when every handle is closed and nothing is queued.
///
/// # Safety
/// `queue` is null or a handle this engine returned that the caller owns; it is not used afterwards.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueCloseHandle(queue: XTaskQueueHandle) {
    // SAFETY: forwarded contract.
    unsafe { queue::queue_close(queue) };
}

/// Terminates a queue: new submits fail with `E_ABORT`, everything not yet started runs once with
/// `canceled = true`, running callbacks finish, then `callback` runs once. With `wait`, returns after that.
///
/// # Safety
/// `queue` is null or a handle this engine returned; `callback` is null or callable with `callbackContext`.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueTerminate(
    queue: XTaskQueueHandle,
    wait: u8,
    callbackContext: *mut c_void,
    callback: Option<XTaskQueueTerminatedCallback>,
) -> HRESULT {
    // SAFETY: forwarded contract.
    hr(unsafe { open(queue) }.map(|q| q.terminate(wait != 0, callbackContext, callback)))
}

/// Queues a callback on a port.
///
/// # Safety
/// `queue` is null or a handle this engine returned; `callback` is null or callable with `callbackContext`.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueSubmitCallback(
    queue: XTaskQueueHandle,
    port: u32,
    callbackContext: *mut c_void,
    callback: Option<XTaskQueueCallback>,
) -> HRESULT {
    // SAFETY: forwarded contract.
    unsafe { XTaskQueueSubmitDelayedCallback(queue, port, 0, callbackContext, callback) }
}

/// Queues a callback on a port no earlier than `delayMs` from now.
///
/// # Safety
/// As [`XTaskQueueSubmitCallback`].
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueSubmitDelayedCallback(
    queue: XTaskQueueHandle,
    port: u32,
    delayMs: u32,
    callbackContext: *mut c_void,
    callback: Option<XTaskQueueCallback>,
) -> HRESULT {
    // SAFETY: forwarded contract.
    match (unsafe { open(queue) }, XTaskQueuePort::from_raw(port), callback) {
        (Err(e), ..) => e,
        (Ok(q), Some(port), Some(callback)) => q.submit(port, delayMs, callbackContext, callback),
        _ => E_INVALIDARG,
    }
}

/// Registers a wait handle: each time it is signalled, `callback` is queued once on the port. At most 63 at once.
///
/// # Safety
/// `queue` is null or a handle this engine returned; `waitHandle` stays open until the waiter is unregistered or
/// the queue terminated; `callback` is null or callable; `token` is null or valid for a write.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueRegisterWaiter(
    queue: XTaskQueueHandle,
    port: u32,
    waitHandle: *mut c_void,
    callbackContext: *mut c_void,
    callback: Option<XTaskQueueCallback>,
    token: *mut XTaskQueueRegistrationToken,
) -> HRESULT {
    hr((|| {
        let (Some(callback), false, false) = (callback, waitHandle.is_null(), token.is_null()) else { return Err(E_INVALIDARG) };
        // SAFETY: forwarded contract.
        let q = unsafe { open(queue) }?;
        let value = sched::waiter_add(&q, bad_arg(XTaskQueuePort::from_raw(port))?, waitHandle, callbackContext, callback)?;
        // SAFETY: checked non-null; valid per the contract.
        unsafe { token.write(XTaskQueueRegistrationToken { token: value }) };
        Ok(())
    })())
}

/// Unregisters a waiter. On return the engine no longer waits on its handle.
///
/// # Safety
/// `queue` is null or a handle this engine returned.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueUnregisterWaiter(queue: XTaskQueueHandle, token: XTaskQueueRegistrationToken) {
    // SAFETY: forwarded contract.
    if let Ok(q) = unsafe { open(queue) } {
        sched::waiter_remove(&q, token.token);
    }
}

/// Registers a callback that runs, on the submitting thread, whenever an item is queued on a port of this queue.
///
/// # Safety
/// `queue` is null or a handle this engine returned; `callback` is null or callable; `token` is null or valid
/// for a write.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueRegisterMonitor(
    queue: XTaskQueueHandle,
    callbackContext: *mut c_void,
    callback: Option<XTaskQueueMonitorCallback>,
    token: *mut XTaskQueueRegistrationToken,
) -> HRESULT {
    hr((|| {
        let (Some(callback), false) = (callback, token.is_null()) else { return Err(E_POINTER) };
        // SAFETY: forwarded contract.
        let q = unsafe { open(queue) }?;
        // SAFETY: checked non-null; valid per the contract.
        unsafe { token.write(XTaskQueueRegistrationToken { token: q.register_monitor(callbackContext, callback) }) };
        Ok(())
    })())
}

/// Unregisters a monitor. Blocks while monitor callbacks of the queue are running.
///
/// # Safety
/// `queue` is null or a handle this engine returned.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueUnregisterMonitor(queue: XTaskQueueHandle, token: XTaskQueueRegistrationToken) {
    // SAFETY: forwarded contract.
    if let Ok(q) = unsafe { open(queue) } {
        q.unregister_monitor(token.token);
    }
}

/// Returns a new handle to the process task queue (by default a queue with thread-pool ports), or false and null
/// when it was cleared. Release the handle with [`XTaskQueueCloseHandle`].
///
/// # Safety
/// `queue` is null or valid for a write.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueGetCurrentProcessTaskQueue(queue: *mut XTaskQueueHandle) -> bool {
    if queue.is_null() {
        return false;
    }
    let process = queue::process_queue();
    let found = process.is_some();
    // SAFETY: checked non-null; valid per the contract.
    unsafe { queue.write(process.map_or(null_mut(), queue::queue_handle)) };
    found
}

/// Makes `queue` the process task queue (the engine takes its own reference), or clears it with null.
///
/// # Safety
/// `queue` is null or a handle this engine returned.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XTaskQueueSetCurrentProcessTaskQueue(queue: XTaskQueueHandle) {
    if queue.is_null() {
        queue::set_process_queue(None);
    // SAFETY: forwarded contract.
    } else if let Ok(q) = unsafe { open(queue) } {
        queue::set_process_queue(Some(q));
    }
}

/// Returns the status of an async call, `E_PENDING` while it runs. With `wait`, blocks until it is over and its
/// completion callback, if any, returned; from inside that callback it returns the final status at once.
///
/// # Safety
/// `asyncBlock` is null or a valid block that was given to an async call.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XAsyncGetStatus(asyncBlock: *mut XAsyncBlock, wait: u8) -> HRESULT {
    // SAFETY: forwarded contract.
    unsafe { xasync::get_status(asyncBlock, wait != 0) }
}

/// Returns the buffer size [`XAsyncGetResult`] needs.
///
/// # Safety
/// As [`XAsyncGetStatus`]; `bufferSize` is null or valid for a write.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XAsyncGetResultSize(asyncBlock: *mut XAsyncBlock, bufferSize: *mut usize) -> HRESULT {
    // SAFETY: forwarded contract.
    unsafe { xasync::get_result_size(asyncBlock, bufferSize) }
}

/// Asks the provider to cancel the call; a call that cancels completes with `E_ABORT`. Nothing happens when the
/// call is already over.
///
/// # Safety
/// As [`XAsyncGetStatus`].
#[allow(non_snake_case)]
pub unsafe extern "system" fn XAsyncCancel(asyncBlock: *mut XAsyncBlock) {
    // SAFETY: forwarded contract.
    unsafe { xasync::cancel(asyncBlock) };
}

/// Runs `work` on the work port of the block's queue; its return value is the result of the call.
///
/// # Safety
/// `asyncBlock` is null or valid until the call is over; `work` is null or callable.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XAsyncRun(asyncBlock: *mut XAsyncBlock, work: Option<XAsyncWork>) -> HRESULT {
    let Some(work) = work else { return E_INVALIDARG };
    // SAFETY: forwarded contract.
    unsafe { xasync::run(asyncBlock, work) }
}

/// Starts an async call on a block and calls `provider` with `Begin`. `identity` must be given again to
/// [`XAsyncGetResult`]; `identityName` is for diagnostics only and is not read.
///
/// # Safety
/// `asyncBlock` is null or valid until the call is over; `provider` is null or callable.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XAsyncBegin(
    asyncBlock: *mut XAsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    identityName: *const u8,
    provider: Option<XAsyncProvider>,
) -> HRESULT {
    let _ = identityName;
    let Some(provider) = provider else { return E_INVALIDARG };
    // SAFETY: forwarded contract.
    unsafe { xasync::begin(asyncBlock, context, identity, provider) }
}

/// Queues the provider's `DoWork` on the work port after `delayInMs`. One at a time per call.
///
/// # Safety
/// `asyncBlock` is null or the block of a call (the caller's or the provider's).
#[allow(non_snake_case)]
pub unsafe extern "system" fn XAsyncSchedule(asyncBlock: *mut XAsyncBlock, delayInMs: u32) -> HRESULT {
    // SAFETY: forwarded contract.
    unsafe { xasync::schedule(asyncBlock, delayInMs) }
}

/// Completes a call with `result` and the size of its payload (0: none). `E_PENDING` is ignored. The status is
/// set at once; the completion callback is queued on the completion port.
///
/// # Safety
/// As [`XAsyncSchedule`].
#[allow(non_snake_case)]
pub unsafe extern "system" fn XAsyncComplete(asyncBlock: *mut XAsyncBlock, result: HRESULT, requiredBufferSize: usize) {
    // SAFETY: forwarded contract.
    unsafe { xasync::complete(asyncBlock, result, requiredBufferSize) };
}

/// Fetches the payload of a completed call, once. `identity` must match [`XAsyncBegin`].
///
/// # Safety
/// As [`XAsyncGetStatus`]; `buffer` is null or valid for `bufferSize` bytes; `bufferUsed` is null or valid for a
/// write.
#[allow(non_snake_case)]
pub unsafe extern "system" fn XAsyncGetResult(
    asyncBlock: *mut XAsyncBlock,
    identity: *const c_void,
    bufferSize: usize,
    buffer: *mut c_void,
    bufferUsed: *mut usize,
) -> HRESULT {
    // SAFETY: forwarded contract.
    unsafe { xasync::get_result(asyncBlock, identity, bufferSize, buffer, bufferUsed) }
}
