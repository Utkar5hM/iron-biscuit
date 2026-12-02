//! The task engine behind the `XTaskQueue*` and `XAsync*` exports (spec 17 §5.3, Q1 to Q6).
//!
//! Provenance. Declarations and documented behaviour come from the three public headers of Microsoft's MIT
//! `libHttpClient` (`XTaskQueue.h`, `XAsync.h`, `XAsyncProvider.h`), tier A; what the headers leave open (the order of a
//! termination, the cancel flag, when a call's state is released) follows the behaviour of its `Source/Task` (tier A\*).
//! The implementation is ours: mutex-protected ports, one engine thread pool, one timer thread, one waiter thread,
//! and a registry of live async calls instead of pointers kept in guest memory.
//!
//! - `queue`: queues, ports, dispatch, monitors and termination (Q1 to Q3).
//! - `sched`: the engine threads (pool, delayed items, wait handles) and their shutdown (Q2, Q6).
//! - `xasync`: async blocks and providers (Q4, Q5).
//! - `abi`: the 23 exports, one per header function, with the header's name and parameters.
//!
//! ABI notes. The exports are `extern "system"` and take the header's parameters in the header's order. Two
//! spellings differ, with the same x64 calling convention: an enum parameter is taken as its `u32` and checked
//! (an unknown value is `E_INVALIDARG`, never undefined behaviour), and an input `bool` is taken as `u8` (non-zero
//! is true). Callbacks receive a real `bool`.
//!
//! Engine threads run the loader's thread attach before every guest callback (idempotent per thread and image in
//! the loader) and the detach when they exit.

mod abi;
mod queue;
mod sched;
#[cfg(test)]
mod tests;
mod xasync;

use std::ffi::c_void;

pub use abi::*;

/// A COM-style result code: negative is failure.
#[allow(clippy::upper_case_acronyms)]
pub type HRESULT = i32;

const fn hr(code: u32) -> HRESULT {
    code as i32
}

/// Success.
pub const S_OK: HRESULT = 0;
/// The call has not finished (reserved for an incomplete async call).
pub const E_PENDING: HRESULT = hr(0x8000_000A);
/// The method is not valid now (a second `XAsyncGetResult`).
pub const E_ILLEGAL_METHOD_CALL: HRESULT = hr(0x8000_000E);
/// A null pointer where one is required.
pub const E_POINTER: HRESULT = hr(0x8000_4003);
/// Canceled, or the queue is terminating.
pub const E_ABORT: HRESULT = hr(0x8000_4004);
/// Unspecified failure.
pub const E_FAIL: HRESULT = hr(0x8000_4005);
/// A provider finished its work without completing the call, or work was scheduled twice.
pub const E_UNEXPECTED: HRESULT = hr(0x8000_FFFF);
/// Not a live task queue or port handle.
pub const E_HANDLE: HRESULT = hr(0x8007_0006);
/// No registration slot left.
pub const E_OUTOFMEMORY: HRESULT = hr(0x8007_000E);
/// The call has no result payload.
pub const E_NOT_SUPPORTED: HRESULT = hr(0x8007_0032);
/// An argument is not valid.
pub const E_INVALIDARG: HRESULT = hr(0x8007_0057);
/// The result buffer is too small.
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = hr(0x8007_007A);
/// The async block names no queue and there is no process task queue.
pub const E_NO_TASK_QUEUE: HRESULT = hr(0x8007_01AB);

const fn failed(code: HRESULT) -> bool {
    code < 0
}

/// The opaque object behind an [`XTaskQueueHandle`].
#[repr(C)]
pub struct XTaskQueueObject {
    _opaque: [u8; 0],
}

/// The opaque object behind an [`XTaskQueuePortHandle`].
#[repr(C)]
pub struct XTaskQueuePortObject {
    _opaque: [u8; 0],
}

/// A reference-counted task queue handle: duplicate with `XTaskQueueDuplicateHandle`, release with
/// `XTaskQueueCloseHandle`.
pub type XTaskQueueHandle = *mut XTaskQueueObject;

/// One port of a task queue. Owned by its queue: valid while a handle to that queue is open, never closed.
pub type XTaskQueuePortHandle = *mut XTaskQueuePortObject;

/// How a port runs its callbacks.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XTaskQueueDispatchMode {
    /// Only inside `XTaskQueueDispatch`, one per call.
    Manual = 0,
    /// On engine pool threads, concurrently.
    ThreadPool = 1,
    /// On engine pool threads, one at a time per port, in order.
    SerializedThreadPool = 2,
    /// Inline on the submitting thread.
    Immediate = 3,
}

impl XTaskQueueDispatchMode {
    /// The mode with ABI value `raw`.
    pub const fn from_raw(raw: u32) -> Option<Self> {
        Some(match raw {
            0 => Self::Manual,
            1 => Self::ThreadPool,
            2 => Self::SerializedThreadPool,
            3 => Self::Immediate,
            _ => return None,
        })
    }
}

/// Which port of a queue.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XTaskQueuePort {
    /// Work callbacks.
    Work = 0,
    /// Completion callbacks, after the work is done.
    Completion = 1,
}

impl XTaskQueuePort {
    /// The port with ABI value `raw`.
    pub const fn from_raw(raw: u32) -> Option<Self> {
        Some(match raw {
            0 => Self::Work,
            1 => Self::Completion,
            _ => return None,
        })
    }
}

/// Identifies a waiter or monitor registration.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XTaskQueueRegistrationToken {
    /// The token value; never 0 for a live registration.
    pub token: u64,
}

/// A queued callback: `canceled` is true when the queue is being terminated.
pub type XTaskQueueCallback = unsafe extern "system" fn(context: *mut c_void, canceled: bool);

/// Called whenever an item is submitted to a port of the queue.
pub type XTaskQueueMonitorCallback = unsafe extern "system" fn(context: *mut c_void, queue: XTaskQueueHandle, port: XTaskQueuePort);

/// Called once when a queue has terminated.
pub type XTaskQueueTerminatedCallback = unsafe extern "system" fn(context: *mut c_void);

/// Called on the completion port when an async call has completed.
pub type XAsyncCompletionRoutine = unsafe extern "system" fn(async_block: *mut XAsyncBlock);

/// The work of `XAsyncRun`; its return value becomes the result of the call.
pub type XAsyncWork = unsafe extern "system" fn(async_block: *mut XAsyncBlock) -> HRESULT;

/// One asynchronous call. Owned by the caller and in use until its completion callback has returned (or, with no
/// callback, until the status is no longer [`E_PENDING`] and any result was fetched).
#[repr(C)]
pub struct XAsyncBlock {
    /// The queue to run the call on; null means the process task queue.
    pub queue: XTaskQueueHandle,
    /// Caller context, untouched by the engine.
    pub context: *mut c_void,
    /// Optional completion callback.
    pub callback: Option<XAsyncCompletionRoutine>,
    /// Engine use only.
    pub internal: [u8; 32],
}

const _: () = assert!(size_of::<XAsyncBlock>() == 56);
const _: () = assert!(std::mem::offset_of!(XAsyncBlock, queue) == 0 && std::mem::offset_of!(XAsyncBlock, context) == 8);
const _: () = assert!(std::mem::offset_of!(XAsyncBlock, callback) == 16 && std::mem::offset_of!(XAsyncBlock, internal) == 24);

/// What an async provider is asked to do.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XAsyncOp {
    /// Inside `XAsyncBegin`: start the call (schedule work or start it by other means). Must not block.
    Begin = 0,
    /// On the work port after `XAsyncSchedule`: do the work, then `XAsyncComplete`; `E_PENDING` means not finished.
    DoWork = 1,
    /// Inside `XAsyncGetResult`: write the payload to the checked buffer.
    GetResult = 2,
    /// Inside `XAsyncCancel`: complete with `E_ABORT` if the work can be canceled.
    Cancel = 3,
    /// The call is over: free the context. Exactly once per call.
    Cleanup = 4,
}

/// The data an async provider is called with.
#[repr(C)]
pub struct XAsyncProviderData {
    /// The provider's block for the call: the caller's `context` and `callback`, and the queue the call runs on
    /// (never null). Pass it to `XAsyncSchedule` and `XAsyncComplete`.
    pub r#async: *mut XAsyncBlock,
    /// During `GetResult`: the size of `buffer`, at least the size given to `XAsyncComplete`.
    pub buffer_size: usize,
    /// During `GetResult`: the output buffer.
    pub buffer: *mut c_void,
    /// The context given to `XAsyncBegin`.
    pub context: *mut c_void,
}

const _: () = assert!(size_of::<XAsyncProviderData>() == 32);

/// Implements one async call; invoked once per [`XAsyncOp`] as the call progresses.
pub type XAsyncProvider = unsafe extern "system" fn(op: XAsyncOp, data: *const XAsyncProviderData) -> HRESULT;

/// Terminates the process task queue and waits for it, then stops and joins every engine thread (timer, pool,
/// waiter). Every item still delayed, on any queue, is called once, canceled, before the timer thread ends. No
/// callback runs on an engine thread after this returns (Q6), and none of this run fires after a restart. Call it
/// from the host, after the guest has stopped submitting work, never from a task callback. The engine starts again
/// on the next use.
pub fn shutdown() {
    sched::shutdown();
}

/// `(live queues, live async calls)`: both 0 after [`shutdown`] when the guest closed every handle it opened and
/// every call it began has completed (the Gate 6 leak check). The default process queue counts from its first use
/// until [`shutdown`].
pub fn live_counts() -> (usize, usize) {
    (queue::live(), xasync::live())
}
