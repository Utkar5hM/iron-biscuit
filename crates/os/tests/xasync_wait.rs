//! `XAsyncGetStatus(wait)` returns only after the completion callback returned (spec 24 A1). Own process: the task
//! engine is process-wide.
#![cfg(windows)]

use biscuit_os::task::*;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering::SeqCst};
use std::time::Duration;

/// The waiting thread returned from `XAsyncGetStatus`.
static WAITER_BACK: AtomicBool = AtomicBool::new(false);
/// The completion callback returned.
static CALLBACK_DONE: AtomicBool = AtomicBool::new(false);
/// Inside the callback: whether the waiter had already returned, and a waiting status call made from there.
static BACK_IN_CALLBACK: AtomicBool = AtomicBool::new(true);
static STATUS_IN_CALLBACK: AtomicI32 = AtomicI32::new(0);

/// Arm 1: `Begin` fails. Arm 2: `Begin` completes the call with `S_OK` and no payload.
unsafe extern "system" fn fails(op: XAsyncOp, _data: *const XAsyncProviderData) -> HRESULT {
    if op == XAsyncOp::Begin { E_FAIL } else { S_OK }
}

unsafe extern "system" fn empty(op: XAsyncOp, data: *const XAsyncProviderData) -> HRESULT {
    if op == XAsyncOp::Begin {
        // SAFETY: the provider's block of a live call.
        unsafe { XAsyncComplete((*data).r#async, S_OK, 0) };
    }
    S_OK
}

unsafe extern "system" fn callback(block: *mut XAsyncBlock) {
    BACK_IN_CALLBACK.store(WAITER_BACK.load(SeqCst), SeqCst);
    // Waiting from the call's own callback returns at once (V2).
    // SAFETY: the caller's block, valid while its callback runs.
    STATUS_IN_CALLBACK.store(unsafe { XAsyncGetStatus(block, 1) }, SeqCst);
    std::thread::sleep(Duration::from_millis(20)); // a waiter released early would show up now
    CALLBACK_DONE.store(true, SeqCst);
}

#[test]
fn wait_returns_after_the_completion_callback() {
    for (provider, expect) in [(fails as XAsyncProvider, E_FAIL), (empty as XAsyncProvider, S_OK)] {
        WAITER_BACK.store(false, SeqCst);
        CALLBACK_DONE.store(false, SeqCst);
        // SAFETY: the queue, block and callbacks are this test's and outlive the call; the block stays put until the
        // waiter joined.
        unsafe {
            let mut queue = null_mut();
            assert_eq!(XTaskQueueCreate(XTaskQueueDispatchMode::Manual as u32, XTaskQueueDispatchMode::Manual as u32, &mut queue), S_OK);
            let mut block = XAsyncBlock { queue, context: null_mut(), callback: Some(callback), internal: [0; 32] };
            assert_eq!(XAsyncBegin(&mut block, null_mut(), null_mut(), null_mut(), Some(provider)), S_OK);
            assert_eq!(XAsyncGetStatus(&mut block, 0), expect, "the status is final before the callback ran");
            let at = &raw mut block as usize;
            let (status, saw_callback) = std::thread::scope(|s| {
                let waiter = s.spawn(move || {
                    let status = XAsyncGetStatus(at as *mut XAsyncBlock, 1);
                    WAITER_BACK.store(true, SeqCst);
                    (status, CALLBACK_DONE.load(SeqCst))
                });
                std::thread::sleep(Duration::from_millis(100));
                assert!(!WAITER_BACK.load(SeqCst), "the waiter returned before the callback was dispatched");
                assert!(XTaskQueueDispatch(queue, XTaskQueuePort::Completion as u32, 0), "the callback was queued");
                waiter.join().unwrap_or((E_UNEXPECTED, false))
            });
            assert!(!BACK_IN_CALLBACK.load(SeqCst), "the waiter returned while the callback ran");
            assert_eq!(STATUS_IN_CALLBACK.load(SeqCst), expect, "a wait inside the callback returns the final status");
            assert_eq!((status, saw_callback), (expect, true), "the waiter returns the final status after the callback");
            assert_eq!(XAsyncGetStatus(&mut block, 1), expect);
            XTaskQueueCloseHandle(queue);
        }
    }
    shutdown();
    assert_eq!(live_counts(), (0, 0), "no queue and no async call left");
}
