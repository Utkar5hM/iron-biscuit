//! The 23 flat `XTaskQueue*` / `XAsync*` exports: one `extern "system"` forwarder each into `biscuit_os::task`,
//! signatures as in `libHttpClient` `XTaskQueue.h`, `XAsync.h`, `XAsyncProvider.h` [A].
//!
//! Guest values are taken as plain integers and checked before they become Rust enums or `bool`s: an out-of-range
//! dispatch mode or port is `E_INVALIDARG` (`false` for `XTaskQueueDispatch`), never undefined behaviour.

#![allow(non_snake_case)]

use crate::{E_INVALIDARG, Hresult, addr};
use biscuit_os::task::{
    self as t, DispatchMode, Port, XAsyncBlock, XAsyncProvider, XAsyncWork, XTaskQueueCallback, XTaskQueueHandle,
    XTaskQueueMonitorCallback, XTaskQueuePortHandle, XTaskQueueRegistrationToken, XTaskQueueTerminatedCallback,
};
use std::ffi::{c_char, c_void};

fn mode(v: u32) -> Option<DispatchMode> {
    Some(match v {
        0 => DispatchMode::Manual,
        1 => DispatchMode::ThreadPool,
        2 => DispatchMode::SerializedThreadPool,
        3 => DispatchMode::Immediate,
        _ => return None,
    })
}

fn port(v: u32) -> Option<Port> {
    Some(match v {
        0 => Port::Work,
        1 => Port::Completion,
        _ => return None,
    })
}

unsafe extern "system" fn XTaskQueueCreate(work: u32, completion: u32, queue: *mut XTaskQueueHandle) -> Hresult {
    let (Some(w), Some(c)) = (mode(work), mode(completion)) else { return E_INVALIDARG };
    // SAFETY: guest arguments forwarded unchanged; the engine validates pointers and handles.
    unsafe { t::XTaskQueueCreate(w, c, queue) }
}

unsafe extern "system" fn XTaskQueueCreateComposite(
    work: XTaskQueuePortHandle,
    completion: XTaskQueuePortHandle,
    queue: *mut XTaskQueueHandle,
) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates pointers and handles.
    unsafe { t::XTaskQueueCreateComposite(work, completion, queue) }
}

unsafe extern "system" fn XTaskQueueGetPort(q: XTaskQueueHandle, p: u32, out: *mut XTaskQueuePortHandle) -> Hresult {
    let Some(p) = port(p) else { return E_INVALIDARG };
    // SAFETY: guest arguments forwarded unchanged; the engine validates pointers and handles.
    unsafe { t::XTaskQueueGetPort(q, p, out) }
}

unsafe extern "system" fn XTaskQueueDuplicateHandle(q: XTaskQueueHandle, out: *mut XTaskQueueHandle) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates pointers and handles.
    unsafe { t::XTaskQueueDuplicateHandle(q, out) }
}

unsafe extern "system" fn XTaskQueueDispatch(q: XTaskQueueHandle, p: u32, timeout_ms: u32) -> bool {
    let Some(p) = port(p) else { return false };
    // SAFETY: guest arguments forwarded unchanged; the engine validates the handle.
    unsafe { t::XTaskQueueDispatch(q, p, timeout_ms) }
}

unsafe extern "system" fn XTaskQueueCloseHandle(q: XTaskQueueHandle) {
    // SAFETY: guest argument forwarded unchanged; the engine validates the handle.
    unsafe { t::XTaskQueueCloseHandle(q) }
}

unsafe extern "system" fn XTaskQueueTerminate(
    q: XTaskQueueHandle,
    wait: u8,
    ctx: *mut c_void,
    cb: Option<XTaskQueueTerminatedCallback>,
) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the handle.
    unsafe { t::XTaskQueueTerminate(q, wait != 0, ctx, cb) }
}

unsafe extern "system" fn XTaskQueueSubmitCallback(
    q: XTaskQueueHandle,
    p: u32,
    ctx: *mut c_void,
    cb: Option<XTaskQueueCallback>,
) -> Hresult {
    let Some(p) = port(p) else { return E_INVALIDARG };
    // SAFETY: guest arguments forwarded unchanged; the engine validates the handle and the callback.
    unsafe { t::XTaskQueueSubmitCallback(q, p, ctx, cb) }
}

unsafe extern "system" fn XTaskQueueSubmitDelayedCallback(
    q: XTaskQueueHandle,
    p: u32,
    delay_ms: u32,
    ctx: *mut c_void,
    cb: Option<XTaskQueueCallback>,
) -> Hresult {
    let Some(p) = port(p) else { return E_INVALIDARG };
    // SAFETY: guest arguments forwarded unchanged; the engine validates the handle and the callback.
    unsafe { t::XTaskQueueSubmitDelayedCallback(q, p, delay_ms, ctx, cb) }
}

unsafe extern "system" fn XTaskQueueRegisterWaiter(
    q: XTaskQueueHandle,
    p: u32,
    wait: *mut c_void,
    ctx: *mut c_void,
    cb: Option<XTaskQueueCallback>,
    token: *mut XTaskQueueRegistrationToken,
) -> Hresult {
    let Some(p) = port(p) else { return E_INVALIDARG };
    // SAFETY: guest arguments forwarded unchanged; the engine validates the handles, the callback and `token`.
    unsafe { t::XTaskQueueRegisterWaiter(q, p, wait, ctx, cb, token) }
}

unsafe extern "system" fn XTaskQueueUnregisterWaiter(q: XTaskQueueHandle, token: XTaskQueueRegistrationToken) {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the handle and the token.
    unsafe { t::XTaskQueueUnregisterWaiter(q, token) }
}

unsafe extern "system" fn XTaskQueueRegisterMonitor(
    q: XTaskQueueHandle,
    ctx: *mut c_void,
    cb: Option<XTaskQueueMonitorCallback>,
    token: *mut XTaskQueueRegistrationToken,
) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the handle, the callback and `token`.
    unsafe { t::XTaskQueueRegisterMonitor(q, ctx, cb, token) }
}

unsafe extern "system" fn XTaskQueueUnregisterMonitor(q: XTaskQueueHandle, token: XTaskQueueRegistrationToken) {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the handle and the token.
    unsafe { t::XTaskQueueUnregisterMonitor(q, token) }
}

unsafe extern "system" fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut XTaskQueueHandle) -> bool {
    // SAFETY: guest argument forwarded unchanged; the engine validates `out`.
    unsafe { t::XTaskQueueGetCurrentProcessTaskQueue(out) }
}

unsafe extern "system" fn XTaskQueueSetCurrentProcessTaskQueue(q: XTaskQueueHandle) {
    // SAFETY: guest argument forwarded unchanged; the engine validates the handle (NULL allowed).
    unsafe { t::XTaskQueueSetCurrentProcessTaskQueue(q) }
}

unsafe extern "system" fn XAsyncGetStatus(block: *mut XAsyncBlock, wait: u8) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the block.
    unsafe { t::XAsyncGetStatus(block, wait != 0) }
}

unsafe extern "system" fn XAsyncGetResultSize(block: *mut XAsyncBlock, size: *mut usize) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the block and `size`.
    unsafe { t::XAsyncGetResultSize(block, size) }
}

unsafe extern "system" fn XAsyncCancel(block: *mut XAsyncBlock) {
    // SAFETY: guest argument forwarded unchanged; the engine validates the block.
    unsafe { t::XAsyncCancel(block) }
}

unsafe extern "system" fn XAsyncRun(block: *mut XAsyncBlock, work: Option<XAsyncWork>) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the block and the callback.
    unsafe { t::XAsyncRun(block, work) }
}

unsafe extern "system" fn XAsyncBegin(
    block: *mut XAsyncBlock,
    ctx: *mut c_void,
    identity: *const c_void,
    identity_name: *const c_char,
    provider: Option<XAsyncProvider>,
) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the block and the provider.
    unsafe { t::XAsyncBegin(block, ctx, identity, identity_name, provider) }
}

unsafe extern "system" fn XAsyncSchedule(block: *mut XAsyncBlock, delay_ms: u32) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the block.
    unsafe { t::XAsyncSchedule(block, delay_ms) }
}

unsafe extern "system" fn XAsyncComplete(block: *mut XAsyncBlock, result: Hresult, required: usize) {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the block.
    unsafe { t::XAsyncComplete(block, result, required) }
}

unsafe extern "system" fn XAsyncGetResult(
    block: *mut XAsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> Hresult {
    // SAFETY: guest arguments forwarded unchanged; the engine validates the block, identity and buffer size.
    unsafe { t::XAsyncGetResult(block, identity, size, buffer, used) }
}

pub(crate) fn exports() -> [(&'static str, usize); 23] {
    [
        ("XTaskQueueCreate", addr!(XTaskQueueCreate)),
        ("XTaskQueueCreateComposite", addr!(XTaskQueueCreateComposite)),
        ("XTaskQueueGetPort", addr!(XTaskQueueGetPort)),
        ("XTaskQueueDuplicateHandle", addr!(XTaskQueueDuplicateHandle)),
        ("XTaskQueueDispatch", addr!(XTaskQueueDispatch)),
        ("XTaskQueueCloseHandle", addr!(XTaskQueueCloseHandle)),
        ("XTaskQueueTerminate", addr!(XTaskQueueTerminate)),
        ("XTaskQueueSubmitCallback", addr!(XTaskQueueSubmitCallback)),
        ("XTaskQueueSubmitDelayedCallback", addr!(XTaskQueueSubmitDelayedCallback)),
        ("XTaskQueueRegisterWaiter", addr!(XTaskQueueRegisterWaiter)),
        ("XTaskQueueUnregisterWaiter", addr!(XTaskQueueUnregisterWaiter)),
        ("XTaskQueueRegisterMonitor", addr!(XTaskQueueRegisterMonitor)),
        ("XTaskQueueUnregisterMonitor", addr!(XTaskQueueUnregisterMonitor)),
        ("XTaskQueueGetCurrentProcessTaskQueue", addr!(XTaskQueueGetCurrentProcessTaskQueue)),
        ("XTaskQueueSetCurrentProcessTaskQueue", addr!(XTaskQueueSetCurrentProcessTaskQueue)),
        ("XAsyncGetStatus", addr!(XAsyncGetStatus)),
        ("XAsyncGetResultSize", addr!(XAsyncGetResultSize)),
        ("XAsyncCancel", addr!(XAsyncCancel)),
        ("XAsyncRun", addr!(XAsyncRun)),
        ("XAsyncBegin", addr!(XAsyncBegin)),
        ("XAsyncSchedule", addr!(XAsyncSchedule)),
        ("XAsyncComplete", addr!(XAsyncComplete)),
        ("XAsyncGetResult", addr!(XAsyncGetResult)),
    ]
}
