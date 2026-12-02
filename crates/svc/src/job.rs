//! One `XAsyncProvider` for every asynchronous service call: `Begin` schedules, `DoWork` runs the closure once,
//! `GetResult` writes the payload into the caller's buffer, `Cleanup` frees the job (and closes a handle the caller
//! never fetched). Semantics of the opcodes [A `libHttpClient` `XAsyncProvider.h`]; a successful `XAsyncBegin`
//! always ends in `Cleanup`, a failed one never calls the provider (`AsyncLib.cpp`).
//!
//! `Cancel` wins only before `DoWork` takes the closure: the job then completes with `E_ABORT` and the closure never
//! runs (no handle is made, no save is committed). Once the closure started it runs to its own result.

use crate::abi::{XGameSaveBlob, XGameSaveBlobInfo};
use crate::{E_ILLEGAL_METHOD_CALL, E_INVALIDARG, E_NOT_SUFFICIENT_BUFFER, E_UNEXPECTED, Hresult, S_OK, lock};
use biscuit_os::task::{self as t, E_ABORT, XAsyncBlock, XAsyncOp, XAsyncProviderData};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

/// What a finished job hands to `GetResult`.
pub(crate) enum Payload {
    /// One opaque handle (8 bytes); `close` releases it if the caller never fetches it.
    Handle { h: usize, close: fn(usize), taken: bool },
    /// Named blobs, packed as `[XGameSaveBlob; n]`, then each NUL-terminated name followed by its bytes.
    Blobs(Vec<(String, Vec<u8>)>),
}

impl Payload {
    pub(crate) fn handle(h: usize, close: fn(usize)) -> Self {
        Self::Handle { h, close, taken: false }
    }

    fn size(&self) -> usize {
        match self {
            Self::Handle { .. } => size_of::<usize>(),
            Self::Blobs(b) if b.is_empty() => 0,
            Self::Blobs(b) => b.iter().map(|(n, d)| size_of::<XGameSaveBlob>() + n.len() + 1 + d.len()).sum(),
        }
    }

    /// # Safety
    /// `buf` is writable for `len` bytes (checked by the engine against [`Self::size`]).
    unsafe fn write(&mut self, buf: *mut u8, len: usize) -> Hresult {
        if buf.is_null() || len < self.size() {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        match self {
            // The handle belongs to the caller after the first fetch: never hand it out twice.
            Self::Handle { taken: true, .. } => return E_ILLEGAL_METHOD_CALL,
            Self::Handle { h, taken, .. } => {
                // SAFETY: `buf` holds at least 8 bytes; the caller's handle slot need not be aligned.
                unsafe { buf.cast::<usize>().write_unaligned(*h) };
                *taken = true;
            }
            Self::Blobs(blobs) => {
                let mut at = blobs.len() * size_of::<XGameSaveBlob>();
                for (i, (name, data)) in blobs.iter().enumerate() {
                    // SAFETY: every offset below stays inside `self.size() <= len` bytes of `buf`; the name and
                    // data ranges do not overlap the header array or each other.
                    unsafe {
                        let name_at = buf.add(at);
                        ptr::copy_nonoverlapping(name.as_ptr(), name_at, name.len());
                        name_at.add(name.len()).write(0);
                        let data_at = name_at.add(name.len() + 1);
                        ptr::copy_nonoverlapping(data.as_ptr(), data_at, data.len());
                        let info = XGameSaveBlobInfo { name: name_at.cast(), size: data.len() as u32 };
                        let blob = XGameSaveBlob { info, data: data_at };
                        buf.cast::<XGameSaveBlob>().add(i).write_unaligned(blob);
                    }
                    at += name.len() + 1 + data.len();
                }
            }
        }
        S_OK
    }
}

impl Drop for Payload {
    fn drop(&mut self) {
        if let Self::Handle { h, close, taken: false } = *self {
            close(h);
        }
    }
}

type Work = Box<dyn FnOnce() -> Result<Payload, Hresult> + Send>;

/// Shared by `DoWork`, `Cancel` and `GetResult`, which the engine may run on different threads.
struct Job {
    /// Taken by whichever of `DoWork` or `Cancel` comes first.
    work: Mutex<Option<Work>>,
    out: Mutex<Option<Payload>>,
    canceled: AtomicBool,
}

/// Starts `work` as an async call on `block` under `identity`.
///
/// # Safety
/// `block` is NULL or a guest `XAsyncBlock` that stays valid until its completion (the guest's contract).
pub(crate) unsafe fn begin(block: *mut XAsyncBlock, identity: &'static u8, work: Work) -> Hresult {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let job = Box::into_raw(Box::new(Job { work: Mutex::new(Some(work)), out: Mutex::new(None), canceled: AtomicBool::new(false) }));
    let id = ptr::from_ref(identity).cast::<c_void>();
    // SAFETY: `block` is a live guest block; `job` stays owned by the engine until the `Cleanup` opcode.
    let hr = unsafe { t::XAsyncBegin(block, job.cast(), id, ptr::null(), Some(provider)) };
    if hr < 0 {
        // SAFETY: a failed `XAsyncBegin` never calls the provider, so `job` is still ours.
        drop(unsafe { Box::from_raw(job) });
    }
    hr
}

/// Fetches an 8-byte handle result begun under `identity`.
///
/// # Safety
/// `block` is NULL or a guest `XAsyncBlock`; `out` is NULL or writable for one handle.
pub(crate) unsafe fn handle_result(block: *mut XAsyncBlock, identity: &'static u8, out: *mut usize) -> Hresult {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let id = ptr::from_ref(identity).cast::<c_void>();
    // SAFETY: arguments checked non-NULL; the engine checks the identity and the buffer size.
    unsafe { t::XAsyncGetResult(block, id, size_of::<usize>(), out.cast(), ptr::null_mut()) }
}

unsafe extern "system" fn provider(op: XAsyncOp, data: *const XAsyncProviderData) -> Hresult {
    // SAFETY: the engine passes a valid provider data block whose `context` is the `Job` made in `begin`.
    let d = unsafe { &*data };
    if op == XAsyncOp::Cleanup {
        // SAFETY: `Cleanup` is the last opcode of the call; the job is reclaimed exactly once, and dropping it closes
        // a handle the caller never fetched.
        drop(unsafe { Box::from_raw(d.context.cast::<Job>()) });
        return S_OK;
    }
    // SAFETY: the job is live until `Cleanup`; every other opcode only shares it through its mutexes and atomic.
    let job = unsafe { &*d.context.cast::<Job>() };
    match op {
        // SAFETY: `d.async` is the live block of this call.
        XAsyncOp::Begin => unsafe { t::XAsyncSchedule(d.r#async, 0) },
        XAsyncOp::DoWork => {
            let work = lock(&job.work).take();
            let (hr, size) = match work {
                // `Cancel` took it first and already completed the call with `E_ABORT`.
                None => return S_OK,
                Some(_) if job.canceled.load(SeqCst) => (E_ABORT, 0),
                Some(w) => match w() {
                    Ok(p) => {
                        let n = p.size();
                        *lock(&job.out) = Some(p);
                        (S_OK, n)
                    }
                    Err(hr) => (hr, 0),
                },
            };
            // SAFETY: `d.async` is the live block of this call.
            unsafe { t::XAsyncComplete(d.r#async, hr, size) };
            S_OK
        }
        // The engine checked `buffer` against the completed size; the mutex serializes racing fetches.
        XAsyncOp::GetResult => match lock(&job.out).as_mut() {
            // SAFETY: `buffer` is writable for `buffer_size` bytes (engine contract).
            Some(p) => unsafe { p.write(d.buffer.cast(), d.buffer_size) },
            None => E_UNEXPECTED,
        },
        XAsyncOp::Cancel => {
            job.canceled.store(true, SeqCst);
            if lock(&job.work).take().is_some() {
                // SAFETY: `d.async` is the live block of this call; the closure will never run.
                unsafe { t::XAsyncComplete(d.r#async, E_ABORT, 0) };
            }
            S_OK
        }
        XAsyncOp::Cleanup => S_OK,
    }
}
