//! Absent-device entry points (spec 17 §6): implemented, documented failures, logged once. No COM object and no
//! vtable fact exists here; object-level null sinks arrive in Slice 8 from pinned public headers.

#![allow(non_snake_case)]

use crate::{E_NOTIMPL, Hresult, addr, hresult_from_win32};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

/// `HRESULT_FROM_WIN32(ERROR_NOT_FOUND)`.
const E_NOT_FOUND: Hresult = hresult_from_win32(1168);

static GAMEINPUT_LOGGED: AtomicBool = AtomicBool::new(false);
static XAUDIO2_LOGGED: AtomicBool = AtomicBool::new(false);

/// Writes NULL to `out` (when given), logs once, returns `hr`.
///
/// # Safety
/// `out` is NULL or writable for one pointer.
unsafe fn absent(out: *mut *mut c_void, logged: &AtomicBool, what: &str, hr: Hresult) -> Hresult {
    if !out.is_null() {
        // SAFETY: non-NULL and writable per the caller's contract.
        unsafe { out.write_unaligned(std::ptr::null_mut()) };
    }
    if !logged.swap(true, Ordering::Relaxed) {
        eprintln!("biscuit-svc: {what}: no device; returning {:#010x} (logged once)", hr as u32);
    }
    hr
}

unsafe extern "system" fn GameInputCreate(out: *mut *mut c_void) -> Hresult {
    // SAFETY: `out` is the guest's out pointer.
    unsafe { absent(out, &GAMEINPUT_LOGGED, "gameinput.dll!GameInputCreate", E_NOTIMPL) }
}

unsafe extern "system" fn XAudio2Create(out: *mut *mut c_void, _flags: u32, _processor: u32) -> Hresult {
    // SAFETY: `out` is the guest's out pointer.
    unsafe { absent(out, &XAUDIO2_LOGGED, "xaudio2_9.dll!XAudio2Create", E_NOT_FOUND) }
}

/// `(GameInputCreate, XAudio2Create)`.
pub(crate) fn exports() -> ((&'static str, usize), (&'static str, usize)) {
    (("GameInputCreate", addr!(GameInputCreate)), ("XAudio2Create", addr!(XAudio2Create)))
}
