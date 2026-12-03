//! `guest2`'s imports and COM calls, plus the few slots only `guest3` calls.

// Every item carries the name of the `d3d12.h` entity it mirrors; per-item prose would only repeat it.
#![allow(missing_docs)]

pub use crate::base::*;
use core::ffi::c_void;
use core::ptr::null;

macro_rules! com {
    ($obj:expr, $index:expr, ($($ty:ty),*) -> $ret:ty, $($arg:expr),*) => {{
        let obj: Obj = $obj;
        // SAFETY: a live interface of this frontend, called with the `d3d12.h` signature of the slot; every pointer
        // argument names live memory of this image for the duration of the call.
        unsafe { slot::<unsafe extern "system" fn(Obj $(, $ty)*) -> $ret>(obj, $index)(obj $(, $arg)*) }
    }};
}

/// `CreateShaderResourceView` with a null description: the whole texture in its own format.
pub fn srv_texture(d: Obj, res: Obj, handle: u64) {
    com!(d, 18, (Obj, *const c_void, u64) -> (), res, null(), handle);
}

pub fn dispatch2(l: Obj, x: u32, y: u32) {
    com!(l, 14, (u32, u32, u32) -> (), x, y, 1);
}

pub fn set_heaps2(l: Obj, heaps: [Obj; 2]) {
    com!(l, 28, (u32, *const Obj) -> (), 2, heaps.as_ptr());
}

pub fn compute_constants(l: Obj, param: u32, k: &[u32]) {
    com!(l, 35, (u32, u32, *const u32, u32) -> (), param, k.len() as u32, k.as_ptr(), 0);
}

/// `ID3D12Fence::GetCompletedValue`.
pub fn completed(fence: Obj) -> u64 {
    com!(fence, 8, () -> u64,)
}

/// `ID3D12Fence::SetEventOnCompletion`.
pub fn set_event(fence: Obj, value: u64, event: *mut c_void) -> i32 {
    com!(fence, 9, (u64, *mut c_void) -> i32, value, event)
}

pub fn graphics_table(l: Obj, param: u32, handle: u64) {
    com!(l, 32, (u32, u64) -> (), param, handle);
}

/// `OMSetRenderTargets` with one render target and no depth view.
pub fn target(l: Obj, rtv: u64) {
    com!(l, 46, (u32, *const u64, i32, *const u64) -> (), 1, &rtv, 0, null());
}
