//! COM plumbing (spec 21 S1): the object header (vtable pointer, atomic reference count, body), `IUnknown` and the
//! guest hand-out. Win32 COM rules **[A]**: slots 0 to 2 are `QueryInterface`, `AddRef`, `Release`; `QueryInterface`
//! by IID; `AddRef` / `Release` return the new count. Every slot of the base interfaces is implemented, so there is no
//! trap slot; `QueryInterface` for a later interface (`IDStorageQueue1`, custom decompression, codecs) is
//! `E_NOINTERFACE`.

use crate::abi::{E_NOINTERFACE, E_POINTER, Guid, Hresult, S_OK};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

/// A COM interface of this crate.
pub trait Iface: Send + Sync + Sized + 'static {
    /// IIDs `QueryInterface` answers, `IUnknown` included.
    const IIDS: &'static [Guid];
    /// The vtable (slots 0 to 2 from [`unknown`]).
    fn vtbl() -> &'static [usize];
}

/// The header every object starts with, followed by its body.
#[repr(C)]
pub struct Obj<T> {
    vtbl: *const usize,
    refs: AtomicU32,
    /// The object's state.
    pub body: T,
}

// SAFETY: `vtbl` points at a leaked, immutable vtable; the body is `Send + Sync` (the `Iface` bound).
unsafe impl<T: Send + Sync> Send for Obj<T> {}
// SAFETY: as above; the count is atomic.
unsafe impl<T: Send + Sync> Sync for Obj<T> {}

impl<T: Iface> Obj<T> {
    /// A new object with one reference.
    pub fn create(body: T) -> *mut c_void {
        Box::into_raw(Box::new(Self { vtbl: T::vtbl().as_ptr(), refs: AtomicU32::new(1), body })).cast()
    }

    /// The object behind a pointer this crate handed out; `None` for null or another vtable.
    ///
    /// # Safety
    /// `p` is null or a live COM object pointer.
    pub unsafe fn from<'a>(p: *mut c_void) -> Option<&'a Self> {
        if p.is_null() {
            return None;
        }
        // SAFETY: caller contract: a COM object starts with its vtable pointer.
        if unsafe { *p.cast::<*const usize>() } != T::vtbl().as_ptr() {
            return None;
        }
        // SAFETY: the vtable identifies the type; live per the caller.
        Some(unsafe { &*p.cast::<Self>() })
    }
}

/// `IUnknown::QueryInterface`.
///
/// # Safety
/// COM contract: `this` is an object of `T`; `riid` null or a GUID; `out` null or writable.
pub unsafe extern "system" fn query_interface<T: Iface>(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: writable per the COM contract.
    unsafe { *out = std::ptr::null_mut() };
    // SAFETY: COM contract.
    let (Some(obj), false) = (unsafe { Obj::<T>::from(this) }, riid.is_null()) else { return E_POINTER };
    // SAFETY: non-null GUID pointer.
    if !T::IIDS.contains(unsafe { &*riid }) {
        return E_NOINTERFACE;
    }
    obj.refs.fetch_add(1, Ordering::Relaxed);
    // SAFETY: as above.
    unsafe { *out = this };
    S_OK
}

/// `IUnknown::AddRef`.
///
/// # Safety
/// COM contract.
pub unsafe extern "system" fn add_ref<T: Iface>(this: *mut c_void) -> u32 {
    // SAFETY: COM contract.
    unsafe { Obj::<T>::from(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
}

/// `IUnknown::Release`.
///
/// # Safety
/// COM contract: the caller gives up one reference.
pub unsafe extern "system" fn release<T: Iface>(this: *mut c_void) -> u32 {
    // SAFETY: COM contract.
    let Some(o) = (unsafe { Obj::<T>::from(this) }) else { return 0 };
    let left = o.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference of an object made by `create`.
        drop(unsafe { Box::from_raw(this.cast::<Obj<T>>()) });
    }
    left
}

/// The three `IUnknown` slots of `T`.
pub fn unknown<T: Iface>() -> [usize; 3] {
    [query_interface::<T> as *const () as usize, add_ref::<T> as *const () as usize, release::<T> as *const () as usize]
}

/// Hands a new object to a guest out-pointer for `riid`; the creation reference is dropped either way.
///
/// # Safety
/// `riid` is null or a GUID; `out` is null or writable.
pub unsafe fn hand_out<T: Iface>(obj: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    // SAFETY: caller contract.
    let hr = unsafe { query_interface::<T>(obj, riid, out) };
    // SAFETY: the creation reference.
    unsafe { release::<T>(obj) };
    hr
}

/// One reference to a guest COM object this crate does not own (the fence of `EnqueueSignal`): `AddRef` when taken,
/// `Release` when dropped, through the object's own `IUnknown` slots.
pub struct ComRef(*mut c_void);

// SAFETY: COM objects handed to a free-threaded API may be referenced and released from any thread.
unsafe impl Send for ComRef {}
// SAFETY: as above; only the pointer value is read.
unsafe impl Sync for ComRef {}

type Unknown = unsafe extern "system" fn(*mut c_void) -> u32;

impl ComRef {
    /// Takes a reference to `p` (none for null).
    ///
    /// # Safety
    /// `p` is null or a live COM object pointer.
    pub unsafe fn new(p: *mut c_void) -> Self {
        // SAFETY: caller contract; slot 1 is `AddRef`.
        unsafe { Self::call(p, 1) };
        Self(p)
    }

    /// The object pointer.
    pub fn raw(&self) -> u64 {
        self.0 as u64
    }

    unsafe fn call(p: *mut c_void, slot: usize) {
        if !p.is_null() {
            // SAFETY: caller contract: a COM object starts with its vtable pointer; slots 1 and 2 are `IUnknown`'s.
            unsafe { std::mem::transmute::<usize, Unknown>(*(*p.cast::<*const usize>()).add(slot))(p) };
        }
    }
}

impl Drop for ComRef {
    fn drop(&mut self) {
        // SAFETY: the reference taken by `new`; slot 2 is `Release`.
        unsafe { Self::call(self.0, 2) };
    }
}
