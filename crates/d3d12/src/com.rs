//! COM plumbing (spec 19 C2): GUIDs and HRESULTs, the object header every interface shares, `IUnknown`, and the
//! counting trap stubs that fill every slot this slice does not implement.
//!
//! Provenance **[A]**: the PC `d3d12.h` of Microsoft `DirectX-Headers` v1.619.5 (MIT, commit
//! `ee479f0bd5f7b884f202bcf0c3f076cc050dd256`, `include/directx/d3d12.h`) for vtable order and IIDs; the Win32 COM
//! rules for `IUnknown` (slots 0 to 2, `QueryInterface` by IID, `AddRef`/`Release` returning the new count); the x64
//! calling convention (`extern "system"`; a method returning a struct takes a hidden result pointer after `this`).
//! `IBiscuitPresent` is project-owned (our IID, our layout).

use crate::diagnostics;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// A COM status code.
pub type Hresult = i32;
/// Success.
pub const S_OK: Hresult = 0;
/// Success, false (`Close` of an empty error-free list is `S_OK`; kept for completeness of `QueryInterface`).
pub const S_FALSE: Hresult = 1;
/// No such interface.
pub const E_NOINTERFACE: Hresult = 0x8000_4002_u32 as i32;
/// Null pointer argument.
pub const E_POINTER: Hresult = 0x8000_4003_u32 as i32;
/// Unspecified failure.
pub const E_FAIL: Hresult = 0x8000_4005_u32 as i32;
/// Invalid argument.
pub const E_INVALIDARG: Hresult = 0x8007_0057_u32 as i32;
/// Out of memory (a full preallocated list, an exhausted slot table, a queue limit).
pub const E_OUTOFMEMORY: Hresult = 0x8007_000E_u32 as i32;
/// Not implemented in this slice (flat entry points only; COM slots trap instead).
pub const E_NOTIMPL: Hresult = 0x8000_4001_u32 as i32;

/// A GUID in its in-memory layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Guid {
    /// First group.
    pub d1: u32,
    /// Second group.
    pub d2: u16,
    /// Third group.
    pub d3: u16,
    /// Last eight bytes.
    pub d4: [u8; 8],
}

const fn guid(d1: u32, d2: u16, d3: u16, d4: u64) -> Guid {
    Guid { d1, d2, d3, d4: d4.to_be_bytes() }
}

/// `IUnknown` (Win32 COM).
pub const IID_IUNKNOWN: Guid = guid(0x0000_0000, 0x0000, 0x0000, 0xC000_0000_0000_0046);
/// `ID3D12Object`.
pub const IID_OBJECT: Guid = guid(0xc4fe_c28f, 0x7966, 0x4e95, 0x9f94_f431_cb56_c3b8);
/// `ID3D12DeviceChild`.
pub const IID_DEVICE_CHILD: Guid = guid(0x905d_b94b, 0xa00c, 0x4140, 0x9df5_2b64_ca9e_a357);
/// `ID3D12Pageable`.
pub const IID_PAGEABLE: Guid = guid(0x63ee_58fb, 0x1268, 0x4835, 0x86da_f008_ce62_f0d6);
/// `ID3D12Device`.
pub const IID_DEVICE: Guid = guid(0x1898_19f1, 0x1db6, 0x4b57, 0xbe54_1821_339b_85f7);
/// `ID3D12CommandQueue`.
pub const IID_COMMAND_QUEUE: Guid = guid(0x0ec8_70a6, 0x5d7e, 0x4c22, 0x8cfc_5baa_e076_16ed);
/// `ID3D12CommandAllocator`.
pub const IID_COMMAND_ALLOCATOR: Guid = guid(0x6102_dee4, 0xaf59, 0x4b09, 0xb999_b44d_73f0_9b24);
/// `ID3D12CommandList`.
pub const IID_COMMAND_LIST: Guid = guid(0x7116_d91c, 0xe7e4, 0x47ce, 0xb8c6_ec81_68f4_37e5);
/// `ID3D12GraphicsCommandList`.
pub const IID_GRAPHICS_COMMAND_LIST: Guid = guid(0x5b16_0d0f, 0xac1b, 0x4185, 0x8ba8_b3ae_42a5_a455);
/// `ID3D12Resource`.
pub const IID_RESOURCE: Guid = guid(0x6964_42be, 0xa72e, 0x4059, 0xbc79_5b5c_9804_0fad);
/// `ID3D12Fence`.
pub const IID_FENCE: Guid = guid(0x0a75_3dcf, 0xc4d8, 0x4b91, 0xadf6_be5a_60d9_5a76);
/// `ID3D12DescriptorHeap`.
pub const IID_DESCRIPTOR_HEAP: Guid = guid(0x8efb_471d, 0x616c, 0x4f49, 0x90f7_127b_b763_fa51);
/// `ID3D12PipelineState`.
pub const IID_PIPELINE_STATE: Guid = guid(0x765a_30f3, 0xf624, 0x4c6f, 0xa828_ace9_4862_2445);
/// `ID3D12RootSignature`.
pub const IID_ROOT_SIGNATURE: Guid = guid(0xc54a_6b66, 0x72df, 0x4ee8, 0x8be5_a946_a142_9214);
/// `ID3D12Heap`.
pub const IID_HEAP: Guid = guid(0x6b3b_2502, 0x6e51, 0x45b3, 0x90ee_9884_265e_8df3);
/// `IBiscuitPresent`: project-owned (spec 19 C3), not a console or PC interface.
pub const IID_BISCUIT_PRESENT: Guid = guid(0x6b1f_3c2a, 0x9d4e, 0x4f7a, 0x8b21_5c0e_7d3a_9f14);

/// A COM interface of this frontend: its trap name, its slot count and the IIDs `QueryInterface` answers.
pub trait Interface: Send + Sync + Sized + 'static {
    /// Name in trap reports.
    const NAME: &'static str;
    /// Index into [`TRAP_NAMES`].
    const TRAP: usize;
    /// IIDs this object answers, `IUnknown` included.
    const IIDS: &'static [Guid];
    /// The vtable (built once, every slot not set by the implementation being a counting trap).
    fn vtable() -> &'static [usize];
    /// Called when the last reference goes. Default: drop now.
    fn last_release(obj: Box<Com<Self>>) {
        drop(obj);
    }
}

/// The header every COM object starts with, followed by its body. One cache line holds the header and the first 48
/// bytes of the body: an object keeps there what its hottest calls touch (spec 21 R6).
#[repr(C, align(64))]
pub struct Com<T> {
    vtbl: *const usize,
    refs: AtomicU32,
    /// The object's state.
    pub body: T,
}

// SAFETY: `vtbl` points at a leaked, immutable vtable; the body is `Send + Sync` (the `Interface` bound).
unsafe impl<T: Send + Sync> Send for Com<T> {}
// SAFETY: as above; the reference count is atomic.
unsafe impl<T: Send + Sync> Sync for Com<T> {}

impl<T: Interface> Com<T> {
    /// A new object with one reference, as a COM pointer.
    pub fn create(body: T) -> *mut c_void {
        Box::into_raw(Box::new(Self { vtbl: T::vtable().as_ptr(), refs: AtomicU32::new(1), body })).cast()
    }

    /// The object behind a COM pointer this frontend handed out, or `None` for null or a foreign vtable.
    ///
    /// # Safety
    /// `p` is null or a live COM object pointer the guest received from this process.
    pub unsafe fn from<'a>(p: *mut c_void) -> Option<&'a Self> {
        if p.is_null() {
            return None;
        }
        // SAFETY: caller contract: a live COM object starts with its vtable pointer.
        let vtbl = unsafe { *p.cast::<*const usize>() };
        if vtbl != T::vtable().as_ptr() {
            return None;
        }
        // SAFETY: the vtable identifies the type; the object is live (caller contract).
        Some(unsafe { &*p.cast::<Self>() })
    }

    /// As [`Com::from`], against a vtable the caller already holds: `table` is `T`'s table, or null while none was
    /// built (no `T` exists yet, so `p` is not one).
    ///
    /// # Safety
    /// As [`Com::from`].
    #[inline]
    pub unsafe fn from_table<'a>(p: *mut c_void, table: *const usize) -> Option<&'a Self> {
        // SAFETY: caller contract: a live COM object starts with its vtable pointer.
        if p.is_null() || table.is_null() || unsafe { *p.cast::<*const usize>() } != table {
            return None;
        }
        // SAFETY: the vtable identifies the type; the object is live (caller contract).
        Some(unsafe { &*p.cast::<Self>() })
    }

    /// Adds a reference and returns the COM pointer (for objects handed out again).
    pub fn add_ref(&self) -> *mut c_void {
        self.refs.fetch_add(1, Ordering::Relaxed);
        std::ptr::from_ref(self).cast_mut().cast()
    }

    /// The COM pointer of this object (no reference added).
    pub fn as_ptr(&self) -> *mut c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }

    /// Drops one reference held by this frontend (the counterpart of [`Com::add_ref`] on an internal holder).
    ///
    /// # Safety
    /// The caller owns one reference and does not use the object afterwards.
    pub unsafe fn release(&self) {
        if self.refs.fetch_sub(1, Ordering::AcqRel) == 1 {
            // SAFETY: the last reference: the object was created by `create` (a leaked box) and nobody else holds it.
            T::last_release(unsafe { Box::from_raw(std::ptr::from_ref(self).cast_mut()) });
        }
    }
}

/// `IUnknown::QueryInterface` for any [`Interface`].
///
/// # Safety
/// COM contract: `this` is an object of `T`'s vtable; `riid` is null or a GUID; `out` is null or writable.
pub unsafe extern "system" fn query_interface<T: Interface>(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is a writable pointer (COM contract).
    unsafe { *out = std::ptr::null_mut() };
    // SAFETY: COM contract: `this` is an object of this vtable.
    let (Some(obj), false) = (unsafe { Com::<T>::from(this) }, riid.is_null()) else { return E_POINTER };
    // SAFETY: `riid` is non-null and points at a GUID (COM contract).
    let iid = unsafe { *riid };
    if !T::IIDS.contains(&iid) {
        return E_NOINTERFACE;
    }
    // SAFETY: as above.
    unsafe { *out = obj.add_ref() };
    S_OK
}

/// `IUnknown::AddRef`.
///
/// # Safety
/// COM contract: `this` is null or a live object pointer.
pub unsafe extern "system" fn add_ref<T: Interface>(this: *mut c_void) -> u32 {
    // SAFETY: COM contract.
    match unsafe { Com::<T>::from(this) } {
        Some(o) => o.refs.fetch_add(1, Ordering::Relaxed) + 1,
        None => 0,
    }
}

/// `IUnknown::Release`.
///
/// # Safety
/// COM contract: `this` is null or a live object pointer whose reference the caller gives up.
pub unsafe extern "system" fn release<T: Interface>(this: *mut c_void) -> u32 {
    // SAFETY: COM contract.
    let Some(o) = (unsafe { Com::<T>::from(this) }) else { return 0 };
    let left = o.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; the object came from `create`.
        T::last_release(unsafe { Box::from_raw(this.cast::<Com<T>>()) });
    }
    left
}

/// Interface names of the trap reports, by [`Interface::TRAP`].
pub const TRAP_NAMES: [&str; 12] = [
    "ID3D12Device",
    "ID3D12CommandQueue",
    "ID3D12CommandAllocator",
    "ID3D12GraphicsCommandList",
    "ID3D12Resource",
    "ID3D12Fence",
    "ID3D12DescriptorHeap",
    "ID3D12PipelineState",
    "ID3D12RootSignature",
    "ID3D12Heap",
    "IBiscuitPresent",
    "reserved",
];

/// One unimplemented slot: reports `biscuit-com-trap` and exits with `TRAP_EXIT` (never returns into the guest).
extern "system" fn trap<const I: usize, const S: u16>() {
    diagnostics::unimplemented_slot(TRAP_NAMES[I], S)
}

macro_rules! trap_slots {
    ($i:ident; $($s:literal)*) => { [$(trap::<$i, $s> as *const () as usize),*] };
}

/// The 64 trap stubs of interface `I`.
fn traps<const I: usize>() -> [usize; 64] {
    trap_slots!(I; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42
        43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
}

/// Builds the vtable of `T`: `len` slots, `IUnknown` in 0 to 2, `set` slots, every other slot a trap.
pub fn build<T: Interface, const I: usize>(cell: &'static OnceLock<Box<[usize]>>, len: usize, set: &[(usize, usize)]) -> &'static [usize] {
    cell.get_or_init(|| {
        let mut v: Vec<usize> = traps::<I>()[..len].to_vec();
        v[0] = query_interface::<T> as *const () as usize;
        v[1] = add_ref::<T> as *const () as usize;
        v[2] = release::<T> as *const () as usize;
        for &(slot, f) in set {
            if let Some(s) = v.get_mut(slot) {
                *s = f;
            }
        }
        v.into_boxed_slice()
    })
}

/// IIDs of a device child: `IUnknown`, `ID3D12Object`, `ID3D12DeviceChild` and its own.
macro_rules! child_iids {
    ($($iid:expr),*) => { &[$crate::com::IID_IUNKNOWN, $crate::com::IID_OBJECT, $crate::com::IID_DEVICE_CHILD $(, $iid)*] };
}
pub(crate) use child_iids;

/// Writes a new object to a guest out-pointer after checking the IID, releasing it on a mismatch.
///
/// # Safety
/// `riid` is null or a GUID; `out` is null or writable.
pub unsafe fn hand_out<T: Interface>(obj: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    if out.is_null() {
        // A null out-pointer asks for validation only [A] PC: the object was created and is released again.
        // SAFETY: the creation reference.
        unsafe { release::<T>(obj) };
        return S_FALSE;
    }
    // SAFETY: caller contract.
    let hr = unsafe { query_interface::<T>(obj, riid, out) };
    // SAFETY: drop the creation reference; `out` holds its own on success.
    unsafe { release::<T>(obj) };
    hr
}
