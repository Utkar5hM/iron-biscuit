//! K1: the memory shims of `kernelx.dll` (spec 17 §5.2). Each has the documented Win32 signature.
//!
//! Routing, decided before anything reaches the host:
//! - a placeholder reservation with no address, and the split, coalesce and release of placeholders inside the
//!   window, go to the installed engine;
//! - an unnamed pagefile `PAGE_READWRITE` section is an engine allocation, returned as a tagged pseudo-handle that
//!   is never a host handle; `MapViewOfFile3` over a placeholder and `UnmapViewOfFile2` with the placeholder kept
//!   are the engine's map and unmap;
//! - any other request that touches the window or a pseudo-handle is refused (`ERROR_NOT_SUPPORTED`, counted);
//! - the rest is forwarded to the host unchanged.

use super::refuse;
use crate::xmem::{MapReq, Phys, Xmem, XmemError, active_xmem};
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;
use windows_sys::Win32::Foundation::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_NOT_SUPPORTED, HANDLE,
    INVALID_HANDLE_VALUE, SetLastError,
};
use windows_sys::Win32::System::Memory as host;
use windows_sys::Win32::System::Memory::{
    MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE,
    SEC_COMMIT,
};

/// `VirtualFree` flag that merges adjacent placeholders (winnt.h `MEM_COALESCE_PLACEHOLDERS`).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
/// Upper half of every pseudo-handle. Kernel handles are small multiples of four, so no host handle has it.
const PHYS_TAG: usize = 0xB15C_417E;

fn encode(p: Phys) -> HANDLE {
    ((PHYS_TAG << 32) | p.id() as usize) as HANDLE
}

fn decode(h: HANDLE) -> Option<Phys> {
    (h as usize >> 32 == PHYS_TAG).then(|| Phys::from_id(h as usize as u32))
}

/// The engine, when `process` names this process (null or the current-process pseudo-handle).
fn engine(process: HANDLE) -> Option<Arc<Xmem>> {
    (process.is_null() || process as isize == -1).then(active_xmem).flatten()
}

fn fail(code: u32) {
    // SAFETY: sets the calling thread's last-error value; no other effect.
    unsafe { SetLastError(code) };
}

/// Sets the Win32 error for an engine refusal (the code the host gives for the same mistake, where it has one).
fn fail_with(e: XmemError) {
    fail(match e {
        XmemError::Unaligned | XmemError::BadConfig | XmemError::PhysRange => ERROR_INVALID_PARAMETER,
        XmemError::OutOfWindow | XmemError::NotPlaceholder | XmemError::NotView => ERROR_INVALID_ADDRESS,
        XmemError::NoSpace | XmemError::OutOfPhys | XmemError::OutOfPool => ERROR_NOT_ENOUGH_MEMORY,
        XmemError::BadPhys => ERROR_INVALID_HANDLE,
        XmemError::Host(code) => code,
        XmemError::AlreadyInstalled | XmemError::Injected => ERROR_NOT_SUPPORTED,
    });
}

/// `VirtualAlloc2`. `MEM_RESERVE | MEM_RESERVE_PLACEHOLDER` with no address reserves a guest placeholder in the
/// window, honouring one `MEM_ADDRESS_REQUIREMENTS` (alignment a power of two of at least 64 KiB; any free gap
/// inside its address limits is used).
///
/// # Safety
/// The Win32 contract of `VirtualAlloc2`: `params` points to `count` extended parameters.
#[allow(non_snake_case)]
pub(super) unsafe extern "system" fn VirtualAlloc2(
    process: HANDLE,
    base: *const c_void,
    size: usize,
    kind: u32,
    protect: u32,
    params: *mut MEM_EXTENDED_PARAMETER,
    count: u32,
) -> *mut c_void {
    let Some(x) = engine(process) else {
        // SAFETY: the guest's own arguments, forwarded unchanged.
        return unsafe { host::VirtualAlloc2(process, base, size, kind, protect, params, count) };
    };
    if kind & MEM_RESERVE_PLACEHOLDER == 0 || !base.is_null() {
        if !base.is_null() && x.touches(base as u64, size as u64) {
            refuse("VirtualAlloc2", base as u64, size as u64, kind);
            return null_mut();
        }
        // SAFETY: outside the window: the guest's own arguments, forwarded unchanged.
        return unsafe { host::VirtualAlloc2(process, base, size, kind, protect, params, count) };
    }
    let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: null_mut(), HighestEndingAddress: null_mut(), Alignment: 0 };
    let mut plain = kind == MEM_RESERVE | MEM_RESERVE_PLACEHOLDER && protect == PAGE_NOACCESS && (count == 0 || !params.is_null());
    for i in 0..if plain { count as usize } else { 0 } {
        // SAFETY: the caller passes `count` readable parameters at `params` (checked non-null above).
        let p = unsafe { params.add(i).read_unaligned() };
        // SAFETY: both unions are plain integers and pointers: every bit pattern is a valid value to read.
        let (ty, ptr) = unsafe { (p.Anonymous1._bitfield & 0xFF, p.Anonymous2.Pointer) };
        if ty != MemExtendedParameterAddressRequirements as u64 || ptr.is_null() {
            plain = false; // NUMA nodes, attribute flags (large pages), partitions: not served
            break;
        }
        // SAFETY: an address-requirements parameter points to one readable `MEM_ADDRESS_REQUIREMENTS`.
        req = unsafe { ptr.cast::<MEM_ADDRESS_REQUIREMENTS>().read_unaligned() };
    }
    if !plain {
        refuse("VirtualAlloc2", 0, size as u64, kind);
        return null_mut();
    }
    // A zero `HighestEndingAddress` means no upper limit.
    let (lowest, highest) = (req.LowestStartingAddress as u64, req.HighestEndingAddress as u64);
    match x.reserve_in(size as u64, req.Alignment as u64, lowest, if highest == 0 { u64::MAX } else { highest }) {
        Ok(at) => at as *mut c_void,
        Err(XmemError::OutOfWindow) => {
            // The caller's address limits lie outside the window: say so rather than break them.
            refuse("VirtualAlloc2", lowest, highest, kind);
            null_mut()
        }
        Err(e) => {
            fail_with(e);
            null_mut()
        }
    }
}

/// `VirtualAlloc`: private host memory. An address inside the window is refused.
///
/// # Safety
/// The Win32 contract of `VirtualAlloc`.
#[allow(non_snake_case)]
pub(super) unsafe extern "system" fn VirtualAlloc(base: *const c_void, size: usize, kind: u32, protect: u32) -> *mut c_void {
    if !base.is_null() && active_xmem().is_some_and(|x| x.touches(base as u64, size as u64)) {
        refuse("VirtualAlloc", base as u64, size as u64, kind);
        return null_mut();
    }
    // SAFETY: outside the window: the guest's own arguments, forwarded unchanged.
    unsafe { host::VirtualAlloc(base, size, kind, protect) }
}

/// `VirtualFree`. Inside the window: `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER` splits a guest placeholder,
/// `MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS` merges adjacent ones, `MEM_RELEASE` (size 0) releases one.
///
/// # Safety
/// The Win32 contract of `VirtualFree`.
#[allow(non_snake_case)]
pub(super) unsafe extern "system" fn VirtualFree(base: *mut c_void, size: usize, kind: u32) -> i32 {
    let (at, bytes) = (base as u64, size as u64);
    let Some(x) = active_xmem().filter(|x| x.touches(at, bytes)) else {
        // SAFETY: outside the window: the guest's own arguments, forwarded unchanged.
        return unsafe { host::VirtualFree(base, size, kind) };
    };
    let done = match kind {
        k if k == MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER => x.split(at, bytes),
        k if k == MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS => x.coalesce(at, bytes),
        MEM_RELEASE if size == 0 => x.release(at),
        MEM_RELEASE => Err(XmemError::Unaligned), // the host refuses a sized release the same way
        _ => {
            refuse("VirtualFree", at, bytes, kind); // decommit and anything else
            return 0;
        }
    };
    done.map_or_else(|e| { fail_with(e); 0 }, |()| 1)
}

/// `CreateFileMappingW`. An unnamed pagefile section with `PAGE_READWRITE` (committed) is an engine allocation and
/// returns a pseudo-handle; any other section is the host's.
///
/// # Safety
/// The Win32 contract of `CreateFileMappingW`.
#[allow(non_snake_case)]
pub(super) unsafe extern "system" fn CreateFileMappingW(
    file: HANDLE,
    attributes: *const c_void,
    protect: u32,
    size_high: u32,
    size_low: u32,
    name: *const u16,
) -> HANDLE {
    let ours = file == INVALID_HANDLE_VALUE && name.is_null() && (protect == PAGE_READWRITE || protect == PAGE_READWRITE | SEC_COMMIT);
    let Some(x) = active_xmem().filter(|_| ours) else {
        // SAFETY: not an engine allocation: the guest's own arguments, forwarded unchanged.
        return unsafe { host::CreateFileMappingW(file, attributes.cast(), protect, size_high, size_low, name) };
    };
    match x.alloc_phys(u64::from(size_high) << 32 | u64::from(size_low)) {
        Ok(p) => encode(p),
        Err(e) => {
            fail_with(e);
            null_mut()
        }
    }
}

/// `CloseHandle`. A pseudo-handle frees its allocation (the pages go with their last view); a host handle is the
/// host's.
///
/// # Safety
/// The Win32 contract of `CloseHandle`.
#[allow(non_snake_case)]
pub(super) unsafe extern "system" fn CloseHandle(handle: HANDLE) -> i32 {
    if let Some(closed) = super::file::close(handle) {
        return closed;
    }
    let Some(p) = decode(handle) else {
        // SAFETY: a host handle: forwarded unchanged.
        return unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
    };
    match active_xmem().map_or(Err(XmemError::BadPhys), |x| x.free_phys(p)) {
        Ok(()) => 1,
        Err(e) => {
            fail_with(e);
            0
        }
    }
}

/// `MapViewOfFile3`. A pseudo-handle maps read-write over exactly one guest placeholder
/// (`MEM_REPLACE_PLACEHOLDER`, `PAGE_READWRITE`); a host section may not enter the window.
///
/// # Safety
/// The Win32 contract of `MapViewOfFile3`.
#[allow(non_snake_case, clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn MapViewOfFile3(
    mapping: HANDLE,
    process: HANDLE,
    base: *const c_void,
    offset: u64,
    size: usize,
    kind: u32,
    protect: u32,
    params: *mut MEM_EXTENDED_PARAMETER,
    count: u32,
) -> *mut c_void {
    let (phys, at, bytes) = (decode(mapping), base as u64, size as u64);
    let x = active_xmem();
    let inside = !base.is_null() && x.as_ref().is_some_and(|x| x.touches(at, bytes));
    if phys.is_none() && !inside {
        // SAFETY: a host section outside the window: the guest's own arguments, forwarded unchanged.
        return unsafe { host::MapViewOfFile3(mapping, process, base, offset, size, kind, protect, params, count) }.Value;
    }
    let ours = process.is_null() || process as isize == -1;
    let (Some(phys), Some(x), true) = (phys, x, inside && ours && kind == MEM_REPLACE_PLACEHOLDER && protect == PAGE_READWRITE && count == 0) else {
        refuse("MapViewOfFile3", at, bytes, kind | protect);
        return null_mut();
    };
    match x.map(MapReq { phys, offset, at, bytes }) {
        Ok(()) => base.cast_mut(),
        Err(e) => {
            fail_with(e);
            null_mut()
        }
    }
}

/// `UnmapViewOfFile2`. Inside the window only `MEM_PRESERVE_PLACEHOLDER` is served: the view becomes one guest
/// placeholder again.
///
/// # Safety
/// The Win32 contract of `UnmapViewOfFile2`.
#[allow(non_snake_case)]
pub(super) unsafe extern "system" fn UnmapViewOfFile2(process: HANDLE, base: *mut c_void, flags: u32) -> i32 {
    let Some(x) = engine(process).filter(|x| x.touches(base as u64, 1)) else {
        // SAFETY: outside the window: the guest's own arguments, forwarded unchanged.
        return unsafe { host::UnmapViewOfFile2(process, MEMORY_MAPPED_VIEW_ADDRESS { Value: base }, flags) };
    };
    if flags != MEM_PRESERVE_PLACEHOLDER {
        refuse("UnmapViewOfFile2", base as u64, 0, flags);
        return 0;
    }
    x.unmap_guest(base as u64).map_or_else(|e| { fail_with(e); 0 }, |()| 1)
}
