//! Win32 virtual-memory primitives for E9/E10 (documented Win32 API [A]).
//!
//! One pagefile-backed section, mapped as two views into a placeholder reservation whose end is below a chosen
//! limit (the guest's 2^40 rule): two CPU addresses, one physical page set.

use crate::Res;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_PRESERVE_PLACEHOLDER,
    MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
    MapViewOfFile3, MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    UnmapViewOfFile, VirtualAlloc, VirtualAlloc2, VirtualFree,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

fn last_error(what: &str) -> Box<dyn std::error::Error> {
    // SAFETY: no preconditions.
    format!("{what} failed (Win32 error {})", unsafe { GetLastError() }).into()
}

/// A section of `size` bytes viewed at two adjacent addresses.
pub struct Aliased {
    section: HANDLE,
    /// The two views; both are `size` bytes and alias the same physical pages.
    pub views: [*mut u8; 2],
}

impl Aliased {
    /// Creates the section and maps both views inside a reservation that ends at or below `highest`.
    pub fn new(size: usize, highest: u64) -> Res<Self> {
        let s = size as u64;
        // SAFETY: pagefile-backed section; closed in `Drop`.
        let section = unsafe {
            CreateFileMappingW(INVALID_HANDLE_VALUE, null(), PAGE_READWRITE | SEC_COMMIT, (s >> 32) as u32, s as u32, null())
        };
        if section.is_null() {
            return Err(last_error("CreateFileMappingW"));
        }
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: null_mut(),
            HighestEndingAddress: highest as *mut c_void,
            Alignment: 0,
        };
        // SAFETY: an all-zero MEM_EXTENDED_PARAMETER is valid; type and pointer are set below.
        let mut param: MEM_EXTENDED_PARAMETER = unsafe { std::mem::zeroed() };
        param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        param.Anonymous2.Pointer = (&raw mut req).cast();
        // SAFETY: `param` and `req` outlive the call; the reservation is replaced by views below.
        let base = unsafe {
            VirtualAlloc2(GetCurrentProcess(), null(), 2 * size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, &mut param, 1)
        };
        if base.is_null() {
            // SAFETY: the section handle is ours.
            unsafe { CloseHandle(section) };
            return Err(last_error("VirtualAlloc2 (placeholder below the limit)"));
        }
        // SAFETY: `base` is a 2*size placeholder; this splits it into two placeholders of `size`.
        if unsafe { VirtualFree(base, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
            return Err(last_error("VirtualFree (split placeholder)"));
        }
        let mut views = [null_mut(); 2];
        for (i, v) in views.iter_mut().enumerate() {
            // SAFETY: base + i*size is the start of a placeholder of exactly `size` bytes.
            let at = unsafe { base.cast::<u8>().add(i * size) };
            // SAFETY: maps the whole section over that placeholder.
            let view = unsafe {
                MapViewOfFile3(section, GetCurrentProcess(), at.cast(), 0, size, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, null_mut(), 0)
            };
            if view.Value.is_null() {
                return Err(last_error("MapViewOfFile3"));
            }
            *v = view.Value.cast();
        }
        Ok(Self { section, views })
    }
}

impl Drop for Aliased {
    fn drop(&mut self) {
        for v in self.views {
            // SAFETY: each view was mapped by `new` and nothing references it any more.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v.cast() }) };
        }
        // SAFETY: our handle.
        unsafe { CloseHandle(self.section) };
    }
}

/// Plain committed memory (`VirtualAlloc`), the control case for E9.
pub struct Plain(pub *mut u8);

impl Plain {
    /// Commits `size` bytes.
    pub fn new(size: usize) -> Res<Self> {
        // SAFETY: fresh allocation; released in `Drop`.
        let p = unsafe { VirtualAlloc(null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        if p.is_null() {
            return Err(last_error("VirtualAlloc"));
        }
        Ok(Self(p.cast()))
    }
}

impl Drop for Plain {
    fn drop(&mut self) {
        // SAFETY: allocated by `new`; nothing references it any more.
        unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
    }
}
