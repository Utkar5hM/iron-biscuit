//! Win32 virtual-memory primitives for guest address windows (documented Win32 API; proven by `vkprobe e9`).
//!
//! - [`Window::reserve`] reserves one placeholder range inside address limits. Gate 2 decision 3: windows are
//!   reserved at process start, **before** the Vulkan device is created, so the driver cannot take the space.
//! - [`Section`] is pagefile-backed committed memory (`SEC_COMMIT`), never file-backed.
//! - [`Window::map`] / [`Window::unmap`] place a section range at a page-aligned window range and remove it,
//!   keeping the placeholder, so the same guest range can be remapped. Part B drives these.

use crate::page::PAGE_SIZE;
use std::ffi::c_void;
use std::io;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MEMORY_MAPPED_VIEW_ADDRESS, MEM_PRESERVE_PLACEHOLDER,
    MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    VirtualFree,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// `VirtualFree` flag that merges adjacent placeholders (winnt.h `MEM_COALESCE_PLACEHOLDERS`).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// A pagefile-backed, committed memory section: the physical pages behind one or more guest views.
pub struct Section {
    handle: HANDLE,
    bytes: u64,
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above; all operations through `&Section` are thread-safe kernel calls.
unsafe impl Sync for Section {}

impl Section {
    /// Creates a section of `bytes` (a multiple of 64 KiB).
    pub fn new(bytes: u64) -> io::Result<Self> {
        if bytes == 0 || bytes % PAGE_SIZE != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "section size must be a non-zero multiple of 64 KiB"));
        }
        // SAFETY: anonymous pagefile-backed section; the handle is closed in `Drop`.
        let handle = unsafe {
            CreateFileMappingW(INVALID_HANDLE_VALUE, null(), PAGE_READWRITE | SEC_COMMIT, (bytes >> 32) as u32, bytes as u32, null())
        };
        if handle.is_null() { Err(io::Error::last_os_error()) } else { Ok(Self { handle, bytes }) }
    }

    /// Size in bytes.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: our handle; mapped views keep the section alive in the kernel until unmapped.
        unsafe { CloseHandle(self.handle) };
    }
}

/// One reserved guest address window, made of placeholders and mapped views.
pub struct Window {
    base: u64,
    bytes: u64,
}

// SAFETY: the window is an address range; the kernel calls on it are thread-safe. Callers serialise map/unmap.
unsafe impl Send for Window {}

impl Window {
    /// Reserves `bytes` (a multiple of 64 KiB) as one placeholder lying within `[lowest, highest]`.
    pub fn reserve(bytes: u64, lowest: u64, highest: u64) -> io::Result<Self> {
        if bytes == 0 || bytes % PAGE_SIZE != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "window size must be a non-zero multiple of 64 KiB"));
        }
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: lowest as *mut c_void,
            HighestEndingAddress: highest as *mut c_void,
            Alignment: 0,
        };
        // SAFETY: an all-zero MEM_EXTENDED_PARAMETER is valid; its type and pointer are set next.
        let mut param: MEM_EXTENDED_PARAMETER = unsafe { std::mem::zeroed() };
        param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        param.Anonymous2.Pointer = (&raw mut req).cast();
        // SAFETY: `param` and `req` outlive the call; the reservation is released in `Drop`.
        let base = unsafe {
            VirtualAlloc2(GetCurrentProcess(), null(), bytes as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, &mut param, 1)
        };
        if base.is_null() { Err(io::Error::last_os_error()) } else { Ok(Self { base: base as u64, bytes }) }
    }

    /// First address.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Size in bytes.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn check(&self, at: u64, bytes: u64) -> io::Result<()> {
        let inside = at >= self.base && bytes > 0 && at.checked_add(bytes).is_some_and(|end| end <= self.base + self.bytes);
        if inside && at % PAGE_SIZE == 0 && bytes % PAGE_SIZE == 0 {
            Ok(())
        } else {
            Err(io::Error::new(io::ErrorKind::InvalidInput, "range is not 64 KiB-aligned inside the window"))
        }
    }

    /// Maps `bytes` of `section` from `section_offset` at window address `at`, read-write. The range must currently
    /// be placeholder (never mapped, or unmapped with [`Window::unmap`]).
    ///
    /// # Safety
    /// Nothing may hold a Rust reference into `[at, at + bytes)`; the caller serialises map/unmap on this window.
    pub unsafe fn map(&self, section: &Section, section_offset: u64, at: u64, bytes: u64) -> io::Result<()> {
        self.check(at, bytes)?;
        if section_offset % PAGE_SIZE != 0 || section_offset.checked_add(bytes).is_none_or(|end| end > section.bytes) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "section range out of bounds"));
        }
        // Carve an exact placeholder for the view (a no-op split when it already is one).
        // SAFETY: the range lies inside our reservation and is placeholder (caller).
        if unsafe { VirtualFree(at as *mut c_void, bytes as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
            let err = io::Error::last_os_error();
            // ERROR_INVALID_PARAMETER is returned when the range already is exactly one placeholder.
            if err.raw_os_error() != Some(87) {
                return Err(err);
            }
        }
        // SAFETY: replaces exactly that placeholder with a view of the section.
        let view = unsafe {
            MapViewOfFile3(section.handle, GetCurrentProcess(), at as *const c_void, section_offset, bytes as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, null_mut(), 0)
        };
        if view.Value.is_null() { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    /// Unmaps the view starting at `at`, leaving a placeholder in its place.
    ///
    /// # Safety
    /// `at` is the start of a view mapped by [`Window::map`]; nothing holds a Rust reference into it, and no GPU
    /// import of that view is still in use.
    pub unsafe fn unmap(&self, at: u64) -> io::Result<()> {
        self.check(at, PAGE_SIZE)?;
        // SAFETY: guaranteed by the caller.
        if unsafe { UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, MEM_PRESERVE_PLACEHOLDER) } == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}

impl Drop for Window {
    /// Precondition: every view was unmapped. Coalesces the placeholders, then releases the reservation.
    fn drop(&mut self) {
        // SAFETY: the range is our reservation and holds only placeholders (precondition). Failures leave the
        // address space reserved, which is safe.
        unsafe {
            VirtualFree(self.base as *mut c_void, self.bytes as usize, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS);
            VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
        }
    }
}
