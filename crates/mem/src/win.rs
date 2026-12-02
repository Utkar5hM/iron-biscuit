//! Win32 virtual-memory primitives for guest address windows (documented Win32 API; proven by `vkprobe e9`).
//!
//! - [`Window::reserve`] reserves one placeholder range inside address limits. Gate 2 decision 3: windows are
//!   reserved at process start, **before** the Vulkan device is created, so the driver cannot take the space.
//! - [`Section`] is pagefile-backed committed memory (`SEC_COMMIT`), never file-backed.
//! - [`Window::map`] / [`Window::unmap`] place a section range at a page-aligned window range and remove it,
//!   keeping the placeholder and coalescing it with free neighbours, so any free guest range can be remapped at any
//!   size. Part B drives these.

use crate::page::PAGE_SIZE;
use std::cell::RefCell;
use std::collections::BTreeSet;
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

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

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
            return Err(invalid("section size must be a non-zero multiple of 64 KiB"));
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
///
/// Between two mapped views (or a view and a window edge) the free range is normally **one** placeholder:
/// [`Window::map`] splits it around the new view; [`Window::unmap`] merges the freed view with its free neighbours
/// (`MEM_COALESCE_PLACEHOLDERS`), so a later view may span what earlier views split. When the OS refuses a merge, the
/// boundaries it left are recorded (`cuts`): the next map or the release retries the merge, and a view is only ever
/// placed inside one actual placeholder.
pub struct Window {
    base: u64,
    bytes: u64,
    /// Mapped views `(start, len)`, sorted by start, disjoint.
    views: RefCell<Vec<(u64, u64)>>,
    /// Placeholder boundaries inside free gaps that a failed coalesce left behind.
    cuts: RefCell<BTreeSet<u64>>,
}

// SAFETY: the window is an address range; the kernel calls on it are thread-safe. Callers serialise map/unmap, and
// the view list is never shared across threads (`Window` is not `Sync`).
unsafe impl Send for Window {}

impl Window {
    /// Reserves `bytes` (a multiple of 64 KiB) as one placeholder lying within `[lowest, highest]`.
    pub fn reserve(bytes: u64, lowest: u64, highest: u64) -> io::Result<Self> {
        if bytes == 0 || bytes % PAGE_SIZE != 0 {
            return Err(invalid("window size must be a non-zero multiple of 64 KiB"));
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
        if base.is_null() { Err(io::Error::last_os_error()) } else { Ok(Self { base: base as u64, bytes, views: RefCell::new(Vec::new()), cuts: RefCell::new(BTreeSet::new()) }) }
    }

    /// First address.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Size in bytes.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Number of mapped views.
    pub fn views(&self) -> usize {
        self.views.borrow().len()
    }

    fn check(&self, at: u64, bytes: u64) -> io::Result<()> {
        let inside = at >= self.base && bytes > 0 && at.checked_add(bytes).is_some_and(|end| end <= self.base + self.bytes);
        if inside && at % PAGE_SIZE == 0 && bytes % PAGE_SIZE == 0 { Ok(()) } else { Err(invalid("range is not 64 KiB-aligned inside the window")) }
    }

    /// The free gap (one placeholder) before position `i` of the sorted view list: from the end of view `i - 1` (or
    /// the base) to the start of view `i` (or the window end).
    fn gap(&self, views: &[(u64, u64)], i: usize) -> (u64, u64) {
        let start = i.checked_sub(1).and_then(|j| views.get(j)).map_or(self.base, |&(s, l)| s + l);
        let end = views.get(i).map_or(self.base + self.bytes, |&(s, _)| s);
        (start, end)
    }

    /// Merges the placeholders of `[start, end)` into one.
    ///
    /// # Safety
    /// `[start, end)` lies in the reservation and holds only placeholders, at least two.
    unsafe fn coalesce(start: u64, end: u64) -> io::Result<()> {
        // SAFETY: guaranteed by the caller.
        if unsafe { VirtualFree(start as *mut c_void, (end - start) as usize, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) } == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    /// Merges the free gap `[g0, g1)` into one placeholder when `cuts` records several there; on success its cuts are
    /// dropped, on failure they stay (the OS still holds those placeholders).
    ///
    /// # Safety
    /// `[g0, g1)` is a free gap of this window (placeholders only) and `cuts` its recorded boundaries.
    unsafe fn merge_gap(cuts: &mut BTreeSet<u64>, g0: u64, g1: u64) -> io::Result<()> {
        if g1 <= g0 + 1 || cuts.range(g0 + 1..g1).next().is_none() {
            return Ok(());
        }
        // SAFETY: guaranteed by the caller; at least one boundary lies inside.
        unsafe { Self::coalesce(g0, g1) }?;
        let inside: Vec<u64> = cuts.range(g0 + 1..g1).copied().collect();
        for c in inside {
            cuts.remove(&c);
        }
        Ok(())
    }

    /// Maps `bytes` of `section` from `section_offset` at window address `at`, read-write. The range must currently
    /// be free (never mapped, or unmapped with [`Window::unmap`]), whatever views it overlapped before.
    ///
    /// # Safety
    /// Nothing may hold a Rust reference into `[at, at + bytes)`; the caller serialises map/unmap on this window.
    pub unsafe fn map(&self, section: &Section, section_offset: u64, at: u64, bytes: u64) -> io::Result<()> {
        self.check(at, bytes)?;
        if section_offset % PAGE_SIZE != 0 || section_offset.checked_add(bytes).is_none_or(|end| end > section.bytes) {
            return Err(invalid("section range out of bounds"));
        }
        let mut views = self.views.borrow_mut();
        let i = views.partition_point(|&(s, _)| s < at);
        let (g0, g1) = self.gap(&views, i);
        if at < g0 || at + bytes > g1 {
            return Err(invalid("range overlaps a mapped view"));
        }
        let mut cuts = self.cuts.borrow_mut();
        // Retry a merge the OS refused earlier; on failure the view must fit one of the placeholders left.
        // SAFETY: `[g0, g1)` is a free gap; `cuts` records its boundaries.
        let _ = unsafe { Self::merge_gap(&mut cuts, g0, g1) };
        let p0 = cuts.range(..=at).next_back().copied().filter(|&c| c > g0).unwrap_or(g0);
        let p1 = cuts.range(at + 1..g1).next().copied().unwrap_or(g1);
        if at + bytes > p1 {
            return Err(io::Error::other("range spans placeholders the OS could not coalesce"));
        }
        let exact = at == p0 && at + bytes == p1;
        // Carve an exact placeholder for the view out of the placeholder `[p0, p1)`.
        // SAFETY: `[at, at + bytes)` lies inside the placeholder `[p0, p1)` of our reservation.
        if !exact && unsafe { VirtualFree(at as *mut c_void, bytes as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: replaces exactly that placeholder with a view of the section.
        let view = unsafe {
            MapViewOfFile3(section.handle, GetCurrentProcess(), at as *const c_void, section_offset, bytes as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, null_mut(), 0)
        };
        if view.Value.is_null() {
            let err = io::Error::last_os_error();
            // Merge the split placeholders back; if the OS refuses, record where they still meet.
            // SAFETY: nothing was mapped in `[p0, p1)`, which holds only the placeholders split above.
            if !exact && unsafe { Self::coalesce(p0, p1) }.is_err() {
                cuts.extend([at, at + bytes].into_iter().filter(|&c| p0 < c && c < p1));
            }
            return Err(err);
        }
        views.insert(i, (at, bytes));
        Ok(())
    }

    /// Unmaps the view starting at `at`, leaving a placeholder merged with its free neighbours.
    ///
    /// # Safety
    /// `at` is the start of a view mapped by [`Window::map`]; nothing holds a Rust reference into it, and no GPU
    /// import of that view is still in use.
    pub unsafe fn unmap(&self, at: u64) -> io::Result<()> {
        self.check(at, PAGE_SIZE)?;
        let mut views = self.views.borrow_mut();
        let i = views.binary_search_by_key(&at, |&(s, _)| s).map_err(|_| invalid("no view starts at this address"))?;
        let (start, len) = views[i];
        // SAFETY: a view we mapped (it is in the list); the caller guarantees nothing uses it.
        if unsafe { UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: start as *mut c_void }, MEM_PRESERVE_PLACEHOLDER) } == 0 {
            return Err(io::Error::last_os_error());
        }
        views.remove(i);
        let (g0, g1) = self.gap(&views, i);
        let mut cuts = self.cuts.borrow_mut();
        cuts.extend([start, start + len].into_iter().filter(|&c| g0 < c && c < g1));
        // SAFETY: the gap is the freed view plus its free neighbours: placeholders only, inside our reservation, with
        // every boundary between them recorded just above or by an earlier failed merge.
        unsafe { Self::merge_gap(&mut cuts, g0, g1) }
    }
}

impl Drop for Window {
    /// Unmaps every view still mapped (each unmap coalesces), retries any merge the OS refused, then releases every
    /// placeholder left (one, unless a merge still fails).
    fn drop(&mut self) {
        let starts: Vec<u64> = self.views.get_mut().iter().map(|&(s, _)| s).collect();
        for s in starts {
            // SAFETY: the window is being dropped, so nothing can reach its views any more; each is our mapping.
            let _ = unsafe { self.unmap(s) };
        }
        let (base, end, unmapped) = (self.base, self.base + self.bytes, self.views.get_mut().is_empty());
        let cuts = self.cuts.get_mut();
        if unmapped {
            // SAFETY: no view is left, so the whole window is one free gap whose boundaries `cuts` records.
            let _ = unsafe { Self::merge_gap(cuts, base, end) };
        }
        for p in std::iter::once(base).chain(cuts.iter().copied()) {
            // SAFETY: each is the start of a placeholder of our reservation (or of a view whose unmap failed, which the
            // release refuses, leaving the address space reserved: safe).
            unsafe { VirtualFree(p as *mut c_void, 0, MEM_RELEASE) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K64: u64 = PAGE_SIZE;

    /// Writes `v` at `addr` and reads it back through the mapping.
    ///
    /// # Safety
    /// `addr` lies in a mapped read-write view that no Rust reference covers.
    unsafe fn poke(addr: u64, v: u32) -> u32 {
        let p = addr as *mut u32;
        // SAFETY: guaranteed by the caller; 64 KiB-aligned.
        unsafe {
            p.write_volatile(v);
            p.read_volatile()
        }
    }

    #[test]
    fn remap_over_coalesced_placeholders() -> io::Result<()> {
        let w = Window::reserve(4 * K64, 1 << 32, (1 << 40) - 1)?;
        let sec = Section::new(4 * K64)?;
        let b = w.base();
        // SAFETY: test-owned window, single thread, no references into it.
        unsafe {
            w.map(&sec, 0, b, K64)?;
            w.unmap(b)?;
            // P1-10: 128 KiB over the placeholder a 64 KiB view left behind.
            w.map(&sec, 0, b, 2 * K64)?;
            assert_eq!(poke(b + K64, 7), 7);
            assert!(w.map(&sec, 0, b + K64, K64).is_err(), "overlaps a view");
            w.map(&sec, 2 * K64, b + 3 * K64, K64)?;
            w.map(&sec, 3 * K64, b + 2 * K64, K64)?;
            assert_eq!(w.views(), 3);
            w.unmap(b + 2 * K64)?;
            w.unmap(b)?;
            assert!(w.unmap(b + K64).is_err(), "not a view start");
            // Three placeholders' worth (two freed views) as one view.
            w.map(&sec, 0, b, 3 * K64)?;
            assert_eq!(poke(b + 2 * K64, 9), 9);
            w.unmap(b + 3 * K64)?;
            w.unmap(b)?;
            w.map(&sec, 0, b, 4 * K64)?;
        }
        // Dropped with a view still mapped: Drop unmaps and releases it.
        Ok(())
    }

    /// A free gap the OS still holds as several placeholders (a refused merge, recorded in `cuts`): the next map
    /// retries the merge before carving, so a view spanning the whole gap maps instead of failing on the boundaries.
    #[test]
    fn map_retries_refused_coalesce() -> io::Result<()> {
        let w = Window::reserve(4 * K64, 1 << 32, (1 << 40) - 1)?;
        let sec = Section::new(4 * K64)?;
        let b = w.base();
        // SAFETY: test-owned window, single thread; splits the reservation's placeholder as a refused merge leaves it.
        if unsafe { VirtualFree((b + K64) as *mut c_void, K64 as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
            return Err(io::Error::last_os_error());
        }
        w.cuts.borrow_mut().extend([b + K64, b + 2 * K64]);
        // SAFETY: as above.
        unsafe {
            w.map(&sec, 0, b, 4 * K64)?;
            assert!(w.cuts.borrow().is_empty(), "merged before the map");
            assert_eq!(poke(b + 3 * K64, 5), 5);
            w.unmap(b)?;
            w.map(&sec, 0, b + K64, 2 * K64)?;
        }
        Ok(())
    }
}
