//! Resolution (spec 17 §4.3): static IAT, eager delay imports and dynamic lookup through one table, plus the
//! interposed `GetProcAddress`, `GetModuleHandle*`, `LoadLibrary*` and `FreeLibrary` (N1) [A Win32].
//!
//! A guest string never reaches the host search path: System modules load by full System32 path with
//! `LOAD_LIBRARY_SEARCH_SYSTEM32`, shim modules are never looked up on the host, and every other name (forward-target
//! modules included) fails with `ERROR_MOD_NOT_FOUND`.

use crate::image::Region;
use crate::pe::{self, Headers, Mapped};
use crate::process::{Process, ShimRecord, installed, lock};
use crate::registry::{ExportKey, INTERPOSED, ModuleKind, Target};
use crate::{LoadError, trap};
use std::collections::HashMap;
use std::ffi::c_void;
use windows_sys::Win32::Foundation::{
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MOD_NOT_FOUND, ERROR_PROC_NOT_FOUND, SetLastError,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

/// Longest guest string the shims read (characters), NUL included.
const MAX_GUEST_STR: usize = 32 * 1024;

/// Trampoline slot ids `(first, count)` owned by one image.
pub(crate) type SlotRange = (u32, u32);

impl Process {
    /// Dynamic lookup of `dll!key` through the registry (N1 to N4). `None` means not covered; no slot is made.
    pub fn resolve(&self, dll: &str, key: &ExportKey) -> Option<usize> {
        interposed(key).or_else(|| self.resolve_canonical(&self.reg.canonical(dll)?, key))
    }

    fn resolve_canonical(&self, dll: &str, key: &ExportKey) -> Option<usize> {
        match (self.reg.kind(dll)?, self.reg.target(dll, key)) {
            (ModuleKind::ForwardTarget, _) | (ModuleKind::Shim, None) => None,
            (_, Some(Target::Shim(f))) => Some(*f),
            (_, Some(Target::Forward(sys, name))) => self.host_export(sys, &ExportKey::Name(name.clone())),
            (ModuleKind::System, None) => self.host_export(dll, key),
        }
    }

    /// N3: the host handle of the System or forward-target module `sys`, loaded once by full System32 path.
    fn host_module(&self, sys: &str) -> Option<usize> {
        let mut hosts = lock(&self.hosts);
        if let Some((_, h)) = hosts.iter().find(|(n, _)| &**n == sys) {
            return Some(*h);
        }
        let mut dir = [0u16; 512];
        // SAFETY: writes at most `dir.len()` UTF-16 units into our buffer.
        let n = unsafe { GetSystemDirectoryW(dir.as_mut_ptr(), dir.len() as u32) } as usize;
        if n == 0 || n >= dir.len() {
            return None;
        }
        let path: Vec<u16> = dir[..n].iter().copied().chain("\\".encode_utf16()).chain(sys.encode_utf16()).chain(Some(0)).collect();
        // SAFETY: a NUL-terminated absolute System32 path; dependencies are searched in System32 only.
        let h = unsafe { LoadLibraryExW(path.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) } as usize;
        if h == 0 {
            return None;
        }
        hosts.push((sys.into(), h));
        Some(h)
    }

    fn host_export(&self, sys: &str, key: &ExportKey) -> Option<usize> {
        let h = self.host_module(sys)?;
        let name: Vec<u8>;
        let ptr = match key {
            ExportKey::Ordinal(o) => usize::from(*o) as *const u8,
            ExportKey::Name(n) => {
                name = n.bytes().chain(Some(0)).collect();
                name.as_ptr()
            }
        };
        // SAFETY: `h` is a live host module we loaded; `ptr` is a NUL-terminated name or an ordinal below 0x10000.
        unsafe { GetProcAddress(h as *mut c_void, ptr) }.map(|f| f as usize)
    }

    /// The value a module-handle slot or `LoadLibrary*` / `GetModuleHandle*` gives for a canonical name (N6).
    fn module_handle(&self, canonical: &str) -> usize {
        match self.reg.kind(canonical) {
            Some(ModuleKind::Shim) => self.shim_handle(canonical),
            Some(ModuleKind::System) => self.host_module(canonical).unwrap_or(0),
            Some(ModuleKind::ForwardTarget) => 0,
            None => self.guest_base(Some(canonical)).unwrap_or(0) as usize,
        }
    }

    fn shim_handle(&self, canonical: &str) -> usize {
        self.shims.iter().find(|r| &*r.name == canonical).map_or(0, |r| r as *const _ as usize)
    }

    /// Binds every static and delay import of the mapped image `mem` (N5): covered imports get their address, the
    /// rest get trampoline slots, emitted and sealed before any IAT entry is written. Returns the trampoline run,
    /// the import count and the slot ids `(first, count)`, which the caller owns until it releases them.
    pub(crate) fn bind_image(&self, mem: &mut [u8], hdr: &Headers) -> Result<(Option<Region>, u64, SlotRange), LoadError> {
        let (imports, handles) = pe::imports(&Mapped(mem), hdr)?;
        let mut uncovered: Vec<(Box<str>, ExportKey)> = Vec::new();
        let mut index: HashMap<(Box<str>, ExportKey), usize> = HashMap::new();
        let mut bound: Vec<Result<usize, usize>> = Vec::with_capacity(imports.len());
        for imp in &imports {
            let canonical = self.reg.canonical(&imp.dll);
            let addr = interposed(&imp.key).or_else(|| canonical.as_deref().and_then(|c| self.resolve_canonical(c, &imp.key)));
            bound.push(match addr {
                Some(a) => Ok(a),
                None => {
                    let key = (canonical.unwrap_or_else(|| imp.dll.clone()), imp.key.clone());
                    let next = uncovered.len();
                    Err(*index.entry(key.clone()).or_insert_with(|| {
                        uncovered.push(key);
                        next
                    }))
                }
            });
        }
        let first = self.add_slots(&uncovered)?;
        let slots = (first, uncovered.len() as u32);
        let run = trap::emit(first, uncovered.len()).inspect_err(|_| self.release_slots(slots.0, slots.1))?;
        let run_base = run.as_ref().map_or(0, Region::ptr);
        for (imp, b) in imports.iter().zip(bound) {
            let v = b.unwrap_or_else(|slot| trap::slot_address(run_base, slot)) as u64;
            mem[imp.iat as usize..imp.iat as usize + 8].copy_from_slice(&v.to_le_bytes());
        }
        for h in &handles {
            let v = self.reg.canonical(&h.dll).map_or(0, |c| self.module_handle(&c)) as u64;
            mem[h.slot as usize..h.slot as usize + 8].copy_from_slice(&v.to_le_bytes());
        }
        Ok((run, imports.len() as u64, slots))
    }

    /// N6: `LoadLibrary*` / `GetModuleHandle*` by guest name (`None` = the primary guest image).
    fn handle_by_name(&self, name: Option<&str>) -> usize {
        match name {
            None => self.guest_base(None).unwrap_or(0) as usize,
            Some(n) => self.reg.canonical(n).map_or(0, |c| self.module_handle(&c)),
        }
    }

    /// The canonical module name behind a handle we gave out, and whether it is a shim module. Host handles of
    /// forward-target modules were never given out and are not recognized.
    fn module_of(&self, h: usize) -> Option<(Box<str>, bool)> {
        if let Some(r) = self.shims.iter().find(|r| std::ptr::from_ref::<ShimRecord>(r) as usize == h) {
            return Some((r.name.clone(), true));
        }
        let hosts = lock(&self.hosts);
        let system = hosts.iter().find(|(n, x)| *x == h && self.reg.kind(n) == Some(ModuleKind::System));
        system.map(|(n, _)| (n.clone(), false))
    }
}

impl Process {
    /// `GetModuleHandleEx(FROM_ADDRESS)`: a loaded guest image, a shim module record, or a System module we gave out;
    /// any other host module (the harness, a driver, a forward target) is never revealed. 0 when none matches.
    fn handle_from_address(&self, addr: usize) -> usize {
        if let Some(base) = self.guest_containing(addr as u64) {
            return base as usize;
        }
        if self.module_of(addr).is_some_and(|(_, shim)| shim) {
            return addr;
        }
        let mut host: *mut c_void = std::ptr::null_mut();
        let query = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        // SAFETY: an address query with no reference taken (no string reaches the host search path); `host` is our local.
        let ok = unsafe { GetModuleHandleExW(query, addr as *const u16, &mut host) };
        let h = host as usize;
        if ok != 0 && self.module_of(h).is_some() { h } else { 0 }
    }
}

/// N1: the loader's own function for an interposed name.
fn interposed(key: &ExportKey) -> Option<usize> {
    let ExportKey::Name(n) = key else { return None };
    let f: usize = match &**n {
        "GetProcAddress" => get_proc_address as *const () as usize,
        "GetModuleHandleA" => get_module_handle_a as *const () as usize,
        "GetModuleHandleW" => get_module_handle_w as *const () as usize,
        "GetModuleHandleExA" => get_module_handle_ex_a as *const () as usize,
        "GetModuleHandleExW" => get_module_handle_ex_w as *const () as usize,
        "LoadLibraryA" => load_library_a as *const () as usize,
        "LoadLibraryW" => load_library_w as *const () as usize,
        "LoadLibraryExA" => load_library_ex_a as *const () as usize,
        "LoadLibraryExW" => load_library_ex_w as *const () as usize,
        "FreeLibrary" => free_library as *const () as usize,
        _ => return None,
    };
    debug_assert!(INTERPOSED.contains(&&**n));
    Some(f)
}

fn fail<T>(code: u32, v: T) -> T {
    // SAFETY: plain thread-local error update.
    unsafe { SetLastError(code) };
    v
}

/// A NUL-terminated guest ANSI string (`Err` when longer than `MAX_GUEST_STR` or not UTF-8); `Ok(None)` for NULL.
///
/// # Safety
/// `p` is NULL or points to a readable NUL-terminated string.
unsafe fn read_a(p: *const u8) -> Result<Option<String>, ()> {
    if p.is_null() {
        return Ok(None);
    }
    let mut v = Vec::new();
    for i in 0..MAX_GUEST_STR {
        // SAFETY: caller contract; we stop at the first NUL.
        let c = unsafe { *p.add(i) };
        if c == 0 {
            return String::from_utf8(v).map(Some).map_err(|_| ());
        }
        v.push(c);
    }
    Err(())
}

/// As [`read_a`] for UTF-16.
///
/// # Safety
/// `p` is NULL or points to a readable NUL-terminated UTF-16 string.
unsafe fn read_w(p: *const u16) -> Result<Option<String>, ()> {
    if p.is_null() {
        return Ok(None);
    }
    let mut v = Vec::new();
    for i in 0..MAX_GUEST_STR {
        // SAFETY: caller contract; we stop at the first NUL.
        let c = unsafe { *p.add(i) };
        if c == 0 {
            return String::from_utf16(&v).map(Some).map_err(|_| ());
        }
        v.push(c);
    }
    Err(())
}

fn by_name(name: Result<Option<String>, ()>) -> usize {
    let (Some(p), Ok(name)) = (installed(), name) else { return fail(ERROR_MOD_NOT_FOUND, 0) };
    let h = p.handle_by_name(name.as_deref());
    if h == 0 { fail(ERROR_MOD_NOT_FOUND, 0) } else { h }
}

/// # Safety
/// Guest ABI: `name` is NULL or a NUL-terminated string.
unsafe extern "system" fn get_module_handle_a(name: *const u8) -> usize {
    // SAFETY: forwarded guest contract.
    by_name(unsafe { read_a(name) })
}

/// # Safety
/// Guest ABI: `name` is NULL or a NUL-terminated UTF-16 string.
unsafe extern "system" fn get_module_handle_w(name: *const u16) -> usize {
    // SAFETY: forwarded guest contract.
    by_name(unsafe { read_w(name) })
}

/// # Safety
/// Guest ABI: `name` is a NUL-terminated string.
unsafe extern "system" fn load_library_a(name: *const u8) -> usize {
    // SAFETY: forwarded guest contract.
    match unsafe { read_a(name) } {
        Ok(Some(n)) => by_name(Ok(Some(n))),
        _ => fail(ERROR_INVALID_PARAMETER, 0),
    }
}

/// # Safety
/// Guest ABI: `name` is a NUL-terminated UTF-16 string.
unsafe extern "system" fn load_library_w(name: *const u16) -> usize {
    // SAFETY: forwarded guest contract.
    match unsafe { read_w(name) } {
        Ok(Some(n)) => by_name(Ok(Some(n))),
        _ => fail(ERROR_INVALID_PARAMETER, 0),
    }
}

/// `hFile` and the flags are ignored: the name is resolved exactly as by `LoadLibraryA`.
///
/// # Safety
/// Guest ABI: `name` is a NUL-terminated string.
unsafe extern "system" fn load_library_ex_a(name: *const u8, _file: usize, _flags: u32) -> usize {
    // SAFETY: forwarded guest contract.
    unsafe { load_library_a(name) }
}

/// As [`load_library_ex_a`].
///
/// # Safety
/// Guest ABI: `name` is a NUL-terminated UTF-16 string.
unsafe extern "system" fn load_library_ex_w(name: *const u16, _file: usize, _flags: u32) -> usize {
    // SAFETY: forwarded guest contract.
    unsafe { load_library_w(name) }
}

/// # Safety
/// Guest ABI: `out` is writable; `name` is an address (`FROM_ADDRESS`), NULL or a NUL-terminated string.
unsafe fn handle_ex(flags: u32, name: Result<Option<String>, ()>, addr: usize, out: *mut usize) -> i32 {
    if out.is_null() {
        return fail(ERROR_INVALID_PARAMETER, 0);
    }
    let h = if flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS != 0 {
        installed().map_or(0, |p| p.handle_from_address(addr))
    } else {
        by_name(name)
    };
    // SAFETY: caller contract on `out`.
    unsafe { *out = h };
    if h == 0 { fail(ERROR_MOD_NOT_FOUND, 0) } else { 1 }
}

/// # Safety
/// Guest ABI, see [`handle_ex`].
unsafe extern "system" fn get_module_handle_ex_a(flags: u32, name: *const u8, out: *mut usize) -> i32 {
    // SAFETY: a string is read only when `FROM_ADDRESS` is clear (forwarded guest contract).
    let s = if flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS != 0 { Ok(None) } else { unsafe { read_a(name) } };
    // SAFETY: forwarded guest contract.
    unsafe { handle_ex(flags, s, name as usize, out) }
}

/// # Safety
/// Guest ABI, see [`handle_ex`].
unsafe extern "system" fn get_module_handle_ex_w(flags: u32, name: *const u16, out: *mut usize) -> i32 {
    // SAFETY: a string is read only when `FROM_ADDRESS` is clear (forwarded guest contract).
    let s = if flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS != 0 { Ok(None) } else { unsafe { read_w(name) } };
    // SAFETY: forwarded guest contract.
    unsafe { handle_ex(flags, s, name as usize, out) }
}

/// Handles we gave out stay valid for the life of the process: freeing one succeeds and does nothing.
unsafe extern "system" fn free_library(h: usize) -> i32 {
    let known = installed().is_some_and(|p| p.module_of(h).is_some() || p.guest_containing(h as u64) == Some(h as u64));
    if known { 1 } else { fail(ERROR_INVALID_HANDLE, 0) }
}

/// N6: the same table as static binding. A missing shim export returns NULL with `ERROR_PROC_NOT_FOUND` and counts
/// a logged probe.
///
/// # Safety
/// Guest ABI: `name` is an ordinal below `0x10000` or a NUL-terminated string.
unsafe extern "system" fn get_proc_address(h: usize, name: *const u8) -> usize {
    let Some(p) = installed() else { return fail(ERROR_MOD_NOT_FOUND, 0) };
    let key = if (name as usize) >> 16 == 0 {
        ExportKey::Ordinal(name as u16)
    } else {
        // SAFETY: forwarded guest contract.
        match unsafe { read_a(name) } {
            Ok(Some(n)) if !n.is_empty() => ExportKey::Name(n.into()),
            _ => return fail(ERROR_INVALID_PARAMETER, 0),
        }
    };
    let Some((dll, shim)) = p.module_of(h) else {
        let guest = h == 0 || p.guest_containing(h as u64) == Some(h as u64);
        return fail(if guest { ERROR_PROC_NOT_FOUND } else { ERROR_MOD_NOT_FOUND }, 0);
    };
    match p.resolve(&dll, &key) {
        Some(f) => f,
        None => {
            if shim {
                p.probe(&dll, &key);
            }
            fail(ERROR_PROC_NOT_FOUND, 0)
        }
    }
}
