//! Map, relocate, protect and register unwind data for one PE32+ image (spec 17 §4.1) [A PE/COFF; Win32].
//!
//! [`Image`] owns everything a load takes: the image reservation, the trampoline page run, the TLS donor and the
//! registered function table. A failed load drops the partly built `Image`, which releases all of it.

use crate::bind::SlotRange;
use crate::pe::{self, Headers};
use crate::process::{Process, installed};
use crate::tls::Donor;
use crate::{BasePolicy, LoadError, LoadOptions, LoadStats};
use std::ffi::c_void;
use std::time::Instant;
use windows_sys::Win32::Foundation::GetLastError;
use windows_sys::Win32::System::Diagnostics::Debug::{
    FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, RtlAddFunctionTable, RtlDeleteFunctionTable,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS,
    PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const SCN_DISCARDABLE: u32 = 0x0200_0000;
const SCN_EXECUTE: u32 = 0x2000_0000;
const SCN_READ: u32 = 0x4000_0000;
const SCN_WRITE: u32 = 0x8000_0000;
/// Allocation granularity: `VirtualAlloc` rounds a reservation address down to it.
const GRANULARITY: u64 = 0x1_0000;
const DLL_PROCESS_DETACH: u32 = 0;
const DLL_PROCESS_ATTACH: u32 = 1;

fn last_error() -> u32 {
    // SAFETY: plain thread-local error query.
    unsafe { GetLastError() }
}

/// One `VirtualAlloc` region, released with `VirtualFree(MEM_RELEASE)`.
#[derive(Debug)]
pub(crate) struct Region {
    ptr: usize,
    len: usize,
}

impl Region {
    /// Reserves and commits `len` read-write bytes at exactly `at` (or anywhere when `at == 0`).
    pub(crate) fn alloc(at: usize, len: usize) -> Result<Self, u32> {
        // SAFETY: a new private allocation; nothing else refers to it.
        let p = unsafe { VirtualAlloc(at as *const c_void, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        if p == 0 {
            return Err(last_error());
        }
        let r = Self { ptr: p, len };
        if at != 0 && p != at { Err(0) } else { Ok(r) }
    }

    /// Reserves `len` inaccessible bytes at exactly `at`: a blocker for `ForceRelocate`.
    fn block(at: usize, len: usize) -> Option<Self> {
        // SAFETY: a reservation only; it is never accessed and released on drop.
        let p = unsafe { VirtualAlloc(at as *const c_void, len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        (p != 0).then_some(Self { ptr: p, len })
    }

    pub(crate) fn ptr(&self) -> usize {
        self.ptr
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Idempotent release; returns the Win32 error of a refused `VirtualFree`.
    pub(crate) fn release(&mut self) -> Result<(), u32> {
        if self.ptr == 0 {
            return Ok(());
        }
        // SAFETY: our own region from `VirtualAlloc`, released once (zeroed below).
        let ok = unsafe { VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE) };
        self.ptr = 0;
        if ok == 0 { Err(last_error()) } else { Ok(()) }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

/// A loaded guest image. Dropping it releases everything [`Image::unload`] releases, ignoring errors.
#[derive(Debug)]
pub struct Image {
    region: Region,
    entry: usize,
    stats: LoadStats,
    callbacks: Vec<u64>,
    thunks: Option<Region>,
    donor: Option<Donor>,
    table: usize,
    /// Process-unique id given at registration (0 before).
    id: u64,
    /// Trampoline slot ids `(first, count)` this image owns in the process slot table.
    slots: SlotRange,
}

fn protection(chars: u32) -> PAGE_PROTECTION_FLAGS {
    if chars & SCN_DISCARDABLE != 0 {
        return PAGE_READONLY;
    }
    match (chars & SCN_EXECUTE != 0, chars & SCN_READ != 0, chars & SCN_WRITE != 0) {
        (true, _, true) => PAGE_EXECUTE_READWRITE,
        (true, true, false) => PAGE_EXECUTE_READ,
        (true, false, false) => PAGE_EXECUTE,
        (false, _, true) => PAGE_READWRITE,
        (false, true, false) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

/// Whether `[rva, rva + len)` lies inside one region that is readable under the protections the load applies.
fn readable(hdr: &Headers, rva: u32, len: u32) -> bool {
    let end = u64::from(rva) + u64::from(len);
    let first = hdr.sections.first().map_or(hdr.size_of_image, |s| s.va);
    if end <= u64::from(first) {
        return true; // the headers, mapped `PAGE_READONLY`
    }
    hdr.sections.iter().any(|s| {
        let limit = u64::from(s.va) + pe::align_up(u64::from(s.vsize), u64::from(hdr.section_alignment));
        rva >= s.va
            && end <= limit
            && matches!(protection(s.chars), PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE)
    })
}

fn reserve(hdr: &Headers, policy: BasePolicy) -> Result<Region, LoadError> {
    let len = hdr.size_of_image as usize;
    let preferred = hdr.image_base as usize;
    match policy {
        BasePolicy::Preferred => Region::alloc(preferred, len).or_else(|_| Region::alloc(0, len)).map_err(LoadError::Map),
        BasePolicy::ForceRelocate => {
            // Hold `ImageBase` (when it is a valid, free reservation address) so Windows cannot hand it back.
            let blocker = (hdr.image_base % GRANULARITY == 0).then(|| Region::block(preferred, len)).flatten();
            let r = Region::alloc(0, len).map_err(LoadError::Map)?;
            drop(blocker);
            if r.ptr() == preferred { Err(LoadError::Map(0)) } else { Ok(r) }
        }
        BasePolicy::At(at) if at % GRANULARITY != 0 || at == 0 => Err(LoadError::BadBase(at)),
        BasePolicy::At(at) => Region::alloc(at as usize, len).map_err(LoadError::Map),
    }
}

impl Image {
    /// Base address.
    pub fn base(&self) -> u64 {
        self.region.ptr() as u64
    }

    /// `SizeOfImage`.
    pub fn size(&self) -> u64 {
        self.region.len() as u64
    }

    /// Entry point address (`base + AddressOfEntryPoint`), or 0 when the image has none.
    pub fn entry(&self) -> usize {
        self.entry
    }

    /// Load timings and counts.
    pub fn stats(&self) -> LoadStats {
        self.stats
    }

    unsafe fn run_callbacks(&self, reason: u32) {
        for cb in &self.callbacks {
            // SAFETY: `cb` is a relocated TLS callback VA validated inside this image; the caller upholds the
            // `process_attach` / `process_detach` contract (image fully loaded, guest code allowed to run).
            let f: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = unsafe { std::mem::transmute(*cb as usize) };
            // SAFETY: as above; the TLS callback signature is `fn(base, reason, reserved)` [A PE/COFF].
            unsafe { f(self.region.ptr() as *mut c_void, reason, std::ptr::null_mut()) };
        }
    }

    /// Runs the TLS callbacks with `DLL_PROCESS_ATTACH` on the primary guest thread, before [`Image::entry`].
    /// Afterwards [`Process::thread_attach`] / [`Process::thread_detach`] include this image.
    ///
    /// # Safety
    /// Runs guest code: the image must be trusted to run in this process, and this is called once per image.
    pub unsafe fn process_attach(&self) {
        // SAFETY: forwarded caller contract.
        unsafe { self.run_callbacks(DLL_PROCESS_ATTACH) };
        if let Some(p) = installed() {
            // This thread got `DLL_PROCESS_ATTACH`; `thread_attach` on it must not add `DLL_THREAD_ATTACH`.
            Process::mark_thread_attached(self.id);
            p.set_attached(self.base(), true);
        }
    }

    /// Stops thread notifications for this image, then runs its TLS callbacks with `DLL_PROCESS_DETACH`.
    ///
    /// # Safety
    /// Runs guest code, after the guest stopped every other thread that runs its code.
    pub unsafe fn process_detach(&self) {
        if let Some(p) = installed() {
            p.set_attached(self.base(), false);
        }
        // SAFETY: forwarded caller contract.
        unsafe { self.run_callbacks(DLL_PROCESS_DETACH) };
    }

    /// Unregisters the image, deletes its function table, unloads and deletes its TLS donor, frees the image and its
    /// trampoline page. Everything is released even when one step fails; the first failure is returned.
    ///
    /// # Safety
    /// No thread may run, return into or hold a pointer into the image or its trampolines afterwards.
    pub unsafe fn unload(mut self) -> Result<(), LoadError> {
        self.release()
    }

    fn release(&mut self) -> Result<(), LoadError> {
        let mut first: Option<LoadError> = None;
        if let Some(p) = installed() {
            if self.id != 0 {
                p.unregister(self.base());
            }
            if self.slots.1 != 0 {
                p.release_slots(self.slots.0, self.slots.1);
            }
        }
        (self.id, self.slots) = (0, (0, 0));
        if self.table != 0 {
            // SAFETY: the table pointer we registered with `RtlAddFunctionTable` and still own.
            let ok = unsafe { RtlDeleteFunctionTable(self.table as *const IMAGE_RUNTIME_FUNCTION_ENTRY) };
            self.table = 0;
            if !ok {
                first.get_or_insert(LoadError::FunctionTable);
            }
        }
        if let Some(mut d) = self.donor.take() {
            if let Err(e) = d.release() {
                first.get_or_insert(e);
            }
        }
        if let Err(code) = self.region.release() {
            first.get_or_insert(LoadError::Unload(code));
        }
        if let Some(mut t) = self.thunks.take() {
            if let Err(code) = t.release() {
                first.get_or_insert(LoadError::Unload(code));
            }
        }
        first.map_or(Ok(()), Err)
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

impl Process {
    /// Maps, relocates, binds, gives static TLS to, protects and registers the unwind table of one PE32+ image.
    /// `name` is the guest's own module name for `GetModuleHandle*` / `LoadLibrary*`.
    pub fn load(&self, bytes: &[u8], name: &str, opts: &LoadOptions) -> Result<Image, LoadError> {
        let mut t = Instant::now();
        let mut lap = || {
            let now = Instant::now();
            let d = now - t;
            t = now;
            d
        };
        let hdr = pe::parse(bytes)?;
        let mut stats = LoadStats { sections: hdr.sections.len() as u32, ..LoadStats::default() };
        stats.validate = lap();

        let region = reserve(&hdr, opts.base)?;
        let base = region.ptr() as u64;
        let mut img = Image {
            region,
            entry: if hdr.entry == 0 { 0 } else { base as usize + hdr.entry as usize },
            stats,
            callbacks: Vec::new(),
            thunks: None,
            donor: None,
            table: 0,
            id: 0,
            slots: (0, 0),
        };
        // SAFETY: the region is ours, committed read-write, `SizeOfImage` bytes long, and nothing else refers to it
        // until the load returns; `mem` is not used after the protection step below.
        let mem = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, hdr.size_of_image as usize) };
        let soh = hdr.size_of_headers as usize;
        mem[..soh].copy_from_slice(&bytes[..soh]);
        for s in hdr.sections.iter().filter(|s| s.copied() != 0) {
            let (src, n) = (s.raw_ptr as usize, s.copied() as usize);
            mem[s.va as usize..s.va as usize + n].copy_from_slice(&bytes[src..src + n]);
        }
        img.stats.map = lap();

        let delta = base.wrapping_sub(hdr.image_base);
        // A displaced image needs a non-empty relocation directory (absent and empty both mean "cannot move").
        if delta != 0 && (hdr.characteristics & pe::RELOCS_STRIPPED != 0 || hdr.dirs[pe::DIR_RELOC].1 == 0) {
            return Err(LoadError::NotRelocatable);
        }
        img.stats.relocs = pe::relocate(mem, &hdr, delta)?;
        img.stats.reloc = lap();

        let (thunks, imports, slots) = self.bind_image(mem, &hdr)?;
        (img.thunks, img.slots) = (thunks, slots);
        (img.stats.imports, img.stats.trampolines) = (imports, u64::from(slots.1));
        img.stats.bind = lap();

        if let Some(tls) = pe::tls(mem, &hdr, base)? {
            img.callbacks = tls.callbacks;
            let template = &mem[tls.start as usize..tls.end as usize];
            if !template.is_empty() || tls.zero_fill != 0 {
                let d = Donor::create(self.scratch(), self.donor_counter(), template, tls.zero_fill, tls.chars)?;
                mem[tls.index as usize..tls.index as usize + 4].copy_from_slice(&d.index().to_le_bytes());
                img.donor = Some(d);
            }
        }
        img.stats.tls = lap();
        let pdata = pe::pdata(mem, &hdr, |rva, len| readable(&hdr, rva, len))?;
        img.stats.unwind = lap();

        let mut old: PAGE_PROTECTION_FLAGS = 0;
        let first = hdr.sections.first().map_or(hdr.size_of_image, |s| s.va) as usize;
        let ranges = std::iter::once((0usize, first, PAGE_READONLY)).chain(hdr.sections.iter().map(|s| {
            let len = pe::align_up(u64::from(s.vsize), u64::from(hdr.section_alignment)) as usize;
            (s.va as usize, len, protection(s.chars))
        }));
        for (at, len, prot) in ranges.filter(|r| r.1 != 0) {
            // SAFETY: `[at, at + len)` lies inside our image region (validated section layout).
            if unsafe { VirtualProtect((base as usize + at) as *const c_void, len, prot, &mut old) } == 0 {
                return Err(LoadError::Protect(last_error()));
            }
        }
        // SAFETY: flushes our own image range in the current process.
        unsafe { FlushInstructionCache(GetCurrentProcess(), base as *const c_void, hdr.size_of_image as usize) };
        img.stats.protect = lap();

        if let Some((rva, count)) = pdata {
            let table = (base as usize + rva as usize) as *const IMAGE_RUNTIME_FUNCTION_ENTRY;
            // SAFETY: `count` validated 12-byte entries inside the mapped image, which outlives the registration
            // (`release` deletes the table before freeing the image).
            if !unsafe { RtlAddFunctionTable(table, count, base) } {
                return Err(LoadError::FunctionTable);
            }
            img.table = table as usize;
        }
        img.stats.unwind += lap();

        img.id = self.register(name, base, img.size(), img.callbacks.clone());
        Ok(img)
    }
}
