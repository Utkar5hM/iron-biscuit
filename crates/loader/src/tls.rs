//! Static TLS through a data-only donor DLL (spec 17 §4.2 T1) [A PE/COFF `.tls`; Win32 `LoadLibraryExW`].
//!
//! Windows owns each thread's static TLS vector (the pointer at `TEB + 0x58` on x64 [A PE/COFF]); the loader never
//! reads or writes it. For a guest with a TLS template it writes a tiny PE32+ DLL to the scratch directory: no code, no
//! entry point, no imports, one read-write section holding an `IMAGE_TLS_DIRECTORY64`, the index slot, an empty
//! callback list, the base relocations of the four directory VAs, and the guest's relocated template. Loading it by
//! full path makes Windows assign a static TLS index and build (and later free) the block of every existing and future
//! thread [A, Vista and later]. The loader then copies the index into the guest's `AddressOfIndex`.
//!
//! Layout of the donor (all offsets constant except the template's end):
//!
//! | File | RVA | Content |
//! |---|---|---|
//! | `0x000` | `0x0000` | DOS header (`e_lfanew = 0x40`), `PE\0\0`, COFF header, PE32+ optional header, one section header |
//! | `0x200` | `0x1000` | TLS directory (40 bytes) |
//! | `0x228` | `0x1028` | index (`u32`, written by Windows) |
//! | `0x230` | `0x1030` | callback list: one NULL VA |
//! | `0x238` | `0x1038` | relocation block: page `0x1000`, four `DIR64` entries for the directory VAs |
//! | `0x248` | `0x1048` | empty import directory: one all-zero terminator descriptor (20 bytes) |
//! | `0x260` | `0x1060` | template: the guest's raw bytes, then its zero fill written out as zero bytes |
//!
//! **T0 finding [M], Windows 11 26200:** the loader assigns no TLS index (and leaves `AddressOfIndex` untouched) for
//! a DLL whose import directory entry is absent, entry point or not. A present import directory holding only the
//! terminator is enough, so the donor still imports nothing. Windows also sizes and fills each thread's block from
//! `EndAddressOfRawData - StartAddressOfRawData` alone (bytes past it are foreign heap), so the donor's raw data
//! carries the zero fill explicitly and its `SizeOfZeroFill` is 0.

use crate::LoadError;
use std::ffi::c_void;
use std::io::Write as _;
use std::os::windows::ffi::OsStrExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, ERROR_FILE_EXISTS, FreeLibrary, GetLastError};
use windows_sys::Win32::System::LibraryLoader::LoadLibraryExW;

const IMAGE_BASE: u64 = 0x1_8000_0000;
const FILE_ALIGN: u32 = 0x200;
const SECT_ALIGN: u32 = 0x1000;
const SECT_RVA: u32 = 0x1000;
const HEADERS: usize = 0x200;
const LFANEW: usize = 0x40;
const OPT: usize = LFANEW + 4 + 20;
const OPT_SIZE: usize = 240;
const SECTION_HDR: usize = OPT + OPT_SIZE;
const OFF_DIR: u32 = 0x00;
const OFF_INDEX: u32 = 0x28;
const OFF_CALLBACKS: u32 = 0x30;
const OFF_RELOC: u32 = 0x38;
const RELOC_SIZE: u32 = 8 + 4 * 2;
const OFF_IMPORTS: u32 = 0x48;
const OFF_TEMPLATE: u32 = 0x60;
/// `IMAGE_SCN_ALIGN_*` bits of a section or TLS `Characteristics` field.
pub(crate) const ALIGN_MASK: u32 = 0x00F0_0000;
/// Largest template the donor carries (the donor is one section well under any loader limit).
const MAX_TEMPLATE: u64 = 1 << 30;

/// A loaded donor DLL and its file; [`Donor::release`] (or `Drop`) unloads it and deletes the file.
#[derive(Debug)]
pub(crate) struct Donor {
    module: usize,
    path: PathBuf,
    index: u32,
}

impl Donor {
    /// Writes `biscuit-tls-<pid>-<n>.dll` into `dir` (`CREATE_NEW`) and loads it by full path.
    ///
    /// `characteristics` keeps only the guest directory's alignment bits.
    pub(crate) fn create(dir: &Path, n: &AtomicU32, template: &[u8], zero_fill: u32, characteristics: u32) -> Result<Self, LoadError> {
        if template.len() as u64 + u64::from(zero_fill) > MAX_TEMPLATE {
            return Err(LoadError::BadTls("template larger than 1 GiB"));
        }
        let image = image(template, zero_fill, characteristics & ALIGN_MASK);
        let pid = std::process::id();
        let path = loop {
            let path = dir.join(format!("biscuit-tls-{pid}-{}.dll", n.fetch_add(1, Ordering::Relaxed)));
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    let wrote = file.write_all(&image).and_then(|()| file.sync_all());
                    drop(file);
                    if let Err(e) = wrote {
                        let _ = std::fs::remove_file(&path);
                        return Err(LoadError::TlsDonor(os_code(&e)));
                    }
                    break path;
                }
                Err(e) if matches!(e.raw_os_error(), Some(c) if c as u32 == ERROR_FILE_EXISTS || c as u32 == ERROR_ALREADY_EXISTS) => {}
                Err(e) => return Err(LoadError::TlsDonor(os_code(&e))),
            }
        };
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` is a NUL-terminated full path to the file we just wrote; no search path is involved.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0) };
        if module.is_null() {
            // SAFETY: plain thread-local error query.
            let code = unsafe { GetLastError() };
            let _ = std::fs::remove_file(&path);
            return Err(LoadError::TlsDonor(code));
        }
        // SAFETY: the donor is mapped as an image of at least `SECT_RVA + OFF_TEMPLATE` bytes and Windows wrote the
        // assigned index into `AddressOfIndex` (rebased with the image) during the load.
        let index = unsafe { std::ptr::read_volatile((module as usize + (SECT_RVA + OFF_INDEX) as usize) as *const u32) };
        if index == u32::MAX {
            // The sentinel survived: Windows assigned no index. Never hand back a guess (index 0 is the host's own).
            // SAFETY: our own module handle from the `LoadLibraryExW` above, freed exactly once.
            unsafe { FreeLibrary(module) };
            let _ = std::fs::remove_file(&path);
            return Err(LoadError::TlsDonor(0));
        }
        Ok(Self { module: module as usize, path, index })
    }

    /// The static TLS index Windows assigned.
    pub(crate) fn index(&self) -> u32 {
        self.index
    }

    /// Unloads the donor (Windows frees every thread's block) and deletes its file. Idempotent.
    pub(crate) fn release(&mut self) -> Result<(), LoadError> {
        if self.module != 0 {
            // SAFETY: our own module handle from `LoadLibraryExW`, freed exactly once (zeroed below).
            let ok = unsafe { FreeLibrary(self.module as *mut c_void) };
            self.module = 0;
            if ok == 0 {
                // SAFETY: plain thread-local error query.
                return Err(LoadError::TlsDonor(unsafe { GetLastError() }));
            }
        }
        if !self.path.as_os_str().is_empty() {
            let path = std::mem::take(&mut self.path);
            if let Err(e) = std::fs::remove_file(&path) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    return Err(LoadError::TlsDonor(os_code(&e)));
                }
            }
        }
        Ok(())
    }
}

impl Drop for Donor {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

fn os_code(e: &std::io::Error) -> u32 {
    e.raw_os_error().map_or(u32::MAX, |c| c as u32)
}

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}
fn align(v: u32, a: u32) -> u32 {
    v.div_ceil(a) * a
}

/// The donor file bytes (layout in the module docs). Sizes are bounded by `MAX_TEMPLATE`, so `u32` math is exact.
fn image(template: &[u8], zero_fill: u32, align_bits: u32) -> Vec<u8> {
    let block = template.len() as u32 + zero_fill;
    let raw = OFF_TEMPLATE + block;
    let raw_size = align(raw, FILE_ALIGN);
    let size_of_image = SECT_RVA + align(raw, SECT_ALIGN);
    let mut b = vec![0u8; HEADERS + raw_size as usize];
    // DOS header: `MZ` and `e_lfanew`.
    b[0..2].copy_from_slice(b"MZ");
    put32(&mut b, 0x3C, LFANEW as u32);
    b[LFANEW..LFANEW + 4].copy_from_slice(b"PE\0\0");
    // COFF header: AMD64, one section, PE32+ optional header; EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DLL.
    let coff = LFANEW + 4;
    put16(&mut b, coff, 0x8664);
    put16(&mut b, coff + 2, 1);
    put16(&mut b, coff + 16, OPT_SIZE as u16);
    put16(&mut b, coff + 18, 0x0002 | 0x0020 | 0x2000);
    // Optional header (PE32+). No code, entry point 0.
    put16(&mut b, OPT, 0x20B);
    put32(&mut b, OPT + 8, raw_size); // SizeOfInitializedData
    put64(&mut b, OPT + 24, IMAGE_BASE);
    put32(&mut b, OPT + 32, SECT_ALIGN);
    put32(&mut b, OPT + 36, FILE_ALIGN);
    put16(&mut b, OPT + 40, 6); // MajorOperatingSystemVersion
    put16(&mut b, OPT + 48, 6); // MajorSubsystemVersion
    put32(&mut b, OPT + 56, size_of_image);
    put32(&mut b, OPT + 60, HEADERS as u32);
    put16(&mut b, OPT + 68, 3); // IMAGE_SUBSYSTEM_WINDOWS_CUI
    put16(&mut b, OPT + 70, 0x0020 | 0x0040 | 0x0100); // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT
    put64(&mut b, OPT + 72, 0x10_0000);
    put64(&mut b, OPT + 80, 0x1000);
    put64(&mut b, OPT + 88, 0x10_0000);
    put64(&mut b, OPT + 96, 0x1000);
    put32(&mut b, OPT + 108, 16); // NumberOfRvaAndSizes
    let dir = |i: usize| OPT + 112 + 8 * i;
    put32(&mut b, dir(1), SECT_RVA + OFF_IMPORTS);
    put32(&mut b, dir(1) + 4, 20);
    put32(&mut b, dir(5), SECT_RVA + OFF_RELOC);
    put32(&mut b, dir(5) + 4, RELOC_SIZE);
    put32(&mut b, dir(9), SECT_RVA + OFF_DIR);
    put32(&mut b, dir(9) + 4, 40);
    // Section header `.tls`: initialised data, read-write.
    b[SECTION_HDR..SECTION_HDR + 4].copy_from_slice(b".tls");
    put32(&mut b, SECTION_HDR + 8, raw);
    put32(&mut b, SECTION_HDR + 12, SECT_RVA);
    put32(&mut b, SECTION_HDR + 16, raw_size);
    put32(&mut b, SECTION_HDR + 20, HEADERS as u32);
    put32(&mut b, SECTION_HDR + 36, 0x0000_0040 | 0x4000_0000 | 0x8000_0000);
    // Section body.
    let s = HEADERS;
    let va = |off: u32| IMAGE_BASE + u64::from(SECT_RVA + off);
    put64(&mut b, s + OFF_DIR as usize, va(OFF_TEMPLATE));
    put64(&mut b, s + OFF_DIR as usize + 8, va(OFF_TEMPLATE) + u64::from(block));
    put64(&mut b, s + OFF_DIR as usize + 16, va(OFF_INDEX));
    put64(&mut b, s + OFF_DIR as usize + 24, va(OFF_CALLBACKS));
    put32(&mut b, s + OFF_DIR as usize + 36, align_bits);
    // Index slot: a sentinel Windows overwrites when it assigns the index, so a load that assigned none is detected.
    put32(&mut b, s + OFF_INDEX as usize, u32::MAX);
    // Callback list, import terminator, `SizeOfZeroFill` and the zero fill stay zero. Relocations: IMAGE_REL_BASED_DIR64 (10) for the four VAs.
    let r = s + OFF_RELOC as usize;
    put32(&mut b, r, SECT_RVA);
    put32(&mut b, r + 4, RELOC_SIZE);
    for k in 0..4u16 {
        put16(&mut b, r + 8 + 2 * k as usize, (10 << 12) | (OFF_DIR as u16 + 8 * k));
    }
    let t = s + OFF_TEMPLATE as usize;
    b[t..t + template.len()].copy_from_slice(template);
    b
}

#[cfg(test)]
mod tests {
    //! T0 proof (spec 17 §4.2) [M]: Windows accepts the data-only donor, assigns a static TLS index and builds the
    //! block on a thread that existed before the load and on a thread created after it.

    use super::*;
    use std::sync::mpsc;

    const TEMPLATE: &[u8] = b"biscuit-tls-template-01!";
    const ZERO_FILL: u32 = 40;

    /// The calling thread's static TLS block for `index` (`TEB + 0x58` holds the TLS vector [A PE/COFF `.tls`]).
    fn block(index: u32) -> Result<*mut u8, String> {
        let vector: *const *mut u8;
        // SAFETY: reads the current thread's TEB field through `gs`; no memory is written.
        unsafe { core::arch::asm!("mov {}, qword ptr gs:[0x58]", out(reg) vector, options(nostack, readonly, preserves_flags)) };
        if vector.is_null() {
            return Err("thread has no static TLS vector".into());
        }
        // SAFETY: Windows sized this thread's vector to cover every assigned static index, `index` included.
        Ok(unsafe { *vector.add(index as usize) })
    }

    /// Checks the block is a fresh copy of the template plus zero fill, then dirties it.
    fn check_and_dirty(index: u32) -> Result<(), String> {
        let p = block(index)?;
        if p.is_null() {
            return Err("null TLS block".into());
        }
        let len = TEMPLATE.len() + ZERO_FILL as usize;
        // SAFETY: Windows allocated `len` bytes for this thread's block of the donor.
        let bytes = unsafe { std::slice::from_raw_parts_mut(p, len) };
        if &bytes[..TEMPLATE.len()] != TEMPLATE || bytes[TEMPLATE.len()..].iter().any(|b| *b != 0) {
            return Err(format!("block not initialised: {bytes:02x?}"));
        }
        bytes.fill(0xEE);
        Ok(())
    }

    #[test]
    fn t0_donor_dll_static_tls() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("biscuit-t0-{}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let (go_tx, go_rx) = mpsc::channel::<u32>();
        let before = std::thread::spawn(move || go_rx.recv().map_err(|e| e.to_string()).and_then(check_and_dirty));

        let n = AtomicU32::new(0);
        let mut donor = Donor::create(&dir, &n, TEMPLATE, ZERO_FILL, 0x0050_0000).map_err(|e| format!("donor: {e}"))?;
        let path = donor.path.clone();
        assert!(path.is_file());
        let index = donor.index();
        go_tx.send(index).map_err(|e| e.to_string())?;
        let pre = before.join().map_err(|_| "pre-existing thread panicked")?;
        let here = check_and_dirty(index);
        let after = std::thread::spawn(move || check_and_dirty(index)).join().map_err(|_| "new thread panicked")?;
        assert_eq!((pre, here, after), (Ok(()), Ok(()), Ok(())), "(thread before the load, loading thread, new thread)");

        donor.release().map_err(|e| format!("release: {e}"))?;
        assert!(!path.exists(), "donor file deleted");
        drop(donor);
        let _ = std::fs::remove_dir(&dir);
        println!("T0: donor TLS index {index}: pre-existing, loading and new threads initialised; donor unloaded and deleted");
        Ok(())
    }
}
