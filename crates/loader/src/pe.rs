//! Bounds-checked PE32+ parsing [A PE/COFF] (spec 17 §4.1 steps 1, 3, 5; §4.2; §4.3 N5). Portable and safe.
//!
//! Every read goes through a checked slice; every failure is a typed [`LoadError`]. The same import walker runs
//! over a mapped image (RVA = offset) and over file bytes (RVA translated through the section table).

use crate::LoadError;
use crate::registry::ExportKey;

pub(crate) const DIR_IMPORT: usize = 1;
pub(crate) const DIR_EXCEPTION: usize = 3;
const DIR_SECURITY: usize = 4;
pub(crate) const DIR_RELOC: usize = 5;
pub(crate) const DIR_TLS: usize = 9;
pub(crate) const DIR_DELAY: usize = 13;
/// COFF `IMAGE_FILE_RELOCS_STRIPPED`.
pub(crate) const RELOCS_STRIPPED: u16 = 0x0001;
/// Section `IMAGE_SCN_MEM_DISCARDABLE` (mapped read-only) and `IMAGE_SCN_MEM_EXECUTE`.
pub(crate) const SCN_DISCARDABLE: u32 = 0x0200_0000;
pub(crate) const SCN_EXECUTE: u32 = 0x2000_0000;
const MAX_SECTIONS: usize = 96;
const MAX_DESCRIPTORS: usize = 1 << 14;
const MAX_THUNKS: usize = 1 << 16;
/// Imports across every static and delay descriptor: descriptors that share one thunk table cannot multiply it.
const MAX_TOTAL_IMPORTS: usize = 1 << 16;
const MAX_CALLBACKS: usize = 1 << 12;
/// Longest chain of indirect or chained unwind entries followed from one `.pdata` entry.
const MAX_UNWIND_CHAIN: usize = 32;
const UNW_FLAG_EHANDLER: u8 = 1;
const UNW_FLAG_UHANDLER: u8 = 2;
const UNW_FLAG_CHAININFO: u8 = 4;

/// One section header, `VirtualSize = 0` already replaced by `SizeOfRawData`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Section {
    pub va: u32,
    pub vsize: u32,
    pub raw_ptr: u32,
    pub raw_size: u32,
    pub chars: u32,
}

impl Section {
    /// Bytes copied from the file: `min(SizeOfRawData, VirtualSize)`.
    pub fn copied(&self) -> u32 {
        self.raw_size.min(self.vsize)
    }
}

/// Validated headers.
#[derive(Clone, Debug)]
pub(crate) struct Headers {
    pub image_base: u64,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub section_alignment: u32,
    pub entry: u32,
    pub characteristics: u16,
    /// `(rva, size)` of the 16 data directories; absent ones are `(0, 0)`.
    pub dirs: [(u32, u32); 16],
    pub sections: Vec<Section>,
}

fn get(b: &[u8], at: usize, n: usize) -> Result<&[u8], LoadError> {
    at.checked_add(n).and_then(|end| b.get(at..end)).ok_or(LoadError::Truncated(at))
}
fn u16_at(b: &[u8], at: usize) -> Result<u16, LoadError> {
    get(b, at, 2).map(|s| u16::from_le_bytes([s[0], s[1]]))
}
fn u32_at(b: &[u8], at: usize) -> Result<u32, LoadError> {
    get(b, at, 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn u64_at(b: &[u8], at: usize) -> Result<u64, LoadError> {
    get(b, at, 8).map(|s| u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}
pub(crate) fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// Step 1: validates the DOS, PE, COFF and optional headers, the section table and the data directories.
pub(crate) fn parse(b: &[u8]) -> Result<Headers, LoadError> {
    if b.len() < 64 || &b[..2] != b"MZ" {
        return Err(LoadError::BadDos);
    }
    let pe = u32_at(b, 0x3C)? as usize;
    if get(b, pe, 4).map_err(|_| LoadError::BadDos)? != b"PE\0\0" {
        return Err(LoadError::BadSignature);
    }
    let coff = pe + 4;
    let machine = u16_at(b, coff)?;
    if machine != 0x8664 {
        return Err(LoadError::BadMachine(machine));
    }
    let nsec = u16_at(b, coff + 2)? as usize;
    let opt_size = u16_at(b, coff + 16)? as usize;
    let characteristics = u16_at(b, coff + 18)?;
    let opt = coff + 20;
    let o = get(b, opt, opt_size)?;
    let magic = u16_at(o, 0).map_err(|_| LoadError::BadHeader("optional header too small"))?;
    if magic != 0x20B {
        return Err(LoadError::BadMagic(magic));
    }
    if opt_size < 112 {
        return Err(LoadError::BadHeader("optional header too small"));
    }
    let entry = u32_at(o, 16)?;
    let image_base = u64_at(o, 24)?;
    let section_alignment = u32_at(o, 32)?;
    let file_alignment = u32_at(o, 36)?;
    let size_of_image = u32_at(o, 56)?;
    let size_of_headers = u32_at(o, 60)?;
    let ndirs = (u32_at(o, 108)? as usize).min(16);
    if 112 + 8 * ndirs > opt_size {
        return Err(LoadError::BadHeader("data directories past the optional header"));
    }
    if !section_alignment.is_power_of_two() || section_alignment < 4096 {
        return Err(LoadError::BadHeader("SectionAlignment is not a power of two >= 4096"));
    }
    if !file_alignment.is_power_of_two() || file_alignment > section_alignment {
        return Err(LoadError::BadHeader("FileAlignment is not a power of two <= SectionAlignment"));
    }
    if size_of_image == 0 || size_of_image % section_alignment != 0 {
        return Err(LoadError::BadHeader("SizeOfImage is not a non-zero multiple of SectionAlignment"));
    }
    if size_of_headers == 0 || size_of_headers > size_of_image || size_of_headers as usize > b.len() {
        return Err(LoadError::BadHeader("SizeOfHeaders outside the file or the image"));
    }
    if entry >= size_of_image {
        return Err(LoadError::BadHeader("AddressOfEntryPoint outside the image"));
    }
    let table = opt + opt_size;
    if nsec > MAX_SECTIONS || table + 40 * nsec > size_of_headers as usize {
        return Err(LoadError::BadHeader("section table outside SizeOfHeaders"));
    }
    let mut sections = Vec::with_capacity(nsec);
    let mut next = u64::from(size_of_headers);
    for i in 0..nsec {
        let s = get(b, table + 40 * i, 40)?;
        let (vsize, va, raw_size, raw_ptr, chars) = (u32_at(s, 8)?, u32_at(s, 12)?, u32_at(s, 16)?, u32_at(s, 20)?, u32_at(s, 36)?);
        let vsize = if vsize == 0 { raw_size } else { vsize };
        let start = u64::from(va);
        let end = start + u64::from(vsize);
        let raw_end = u64::from(raw_ptr) + u64::from(raw_size);
        if va % section_alignment != 0 || start < next || end > u64::from(size_of_image) || (raw_size > 0 && raw_end > b.len() as u64) {
            return Err(LoadError::BadSection(i));
        }
        next = align_up(end, u64::from(section_alignment)).max(start + 1);
        sections.push(Section { va, vsize, raw_ptr, raw_size, chars });
    }
    // A non-zero entry is called: it lies in the file-backed part of a section the load maps executable (a discardable
    // one is read-only; the zero-filled tail past the copied bytes holds no code).
    let runs = |s: &Section| s.chars & (SCN_EXECUTE | SCN_DISCARDABLE) == SCN_EXECUTE && (s.va..s.va + s.copied()).contains(&entry);
    if entry != 0 && !sections.iter().any(runs) {
        return Err(LoadError::BadHeader("AddressOfEntryPoint outside an executable section"));
    }
    let mut dirs = [(0u32, 0u32); 16];
    for (i, d) in dirs.iter_mut().enumerate().take(ndirs) {
        let at = 112 + 8 * i;
        let (rva, size) = (u32_at(o, at)?, u32_at(o, at + 4)?);
        if i == DIR_SECURITY || (rva == 0 && size == 0) {
            continue; // the certificate table is a file offset, never mapped
        }
        if rva == 0 || u64::from(rva) + u64::from(size) > u64::from(size_of_image) {
            return Err(LoadError::BadDirectory(i));
        }
        *d = (rva, size);
    }
    Ok(Headers { image_base, size_of_image, size_of_headers, section_alignment, entry, characteristics, dirs, sections })
}

/// Read access by RVA.
pub(crate) trait View {
    /// The bytes from `rva` to the end of the region that contains it.
    fn tail(&self, rva: u32) -> Option<&[u8]>;
    fn at(&self, rva: u32, n: usize) -> Result<&[u8], LoadError> {
        self.tail(rva).and_then(|t| t.get(..n)).ok_or(LoadError::BadImport(rva))
    }
    fn u64(&self, rva: u32) -> Result<u64, LoadError> {
        self.at(rva, 8).and_then(|s| u64_at(s, 0))
    }
    /// A NUL-terminated, non-empty UTF-8 string.
    fn cstr(&self, rva: u32) -> Result<&str, LoadError> {
        let t = self.tail(rva).ok_or(LoadError::BadImport(rva))?;
        let n = t.iter().position(|c| *c == 0).ok_or(LoadError::BadImport(rva))?;
        std::str::from_utf8(&t[..n]).ok().filter(|s| !s.is_empty()).ok_or(LoadError::BadImport(rva))
    }
}

/// A mapped image: RVA = offset.
pub(crate) struct Mapped<'a>(pub &'a [u8]);

impl View for Mapped<'_> {
    fn tail(&self, rva: u32) -> Option<&[u8]> {
        self.0.get(rva as usize..)
    }
}

/// File bytes: RVA translated through the headers and the copied part of each section.
pub(crate) struct FileView<'a> {
    pub bytes: &'a [u8],
    pub hdr: &'a Headers,
}

impl View for FileView<'_> {
    fn tail(&self, rva: u32) -> Option<&[u8]> {
        if rva < self.hdr.size_of_headers {
            return self.bytes.get(rva as usize..self.hdr.size_of_headers as usize);
        }
        let s = self.hdr.sections.iter().find(|s| rva >= s.va && rva - s.va < s.copied())?;
        let start = s.raw_ptr as usize + (rva - s.va) as usize;
        self.bytes.get(start..s.raw_ptr as usize + s.copied() as usize)
    }
}

/// One import thunk.
#[derive(Clone, Debug)]
pub(crate) struct Import {
    pub dll: Box<str>,
    pub delay: bool,
    pub key: ExportKey,
    /// RVA of its address-table entry.
    pub iat: u32,
}

/// A delay descriptor's module-handle slot.
#[derive(Clone, Debug)]
pub(crate) struct DelayHandle {
    pub dll: Box<str>,
    pub slot: u32,
}

fn thunks(v: &impl View, dll: &str, delay: bool, lookup: u32, iat: u32, out: &mut Vec<Import>) -> Result<(), LoadError> {
    for k in 0..MAX_THUNKS as u32 {
        let at = lookup.checked_add(8 * k).ok_or(LoadError::BadImport(lookup))?;
        let e = v.u64(at)?;
        if e == 0 {
            return Ok(());
        }
        let key = if e >> 63 == 1 {
            ExportKey::Ordinal(e as u16)
        } else if e >> 31 != 0 {
            return Err(LoadError::BadImport(at));
        } else {
            let hint = e as u32;
            ExportKey::Name(v.cstr(hint.checked_add(2).ok_or(LoadError::BadImport(hint))?)?.into())
        };
        let slot = iat.checked_add(8 * k).ok_or(LoadError::BadImport(iat))?;
        v.at(slot, 8)?;
        if out.len() >= MAX_TOTAL_IMPORTS {
            return Err(LoadError::BadImport(at));
        }
        out.push(Import { dll: dll.into(), delay, key, iat: slot });
    }
    Err(LoadError::BadImport(lookup))
}

/// Descriptors that fit in a directory of `size` bytes, capped at `MAX_DESCRIPTORS`: the walk never reads past the
/// declared size, even when the zero terminator is missing.
fn descriptors(size: u32, each: u32) -> u32 {
    (size / each).min(MAX_DESCRIPTORS as u32)
}

/// N5: static imports (directory 1, 20-byte descriptors) and RVA-form delay imports (directory 13, 32 bytes).
pub(crate) fn imports(v: &impl View, hdr: &Headers) -> Result<(Vec<Import>, Vec<DelayHandle>), LoadError> {
    let mut out = Vec::new();
    let mut handles = Vec::new();
    let (rva, size) = hdr.dirs[DIR_IMPORT];
    if rva != 0 {
        for i in 0..descriptors(size, 20) {
            let at = rva + 20 * i;
            let d = v.at(at, 20)?;
            if d.iter().all(|c| *c == 0) {
                break;
            }
            let (oft, name, ft) = (u32_at(d, 0)?, u32_at(d, 12)?, u32_at(d, 16)?);
            if name == 0 || ft == 0 {
                return Err(LoadError::BadImport(at));
            }
            let dll = v.cstr(name)?;
            thunks(v, dll, false, if oft != 0 { oft } else { ft }, ft, &mut out)?;
            if i + 1 == MAX_DESCRIPTORS as u32 {
                return Err(LoadError::BadImport(at));
            }
        }
    }
    let (rva, size) = hdr.dirs[DIR_DELAY];
    if rva != 0 {
        for i in 0..descriptors(size, 32) {
            let at = rva + 32 * i;
            let d = v.at(at, 32)?;
            if d.iter().all(|c| *c == 0) {
                break;
            }
            if u32_at(d, 0)? & 1 == 0 {
                return Err(LoadError::LegacyDelayImport);
            }
            let (name, handle, iat, int) = (u32_at(d, 4)?, u32_at(d, 8)?, u32_at(d, 12)?, u32_at(d, 16)?);
            if name == 0 || iat == 0 || int == 0 {
                return Err(LoadError::BadImport(at));
            }
            let dll = v.cstr(name)?;
            if handle != 0 {
                v.at(handle, 8)?;
                handles.push(DelayHandle { dll: dll.into(), slot: handle });
            }
            thunks(v, dll, true, int, iat, &mut out)?;
            if i + 1 == MAX_DESCRIPTORS as u32 {
                return Err(LoadError::BadImport(at));
            }
        }
    }
    Ok((out, handles))
}

/// Step 3: validates every relocation block and adds `delta` to each `DIR64` target. Returns the `DIR64` count.
pub(crate) fn relocate(img: &mut [u8], hdr: &Headers, delta: u64) -> Result<u64, LoadError> {
    let (rva, size) = hdr.dirs[DIR_RELOC];
    let (mut off, end) = (rva as usize, rva as usize + size as usize);
    let mut count = 0u64;
    while off < end {
        let bad = LoadError::BadReloc(off as u32);
        if end - off < 8 {
            return Err(bad);
        }
        let page = u32_at(img, off)?;
        let block = u32_at(img, off + 4)? as usize;
        if block < 8 || block % 4 != 0 || block > end - off {
            return Err(bad);
        }
        for e in (off + 8..off + block).step_by(2) {
            let e = u16_at(img, e)?;
            let (ty, rva) = ((e >> 12) as u8, page.checked_add(u32::from(e & 0xFFF)).ok_or(LoadError::BadReloc(page))?);
            match ty {
                0 => {}
                10 => {
                    let inside = hdr.sections.iter().any(|s| rva >= s.va && u64::from(rva) + 8 <= u64::from(s.va) + u64::from(s.vsize));
                    if !inside {
                        return Err(LoadError::BadReloc(rva));
                    }
                    if delta != 0 {
                        let at = rva as usize;
                        let v = u64_at(img, at)?.wrapping_add(delta);
                        img[at..at + 8].copy_from_slice(&v.to_le_bytes());
                    }
                    count += 1;
                }
                _ => return Err(LoadError::UnsupportedReloc { ty, rva }),
            }
        }
        off += block;
    }
    Ok(count)
}

/// Step 5: validates `.pdata` against the final section protections (`readable(rva, len)`: the range lies in one
/// region that is readable once protected); returns `(rva, entries)` of the table, or `None` when absent.
pub(crate) fn pdata(img: &[u8], hdr: &Headers, readable: impl Fn(u32, u32) -> bool) -> Result<Option<(u32, u32)>, LoadError> {
    let (rva, size) = hdr.dirs[DIR_EXCEPTION];
    if rva == 0 || size == 0 {
        return Ok(None);
    }
    let n = (size / 12) as usize;
    if size % 12 != 0 || rva % 4 != 0 || !readable(rva, size) {
        return Err(LoadError::BadPdata(n));
    }
    let mut prev_end = 0u32;
    for i in 0..n {
        let at = rva + 12 * i as u32;
        let (begin, end) = (u32_at(img, at as usize)?, u32_at(img, at as usize + 4)?);
        if begin < prev_end || runtime_function(img, hdr, &readable, at).is_none() {
            return Err(LoadError::BadPdata(i));
        }
        prev_end = end;
    }
    Ok(Some((rva, n as u32)))
}

/// Validates the `RUNTIME_FUNCTION` at `at` and its `UNWIND_INFO` [A Microsoft x64 exception handling], following
/// indirect entries (`UnwindData` bit 0) and chained ones (`UNW_FLAG_CHAININFO`). `None` on any violation.
fn runtime_function(img: &[u8], hdr: &Headers, readable: &impl Fn(u32, u32) -> bool, mut at: u32) -> Option<()> {
    let in_image = |rva: u32, len: u32| u64::from(rva) + u64::from(len) <= u64::from(hdr.size_of_image);
    for _ in 0..MAX_UNWIND_CHAIN {
        if at % 4 != 0 || !in_image(at, 12) || !readable(at, 12) {
            return None;
        }
        let (begin, end, unwind) = (u32_at(img, at as usize).ok()?, u32_at(img, at as usize + 4).ok()?, u32_at(img, at as usize + 8).ok()?);
        // Only the table and `UNWIND_INFO` are DWORD-aligned by the format; function bounds are byte addresses (a
        // source-built guest has 214 of 301 `EndAddress` values and 4 chained `BeginAddress` values off 4 bytes) [M].
        let info = unwind & !1;
        if info % 4 != 0 || begin >= end || end > hdr.size_of_image {
            return None;
        }
        if unwind & 1 != 0 {
            at = info; // indirect: `UnwindData` names another `RUNTIME_FUNCTION`
            continue;
        }
        if !in_image(info, 4) || !readable(info, 4) {
            return None;
        }
        let (head, count) = (img[info as usize], u32::from(img[info as usize + 2]));
        let (version, flags) = (head & 7, head >> 3);
        if version != 1 && version != 2 {
            return None;
        }
        // The code array always holds an even number of 2-byte slots; a handler RVA or a chained entry follows it.
        let codes = 4 + 2 * count.next_multiple_of(2);
        let tail = if flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0 {
            4
        } else if flags & UNW_FLAG_CHAININFO != 0 {
            12
        } else {
            0
        };
        if !in_image(info, codes + tail) || !readable(info, codes + tail) {
            return None;
        }
        match tail {
            4 => return (u32_at(img, (info + codes) as usize).ok()? < hdr.size_of_image).then_some(()),
            12 => at = info + codes,
            _ => return Some(()),
        }
    }
    None
}

/// A validated TLS directory, VAs turned into RVAs of the image at `base`.
#[derive(Clone, Debug)]
pub(crate) struct Tls {
    pub start: u32,
    pub end: u32,
    pub index: u32,
    pub zero_fill: u32,
    pub chars: u32,
    /// Callback VAs (already relocated), in list order.
    pub callbacks: Vec<u64>,
}

/// Directory 9, read after relocation: every VA must lie inside the image mapped at `base`.
pub(crate) fn tls(img: &[u8], hdr: &Headers, base: u64) -> Result<Option<Tls>, LoadError> {
    let (rva, size) = hdr.dirs[DIR_TLS];
    if rva == 0 {
        return Ok(None);
    }
    if size < 40 {
        return Err(LoadError::BadTls("directory shorter than 40 bytes"));
    }
    let d = get(img, rva as usize, 40)?;
    let limit = u64::from(hdr.size_of_image);
    let to_rva = |va: u64, n: u64, why| {
        va.checked_sub(base).filter(|r| r.checked_add(n).is_some_and(|e| e <= limit)).map(|r| r as u32).ok_or(LoadError::BadTls(why))
    };
    let (start_va, end_va) = (u64_at(d, 0)?, u64_at(d, 8)?);
    if end_va < start_va {
        return Err(LoadError::BadTls("template end before its start"));
    }
    let start = to_rva(start_va, end_va - start_va, "template outside the image")?;
    let end = start + (end_va - start_va) as u32;
    let index = to_rva(u64_at(d, 16)?, 4, "AddressOfIndex outside the image")?;
    let mut callbacks = Vec::new();
    let list = u64_at(d, 24)?;
    if list != 0 {
        let at = to_rva(list, 8, "callback list outside the image")?;
        for k in 0..MAX_CALLBACKS {
            let va = u64_at(img, at as usize + 8 * k).map_err(|_| LoadError::BadTls("callback list not terminated"))?;
            if va == 0 {
                break;
            }
            to_rva(va, 1, "callback outside the image")?;
            if k + 1 == MAX_CALLBACKS {
                return Err(LoadError::BadTls("callback list not terminated"));
            }
            callbacks.push(va);
        }
    }
    Ok(Some(Tls { start, end, index, zero_fill: u32_at(d, 32)?, chars: u32_at(d, 36)?, callbacks }))
}
