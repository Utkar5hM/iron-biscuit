//! Local save store behind `XGameSave` (spec 17 §6).
//!
//! A container is a directory holding one `manifest` and generation-named blob files (`<gen>-<i>.blob`); blob names
//! never become file names. A commit writes the new blob files and a new manifest to exclusive temp files, flushes
//! them, then renames the manifest over the old one with `MoveFileExW(MOVEFILE_REPLACE_EXISTING |
//! MOVEFILE_WRITE_THROUGH)` [A Win32]: that rename is the single commit point, so an update lands whole or not at all.
//! Files the current manifest does not reference (an interrupted commit, a superseded generation) are swept on open
//! and after each commit. One process-wide lock serialises every store mutation, so a sweep never races a commit.

use crate::{E_FAIL, Hresult, hresult_from_win32, lock};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::Mutex;
use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW};

pub(crate) const E_GS_INVALID_CONTAINER_NAME: Hresult = 0x8083_0001_u32 as i32;
pub(crate) const E_GS_OUT_OF_LOCAL_STORAGE: Hresult = 0x8083_0003_u32 as i32;
pub(crate) const E_GS_PROVIDED_BUFFER_TOO_SMALL: Hresult = 0x8083_0007_u32 as i32;
pub(crate) const E_GS_BLOB_NOT_FOUND: Hresult = 0x8083_0008_u32 as i32;

const MANIFEST: &str = "manifest";
const MAGIC: &str = "biscuit-save 1";
/// Win32 path component limit [A].
const NAME_MAX: usize = 255;
const RESERVED: &[&str] = &["CON", "PRN", "AUX", "NUL"];

static STORE: Mutex<()> = Mutex::new(());

/// A name that is safe as one path component on every Windows volume: non-empty, at most 255 bytes, no separator,
/// no `..`, no character Win32 forbids in a file name, no control character, no trailing dot or space (which Win32
/// strips, making two names one file) and no reserved device name, with or without an extension.
pub(crate) fn valid_name(s: &str) -> bool {
    if s.is_empty() || s.len() > NAME_MAX || s.contains("..") || s.ends_with(['.', ' ']) {
        return false;
    }
    if s.chars().any(|c| c < ' ' || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')) {
        return false;
    }
    let base = s.split('.').next().unwrap_or(s).trim_end().to_ascii_uppercase();
    // `COM0`..`COM9` and `LPT0`..`LPT9`, plus the superscript digits Windows also treats as device suffixes.
    let digit = |c: char| c.is_ascii_digit() || matches!(c, '\u{00B9}' | '\u{00B2}' | '\u{00B3}');
    let numbered = |p: &str| base.strip_prefix(p).is_some_and(|d| d.chars().count() == 1 && d.chars().all(digit));
    !(RESERVED.contains(&base.as_str()) || numbered("COM") || numbered("LPT"))
}

/// The `HRESULT` of a store I/O failure.
pub(crate) fn hr_io(e: &io::Error) -> Hresult {
    match (e.raw_os_error(), e.kind()) {
        // ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL
        (Some(39 | 112), _) => E_GS_OUT_OF_LOCAL_STORAGE,
        (Some(code), _) => hresult_from_win32(code as u32),
        // ERROR_FILE_CORRUPT
        (None, ErrorKind::InvalidData) => hresult_from_win32(1392),
        (None, ErrorKind::NotFound) => E_GS_BLOB_NOT_FOUND,
        _ => E_FAIL,
    }
}

fn corrupt(what: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, format!("save manifest: {what}"))
}

/// One committed blob: its file in the container directory and its size.
struct Entry {
    file: String,
    size: u64,
}

#[derive(Default)]
struct Manifest {
    generation: u64,
    display: String,
    blobs: BTreeMap<String, Entry>,
}

fn hex(s: &str) -> String {
    s.bytes().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> io::Result<String> {
    if s.len() % 2 != 0 {
        return Err(corrupt("odd hex length"));
    }
    let bytes = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(s.get(i..i + 2).unwrap_or("x"), 16).map_err(|_| corrupt("bad hex")))
        .collect::<io::Result<Vec<u8>>>()?;
    String::from_utf8(bytes).map_err(|_| corrupt("name is not UTF-8"))
}

impl Manifest {
    /// The committed manifest of `dir`; an empty one when the container has never been committed.
    fn load(dir: &Path) -> io::Result<Self> {
        let text = match fs::read_to_string(dir.join(MANIFEST)) {
            Ok(t) => t,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e),
        };
        let mut lines = text.lines();
        if lines.next() != Some(MAGIC) {
            return Err(corrupt("bad header"));
        }
        let mut m = Self::default();
        for line in lines {
            let f: Vec<&str> = line.split(' ').collect();
            match f.as_slice() {
                ["gen", g] => m.generation = g.parse().map_err(|_| corrupt("bad generation"))?,
                ["display", d] => m.display = unhex(d)?,
                ["blob", name, file, size] => {
                    let size = size.parse().map_err(|_| corrupt("bad size"))?;
                    let (name, file) = (unhex(name)?, (*file).to_owned());
                    if !valid_name(&name) || !valid_name(&file) || m.blobs.insert(name, Entry { file, size }).is_some() {
                        return Err(corrupt("bad blob entry"));
                    }
                }
                _ => return Err(corrupt("unknown line")),
            }
        }
        Ok(m)
    }

    fn text(&self) -> String {
        let mut s = format!("{MAGIC}\ngen {}\ndisplay {}\n", self.generation, hex(&self.display));
        for (name, e) in &self.blobs {
            s += &format!("blob {} {} {}\n", hex(name), e.file, e.size);
        }
        s
    }
}

/// Removes every file in `dir` the committed manifest does not reference. A missing directory is empty.
fn sweep(dir: &Path, m: &Manifest) -> io::Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let keep = name == MANIFEST || m.blobs.values().any(|e| e.file == name);
        if !keep && entry.file_type()?.is_file() {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

/// Writes `bytes` to a new file (exclusive create) and flushes it to disk.
fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut f = OpenOptions::new().write(true).create_new(true).open(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}

fn wide(p: &Path) -> Vec<u16> {
    p.as_os_str().encode_wide().chain(Some(0)).collect()
}

/// Opens a container: validates its manifest and sweeps unreferenced files.
pub(crate) fn open(dir: &Path) -> io::Result<()> {
    let _g = lock(&STORE);
    sweep(dir, &Manifest::load(dir)?)
}

/// One pending blob operation: write (`Some`) or delete (`None`).
pub(crate) type Op = (String, Option<Vec<u8>>);

/// Commits `ops` (last operation per name wins) and an optional new display name, all or nothing.
pub(crate) fn commit(dir: &Path, display: Option<&str>, ops: &[Op]) -> io::Result<()> {
    let _g = lock(&STORE);
    fs::create_dir_all(dir)?;
    let old = Manifest::load(dir)?;
    sweep(dir, &old)?;
    let generation = old.generation.checked_add(1).ok_or_else(|| corrupt("generation overflow"))?;
    let mut next = Manifest { generation, display: display.unwrap_or(&old.display).to_owned(), blobs: old.blobs };
    for (i, (name, data)) in ops.iter().enumerate() {
        match data {
            Some(bytes) => {
                let file = format!("{generation}-{i}.blob");
                write_new(&dir.join(&file), bytes)?;
                next.blobs.insert(name.clone(), Entry { file, size: bytes.len() as u64 });
            }
            None => {
                next.blobs.remove(name);
            }
        }
    }
    let tmp = dir.join(format!("{MANIFEST}.{generation}.tmp"));
    write_new(&tmp, next.text().as_bytes())?;
    let (from, to) = (wide(&tmp), wide(&dir.join(MANIFEST)));
    // SAFETY: both paths are NUL-terminated UTF-16 buffers that outlive the call.
    let ok = unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) };
    if ok == 0 {
        let e = io::Error::last_os_error();
        // Best effort: the next open sweeps it anyway.
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    // Committed: the new manifest is in place. A failed sweep only leaves unreferenced files, which the next open
    // or commit sweeps, so it must not report the committed update as failed.
    if let Err(e) = sweep(dir, &next) {
        eprintln!("biscuit-svc: post-commit sweep of {} failed: {e}", dir.display());
    }
    Ok(())
}

/// Reads the named blobs (every blob, by name order, when `names` is `None`). A missing name is
/// `E_GS_BLOB_NOT_FOUND`; a file whose length differs from the manifest is corrupt.
pub(crate) fn read(dir: &Path, names: Option<&[String]>) -> Result<Vec<(String, Vec<u8>)>, Hresult> {
    let _g = lock(&STORE);
    let m = Manifest::load(dir).map_err(|e| hr_io(&e))?;
    let wanted: Vec<&String> = match names {
        Some(n) => n.iter().collect(),
        None => m.blobs.keys().collect(),
    };
    let mut out = Vec::with_capacity(wanted.len());
    for name in wanted {
        let e = m.blobs.get(name).ok_or(E_GS_BLOB_NOT_FOUND)?;
        let mut bytes = Vec::new();
        File::open(dir.join(&e.file)).and_then(|mut f| f.read_to_end(&mut bytes)).map_err(|e| hr_io(&e))?;
        if bytes.len() as u64 != e.size {
            return Err(hr_io(&corrupt("blob size mismatch")));
        }
        out.push((name.clone(), bytes));
    }
    Ok(out)
}

/// Deletes a container: the manifest first (the container is gone from that point), then the directory.
pub(crate) fn delete(dir: &Path) -> io::Result<()> {
    let _g = lock(&STORE);
    fs::remove_file(dir.join(MANIFEST))?;
    fs::remove_dir_all(dir)
}
