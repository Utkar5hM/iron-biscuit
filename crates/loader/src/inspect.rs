//! Static import audit (spec 17 §4.5): parses a PE32+ file from bytes (never mapped as an image, never executed,
//! never written) into its static and delay imports, and classifies each against a [`Registry`].
//!
//! The `biscuit-inspect` CLI (in `biscuit-svc`, where the whole registry is known) prints [`Audit`] as
//! `dll,kind,symbol,coverage` lines followed by a totals line.

use crate::LoadError;
use crate::pe::{self, FileView};
use crate::registry::{Coverage, ExportKey, Registry};
use std::fmt;

/// Static (import directory) or delay (directory 13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportKind {
    /// Bound at load through the import directory.
    Static,
    /// Bound eagerly at load through an RVA-form delay descriptor.
    Delay,
}

impl fmt::Display for ImportKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Static => "static",
            Self::Delay => "delay",
        })
    }
}

/// One imported symbol.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportEntry {
    /// The DLL name as written in the file.
    pub dll: Box<str>,
    /// Static or delay.
    pub kind: ImportKind,
    /// Name or ordinal.
    pub key: ExportKey,
}

/// Every import of one file, in file order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportReport {
    /// `SizeOfImage` of the file (its machine is x64 and its optional header PE32+, or [`imports`] refused it).
    pub image_size: u32,
    /// Static imports first, then delay imports.
    pub entries: Vec<ImportEntry>,
}

/// One classified import.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditRow {
    /// Normalized DLL name (N0, alias applied); the raw name when it cannot be normalized.
    pub dll: Box<str>,
    /// Static or delay.
    pub kind: ImportKind,
    /// Name or ordinal.
    pub key: ExportKey,
    /// How the loader would bind it.
    pub coverage: Coverage,
}

impl fmt::Display for AuditRow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{},{},{},{}", self.dll, self.kind, self.key, self.coverage)
    }
}

/// The classified imports and their totals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Audit {
    /// One row per import, in report order.
    pub rows: Vec<AuditRow>,
    /// Rows bound to our functions.
    pub shim: usize,
    /// Rows bound to System32 exports.
    pub forward: usize,
    /// Rows bound to trampoline slots.
    pub trap: usize,
}

impl fmt::Display for Audit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for r in &self.rows {
            writeln!(f, "{r}")?;
        }
        write!(f, "total={} shim={} forward={} trap={}", self.rows.len(), self.shim, self.forward, self.trap)
    }
}

/// Parses `bytes` (a PE32+ file) into its imports. Header and import data errors are the loader's [`LoadError`]s.
pub fn imports(bytes: &[u8]) -> Result<ImportReport, LoadError> {
    let hdr = pe::parse(bytes)?;
    let (list, _) = pe::imports(&FileView { bytes, hdr: &hdr }, &hdr)?;
    let entries = list
        .into_iter()
        .map(|i| ImportEntry { dll: i.dll, kind: if i.delay { ImportKind::Delay } else { ImportKind::Static }, key: i.key })
        .collect();
    Ok(ImportReport { image_size: hdr.size_of_image, entries })
}

/// Classifies every import of `r` against `reg` ([`Registry::coverage`]).
pub fn audit(r: &ImportReport, reg: &Registry) -> Audit {
    let mut a = Audit::default();
    for e in &r.entries {
        let coverage = reg.coverage(&e.dll, &e.key);
        match coverage {
            Coverage::Shim => a.shim += 1,
            Coverage::Forward => a.forward += 1,
            Coverage::Trap => a.trap += 1,
        }
        let dll = reg.canonical(&e.dll).unwrap_or_else(|| e.dll.clone());
        a.rows.push(AuditRow { dll, kind: e.kind, key: e.key.clone(), coverage });
    }
    a
}
