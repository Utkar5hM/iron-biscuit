//! In-process PE32+ loader (Slice 6, spec 17 §4).
//!
//! Maps a PE32+ image into this process, relocates it, binds its static and delay imports through one
//! [`Registry`], gives it a static TLS index through a data-only donor DLL, protects it section by section and
//! registers its unwind table. Every import the registry does not cover binds to a fail-loud trampoline slot that
//! logs the call and ends the process with [`TRAP_EXIT`]: nothing is guessed and nothing returns a pretended success.
//!
//! - [`registry`]: module declarations, exports, forwards and the pure [`Registry::coverage`] lookup.
//! - `pe` (portable): bounds-checked PE32+ parsing shared by the loader and [`inspect`].
//! - [`inspect`]: static import audit of a PE file from bytes (never mapped, never executed).
//! - Windows x64 only: `image` (map, relocate, protect, unwind), `tls` (donor DLL), `bind` (resolution and
//!   interposed `GetProcAddress` / `GetModuleHandle*` / `LoadLibrary*` / `FreeLibrary`), `trap` (trampolines) and
//!   `process` ([`install`], [`Process`]).
//!
//! Provenance: [A] Microsoft PE/COFF specification; Win32 reference; x64 calling convention and exception handling.

pub mod inspect;
mod pe;
pub mod registry;

#[cfg(all(windows, target_arch = "x86_64"))]
mod bind;
#[cfg(all(windows, target_arch = "x86_64"))]
mod image;
#[cfg(all(windows, target_arch = "x86_64"))]
mod process;
#[cfg(all(windows, target_arch = "x86_64"))]
mod tls;
#[cfg(all(windows, target_arch = "x86_64"))]
mod trap;

#[cfg(all(windows, target_arch = "x86_64"))]
pub use image::Image;
#[cfg(all(windows, target_arch = "x86_64"))]
pub use process::{Process, install, installed};
pub use registry::{Coverage, ExportKey, Registry, RegistryError, SHIM_ONLY};

use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

/// Exit code of a process ended by a trampoline slot (`TerminateProcess`).
pub const TRAP_EXIT: u32 = 0xE042_4953;

/// Process-wide loader options, fixed at [`install`].
#[derive(Clone, Debug)]
pub struct ProcessOptions {
    /// Directory for TLS donor DLLs (`biscuit-tls-<pid>-<n>.dll`); created when missing.
    pub scratch: PathBuf,
    /// File that receives every trap and probe line (appended, flushed per line), besides stderr.
    pub trap_log: Option<PathBuf>,
    /// Called with the record of a trap before the process ends.
    pub on_trap: Option<fn(&TrapRecord)>,
}

/// Where an image is mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasePolicy {
    /// At `ImageBase` when free, else at any address (relocated).
    Preferred,
    /// At any address other than `ImageBase`, so every relocation is applied.
    ForceRelocate,
    /// Exactly at this 64 KiB aligned address, else an error.
    At(u64),
}

/// Per-image load options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadOptions {
    /// Base address policy.
    pub base: BasePolicy,
}

/// Time spent in each load step and what it touched. TLS donor time is reported apart from the gated steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadStats {
    /// Header and section table validation.
    pub validate: Duration,
    /// Reservation and copy of headers and sections.
    pub map: Duration,
    /// Base relocation (tables are validated even when the delta is zero).
    pub reloc: Duration,
    /// Static and delay import binding, trampoline page included.
    pub bind: Duration,
    /// Header and section protection plus the instruction-cache flush.
    pub protect: Duration,
    /// `.pdata` validation and `RtlAddFunctionTable`.
    pub unwind: Duration,
    /// TLS donor write and load (not part of [`LoadStats::load_time`]).
    pub tls: Duration,
    /// `DIR64` relocations applied (or validated when the delta is zero).
    pub relocs: u64,
    /// Import entries bound (static plus delay).
    pub imports: u64,
    /// Trampoline slots emitted.
    pub trampolines: u64,
    /// Sections mapped.
    pub sections: u32,
}

impl LoadStats {
    /// Validate + map + relocate + bind + protect + unwind: the gated load time, TLS donor excluded.
    pub fn load_time(&self) -> Duration {
        self.validate + self.map + self.reloc + self.bind + self.protect + self.unwind
    }
}

/// One call that reached a trampoline slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrapRecord {
    /// 1-based trap number in this process.
    pub seq: u64,
    /// Normalized import DLL name.
    pub dll: Box<str>,
    /// The import that was not covered.
    pub key: ExportKey,
    /// `RCX, RDX, R8, R9` at the call.
    pub args: [u64; 4],
    /// Return address of the call.
    pub ret: u64,
    /// Calling thread id.
    pub tid: u32,
}

/// Every way a load, an unload or [`install`] fails. Each one releases what was taken before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// A read past the end of the file at this byte offset.
    Truncated(usize),
    /// No `MZ` signature, or `e_lfanew` outside the file.
    BadDos,
    /// No `PE\0\0` signature.
    BadSignature,
    /// `Machine` is not AMD64 (`0x8664`).
    BadMachine(u16),
    /// Optional header magic is not PE32+ (`0x20B`).
    BadMagic(u16),
    /// A header field breaks a rule of spec 17 §4.1 step 1.
    BadHeader(&'static str),
    /// Section `n` is unordered, overlapping, outside `SizeOfImage` or its raw data is outside the file.
    BadSection(usize),
    /// Data directory `n` lies outside the image.
    BadDirectory(usize),
    /// The image must move but has no relocations (`IMAGE_FILE_RELOCS_STRIPPED` or no directory 5).
    NotRelocatable,
    /// A relocation type other than `ABSOLUTE` (0) or `DIR64` (10), at this RVA.
    UnsupportedReloc {
        /// Relocation type (high 4 bits of the entry).
        ty: u8,
        /// RVA the entry targets.
        rva: u32,
    },
    /// A malformed relocation block, or a target not wholly inside a section, at this RVA.
    BadReloc(u32),
    /// A malformed import descriptor, thunk or name at this RVA.
    BadImport(u32),
    /// A delay-import descriptor without the RVA attribute (bit 0).
    LegacyDelayImport,
    /// `.pdata` entry `n` is out of order or outside the image (or the table size is not a multiple of 12).
    BadPdata(usize),
    /// A malformed TLS directory.
    BadTls(&'static str),
    /// Writing, loading or unloading the TLS donor DLL failed with this Win32 error.
    TlsDonor(u32),
    /// `BasePolicy::At` with an address that is not 64 KiB aligned.
    BadBase(u64),
    /// Reserving the image failed with this Win32 error (or the requested address was unavailable).
    Map(u32),
    /// `VirtualProtect` failed with this Win32 error.
    Protect(u32),
    /// `RtlAddFunctionTable` or `RtlDeleteFunctionTable` refused the table.
    FunctionTable,
    /// Allocating or sealing the trampoline page failed with this Win32 error.
    Thunks(u32),
    /// Releasing the image memory failed with this Win32 error.
    Unload(u32),
    /// [`install`] was already called in this process.
    AlreadyInstalled,
    /// Creating the scratch directory or opening `trap_log` failed with this OS error.
    Options(u32),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated(at) => write!(f, "read past the end of the file at offset {at:#x}"),
            Self::BadDos => f.write_str("bad DOS header"),
            Self::BadSignature => f.write_str("missing PE signature"),
            Self::BadMachine(m) => write!(f, "machine {m:#06x} is not AMD64"),
            Self::BadMagic(m) => write!(f, "optional header magic {m:#06x} is not PE32+"),
            Self::BadHeader(why) => write!(f, "bad header: {why}"),
            Self::BadSection(n) => write!(f, "bad section {n}"),
            Self::BadDirectory(n) => write!(f, "data directory {n} outside the image"),
            Self::NotRelocatable => f.write_str("image must be relocated but has no relocations"),
            Self::UnsupportedReloc { ty, rva } => write!(f, "unsupported relocation type {ty} at RVA {rva:#x}"),
            Self::BadReloc(rva) => write!(f, "bad relocation at RVA {rva:#x}"),
            Self::BadImport(rva) => write!(f, "bad import data at RVA {rva:#x}"),
            Self::LegacyDelayImport => f.write_str("delay-import descriptor without the RVA attribute"),
            Self::BadPdata(n) => write!(f, "bad .pdata entry {n}"),
            Self::BadTls(why) => write!(f, "bad TLS directory: {why}"),
            Self::TlsDonor(code) => write!(f, "TLS donor DLL failed (error {code})"),
            Self::BadBase(at) => write!(f, "base {at:#x} is not 64 KiB aligned"),
            Self::Map(code) => write!(f, "image reservation failed (error {code})"),
            Self::Protect(code) => write!(f, "VirtualProtect failed (error {code})"),
            Self::FunctionTable => f.write_str("function table registration failed"),
            Self::Thunks(code) => write!(f, "trampoline page failed (error {code})"),
            Self::Unload(code) => write!(f, "image release failed (error {code})"),
            Self::AlreadyInstalled => f.write_str("the loader is already installed in this process"),
            Self::Options(code) => write!(f, "process options unusable (OS error {code})"),
        }
    }
}

impl std::error::Error for LoadError {}
