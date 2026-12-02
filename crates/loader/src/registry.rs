//! The one resolution table for static imports, delay imports and dynamic lookup (spec 17 §4.3).
//!
//! A module is declared once, as a **shim** (our exports only; never looked up on the host), as a **system**
//! module (an allow-listed System32 DLL, loaded by full path), or as a **forward target** (a System32 DLL that only
//! `forward` entries reach: a guest import, `LoadLibrary`, `GetModuleHandle` or `GetProcAddress` on it fails). Import names are normalized (N0) before every lookup:
//! last path component, ASCII-lowercased, `.dll` appended when there is no extension, then one alias hop.

use std::collections::HashMap;
use std::fmt;

/// DLLs that are only ever shim modules: never a System module, an alias of one or a forward target.
pub const SHIM_ONLY: &[&str] = &["xgameruntime.dll"];

/// Names that resolve to the loader's own shims whatever DLL they are imported from (N1).
pub(crate) const INTERPOSED: &[&str] = &[
    "GetProcAddress",
    "GetModuleHandleA",
    "GetModuleHandleW",
    "GetModuleHandleExA",
    "GetModuleHandleExW",
    "LoadLibraryA",
    "LoadLibraryW",
    "LoadLibraryExA",
    "LoadLibraryExW",
    "FreeLibrary",
];

/// One import or export: by name (exact bytes, case-sensitive) or by ordinal (as written in the import).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ExportKey {
    /// By name.
    Name(Box<str>),
    /// By ordinal.
    Ordinal(u16),
}

impl fmt::Display for ExportKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(n) => f.write_str(n),
            Self::Ordinal(o) => write!(f, "#{o}"),
        }
    }
}

/// How one import is satisfied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// By one of our functions (a registered export or an interposed name).
    Shim,
    /// By a System32 export (a `forward`, or any name of a System module).
    Forward,
    /// By a fail-loud trampoline slot.
    Trap,
}

impl fmt::Display for Coverage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Shim => "shim",
            Self::Forward => "forward",
            Self::Trap => "trap",
        })
    }
}

/// Why a registry declaration was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegistryError {
    /// Empty, `.`/`..`, or a name with a non-ASCII or control character after normalization.
    InvalidName(Box<str>),
    /// The module, alias or export is already declared.
    Duplicate(Box<str>),
    /// The module (or forward target) is not declared, or is not of the required kind.
    UnknownModule(Box<str>),
    /// A [`SHIM_ONLY`] name used as a System module, a forward target or an alias.
    ShimOnly(Box<str>),
    /// An export address of zero.
    NullExport(Box<str>),
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName(n) => write!(f, "invalid module or export name `{n}`"),
            Self::Duplicate(n) => write!(f, "`{n}` is already declared"),
            Self::UnknownModule(n) => write!(f, "module `{n}` is not declared (or is the wrong kind)"),
            Self::ShimOnly(n) => write!(f, "`{n}` is shim-only"),
            Self::NullExport(n) => write!(f, "export `{n}` has a null address"),
        }
    }
}

impl std::error::Error for RegistryError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModuleKind {
    Shim,
    System,
    /// Reached only through `forward` entries of other modules; never bound or looked up by the guest itself.
    ForwardTarget,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    /// Our function.
    Shim(usize),
    /// `(system dll, export name)` on the host.
    Forward(Box<str>, Box<str>),
}

/// Module declarations, aliases, exports and forwards. Built once, then handed to [`crate::install`].
#[derive(Clone, Debug, Default)]
pub struct Registry {
    modules: HashMap<Box<str>, ModuleKind>,
    aliases: HashMap<Box<str>, Box<str>>,
    exports: HashMap<(Box<str>, ExportKey), Target>,
}

/// N0: last path component, ASCII-lowercased, `.dll` appended when it has no extension. `None` when invalid.
pub(crate) fn normalize(dll: &str) -> Option<Box<str>> {
    let last = dll.rsplit(['/', '\\', ':']).next().unwrap_or(dll);
    // Windows strips trailing dots and spaces from a file name, so `xgameruntime.dll.` must not slip past `SHIM_ONLY`:
    // such names, and a leading space, are refused rather than rewritten. Control characters are refused below.
    if last.is_empty() || last.ends_with(['.', ' ']) || last.starts_with(' ') {
        return None;
    }
    if !last.bytes().all(|b| b.is_ascii_graphic() || b == b' ') {
        return None;
    }
    let mut name = last.to_ascii_lowercase();
    if !name.contains('.') {
        name.push_str(".dll");
    }
    Some(name.into())
}

fn shim_only(name: &str) -> bool {
    SHIM_ONLY.contains(&name)
}

impl Registry {
    /// An empty registry: every import is a trap until declared.
    pub fn new() -> Self {
        Self::default()
    }

    fn name(dll: &str) -> Result<Box<str>, RegistryError> {
        normalize(dll).ok_or_else(|| RegistryError::InvalidName(dll.into()))
    }

    fn declare(&mut self, dll: &str, kind: ModuleKind) -> Result<(), RegistryError> {
        let name = Self::name(dll)?;
        if kind != ModuleKind::Shim && shim_only(&name) {
            return Err(RegistryError::ShimOnly(name));
        }
        if self.modules.contains_key(&name) || self.aliases.contains_key(&name) {
            return Err(RegistryError::Duplicate(name));
        }
        self.modules.insert(name, kind);
        Ok(())
    }

    /// Declares a shim module (zero exports allowed). It is never looked up on the host.
    pub fn shim(&mut self, dll: &str) -> Result<(), RegistryError> {
        self.declare(dll, ModuleKind::Shim)
    }

    /// Allow-lists one System32 DLL; [`RegistryError::ShimOnly`] for [`SHIM_ONLY`] names.
    pub fn system(&mut self, dll: &str) -> Result<(), RegistryError> {
        self.declare(dll, ModuleKind::System)
    }

    /// Declares a System32 DLL that only [`Registry::forward`] entries reach: every guest import of it is a
    /// [`Coverage::Trap`] and dynamic lookup refuses it. [`RegistryError::ShimOnly`] for [`SHIM_ONLY`] names.
    pub fn forward_target(&mut self, dll: &str) -> Result<(), RegistryError> {
        self.declare(dll, ModuleKind::ForwardTarget)
    }

    /// Makes `dll` a second import name of the declared module `target`.
    pub fn alias(&mut self, dll: &str, target: &str) -> Result<(), RegistryError> {
        let name = Self::name(dll)?;
        let target = self.module_name(target)?;
        if shim_only(&name) {
            return Err(RegistryError::ShimOnly(name));
        }
        if self.modules.contains_key(&name) || self.aliases.contains_key(&name) {
            return Err(RegistryError::Duplicate(name));
        }
        self.aliases.insert(name, target);
        Ok(())
    }

    /// Registers our function `f` as `key` of the declared module `dll`.
    pub fn export(&mut self, dll: &str, key: ExportKey, f: usize) -> Result<(), RegistryError> {
        let dll = self.bindable(dll)?;
        if let ExportKey::Name(n) = &key {
            if n.is_empty() {
                return Err(RegistryError::InvalidName(n.clone()));
            }
        }
        if f == 0 {
            return Err(RegistryError::NullExport(key.to_string().into()));
        }
        self.insert(dll, key, Target::Shim(f))
    }

    /// Makes `dll!name` resolve to `system_name` of the declared System or forward-target module `system_dll` on the
    /// host.
    pub fn forward(&mut self, dll: &str, name: &str, system_dll: &str, system_name: &str) -> Result<(), RegistryError> {
        let dll = self.bindable(dll)?;
        let sys = Self::name(system_dll)?;
        if shim_only(&sys) {
            return Err(RegistryError::ShimOnly(sys));
        }
        let sys = self.resolve_alias(&sys);
        if !matches!(self.modules.get(&sys), Some(ModuleKind::System | ModuleKind::ForwardTarget)) {
            return Err(RegistryError::UnknownModule(sys));
        }
        if name.is_empty() || system_name.is_empty() {
            return Err(RegistryError::InvalidName(format!("{name}->{system_name}").into()));
        }
        self.insert(dll, ExportKey::Name(name.into()), Target::Forward(sys, system_name.into()))
    }

    fn insert(&mut self, dll: Box<str>, key: ExportKey, t: Target) -> Result<(), RegistryError> {
        let entry = (dll, key);
        if self.exports.contains_key(&entry) {
            return Err(RegistryError::Duplicate(format!("{}!{}", entry.0, entry.1).into()));
        }
        self.exports.insert(entry, t);
        Ok(())
    }

    fn resolve_alias(&self, name: &str) -> Box<str> {
        self.aliases.get(name).cloned().unwrap_or_else(|| name.into())
    }

    /// The normalized, alias-resolved name of a declared module.
    fn module_name(&self, dll: &str) -> Result<Box<str>, RegistryError> {
        let name = self.resolve_alias(&Self::name(dll)?);
        if self.modules.contains_key(&name) { Ok(name) } else { Err(RegistryError::UnknownModule(name)) }
    }

    /// A declared module that may carry exports and forwards (not a forward target).
    fn bindable(&self, dll: &str) -> Result<Box<str>, RegistryError> {
        let name = self.module_name(dll)?;
        if self.modules.get(&name) == Some(&ModuleKind::ForwardTarget) { Err(RegistryError::UnknownModule(name)) } else { Ok(name) }
    }

    /// N0 plus the alias hop: the name every lookup uses. `None` for an invalid name.
    pub(crate) fn canonical(&self, dll: &str) -> Option<Box<str>> {
        normalize(dll).map(|n| self.resolve_alias(&n))
    }

    pub(crate) fn kind(&self, canonical: &str) -> Option<ModuleKind> {
        self.modules.get(canonical).copied()
    }

    pub(crate) fn target(&self, canonical: &str, key: &ExportKey) -> Option<&Target> {
        self.exports.get(&(canonical.into(), key.clone()))
    }

    /// Declared modules of one kind (for the opaque shim module records).
    pub(crate) fn modules(&self, kind: ModuleKind) -> impl Iterator<Item = &str> {
        self.modules.iter().filter(move |(_, k)| **k == kind).map(|(n, _)| &**n)
    }

    /// How `dll!key` would be bound. Pure lookup: no thunk is made and nothing is loaded on the host.
    pub fn coverage(&self, dll: &str, key: &ExportKey) -> Coverage {
        if matches!(key, ExportKey::Name(n) if INTERPOSED.contains(&&**n)) {
            return Coverage::Shim;
        }
        let Some(dll) = self.canonical(dll) else { return Coverage::Trap };
        match (self.kind(&dll), self.target(&dll, key)) {
            (Some(ModuleKind::ForwardTarget) | None, _) | (Some(ModuleKind::Shim), None) => Coverage::Trap,
            (Some(_), Some(Target::Shim(_))) => Coverage::Shim,
            (Some(_), Some(Target::Forward(..))) | (Some(ModuleKind::System), None) => Coverage::Forward,
        }
    }
}
