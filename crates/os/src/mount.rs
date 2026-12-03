//! Guest asset and overlay files, and the host source-tree guard (spec 21 X9/X10).

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, PoisonError, RwLock};
use windows_sys::Win32::Foundation::{
    ERROR_ALREADY_EXISTS, GENERIC_READ, GENERIC_WRITE, GetLastError, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem as win;

/// Purpose of a host path checked by the guardrail.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PathRole {
    /// Read-only asset root.
    Assets,
    /// Writable overlay root.
    Overlay,
    /// Pipeline cache directory.
    Cache,
}

/// A mount or host path refusal.
#[derive(Debug)]
pub enum MountError {
    /// A repository marker was found.
    InSourceTree {
        /// Purpose of the refused path.
        role: PathRole,
    },
    /// The roots share a directory tree.
    Overlap,
    /// The guest path is not a plain relative file name.
    BadName,
    /// The requested open could modify an asset or an existing file in place.
    ReadOnly,
    /// A file resolved outside its root or through an unsafe write alias.
    Escape,
    /// A mount is already installed for the guest.
    AlreadyInstalled,
    /// A host filesystem operation failed.
    Io(io::Error),
}

impl From<io::Error> for MountError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl std::fmt::Display for MountError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InSourceTree { role } => write!(formatter, "{role:?} path lies in a source tree"),
            Self::Overlap => formatter.write_str("asset and overlay roots overlap"),
            Self::BadName => formatter.write_str("invalid guest file name"),
            Self::ReadOnly => formatter.write_str("unsupported guest write disposition or access"),
            Self::Escape => formatter.write_str("file path escaped its root or used an unsafe alias"),
            Self::AlreadyInstalled => formatter.write_str("a guest file mount is already installed"),
            Self::Io(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for MountError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

static PATHS_REFUSED: AtomicU64 = AtomicU64::new(0);

/// Number of source-tree refusals since process start.
pub fn paths_refused() -> u64 {
    PATHS_REFUSED.load(Relaxed)
}

fn missing(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::NotFound
}

fn canonical_existing_prefix(path: &Path) -> io::Result<(PathBuf, Vec<OsString>)> {
    let mut pending = Vec::new();
    let mut current = path;
    loop {
        match current.canonicalize() {
            Ok(path) => return Ok((path, pending)),
            Err(error) if missing(&error) => {
                // A dangling reparse point is an existing entry, never a missing directory.
                match current.symlink_metadata() {
                    Err(absent) if missing(&absent) => {}
                    _ => return Err(error),
                }
                let Some((name, parent)) = current.file_name().zip(current.parent()) else {
                    return Err(error);
                };
                pending.push(name.to_owned());
                current = parent;
            }
            Err(error) => return Err(error),
        }
    }
}

/// Refuse root workspace keys and manifests whose keys cannot be scanned.
fn workspace_manifest(manifest: &str) -> bool {
    scan_manifest(manifest.trim_start_matches('\u{feff}')).unwrap_or(true)
}

fn scan_manifest(mut text: &str) -> Option<bool> {
    let mut root = true;
    loop {
        text = text.trim_start_matches([' ', '\t', '\r', '\n']);
        if text.is_empty() {
            return Some(false);
        }
        let line = text.lines().next()?;
        if line.starts_with('#') {
            text = &text[line.len()..];
        } else if let Some(table) = line.strip_prefix('[') {
            let (key, closing) = match table.strip_prefix('[') {
                Some(array) => (array, "]]"),
                None => (table, "]"),
            };
            let (first, rest) = toml_key(key)?;
            let trailing = rest.strip_prefix(closing)?.trim_start_matches([' ', '\t']);
            if !trailing.is_empty() && !trailing.starts_with('#') {
                return None;
            }
            if first == "workspace" {
                return Some(true);
            }
            root = false;
            text = &text[line.len()..];
        } else {
            let (first, rest) = toml_key(line)?;
            let value = rest.strip_prefix('=')?;
            if root && first == "workspace" {
                return Some(true);
            }
            text = skip_toml_value(&text[line.len() - value.len()..])?;
        }
    }
}

fn toml_key(text: &str) -> Option<(String, &str)> {
    let (first, mut rest) = toml_key_segment(text)?;
    while let Some(next) = rest.strip_prefix('.') {
        (_, rest) = toml_key_segment(next)?;
    }
    Some((first, rest))
}

fn toml_key_segment(text: &str) -> Option<(String, &str)> {
    let text = text.trim_start_matches([' ', '\t']);
    let (key, rest) = if let Some(body) = text.strip_prefix(['"', '\'']) {
        let quote = text.chars().next()?;
        let mut chars = body.chars();
        let mut key = String::new();
        loop {
            let c = chars.next()?;
            if c == quote {
                break (key, chars.as_str());
            }
            key.push(match c {
                '\\' if quote == '"' => toml_key_escape(&mut chars)?,
                '\x00'..='\x08' | '\x0a'..='\x1f' | '\x7f' => return None,
                c => c,
            });
        }
    } else {
        let len = text.bytes().take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')).count();
        if len == 0 {
            return None;
        }
        (text[..len].to_owned(), &text[len..])
    };
    Some((key, rest.trim_start_matches([' ', '\t'])))
}

fn toml_key_escape(chars: &mut std::str::Chars<'_>) -> Option<char> {
    Some(match chars.next()? {
        'b' => '\x08',
        't' => '\t',
        'n' => '\n',
        'f' => '\x0c',
        'r' => '\r',
        'e' => '\x1b',
        c @ ('"' | '\\') => c,
        c @ ('x' | 'u' | 'U') => {
            let len = match c {
                'x' => 2,
                'u' => 4,
                _ => 8,
            };
            let scalar = (0..len).try_fold(0, |n, _| Some(n * 16 + chars.next()?.to_digit(16)?))?;
            char::from_u32(scalar)?
        }
        _ => return None,
    })
}

/// Advance past a value so its strings, arrays and inline tables cannot look like manifest keys.
fn skip_toml_value(mut text: &str) -> Option<&str> {
    let mut closing = Vec::new();
    while let Some(&byte) = text.as_bytes().first() {
        match byte {
            b'[' => closing.push(b']'),
            b'{' => closing.push(b'}'),
            b']' | b'}' => {
                if closing.pop() != Some(byte) {
                    return None;
                }
            }
            b'#' => {
                text = text.split_once('\n').map_or("", |(_, rest)| rest);
                if closing.is_empty() {
                    return Some(text);
                }
                continue;
            }
            b'\n' if closing.is_empty() => return Some(&text[1..]),
            b'"' | b'\'' => {
                let quote = char::from(byte);
                let triple = if byte == b'"' { "\"\"\"" } else { "'''" };
                let multiline = text.starts_with(triple);
                let mut chars = text[if multiline { 3 } else { 1 }..].chars();
                loop {
                    match chars.next()? {
                        c if c == quote && !multiline => break,
                        c if c == quote && chars.as_str().starts_with(&triple[1..]) => {
                            chars = chars.as_str().trim_start_matches(quote).chars();
                            break;
                        }
                        '\\' if byte == b'"' => {
                            if chars.next()? == '\n' && !multiline {
                                return None;
                            }
                        }
                        '\n' if !multiline => return None,
                        _ => {}
                    }
                }
                text = chars.as_str();
                continue;
            }
            _ => {}
        }
        text = &text[text.chars().next()?.len_utf8()..];
    }
    closing.is_empty().then_some(text)
}

fn check_ancestors(path: &Path, role: PathRole) -> Result<(), MountError> {
    for directory in path.ancestors() {
        match directory.metadata() {
            Ok(info) if info.is_dir() => {}
            Ok(_) => continue,
            Err(error) if missing(&error) => continue,
            Err(error) => return Err(error.into()),
        }
        let git = match directory.join(".git").symlink_metadata() {
            Ok(_) => true,
            Err(error) if missing(&error) => false,
            Err(error) => return Err(error.into()),
        };
        let workspace = if git {
            false
        } else {
            match fs::read_to_string(directory.join("Cargo.toml")) {
                Ok(manifest) => workspace_manifest(&manifest),
                Err(error) if missing(&error) => false,
                Err(error) => return Err(error.into()),
            }
        };
        if git || workspace {
            PATHS_REFUSED.fetch_add(1, Relaxed);
            return Err(MountError::InSourceTree { role });
        }
    }
    Ok(())
}

/// Resolves a host path, including a missing suffix, and refuses any source-tree ancestor.
/// Call before creating a cache or overlay directory, and use the returned absolute path.
pub fn outside_source_tree(path: impl AsRef<Path>, role: PathRole) -> Result<PathBuf, MountError> {
    let absolute = std::path::absolute(path)?;
    check_ancestors(&absolute, role)?;
    let (mut canonical, pending) = canonical_existing_prefix(&absolute)?;
    canonical.extend(pending.into_iter().rev());
    if absolute != canonical {
        check_ancestors(&canonical, role)?;
    }
    Ok(canonical)
}

/// The two supported overlay creation dispositions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WriteDisposition {
    /// Create a file, or replace the entire contents of an existing overlay file.
    CreateAlways,
    /// Create a file exclusively.
    CreateNew,
}

/// A read-only asset tree and a separate writable overlay.
pub struct Mount {
    assets: PathBuf,
    overlay: PathBuf,
}

impl Mount {
    /// Validates both roots before creating the overlay. The asset directory must exist.
    pub fn new(assets: impl AsRef<Path>, overlay: impl AsRef<Path>) -> Result<Self, MountError> {
        let assets = outside_source_tree(assets, PathRole::Assets)?;
        let overlay = outside_source_tree(overlay, PathRole::Overlay)?;
        if assets.starts_with(&overlay) || overlay.starts_with(&assets) {
            return Err(MountError::Overlap);
        }
        if !assets.metadata()?.is_dir() {
            return Err(io::Error::from(io::ErrorKind::NotADirectory).into());
        }
        pin_directories(&overlay, true)?;
        Ok(Self { assets, overlay })
    }

    /// Opens an overlay file or asset for synchronous read-only I/O.
    pub fn open_read(&self, name: &str) -> Result<File, MountError> {
        self.read(name, 0)
    }

    /// Opens an overlay file or asset for overlapped reads, including IOCP.
    pub fn open_read_overlapped(&self, name: &str) -> Result<File, MountError> {
        self.read(name, win::FILE_FLAG_OVERLAPPED)
    }

    fn read(&self, name: &str, flags: u32) -> Result<File, MountError> {
        let name = guest_path(name)?;
        match read_file(&self.overlay, &name, PathRole::Overlay, flags) {
            Err(MountError::Io(error)) if missing(&error) => read_file(&self.assets, &name, PathRole::Assets, flags),
            result => result,
        }
    }

    /// Creates or replaces a whole overlay file for synchronous writes.
    pub fn open_write(&self, name: &str, disposition: WriteDisposition) -> Result<File, MountError> {
        self.write(name, disposition, false, 0).map(|(file, _)| file)
    }

    pub(crate) fn write(
        &self,
        name: &str,
        disposition: WriteDisposition,
        read: bool,
        flags: u32,
    ) -> Result<(File, bool), MountError> {
        let path = self.overlay.join(guest_path(name)?);
        let parent = path.parent().ok_or(MountError::BadName)?;
        let _parents = pin_directories(parent, false)?;
        check_ancestors(parent, PathRole::Overlay)?;
        let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let access = GENERIC_WRITE | if read { GENERIC_READ } else { 0 };
        let creation = match disposition {
            WriteDisposition::CreateAlways => win::OPEN_ALWAYS,
            WriteDisposition::CreateNew => win::CREATE_NEW,
        };
        // SAFETY: the path is NUL-terminated and pinned directories prevent reparse races above the leaf.
        let (handle, status) = unsafe {
            let handle = win::CreateFileW(
                name.as_ptr(),
                access,
                0,
                std::ptr::null(),
                creation,
                flags | win::FILE_FLAG_OPEN_REPARSE_POINT,
                std::ptr::null_mut(),
            );
            (handle, GetLastError())
        };
        if handle == INVALID_HANDLE_VALUE {
            return Err(io::Error::from_raw_os_error(status as i32).into());
        }
        // SAFETY: the successful open returned a new owned file handle.
        let file = unsafe { File::from_raw_handle(handle) };
        let info = file_info(&file)?;
        if info.dwFileAttributes & win::FILE_ATTRIBUTE_REPARSE_POINT != 0 || info.nNumberOfLinks != 1 {
            return Err(MountError::Escape);
        }
        if !final_path(&file)?.starts_with(&self.overlay) {
            return Err(MountError::Escape);
        }
        let existed = creation == win::OPEN_ALWAYS && status == ERROR_ALREADY_EXISTS;
        if existed {
            // SAFETY: this exclusive fresh handle has write access and its file pointer is at offset zero.
            if unsafe { win::SetEndOfFile(handle) } == 0 {
                return Err(io::Error::last_os_error().into());
            }
        }
        Ok((file, existed))
    }
}

fn pin_directories(path: &Path, create: bool) -> Result<Vec<File>, MountError> {
    let ancestors: Vec<_> = path.ancestors().filter(|path| path.has_root()).collect();
    let mut pins = Vec::with_capacity(ancestors.len());
    for directory in ancestors.into_iter().rev() {
        let open = || {
            OpenOptions::new()
                .read(true)
                .share_mode(win::FILE_SHARE_READ)
                .custom_flags(win::FILE_FLAG_BACKUP_SEMANTICS | win::FILE_FLAG_OPEN_REPARSE_POINT)
                .open(directory)
        };
        let file = match open() {
            Err(error) if create && missing(&error) => {
                match fs::create_dir(directory) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error.into()),
                }
                open()?
            }
            result => result?,
        };
        let info = file.metadata()?;
        if info.file_attributes() & win::FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(MountError::Escape);
        }
        if !info.is_dir() {
            return Err(io::Error::from(io::ErrorKind::NotADirectory).into());
        }
        pins.push(file);
    }
    Ok(pins)
}

fn guest_path(name: &str) -> Result<PathBuf, MountError> {
    let mut path = PathBuf::new();
    for part in name.split(['\\', '/']) {
        let stem = part
            .split('.')
            .next()
            .unwrap_or("")
            .trim_end_matches(' ')
            .to_ascii_uppercase();
        let port = stem.strip_prefix("COM").or_else(|| stem.strip_prefix("LPT"));
        if part.is_empty()
            || part.ends_with([' ', '.'])
            || part.chars().any(|c| c <= '\u{1f}' || "<>:\"|?*".contains(c))
            || matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
            || port.is_some_and(|n| matches!(n, "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"))
        {
            return Err(MountError::BadName);
        }
        path.push(part);
    }
    Ok(path)
}

fn read_file(root: &Path, name: &Path, role: PathRole, flags: u32) -> Result<File, MountError> {
    let path = root.join(name);
    let file = match OpenOptions::new()
        .read(true)
        .share_mode(win::FILE_SHARE_READ)
        .custom_flags(flags)
        .open(&path)
    {
        Err(error) if missing(&error) => {
            let (mut canonical, pending) = canonical_existing_prefix(&path).map_err(|error| {
                if missing(&error) {
                    MountError::Escape
                } else {
                    error.into()
                }
            })?;
            canonical.extend(pending.into_iter().rev());
            if !canonical.starts_with(root) {
                return Err(MountError::Escape);
            }
            return Err(error.into());
        }
        result => result?,
    };
    let final_name = final_path(&file)?;
    if !final_name.starts_with(root) || !file.metadata()?.is_file() {
        return Err(MountError::Escape);
    }
    check_ancestors(&final_name, role)?;
    Ok(file)
}

fn file_info(file: &File) -> io::Result<win::BY_HANDLE_FILE_INFORMATION> {
    let mut info = win::BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the file handle is live and the destination is a writable Win32 structure.
    if unsafe { win::GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(info)
}

fn final_path(file: &File) -> io::Result<PathBuf> {
    let mut buffer = vec![0; 260];
    loop {
        // SAFETY: the file handle is live and the buffer is writable for the supplied length.
        let len = unsafe {
            win::GetFinalPathNameByHandleW(file.as_raw_handle(), buffer.as_mut_ptr(), buffer.len() as u32, 0)
        } as usize;
        if len == 0 {
            return Err(io::Error::last_os_error());
        }
        if len < buffer.len() {
            return Ok(OsString::from_wide(&buffer[..len]).into());
        }
        buffer.resize(len.max(buffer.len() + 1), 0);
    }
}

static ACTIVE: RwLock<Option<Arc<Mount>>> = RwLock::new(None);

/// Installs the shared mount for the kernelx file shims.
pub fn install_mount(mount: Arc<Mount>) -> Result<(), MountError> {
    let mut active = ACTIVE.write().unwrap_or_else(PoisonError::into_inner);
    if active.is_some() {
        return Err(MountError::AlreadyInstalled);
    }
    *active = Some(mount);
    Ok(())
}

/// Returns the current guest mount.
pub fn active_mount() -> Option<Arc<Mount>> {
    ACTIVE.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// Removes the guest mount. Already opened files can still be closed normally.
pub fn clear_mount() -> Option<Arc<Mount>> {
    ACTIVE.write().unwrap_or_else(PoisonError::into_inner).take()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> io::Result<Self> {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(io::Error::other)?
                .as_nanos();
            let path = std::env::temp_dir().join(format!("biscuit-mount-{}-{nonce}", std::process::id()));
            fs::create_dir(&path)?;
            Ok(Self(path))
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn guard_refuses_missing_paths_through_dotdot_and_junctions() -> Result<(), MountError> {
        let temp = Temp::new()?;
        let repo = temp.0.join("repo");
        let workspace = temp.0.join("workspace");
        fs::create_dir_all(repo.join("target"))?;
        fs::create_dir_all(workspace.join("refs"))?;
        fs::write(repo.join(".git"), "gitdir: synthetic")?;
        fs::write(workspace.join("Cargo.toml"), "[ 'workspace' ] # marker")?;
        let junction = temp.0.join("alias");
        let status = std::process::Command::new("cmd.exe")
            .args(["/d", "/c", "mklink", "/j"])
            .arg(&junction)
            .arg(workspace.join("refs"))
            .output()?;
        assert!(status.status.success(), "{status:?}");

        let before = paths_refused();
        let assets = repo.join("target").join("..").join("target").join("assets");
        let overlay = junction.join("missing").join("overlay");
        let cache = workspace.join("cache");
        assert!(matches!(
            Mount::new(&assets, &overlay),
            Err(MountError::InSourceTree { role: PathRole::Assets })
        ));
        assert!(matches!(
            Mount::new(&temp.0, &overlay),
            Err(MountError::InSourceTree {
                role: PathRole::Overlay
            })
        ));
        assert!(matches!(
            outside_source_tree(&cache, PathRole::Cache),
            Err(MountError::InSourceTree { role: PathRole::Cache })
        ));
        assert_eq!(paths_refused() - before, 3);
        assert!(!assets.exists() && !overlay.exists() && !cache.exists());
        Ok(())
    }

    #[test]
    fn workspace_manifest_forms() {
        assert!(workspace_manifest("[ 'workspace' ] # marker"));
        assert!(workspace_manifest("workspace = { members = [] }"));
        assert!(workspace_manifest("\"workspace\" .members = [\"a\"]\n[package]"));
        assert!(!workspace_manifest("[package]\nworkspace = \"..\""));
        assert!(!workspace_manifest("workspaces = 1"));
        assert!(workspace_manifest(r#"["\u0077orkspace"]"#));
        assert!(workspace_manifest(r#"[[ "\U00000077orkspace" . child ]]"#));
        assert!(workspace_manifest(r#"  "\x77orkspace" . 'members' = []"#));
        assert!(!workspace_manifest(r#"["work\\space"."quoted\"key"]"#));
        assert!(!workspace_manifest("text = \"\"\"\n[workspace]\n\"\"\"\n[package]"));
        assert!(workspace_manifest("array = [\n ['workspace'], # value\n]\n[workspace]"));
    }

    #[test]
    fn undecodable_manifest_keys_fail_closed() {
        for malformed in [
            r#"["work\qspace"]"#,
            r#"["work\u123"]"#,
            r#"["\uD800"]"#,
            r#"['unterminated]"#,
            r#""unterminated = 1"#,
            r#"[valid. "bad\q"]"#,
            r#"[valid] trailing"#,
        ] {
            assert!(workspace_manifest(malformed), "{malformed}");
        }
    }

    #[test]
    fn overlay_cannot_truncate_an_asset_hard_link() -> Result<(), MountError> {
        let temp = Temp::new()?;
        let assets = temp.0.join("assets");
        let overlay = temp.0.join("write").join("overlay");
        fs::create_dir(&assets)?;
        fs::write(assets.join("file"), b"original")?;
        let mount = Mount::new(&assets, &overlay)?;
        fs::hard_link(assets.join("file"), overlay.join("file"))?;
        assert!(matches!(
            mount.open_write("file", WriteDisposition::CreateAlways),
            Err(MountError::Escape)
        ));
        assert_eq!(fs::read(assets.join("file"))?, b"original");
        fs::remove_file(overlay.join("file"))?;
        mount
            .open_write("file", WriteDisposition::CreateNew)?
            .write_all(b"overlay")?;
        let mut read = Vec::new();
        io::Read::read_to_end(&mut mount.open_read("file")?, &mut read)?;
        assert_eq!(read, b"overlay");
        Ok(())
    }
}
