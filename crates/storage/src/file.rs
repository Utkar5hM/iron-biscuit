//! Storage files (spec 21 S2): `IDStorageFactory::OpenFile` resolves a guest path through a [`Mount`] (the X9 asset
//! mount of `biscuit-os` implements it) and hands out an `IDStorageFile` [A]\* {`Close`, `GetFileInformation`}.
//! Requests hold the file's core, so its handle stays open until the last read that uses it completed.

use crate::abi::{E_INVALIDARG, ERROR_INVALID_HANDLE, Guid, Hresult, IID_FILE, IID_IUNKNOWN, S_OK, hresult_from_win32};
use crate::com::{Iface, Obj, unknown};
use biscuit_os::mount::MountError;
use std::ffi::c_void;
use std::os::windows::io::IntoRawHandle;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use windows_sys::Win32::Foundation::{CloseHandle, ERROR_ACCESS_DENIED, ERROR_INVALID_NAME, GetLastError, HANDLE};
use windows_sys::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle};

/// Resolves guest paths to host files, read-only.
pub trait Mount: Send + Sync {
    /// Opens `path` (UTF-16, no terminator) with `GENERIC_READ`, `FILE_SHARE_READ`, `OPEN_EXISTING` and
    /// `FILE_FLAG_OVERLAPPED`, never writing anything; the caller owns the returned handle. `Err` is a Win32 error
    /// code (a refused name, an escape from the root, a missing file).
    fn open_read(&self, path: &[u16]) -> Result<HANDLE, u32>;
}

/// The X9 asset mount of `biscuit-os`: overlay first, then assets, opened for overlapped reads only.
impl Mount for biscuit_os::mount::Mount {
    fn open_read(&self, path: &[u16]) -> Result<HANDLE, u32> {
        let name = String::from_utf16(path).map_err(|_| ERROR_INVALID_NAME)?;
        self.open_read_overlapped(&name).map(|f| f.into_raw_handle() as HANDLE).map_err(|e| mount_code(&e))
    }
}

/// The Win32 code a refused open reports.
fn mount_code(e: &MountError) -> u32 {
    match e {
        MountError::BadName => ERROR_INVALID_NAME,
        MountError::Io(e) => e.raw_os_error().and_then(|c| u32::try_from(c).ok()).unwrap_or(ERROR_ACCESS_DENIED),
        _ => ERROR_ACCESS_DENIED,
    }
}

/// An open storage file.
pub struct FileCore {
    handle: HANDLE,
    /// The guest path (for error records).
    pub path: Vec<u16>,
    closed: AtomicBool,
    /// The completion port the handle is associated with (0: none); it ends with the handle.
    pub port: AtomicU64,
}

// SAFETY: a file handle may be used from any thread; reads are issued by the dispatcher only.
unsafe impl Send for FileCore {}
// SAFETY: as above; the handle is never replaced.
unsafe impl Sync for FileCore {}

impl FileCore {
    /// The handle, or `None` after `IDStorageFile::Close`.
    pub fn handle(&self) -> Option<HANDLE> {
        (!self.closed.load(Ordering::Acquire)).then_some(self.handle)
    }
}

impl Drop for FileCore {
    fn drop(&mut self) {
        // SAFETY: owned handle, closed once.
        unsafe { CloseHandle(self.handle) };
    }
}

/// The `IDStorageFile` body.
pub struct File(Arc<FileCore>);

impl Iface for File {
    const IIDS: &'static [Guid] = &[IID_IUNKNOWN, IID_FILE];
    fn vtbl() -> &'static [usize] {
        static V: OnceLock<Vec<usize>> = OnceLock::new();
        V.get_or_init(|| {
            let mut v = unknown::<Self>().to_vec();
            v.extend([close as *const () as usize, info as *const () as usize]);
            v
        })
    }
}

/// Opens `path` through `mount` and returns a new `IDStorageFile` object.
pub fn open(mount: &dyn Mount, path: &[u16]) -> Result<*mut c_void, Hresult> {
    let handle = mount.open_read(path).map_err(hresult_from_win32)?;
    Ok(Obj::create(File(Arc::new(FileCore { handle, path: path.to_vec(), closed: AtomicBool::new(false), port: AtomicU64::new(0) }))))
}

/// The core of a file object the guest passed in a request.
///
/// # Safety
/// `p` is null or a live COM object pointer.
pub unsafe fn from_com(p: *mut c_void) -> Option<Arc<FileCore>> {
    // SAFETY: caller contract.
    unsafe { Obj::<File>::from(p) }.map(|o| o.body.0.clone())
}

/// `IDStorageFile::Close`: later requests on it fail; reads in flight finish.
unsafe extern "system" fn close(this: *mut c_void) {
    // SAFETY: COM contract.
    if let Some(o) = unsafe { Obj::<File>::from(this) } {
        o.body.0.closed.store(true, Ordering::Release);
    }
}

/// `IDStorageFile::GetFileInformation`.
unsafe extern "system" fn info(this: *mut c_void, out: *mut BY_HANDLE_FILE_INFORMATION) -> Hresult {
    // SAFETY: COM contract.
    let Some(o) = (unsafe { Obj::<File>::from(this) }) else { return E_INVALIDARG };
    let Some(h) = o.body.0.handle() else { return hresult_from_win32(ERROR_INVALID_HANDLE) };
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: live handle; `out` is writable (guest contract).
    if unsafe { GetFileInformationByHandle(h, out) } == 0 {
        // SAFETY: plain call.
        return hresult_from_win32(unsafe { GetLastError() });
    }
    S_OK
}
