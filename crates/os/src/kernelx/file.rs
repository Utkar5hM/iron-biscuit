//! Mounted Win32 file shims (spec 21 X9, [A] Win32 file APIs).

#![allow(non_snake_case)]

use crate::mount::{MountError, WriteDisposition, active_mount};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::windows::io::AsRawHandle;
use std::sync::{Arc, Mutex, PoisonError};
use windows_sys::Win32::Foundation::{
    ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, ERROR_FILENAME_EXCED_RANGE, ERROR_GEN_FAILURE, ERROR_INVALID_HANDLE,
    ERROR_INVALID_NAME, ERROR_NOT_SUPPORTED, ERROR_SUCCESS, GENERIC_READ, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE,
    SetLastError,
};
use windows_sys::Win32::Storage::FileSystem as win;
use windows_sys::Win32::System::IO::OVERLAPPED;

const FILE_TAG: usize = 0xB15C_F11E;
static FILES: Mutex<(u32, BTreeMap<u32, Arc<File>>)> = Mutex::new((0, BTreeMap::new()));

fn fail(code: u32) -> i32 {
    // SAFETY: affects only the calling thread's last-error value.
    unsafe { SetLastError(code) };
    0
}

fn error_code(error: MountError) -> u32 {
    match error {
        MountError::BadName => ERROR_INVALID_NAME,
        MountError::Io(error) => error.raw_os_error().map_or(ERROR_GEN_FAILURE, |code| code as u32),
        _ => ERROR_ACCESS_DENIED,
    }
}

fn id(handle: HANDLE) -> Option<u32> {
    (handle as usize >> 32 == FILE_TAG).then_some(handle as usize as u32)
}

fn lookup(handle: HANDLE) -> Option<Arc<File>> {
    FILES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .1
        .get(&id(handle)?)
        .cloned()
}

pub(super) fn close(handle: HANDLE) -> Option<i32> {
    let file = FILES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .1
        .remove(&id(handle)?);
    Some(if file.is_some() { 1 } else { fail(ERROR_INVALID_HANDLE) })
}

pub(super) unsafe extern "system" fn CreateFileW(
    name: *const u16,
    access: u32,
    share: u32,
    attributes: *const c_void,
    disposition: u32,
    flags: u32,
    template: HANDLE,
) -> HANDLE {
    let result = (|| {
        let mount = active_mount().ok_or(ERROR_NOT_SUPPORTED)?;
        if name.is_null() {
            return Err(ERROR_INVALID_NAME);
        }
        if !attributes.is_null()
            || !template.is_null()
            || flags & !(win::FILE_ATTRIBUTE_NORMAL | win::FILE_FLAG_OVERLAPPED) != 0
            || share & !(win::FILE_SHARE_READ | win::FILE_SHARE_WRITE | win::FILE_SHARE_DELETE) != 0
        {
            return Err(ERROR_NOT_SUPPORTED);
        }
        let mut len = 0;
        let mut terminated = false;
        while len < 32_767 {
            // SAFETY: the Win32 caller supplies a readable NUL-terminated string.
            if unsafe { *name.add(len) } == 0 {
                terminated = true;
                break;
            }
            len += 1;
        }
        if !terminated {
            return Err(ERROR_FILENAME_EXCED_RANGE);
        }
        // SAFETY: the scan above read the entire prefix before the terminator.
        let name =
            String::from_utf16(unsafe { std::slice::from_raw_parts(name, len) }).map_err(|_| ERROR_INVALID_NAME)?;
        let overlapped = flags & win::FILE_FLAG_OVERLAPPED;
        let (file, existed) = if access == GENERIC_READ && disposition == win::OPEN_EXISTING {
            let file = if overlapped != 0 {
                mount.open_read_overlapped(&name)
            } else {
                mount.open_read(&name)
            };
            (file.map_err(error_code)?, false)
        } else if access & GENERIC_WRITE != 0 && access & !(GENERIC_READ | GENERIC_WRITE) == 0 {
            let disposition = match disposition {
                win::CREATE_ALWAYS => WriteDisposition::CreateAlways,
                win::CREATE_NEW => WriteDisposition::CreateNew,
                _ => return Err(error_code(MountError::ReadOnly)),
            };
            mount
                .write(&name, disposition, access & GENERIC_READ != 0, overlapped)
                .map_err(error_code)?
        } else {
            return Err(error_code(MountError::ReadOnly));
        };
        let mut files = FILES.lock().unwrap_or_else(PoisonError::into_inner);
        let id = files.0.checked_add(1).ok_or(ERROR_GEN_FAILURE)?;
        files.0 = id;
        files.1.insert(id, Arc::new(file));
        Ok((((FILE_TAG << 32) | id as usize) as HANDLE, existed))
    })();
    match result {
        Ok((handle, existed)) => {
            fail(if existed { ERROR_ALREADY_EXISTS } else { ERROR_SUCCESS });
            handle
        }
        Err(code) => {
            fail(code);
            INVALID_HANDLE_VALUE
        }
    }
}

pub(super) unsafe extern "system" fn ReadFile(
    handle: HANDLE,
    buffer: *mut u8,
    size: u32,
    done: *mut u32,
    overlapped: *mut OVERLAPPED,
) -> i32 {
    let Some(file) = lookup(handle) else {
        return fail(ERROR_INVALID_HANDLE);
    };
    // SAFETY: the caller provides the Win32 buffers. The Arc keeps the native handle live during the call.
    unsafe { win::ReadFile(file.as_raw_handle(), buffer, size, done, overlapped) }
}

pub(super) unsafe extern "system" fn WriteFile(
    handle: HANDLE,
    buffer: *const u8,
    size: u32,
    done: *mut u32,
    overlapped: *mut OVERLAPPED,
) -> i32 {
    let Some(file) = lookup(handle) else {
        return fail(ERROR_INVALID_HANDLE);
    };
    // SAFETY: the caller provides the Win32 buffers. The Arc keeps the native handle live during the call.
    unsafe { win::WriteFile(file.as_raw_handle(), buffer, size, done, overlapped) }
}

pub(super) unsafe extern "system" fn GetFileSizeEx(handle: HANDLE, size: *mut i64) -> i32 {
    let Some(file) = lookup(handle) else {
        return fail(ERROR_INVALID_HANDLE);
    };
    // SAFETY: the caller provides the Win32 size output pointer. The Arc keeps the native handle live.
    unsafe { win::GetFileSizeEx(file.as_raw_handle(), size) }
}
