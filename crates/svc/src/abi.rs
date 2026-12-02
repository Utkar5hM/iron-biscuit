//! `#[repr(C)]` layouts shared with the guest [A public GDK reference: `XSystem`, `XGameSave` declarations].

use std::ffi::c_char;
use std::mem::size_of;

/// `XVersion`: a union of `{u16 major, minor, build, revision}` and `u64 Value`. Only the raw value is used here,
/// so the field order of the 16-bit view is never relied on.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XVersion {
    /// `XVersion::Value`.
    pub value: u64,
}

/// `XSystemAnalyticsInfo`, returned by value (hidden result pointer in `RCX`, echoed in `RAX`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XSystemAnalyticsInfo {
    /// `osVersion`.
    pub os_version: XVersion,
    /// `hostingOsVersion`.
    pub hosting_os_version: XVersion,
    /// `family`, NUL-terminated.
    pub family: [c_char; 64],
    /// `form`, NUL-terminated.
    pub form: [c_char; 64],
}

/// `XSystemRuntimeInfo`, returned by value (16 bytes: hidden result pointer on Win64, as every aggregate that is not
/// 1, 2, 4 or 8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XSystemRuntimeInfo {
    /// `runtimeVersion`.
    pub runtime_version: XVersion,
    /// `availableVersion`.
    pub available_version: XVersion,
}

/// `XGameSaveBlobInfo`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XGameSaveBlobInfo {
    /// `name`: points into the caller's result buffer.
    pub name: *const c_char,
    /// `size` in bytes.
    pub size: u32,
}

/// `XGameSaveBlob`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XGameSaveBlob {
    /// `info`.
    pub info: XGameSaveBlobInfo,
    /// `data`: points into the caller's result buffer.
    pub data: *mut u8,
}

/// `XGameSaveContainerInfo` (layout only: the calls that return it are not implemented in Slice 6).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XGameSaveContainerInfo {
    /// `name`.
    pub name: *const c_char,
    /// `displayName`.
    pub display_name: *const c_char,
    /// `blobCount`.
    pub blob_count: u32,
    /// `totalSize`.
    pub total_size: u64,
    /// `lastModifiedTime` (`time_t`, 64-bit).
    pub last_modified_time: i64,
    /// `needsSync`.
    pub needs_sync: bool,
}

const _: () = assert!(size_of::<XVersion>() == 8);
const _: () = assert!(size_of::<XSystemAnalyticsInfo>() == 144);
const _: () = assert!(size_of::<XSystemRuntimeInfo>() == 16);
const _: () = assert!(size_of::<XGameSaveBlobInfo>() == 16);
const _: () = assert!(size_of::<XGameSaveBlob>() == 24);
const _: () = assert!(size_of::<XGameSaveContainerInfo>() == 48);
