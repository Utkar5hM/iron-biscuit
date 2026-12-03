//! Every import of `guest3` beyond `guest2`'s and the thin storage COM calls it makes. Vtable order, IIDs and x64
//! struct layouts are those of the public PC DirectStorage SDK 1.2.3 `dstorage.h`; `IBiscuitStorageQueue` is the
//! project's own.

// Every item carries the name of the `dstorage.h` or Win32 entity it mirrors; per-item prose would only repeat it.
#![allow(missing_docs)]

use crate::d3d::{Guid, Obj};
use biscuit_guests::slice8::Tile;
use core::ffi::c_void;
use core::ptr::{null, null_mut};

#[link(name = "biscuit_storage", kind = "raw-dylib")]
unsafe extern "system" {
    pub safe fn BiscuitStorageGetFactory(riid: *const Guid, ppv: *mut Obj) -> i32;
}

#[link(name = "kernelx", kind = "raw-dylib")]
unsafe extern "system" {
    pub safe fn Sleep(ms: u32);
    pub safe fn CreateFileW(name: *const u16, access: u32, share: u32, attrs: *const c_void, disposition: u32, flags: u32, template: *mut c_void) -> *mut c_void;
    pub safe fn WriteFile(file: *mut c_void, data: *const u8, bytes: u32, done: *mut u32, overlapped: *mut c_void) -> i32;
}

pub static IID_FACTORY: Guid = crate::d3d::guid(0x6924_ea0c, 0xc3cd, 0x4826, 0xb10a_f64f_4ed9_27c1);
pub static IID_FILE: Guid = crate::d3d::guid(0x5de9_5e7b, 0x955a, 0x4868, 0xa73c_243b_29f4_b8da);
pub static IID_STATUS_ARRAY: Guid = crate::d3d::guid(0x8239_7587, 0x7cd5, 0x453b, 0xa02e_3137_9bd6_4656);
pub static IID_QUEUE: Guid = crate::d3d::guid(0xcfdb_d83f, 0x9e06, 0x4fda, 0x8ea5_6904_2137_f49b);
pub static IID_BISCUIT_QUEUE: Guid = crate::d3d::guid(0x3c7e_51a9, 0x0b62, 0x4d18, 0x9f4e_2a61_d07c_85b3);

pub const E_ABORT: i32 = 0x8000_4004_u32 as i32;
pub const E_PENDING: i32 = 0x8000_000A_u32 as i32;

/// `DSTORAGE_QUEUE_DESC`.
#[repr(C)]
pub struct QueueDesc {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub name: *const u8,
    pub device: Obj,
}

/// `DSTORAGE_QUEUE_INFO`.
#[repr(C)]
pub struct QueueInfo {
    pub desc: QueueDesc,
    pub empty_slot_count: u16,
    pub request_count_until_auto_submit: u16,
}

/// `DSTORAGE_REQUEST`.
#[repr(C)]
pub struct Request {
    pub options: [u64; 2],
    pub source: [u64; 3],
    pub destination: [u64; 5],
    pub uncompressed_size: u32,
    pub tag: u64,
    pub name: *const u8,
}

const _: () = assert!(size_of::<QueueDesc>() == 32 && size_of::<QueueInfo>() == 40 && size_of::<Request>() == 104);

/// A request destination.
#[derive(Clone, Copy)]
pub enum Dest {
    Memory(*mut u8, u32),
    Buffer(Obj, u64, u32),
    /// Subresource and box `[width, height]` from the origin.
    Region(Obj, u32, u32, u32),
    Multi(Obj),
}

impl Request {
    /// `len` file bytes from `offset` of `file`, decoded by `codec` into `size` bytes at `dest`.
    pub fn file(file: Obj, offset: u64, len: u32, codec: u32, size: u32, dest: Dest) -> Self {
        let (ty, d): (u64, [u64; 5]) = match dest {
            Dest::Memory(p, n) => (0, [p as u64, u64::from(n), 0, 0, 0]),
            Dest::Buffer(r, at, n) => (1, [r as u64, at, u64::from(n), 0, 0]),
            // The subresource, then the box {left 0, top 0, front 0, right w, bottom h, back 1} in 32-bit steps.
            Dest::Region(r, sub, w, h) => (2, [r as u64, u64::from(sub), 0, u64::from(w) | u64::from(h) << 32, 1]),
            Dest::Multi(r) => (3, [r as u64, 0, 0, 0, 0]),
        };
        Self { options: [u64::from(codec), ty << 1], source: [file as u64, offset, u64::from(len)], destination: d, uncompressed_size: size, tag: 0, name: null() }
    }
}

macro_rules! com {
    ($obj:expr, $index:expr, ($($ty:ty),*) -> $ret:ty, $($arg:expr),*) => {{
        let obj: Obj = $obj;
        // SAFETY: a live interface of this process, called with the signature of the slot; every pointer argument
        // names live memory of this image for the duration of the call.
        unsafe { crate::d3d::slot::<unsafe extern "system" fn(Obj $(, $ty)*) -> $ret>(obj, $index)(obj $(, $arg)*) }
    }};
}

pub fn create_queue(factory: Obj, capacity: u16, out: *mut Obj) -> i32 {
    let desc = QueueDesc { source_type: 0, capacity, priority: 0, name: null(), device: null_mut() };
    com!(factory, 3, (*const QueueDesc, *const Guid, *mut Obj) -> i32, &desc, &IID_QUEUE, out)
}

pub fn open_file(factory: Obj, path: *const u16, out: *mut Obj) -> i32 {
    com!(factory, 4, (*const u16, *const Guid, *mut Obj) -> i32, path, &IID_FILE, out)
}

pub fn create_status_array(factory: Obj, capacity: u32, out: *mut Obj) -> i32 {
    com!(factory, 5, (u32, *const u8, *const Guid, *mut Obj) -> i32, capacity, null(), &IID_STATUS_ARRAY, out)
}

pub fn set_staging(factory: Obj, bytes: u32) -> i32 {
    com!(factory, 7, (u32) -> i32, bytes)
}

pub fn enqueue(q: Obj, r: &Request) {
    com!(q, 3, (*const Request) -> (), r);
}

pub fn enqueue_status(q: Obj, array: Obj, index: u32) {
    com!(q, 4, (Obj, u32) -> (), array, index);
}

pub fn enqueue_signal(q: Obj, fence: Obj, value: u64) {
    com!(q, 5, (Obj, u64) -> (), fence, value);
}

pub fn submit(q: Obj) {
    com!(q, 6, () -> (),);
}

pub fn cancel(q: Obj, mask: u64, value: u64) {
    com!(q, 7, (u64, u64) -> (), mask, value);
}

pub fn close_queue(q: Obj) {
    com!(q, 8, () -> (),);
}

pub fn query_info(q: Obj, out: *mut QueueInfo) {
    com!(q, 11, (*mut QueueInfo) -> (), out);
}

pub fn enqueue_tiled(q: Obj, r: &Request, tile: &Tile) -> i32 {
    com!(q, 3, (*const Request, *const Tile) -> i32, r, tile)
}

pub fn is_complete(a: Obj, index: u32) -> bool {
    com!(a, 3, (u32) -> u8, index) != 0
}

pub fn status_hr(a: Obj, index: u32) -> i32 {
    com!(a, 4, (u32) -> i32, index)
}
