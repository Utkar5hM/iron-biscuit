//! Every import of `guest1`, by DLL (`raw-dylib`: no import library, no C runtime).
//!
//! All four modules are the ones the loader covers: `kernelx` (the memory and thread shims plus the System32
//! forwards of spec 17 §5.2), `xgameruntime` (the flat C exports of §6), `gameinput` and `xaudio2_9` (the absent
//! device sinks). `biscuit-inspect --deny-trap` therefore passes on this image.
//!
//! The functions are declared `safe`: each takes plain values or pointers to this image's own live statics and
//! stack, and every one of them validates its handles and pointers itself (the shims fail closed, spec 17 §1).

use core::ffi::{c_char, c_void};

/// `XAsyncBlock` (56 bytes): the caller's queue, context and completion routine, plus 32 engine bytes.
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *mut c_void,
    pub context: *mut c_void,
    pub callback: Option<unsafe extern "system" fn(*mut AsyncBlock)>,
    pub internal: [u8; 32],
}

impl AsyncBlock {
    pub const fn new(callback: Option<unsafe extern "system" fn(*mut AsyncBlock)>) -> Self {
        Self { queue: core::ptr::null_mut(), context: core::ptr::null_mut(), callback, internal: [0; 32] }
    }
}

/// `XAsyncProviderData`.
#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

/// `XSystemAnalyticsInfo`: 144 bytes.
#[repr(C)]
pub struct AnalyticsInfo {
    pub os_version: u64,
    pub hosting_os_version: u64,
    pub family: [u8; 64],
    pub form: [u8; 64],
}

/// `XSystemRuntimeInfo`: 16 bytes.
#[repr(C)]
pub struct RuntimeInfo {
    pub runtime_version: u64,
    pub available_version: u64,
}

/// `XGameSaveBlob`: 24 bytes.
#[repr(C)]
pub struct SaveBlob {
    pub name: *const c_char,
    pub size: u32,
    pub data: *mut u8,
}

/// `MEM_EXTENDED_PARAMETER` carrying one `MEM_ADDRESS_REQUIREMENTS`.
#[repr(C)]
pub struct ExtParam {
    pub kind: u64,
    pub pointer: *mut c_void,
}

/// `MEM_ADDRESS_REQUIREMENTS`.
#[repr(C)]
pub struct AddressRequirements {
    pub lowest: *mut c_void,
    pub highest: *mut c_void,
    pub alignment: usize,
}

pub type TaskCallback = unsafe extern "system" fn(*mut c_void, bool);
pub type TermCallback = unsafe extern "system" fn(*mut c_void);
pub type Provider = unsafe extern "system" fn(u32, *const ProviderData) -> i32;
pub type Work = unsafe extern "system" fn(*mut AsyncBlock) -> i32;
pub type ThreadProc = unsafe extern "system" fn(*mut c_void) -> u32;

#[link(name = "kernelx", kind = "raw-dylib")]
unsafe extern "system" {
    pub safe fn GetLastError() -> u32;
    pub safe fn SetLastError(code: u32);
    pub safe fn GetCurrentThreadId() -> u32;
    pub safe fn Sleep(ms: u32);
    pub safe fn QueryPerformanceCounter(out: *mut i64) -> i32;
    pub safe fn QueryPerformanceFrequency(out: *mut i64) -> i32;
    pub safe fn RaiseException(code: u32, flags: u32, count: u32, args: *const usize);
    pub safe fn RtlLookupFunctionEntry(pc: u64, base: *mut u64, history: *mut c_void) -> *mut c_void;
    pub safe fn RtlUnwindEx(frame: *mut c_void, target: *mut c_void, record: *mut c_void, value: *mut c_void, ctx: *mut c_void, history: *mut c_void);
    pub safe fn CreateThread(attrs: *const c_void, stack: usize, start: ThreadProc, param: *mut c_void, flags: u32, id: *mut u32) -> *mut c_void;
    pub safe fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
    pub safe fn GetExitCodeThread(handle: *mut c_void, code: *mut u32) -> i32;
    pub safe fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    pub safe fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    pub safe fn VirtualAlloc2(process: *mut c_void, base: *mut c_void, size: usize, kind: u32, protect: u32, params: *mut ExtParam, count: u32) -> *mut c_void;
    pub safe fn VirtualFree(base: *mut c_void, size: usize, kind: u32) -> i32;
    pub safe fn CreateFileMappingW(file: isize, attrs: *const c_void, protect: u32, high: u32, low: u32, name: *const u16) -> *mut c_void;
    pub safe fn MapViewOfFile3(
        mapping: *mut c_void,
        process: *mut c_void,
        base: *mut c_void,
        offset: u64,
        size: usize,
        kind: u32,
        protect: u32,
        params: *mut ExtParam,
        count: u32,
    ) -> *mut c_void;
    pub safe fn UnmapViewOfFile2(process: *mut c_void, base: *mut c_void, flags: u32) -> i32;
    pub safe fn CloseHandle(handle: *mut c_void) -> i32;
}

#[link(name = "xgameruntime", kind = "raw-dylib")]
unsafe extern "system" {
    pub safe fn XTaskQueueCreate(work: u32, completion: u32, queue: *mut *mut c_void) -> i32;
    pub safe fn XTaskQueueDuplicateHandle(queue: *mut c_void, out: *mut *mut c_void) -> i32;
    pub safe fn XTaskQueueDispatch(queue: *mut c_void, port: u32, timeout_ms: u32) -> bool;
    pub safe fn XTaskQueueCloseHandle(queue: *mut c_void);
    pub safe fn XTaskQueueTerminate(queue: *mut c_void, wait: u8, context: *mut c_void, callback: Option<TermCallback>) -> i32;
    pub safe fn XTaskQueueSubmitCallback(queue: *mut c_void, port: u32, context: *mut c_void, callback: Option<TaskCallback>) -> i32;
    pub safe fn XTaskQueueSubmitDelayedCallback(queue: *mut c_void, port: u32, delay_ms: u32, context: *mut c_void, callback: Option<TaskCallback>) -> i32;
    pub safe fn XTaskQueueGetCurrentProcessTaskQueue(queue: *mut *mut c_void) -> bool;
    pub safe fn XAsyncGetStatus(block: *mut AsyncBlock, wait: u8) -> i32;
    pub safe fn XAsyncGetResultSize(block: *mut AsyncBlock, size: *mut usize) -> i32;
    pub safe fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> i32;
    pub safe fn XAsyncBegin(block: *mut AsyncBlock, context: *mut c_void, identity: *const c_void, name: *const c_char, provider: Option<Provider>) -> i32;
    pub safe fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> i32;
    pub safe fn XAsyncComplete(block: *mut AsyncBlock, result: i32, required_size: usize);
    pub safe fn XAsyncGetResult(block: *mut AsyncBlock, identity: *const c_void, size: usize, buffer: *mut c_void, used: *mut usize) -> i32;

    pub safe fn XSystemGetDeviceType() -> u32;
    pub safe fn XSystemGetAnalyticsInfo() -> AnalyticsInfo;
    pub safe fn XSystemGetRuntimeInfo() -> RuntimeInfo;

    pub safe fn XUserAddAsync(options: u32, block: *mut AsyncBlock) -> i32;
    pub safe fn XUserAddResult(block: *mut AsyncBlock, user: *mut usize) -> i32;
    pub safe fn XUserGetId(user: usize, id: *mut u64) -> i32;
    pub safe fn XUserGetLocalId(user: usize, id: *mut u64) -> i32;
    pub safe fn XUserGetGamertag(user: usize, component: u32, size: usize, buffer: *mut c_char, used: *mut usize) -> i32;
    pub safe fn XUserGetState(user: usize, state: *mut u32) -> i32;
    pub safe fn XUserDuplicateHandle(user: usize, out: *mut usize) -> i32;
    pub safe fn XUserCloseHandle(user: usize);
    pub safe fn XUserGetMaxUsers(out: *mut u32) -> i32;

    pub safe fn XGameSaveInitializeProviderAsync(user: usize, config: *const c_char, sync_on_demand: u8, block: *mut AsyncBlock) -> i32;
    pub safe fn XGameSaveInitializeProviderResult(block: *mut AsyncBlock, provider: *mut usize) -> i32;
    pub safe fn XGameSaveCloseProvider(provider: usize);
    pub safe fn XGameSaveCreateContainer(provider: usize, name: *const c_char, out: *mut usize) -> i32;
    pub safe fn XGameSaveCloseContainer(container: usize);
    pub safe fn XGameSaveCreateUpdate(container: usize, display: *const c_char, out: *mut usize) -> i32;
    pub safe fn XGameSaveCloseUpdate(update: usize);
    pub safe fn XGameSaveSubmitBlobWrite(update: usize, name: *const c_char, data: *const u8, byte_count: usize) -> i32;
    pub safe fn XGameSaveSubmitBlobDelete(update: usize, name: *const c_char) -> i32;
    pub safe fn XGameSaveSubmitUpdate(update: usize) -> i32;
    pub safe fn XGameSaveReadBlobDataAsync(container: usize, names: *const *const c_char, count: u32, block: *mut AsyncBlock) -> i32;
    pub safe fn XGameSaveReadBlobDataResult(block: *mut AsyncBlock, size: usize, blobs: *mut SaveBlob, count: *mut u32) -> i32;
    pub safe fn XGameSaveDeleteContainer(provider: usize, name: *const c_char) -> i32;
}

#[link(name = "gameinput", kind = "raw-dylib")]
unsafe extern "system" {
    pub safe fn GameInputCreate(out: *mut *mut c_void) -> i32;
}

#[link(name = "xaudio2_9", kind = "raw-dylib")]
unsafe extern "system" {
    pub safe fn XAudio2Create(out: *mut *mut c_void, flags: u32, processor: u32) -> i32;
}
