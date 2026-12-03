//! File reads for the dispatcher (spec 21 L1; owner amendment, §10): the public Win32 IoRing API **[A]** (Microsoft
//! Learn, `ioringapi.h`: `CreateIoRing`, `BuildIoRingReadFile`, `SubmitIoRing`, `PopIoRingCompletion`,
//! `SetIoRingCompletionEvent`, `BuildIoRingCancelRequest`, `QueryIoRingCapabilities`) when the OS offers it with a
//! completion event, else plain overlapped `ReadFile` on an I/O completion port **[A]**. The IoRing entry points are
//! looked up at run time, so a system without them falls back instead of failing to load.
//!
//! Both backends have one waker the queues and the codec pool use to interrupt [`Io::wait`]. Reads complete in any
//! order; each carries the caller's key. A cancelled read completes with `ERROR_OPERATION_ABORTED`.

use std::collections::HashMap;
use std::ffi::c_void;
use windows_sys::Win32::Foundation::{CloseHandle, ERROR_IO_PENDING, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    HIORING, IORING_BUFFER_REF, IORING_BUFFER_REF_0, IORING_CAPABILITIES, IORING_CQE, IORING_CREATE_FLAGS, IORING_FEATURE_SET_COMPLETION_EVENT,
    IORING_HANDLE_REF, IORING_HANDLE_REF_0, IORING_REF_RAW, IORING_VERSION, IORING_VERSION_1, ReadFile,
};
use windows_sys::Win32::System::IO::{CancelIoEx, CreateIoCompletionPort, GetOverlappedResult, GetQueuedCompletionStatusEx, OVERLAPPED, OVERLAPPED_ENTRY, PostQueuedCompletionStatus};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent, WaitForMultipleObjects};

/// `ERROR_HANDLE_EOF`.
pub const ERROR_HANDLE_EOF: u32 = 38;
/// IoRing submission queue entries (reads in flight are capped below it).
pub const RING_ENTRIES: u32 = 256;
const CANCEL_KEY: usize = usize::MAX;

/// One read: `len` bytes at `offset` of `file` into `buf` (which stays valid until its completion).
pub struct Read {
    /// Caller key.
    pub key: u64,
    /// An overlapped file handle.
    pub file: HANDLE,
    /// File offset.
    pub offset: u64,
    /// Destination.
    pub buf: *mut u8,
    /// Bytes.
    pub len: u32,
}

/// A completed read: bytes transferred, or a Win32 error code.
pub struct Done {
    /// Caller key.
    pub key: u64,
    /// Result.
    pub result: Result<u32, u32>,
}

/// Interrupts [`Io::wait`] from any thread.
#[derive(Clone, Copy)]
pub enum Waker {
    /// IoRing backend: an auto-reset event.
    Event(usize),
    /// Port backend: a completion port.
    Port(usize),
}

impl Waker {
    /// Wakes the dispatcher.
    pub fn wake(self) {
        // SAFETY: handles owned by the `Io` the dispatcher keeps alive for the runtime's lifetime.
        unsafe {
            match self {
                Self::Event(h) => SetEvent(h as HANDLE),
                Self::Port(h) => PostQueuedCompletionStatus(h as HANDLE, 0, 0, std::ptr::null()),
            };
        }
    }
}

type QueryCaps = unsafe extern "system" fn(*mut IORING_CAPABILITIES) -> i32;
type Create = unsafe extern "system" fn(IORING_VERSION, IORING_CREATE_FLAGS, u32, u32, *mut HIORING) -> i32;
type BuildRead = unsafe extern "system" fn(HIORING, IORING_HANDLE_REF, IORING_BUFFER_REF, u32, u64, usize, i32) -> i32;
type BuildCancel = unsafe extern "system" fn(HIORING, IORING_HANDLE_REF, usize, usize) -> i32;
type Submit = unsafe extern "system" fn(HIORING, u32, u32, *mut u32) -> i32;
type Pop = unsafe extern "system" fn(HIORING, *mut IORING_CQE) -> i32;
type SetEventFn = unsafe extern "system" fn(HIORING, HANDLE) -> i32;
type CloseRing = unsafe extern "system" fn(HIORING) -> i32;

struct RingFns {
    build_read: BuildRead,
    build_cancel: BuildCancel,
    submit: Submit,
    pop: Pop,
    close: CloseRing,
}

/// The IoRing backend.
pub struct RingIo {
    f: RingFns,
    ring: HIORING,
    done_event: HANDLE,
    wake_event: HANDLE,
    files: HashMap<u64, HANDLE>,
}

/// The completion-port backend.
pub struct PortIo {
    port: HANDLE,
    associated: Vec<HANDLE>,
    ops: HashMap<u64, Box<Op>>,
}

#[repr(C)]
struct Op {
    ovl: OVERLAPPED,
    key: u64,
    file: HANDLE,
}

/// The read backend.
pub enum Io {
    /// IoRing.
    Ring(RingIo),
    /// Overlapped `ReadFile` on a completion port.
    Port(PortIo),
}

// SAFETY: the backend is created on the installing thread and then owned by the dispatcher thread alone; its handles
// may be used from any thread.
unsafe impl Send for Io {}

fn hr_code(hr: i32) -> u32 {
    if (hr as u32 >> 16) & 0x1FFF == 7 { hr as u32 & 0xFFFF } else { 30 } // ERROR_READ_FAULT for a non-Win32 failure
}

impl RingIo {
    fn new() -> Option<Self> {
        let name: Vec<u16> = "api-ms-win-core-ioring-l1-1-0.dll\0".encode_utf16().collect();
        // SAFETY: plain call with a NUL-terminated name.
        let lib = unsafe { LoadLibraryW(name.as_ptr()) };
        if lib.is_null() {
            return None;
        }
        // SAFETY: each symbol, when present, has the signature of `ioringapi.h` [A] (as declared by windows-sys).
        let sym = |n: &[u8]| unsafe { GetProcAddress(lib, n.as_ptr()) };
        macro_rules! get {
            ($n:literal, $t:ty) => {
                // SAFETY: see `sym`.
                unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, $t>(sym($n)?) }
            };
        }
        let caps_fn = get!(b"QueryIoRingCapabilities\0", QueryCaps);
        let create = get!(b"CreateIoRing\0", Create);
        let set_event = get!(b"SetIoRingCompletionEvent\0", SetEventFn);
        let f = RingFns {
            build_read: get!(b"BuildIoRingReadFile\0", BuildRead),
            build_cancel: get!(b"BuildIoRingCancelRequest\0", BuildCancel),
            submit: get!(b"SubmitIoRing\0", Submit),
            pop: get!(b"PopIoRingCompletion\0", Pop),
            close: get!(b"CloseIoRing\0", CloseRing),
        };
        let mut caps = IORING_CAPABILITIES::default();
        // SAFETY: writable struct.
        if unsafe { caps_fn(&mut caps) } < 0 || caps.MaxVersion < IORING_VERSION_1 || caps.FeatureFlags & IORING_FEATURE_SET_COMPLETION_EVENT == 0 {
            return None;
        }
        let mut ring: HIORING = std::ptr::null_mut();
        // SAFETY: valid arguments; the ring is closed in `Drop`.
        if unsafe { create(caps.MaxVersion, IORING_CREATE_FLAGS::default(), RING_ENTRIES, RING_ENTRIES * 2, &mut ring) } < 0 {
            return None;
        }
        // SAFETY: plain calls: two auto-reset events.
        let (done_event, wake_event) = unsafe { (CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()), CreateEventW(std::ptr::null(), 0, 0, std::ptr::null())) };
        let this = Self { f, ring, done_event, wake_event, files: HashMap::new() };
        // SAFETY: live ring and event.
        if done_event.is_null() || wake_event.is_null() || unsafe { set_event(ring, done_event) } < 0 {
            return None; // `Drop` releases what was created
        }
        Some(this)
    }

    fn handle(file: HANDLE) -> IORING_HANDLE_REF {
        IORING_HANDLE_REF { Kind: IORING_REF_RAW, Handle: IORING_HANDLE_REF_0 { Handle: file } }
    }
}

impl Drop for RingIo {
    fn drop(&mut self) {
        // SAFETY: owned objects, released once.
        unsafe {
            if !self.ring.is_null() {
                (self.f.close)(self.ring);
            }
            for h in [self.done_event, self.wake_event] {
                if !h.is_null() {
                    CloseHandle(h);
                }
            }
        }
    }
}

impl Drop for PortIo {
    fn drop(&mut self) {
        // SAFETY: owned port.
        unsafe { CloseHandle(self.port) };
    }
}

impl Io {
    /// IoRing when available, else the completion port; `None` when neither can be created.
    pub fn new() -> Option<Self> {
        if let Some(r) = RingIo::new() {
            return Some(Self::Ring(r));
        }
        // SAFETY: plain call creating a new port.
        let port = unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, std::ptr::null_mut(), 0, 1) };
        (!port.is_null()).then(|| Self::Port(PortIo { port, associated: Vec::new(), ops: HashMap::new() }))
    }

    /// The backend's name, for reports.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Ring(_) => "ioring",
            Self::Port(_) => "overlapped-iocp",
        }
    }

    /// The waker of this backend.
    pub fn waker(&self) -> Waker {
        match self {
            Self::Ring(r) => Waker::Event(r.wake_event as usize),
            Self::Port(p) => Waker::Port(p.port as usize),
        }
    }

    /// Starts `r`. `Err(None)` when the backend is momentarily full (retry later); `Err(Some(code))` is a failure,
    /// and an immediate failure of the port backend is reported through `done` instead.
    ///
    /// # Safety
    /// `r.file` is an open overlapped file handle and `r.buf` stays valid and untouched until `r.key` completes.
    pub unsafe fn start(&mut self, r: Read, done: &mut Vec<Done>) -> Result<(), Option<u32>> {
        match self {
            Self::Ring(ring) => {
                let buf = IORING_BUFFER_REF { Kind: IORING_REF_RAW, Buffer: IORING_BUFFER_REF_0 { Address: r.buf.cast::<c_void>() } };
                // SAFETY: caller contract; live ring.
                let hr = unsafe { (ring.f.build_read)(ring.ring, RingIo::handle(r.file), buf, r.len, r.offset, r.key as usize, 0) };
                if hr < 0 {
                    return Err(None);
                }
                ring.files.insert(r.key, r.file);
                // SAFETY: live ring; no wait.
                let hr = unsafe { (ring.f.submit)(ring.ring, 0, 0, std::ptr::null_mut()) };
                if hr < 0 { Err(Some(hr_code(hr))) } else { Ok(()) }
            }
            Self::Port(p) => {
                if !p.associated.contains(&r.file) {
                    // SAFETY: caller contract; associates the handle with our port once.
                    if unsafe { CreateIoCompletionPort(r.file, p.port, 0, 0) }.is_null() {
                        // SAFETY: plain call.
                        return Err(Some(unsafe { GetLastError() }));
                    }
                    p.associated.push(r.file);
                }
                let mut op = Box::new(Op { ovl: OVERLAPPED::default(), key: r.key, file: r.file });
                op.ovl.Anonymous.Anonymous.Offset = r.offset as u32;
                op.ovl.Anonymous.Anonymous.OffsetHigh = (r.offset >> 32) as u32;
                // SAFETY: caller contract; the boxed OVERLAPPED stays at a fixed address until its completion packet.
                let ok = unsafe { ReadFile(r.file, r.buf, r.len, std::ptr::null_mut(), &mut op.ovl) };
                // SAFETY: plain call.
                let err = if ok == 0 { unsafe { GetLastError() } } else { 0 };
                if ok == 0 && err != ERROR_IO_PENDING {
                    done.push(Done { key: r.key, result: Err(err) }); // no packet is queued for this read
                } else {
                    p.ops.insert(r.key, op);
                }
                Ok(())
            }
        }
    }

    /// Cancels read `key` if it is in flight; it still completes (aborted or done).
    pub fn cancel(&mut self, key: u64) {
        match self {
            Self::Ring(r) => {
                if let Some(&file) = r.files.get(&key) {
                    // SAFETY: live ring; the cancel entry names the read's own key.
                    unsafe {
                        if (r.f.build_cancel)(r.ring, RingIo::handle(file), key as usize, CANCEL_KEY) >= 0 {
                            (r.f.submit)(r.ring, 0, 0, std::ptr::null_mut());
                        }
                    }
                }
            }
            Self::Port(p) => {
                if let Some(op) = p.ops.get(&key) {
                    // SAFETY: the OVERLAPPED of a read in flight on `op.file`.
                    unsafe { CancelIoEx(op.file, &op.ovl) };
                }
            }
        }
    }

    /// Waits up to `ms` milliseconds (`u32::MAX`: no limit) for a completion or a wake, then collects completions.
    pub fn wait(&mut self, ms: u32, done: &mut Vec<Done>) {
        match self {
            Self::Ring(r) => {
                let handles = [r.wake_event, r.done_event];
                // SAFETY: live events.
                unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, ms) };
                let mut cqe = IORING_CQE::default();
                // SAFETY: live ring; `cqe` is writable. `S_OK` means one entry was popped.
                while unsafe { (r.f.pop)(r.ring, &mut cqe) } == 0 {
                    if cqe.UserData == CANCEL_KEY {
                        continue;
                    }
                    let key = cqe.UserData as u64;
                    r.files.remove(&key);
                    let result = if cqe.ResultCode < 0 { Err(hr_code(cqe.ResultCode)) } else { Ok(cqe.Information as u32) };
                    done.push(Done { key, result });
                }
            }
            Self::Port(p) => {
                let mut entries = [OVERLAPPED_ENTRY::default(); 32];
                let mut n = 0u32;
                // SAFETY: live port; writable entries.
                if unsafe { GetQueuedCompletionStatusEx(p.port, entries.as_mut_ptr(), 32, &mut n, ms, 0) } == 0 {
                    return;
                }
                for e in &entries[..n as usize] {
                    if e.lpOverlapped.is_null() {
                        continue; // a wake
                    }
                    // SAFETY: every OVERLAPPED we queue is the first field of a boxed `Op` kept in `ops`.
                    let key = unsafe { (*e.lpOverlapped.cast::<Op>()).key };
                    let Some(op) = p.ops.remove(&key) else { continue };
                    let mut bytes = 0u32;
                    // SAFETY: a completed read of `op.file`; no wait.
                    let ok = unsafe { GetOverlappedResult(op.file, &op.ovl, &mut bytes, 0) };
                    // SAFETY: plain call.
                    let result = if ok == 0 { Err(unsafe { GetLastError() }) } else { Ok(bytes) };
                    done.push(Done { key, result });
                }
            }
        }
    }
}
