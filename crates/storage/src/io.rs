//! File reads for the dispatcher (spec 21 L1; owner amendment, §10): the public Win32 IoRing API **[A]** (Microsoft
//! Learn, `ioringapi.h`: `CreateIoRing`, `BuildIoRingReadFile`, `SubmitIoRing`, `PopIoRingCompletion`,
//! `SetIoRingCompletionEvent`, `BuildIoRingCancelRequest`, `QueryIoRingCapabilities`) when the OS offers it with a
//! completion event, else plain overlapped `ReadFile` on an I/O completion port **[A]**. The IoRing entry points are
//! looked up at run time, so a system without them falls back instead of failing to load.
//!
//! Both backends have one waker the queues and the codec pool use to interrupt [`Io::wait`]. Reads complete in any
//! order; each carries the caller's key. A cancelled read completes with `ERROR_OPERATION_ABORTED`. A read built into
//! the ring stays queued there until a `SubmitIoRing` succeeds: a failed submit is retried by every later call
//! ([`Io::backlog`]), so a buffer is never released under a queued entry. Retries are bounded: once submits have
//! failed [`MAX_SUBMIT_TRIES`] times over [`MAX_SUBMIT_STALL`], the ring takes no new read, waits for the reads it did
//! submit to complete, is closed (so no entry can still name a buffer), completes every never-submitted read with the
//! submit's error and is replaced by a new ring. If no new ring can be created, later reads fail at once.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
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
/// Failed `SubmitIoRing` calls in a row before the ring is given up (with [`MAX_SUBMIT_STALL`]).
pub const MAX_SUBMIT_TRIES: u32 = 16;
/// Time since the first failed submit of a run before the ring is given up (with [`MAX_SUBMIT_TRIES`]).
pub const MAX_SUBMIT_STALL: Duration = Duration::from_millis(100);
/// `ERROR_READ_FAULT`: the code of a read that a ring which cannot be replaced refuses.
const ERROR_READ_FAULT: u32 = 30;
/// Identity of a completion port backend (handle values are reused, port objects are not).
static PORT_IDS: AtomicU64 = AtomicU64::new(1);

/// One read: `len` bytes at `offset` of `file` into `buf` (which stays valid until its completion).
pub struct Read<'a> {
    /// Caller key.
    pub key: u64,
    /// An overlapped file handle.
    pub file: HANDLE,
    /// The port this handle is associated with (0: none), owned by the file object, so a closed handle's value reused
    /// by a new file starts unassociated.
    pub port: &'a AtomicU64,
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
    create: Create,
    set_event: SetEventFn,
    version: IORING_VERSION,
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
    /// Entries were built but their `SubmitIoRing` failed.
    unsubmitted: bool,
    /// Entries built and not yet taken by a submit, in build order: a read's key, or `None` for a cancel.
    queued: VecDeque<Option<u64>>,
    /// The current run of failed submits: when it began, how many, the last `HRESULT`.
    failing: Option<(Instant, u32, i32)>,
    /// Given up and not replaced: the Win32 code every later read fails with.
    dead: Option<u32>,
}

/// The completion-port backend.
pub struct PortIo {
    port: HANDLE,
    id: u64,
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
        let f = RingFns {
            create: get!(b"CreateIoRing\0", Create),
            set_event: get!(b"SetIoRingCompletionEvent\0", SetEventFn),
            version: IORING_VERSION_1,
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
        let f = RingFns { version: caps.MaxVersion, ..f };
        // SAFETY: plain calls: two auto-reset events.
        let (done_event, wake_event) = unsafe { (CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()), CreateEventW(std::ptr::null(), 0, 0, std::ptr::null())) };
        let mut this = Self { f, ring: std::ptr::null_mut(), done_event, wake_event, files: HashMap::new(), unsubmitted: false, queued: VecDeque::new(), failing: None, dead: None };
        if done_event.is_null() || wake_event.is_null() {
            return None; // `Drop` releases what was created
        }
        this.ring = this.open()?;
        Some(this)
    }

    /// A new ring signalling `done_event`; `None` when it cannot be created.
    fn open(&self) -> Option<HIORING> {
        let mut ring: HIORING = std::ptr::null_mut();
        // SAFETY: valid arguments; the ring is closed in `Drop` or by `give_up`.
        if unsafe { (self.f.create)(self.f.version, IORING_CREATE_FLAGS::default(), RING_ENTRIES, RING_ENTRIES * 2, &mut ring) } < 0 {
            return None;
        }
        // SAFETY: live ring and event.
        if unsafe { (self.f.set_event)(ring, self.done_event) } < 0 {
            // SAFETY: the ring created above, closed once.
            unsafe { (self.f.close)(ring) };
            return None;
        }
        Some(ring)
    }

    fn handle(file: HANDLE) -> IORING_HANDLE_REF {
        IORING_HANDLE_REF { Kind: IORING_REF_RAW, Handle: IORING_HANDLE_REF_0 { Handle: file } }
    }

    /// Submits the entries built since the last successful submit; on failure the ones it did not take stay queued for
    /// the next try, and the run of failures is counted.
    fn flush(&mut self) {
        if self.ring.is_null() {
            return;
        }
        let mut taken = 0u32;
        // SAFETY: live ring; no wait; `taken` is writable.
        let hr = unsafe { (self.f.submit)(self.ring, 0, 0, &mut taken) };
        if hr >= 0 {
            self.queued.clear();
            self.failing = None;
            self.unsubmitted = false;
            return;
        }
        // A failed submit may still have taken the first entries: those are in flight and complete normally.
        self.queued.drain(..(taken as usize).min(self.queued.len()));
        if self.queued.is_empty() {
            (self.failing, self.unsubmitted) = (None, false);
            return;
        }
        self.unsubmitted = true;
        let (since, tries, _) = self.failing.unwrap_or((Instant::now(), 0, hr));
        self.failing = Some((since, tries + 1, hr));
    }

    /// Persistent submit failure: once no submitted read is left in flight, closes the ring (no entry can name a
    /// buffer after that), completes every never-submitted read with the submit's error and opens a new ring.
    fn give_up(&mut self, done: &mut Vec<Done>) {
        let Some((since, tries, hr)) = self.failing else { return };
        if tries < MAX_SUBMIT_TRIES || since.elapsed() < MAX_SUBMIT_STALL {
            return;
        }
        let unsent: Vec<u64> = self.queued.iter().flatten().copied().collect();
        if self.files.keys().any(|k| !unsent.contains(k)) {
            return; // a submitted read still owns its buffer: wait for its completion
        }
        // SAFETY: the live ring, closed once; nothing in flight references a buffer (checked above).
        unsafe { (self.f.close)(self.ring) };
        let code = hr_code(hr);
        for key in unsent {
            self.files.remove(&key);
            done.push(Done { key, result: Err(code) });
        }
        self.queued.clear();
        (self.failing, self.unsubmitted) = (None, false);
        match self.open() {
            Some(ring) => self.ring = ring,
            None => (self.ring, self.dead) = (std::ptr::null_mut(), Some(code)),
        }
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
        RingIo::new().map(Self::Ring).or_else(Self::port)
    }

    /// The completion-port backend alone.
    fn port() -> Option<Self> {
        // SAFETY: plain call creating a new port.
        let port = unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, std::ptr::null_mut(), 0, 1) };
        (!port.is_null()).then(|| Self::Port(PortIo { port, id: PORT_IDS.fetch_add(1, Ordering::Relaxed), ops: HashMap::new() }))
    }

    /// The backend's name, for reports.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Ring(_) => "ioring",
            Self::Port(_) => "overlapped-iocp",
        }
    }

    /// Ring entries wait for a retried submit (or for the ring to be given up): wait no longer than a millisecond.
    pub fn backlog(&self) -> bool {
        matches!(self, Self::Ring(r) if r.unsubmitted)
    }

    /// The waker of this backend.
    pub fn waker(&self) -> Waker {
        match self {
            Self::Ring(r) => Waker::Event(r.wake_event as usize),
            Self::Port(p) => Waker::Port(p.port as usize),
        }
    }

    /// Starts `r`. `Err(None)` when the backend is momentarily full (retry later); `Err(Some(code))` is a failure
    /// before anything was queued. An immediate failure of the port backend is reported through `done` instead, and
    /// a read built into the ring always completes (its submit is retried, [`Io::backlog`]).
    ///
    /// # Safety
    /// `r.file` is an open overlapped file handle and `r.buf` stays valid and untouched until `r.key` completes.
    pub unsafe fn start(&mut self, r: Read<'_>, done: &mut Vec<Done>) -> Result<(), Option<u32>> {
        match self {
            Self::Ring(ring) => {
                if ring.ring.is_null() {
                    return Err(Some(ring.dead.unwrap_or(ERROR_READ_FAULT)));
                }
                if ring.failing.is_some_and(|(_, tries, _)| tries >= MAX_SUBMIT_TRIES) {
                    return Err(None); // being given up: no new entry until it was replaced
                }
                let buf = IORING_BUFFER_REF { Kind: IORING_REF_RAW, Buffer: IORING_BUFFER_REF_0 { Address: r.buf.cast::<c_void>() } };
                // SAFETY: caller contract; live ring.
                let hr = unsafe { (ring.f.build_read)(ring.ring, RingIo::handle(r.file), buf, r.len, r.offset, r.key as usize, 0) };
                if hr < 0 {
                    return Err(None);
                }
                // The entry is queued from here on: `buf` must outlive it, so a failed submit is retried, not reported.
                ring.files.insert(r.key, r.file);
                ring.queued.push_back(Some(r.key));
                ring.flush();
                Ok(())
            }
            Self::Port(p) => {
                if r.port.load(Ordering::Acquire) != p.id {
                    // SAFETY: caller contract; associates the handle with our port once (a handle associated with
                    // another port is refused here).
                    if unsafe { CreateIoCompletionPort(r.file, p.port, 0, 0) }.is_null() {
                        // SAFETY: plain call.
                        return Err(Some(unsafe { GetLastError() }));
                    }
                    r.port.store(p.id, Ordering::Release);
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
                if let Some(&file) = r.files.get(&key).filter(|_| !r.ring.is_null()) {
                    // SAFETY: live ring; the cancel entry names the read's own key.
                    if unsafe { (r.f.build_cancel)(r.ring, RingIo::handle(file), key as usize, CANCEL_KEY) } >= 0 {
                        r.queued.push_back(None);
                        r.unsubmitted = true;
                    }
                    if r.unsubmitted {
                        r.flush();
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
                if r.unsubmitted {
                    r.flush();
                }
                let handles = [r.wake_event, r.done_event];
                // SAFETY: live events.
                unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, ms) };
                let mut cqe = IORING_CQE::default();
                // SAFETY: live ring; `cqe` is writable. `S_OK` means one entry was popped.
                while !r.ring.is_null() && unsafe { (r.f.pop)(r.ring, &mut cqe) } == 0 {
                    if cqe.UserData == CANCEL_KEY {
                        continue;
                    }
                    let key = cqe.UserData as u64;
                    r.files.remove(&key);
                    let result = if cqe.ResultCode < 0 { Err(hr_code(cqe.ResultCode)) } else { Ok(cqe.Information as u32) };
                    done.push(Done { key, result });
                }
                r.give_up(done);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::IntoRawHandle;
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OVERLAPPED;

    /// Starts one 16-byte read and waits (bounded) for its result.
    fn read(io: &mut Io, file: HANDLE, port: &AtomicU64, offset: u64) -> Option<Result<u32, u32>> {
        let mut buf = [0u8; 16];
        let mut done = Vec::new();
        // SAFETY: an open overlapped handle; `buf` outlives the read (its result is awaited below).
        unsafe { io.start(Read { key: 1, file, port, offset, buf: buf.as_mut_ptr(), len: 16 }, &mut done) }.ok()?;
        for _ in 0..50 {
            if let Some(d) = done.pop() {
                return Some(d.result);
            }
            io.wait(100, &mut done);
        }
        None
    }

    /// The fallback backend: a read past the end fails (at once or by packet), and a new file object whose handle value
    /// may be a closed one's reused is associated again, so its read completes.
    #[test]
    fn port_backend_eof_and_handle_reuse() -> std::io::Result<()> {
        let path = std::env::temp_dir().join(format!("biscuit-io-{}.bin", std::process::id()));
        std::fs::write(&path, [7u8; 64])?;
        let open = || std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_OVERLAPPED).open(&path).map(|f| f.into_raw_handle() as HANDLE);
        let mut io = Io::port().ok_or_else(std::io::Error::last_os_error)?;
        let (a, slot) = (open()?, AtomicU64::new(0));
        let first = (read(&mut io, a, &slot, 0), read(&mut io, a, &slot, 1 << 20));
        // SAFETY: owned handle, closed once.
        unsafe { CloseHandle(a) };
        let (b, slot) = (open()?, AtomicU64::new(0));
        let reused = read(&mut io, b, &slot, 8);
        // SAFETY: owned handle, closed once.
        unsafe { CloseHandle(b) };
        std::fs::remove_file(&path)?;
        assert_eq!(first, (Some(Ok(16)), Some(Err(ERROR_HANDLE_EOF))));
        assert_eq!(reused, Some(Ok(16)), "handle value reused: {}", a == b);
        Ok(())
    }
}
