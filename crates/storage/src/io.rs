//! File reads for the dispatcher (spec 21 L1; owner amendment, §10): the public Win32 IoRing API **[A]** (Microsoft
//! Learn, `ioringapi.h`: `CreateIoRing`, `BuildIoRingReadFile`, `SubmitIoRing`, `PopIoRingCompletion`,
//! `SetIoRingCompletionEvent`, `BuildIoRingCancelRequest`, `QueryIoRingCapabilities`) when the OS offers it with a
//! completion event, else plain overlapped `ReadFile` on an I/O completion port **[A]**. The IoRing entry points are
//! looked up at run time, so a system without them falls back instead of failing to load.
//!
//! Both backends have one waker the queues and the codec pool use to interrupt [`Io::wait`]. Reads complete in any
//! order; each carries the caller's key and completes exactly once. A cancelled read completes with
//! `ERROR_OPERATION_ABORTED`.
//!
//! Ring reads (spec 21 T1; Microsoft Learn `SubmitIoRing`, `CloseIoRing`, `CancelIoEx` **[A]**). A read is *queued*
//! (its entry is built) until a `SubmitIoRing` succeeds, then *submitted* until its completion is popped. A submit
//! that fails leaves every entry in the submission queue [A], so nothing changes state and every later call retries
//! it ([`Io::backlog`]). Only a popped completion ends a submitted read: its buffer may be written until then, also
//! after `CloseIoRing`, which abandons queued entries but cancels nothing in flight [A]. Retries are bounded: once
//! submits have failed [`MAX_SUBMIT_TRIES`] times over [`MAX_SUBMIT_STALL`] the ring is given up. It takes no new
//! read; its submitted reads are cancelled with `CancelIoEx(file, NULL)`, which needs no submit and cancels every
//! operation pending on the handle [A] (all of them are reads of this ring, and all of them end here); once their
//! completions are popped the ring is closed, every queued read completes with the submit's error and a new ring is
//! opened. If none can be created, later reads fail at once. A cancel is one entry per read, rebuilt later if the
//! submission queue was full, so cancellation never depends on a submit that keeps failing. A submitted cancel
//! entry and the `CancelIoEx` fallback both request cancellation. The read's own completion is still required, with
//! no Windows deadline [A]. Recovery, tag cancellation, close, uninstall and device loss share this exception
//! (spec 21 S8). An overlapped read cancelled with `CancelIoEx` also keeps its buffer until its own completion.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{CloseHandle, ERROR_IO_PENDING, ERROR_OPERATION_ABORTED, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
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

/// A read built into the ring whose completion was not popped yet.
struct RingRead {
    file: HANDLE,
    /// A `SubmitIoRing` took its entry: the kernel may write its buffer until its completion is popped.
    sent: bool,
    /// A cancel was asked for (`Some`), and its entry is built (`Some(true)`).
    cancel: Option<bool>,
}

/// The IoRing backend.
pub struct RingIo {
    f: RingFns,
    ring: HIORING,
    done_event: HANDLE,
    wake_event: HANDLE,
    reads: HashMap<u64, RingRead>,
    /// Entries (reads and cancels) built and not yet taken by a `SubmitIoRing`.
    queued: u32,
    /// The current run of failed submits: when it began, how many, the last `HRESULT`.
    failing: Option<(Instant, u32, i32)>,
    /// The ring is being given up: its submitted reads were cancelled by handle and are awaited.
    abandoning: bool,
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
        let mut this = Self { f, ring: std::ptr::null_mut(), done_event, wake_event, reads: HashMap::new(), queued: 0, failing: None, abandoning: false, dead: None };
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

    /// Builds the cancel entry of every read that asked for one and has none yet (the submission queue was full).
    /// A cancel never waits on an entry that cannot be built: see the fallback below.
    fn build_cancels(&mut self) {
        if self.ring.is_null() || self.abandoning {
            return; // no read, or every submitted read is already cancelled by handle
        }
        for (&key, read) in self.reads.iter_mut().filter(|(_, r)| r.cancel == Some(false)) {
            // SAFETY: live ring; the cancel entry names the read's own key.
            if unsafe { (self.f.build_cancel)(self.ring, Self::handle(read.file), key as usize, CANCEL_KEY) } >= 0 {
                self.queued += 1;
            } else if self.queued > 0 {
                return; // the submission queue may be full [A]: built after the next submit
            } else {
                // Refused with an empty queue (so every read is in flight): the handle is the other way to cancel.
                // SAFETY: an open file handle (its read is in flight, so its job keeps the file open).
                unsafe { CancelIoEx(read.file, std::ptr::null()) };
            }
            read.cancel = Some(true);
        }
    }

    /// Submits the queued entries. [A] `SubmitIoRing`: after any error but a wait timeout (no wait is asked for here)
    /// all entries remain in the submission queue, so a failure moves no read to submitted and only counts.
    fn flush(&mut self) {
        if self.ring.is_null() || self.abandoning || self.queued == 0 {
            return;
        }
        let mut taken = 0u32;
        // SAFETY: live ring; no wait; `taken` is writable (its value is not relied on).
        let hr = unsafe { (self.f.submit)(self.ring, 0, 0, &mut taken) };
        if hr >= 0 {
            self.reads.values_mut().for_each(|r| r.sent = true);
            (self.queued, self.failing) = (0, None);
            return;
        }
        let (since, tries, _) = self.failing.unwrap_or((Instant::now(), 0, hr));
        self.failing = Some((since, tries + 1, hr));
    }

    /// Persistent submit failure. First: cancels the submitted reads through their file handles, the one path that
    /// needs no submit. Then, once every one of them completed (their buffers are the kernel's until then): closes the
    /// ring, which abandons the queued entries [A], completes those reads with the submit's error and opens a new ring.
    fn give_up(&mut self, done: &mut Vec<Done>) {
        let Some((since, tries, hr)) = self.failing else { return };
        if tries < MAX_SUBMIT_TRIES || since.elapsed() < MAX_SUBMIT_STALL {
            return;
        }
        if !self.abandoning {
            self.abandoning = true;
            let mut files: Vec<HANDLE> = self.reads.values().filter(|r| r.sent).map(|r| r.file).collect();
            files.sort_unstable();
            files.dedup();
            for file in files {
                // SAFETY: an open file handle (its read is in flight, so its job keeps the file open). A null
                // OVERLAPPED cancels every operation of this process pending on it [A]: reads of this ring only.
                unsafe { CancelIoEx(file, std::ptr::null()) };
            }
        }
        if self.reads.values().any(|r| r.sent) {
            return; // a submitted read owns its buffer until its completion is popped
        }
        // SAFETY: the live ring, closed once; no operation is in flight (checked above), so no buffer is written later.
        unsafe { (self.f.close)(self.ring) };
        let code = hr_code(hr);
        done.extend(self.reads.drain().map(|(key, _)| Done { key, result: Err(code) }));
        (self.queued, self.failing, self.abandoning) = (0, None, false);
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

    /// Ring entries wait to be built or for a retried submit, or the ring is being given up: wait no longer than a
    /// millisecond.
    pub fn backlog(&self) -> bool {
        matches!(self, Self::Ring(r) if r.queued > 0 || r.abandoning || r.reads.values().any(|x| x.cancel == Some(false)))
    }

    /// The waker of this backend.
    pub fn waker(&self) -> Waker {
        match self {
            Self::Ring(r) => Waker::Event(r.wake_event as usize),
            Self::Port(p) => Waker::Port(p.port as usize),
        }
    }

    /// Starts `r`. `Err(None)` when the backend is momentarily full or being replaced (retry later, bounded: a submit
    /// is pending, [`Io::backlog`]); `Err(Some(code))` is a failure before anything was queued. An immediate failure
    /// of the port backend is reported through `done` instead, and a read built into the ring always completes.
    ///
    /// # Safety
    /// `r.file` is an open overlapped file handle and `r.buf` stays valid and untouched until `r.key` completes.
    pub unsafe fn start(&mut self, r: Read<'_>, done: &mut Vec<Done>) -> Result<(), Option<u32>> {
        match self {
            Self::Ring(ring) => {
                if ring.ring.is_null() {
                    return Err(Some(ring.dead.unwrap_or(ERROR_READ_FAULT)));
                }
                if ring.abandoning || ring.failing.is_some_and(|(_, tries, _)| tries >= MAX_SUBMIT_TRIES) {
                    return Err(None); // being given up: no new entry until it was replaced
                }
                let buf = IORING_BUFFER_REF { Kind: IORING_REF_RAW, Buffer: IORING_BUFFER_REF_0 { Address: r.buf.cast::<c_void>() } };
                // SAFETY: caller contract; live ring.
                let hr = unsafe { (ring.f.build_read)(ring.ring, RingIo::handle(r.file), buf, r.len, r.offset, r.key as usize, 0) };
                if hr < 0 {
                    // A full submission queue empties at the next submit, which is retried: any other refusal would
                    // repeat for ever, so it fails the read.
                    return Err((ring.queued == 0).then(|| hr_code(hr)));
                }
                // The entry is queued from here on: `buf` must outlive it, so a failed submit is retried, not reported.
                ring.reads.insert(r.key, RingRead { file: r.file, sent: false, cancel: None });
                ring.queued += 1;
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
                // One cancel entry per read, however often it is asked for.
                if let Some(read) = r.reads.get_mut(&key).filter(|x| x.cancel.is_none()) {
                    read.cancel = Some(false);
                    r.build_cancels();
                    r.flush();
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
                r.build_cancels();
                r.flush();
                let handles = [r.wake_event, r.done_event];
                // SAFETY: live events.
                unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, ms) };
                let mut cqe = IORING_CQE::default();
                // SAFETY: live ring; `cqe` is writable. `S_OK` means one entry was popped.
                while !r.ring.is_null() && unsafe { (r.f.pop)(r.ring, &mut cqe) } == 0 {
                    let key = cqe.UserData as u64;
                    // A completion is the end of its read, whatever was believed about its entry.
                    if cqe.UserData == CANCEL_KEY || r.reads.remove(&key).is_none() {
                        continue;
                    }
                    let mut result = if cqe.ResultCode < 0 { Err(hr_code(cqe.ResultCode)) } else { Ok(cqe.Information as u32) };
                    if let (true, Err(ERROR_OPERATION_ABORTED), Some((.., hr))) = (r.abandoning, result, r.failing) {
                        result = Err(hr_code(hr)); // aborted by the give-up, not by its request: the ring's error
                    }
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
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_OVERLAPPED, PIPE_ACCESS_INBOUND};
    use windows_sys::Win32::System::Pipes::{CreateNamedPipeW, PIPE_TYPE_BYTE};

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

    /// `SubmitIoRing` of a ring that refuses every submit (`E_FAIL`).
    unsafe extern "system" fn refuse_submit(_: HIORING, _: u32, _: u32, _: *mut u32) -> i32 {
        0x8000_4005_u32 as i32
    }

    /// A ring whose submits keep failing is given up in bounded time: a read it had submitted (in flight on a pipe
    /// nobody writes to, with a cancel that can no longer be submitted) is cancelled through its file handle and
    /// completes, a read that was only queued ends with the ring's error, and the ring is replaced.
    #[test]
    fn ring_give_up_cancels_submitted_reads_by_handle() -> std::io::Result<()> {
        let Some(ring) = RingIo::new() else { return Ok(()) }; // no IoRing on this system: nothing to check
        let mut io = Io::Ring(ring);
        let name = format!(r"\\.\pipe\biscuit-io-{}", std::process::id());
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // SAFETY: plain call with a NUL-terminated name; the handle is closed below.
        let server = unsafe { CreateNamedPipeW(wide.as_ptr(), PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED, PIPE_TYPE_BYTE, 1, 0, 0, 0, std::ptr::null()) };
        if server == INVALID_HANDLE_VALUE {
            return Err(std::io::Error::last_os_error());
        }
        let client = std::fs::OpenOptions::new().write(true).open(&name)?;
        // Leaked: a read still in flight when an assertion fails must not find its buffer gone.
        let (held, unsent): (&mut [u8; 16], &mut [u8; 16]) = (Box::leak(Box::default()), Box::leak(Box::default()));
        let (port, mut done) = (AtomicU64::new(0), Vec::new());
        // SAFETY: an open overlapped handle and a buffer that is never freed.
        let submitted = unsafe { io.start(Read { key: 1, file: server, port: &port, offset: 0, buf: held.as_mut_ptr(), len: 16 }, &mut done) };
        io.wait(20, &mut done);
        assert!(submitted.is_ok() && done.is_empty(), "the pipe read is submitted and stays in flight");
        if let Io::Ring(r) = &mut io {
            r.f.submit = refuse_submit;
        }
        // SAFETY: as above.
        let queued = unsafe { io.start(Read { key: 2, file: server, port: &port, offset: 0, buf: unsent.as_mut_ptr(), len: 16 }, &mut done) };
        io.cancel(1);
        let limit = Instant::now() + Duration::from_secs(10);
        while done.len() < 2 && Instant::now() < limit {
            io.wait(1, &mut done);
        }
        let result = |key| done.iter().find(|d| d.key == key).map(|d| d.result);
        let (first, second) = (result(1), result(2));
        drop(client);
        // SAFETY: owned handle, closed once.
        unsafe { CloseHandle(server) };
        assert!(queued.is_ok(), "a failing submit keeps the read queued");
        assert_eq!(first, Some(Err(ERROR_READ_FAULT)), "the submitted read was cancelled by handle and completed");
        assert_eq!(second, Some(Err(ERROR_READ_FAULT)), "the queued read ended with the ring's error");
        assert!(matches!(&io, Io::Ring(r) if r.reads.is_empty() && r.queued == 0 && !r.abandoning && r.failing.is_none() && !r.ring.is_null()), "a new ring took over");
        Ok(())
    }
}
