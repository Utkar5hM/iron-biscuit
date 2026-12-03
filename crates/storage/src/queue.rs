//! The guest objects (spec 21 S2, S3, S5, S6): `IDStorageFactory`, `IDStorageQueue`, `IDStorageStatusArray` [A]\*
//! and the project-owned `IBiscuitStorageQueue`.
//!
//! A queue holds enqueued entries until `Submit` (or until half its capacity is pending, when it submits itself
//! [A]\*); an enqueue into a full queue blocks the guest thread until an entry retires [A]. Submitted requests go to
//! the dispatcher; markers go to the queue's [`Order`]. A request that fails decoding, or that `CancelRequestsWithTag`
//! caught before submission, is still submitted, already terminal, so the order stays exact. Every terminal
//! transition goes through [`QueueCore::finish`], which counts it, records the first failure (`RetrieveErrorRecord`,
//! the error event) and runs the markers it released outside the lock.

use crate::StorageError;
use crate::abi::*;
use crate::com::{ComRef, Iface, Obj, hand_out, query_interface, unknown};
use crate::engine::{Job, Shared};
use crate::file;
use crate::order::{Fired, Marker, Order};
use biscuit_mem::timeline::RetireAt;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

/// Marks a value whose raw pointers are guest data (never dereferenced through this wrapper) as sendable.
#[derive(Clone, Copy)]
pub struct Raw<T>(pub T);
// SAFETY: the pointers inside are opaque guest values; they are only copied back to the guest.
unsafe impl<T> Send for Raw<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Raw<T> {}

const PENDING: u64 = 1 << 32;

/// The entries of one status array: complete flag and HRESULT per entry (initially complete, `S_OK`).
pub struct StatusCore {
    entries: Box<[AtomicU64]>,
}

impl StatusCore {
    /// `n` complete entries.
    pub fn new(n: u32) -> Self {
        Self { entries: (0..n).map(|_| AtomicU64::new(0)).collect() }
    }

    fn arm(&self, i: u32) -> bool {
        self.entries.get(i as usize).map(|e| e.store(PENDING | u64::from(E_PENDING as u32), Ordering::Release)).is_some()
    }

    /// Completes entry `i` with `hr`.
    pub fn complete(&self, i: u32, hr: Hresult) {
        if let Some(e) = self.entries.get(i as usize) {
            e.store(u64::from(hr as u32), Ordering::Release);
        }
    }

    fn get(&self, i: u32) -> Option<u64> {
        self.entries.get(i as usize).map(|e| e.load(Ordering::Acquire))
    }
}

/// `IDStorageStatusArray`.
pub struct StatusArray(Arc<StatusCore>);

impl Iface for StatusArray {
    const IIDS: &'static [Guid] = &[IID_IUNKNOWN, IID_STATUS_ARRAY];
    fn vtbl() -> &'static [usize] {
        static V: OnceLock<Vec<usize>> = OnceLock::new();
        V.get_or_init(|| [&unknown::<Self>()[..], &[is_complete as *const () as usize, get_hresult as *const () as usize]].concat())
    }
}

unsafe extern "system" fn is_complete(this: *mut c_void, index: u32) -> u8 {
    // SAFETY: COM contract.
    let v = unsafe { Obj::<StatusArray>::from(this) }.and_then(|o| o.body.0.get(index));
    u8::from(v.is_some_and(|v| v & PENDING == 0))
}

unsafe extern "system" fn get_hresult(this: *mut c_void, index: u32) -> Hresult {
    // SAFETY: COM contract.
    match unsafe { Obj::<StatusArray>::from(this) }.and_then(|o| o.body.0.get(index)) {
        None => E_INVALIDARG,
        Some(v) if v & PENDING != 0 => E_PENDING,
        Some(v) => v as u32 as i32,
    }
}

/// An enqueued, unsubmitted entry.
enum Item {
    Request(Box<(Result<crate::abi::Req, StorageError>, Raw<RawRequest>)>),
    Status(Arc<StatusCore>, u32),
    /// The fence keeps a reference until its signal ran.
    Signal(ComRef, u64),
}

struct QState {
    pending: Vec<Item>,
    order: Order,
    /// Entries enqueued and not yet retired (pending, live requests, unfired markers).
    live: usize,
    closed: bool,
    failures: u32,
    first: Option<Raw<FirstFailure>>,
}

/// One storage queue.
pub struct QueueCore {
    shared: Arc<Shared>,
    desc: (u64, u16, i8),
    state: Mutex<QState>,
    space: Condvar,
    event: Raw<HANDLE>,
}

impl Drop for QueueCore {
    fn drop(&mut self) {
        // SAFETY: owned event handle.
        unsafe { CloseHandle(self.event.0) };
    }
}

impl QueueCore {
    fn lock(&self) -> MutexGuard<'_, QState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn half(&self) -> usize {
        usize::from(self.desc.1 / 2)
    }

    /// Identity used by the dispatcher's cancel messages.
    pub fn key(self: &Arc<Self>) -> usize {
        Arc::as_ptr(self) as usize
    }

    fn enqueue(self: &Arc<Self>, item: Item) {
        let mut jobs = Vec::new();
        let mut fired = Vec::new();
        {
            let mut st = self.lock();
            while !st.closed && st.live >= usize::from(self.desc.1) {
                self.submit_locked(&mut st, &mut jobs, &mut fired);
                self.dispatch(&mut jobs, &mut fired);
                st = self.space.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
            if st.closed {
                drop(st);
                match item {
                    Item::Status(a, i) => a.complete(i, E_DSTORAGE_QUEUE_CLOSED),
                    Item::Request(_) | Item::Signal(..) => self.fail(E_DSTORAGE_QUEUE_CLOSED, COMMAND_REQUEST, None),
                }
                return;
            }
            st.live += 1;
            st.pending.push(item);
            // After uninstall nothing would submit it: it ends at once (a request cancelled, a marker in order).
            if st.pending.len() >= self.half() || self.shared.stopped() {
                self.submit_locked(&mut st, &mut jobs, &mut fired);
            }
        }
        self.dispatch(&mut jobs, &mut fired);
    }

    fn submit_locked(self: &Arc<Self>, st: &mut QState, jobs: &mut Vec<Job>, fired: &mut Vec<Fired>) {
        for item in std::mem::take(&mut st.pending) {
            let before = fired.len();
            let marker = match item {
                Item::Request(p) => {
                    let (req, raw) = *p;
                    let seq = st.order.push_request();
                    match req {
                        Ok(req) if !self.shared.stopped() => jobs.push(Job::new(self.clone(), seq, req, raw)),
                        Ok(req) => self.finish_locked(st, seq, Err(StorageError::Cancelled), &raw.0, Some(&req_path(&req)), fired),
                        Err(e) => self.finish_locked(st, seq, Err(e), &raw.0, None, fired),
                    }
                    continue;
                }
                Item::Status(a, i) => Marker::Status(a, i),
                Item::Signal(f, v) => Marker::Signal(f, v),
            };
            st.order.push_marker(marker, fired);
            st.live -= fired.len() - before;
        }
    }

    fn dispatch(&self, jobs: &mut Vec<Job>, fired: &mut Vec<Fired>) {
        if !jobs.is_empty() {
            self.shared.post_jobs(std::mem::take(jobs));
        }
        self.run(std::mem::take(fired));
        self.space.notify_all();
    }

    /// Records the terminal transition of request `seq`. `raw` and `path` describe it for the error record.
    pub fn finish(self: &Arc<Self>, seq: u64, res: Result<RetireAt, StorageError>, raw: &RawRequest, path: Option<&[u16]>) {
        let mut fired = Vec::new();
        {
            let mut st = self.lock();
            self.finish_locked(&mut st, seq, res, raw, path, &mut fired);
        }
        self.dispatch(&mut Vec::new(), &mut fired);
    }

    fn finish_locked(&self, st: &mut QState, seq: u64, res: Result<RetireAt, StorageError>, raw: &RawRequest, path: Option<&[u16]>, fired: &mut Vec<Fired>) {
        let (hr, retire) = match res {
            Ok(r) => (S_OK, r),
            Err(e) => (e.hresult(), RetireAt::NOW),
        };
        let before = fired.len();
        if !st.order.finish(seq, hr, retire, fired) {
            return;
        }
        st.live -= 1 + (fired.len() - before);
        self.shared.count(res.err());
        if hr < 0 {
            let mut req = ErrorRequest { filename: [0; MAX_PATH], request_name: [0; REQUEST_MAX_NAME], request: *raw };
            req.request.name = std::ptr::null();
            for (d, s) in req.filename.iter_mut().zip(path.unwrap_or_default().iter().take(MAX_PATH - 1)) {
                *d = *s;
            }
            self.fail_locked(st, hr, COMMAND_REQUEST, Some(ErrorParams { request: req }));
        }
    }

    fn fail(&self, hr: Hresult, command: u32, params: Option<ErrorParams>) {
        let mut st = self.lock();
        self.fail_locked(&mut st, hr, command, params);
    }

    fn fail_locked(&self, st: &mut QState, hr: Hresult, command: u32, params: Option<ErrorParams>) {
        st.failures = st.failures.saturating_add(1);
        if st.first.is_none() {
            let params = params.unwrap_or(ErrorParams { signal: [0; 2] });
            st.first = Some(Raw(FirstFailure { hresult: hr, command_type: command, params }));
            // SAFETY: owned event handle.
            unsafe { SetEvent(self.event.0) };
        }
    }

    /// Runs released markers: status entries are written, fences signalled through the sink.
    fn run(&self, fired: Vec<Fired>) {
        for f in fired {
            match f {
                Fired::Status(a, i, hr) => a.complete(i, hr),
                Fired::Signal(fence, value, after) => {
                    // `fence` holds its reference through the sink call and releases it here.
                    if let Err(e) = self.shared.sink.fence(fence.raw(), value, after) {
                        let e = StorageError::from(e);
                        self.shared.count(Some(e));
                        self.fail(e.hresult(), COMMAND_SIGNAL, Some(ErrorParams { signal: [fence.raw(), value] }));
                    }
                }
            }
        }
    }

    /// Submits everything pending.
    pub fn submit(self: &Arc<Self>) {
        let (mut jobs, mut fired) = (Vec::new(), Vec::new());
        self.submit_locked(&mut self.lock(), &mut jobs, &mut fired);
        self.dispatch(&mut jobs, &mut fired);
    }

    /// `CancelRequestsWithTag`: pending requests now, dispatcher-side ones before they reach the GPU.
    fn cancel(self: &Arc<Self>, mask: u64, value: u64) {
        for item in &mut self.lock().pending {
            if let Item::Request(p) = item {
                if p.0.as_ref().is_ok_and(|r| r.tag & mask == value) {
                    p.0 = Err(StorageError::Cancelled);
                }
            }
        }
        self.shared.post_cancel(self.key(), mask, value);
    }

    /// `Close`: cancels what it can, submits, and waits until every entry retired (bounded: spec 21 S8).
    fn close(self: &Arc<Self>) {
        self.lock().closed = true;
        self.cancel(0, 0);
        self.submit();
        let mut st = self.lock();
        while st.live > 0 {
            st = self.space.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

fn req_path(req: &crate::abi::Req) -> Vec<u16> {
    match &req.src {
        Src::File { file, .. } => file.path.clone(),
        Src::Memory { .. } => Vec::new(),
    }
}

/// `IDStorageQueue`.
pub struct Queue(Arc<QueueCore>);

impl Iface for Queue {
    const IIDS: &'static [Guid] = &[IID_IUNKNOWN, IID_QUEUE];
    fn vtbl() -> &'static [usize] {
        static V: OnceLock<Vec<usize>> = OnceLock::new();
        V.get_or_init(|| {
            let mut v = unknown::<Self>().to_vec();
            v[0] = queue_qi as *const () as usize;
            let slots: [*const (); 9] = [
                enqueue_request as *const (),
                enqueue_status as *const (),
                enqueue_signal as *const (),
                submit as *const (),
                cancel_with_tag as *const (),
                close as *const (),
                error_event as *const (),
                error_record as *const (),
                query as *const (),
            ];
            v.extend(slots.iter().map(|f| *f as usize));
            v
        })
    }
}

fn core<'a>(this: *mut c_void) -> Option<&'a Arc<QueueCore>> {
    // SAFETY: COM contract: `this` is null or a live object of this crate.
    unsafe { Obj::<Queue>::from(this) }.map(|o| &o.body.0)
}

/// `QueryInterface` of the queue: also hands out the `IBiscuitStorageQueue` tear-off.
unsafe extern "system" fn queue_qi(this: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    if !riid.is_null() && unsafe { *riid } == IID_BISCUIT_QUEUE {
        let Some(q) = core(this) else { return E_POINTER };
        // SAFETY: as above.
        return unsafe { hand_out::<BiscuitQueue>(Obj::create(BiscuitQueue(q.clone())), riid, out) };
    }
    // SAFETY: as above.
    unsafe { query_interface::<Queue>(this, riid, out) }
}

/// Decodes and enqueues one request (`tile` for `EnqueueTiled`).
///
/// # Safety
/// `r` is null or a readable `DSTORAGE_REQUEST` whose file source is null or one of our file objects.
unsafe fn enqueue_raw(q: &Arc<QueueCore>, r: *const RawRequest, tile: Option<BiscuitTile>) {
    if r.is_null() {
        q.fail(E_INVALIDARG, COMMAND_REQUEST, None);
        return;
    }
    // SAFETY: caller contract.
    let raw = unsafe { *r };
    // SAFETY: caller contract.
    let req = unsafe { Req::decode(&raw, tile) };
    q.shared.count_request(req.as_ref().ok());
    q.enqueue(Item::Request(Box::new((req, Raw(raw)))));
}

unsafe extern "system" fn enqueue_request(this: *mut c_void, r: *const RawRequest) {
    if let Some(q) = core(this) {
        // SAFETY: guest contract.
        unsafe { enqueue_raw(q, r, None) };
    }
}

unsafe extern "system" fn enqueue_status(this: *mut c_void, array: *mut c_void, index: u32) {
    let Some(q) = core(this) else { return };
    // SAFETY: COM contract: a status array of this crate, or anything else (refused).
    match unsafe { Obj::<StatusArray>::from(array) } {
        Some(a) if a.body.0.arm(index) => q.enqueue(Item::Status(a.body.0.clone(), index)),
        _ => q.fail(E_INVALIDARG, COMMAND_REQUEST, None),
    }
}

unsafe extern "system" fn enqueue_signal(this: *mut c_void, fence: *mut c_void, value: u64) {
    if let Some(q) = core(this) {
        // SAFETY: guest contract: `fence` is null or a live `ID3D12Fence`.
        q.enqueue(Item::Signal(unsafe { ComRef::new(fence) }, value));
    }
}

unsafe extern "system" fn submit(this: *mut c_void) {
    if let Some(q) = core(this) {
        q.submit();
    }
}

unsafe extern "system" fn cancel_with_tag(this: *mut c_void, mask: u64, value: u64) {
    if let Some(q) = core(this) {
        q.cancel(mask, value);
    }
}

unsafe extern "system" fn close(this: *mut c_void) {
    if let Some(q) = core(this) {
        q.close();
    }
}

unsafe extern "system" fn error_event(this: *mut c_void) -> HANDLE {
    core(this).map_or(std::ptr::null_mut(), |q| q.event.0)
}

unsafe extern "system" fn error_record(this: *mut c_void, out: *mut ErrorRecord) {
    let Some(q) = core(this) else { return };
    if out.is_null() {
        return;
    }
    let st = q.lock();
    let first = st.first.map_or(FirstFailure { hresult: S_OK, command_type: COMMAND_REQUEST, params: ErrorParams { signal: [0; 2] } }, |f| f.0);
    // SAFETY: writable per the guest contract.
    unsafe { out.write(ErrorRecord { failure_count: st.failures, first_failure: first }) };
}

unsafe extern "system" fn query(this: *mut c_void, out: *mut QueueInfo) {
    let Some(q) = core(this) else { return };
    if out.is_null() {
        return;
    }
    let st = q.lock();
    let (source_type, capacity, priority) = q.desc;
    let desc = QueueDesc { source_type, capacity, priority, name: std::ptr::null(), device: std::ptr::null_mut() };
    let empty = usize::from(capacity).saturating_sub(st.live) as u16;
    let until = q.half().saturating_sub(st.pending.len()) as u16;
    // SAFETY: writable per the guest contract.
    unsafe { out.write(QueueInfo { desc, empty_slot_count: empty, request_count_until_auto_submit: until }) };
}

/// `IBiscuitStorageQueue` (project-owned): `EnqueueTiled(request, tile)`.
pub struct BiscuitQueue(Arc<QueueCore>);

impl Iface for BiscuitQueue {
    const IIDS: &'static [Guid] = &[IID_IUNKNOWN, IID_BISCUIT_QUEUE];
    fn vtbl() -> &'static [usize] {
        static V: OnceLock<Vec<usize>> = OnceLock::new();
        V.get_or_init(|| [&unknown::<Self>()[..], &[enqueue_tiled as *const () as usize]].concat())
    }
}

unsafe extern "system" fn enqueue_tiled(this: *mut c_void, r: *const RawRequest, tile: *const BiscuitTile) -> Hresult {
    // SAFETY: COM contract.
    let Some(o) = (unsafe { Obj::<BiscuitQueue>::from(this) }) else { return E_POINTER };
    if tile.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: guest contract: readable request and tile.
    unsafe { enqueue_raw(&o.body.0, r, Some(*tile)) };
    S_OK
}

/// `IDStorageFactory`.
pub struct Factory(pub Arc<Shared>);

impl Iface for Factory {
    const IIDS: &'static [Guid] = &[IID_IUNKNOWN, IID_FACTORY];
    fn vtbl() -> &'static [usize] {
        static V: OnceLock<Vec<usize>> = OnceLock::new();
        V.get_or_init(|| {
            let slots: [*const (); 5] =
                [create_queue as *const (), open_file as *const (), create_status_array as *const (), set_debug_flags as *const (), set_staging_size as *const ()];
            [&unknown::<Self>()[..], &slots.map(|f| f as usize)[..]].concat()
        })
    }
}

fn shared<'a>(this: *mut c_void) -> Option<&'a Arc<Shared>> {
    // SAFETY: COM contract.
    unsafe { Obj::<Factory>::from(this) }.map(|o| &o.body.0)
}

unsafe extern "system" fn create_queue(this: *mut c_void, desc: *const QueueDesc, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    let Some(sh) = shared(this) else { return E_POINTER };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: readable per the guest contract.
    let d = unsafe { *desc };
    if !(MIN_QUEUE_CAPACITY..=MAX_QUEUE_CAPACITY).contains(&d.capacity) {
        return E_DSTORAGE_INVALID_QUEUE_CAPACITY;
    }
    if d.source_type > 1 || !(-1..=2).contains(&d.priority) {
        return E_INVALIDARG;
    }
    // SAFETY: plain call: a manual-reset, unsignalled, unnamed event.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    if event.is_null() {
        return E_FAIL;
    }
    let st = QState { pending: Vec::new(), order: Order::default(), live: 0, closed: false, failures: 0, first: None };
    let q = QueueCore { shared: sh.clone(), desc: (d.source_type, d.capacity, d.priority), state: Mutex::new(st), space: Condvar::new(), event: Raw(event) };
    let q = Arc::new(q);
    sh.track(&q);
    // SAFETY: guest contract.
    unsafe { hand_out::<Queue>(Obj::create(Queue(q)), riid, out) }
}

unsafe extern "system" fn open_file(this: *mut c_void, path: *const u16, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    let Some(sh) = shared(this) else { return E_POINTER };
    if path.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a NUL-terminated wide string per the guest contract (bounded by a 32K-character path limit).
    let len = (0..32_768).find(|&i| unsafe { *path.add(i) } == 0);
    let Some(len) = len else { return E_INVALIDARG };
    // SAFETY: `len` characters are readable (found above).
    let wide = unsafe { std::slice::from_raw_parts(path, len) };
    match file::open(&*sh.mount, wide) {
        // SAFETY: guest contract.
        Ok(obj) => unsafe { hand_out::<file::File>(obj, riid, out) },
        Err(hr) => {
            sh.count(Some(StorageError::Mount(hr as u32 & 0xFFFF)));
            hr
        }
    }
}

unsafe extern "system" fn create_status_array(this: *mut c_void, capacity: u32, _name: *const u8, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    if shared(this).is_none() {
        return E_POINTER;
    }
    if capacity == 0 || capacity > 1 << 20 {
        return E_INVALIDARG;
    }
    // SAFETY: guest contract.
    unsafe { hand_out::<StatusArray>(Obj::create(StatusArray(Arc::new(StatusCore::new(capacity)))), riid, out) }
}

unsafe extern "system" fn set_debug_flags(_this: *mut c_void, _flags: u32) {}

unsafe extern "system" fn set_staging_size(this: *mut c_void, bytes: u32) -> Hresult {
    let Some(sh) = shared(this) else { return E_POINTER };
    sh.request_staging(u64::from(bytes));
    S_OK
}
