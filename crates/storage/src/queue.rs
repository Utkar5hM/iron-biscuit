//! The guest objects (spec 21 S2, S3, S5, S6): `IDStorageFactory`, `IDStorageQueue`, `IDStorageStatusArray` [A]\*
//! and the project-owned `IBiscuitStorageQueue`.
//!
//! A queue holds enqueued entries until `Submit` (or until half its capacity is pending, when it submits itself
//! [A]\*); an enqueue into a full queue blocks the guest thread until an entry retires [A]. Submitted requests go to
//! the dispatcher; markers go to the queue's [`Order`]. A request that fails decoding, or that `CancelRequestsWithTag`
//! caught before submission, is still submitted, already terminal, so the order stays exact. Every terminal
//! transition goes through [`QueueCore::finish`], which counts it and records the first failure (`RetrieveErrorRecord`,
//! the error event).
//!
//! Ordering: a submit hands its requests to the dispatcher and `CancelRequestsWithTag` posts its cancel while holding
//! the queue lock, so the dispatcher sees requests and cancels in the order the queue assigned them. Released markers
//! go to the queue's outbox under the lock and one publisher at a time runs them outside it, in release order; an
//! entry counts as live until its effect (status written, fence signalled) is published, so `Close` never returns
//! ahead of one. The final release of a queue cancels what it still holds unsubmitted (`E_ABORT`) and publishes the
//! markers behind those requests in enqueue order.

use crate::StorageError;
use crate::abi::*;
use crate::com::{ComRef, Iface, Obj, hand_out, query_interface, unknown};
use crate::engine::Shared;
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
    /// Released markers not yet published, in release order.
    outbox: Vec<Fired>,
    /// A thread is publishing the outbox.
    publishing: bool,
    /// Entries enqueued and not yet retired (pending, live requests, markers not yet published).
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
        // Final release: no guest reference and no job is left, so nothing would ever submit what is pending. Its
        // requests end cancelled and the markers behind them fire in enqueue order (spec 21 S8).
        let fired = {
            let mut st = self.lock();
            self.submit_locked(None, &mut st);
            std::mem::take(&mut st.outbox)
        };
        self.run(fired);
        // SAFETY: owned event handle.
        unsafe { CloseHandle(self.event.0) };
    }
}

impl QueueCore {
    /// A queue of `desc` (source type, capacity, priority) on `shared`; `None` when its error event cannot be created.
    fn new(shared: &Arc<Shared>, desc: (u64, u16, i8)) -> Option<Arc<Self>> {
        // SAFETY: plain call: a manual-reset, unsignalled, unnamed event.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        if event.is_null() {
            return None;
        }
        let st = QState { pending: Vec::new(), order: Order::default(), outbox: Vec::new(), publishing: false, live: 0, closed: false, failures: 0, first: None };
        let q = Arc::new(Self { shared: shared.clone(), desc, state: Mutex::new(st), space: Condvar::new(), event: Raw(event) });
        shared.track(&q);
        Some(q)
    }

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
        let mut st = self.lock();
        while !st.closed && st.live >= usize::from(self.desc.1) {
            self.submit_locked(Some(self), &mut st);
            if st.outbox.is_empty() || st.publishing {
                st = self.space.wait(st).unwrap_or_else(PoisonError::into_inner);
            } else {
                drop(st);
                self.publish();
                st = self.lock();
            }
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
            self.submit_locked(Some(self), &mut st);
        }
        drop(st);
        self.publish();
    }

    /// Submits everything pending. Requests become jobs of `me` (with no queue handle, or after uninstall, they end
    /// cancelled); the jobs are posted before the lock is released, so the dispatcher receives this queue's requests
    /// and cancels in the order assigned here.
    fn submit_locked(&self, me: Option<&Arc<Self>>, st: &mut QState) {
        let mut jobs = Vec::new();
        for item in std::mem::take(&mut st.pending) {
            let marker = match item {
                Item::Request(p) => {
                    let (req, raw) = *p;
                    let seq = st.order.push_request();
                    match req {
                        Ok(req) => match me.filter(|_| !self.shared.stopped()) {
                            Some(me) => jobs.push(crate::engine::Job::new(me.clone(), seq, req, raw)),
                            None => self.finish_locked(st, seq, Err(StorageError::Cancelled), &raw.0, Some(&req_path(&req))),
                        },
                        Err(e) => self.finish_locked(st, seq, Err(e), &raw.0, None),
                    }
                    continue;
                }
                Item::Status(a, i) => Marker::Status(a, i),
                Item::Signal(f, v) => Marker::Signal(f, v),
            };
            st.order.push_marker(marker, &mut st.outbox);
        }
        // The dispatcher exited between the check above and the post: these end cancelled here.
        for j in self.shared.post_jobs(jobs) {
            self.finish_locked(st, j.seq(), Err(StorageError::Cancelled), j.raw(), j.path());
        }
    }

    /// Records the terminal transition of request `seq`. `raw` and `path` describe it for the error record.
    pub fn finish(&self, seq: u64, res: Result<RetireAt, StorageError>, raw: &RawRequest, path: Option<&[u16]>) {
        self.finish_locked(&mut self.lock(), seq, res, raw, path);
        self.publish();
    }

    fn finish_locked(&self, st: &mut QState, seq: u64, res: Result<RetireAt, StorageError>, raw: &RawRequest, path: Option<&[u16]>) {
        let (hr, retire) = match res {
            Ok(r) => (S_OK, r),
            Err(e) => (e.hresult(), RetireAt::NOW),
        };
        if !st.order.finish(seq, hr, retire, &mut st.outbox) {
            return;
        }
        st.live -= 1;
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

    /// Publishes the outbox in release order, one publisher at a time (a caller that finds one running leaves its
    /// markers to it). A marker stops counting as live only once its effect is published; waiters are woken after.
    fn publish(&self) {
        let mut st = self.lock();
        if !st.publishing {
            st.publishing = true;
            while !st.outbox.is_empty() {
                let batch = std::mem::take(&mut st.outbox);
                drop(st);
                let n = batch.len();
                self.run(batch);
                st = self.lock();
                st.live -= n;
            }
            st.publishing = false;
        }
        drop(st);
        self.space.notify_all();
    }

    /// Runs released markers: status entries are written, fences signalled through the sink. Never under the lock.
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
        self.submit_locked(Some(self), &mut self.lock());
        self.publish();
    }

    /// `CancelRequestsWithTag`: pending requests now, dispatcher-side ones before they reach the GPU. Both under the
    /// queue lock: every request this queue submitted earlier is already posted ahead of the cancel, none later is.
    fn cancel(self: &Arc<Self>, mask: u64, value: u64) {
        let mut st = self.lock();
        for item in &mut st.pending {
            if let Item::Request(p) = item {
                if p.0.as_ref().is_ok_and(|r| r.tag & mask == value) {
                    p.0 = Err(StorageError::Cancelled);
                }
            }
        }
        self.shared.post_cancel(self.key(), mask, value);
    }

    /// `Close`: cancels what it can, submits, and waits until every entry retired and was published (bounded: spec 21
    /// S8).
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
    let Some(q) = QueueCore::new(sh, (d.source_type, d.capacity, d.priority)) else { return E_FAIL };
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

#[cfg(test)]
mod tests {
    use super::*;
    use biscuit_gpu::{Device, Lane, Place, SinkError, SinkWrite, StreamSink};
    use biscuit_mem::timeline::{Completed, Point};
    use std::sync::mpsc::{Receiver, Sender, channel};
    use windows_sys::Win32::Foundation::ERROR_FILE_NOT_FOUND;

    /// Records fence signals; while `gate` is set, each signal reports entry and waits for a go.
    #[derive(Default)]
    struct Sink {
        signals: Mutex<Vec<u64>>,
        gate: Mutex<Option<(Sender<()>, Receiver<()>)>>,
    }

    impl StreamSink for Sink {
        fn device(&self) -> &Device {
            unreachable!("the queue bookkeeping records nothing")
        }
        fn place(&self, _: u64) -> Result<Place, SinkError> {
            Err(SinkError::Refused("no resources"))
        }
        fn submit(&self, _: Lane, _: &[ash::vk::CommandBuffer], _: &[SinkWrite]) -> Result<Point, SinkError> {
            Err(SinkError::Refused("no lanes"))
        }
        fn fence(&self, _: u64, value: u64, _: RetireAt) -> Result<(), SinkError> {
            if let Some((entered, go)) = &*self.gate.lock().unwrap_or_else(PoisonError::into_inner) {
                let _ = entered.send(());
                let _ = go.recv();
            }
            self.signals.lock().unwrap_or_else(PoisonError::into_inner).push(value);
            Ok(())
        }
        fn completed(&self) -> Completed {
            Completed::default()
        }
    }

    struct NoFiles;
    impl file::Mount for NoFiles {
        fn open_read(&self, _: &[u16]) -> Result<HANDLE, u32> {
            Err(ERROR_FILE_NOT_FOUND)
        }
    }

    fn queue(sink: &Arc<Sink>) -> Option<Arc<QueueCore>> {
        QueueCore::new(&Shared::detached(sink.clone(), Arc::new(NoFiles)), (0, 16, 0))
    }

    fn signal(v: u64) -> Item {
        // SAFETY: null takes no reference.
        Item::Signal(unsafe { ComRef::new(std::ptr::null_mut()) }, v)
    }

    /// A memory-to-memory request (never read: it ends before reaching a dispatcher).
    fn request() -> Item {
        let mut raw = RawRequest { options: [0; 2], source: [0; 3], destination: [0; 5], uncompressed_size: 0, cancellation_tag: 0, name: std::ptr::null() };
        raw.source = [0x1000, 4, 0];
        let req = Req { codec: Codec::Stored, src: Src::Memory { ptr: 0x1000, len: 4 }, dst: Dst::Memory { ptr: 0x2000, len: 4 }, size: 0, tag: 0, tile: None };
        Item::Request(Box::new((Ok(req), Raw(raw))))
    }

    /// The last release of a queue holding a request, a status entry and a fence signal unsubmitted: the request ends
    /// `E_ABORT` and both markers behind it are published in order instead of being stranded.
    #[test]
    fn final_release_cancels_pending_and_publishes_its_markers() {
        let sink = Arc::new(Sink::default());
        let Some(q) = queue(&sink) else { return };
        let s = Arc::new(StatusCore::new(1));
        assert!(s.arm(0));
        q.enqueue(request());
        q.enqueue(Item::Status(s.clone(), 0));
        q.enqueue(signal(7));
        assert_eq!(s.get(0), Some(PENDING | u64::from(E_PENDING as u32)), "below the auto-submit threshold: still pending");
        drop(q);
        assert_eq!(s.get(0), Some(u64::from(E_ABORT as u32)), "the status entry reports the cancelled request");
        assert_eq!(*sink.signals.lock().unwrap_or_else(PoisonError::into_inner), [7]);
    }

    /// A marker stays live until its effect is published, and markers released by different threads are published in
    /// release order: while the first thread is inside the fence signal, a status entry released after it is neither
    /// written nor retired.
    #[test]
    fn markers_publish_in_order_before_they_retire() {
        let sink = Arc::new(Sink::default());
        let Some(q) = queue(&sink) else { return };
        let (entered_tx, entered) = channel();
        let (go, go_rx) = channel();
        *sink.gate.lock().unwrap_or_else(PoisonError::into_inner) = Some((entered_tx, go_rx));
        q.enqueue(signal(1));
        let publisher = std::thread::spawn({
            let q = q.clone();
            move || q.submit()
        });
        assert!(entered.recv().is_ok(), "the signal is being published");
        assert_eq!(q.lock().live, 1, "the signal retires only once it was published");
        let s = Arc::new(StatusCore::new(1));
        assert!(s.arm(0));
        q.enqueue(Item::Status(s.clone(), 0));
        q.submit();
        assert_eq!(s.get(0), Some(PENDING | u64::from(E_PENDING as u32)), "released after the signal: published after it");
        assert!(go.send(()).is_ok());
        assert!(publisher.join().is_ok());
        assert_eq!(s.get(0), Some(0), "S_OK, complete");
        assert_eq!(q.lock().live, 0);
        assert_eq!(*sink.signals.lock().unwrap_or_else(PoisonError::into_inner), [1]);
    }
}
