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
//!
//! Terminal states (spec 21 T1): a request ends once, and a marker is published once: a status entry is written; a
//! signal is delivered, completes its fence as lost, or is refused, which is a typed error record here while the sink
//! still publishes the value behind the requests ahead of it (a handle that is no fence of the sink has none).
//! Once device loss is published ([`Shared::lost`]) nothing stays pending: what a queue holds, and what it is handed
//! later, ends `DeviceLost` at once, and a status entry released after it reports the loss even with no request ahead
//! of it. [`QueueCore::drain`] is how uninstall waits for a publisher on another thread. A guest call that may
//! release a marker (an enqueue, `Submit`, `Close`) is admitted by [`Shared::admit`] for its whole length; once
//! uninstall closed admission its entry is refused with `E_ABORT`. A refused signal binds the fence on the CPU
//! after that queue's admitted entries retire.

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
        // Last: uninstall waits for this before it returns (the markers above are published).
        self.shared.untrack();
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
        // Held through the publication of any admitted markers. A refusal releases it before waiting for the drain.
        let Some(admitted) = self.shared.admit() else { return self.refuse(item, E_ABORT) };
        let mut st = self.lock();
        while !st.closed && st.live >= usize::from(self.desc.1) {
            self.submit_locked(Some(self), &mut st);
            // The submit may have ended requests of this queue at once (refused, cancelled by tag, runtime stopped or
            // lost) and freed a slot: nothing would wake a wait for it.
            if st.live < usize::from(self.desc.1) {
                break;
            }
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
            // Close may itself have arrived after admission closed. Let uninstall start its drain before waiting.
            drop(admitted);
            return self.refuse(item, E_DSTORAGE_QUEUE_CLOSED);
        }
        if let Item::Request(p) = &item {
            self.shared.count_request(p.0.as_ref().ok());
        }
        st.live += 1;
        st.pending.push(item);
        // After uninstall or device loss nothing would submit it: it ends at once (a request cancelled or `DeviceLost`,
        // a marker in order).
        if st.pending.len() >= self.half() || self.shared.stopped() || self.shared.lost() {
            self.submit_locked(Some(self), &mut st);
        }
        drop(st);
        self.publish();
    }

    /// Ends an entry that never entered the order. A signal records the error, then publishes its fence without
    /// a submission, after the work already admitted on this queue has retired (by Close or uninstall).
    fn refuse(&self, item: Item, hr: Hresult) {
        match item {
            Item::Status(a, i) => a.complete(i, hr),
            Item::Request(_) => self.fail(hr, COMMAND_REQUEST, None),
            Item::Signal(f, v) => {
                let mut st = self.lock();
                self.fail_locked(&mut st, hr, COMMAND_SIGNAL, Some(ErrorParams { signal: [f.raw(), v] }));
                st = self.wait_retired(st);
                let after = st.order.retire();
                drop(st);
                (self.shared.fence)(f.raw(), v, after, None);
            }
        }
    }

    /// Submits everything pending. Requests become jobs of `me` (after device loss they end `DeviceLost`; with no queue
    /// handle, or after uninstall, they end cancelled); the jobs are posted before the lock is released, so the
    /// dispatcher receives this queue's requests and cancels in the order assigned here.
    fn submit_locked(&self, me: Option<&Arc<Self>>, st: &mut QState) {
        // Read once: loss is published before the queues are swept, so a request that slips past this check as a job
        // is failed by the dispatcher instead.
        let end = if self.shared.lost() { StorageError::DeviceLost } else { StorageError::Cancelled };
        if end == StorageError::DeviceLost {
            // A status entry behind no request must not report `S_OK` on a lost device.
            st.order.lose(end.hresult());
        }
        let me = me.filter(|_| end == StorageError::Cancelled && !self.shared.stopped());
        let mut jobs = Vec::new();
        for item in std::mem::take(&mut st.pending) {
            let marker = match item {
                Item::Request(p) => {
                    let (req, raw) = *p;
                    let seq = st.order.push_request();
                    match req {
                        Ok(req) => match me {
                            Some(me) => jobs.push(crate::engine::Job::new(me.clone(), seq, req, raw)),
                            None => self.finish_locked(st, seq, Err(end), &raw.0, Some(&req_path(&req))),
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
        // The dispatcher exited between the check above and the post: these end here.
        for j in self.shared.post_jobs(jobs) {
            self.finish_locked(st, j.seq(), Err(end), j.raw(), j.path());
        }
    }

    /// Records the terminal transition of request `seq`. `raw` and `path` describe it for the error record.
    pub fn finish(&self, seq: u64, res: Result<RetireAt, StorageError>, raw: &RawRequest, path: Option<&[u16]>) {
        self.finish_locked(&mut self.lock(), seq, res, raw, path);
        self.publish();
    }

    fn finish_locked(&self, st: &mut QState, seq: u64, res: Result<RetireAt, StorageError>, raw: &RawRequest, path: Option<&[u16]>) {
        // A copy or completion check can overlap loss on another thread. Decide success here, under the queue lock.
        let res = if self.shared.lost() {
            st.order.lose(StorageError::DeviceLost.hresult());
            res.and(Err(StorageError::DeviceLost))
        } else {
            res
        };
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

    /// Waits until the outbox is empty and no publisher is running: every marker released so far has taken effect,
    /// whichever thread published it. The wait releases the queue lock; the publisher wakes it when it is done.
    pub fn drain(&self) {
        let mut st = self.lock();
        while st.publishing || !st.outbox.is_empty() {
            if st.publishing {
                st = self.space.wait(st).unwrap_or_else(PoisonError::into_inner);
            } else {
                drop(st);
                self.publish();
                st = self.lock();
            }
        }
    }

    /// Runs released markers: status entries are written, fences signalled through the sink. Never under the lock.
    /// A signal the sink refuses is terminal too: it is counted and recorded (`RetrieveErrorRecord`, the error
    /// event) before the sink publishes its value (spec 21 T1). Device loss is published for the whole runtime.
    fn run(&self, fired: Vec<Fired>) {
        for f in fired {
            match f {
                Fired::Status(a, i, hr) => a.complete(i, hr),
                Fired::Signal(fence, value, after) => {
                    // `fence` holds its reference through the sink call and releases it here.
                    (self.shared.fence)(fence.raw(), value, after, Some(&mut |e| {
                        if e == biscuit_gpu::SinkError::DeviceLost {
                            self.shared.note_loss();
                        }
                        let e = StorageError::from(e);
                        self.shared.count_signal_error(e);
                        self.fail(e.hresult(), COMMAND_SIGNAL, Some(ErrorParams { signal: [fence.raw(), value] }));
                    }));
                }
            }
        }
    }

    /// `Submit`: submits everything pending (nothing is, once uninstall closed admission).
    pub fn submit(self: &Arc<Self>) {
        if let Some(_admitted) = self.shared.admit() {
            self.flush();
        }
    }

    /// Submits everything pending and publishes what that released. No admission is taken: the caller holds it, or
    /// is the loss sweep or the shutdown drain.
    pub fn flush(self: &Arc<Self>) {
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
        let admitted = self.shared.admit();
        self.lock().closed = true;
        if admitted.is_some() {
            self.cancel(0, 0);
            self.flush();
        }
        // Not admitted: uninstall is draining this queue, and wakes this wait when its entries retired.
        drop(self.wait_retired(self.lock()));
    }

    fn wait_retired<'a>(&self, mut st: MutexGuard<'a, QState>) -> MutexGuard<'a, QState> {
        while st.live > 0 {
            st = self.space.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        st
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
    use crate::engine::Shared;
    use biscuit_mem::timeline::{Completed, Point};
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::time::Duration;
    use windows_sys::Win32::Foundation::ERROR_FILE_NOT_FOUND;

    /// Records fence signals, holding admitted signals at `gate` after reporting any error and before publishing.
    #[derive(Default)]
    struct Sink {
        signals: Mutex<Vec<u64>>,
        gate: Mutex<Option<(Sender<()>, Receiver<()>)>>,
        fail: Mutex<Option<SinkError>>,
        lost: AtomicBool,
    }

    impl Sink {
        fn publisher(self: &Arc<Self>) -> crate::FencePublisher {
            let sink = self.clone();
            Box::new(move |_, value, _, report| {
                if let Some(report) = report {
                    if let Some(e) = *sink.fail.lock().unwrap_or_else(PoisonError::into_inner) {
                        report(e);
                    }
                    if let Some((entered, go)) = &*sink.gate.lock().unwrap_or_else(PoisonError::into_inner) {
                        let _ = entered.send(());
                        let _ = go.recv();
                    }
                }
                sink.signals.lock().unwrap_or_else(PoisonError::into_inner).push(value);
            })
        }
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
        fn fence(&self, _: u64, _: u64, _: RetireAt) -> Result<(), SinkError> {
            unreachable!("storage uses the publisher with an error recorder")
        }
        fn completed(&self) -> Completed {
            Completed::default()
        }
        fn lost(&self) -> bool {
            self.lost.load(Ordering::Acquire)
        }
    }

    struct NoFiles;
    impl file::Mount for NoFiles {
        fn open_read(&self, _: &[u16]) -> Result<HANDLE, u32> {
            Err(ERROR_FILE_NOT_FOUND)
        }
    }

    fn detached(sink: &Arc<Sink>) -> Arc<Shared> {
        Shared::detached(sink.clone(), sink.publisher(), Arc::new(NoFiles))
    }

    fn queue(sink: &Arc<Sink>) -> Option<Arc<QueueCore>> {
        QueueCore::new(&detached(sink), (0, 16, 0))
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

    fn gated(sink: &Sink) -> (Receiver<()>, Sender<()>) {
        let ((entered_tx, entered), (go, go_rx)) = (channel(), channel());
        *sink.gate.lock().unwrap_or_else(PoisonError::into_inner) = Some((entered_tx, go_rx));
        (entered, go)
    }

    /// Published device loss reaches the entries queues hold below their auto-submit threshold, on every queue: each
    /// request ends `DeviceLost`, the markers behind it fire, and a later entry ends the same way at once.
    #[test]
    fn loss_ends_unsubmitted_requests_and_markers_on_every_queue() {
        let sink = Arc::new(Sink::default());
        let sh = detached(&sink);
        let (Some(a), Some(b)) = (QueueCore::new(&sh, (0, 16, 0)), QueueCore::new(&sh, (0, 16, 0))) else { return };
        let s = Arc::new(StatusCore::new(3));
        assert!((0..3).all(|i| s.arm(i)));
        a.enqueue(request());
        a.enqueue(Item::Status(s.clone(), 0));
        a.enqueue(signal(1));
        b.enqueue(request());
        b.enqueue(Item::Status(s.clone(), 1));
        assert_eq!((a.lock().live, b.lock().live), (3, 2), "below the threshold: nothing was submitted");
        // The lost sink completes a fence as lost and says so.
        *sink.fail.lock().unwrap_or_else(PoisonError::into_inner) = Some(SinkError::DeviceLost);
        sh.lose();
        let lost = Some(u64::from(StorageError::DeviceLost.hresult() as u32));
        assert_eq!((s.get(0), s.get(1)), (lost, lost), "both queues: the status entries report the lost requests");
        assert_eq!((a.lock().live, b.lock().live), (0, 0));
        assert_eq!(*sink.signals.lock().unwrap_or_else(PoisonError::into_inner), [1], "the signal went to the sink, after its request");
        b.enqueue(request());
        b.enqueue(Item::Status(s.clone(), 2));
        assert_eq!(s.get(2), lost, "after the loss nothing stays pending");
        let r = sh.report();
        assert_eq!(r.errors[StorageError::DeviceLost.kind()], 4, "three requests and the signal");
        assert_eq!((r.requests, r.completed, r.failed, r.cancelled), (3, 0, 3, 0));
    }

    #[test]
    fn frontend_loss_wakes_an_idle_dispatcher_for_subthreshold_entries() -> Result<(), &'static str> {
        let sink = Arc::new(Sink::default());
        let mut io = crate::io::Io::new().ok_or("CPU I/O backend")?;
        let sh = Shared::listening(sink.clone(), sink.publisher(), Arc::new(NoFiles), &io);
        let q = QueueCore::new(&sh, (0, 16, 0)).ok_or("queue event")?;
        let s = Arc::new(StatusCore::new(1));
        assert!(s.arm(0));
        q.enqueue(request());
        q.enqueue(Item::Status(s.clone(), 0));
        assert_eq!(q.lock().live, 2);
        let (tx, swept) = channel();
        let dispatcher = std::thread::spawn({
            let sh = sh.clone();
            move || {
                io.wait(u32::MAX, &mut Vec::new());
                if sh.lost() {
                    sh.lose();
                }
                let _ = tx.send(());
            }
        });
        let wake = sh.loss_wake();
        sink.lost.store(true, Ordering::Release);
        wake();
        let woke = swept.recv_timeout(Duration::from_secs(5)).is_ok();
        if !woke {
            sh.stop();
        }
        assert!(dispatcher.join().is_ok() && woke, "frontend loss must wake the I/O wait without a guest submission");
        assert_eq!(s.get(0), Some(u64::from(E_FAIL as u32)));
        assert_eq!(sh.report().failed, 1);
        assert_eq!(q.lock().live, 0);
        Ok(())
    }

    #[test]
    fn terminal_transition_checks_loss_after_a_copy_and_preserves_first_error() -> Result<(), &'static str> {
        let sink = Arc::new(Sink::default());
        let q = queue(&sink).ok_or("queue event")?;
        let s = Arc::new(StatusCore::new(2));
        assert!(s.arm(0) && s.arm(1));
        let Item::Request(p) = request() else { unreachable!() };
        let mut st = q.lock();
        let seqs: [u64; 2] = std::array::from_fn(|i| {
            q.shared.count_request(p.0.as_ref().ok());
            st.live += 2;
            let QState { order, outbox, .. } = &mut *st;
            let seq = order.push_request();
            order.push_marker(Marker::Status(s.clone(), i as u32), outbox);
            seq
        });
        drop(st);
        sink.lost.store(true, Ordering::Release);
        q.finish(seqs[1], Ok(RetireAt::NOW), &p.1.0, None);
        q.finish(seqs[0], Err(StorageError::Cancelled), &p.1.0, None);
        assert_eq!(s.get(0), Some(u64::from(E_ABORT as u32)));
        assert_eq!(s.get(1), Some(u64::from(E_FAIL as u32)));
        let r = q.shared.report();
        assert_eq!((r.requests, r.completed, r.failed, r.cancelled), (2, 0, 1, 1));
        Ok(())
    }

    /// A loss only the sink has latched (the frontend met it while storage was idle) reaches status entries with no
    /// request ahead of them: one held unsubmitted and one enqueued afterwards both report the loss, never `S_OK`,
    /// and the loss is latched for the runtime.
    #[test]
    fn a_status_entry_with_no_request_ahead_reports_a_loss_the_sink_latched() {
        let sink = Arc::new(Sink::default());
        let sh = detached(&sink);
        let Some(q) = QueueCore::new(&sh, (0, 16, 0)) else { return };
        let s = Arc::new(StatusCore::new(2));
        assert!(s.arm(0) && s.arm(1));
        q.enqueue(Item::Status(s.clone(), 0));
        sink.lost.store(true, Ordering::Release);
        q.submit();
        q.enqueue(Item::Status(s.clone(), 1));
        let lost = Some(u64::from(StorageError::DeviceLost.hresult() as u32));
        assert_eq!((s.get(0), s.get(1)), (lost, lost), "submitted after the loss, and enqueued after it (no Submit needed)");
        assert!(sh.lost(), "observed from the sink's latch");
        assert_eq!(q.lock().live, 0);
    }

    /// A fence submit that fails with `VK_ERROR_OUT_OF_HOST_MEMORY` is a typed failure of that signal: it is not
    /// device loss, and a request another queue holds stays live.
    #[test]
    fn an_out_of_memory_fence_submit_is_not_device_loss() {
        let oom = SinkError::vk(ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        assert_eq!(SinkError::vk(ash::vk::Result::ERROR_DEVICE_LOST), SinkError::DeviceLost);
        assert_eq!(StorageError::from(oom), StorageError::Vulkan(ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw()));
        let sink = Arc::new(Sink::default());
        let sh = detached(&sink);
        let (Some(q), Some(other)) = (QueueCore::new(&sh, (0, 16, 0)), QueueCore::new(&sh, (0, 16, 0))) else { return };
        other.enqueue(request());
        *sink.fail.lock().unwrap_or_else(PoisonError::into_inner) = Some(oom);
        let (entered, go) = gated(&sink);
        q.enqueue(signal(9));
        let publisher = std::thread::spawn({
            let q = q.clone();
            move || q.submit()
        });
        assert!(entered.recv_timeout(Duration::from_secs(5)).is_ok());
        assert!(sink.signals.lock().unwrap_or_else(PoisonError::into_inner).is_empty());
        assert!(q.lock().first.is_some_and(|f| f.0.hresult == E_FAIL && f.0.command_type == COMMAND_SIGNAL));
        assert!(go.send(()).is_ok() && publisher.join().is_ok());
        assert!(!sh.lost(), "only VK_ERROR_DEVICE_LOST is loss");
        assert!(matches!(&*other.lock(), st if st.live == 1 && st.pending.len() == 1), "the other queue's request is untouched");
        let st = q.lock();
        assert_eq!((st.live, st.failures), (0, 1), "the signal is terminal: failed, recorded");
        assert!(st.first.is_some_and(|f| f.0.hresult == E_FAIL && f.0.command_type == COMMAND_SIGNAL));
        assert_eq!(sh.report().errors[StorageError::Vulkan(0).kind()], 1);
        // Handed to the sink once: publishing the value behind its predecessors is the sink's half (spec 21 T1).
        assert_eq!(*sink.signals.lock().unwrap_or_else(PoisonError::into_inner), [9]);
    }

    /// The uninstall drain returns only once every released marker is published: not while another thread is inside
    /// the fence signal, and not while a queue's final release is.
    #[test]
    fn shutdown_waits_for_markers_another_thread_is_publishing() {
        let sink = Arc::new(Sink::default());
        let sh = detached(&sink);
        let Some(q) = QueueCore::new(&sh, (0, 16, 0)) else { return };
        let (entered, go) = gated(&sink);
        let flush = |sh: &Arc<Shared>| {
            let (tx, rx) = channel();
            let sh = sh.clone();
            (std::thread::spawn(move || {
                sh.shutdown();
                let _ = tx.send(());
            }), rx)
        };
        // 1: another thread owns the outbox.
        q.enqueue(signal(1));
        let publisher = std::thread::spawn({
            let q = q.clone();
            move || q.submit()
        });
        assert!(entered.recv().is_ok(), "the signal is being published");
        let (flusher, flushed) = flush(&sh);
        assert!(flushed.recv_timeout(Duration::from_millis(100)).is_err(), "returned ahead of the publication");
        assert!(go.send(()).is_ok());
        assert!(flushed.recv_timeout(Duration::from_secs(10)).is_ok() && flusher.join().is_ok() && publisher.join().is_ok());
        assert_eq!(*sink.signals.lock().unwrap_or_else(PoisonError::into_inner), [1]);
        // 2: a queue (of a runtime still admitting) is in its final release, no longer reachable, publishing what it
        // held.
        let sh = detached(&sink);
        let Some(q) = QueueCore::new(&sh, (0, 16, 0)) else { return };
        q.enqueue(signal(2));
        let release = std::thread::spawn(move || drop(q));
        assert!(entered.recv().is_ok(), "the final release is publishing");
        let (flusher, flushed) = flush(&sh);
        assert!(flushed.recv_timeout(Duration::from_millis(100)).is_err(), "returned ahead of the final release");
        assert!(go.send(()).is_ok());
        assert!(flushed.recv_timeout(Duration::from_secs(10)).is_ok() && flusher.join().is_ok() && release.join().is_ok());
        assert_eq!(*sink.signals.lock().unwrap_or_else(PoisonError::into_inner), [1, 2]);
    }

    /// Uninstall closes admission before draining. Refused signals complete locally once their own queue retires.
    #[test]
    fn shutdown_closes_admission_on_every_queue_before_it_drains() {
        let sink = Arc::new(Sink::default());
        let sh = detached(&sink);
        let (Some(a), Some(b)) = (QueueCore::new(&sh, (0, 16, 0)), QueueCore::new(&sh, (0, 16, 0))) else { return };
        let (entered, go) = gated(&sink);
        b.enqueue(signal(1));
        let publisher = std::thread::spawn({
            let b = b.clone();
            move || b.submit()
        });
        assert!(entered.recv().is_ok(), "queue B's signal is being published");
        let (tx, stopped) = channel();
        let stopper = std::thread::spawn({
            let sh = sh.clone();
            move || {
                sh.shutdown();
                let _ = tx.send(());
            }
        });
        while !sh.closing() {
            std::thread::yield_now();
        }
        // Queue A holds nothing: the drain has nothing of it to wait for, now or once it returned.
        let s = Arc::new(StatusCore::new(1));
        assert!(s.arm(0));
        let (tx, through) = channel();
        let late = std::thread::spawn({
            let (a, s) = (a.clone(), s.clone());
            move || {
                a.enqueue(signal(2));
                a.enqueue(Item::Status(s, 0));
                a.enqueue(request());
                a.submit();
                let _ = tx.send(());
            }
        });
        assert!(through.recv_timeout(Duration::from_secs(10)).is_ok(), "queue A's refusals do not wait for queue B");
        assert!(stopped.try_recv().is_err(), "the drain still waits for queue B's publisher");
        assert_eq!(s.get(0), Some(u64::from(E_ABORT as u32)), "the status entry is complete, refused");
        let same_queue = std::thread::spawn({
            let b = b.clone();
            move || b.enqueue(signal(3))
        });
        // SAFETY: queue B owns the event for the duration of this wait.
        let wait = unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(b.event.0, 5000) };
        assert_eq!(wait, 0);
        assert_eq!(*sink.signals.lock().unwrap_or_else(PoisonError::into_inner), [2]);
        assert!(go.send(()).is_ok());
        assert!(stopped.recv_timeout(Duration::from_secs(10)).is_ok() && stopper.join().is_ok() && publisher.join().is_ok() && late.join().is_ok() && same_queue.join().is_ok());
        a.enqueue(signal(4));
        assert_eq!(*sink.signals.lock().unwrap_or_else(PoisonError::into_inner), [2, 1, 3, 4]);
        let r = sh.report();
        assert_eq!((r.requests, r.completed, r.failed, r.cancelled, r.modes[0]), (0, 0, 0, 0, 0));
        let st = a.lock();
        assert_eq!((st.live, st.pending.len(), st.failures), (0, 0, 3), "the refused entries are recorded outside the order");
        assert!(st.first.is_some_and(|f| f.0.hresult == E_ABORT && f.0.command_type == COMMAND_SIGNAL));
    }

    #[test]
    fn enqueue_that_loses_a_race_to_close_does_not_block_the_shutdown_drain() -> Result<(), &'static str> {
        let sink = Arc::new(Sink::default());
        let q = queue(&sink).ok_or("queue event")?;
        q.enqueue(request());
        let mut st = q.lock();
        let signaler = std::thread::spawn({
            let q = q.clone();
            move || q.enqueue(signal(1))
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while q.shared.admitted_calls() == 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(q.shared.admitted_calls(), 1);
        let (tx, drained) = channel();
        let stopper = std::thread::spawn({
            let sh = q.shared.clone();
            move || {
                sh.shutdown();
                let _ = tx.send(());
            }
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !q.shared.closing() && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(q.shared.closing());
        st.closed = true; // The state a Close after admission ends sets before it waits for the drain.
        drop(st);
        assert!(drained.recv_timeout(Duration::from_secs(5)).is_ok());
        assert!(signaler.join().is_ok() && stopper.join().is_ok());
        assert_eq!(*sink.signals.lock().unwrap_or_else(PoisonError::into_inner), [1]);
        assert!(q.lock().first.is_some_and(|f| f.0.hresult == E_DSTORAGE_QUEUE_CLOSED));
        Ok(())
    }

    /// An enqueue into a full queue whose own submit ends a pending request (and so frees a slot) goes on at once
    /// instead of sleeping until some other entry retires.
    #[test]
    fn full_queue_enqueue_rechecks_capacity_after_its_own_submit() {
        let sink = Arc::new(Sink::default());
        let Some(q) = QueueCore::new(&detached(&sink), (0, 4, 0)) else { return };
        let (entered, go) = gated(&sink);
        q.enqueue(signal(1));
        let publisher = std::thread::spawn({
            let q = q.clone();
            move || q.submit()
        });
        assert!(entered.recv().is_ok(), "one entry is held live by its publication");
        q.enqueue(signal(2));
        q.enqueue(signal(3)); // auto-submit: both wait in the outbox behind the publisher
        q.enqueue(request()); // pending, and the queue is full
        assert!(matches!(&*q.lock(), st if st.live == 4 && st.pending.len() == 1));
        // Its submit ends the request at once (no dispatcher): three entries are live, so there is room.
        let (tx, through) = channel();
        let enqueuer = std::thread::spawn({
            let q = q.clone();
            move || {
                q.enqueue(signal(4));
                let _ = tx.send(());
            }
        });
        let passed = through.recv_timeout(Duration::from_secs(10)).is_ok();
        drop(go); // the gate opens for every signal
        assert!(publisher.join().is_ok() && enqueuer.join().is_ok());
        assert!(passed, "slept on a full queue after its own submit freed a slot");
    }
}
