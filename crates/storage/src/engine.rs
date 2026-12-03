//! The dispatcher (spec 21 L1, S6, S8): one thread owns the read backend, the lane pools and the rings; a pool of at
//! most four workers runs the CPU codecs. Queues post submitted requests and cancels to the inbox and wake it.
//!
//! A request moves `New → [Held] → Reading → Decoding → Ready → Gpu → terminal`, skipping what its source, codec and
//! destination do not need (a memory source is copied at once; a stored request needs no decode; a memory or host
//! destination is written by the CPU). Cancellation reaches every state before `Gpu`: a read in flight is cancelled
//! and finishes when its completion arrives, a decode finishes when its worker returns. `Gpu` requests finish when
//! their lane point is polled complete (the entropy status words are checked then), or fail on device loss. While any
//! request waits on the GPU or on a full ring the thread wakes at least every millisecond; it never waits on a Vulkan
//! object. Every path ends in exactly one [`QueueCore::finish`].
//!
//! Terminal states (spec 21 T1). Device loss is exactly `VK_ERROR_DEVICE_LOST`, latched by the sink before the
//! observing call returns and published once in [`Shared`] by whoever sees it first: the dispatcher at the start of a
//! turn, after a lane submit and after a poll, a queue when a fence signal reports it or when it submits and finds
//! the sink's latch set (a loss the frontend met with storage idle). Publishing ends the requests
//! every tracked queue still holds unsubmitted, and the dispatcher fails every request it holds whatever its state (a
//! read or decode in flight when its completion returns, since its buffer is in use until then) and every request
//! posted later; a lane submit that reports loss is published before any of its requests ends, so no marker behind
//! them is released as if the device were alive. Any other failure (a refusal, another `VkResult`) ends only the
//! requests of the batch that met it: batches submitted earlier still complete, and the dispatcher exits, and
//! destroys its pools and buffers, only once they have (or the device is lost).
//!
//! Shutdown ([`Shared::shutdown`]) is a different thing from the loss sweep ([`Shared::lose`]). The sweep runs on
//! the dispatcher, publishes what it can and waits for nobody. Shutdown first closes admission for every queue under
//! one lock, so no guest call can release a marker behind its back, then waits for the calls already inside and
//! drains what they left.

use crate::abi::{Codec, Dst, RawRequest, Req, Src};
use crate::file::Mount;
use crate::io::{Done, ERROR_HANDLE_EOF, Io, RING_ENTRIES, Read, Waker};
use crate::lanes::{Gpu, StageErr};
use crate::queue::{QueueCore, Raw};
use crate::zlib::{ZlibError, inflate};
use crate::{Corrupt, ERROR_KINDS, InstallError, StorageError};
use biscuit_gpu::entropy::{Frame, FrameError, SLOTS};
use biscuit_gpu::{Place, StreamSink};
use biscuit_mem::timeline::RetireAt;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

/// Largest decoded output of one request (and of the inflated frame of a zlib-then-entropy request).
const MAX_DECODE: u32 = 256 << 20;
/// Reads in flight.
const MAX_READS: usize = (RING_ENTRIES / 2) as usize;
/// Read buffer bytes in flight.
const MAX_READ_BYTES: u64 = 256 << 20;
/// Latency samples kept per phase.
const MAX_SAMPLES: usize = 1 << 16;

/// Names of the codec modes, indexed like [`Report::modes`].
pub const MODES: [&str; 4] = ["stored", "zlib", "entropy", "zlib+entropy"];
/// Names of the entropy destination modes, indexed like [`Report::entropy_modes`].
pub const ENTROPY_MODES: [&str; 3] = ["buffer-direct", "image-copy", "tiled-detile"];

/// p50 / p99 of one phase, in nanoseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Percentiles {
    /// Median.
    pub p50: u64,
    /// 99th percentile.
    pub p99: u64,
    /// Samples.
    pub samples: usize,
}

fn percentiles(v: &[u64]) -> Percentiles {
    let mut s = v.to_vec();
    s.sort_unstable();
    let at = |q: usize| s.get((s.len().saturating_sub(1)) * q / 100).copied().unwrap_or(0);
    Percentiles { p50: at(50), p99: at(99), samples: s.len() }
}

/// Use of one entropy table slot by requests that completed.
#[derive(Clone, Copy, Debug, Default)]
pub struct TableUse {
    /// [`crate::table_id`] of the table loaded when the request was staged.
    pub id: u64,
    /// Its log.
    pub log: u32,
    /// Requests decoded.
    pub requests: u64,
    /// Chunks decoded.
    pub chunks: u64,
    /// Bytes produced.
    pub bytes: u64,
}

/// Counters of the storage runtime (spec 21 §9 and the owner amendment).
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// `"ioring"` or `"overlapped-iocp"`.
    pub io_backend: &'static str,
    /// Requests admitted into a queue.
    pub requests: u64,
    /// Requests completed successfully.
    pub completed: u64,
    /// Requests failed (not counting cancellations).
    pub failed: u64,
    /// Requests cancelled.
    pub cancelled: u64,
    /// Admitted request and signal errors per kind ([`ERROR_KINDS`]).
    pub errors: [u64; ERROR_KINDS.len()],
    /// Enqueued requests per codec ([`MODES`]).
    pub modes: [u64; 4],
    /// Enqueued tiled requests.
    pub tiled: u64,
    /// Completed entropy requests per destination mode ([`ENTROPY_MODES`]).
    pub entropy_modes: [u64; 3],
    /// Completed entropy decodes per table slot.
    pub tables: [Option<TableUse>; SLOTS],
    /// Bytes read from files.
    pub bytes_read: u64,
    /// Bytes produced by zlib.
    pub bytes_inflated: u64,
    /// Bytes written into staging spans.
    pub bytes_staged: u64,
    /// Staging ring size now.
    pub staging_bytes: u64,
    /// Times the staging ring wrapped back to its start.
    pub ring_wraps: u64,
    /// Raw staging reservations that found the ring full.
    pub ring_full: u64,
    /// Requests deferred at least once by a full ring (backpressure stalls).
    pub backpressure_stalls: u64,
    /// Lane batches submitted (T, C).
    pub submits: [u64; 2],
    /// Requests held by the fault-injection delay.
    pub delayed: u64,
    /// File read latency.
    pub io_ns: Percentiles,
    /// CPU decode latency.
    pub decode_ns: Percentiles,
    /// GPU lane latency (submit to polled completion).
    pub gpu_ns: Percentiles,
}

#[derive(Default)]
struct Stats {
    r: Report,
    io: Vec<u64>,
    decode: Vec<u64>,
    gpu: Vec<u64>,
}

fn sample(v: &mut Vec<u64>, t: Instant) {
    if v.len() < MAX_SAMPLES {
        v.push(t.elapsed().as_nanos() as u64);
    }
}

/// A decoded request: the bytes to stage (or the GPU form of its frame) and the frame.
struct Decoded {
    bytes: Vec<u8>,
    frame: Option<Frame>,
}

type TableReply = Sender<Result<u64, InstallError>>;

#[derive(Default)]
struct Inbox {
    jobs: Vec<Job>,
    /// Queue key, mask, value and the number of `jobs` posted before the cancel (later ones are not cancelled).
    cancels: Vec<(usize, u64, u64, usize)>,
    decoded: Vec<(u64, Result<Decoded, StorageError>, Instant)>,
    tables: Vec<(u32, u32, Vec<u32>, TableReply)>,
    stop: bool,
    closed: bool,
}

/// State shared by the queues, the codec workers and the dispatcher.
pub struct Shared {
    /// The frontend.
    pub sink: Arc<dyn StreamSink>,
    /// Publishes fence markers and reports a lane refusal before the fence becomes visible.
    pub fence: crate::FencePublisher,
    /// Guest paths.
    pub mount: Arc<dyn Mount>,
    inbox: Mutex<Inbox>,
    waker: Waker,
    stats: Mutex<Stats>,
    stopped: AtomicBool,
    /// Device loss was observed (spec 21 T1); never cleared.
    lost: AtomicBool,
    staging: AtomicU64,
    /// Every queue created on this runtime (swept by [`Shared::lose`], drained by [`Shared::shutdown`]).
    queues: Mutex<Vec<Weak<QueueCore>>>,
    gate: Mutex<Gate>,
    /// A queue went, or an admitted guest call returned.
    gone: Condvar,
    #[cfg(feature = "fault-injection")]
    delay: Mutex<Option<(u64, u64, u32)>>,
}

/// Who may still release markers (spec 21 T1 shutdown): one lock for every queue of the runtime.
#[derive(Default)]
struct Gate {
    /// Uninstall closed admission: from here on no guest call enters a queue's order.
    closed: bool,
    /// Guest calls admitted and not yet returned.
    inside: usize,
    /// Queues created and not yet gone: a queue in its final release is no longer in `queues` but still publishes.
    alive: usize,
}

/// A guest call that may release markers; admitted until dropped.
pub struct Admitted<'a>(&'a Shared);

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        self.0.gate().inside -= 1;
        self.0.gone.notify_all();
    }
}

impl Shared {
    fn new(sink: Arc<dyn StreamSink>, fence: crate::FencePublisher, mount: Arc<dyn Mount>, inbox: Inbox, waker: Waker, stats: Stats) -> Self {
        Self {
            sink,
            fence,
            mount,
            inbox: Mutex::new(inbox),
            waker,
            stats: Mutex::new(stats),
            stopped: AtomicBool::new(false),
            lost: AtomicBool::new(false),
            staging: AtomicU64::new(0),
            queues: Mutex::new(Vec::new()),
            gate: Mutex::new(Gate::default()),
            gone: Condvar::new(),
            #[cfg(feature = "fault-injection")]
            delay: Mutex::new(None),
        }
    }

    fn inbox(&self) -> MutexGuard<'_, Inbox> {
        self.inbox.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn gate(&self) -> MutexGuard<'_, Gate> {
        self.gate.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Admits a guest call that may release markers (an enqueue, `Submit`, `Close`), for as long as the result
    /// lives; `None` once uninstall closed admission, when the call must refuse its entry outside the order.
    pub fn admit(&self) -> Option<Admitted<'_>> {
        let mut g = self.gate();
        if g.closed {
            return None;
        }
        g.inside += 1;
        Some(Admitted(self))
    }

    fn stats(&self) -> MutexGuard<'_, Stats> {
        self.stats.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `f` on the inbox and wakes the dispatcher, unless it already exited (then `f` gets `None`). The wake
    /// happens under the lock, so it never reaches a released backend handle.
    fn post<R>(&self, f: impl FnOnce(Option<&mut Inbox>) -> R) -> R {
        let mut ib = self.inbox();
        if ib.closed {
            return f(None);
        }
        let r = f(Some(&mut ib));
        self.waker.wake();
        r
    }

    /// The dispatcher stopped or is stopping: new requests are cancelled.
    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// Hands submitted requests to the dispatcher; returns them when it has exited (the caller cancels them). The
    /// queue posts under its own lock, so its requests and cancels reach the inbox in the order it assigned them.
    pub fn post_jobs(&self, jobs: Vec<Job>) -> Vec<Job> {
        if jobs.is_empty() {
            return jobs;
        }
        self.post(|ib| match ib {
            Some(ib) => {
                ib.jobs.extend(jobs);
                Vec::new()
            }
            None => jobs,
        })
    }

    /// `CancelRequestsWithTag` for the requests of queue `key` the dispatcher holds (posted under the queue lock, after
    /// every request that queue submitted before it).
    pub fn post_cancel(&self, key: usize, mask: u64, value: u64) {
        self.post(|ib| {
            if let Some(ib) = ib {
                let posted = ib.jobs.len();
                ib.cancels.push((key, mask, value, posted));
            }
        });
    }

    /// `SetStagingBufferSize`: applied once no request is live.
    pub fn request_staging(&self, bytes: u64) {
        self.staging.store(bytes.max(1), Ordering::Release);
        self.post(|_| ());
    }

    /// Counts one request admitted into a queue.
    pub fn count_request(&self, req: Option<&Req>) {
        let mut s = self.stats();
        s.r.requests += 1;
        if let Some(r) = req {
            s.r.modes[r.codec as usize] += 1;
            s.r.tiled += u64::from(r.tile.is_some());
        }
    }

    /// Counts one request's terminal transition (`None`: success).
    pub fn count(&self, err: Option<StorageError>) {
        let mut s = self.stats();
        match err {
            None => s.r.completed += 1,
            Some(StorageError::Cancelled) => s.r.cancelled += 1,
            Some(_) => s.r.failed += 1,
        }
        if let Some(e) = err {
            s.r.errors[e.kind()] += 1;
        }
    }

    /// Signals contribute to the error tally but do not enter the request totals.
    pub fn count_signal_error(&self, error: StorageError) {
        self.stats().r.errors[error.kind()] += 1;
    }

    /// The counters so far.
    pub fn report(&self) -> Report {
        let s = self.stats();
        Report { io_ns: percentiles(&s.io), decode_ns: percentiles(&s.decode), gpu_ns: percentiles(&s.gpu), ..s.r.clone() }
    }

    /// Asks the dispatcher to stop.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.post(|ib| {
            if let Some(ib) = ib {
                ib.stop = true;
            }
        });
    }

    /// Device loss was observed. From then on every request ends `DeviceLost` where it stands. A loss only the sink
    /// has latched so far (the frontend met it, on a path storage was not part of) is observed here: it is latched
    /// and the dispatcher is woken to publish it.
    pub fn lost(&self) -> bool {
        if self.lost.load(Ordering::Acquire) {
            return true;
        }
        let lost = self.sink.lost();
        if lost {
            self.note_loss();
        }
        lost
    }

    /// A thread other than the dispatcher observed device loss (a fence signal reported it, or the sink's latch was
    /// found set): latches it and wakes the dispatcher, which publishes it ([`Shared::lose`]) and fails what it holds.
    pub fn note_loss(&self) {
        if !self.lost.swap(true, Ordering::AcqRel) {
            self.post(|_| ());
        }
    }

    /// The frontend only wakes the dispatcher here. The dispatcher owns the sweep, and the weak reference lets it
    /// stop independently of the frontend.
    pub fn loss_wake(self: &Arc<Self>) -> Arc<dyn Fn() + Send + Sync> {
        let weak = Arc::downgrade(self);
        Arc::new(move || {
            if let Some(sh) = weak.upgrade() {
                sh.note_loss();
            }
        })
    }

    /// Publishes device loss (spec 21 T1): latches it, then ends what every tracked queue still holds unsubmitted
    /// (`DeviceLost`), so the markers behind those requests fire too. A sweep, not a drain: it publishes what this
    /// thread can and waits for nobody. Markers another thread is publishing are that thread's to finish, and a
    /// queue in its final release ends its own.
    pub fn lose(&self) {
        self.lost.store(true, Ordering::Release);
        // Dropped with no lock held: this may be a queue's final release, which publishes and untracks.
        for q in self.tracked() {
            q.flush();
        }
    }

    fn tracked(&self) -> Vec<Arc<QueueCore>> {
        self.queues.lock().unwrap_or_else(PoisonError::into_inner).iter().filter_map(Weak::upgrade).collect()
    }

    /// Tracks a new queue for [`Shared::lose`] and [`Shared::shutdown`].
    pub fn track(&self, q: &Arc<QueueCore>) {
        self.gate().alive += 1;
        let mut v = self.queues.lock().unwrap_or_else(PoisonError::into_inner);
        v.retain(|w| w.strong_count() > 0);
        v.push(Arc::downgrade(q));
    }

    /// A tracked queue finished its final release (its last markers are published).
    pub fn untrack(&self) {
        self.gate().alive -= 1;
        self.gone.notify_all();
    }

    /// Uninstall, after [`Shared::stop`] and the dispatcher's exit (spec 21 T1 shutdown). Admission closes first,
    /// for every queue at once: a guest call that arrives later is refused before it can release a marker, so no
    /// queue drained here can gain one behind this call. Then the calls already admitted are waited for (each
    /// publishes what it released, or leaves it in an outbox). Only then is the admitted work drained: what every
    /// queue still holds is submitted, so its requests end cancelled and its status entries and signals fire in
    /// enqueue order, each outbox is drained ([`QueueCore::drain`]), and a queue in its final release, which can no
    /// longer be reached here, is waited for. When this returns every admitted marker is published. No queue lock
    /// is held while waiting.
    pub fn shutdown(&self) {
        let mut g = self.gate();
        g.closed = true;
        while g.inside > 0 {
            g = self.gone.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        drop(g);
        loop {
            let queues = self.tracked();
            for q in &queues {
                q.flush();
                q.drain();
            }
            // The references held here keep `queues` alive, so any other queue still counted is releasing (or new).
            let g = self.gate();
            let settled = g.alive <= queues.len();
            if settled {
                drop(g);
            } else {
                drop(self.gone.wait_timeout(g, Duration::from_millis(1)));
            }
            // Dropped with no lock held: this may be a queue's final release, which publishes and untracks.
            drop(queues);
            if settled {
                return;
            }
        }
    }

    /// Loads an entropy table on the dispatcher thread.
    pub fn set_table(&self, slot: u32, log: u32, entries: Vec<u32>) -> Result<u64, InstallError> {
        let (tx, rx) = channel();
        self.post(|ib| match ib {
            Some(ib) => ib.tables.push((slot, log, entries, tx)),
            None => drop(tx),
        });
        rx.recv().unwrap_or(Err(InstallError::Installed))
    }

    /// `fault-injection`: holds requests whose tag matches.
    #[cfg(feature = "fault-injection")]
    pub fn set_delay(&self, mask: u64, value: u64, after: u32) {
        *self.delay.lock().unwrap_or_else(PoisonError::into_inner) = Some((mask, value, after));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum St {
    New,
    /// Held by the fault-injection delay until the count of later terminal transitions reaches 0.
    #[cfg_attr(not(feature = "fault-injection"), allow(dead_code))]
    Held(u32),
    Reading,
    Decoding,
    Ready,
    Recorded(usize, Option<(u64, u32)>),
    Gpu(RetireAt, Option<(u64, u32)>),
}

#[cfg(test)]
impl Shared {
    /// A runtime with no dispatcher (its inbox refuses every post, as after exit): the queue bookkeeping alone.
    pub fn detached(sink: Arc<dyn StreamSink>, fence: crate::FencePublisher, mount: Arc<dyn Mount>) -> Arc<Self> {
        Arc::new(Self::new(sink, fence, mount, Inbox { closed: true, ..Inbox::default() }, Waker::Event(0), Stats::default()))
    }

    /// A dispatcher inbox with a real I/O wake handle, without GPU lanes.
    pub fn listening(sink: Arc<dyn StreamSink>, fence: crate::FencePublisher, mount: Arc<dyn Mount>, io: &Io) -> Arc<Self> {
        Arc::new(Self::new(sink, fence, mount, Inbox::default(), io.waker(), Stats::default()))
    }

    /// Uninstall closed admission (it may still be waiting for admitted calls).
    pub fn closing(&self) -> bool {
        self.gate().closed
    }

    /// Number of admitted calls that still hold their admission guard.
    pub fn admitted_calls(&self) -> usize {
        self.gate().inside
    }
}

/// One submitted request.
pub struct Job {
    q: Arc<QueueCore>,
    seq: u64,
    req: Req,
    raw: Raw<RawRequest>,
    st: St,
    /// Ends with this error when its read or decode returns (cancelled, or the device was lost meanwhile).
    cancel: Option<StorageError>,
    data: Vec<u8>,
    frame: Option<Frame>,
    /// Stored bytes were read straight into a memory destination.
    direct: bool,
    stalled: bool,
    t: Instant,
}

impl Job {
    /// A request submitted on `q` as `seq`.
    pub fn new(q: Arc<QueueCore>, seq: u64, req: Req, raw: Raw<RawRequest>) -> Self {
        Self { q, seq, req, raw, st: St::New, cancel: None, data: Vec::new(), frame: None, direct: false, stalled: false, t: Instant::now() }
    }

    /// Its sequence number on its queue.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// The guest request, for the error record.
    pub fn raw(&self) -> &RawRequest {
        &self.raw.0
    }

    /// Its file path, for the error record.
    pub fn path(&self) -> Option<&[u16]> {
        match &self.req.src {
            Src::File { file, .. } => Some(file.path.as_slice()),
            Src::Memory { .. } => None,
        }
    }

    fn finish(self, res: Result<RetireAt, StorageError>) {
        self.q.finish(self.seq, res, &self.raw.0, self.path());
    }
}

fn decode(codec: Codec, data: &[u8], size: u32) -> Result<Decoded, StorageError> {
    let zerr = |e| match e {
        ZlibError::Corrupt(_) => StorageError::Corrupt(Corrupt::Zlib),
        ZlibError::Dictionary => StorageError::Unsupported,
    };
    let frame = |bytes: &[u8]| -> Result<Decoded, StorageError> {
        let f = Frame::parse(bytes, size).map_err(|e| match e {
            FrameError::Corrupt(_) => StorageError::Corrupt(Corrupt::Frame),
            FrameError::NoTables => StorageError::NoTables,
        })?;
        Ok(Decoded { bytes: f.gpu_input(bytes), frame: Some(f) })
    };
    if size > MAX_DECODE {
        return Err(StorageError::TooLarge);
    }
    match codec {
        Codec::Stored => Ok(Decoded { bytes: data.to_vec(), frame: None }),
        Codec::Zlib => Ok(Decoded { bytes: inflate(data, size as usize).map_err(zerr)?, frame: None }),
        Codec::Entropy => frame(data),
        Codec::ZlibEntropy => {
            let (len, z) = data.split_first_chunk::<4>().ok_or(StorageError::Corrupt(Corrupt::Zlib))?;
            let len = u32::from_le_bytes(*len);
            if len > MAX_DECODE {
                return Err(StorageError::TooLarge);
            }
            frame(&inflate(z, len as usize).map_err(zerr)?)
        }
    }
}

/// A codec job: id, codec, input, size.
type Work = (u64, Codec, Vec<u8>, u32);
/// Status words of an entropy decode (offset, count).
type Words = Option<(u64, u32)>;

/// The codec workers.
struct Pool {
    tx: Option<Sender<Work>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Pool {
    fn new(sh: &Arc<Shared>) -> Self {
        let (tx, rx) = channel::<Work>();
        let rx = Arc::new(Mutex::new(rx));
        let n = std::thread::available_parallelism().map_or(2, |n| n.get()).clamp(1, 4);
        let threads = (0..n)
            .filter_map(|i| {
                let (rx, sh): (Arc<Mutex<Receiver<_>>>, Arc<Shared>) = (rx.clone(), sh.clone());
                std::thread::Builder::new()
                    .name(format!("biscuit-storage-codec-{i}"))
                    .spawn(move || {
                        loop {
                            let next = rx.lock().unwrap_or_else(PoisonError::into_inner).recv();
                            let Ok((id, codec, data, size)) = next else { return };
                            let t = Instant::now();
                            let r = decode(codec, &data, size);
                            sh.post(|ib| {
                                if let Some(ib) = ib {
                                    ib.decoded.push((id, r, t));
                                }
                            });
                        }
                    })
                    .ok()
            })
            .collect();
        Self { tx: Some(tx), threads }
    }

    fn run(&self, id: u64, codec: Codec, data: Vec<u8>, size: u32) -> bool {
        self.tx.as_ref().is_some_and(|tx| tx.send((id, codec, data, size)).is_ok())
    }

    fn join(mut self) {
        self.tx = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

struct Engine {
    sh: Arc<Shared>,
    io: Io,
    gpu: Gpu,
    pool: Pool,
    jobs: BTreeMap<u64, Job>,
    next: u64,
    reads: usize,
    read_bytes: u64,
    done: Vec<Done>,
    lost: bool,
    stopping: bool,
}

/// Starts the dispatcher over `sink` and `mount`.
pub fn start((sink, fence, subscribe): crate::Frontend, mount: Arc<dyn Mount>) -> Result<(Arc<Shared>, std::thread::JoinHandle<()>), InstallError> {
    let io = Io::new().ok_or(InstallError::Io)?;
    let gpu = Gpu::new(sink.clone(), crate::abi::DEFAULT_STAGING).map_err(InstallError::Gpu)?;
    let mut stats = Stats::default();
    stats.r.io_backend = io.name();
    stats.r.staging_bytes = gpu.staging_size();
    let sh = Arc::new(Shared::new(sink, fence, mount, Inbox::default(), io.waker(), stats));
    let pool = Pool::new(&sh);
    let eng = Engine { sh: sh.clone(), io, gpu, pool, jobs: BTreeMap::new(), next: 0, reads: 0, read_bytes: 0, done: Vec::new(), lost: false, stopping: false };
    let wake = sh.loss_wake();
    let keep_wake = wake.clone();
    let thread = std::thread::Builder::new()
        .name("biscuit-storage".into())
        .spawn(move || {
            eng.run();
            drop(keep_wake);
        })
        .map_err(|_| InstallError::Io)?;
    subscribe(wake);
    Ok((sh, thread))
}

impl Engine {
    fn run(mut self) {
        loop {
            // Loss first: nothing posted this turn may start on a lost device.
            if !self.lost && self.sh.lost() {
                self.lose();
            }
            let ib = std::mem::take(&mut *self.sh.inbox());
            let first = self.next;
            for j in ib.jobs {
                self.add(j);
            }
            for (key, mask, value, posted) in ib.cancels {
                // Only requests submitted before the cancel: the ids of this batch are `first..` in posting order.
                let last = first + posted as u64;
                self.cancel(|id, j| id < last && j.q.key() == key && j.req.tag & mask == value);
            }
            for (id, r, t) in ib.decoded {
                sample(&mut self.sh.stats().decode, t);
                self.decoded(id, r);
            }
            for (slot, log, entries, reply) in ib.tables {
                let _ = reply.send(self.set_table(slot, log, &entries));
            }
            if ib.stop || self.stopping {
                self.stopping = true;
                self.cancel(|_, _| true);
            }
            for d in std::mem::take(&mut self.done) {
                self.read_done(d);
            }
            self.start();
            self.stage();
            self.poll();
            self.resize();
            if self.stopping && self.jobs.is_empty() && (self.gpu.idle() || self.lost) {
                break;
            }
            // Reads that failed at once wait in `done` with no packet behind them: collect them without blocking.
            let now = self.releasable() || !self.done.is_empty();
            let busy = !self.gpu.idle() || self.io.backlog() || self.jobs.values().any(|j| matches!(j.st, St::Ready | St::Gpu(..)));
            self.io.wait(if now { 0 } else if busy { 1 } else { u32::MAX }, &mut self.done);
        }
        // Exit: no request or table may be posted after this point without being refused by the poster.
        let (rest, tables) = {
            let mut ib = self.sh.inbox();
            ib.closed = true;
            (std::mem::take(&mut ib.jobs), std::mem::take(&mut ib.tables))
        };
        for j in rest {
            j.finish(Err(StorageError::Cancelled));
        }
        for (.., reply) in tables {
            let _ = reply.send(Err(InstallError::Installed));
        }
        self.pool.join();
        // SAFETY: every lane batch retired, or the device is lost (`VK_ERROR_DEVICE_LOST` only: after any other
        // failure the loop keeps polling until the batches submitted earlier retired). The loop exits only then.
        unsafe { self.gpu.destroy() };
    }

    fn add(&mut self, mut j: Job) {
        #[cfg(feature = "fault-injection")]
        if let Some((mask, value, after)) = *self.sh.delay.lock().unwrap_or_else(PoisonError::into_inner) {
            if j.req.tag & mask == value {
                j.st = St::Held(after);
                self.sh.stats().r.delayed += 1;
            }
        }
        j.t = Instant::now();
        let id = self.next;
        // Every posted job takes an id, so the cancel cut (`first + posted`) stays exact.
        self.next += 1;
        if self.lost {
            j.finish(Err(StorageError::DeviceLost));
            return;
        }
        self.jobs.insert(id, j);
    }

    /// Device loss (spec 21 S8, T1): published first, which ends what the queues hold unsubmitted; then every live
    /// request here fails `DeviceLost`, whatever its state. A read or decode in flight still owns its buffer, so it
    /// ends when its completion or worker returns.
    fn lose(&mut self) {
        self.lost = true;
        self.sh.lose();
        let ids: Vec<u64> = self.jobs.keys().copied().collect();
        for id in ids {
            let Some(j) = self.jobs.get_mut(&id) else { continue };
            match j.st {
                St::Reading => {
                    j.cancel.get_or_insert(StorageError::DeviceLost);
                    self.io.cancel(id);
                }
                St::Decoding => {
                    j.cancel.get_or_insert(StorageError::DeviceLost);
                }
                _ => self.end(id, Err(StorageError::DeviceLost)),
            }
        }
    }

    /// A held request became releasable after this turn's [`Engine::start`] (its count ran out, or nothing else is
    /// live): nothing would wake the dispatcher for it.
    fn releasable(&self) -> bool {
        let held = |j: &Job| matches!(j.st, St::Held(_));
        self.jobs.values().any(|j| j.st == St::Held(0)) || (!self.jobs.is_empty() && self.jobs.values().all(held))
    }

    /// Terminal transition of job `id`.
    fn end(&mut self, id: u64, res: Result<RetireAt, StorageError>) {
        let Some(j) = self.jobs.remove(&id) else { return };
        if let St::Gpu(..) = j.st {
            sample(&mut self.sh.stats().gpu, j.t);
        }
        for o in self.jobs.values_mut() {
            if let St::Held(n) = &mut o.st {
                *n = n.saturating_sub(1);
            }
        }
        j.finish(res);
    }

    fn cancel(&mut self, hit: impl Fn(u64, &Job) -> bool) {
        let ids: Vec<u64> = self.jobs.iter().filter(|&(&id, j)| hit(id, j)).map(|(&id, _)| id).collect();
        for id in ids {
            let Some(j) = self.jobs.get_mut(&id) else { continue };
            match j.st {
                St::New | St::Held(_) | St::Ready => self.end(id, Err(StorageError::Cancelled)),
                St::Reading => {
                    j.cancel.get_or_insert(StorageError::Cancelled);
                    self.io.cancel(id);
                }
                St::Decoding => {
                    j.cancel.get_or_insert(StorageError::Cancelled);
                }
                St::Recorded(..) | St::Gpu(..) => {}
            }
        }
    }

    fn set_table(&mut self, slot: u32, log: u32, entries: &[u32]) -> Result<u64, InstallError> {
        let busy = self.jobs.values().any(|j| matches!(j.st, St::Recorded(..) | St::Gpu(..)) && j.frame.as_ref().is_some_and(|f| f.slot == slot));
        if busy {
            return Err(InstallError::Table("slot in use by a decode in flight"));
        }
        let hook = self.gpu.hook.as_mut().ok_or(InstallError::Table("no entropy hook on this device"))?;
        // SAFETY: no recorded or submitted decode reads the slot (checked above).
        unsafe { hook.set_table(slot, log, entries) }.map_err(|_| InstallError::Table("bad slot, log or length"))
    }

    /// Sends job `id` to the codec pool, or marks it ready.
    fn codec(&mut self, id: u64) {
        let Some(j) = self.jobs.get_mut(&id) else { return };
        if j.req.codec == Codec::Stored {
            let out = j.req.out_len() as usize;
            if !j.direct && j.data.len() != out {
                return self.end(id, Err(StorageError::SizeMismatch));
            }
            j.st = St::Ready;
            return;
        }
        j.st = St::Decoding;
        let data = std::mem::take(&mut j.data);
        if !self.pool.run(id, j.req.codec, data, j.req.size) {
            self.end(id, Err(StorageError::Unsupported));
        }
    }

    fn decoded(&mut self, id: u64, r: Result<Decoded, StorageError>) {
        let Some(j) = self.jobs.get_mut(&id) else { return };
        if let Some(e) = j.cancel {
            return self.end(id, Err(e));
        }
        match r {
            Ok(d) => {
                if matches!(j.req.codec, Codec::Zlib) {
                    self.sh.stats().r.bytes_inflated += d.bytes.len() as u64;
                }
                (j.data, j.frame, j.st) = (d.bytes, d.frame, St::Ready);
            }
            Err(e) => self.end(id, Err(e)),
        }
    }

    fn read_done(&mut self, d: Done) {
        let Some(j) = self.jobs.get_mut(&d.key) else { return };
        let len = j.req.src.len();
        self.reads -= 1;
        self.read_bytes -= u64::from(len);
        sample(&mut self.sh.stats().io, j.t);
        if let Some(e) = j.cancel {
            return self.end(d.key, Err(e));
        }
        match d.result {
            Ok(n) if n == len => {
                self.sh.stats().r.bytes_read += u64::from(n);
                self.codec(d.key);
            }
            Ok(_) | Err(ERROR_HANDLE_EOF) => self.end(d.key, Err(StorageError::Truncated)),
            Err(code) => self.end(d.key, Err(StorageError::Io(code))),
        }
    }

    /// Starts new requests: releases held ones, issues reads, copies memory sources.
    fn start(&mut self) {
        let others = |jobs: &BTreeMap<u64, Job>| jobs.values().filter(|j| !matches!(j.st, St::Held(_))).count();
        let ids: Vec<u64> = self.jobs.iter().filter(|(_, j)| matches!(j.st, St::New | St::Held(_))).map(|(&id, _)| id).collect();
        for id in ids {
            if self.sh.lost() {
                return self.lose();
            }
            let free = others(&self.jobs) == 0;
            let Some(j) = self.jobs.get_mut(&id) else { continue };
            match j.st {
                St::Held(n) if n > 0 && !free => continue,
                St::Held(_) => j.st = St::New,
                _ => {}
            }
            let out = j.req.out_len();
            let direct = match j.req.dst {
                Dst::Memory { ptr, len } if j.req.codec == Codec::Stored && len == j.req.src.len() && len == out => Some(ptr as *mut u8),
                _ => None,
            };
            match &j.req.src {
                Src::Memory { ptr, len } => {
                    // SAFETY: guest contract: the source stays readable until the request completes.
                    let src = unsafe { std::slice::from_raw_parts(*ptr as *const u8, *len as usize) };
                    match direct {
                        // SAFETY: guest contract: the destination is writable and not read before completion.
                        Some(d) => unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), d, src.len()) },
                        None => j.data = src.to_vec(),
                    }
                    j.direct = direct.is_some();
                    self.codec(id);
                }
                Src::File { file, offset, len } => {
                    if self.reads >= MAX_READS || (self.reads > 0 && self.read_bytes + u64::from(*len) > MAX_READ_BYTES) {
                        return; // FIFO: later requests wait too
                    }
                    let Some(handle) = file.handle() else {
                        self.end(id, Err(StorageError::Io(crate::abi::ERROR_INVALID_HANDLE)));
                        continue;
                    };
                    let file = file.clone();
                    let (offset, len) = (*offset, *len);
                    let buf = match direct {
                        Some(d) => d,
                        None => {
                            j.data = vec![0; len as usize];
                            j.data.as_mut_ptr()
                        }
                    };
                    j.direct = direct.is_some();
                    j.st = St::Reading;
                    j.t = Instant::now();
                    let mut now = Vec::new();
                    // SAFETY: an open overlapped handle (the mount contract, kept open by the file core the job holds);
                    // `buf` is the job's own buffer (never moved while reading) or the guest destination.
                    match unsafe { self.io.start(Read { key: id, file: handle, port: &file.port, offset, buf, len }, &mut now) } {
                        Ok(()) => {
                            self.reads += 1;
                            self.read_bytes += u64::from(len);
                            self.done.extend(now);
                        }
                        Err(None) => {
                            j.st = St::New;
                            return;
                        }
                        Err(Some(code)) => self.end(id, Err(StorageError::Io(code))),
                    }
                }
            }
        }
    }

    /// Writes CPU destinations and records GPU ones, then submits the lane batches.
    fn stage(&mut self) {
        let ids: Vec<u64> = self.jobs.iter().filter(|(_, j)| j.st == St::Ready).map(|(&id, _)| id).collect();
        // Any attempt may have reserved spans or begun a batch: flush closes them even when nothing was recorded.
        let mut recorded = false;
        for id in ids {
            if self.sh.lost() {
                return self.lose();
            }
            let Some(j) = self.jobs.get_mut(&id) else { continue };
            let res = match j.req.dst {
                Dst::Memory { ptr, len } => {
                    if !j.direct {
                        if j.data.len() != len as usize {
                            self.end(id, Err(StorageError::SizeMismatch));
                            continue;
                        }
                        // SAFETY: guest contract: writable destination of `len` bytes.
                        unsafe { std::ptr::copy_nonoverlapping(j.data.as_ptr(), ptr as *mut u8, j.data.len()) };
                    }
                    self.end(id, Ok(RetireAt::NOW));
                    continue;
                }
                Dst::Buffer { res, .. } | Dst::Region { res, .. } | Dst::Multi { res, .. } => res,
            };
            let place = match self.sh.sink.place(res) {
                Ok(p) => p,
                Err(e) => {
                    self.end(id, Err(e.into()));
                    continue;
                }
            };
            if let Place::Host { ptr, bytes } = place {
                let r = match j.req.dst {
                    Dst::Buffer { offset, len, .. } if j.frame.is_none() && j.req.tile.is_none() => {
                        if len as usize != j.data.len() || offset.checked_add(u64::from(len)).is_none_or(|e| e > bytes) {
                            Err(StorageError::SizeMismatch)
                        } else {
                            // SAFETY: the sink's mapping of `bytes` bytes; the range is inside it (checked).
                            unsafe { std::ptr::copy_nonoverlapping(j.data.as_ptr(), ptr.add(offset as usize), j.data.len()) };
                            Ok(RetireAt::NOW)
                        }
                    }
                    _ => Err(StorageError::Unsupported),
                };
                self.end(id, r);
                continue;
            }
            if let Some(f) = &j.frame {
                if self.gpu.hook.as_ref().and_then(|h| h.table(f.slot)).is_none_or(|t| t.log != f.log) {
                    self.end(id, Err(StorageError::NoTables));
                    continue;
                }
            }
            recorded = true;
            match self.gpu.stage(&j.data, &j.req, j.frame.as_ref(), place) {
                Ok(s) => {
                    j.st = St::Recorded(s.lane, s.status);
                    j.data = Vec::new();
                }
                Err(StageErr::Full) => {
                    if !j.stalled {
                        j.stalled = true;
                        self.sh.stats().r.backpressure_stalls += 1;
                    }
                    break; // FIFO: later requests wait behind it
                }
                Err(StageErr::Fail(e)) => self.end(id, Err(e)),
            }
        }
        if !recorded {
            return;
        }
        let points = self.gpu.flush();
        {
            let mut s = self.sh.stats();
            (s.r.bytes_staged, s.r.ring_wraps, s.r.ring_full, s.r.submits) = (self.gpu.bytes_staged, self.gpu.ring_wraps, self.gpu.ring_full(), self.gpu.submits);
        }
        // A submit that met device loss: published before any request of the batches ends, so the status entries and
        // fence signals behind them report the loss, never a refusal followed by a normal fence value.
        if self.sh.sink.lost() || points.iter().any(|p| matches!(p, Some(Err(biscuit_gpu::SinkError::DeviceLost)))) {
            return self.lose();
        }
        let ids: Vec<u64> = self.jobs.iter().filter(|(_, j)| matches!(j.st, St::Recorded(..))).map(|(&id, _)| id).collect();
        for id in ids {
            let Some(j) = self.jobs.get_mut(&id) else { continue };
            let St::Recorded(lane, status) = j.st else { continue };
            match points[lane] {
                Some(Ok(p)) => {
                    j.st = St::Gpu(RetireAt::NOW.after(p), status);
                    j.t = Instant::now();
                }
                Some(Err(e)) => self.end(id, Err(e.into())),
                None => self.end(id, Err(StorageError::Sink("lane batch missing"))),
            }
        }
    }

    /// Polls lane points: completes or fails GPU requests and recycles their spans.
    fn poll(&mut self) {
        if self.lost {
            return;
        }
        let done = self.sh.sink.completed();
        if self.sh.sink.lost() {
            return self.lose();
        }
        let ids: Vec<(u64, RetireAt, Words)> =
            self.jobs.iter().filter_map(|(&id, j)| if let St::Gpu(at, st) = j.st { at.is_retired(&done).then_some((id, at, st)) } else { None }).collect();
        for (id, at, status) in ids {
            if status.is_some_and(|s| !self.gpu.status_ok(s)) {
                self.end(id, Err(StorageError::Corrupt(Corrupt::Entropy)));
                continue;
            }
            if let Some(f) = self.jobs.get(&id).and_then(|j| j.frame.as_ref().map(|f| (f.clone(), j.req.tile.is_some(), matches!(j.req.dst, Dst::Buffer { .. })))) {
                let (f, tiled, buffer) = f;
                let table = self.gpu.hook.as_ref().and_then(|h| h.table(f.slot));
                let mut s = self.sh.stats();
                s.r.entropy_modes[if tiled { 2 } else if buffer { 0 } else { 1 }] += 1;
                if let Some(t) = table {
                    let u = s.r.tables[f.slot as usize].get_or_insert(TableUse { id: t.id, log: t.log, ..TableUse::default() });
                    (u.id, u.log) = (t.id, t.log);
                    u.requests += 1;
                    u.chunks += f.chunks.len() as u64;
                    u.bytes += f.chunks.iter().map(|c| u64::from(c.out_len)).sum::<u64>();
                }
            }
            self.end(id, Ok(at));
        }
        self.gpu.poll(&done);
    }

    /// Applies a pending `SetStagingBufferSize` once nothing is live.
    fn resize(&mut self) {
        let want = self.sh.staging.load(Ordering::Acquire);
        if want == 0 || !self.jobs.is_empty() || self.lost {
            return;
        }
        if self.gpu.resize(want).is_ok() {
            self.sh.staging.store(0, Ordering::Release);
            self.sh.stats().r.staging_bytes = self.gpu.staging_size();
        }
    }
}
