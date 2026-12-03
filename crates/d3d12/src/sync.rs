//! `ID3D12Fence` over queue timeline points and the per-device event watcher (spec 19 D6).
//!
//! `Signal(fence, v)` binds `v` to the queue's latest submitted `Point`; `GetCompletedValue` polls those points (a
//! timeline query, never a wait). A completed point is kept (per queue, highest value) rather than forgotten: a host
//! observing a timeline value orders nothing on another queue, so a queue `Wait` on a completed value still enqueues a
//! GPU wait on those points, which makes the producer's writes visible to the consumer queue [A] Vulkan 1.4 (semaphore
//! signal and wait memory dependencies). The wait is already satisfied, so it never stalls. `SetEventOnCompletion` registers with one watcher thread per device, which sets the
//! guest's event (a Win32 event handle from the kernel shims) once the value completed; a null event blocks the caller
//! until then, as on PC [A]. The watcher sleeps in one wait-any `vkWaitSemaphores` [A] on the pending points plus a
//! timeline semaphore of its own that registration, loss and stop signal from the host (`vkSignalSemaphore`), so an
//! event is set as soon as its point completes rather than at the next OS timer tick (spec 24 B4).
//!
//! Device loss (spec 21 T1) is one latch per runtime, [`Watch::lose`], set by whoever sees `VK_ERROR_DEVICE_LOST`
//! first: every fence then reports `u64::MAX` at its next poll, whether or not it has a point pending, and the watcher
//! is woken. A storage signal whose own lane point was refused on a live device still publishes its value
//! ([`FenceCore::publish`]), bound to the retire points of the requests ahead of it.

use crate::com::{Com, E_FAIL, E_INVALIDARG, Guid, Hresult, IID_FENCE, IID_PAGEABLE, Interface, S_OK, child_iids};
use crate::rt::{Runtime, lock};
use ash::vk;
use biscuit_gpu::SinkError;
use biscuit_mem::timeline::{MAX_QUEUES, Point, QueueId, RetireAt};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::Duration;
use windows_sys::Win32::System::Threading::SetEvent;

/// Watcher poll period while any event is registered (bounds a loss or a bound-later value whose wake nobody rings),
/// and without its own semaphore.
const POLL: Duration = Duration::from_millis(1);
/// Longest single semaphore wait of a blocking `SetEventOnCompletion`, and of the idle watcher.
const BLOCK_NS: u64 = 100_000_000;

#[derive(Default)]
struct FenceState {
    done: u64,
    /// Every completed signal point (per queue, highest value): what a GPU wait on `done` must name.
    seen: RetireAt,
    /// `(fence value, timeline point, raw timeline semaphore)`, in signal order.
    points: Vec<(u64, Point, u64)>,
    /// Values bound to several points at once ([`FenceCore::publish`] after a refusal).
    sets: Vec<Set>,
}

/// A fence value that completes once every point of `after` did.
struct Set {
    value: u64,
    after: RetireAt,
    /// The points of `after` not yet seen complete.
    left: RetireAt,
    /// Raw timeline semaphore per queue.
    sems: [u64; MAX_QUEUES],
}

impl Set {
    /// Its pending points with their semaphores.
    fn pending(&self) -> impl Iterator<Item = (Point, u64)> + '_ {
        let queues = (0..MAX_QUEUES as u8).filter_map(QueueId::new);
        queues.map(|q| (Point { queue: q, value: self.left.value(q) }, self.sems[q.index()])).filter(|(p, _)| p.value != 0)
    }
}

/// Where a fence value stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// Completed, by the signal points in this set (empty for an initial value or a signal with nothing submitted).
    Done(RetireAt),
    /// Reached once every point of this set completed (what a GPU wait names); one of them is still pending, given
    /// with its raw timeline semaphore for a CPU wait.
    At(RetireAt, Point, u64),
    /// No signal reaches it yet.
    Unsignalled,
}

/// A fence's values, shared with the watcher.
#[derive(Default)]
pub struct FenceCore {
    state: Mutex<FenceState>,
}

/// Whether `p` completed; `None` once the device is lost.
fn reached(d: &ash::Device, p: Point, sem: u64) -> Option<bool> {
    use ash::vk::Handle;
    // SAFETY: a timeline semaphore of a live guest queue (destroyed only at uninstall, after the watcher stopped).
    match unsafe { d.get_semaphore_counter_value(vk::Semaphore::from_raw(sem)) } {
        Ok(v) => Some(v >= p.value),
        Err(vk::Result::ERROR_DEVICE_LOST) => None,
        Err(_) => Some(false),
    }
}

impl FenceState {
    /// Folds the points that completed. `reached` says whether a point did, `None` once the device is lost. A loss
    /// latched on `w` by anyone completes the fence even when it has no point to ask about; a loss first seen here
    /// is latched for everyone else.
    fn poll(&mut self, w: &Watch, mut reached: impl FnMut(Point, u64) -> Option<bool>) {
        if w.lost() {
            return self.lose();
        }
        let (mut done, mut seen, mut lost) = (self.done, self.seen, false);
        self.points.retain(|&(v, p, sem)| {
            let Some(hit) = reached(p, sem) else {
                lost = true;
                return false;
            };
            if hit {
                done = done.max(v);
                seen = seen.after(p);
            }
            !hit
        });
        self.sets.retain_mut(|set| {
            let mut left = RetireAt::NOW;
            for (p, sem) in set.pending() {
                match reached(p, sem) {
                    Some(true) => {}
                    Some(false) => left = left.after(p),
                    None => lost = true,
                }
            }
            set.left = left;
            if left == RetireAt::NOW {
                done = done.max(set.value);
                seen = seen.merge(set.after);
            }
            left != RetireAt::NOW
        });
        self.done = done;
        self.seen = seen;
        if lost {
            w.lose();
            self.lose();
        }
    }

    /// Device removed: every value counts as completed, so every wait and event finishes ([A] PC: a removed
    /// device's fences report `UINT64_MAX`).
    fn lose(&mut self) {
        self.done = u64::MAX;
        self.points.clear();
        self.sets.clear();
    }
}

impl FenceCore {
    /// The highest signalled value whose point completed.
    pub fn completed(&self, w: &Watch, d: &ash::Device) -> u64 {
        self.completed_by(w, |p, sem| reached(d, p, sem))
    }

    fn completed_by(&self, w: &Watch, reached: impl FnMut(Point, u64) -> Option<bool>) -> u64 {
        let mut s = lock(&self.state);
        s.poll(w, reached);
        s.done
    }

    /// Device removed (see [`FenceState::lose`]).
    pub fn lose(&self) {
        lock(&self.state).lose();
    }

    /// Publishes a storage signal (spec 21 T1; [A] DirectStorage `EnqueueSignal`: the fence is signalled once the
    /// requests enqueued before it completed, and [A] D3D12: only a removed device's fence reports `UINT64_MAX`).
    /// `point` is the lane point that orders `v` behind the predecessors `after`, or why it could not be submitted;
    /// `sem` gives a queue's raw timeline semaphore. Loss latches and completes the fence as lost. Any other failure
    /// is a refusal on a live device, where the predecessors still retire: `v` is published all the same, bound to
    /// their points, so no wait on it hangs and a queue `Wait` on it still orders behind them. The recorder runs
    /// before publishing the fallback, with no fence lock held.
    pub fn publish(&self, w: &Watch, v: u64, after: RetireAt, point: Result<Point, SinkError>, sem: impl Fn(QueueId) -> u64, report: impl FnOnce(SinkError)) {
        if let Err(e) = point {
            report(e);
        }
        match point {
            Ok(p) => self.signal(v, p, sem(p.queue)),
            Err(SinkError::DeviceLost) => {
                w.lose();
                self.lose();
            }
            Err(_) => self.signal_after(v, after, sem),
        }
    }

    /// Binds `v` to every point of `after`: complete once all of them are (now, when there is none).
    fn signal_after(&self, v: u64, after: RetireAt, sem: impl Fn(QueueId) -> u64) {
        let mut sems = [0; MAX_QUEUES];
        let mut left = RetireAt::NOW;
        for q in (0..MAX_QUEUES as u8).filter_map(QueueId::new) {
            sems[q.index()] = sem(q);
            // A queue with no timeline has nothing pending.
            if sems[q.index()] != 0 {
                left = left.after(Point { queue: q, value: after.value(q) });
            }
        }
        let mut s = lock(&self.state);
        if left == RetireAt::NOW {
            s.done = s.done.max(v);
        } else {
            s.sets.push(Set { value: v, after: left, left, sems });
        }
    }

    /// Publishes after storage drained the queue, retaining the already retired points for later GPU waits.
    pub fn signal_retired(&self, v: u64, after: RetireAt) {
        let mut s = lock(&self.state);
        s.seen = s.seen.merge(after);
        s.done = s.done.max(v);
    }

    /// Binds `v` to `p` (value 0: nothing submitted, so `v` is complete now).
    pub fn signal(&self, v: u64, p: Point, sem: u64) {
        let mut s = lock(&self.state);
        if p.value == 0 {
            s.done = s.done.max(v);
        } else {
            s.points.push((v, p, sem));
        }
    }

    /// Where value `v` stands.
    pub fn point_for(&self, w: &Watch, d: &ash::Device, v: u64) -> Reach {
        self.point_by(w, v, |p, sem| reached(d, p, sem))
    }

    fn point_by(&self, w: &Watch, v: u64, reached: impl FnMut(Point, u64) -> Option<bool>) -> Reach {
        let mut s = lock(&self.state);
        s.poll(w, reached);
        if s.done >= v {
            return Reach::Done(s.seen);
        }
        if let Some(&(_, p, sem)) = s.points.iter().find(|x| x.0 >= v) {
            return Reach::At(RetireAt::NOW.after(p), p, sem);
        }
        let set = s.sets.iter().find(|x| x.value >= v);
        set.and_then(|x| x.pending().next().map(|(p, sem)| Reach::At(x.after, p, sem))).unwrap_or(Reach::Unsignalled)
    }
}

/// `ID3D12Fence`.
pub struct Fence {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// Values.
    pub core: Arc<FenceCore>,
}

impl Interface for Fence {
    const NAME: &'static str = "ID3D12Fence";
    const TRAP: usize = 5;
    const IIDS: &'static [Guid] = child_iids!(IID_PAGEABLE, IID_FENCE);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        crate::com::build::<Self, 5>(&V, 11, &[(8, completed_value as *const () as usize), (9, set_event as *const () as usize)])
    }
}

/// `CreateFence` body.
pub fn create_fence(rt: &Arc<Runtime>, initial: u64) -> *mut c_void {
    let core = Arc::new(FenceCore::default());
    lock(&core.state).done = initial;
    Com::create(Fence { rt: rt.clone(), core })
}

unsafe extern "system" fn completed_value(this: *mut c_void) -> u64 {
    // SAFETY: COM contract.
    let Some(f) = (unsafe { Com::<Fence>::from(this) }) else { return 0 };
    f.body.core.completed(&f.body.rt.watch, &f.body.rt.dev.device)
}

unsafe extern "system" fn set_event(this: *mut c_void, v: u64, event: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(f) = (unsafe { Com::<Fence>::from(this) }) else { return E_INVALIDARG };
    let (core, w, d) = (&f.body.core, &f.body.rt.watch, &f.body.rt.dev.device);
    if !event.is_null() {
        if core.completed(w, d) >= v {
            // SAFETY: a guest event handle (Win32 event from the kernel shims).
            unsafe { SetEvent(event) };
        } else {
            f.body.rt.watch.add(core.clone(), v, event as usize);
        }
        return S_OK;
    }
    loop {
        match core.point_for(w, d, v) {
            Reach::Done(_) => return S_OK,
            Reach::At(_, p, sem) => {
                use ash::vk::Handle;
                let (sems, values) = ([vk::Semaphore::from_raw(sem)], [p.value]);
                // SAFETY: a live timeline semaphore; bounded wait on the guest's own thread (PC blocking contract).
                match unsafe { d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values), BLOCK_NS) } {
                    Ok(()) | Err(vk::Result::TIMEOUT) => {}
                    // Removed device: latched, so this fence completes (next turn returns S_OK) and so does every
                    // other one, with its event waiters.
                    Err(vk::Result::ERROR_DEVICE_LOST) => w.lose(),
                    // Out of memory: the point may never be observed, so fail instead of spinning.
                    Err(_) => return E_FAIL,
                }
            }
            Reach::Unsignalled => std::thread::sleep(POLL),
        }
    }
}

type Waiters = (bool, Vec<(Arc<FenceCore>, u64, usize)>);
type Wake = dyn Fn() + Send + Sync;
/// The watcher's own timeline semaphore and the last value the host signalled on it.
type Bell = Option<(ash::Device, vk::Semaphore, u64)>;

/// The per-device event watcher, and the device-loss latch every fence reads (spec 21 T1).
#[derive(Default)]
pub struct Watch {
    /// `VK_ERROR_DEVICE_LOST` was observed on this device; never cleared.
    lost: AtomicBool,
    storage: Mutex<Vec<Weak<Wake>>>,
    list: Mutex<Waiters>,
    cv: Condvar,
    /// Taken after `list` when both are held, never before it.
    bell: Mutex<Bell>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Watch {
    /// Starts the watcher thread over `device` (a clone of the runtime's device handle). Without its own semaphore
    /// (creation failed) the watcher polls every [`POLL`] while events are pending.
    pub fn start(self: &Arc<Self>, device: ash::Device) {
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        // SAFETY: a valid create info on a live device; destroyed by `stop` after the watcher joined.
        if let Ok(sem) = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None) } {
            *lock(&self.bell) = Some((device.clone(), sem, 0));
        }
        let w = self.clone();
        let h = std::thread::Builder::new().name("biscuit-d3d12-fences".into()).spawn(move || w.run(&device));
        *lock(&self.thread) = h.ok();
    }

    /// The device was lost.
    pub fn lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    /// Subscribes storage to the latch. The caller retains `wake`; a late subscriber is notified immediately.
    pub(crate) fn on_loss(&self, wake: Arc<Wake>) {
        let mut storage = lock(&self.storage);
        if self.lost() {
            drop(storage);
            wake();
        } else {
            storage.retain(|w| w.strong_count() > 0);
            storage.push(Arc::downgrade(&wake));
        }
    }

    /// Preserves the result of an owner operation and latches exact device loss before returning it.
    pub(crate) fn observe<T>(&self, result: biscuit_gpu::Result<T>) -> biscuit_gpu::Result<T> {
        if matches!(result, Err(biscuit_gpu::Error::Vk(vk::Result::ERROR_DEVICE_LOST))) {
            self.lose();
        }
        result
    }

    /// Latches device loss and wakes storage and the fence watcher. A fence poll may call this with the list lock
    /// held, so notification does not acquire that lock and storage callbacks only wake their dispatcher.
    pub fn lose(&self) {
        if !self.lost.swap(true, Ordering::AcqRel) {
            self.cv.notify_all();
            self.ring();
            let storage = std::mem::take(&mut *lock(&self.storage));
            for wake in storage.into_iter().filter_map(|w| w.upgrade()) {
                wake();
            }
        }
    }

    fn add(&self, core: Arc<FenceCore>, v: u64, event: usize) {
        lock(&self.list).1.push((core, v, event));
        self.cv.notify_one();
        self.ring();
    }

    /// Wakes the watcher from its semaphore wait: one host signal of the next value. Values rise under the lock, as
    /// `vkSignalSemaphore` requires [A]; the watcher waits for one above the value it read with the list locked, so a
    /// registration or a stop made after that read always ends the wait.
    fn ring(&self) {
        let rung = lock(&self.bell).as_mut().map(|(d, sem, value)| {
            *value += 1;
            // SAFETY: a live timeline semaphore of this device with no pending GPU signal; the value rises. On a lost
            // device this may fail: a watcher with events registered waits at most `POLL`, so loss still wakes them.
            unsafe { d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(*sem).value(*value)) }
        });
        // Latched with the bell released: `lose` rings again (a no-op once latched).
        if rung == Some(Err(vk::Result::ERROR_DEVICE_LOST)) {
            self.lose();
        }
    }

    fn run(&self, d: &ash::Device) {
        // The watcher's semaphore first, then one entry per pending timeline (its lowest pending value).
        let mut sems = [vk::Semaphore::null(); MAX_QUEUES + 1];
        let mut values = [0u64; MAX_QUEUES + 1];
        let mut g = lock(&self.list);
        loop {
            if g.0 {
                break;
            }
            let bell = lock(&self.bell).as_ref().map(|b| (b.1, b.2));
            let mut n = 0;
            if let Some((sem, value)) = bell {
                (sems[0], values[0], n) = (sem, value + 1, 1);
            }
            let first = n;
            g.1.retain(|(core, v, event)| match core.point_for(self, d, *v) {
                Reach::Done(_) => {
                    // SAFETY: a guest event handle registered by `SetEventOnCompletion`.
                    unsafe { SetEvent(*event as *mut c_void) };
                    false
                }
                Reach::At(_, p, sem) => {
                    use ash::vk::Handle;
                    let sem = vk::Semaphore::from_raw(sem);
                    match sems[first..n].iter().position(|&s| s == sem) {
                        Some(i) => values[first + i] = values[first + i].min(p.value),
                        None if n < sems.len() => (sems[n], values[n], n) = (sem, p.value, n + 1),
                        None => {}
                    }
                    true
                }
                Reach::Unsignalled => true,
            });
            if bell.is_none() {
                g = if g.1.is_empty() {
                    self.cv.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner)
                } else {
                    self.cv.wait_timeout(g, POLL).map_or_else(|e| e.into_inner().0, |r| r.0)
                };
                continue;
            }
            // Registered events are re-polled every `POLL` (V3): a value bound by a later `Signal`, or a loss whose
            // bell signal failed, wakes nobody; a GPU signal of a pending point still ends the wait at once.
            let timeout = if g.1.is_empty() { BLOCK_NS } else { POLL.as_nanos() as u64 };
            drop(g);
            let info = vk::SemaphoreWaitInfo::default().flags(vk::SemaphoreWaitFlags::ANY).semaphores(&sems[..n]).values(&values[..n]);
            // SAFETY: live timeline semaphores (the guest queues' are destroyed only after the watcher stopped).
            if unsafe { d.wait_semaphores(&info, timeout) } == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.lose();
            }
            g = lock(&self.list);
        }
    }

    /// Stops and joins the watcher (uninstall, before the device goes), then destroys its semaphore.
    pub fn stop(&self) {
        lock(&self.list).0 = true;
        self.cv.notify_one();
        self.ring();
        if let Some(h) = lock(&self.thread).take() {
            let _ = h.join();
        }
        if let Some((d, sem, _)) = lock(&self.bell).take() {
            // SAFETY: the watcher joined and nothing else waits on it; signals are host operations, all returned.
            unsafe { d.destroy_semaphore(sem, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(queue: u8, value: u64) -> Point {
        Point { queue: QueueId::new(queue).unwrap_or(QueueId::MAIN), value }
    }

    /// The poll of a device whose timelines stand at `tl` (queue `q`'s semaphore handle is `q + 1`).
    fn at(tl: [u64; MAX_QUEUES]) -> impl FnMut(Point, u64) -> Option<bool> {
        move |p, sem| {
            assert_eq!(sem, p.queue.index() as u64 + 1, "polled with the semaphore of its own queue");
            Some(tl[p.queue.index()] >= p.value)
        }
    }

    /// A storage signal whose lane point was refused with `VK_ERROR_OUT_OF_HOST_MEMORY` (spec 21 T1): the error is
    /// the caller's, the fence still reaches the requested value once the requests ahead of it retired, a queue
    /// `Wait` on it names their points before and after, and only device loss takes a fence to `u64::MAX`.
    #[test]
    fn a_refused_signal_publishes_its_value_behind_its_predecessors() {
        let (core, w) = (FenceCore::default(), Watch::default());
        let after = RetireAt::NOW.after(point(6, 3)).after(point(5, 7));
        let oom = SinkError::vk(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        let sem = |q: QueueId| q.index() as u64 + 1;
        let mut tl = [0; MAX_QUEUES];
        core.publish(&w, 9, after, Err(oom), sem, |e| assert_eq!(e, oom));
        assert_eq!(core.completed_by(&w, at(tl)), 0, "not ahead of its predecessors, and not as a lost fence");
        assert!(matches!(core.point_by(&w, 9, at(tl)), Reach::At(set, ..) if set == after), "a GPU wait names every predecessor");
        tl[6] = 3;
        assert_eq!(core.completed_by(&w, at(tl)), 0, "lane T retired, lane C has not");
        tl[5] = 7;
        assert_eq!(core.completed_by(&w, at(tl)), 9, "the requested value, once the predecessors retired");
        assert_eq!(core.point_by(&w, 9, at(tl)), Reach::Done(after), "the retired points stay for a later GPU wait");
        assert!(!w.lost(), "a refusal is not device loss");
        // Already retired predecessors (nothing left to wait for): complete at the first poll.
        core.publish(&w, 10, after, Err(SinkError::Refused("broken")), sem, |e| {
            assert_eq!(e, SinkError::Refused("broken"));
            assert_eq!(core.completed_by(&w, at(tl)), 9, "the new value stays hidden until its error is recorded");
        });
        assert_eq!(core.completed_by(&w, at(tl)), 10);
        core.publish(&w, 11, after, Err(SinkError::DeviceLost), sem, |e| assert_eq!(e, SinkError::DeviceLost));
        assert!(w.lost(), "loss is latched for the runtime");
        assert_eq!(core.completed_by(&w, at(tl)), u64::MAX);
    }

    /// Device loss met by one fence's poll is latched for the runtime: a fence with no point pending, which has
    /// nothing to ask the device about, completes as lost too, so a wait on a value nothing signalled yet ends.
    #[test]
    fn a_latched_loss_reaches_a_fence_with_no_pending_point() {
        let (idle, busy, w) = (FenceCore::default(), FenceCore::default(), Watch::default());
        assert_eq!(idle.point_by(&w, 1, at([0; MAX_QUEUES])), Reach::Unsignalled);
        busy.signal(1, point(0, 1), 1);
        assert_eq!(busy.completed_by(&w, |_, _| None), u64::MAX, "its point reports the loss");
        assert!(w.lost(), "the first observer latches it");
        assert_eq!(idle.completed_by(&w, at([0; MAX_QUEUES])), u64::MAX, "no point to ask, lost all the same");
        assert_eq!(idle.point_by(&w, 1, at([0; MAX_QUEUES])), Reach::Done(RetireAt::NOW));
    }

    #[test]
    fn a_shutdown_signal_publishes_retired_points_without_polling() {
        let (core, w) = (FenceCore::default(), Watch::default());
        let after = RetireAt::NOW.after(point(6, 3)).after(point(5, 7));
        core.signal_retired(8, after);
        assert_eq!(core.completed_by(&w, |_, _| unreachable!()), 8);
        assert_eq!(core.point_by(&w, 8, |_, _| unreachable!()), Reach::Done(after));
    }

    #[test]
    fn owner_loss_wakes_storage_once_including_late_registration() {
        use std::sync::atomic::AtomicUsize;
        let w = Watch::default();
        let calls = Arc::new(AtomicUsize::default());
        let wake = Arc::new({
            let calls = calls.clone();
            move || { calls.fetch_add(1, Ordering::Relaxed); }
        });
        w.on_loss(wake.clone());
        let observe = |e| w.observe::<()>(Err(biscuit_gpu::Error::Vk(e)));
        assert!(observe(vk::Result::ERROR_OUT_OF_HOST_MEMORY).is_err());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert!(matches!(observe(vk::Result::ERROR_DEVICE_LOST), Err(biscuit_gpu::Error::Vk(vk::Result::ERROR_DEVICE_LOST))));
        w.lose();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        w.on_loss(wake);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}
