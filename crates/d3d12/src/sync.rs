//! `ID3D12Fence` over queue timeline points and the per-device event watcher (spec 19 D6).
//!
//! `Signal(fence, v)` binds `v` to the queue's latest submitted `Point`; `GetCompletedValue` polls those points (a
//! timeline query, never a wait). A completed point is kept (per queue, highest value) rather than forgotten: a host
//! observing a timeline value orders nothing on another queue, so a queue `Wait` on a completed value still enqueues a
//! GPU wait on those points, which makes the producer's writes visible to the consumer queue [A] Vulkan 1.4 (semaphore
//! signal and wait memory dependencies). The wait is already satisfied, so it never stalls. `SetEventOnCompletion` registers with one watcher thread per device, which sets the
//! guest's event (a Win32 event handle from the kernel shims) once the value completed; a null event blocks the caller
//! until then, as on PC [A].

use crate::com::{Com, E_FAIL, E_INVALIDARG, Guid, Hresult, IID_FENCE, IID_PAGEABLE, Interface, S_OK, child_iids};
use crate::rt::{Runtime, lock};
use ash::vk;
use biscuit_mem::timeline::{Point, RetireAt};
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Duration;
use windows_sys::Win32::System::Threading::SetEvent;

/// Watcher poll period while events are pending.
const POLL: Duration = Duration::from_millis(1);
/// Longest single semaphore wait of a blocking `SetEventOnCompletion`.
const BLOCK_NS: u64 = 100_000_000;

#[derive(Default)]
struct FenceState {
    done: u64,
    /// Every completed signal point (per queue, highest value): what a GPU wait on `done` must name.
    seen: RetireAt,
    /// `(fence value, timeline point, raw timeline semaphore)`, in signal order.
    points: Vec<(u64, Point, u64)>,
}

/// Where a fence value stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// Completed, by the signal points in this set (empty for an initial value or a signal with nothing submitted).
    Done(RetireAt),
    /// Reached by the first signal at this point (and its raw timeline semaphore).
    At(Point, u64),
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
    fn poll(&mut self, d: &ash::Device) {
        let (mut done, mut seen, mut lost) = (self.done, self.seen, false);
        self.points.retain(|&(v, p, sem)| {
            let Some(hit) = reached(d, p, sem) else {
                lost = true;
                return false;
            };
            if hit {
                done = done.max(v);
                seen = seen.after(p);
            }
            !hit
        });
        self.done = done;
        self.seen = seen;
        if lost {
            self.lose();
        }
    }

    /// Device removed: every value counts as completed, so every wait and event finishes ([A] PC: a removed
    /// device's fences report `UINT64_MAX`).
    fn lose(&mut self) {
        self.done = u64::MAX;
        self.points.clear();
    }
}

impl FenceCore {
    /// The highest signalled value whose point completed.
    pub fn completed(&self, d: &ash::Device) -> u64 {
        let mut s = lock(&self.state);
        s.poll(d);
        s.done
    }

    /// Device removed (see [`FenceState::lose`]).
    pub fn lose(&self) {
        lock(&self.state).lose();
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
    pub fn point_for(&self, d: &ash::Device, v: u64) -> Reach {
        let mut s = lock(&self.state);
        s.poll(d);
        if s.done >= v {
            return Reach::Done(s.seen);
        }
        s.points.iter().find(|x| x.0 >= v).map_or(Reach::Unsignalled, |&(_, p, sem)| Reach::At(p, sem))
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
    f.body.core.completed(&f.body.rt.dev.device)
}

unsafe extern "system" fn set_event(this: *mut c_void, v: u64, event: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(f) = (unsafe { Com::<Fence>::from(this) }) else { return E_INVALIDARG };
    let (core, d) = (&f.body.core, &f.body.rt.dev.device);
    if !event.is_null() {
        if core.completed(d) >= v {
            // SAFETY: a guest event handle (Win32 event from the kernel shims).
            unsafe { SetEvent(event) };
        } else {
            f.body.rt.watch.add(core.clone(), v, event as usize);
        }
        return S_OK;
    }
    loop {
        match core.point_for(d, v) {
            Reach::Done(_) => return S_OK,
            Reach::At(p, sem) => {
                use ash::vk::Handle;
                let (sems, values) = ([vk::Semaphore::from_raw(sem)], [p.value]);
                // SAFETY: a live timeline semaphore; bounded wait on the guest's own thread (PC blocking contract).
                match unsafe { d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values), BLOCK_NS) } {
                    Ok(()) | Err(vk::Result::TIMEOUT) => {}
                    // Removed device: the fence completes (next turn returns S_OK) and wakes event waiters too.
                    Err(vk::Result::ERROR_DEVICE_LOST) => core.lose(),
                    // Out of memory: the point may never be observed, so fail instead of spinning.
                    Err(_) => return E_FAIL,
                }
            }
            Reach::Unsignalled => std::thread::sleep(POLL),
        }
    }
}

type Waiters = (bool, Vec<(Arc<FenceCore>, u64, usize)>);

/// The per-device event watcher.
#[derive(Default)]
pub struct Watch {
    list: Mutex<Waiters>,
    cv: Condvar,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Watch {
    /// Starts the watcher thread over `device` (a clone of the runtime's device handle).
    pub fn start(self: &Arc<Self>, device: ash::Device) {
        let w = self.clone();
        let h = std::thread::Builder::new().name("biscuit-d3d12-fences".into()).spawn(move || w.run(&device));
        *lock(&self.thread) = h.ok();
    }

    fn add(&self, core: Arc<FenceCore>, v: u64, event: usize) {
        lock(&self.list).1.push((core, v, event));
        self.cv.notify_one();
    }

    fn run(&self, d: &ash::Device) {
        let mut g = lock(&self.list);
        loop {
            if g.0 {
                break;
            }
            g.1.retain(|(core, v, event)| {
                let hit = core.completed(d) >= *v;
                if hit {
                    // SAFETY: a guest event handle registered by `SetEventOnCompletion`.
                    unsafe { SetEvent(*event as *mut c_void) };
                }
                !hit
            });
            g = if g.1.is_empty() {
                self.cv.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner)
            } else {
                self.cv.wait_timeout(g, POLL).map_or_else(|e| e.into_inner().0, |r| r.0)
            };
        }
    }

    /// Stops and joins the watcher (uninstall, before the device goes).
    pub fn stop(&self) {
        lock(&self.list).0 = true;
        self.cv.notify_one();
        if let Some(h) = lock(&self.thread).take() {
            let _ = h.join();
        }
    }
}
