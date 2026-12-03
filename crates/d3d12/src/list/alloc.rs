//! `ID3D12CommandAllocator`: one command pool, its buffers, its reset generation and the points of its last
//! executions (spec 19 D1).
//!
//! `Reset` and the submission owner meet without a lock: `Reset` raises `resetting` and then reads `pins`; the owner
//! raises `pins` and then reads `resetting` and `generation` (all `SeqCst`). Either `Reset` sees the pin and refuses
//! (`E_FAIL`), or the owner sees the reset (flag or bumped generation) and refuses the list.

use crate::com::{Com, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, Guid, Hresult, IID_COMMAND_ALLOCATOR, IID_PAGEABLE, Interface, S_OK, child_iids};
use crate::queue::{Grave, bury};
use crate::rt::Runtime;
use ash::vk;
use biscuit_gpu::GuestQueue;
use biscuit_mem::timeline::{MAX_QUEUES, Point, QueueId};
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Command buffers one allocator holds, allocated with it: every segment of every list recorded on it between two
/// `Reset`s takes one, and one more is `E_OUTOFMEMORY` (never a grow on a recording thread).
pub const ALLOC_BUFFERS: u32 = 64;

/// `ID3D12CommandAllocator`.
pub struct Allocator {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// List type.
    pub kind: GuestQueue,
    pool: vk::CommandPool,
    /// Held by the list recording on this allocator, and by `Reset`.
    pub(crate) recording: AtomicBool,
    cbs: UnsafeCell<(Vec<vk::CommandBuffer>, Vec<vk::CommandBuffer>)>,
    /// Last submitted value per queue id that executed one of its lists (owner writes).
    pub last: [AtomicU64; MAX_QUEUES],
    /// Bumped by every pool reset: a recording of an older generation names reset buffers.
    generation: AtomicU64,
    /// Raised by `Reset` while it decides.
    resetting: AtomicBool,
    /// Executions the owner is submitting right now.
    pins: AtomicU32,
}

// SAFETY: `cbs` is touched only by the thread that won `recording` (list recording) or by `Reset` while nobody
// records (checked with the same flag); everything else is immutable or atomic.
unsafe impl Sync for Allocator {}

impl Allocator {
    /// A preallocated command buffer (reused after `Reset`), begun; `None` once all [`ALLOC_BUFFERS`] are taken. No
    /// `ONE_TIME_SUBMIT`: a closed list may execute again once its previous execution completed ([A] PC).
    pub(crate) fn take(&self) -> Option<vk::CommandBuffer> {
        // SAFETY: the caller is the thread that holds `recording` (see the `Sync` note).
        let (free, used) = unsafe { &mut *self.cbs.get() };
        let cb = free.pop()?;
        // Within capacity: `free` and `used` partition the `ALLOC_BUFFERS` buffers.
        used.push(cb);
        // SAFETY: a buffer of this pool in the initial state (fresh or after a pool reset).
        unsafe { self.rt.dev.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()) }.ok()?;
        Some(cb)
    }

    /// The current generation (stamped into a recording when it begins).
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    /// Owner: pins the allocator for one execution of a recording made at `generation`; false (nothing pinned) when
    /// the pool was reset since or a reset is deciding. Pair every `true` with [`Allocator::unpin`].
    pub fn pin(&self, generation: u64) -> bool {
        self.pins.fetch_add(1, Ordering::SeqCst);
        if self.resetting.load(Ordering::SeqCst) || self.generation.load(Ordering::SeqCst) != generation {
            self.pins.fetch_sub(1, Ordering::SeqCst);
            return false;
        }
        true
    }

    /// Owner: ends a pin (after the execution's points were stored in [`Allocator::last`]).
    pub fn unpin(&self) {
        self.pins.fetch_sub(1, Ordering::SeqCst);
    }

    fn idle(&self) -> bool {
        (0..MAX_QUEUES as u8).all(|q| {
            let value = self.last[q as usize].load(Ordering::Acquire);
            QueueId::new(q).is_none_or(|queue| self.rt.completed(Point { queue, value }))
        })
    }
}

impl Interface for Allocator {
    const NAME: &'static str = "ID3D12CommandAllocator";
    const TRAP: usize = 2;
    const IIDS: &'static [Guid] = child_iids!(IID_PAGEABLE, IID_COMMAND_ALLOCATOR);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        crate::com::build::<Self, 2>(&V, 9, &[(8, alloc_reset as *const () as usize)])
    }
    fn last_release(obj: Box<Com<Self>>) {
        let rt = obj.body.rt.clone();
        bury(&rt, Grave::Allocator(obj));
    }
}

impl Drop for Allocator {
    fn drop(&mut self) {
        // The graveyard drops it once every execution retired.
        // SAFETY: no buffer of the pool is pending or recording.
        unsafe { self.rt.dev.device.destroy_command_pool(self.pool, None) };
    }
}

unsafe extern "system" fn alloc_reset(this: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(a) = (unsafe { Com::<Allocator>::from(this) }) else { return E_INVALIDARG };
    let a = &a.body;
    if a.recording.swap(true, Ordering::Acquire) {
        return E_FAIL;
    }
    a.resetting.store(true, Ordering::SeqCst);
    let hr = if a.pins.load(Ordering::SeqCst) == 0 && a.idle() {
        // Every recording of the old generation is refused from here on, whether or not the pool reset succeeds.
        a.generation.fetch_add(1, Ordering::SeqCst);
        // SAFETY: no list records (flag held), nothing is being submitted (no pin) and every execution completed.
        let ok = unsafe { a.rt.dev.device.reset_command_pool(a.pool, vk::CommandPoolResetFlags::empty()) }.is_ok();
        // SAFETY: flag held.
        let (free, used) = unsafe { &mut *a.cbs.get() };
        free.append(used);
        if ok { S_OK } else { E_FAIL }
    } else {
        E_FAIL
    };
    a.resetting.store(false, Ordering::SeqCst);
    a.recording.store(false, Ordering::Release);
    hr
}

/// `CreateCommandAllocator` body.
pub fn create_allocator(rt: &Arc<Runtime>, kind: GuestQueue) -> Result<*mut c_void, Hresult> {
    let family = rt.dev.guest_queue(kind).family;
    let info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    // SAFETY: valid create info; destroyed by `Drop`.
    let pool = unsafe { rt.dev.device.create_command_pool(&info, None) }.map_err(|_| E_OUTOFMEMORY)?;
    let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(ALLOC_BUFFERS);
    // SAFETY: a live pool of this device, not shared yet. The vector holds all `ALLOC_BUFFERS` (`Reset` refills it).
    let Ok(free) = (unsafe { rt.dev.device.allocate_command_buffers(&info) }) else {
        // SAFETY: nothing was allocated from it.
        unsafe { rt.dev.device.destroy_command_pool(pool, None) };
        return Err(E_OUTOFMEMORY);
    };
    Ok(Com::create(Allocator {
        rt: rt.clone(),
        kind,
        pool,
        recording: AtomicBool::new(false),
        cbs: UnsafeCell::new((free, Vec::with_capacity(ALLOC_BUFFERS as usize))),
        last: Default::default(),
        generation: AtomicU64::new(0),
        resetting: AtomicBool::new(false),
        pins: AtomicU32::new(0),
    }))
}
