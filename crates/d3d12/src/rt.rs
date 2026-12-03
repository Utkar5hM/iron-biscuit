//! The installed runtime: the device, the guest window and its placement map, the compiler and lift cache, the
//! descriptor backend, counters, and the submission owner (spec 19 D4, D5).
//!
//! Every COM object holds an `Arc<Runtime>`: recording threads reach the device and the placement map without any
//! global lock. Only `ExecuteCommandLists`, `Signal`, `Wait`, `Present` and object teardown take [`Runtime::owner`].

use crate::queue::{Grave, Owner};
use crate::sync::Watch;
use ash::vk;
use ash::vk::Handle;
use biscuit_frame::record::AliasBitmap;
use biscuit_gpu::heap::root::RootBackend;
use biscuit_gpu::{CacheFeedback, Device, L2Status, PipelineCompiler, PushImages, SparseWindow};
use biscuit_gpu::heap::DescriptorHeaps;
use biscuit_lift::{HostFloatCaps, L1Cache, TargetCaps};
use biscuit_mem::page::{GUEST_PAGES, PAGE_SHIFT};
use biscuit_mem::timeline::{MAX_QUEUES, Point};
use biscuit_os::Xmem;
use std::cell::Cell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// What the harness chooses at install.
#[derive(Clone, Debug)]
pub struct Config {
    /// Descriptor backend; `Heap` needs `VK_EXT_descriptor_heap`.
    pub backend: RootBackend,
    /// Lift (L1) cache directory.
    pub l1_dir: PathBuf,
    /// Pipeline (L2) cache directory, if any.
    pub l2_dir: Option<PathBuf>,
    /// Compiler workers.
    pub workers: u32,
    /// Resource descriptor heap bytes (heap backend).
    pub resource_heap_bytes: u64,
    /// Sampler descriptor heap bytes (heap backend).
    pub sampler_heap_bytes: u64,
    /// Present through a swapchain (the device must be presenting); `None` is the offscreen twin.
    pub present: Option<vk::Extent2D>,
    /// Tracked image ids (textures, render targets).
    pub max_images: u32,
}

/// Counters the gate reads (spec 19 §8). Each one is bumped where the event happens; none is a constant.
#[derive(Default, Debug)]
pub struct Stats {
    /// First draws or dispatches that waited for a pending pipeline on the recording thread.
    pub record_pso_waits: AtomicU64,
    /// Lists `ExecuteCommandLists` skipped whole.
    pub lists_refused: AtomicU64,
    /// Lists executed.
    pub lists_executed: AtomicU64,
    /// Draws and dispatches recorded.
    pub commands: AtomicU64,
    /// Calls refused with a typed error (view creation and similar void methods).
    pub refused_calls: AtomicU64,
    /// Submissions.
    pub submits: AtomicU64,
    /// Presents the presentation engine accepted (`vkQueuePresentKHR` succeeded).
    pub presents: AtomicU64,
    /// Presents that showed nothing: minimized, no free image, acquire timeout, a refused or failed blit or present.
    pub presents_dropped: AtomicU64,
    /// Recording calls dropped because the list already failed, was closed or was never begun (draws included).
    pub calls_skipped: AtomicU64,
    /// Mutexes taken by a thread inside a recording call ([`Section::RECORD`]).
    pub record_locks: AtomicU64,
    /// Blocking CPU waits begun while a submission call held the owner lock ([`Section::SUBMIT`]).
    pub submit_waits: AtomicU64,
    /// Executed lists that write an `H` (READBACK) placement.
    pub readback_lists: AtomicU64,
    /// Queue `Wait`s refused because no `Signal` reached the value yet (wait-before-signal seam).
    pub unsignalled_waits: AtomicU64,
    /// Unrecoverable Vulkan failures; after the first the runtime refuses all GPU work.
    pub fatal: AtomicU64,
}

/// Snapshot of [`Stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// See [`Stats::record_pso_waits`].
    pub record_pso_waits: u64,
    /// See [`Stats::lists_refused`].
    pub lists_refused: u64,
    /// See [`Stats::lists_executed`].
    pub lists_executed: u64,
    /// See [`Stats::commands`].
    pub commands: u64,
    /// See [`Stats::refused_calls`].
    pub refused_calls: u64,
    /// See [`Stats::submits`].
    pub submits: u64,
    /// See [`Stats::presents`].
    pub presents: u64,
    /// See [`Stats::presents_dropped`].
    pub presents_dropped: u64,
    /// See [`Stats::calls_skipped`].
    pub calls_skipped: u64,
    /// See [`Stats::record_locks`].
    pub record_locks: u64,
    /// See [`Stats::submit_waits`].
    pub submit_waits: u64,
    /// See [`Stats::readback_lists`].
    pub readback_lists: u64,
    /// See [`Stats::unsignalled_waits`].
    pub unsignalled_waits: u64,
    /// See [`Stats::fatal`].
    pub fatal: u64,
    /// Lift (L1) results served from memory, from disk, and lifted cold (misses), since install.
    pub l1_memory: u64,
    /// See [`Report::l1_memory`].
    pub l1_disk: u64,
    /// See [`Report::l1_memory`].
    pub l1_lifted: u64,
    /// Pipelines the compiler built, and the L2 bytes it loaded at install (0: none accepted).
    pub pipelines_compiled: u64,
    /// See [`Report::pipelines_compiled`].
    pub l2_loaded_bytes: u64,
    /// The L2 load outcome at install: `Cold` (no file) and `Rejected` (a file that never reached the driver) apart.
    pub l2_status: L2Status,
    /// L2 files written (after each `SAVE_EVERY` new pipelines and the final one at uninstall, which is attempted only
    /// when uninstall destroys the runtime), and writes that failed.
    pub l2_saves: u64,
    /// See [`Report::l2_saves`].
    pub l2_save_errors: u64,
    /// Driver creation feedback of every pipeline built (Vulkan 1.3 core `VkPipelineCreationFeedback`): hits, misses,
    /// unknown, and the driver's own creation time.
    pub feedback: CacheFeedback,
    /// Compiler worker build time over every pipeline, summed and maxed, nanoseconds: shader modules, layouts and
    /// `vkCreate*Pipelines`; the deferred lift runs before it and is excluded.
    pub build_ns: u64,
    /// See [`Report::build_ns`].
    pub max_build_ns: u64,
    /// What uninstall freed and what it found still referenced.
    pub teardown: Teardown,
}

/// Uninstall's leak accounting, per class (spec 19 §8 Vulkan row). Measured after the GPU idled and the graveyard
/// drained.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Teardown {
    /// Every host object was destroyed. False when the guest still holds objects: their host objects stay for
    /// process exit and the classes below say what.
    pub destroyed: bool,
    /// COM objects still alive (each holds the runtime).
    pub objects: u64,
    /// Guest queues never released.
    pub queues: u64,
    /// Descriptor slot tables of heaps never released.
    pub slot_tables: u64,
    /// Tracked image ids still taken (textures never released).
    pub images: u64,
    /// Staging ring bytes not retired.
    pub ring_bytes: u64,
    /// Graveyard entries not freed.
    pub graves: u64,
}

impl Stats {
    /// Bumps a counter.
    pub fn bump(c: &AtomicU64) {
        c.fetch_add(1, Ordering::Relaxed);
    }

    /// A snapshot.
    pub fn report(&self) -> Report {
        let l = |c: &AtomicU64| c.load(Ordering::Relaxed);
        Report {
            record_pso_waits: l(&self.record_pso_waits),
            lists_refused: l(&self.lists_refused),
            lists_executed: l(&self.lists_executed),
            commands: l(&self.commands),
            refused_calls: l(&self.refused_calls),
            submits: l(&self.submits),
            presents: l(&self.presents),
            presents_dropped: l(&self.presents_dropped),
            calls_skipped: l(&self.calls_skipped),
            record_locks: l(&self.record_locks),
            submit_waits: l(&self.submit_waits),
            readback_lists: l(&self.readback_lists),
            unsignalled_waits: l(&self.unsignalled_waits),
            fatal: l(&self.fatal),
            ..Report::default()
        }
    }
}

thread_local! {
    /// The section this thread is in and the counters of its runtime (null outside any section).
    static SECTION: Cell<(u8, *const Stats)> = const { Cell::new((0, std::ptr::null())) };
}

/// A marked stretch of one thread: inside a recording call or a submission call holding the owner lock. [`lock`]
/// and [`cpu_wait`] count what happens inside. No allocation, no lock.
pub struct Section {
    prev: (u8, *const Stats),
}

impl Section {
    /// A recording call (`ID3D12GraphicsCommandList` methods).
    pub const RECORD: u8 = 1;
    /// `ExecuteCommandLists`, `Signal`, `Wait` or `Present` while holding the owner lock.
    pub const SUBMIT: u8 = 2;

    /// Enters `kind` for `stats`' runtime until the guard drops.
    pub fn enter(kind: u8, stats: &Stats) -> Self {
        Self { prev: SECTION.with(|s| s.replace((kind, std::ptr::from_ref(stats)))) }
    }

    fn current(kind: u8) -> Option<&'static Stats> {
        let (k, p) = SECTION.with(Cell::get);
        if k != kind {
            return None;
        }
        // SAFETY: a guard set it from a live `&Stats` and restores it before that borrow ends.
        unsafe { p.as_ref() }
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        SECTION.with(|s| s.set(self.prev));
    }
}

/// Call right before every blocking CPU wait: counted in [`Stats::submit_waits`] inside a submission.
pub fn cpu_wait() {
    if let Some(s) = Section::current(Section::SUBMIT) {
        Stats::bump(&s.submit_waits);
    }
}

/// An `H` placement: imported host pages of one UPLOAD or READBACK heap (spec 19 D4).
#[derive(Debug)]
pub struct HostPlace {
    /// Guest address of byte 0.
    pub base: u64,
    /// Bytes.
    pub bytes: u64,
    /// The imported buffer.
    pub buffer: vk::Buffer,
    /// Its device address.
    pub bda: u64,
}

/// Where a guest range lives on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostRange {
    /// Buffer holding it.
    pub buffer: vk::Buffer,
    /// Offset in that buffer.
    pub offset: u64,
    /// Device address of the first byte.
    pub bda: u64,
    /// In the sparse window `W` (tracked by `RecordList`); false for `H`.
    pub window: bool,
}

/// Page-map value of a `W` page.
const W_PAGE: u64 = 1;

/// Window page-pool pages charged to DEFAULT (`W`) heaps (spec 19 D4).
///
/// Every `Target::Alloc` page of a `W` heap is taken from the one slab the owner registers at install, so a heap is
/// accepted only when its pages fit beside the live heaps and the pages of released heaps that are not yet back in
/// the pool's free list: an unbind queued (or retiring behind the GPU) frees nothing yet, and a bind batch that
/// cannot take its pages is deferred with every later one, refusing `W` lists. A refusal charges nothing. Lock-free.
pub struct WindowPages {
    cap: u64,
    charged: AtomicU64,
    retiring: AtomicU64,
}

impl WindowPages {
    /// A ledger over `cap` pool pages.
    pub fn new(cap: u64) -> Self {
        Self { cap, charged: AtomicU64::new(0), retiring: AtomicU64::new(0) }
    }

    /// Charges `pages` for a new heap; false (nothing charged) when it can never fit or does not fit now.
    pub fn reserve(&self, pages: u64) -> bool {
        if pages == 0 {
            return false;
        }
        let mut used = self.charged.load(Ordering::SeqCst);
        while let Some(next) = used.checked_add(pages).filter(|&n| n <= self.cap) {
            match self.charged.compare_exchange_weak(used, next, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return true,
                Err(now) => used = now,
            }
        }
        false
    }

    /// Returns a charge whose heap queued no bind.
    pub fn cancel(&self, pages: u64) {
        self.charged.fetch_sub(pages, Ordering::SeqCst);
    }

    /// Owner only: a heap's pages were unmapped (unbinds queued); they stay charged until [`WindowPages::reclaimed`].
    pub fn release(&self, pages: u64) {
        self.retiring.fetch_add(pages, Ordering::SeqCst);
    }

    /// Retiring charges recorded before the owner checks the bind queue and pool.
    pub fn retiring(&self) -> u64 {
        self.retiring.load(Ordering::SeqCst)
    }

    /// Owner only: clears the sampled charges after pending binds and retirements have drained.
    pub fn reclaimed(&self, pages: u64) {
        self.retiring.fetch_sub(pages, Ordering::SeqCst);
        self.charged.fetch_sub(pages, Ordering::SeqCst);
    }

    /// Pages charged to live heaps and to released ones not yet reclaimed.
    pub fn charged(&self) -> (u64, u64) {
        let retiring = self.retiring();
        (self.charged.load(Ordering::SeqCst).saturating_sub(retiring), retiring)
    }
}

/// Descriptor backend objects.
pub enum Descriptors {
    /// Device descriptor heaps.
    Heap(Box<DescriptorHeaps>),
    /// Push descriptors.
    Push(Box<PushImages>),
}

/// The installed runtime.
pub struct Runtime {
    /// The device (owned; destroyed after the runtime at uninstall).
    pub dev: Device,
    /// The guest window engine.
    pub xmem: Arc<Xmem>,
    /// Install choices.
    pub cfg: Config,
    /// The asynchronous pipeline compiler.
    pub compiler: PipelineCompiler,
    /// The lift cache.
    pub l1: Arc<L1Cache>,
    /// Lift host caps read from the device.
    pub host_caps: HostFloatCaps,
    /// Lift target caps read from the device.
    pub target_caps: TargetCaps,
    /// Push bytes a pipeline may use (`maxPushDataSize` or `maxPushConstantsSize`, at most 256).
    pub max_push: u32,
    /// Descriptor backend.
    pub desc: Descriptors,
    /// The sparse window buffer over the guest window (`W`).
    pub window: SparseWindow,
    /// Per 64 KiB page of the guest window: 0 unmapped, [`W_PAGE`], or a `*const HostPlace`.
    pub(crate) pages: Box<[AtomicU64]>,
    /// Pool pages charged to `W` heaps.
    pub w_pages: WindowPages,
    /// The recorders' alias view (spec 19 F3): written by the owner only.
    pub aliases: AliasBitmap,
    /// Raw timeline semaphore per queue id (0 = none), for lock-free polls.
    pub timelines: [AtomicU64; MAX_QUEUES],
    /// Counters.
    pub stats: Stats,
    /// The submission owner (spec 19 D5).
    pub owner: Mutex<Owner>,
    /// Push-backend sampler cache (lock-free, preallocated; spec 19 §8 Structure).
    pub samplers: crate::descriptors::SamplerCache,
    /// Heap backend: free `(start, bytes)` ranges of the device resource (0) and sampler (1) heaps.
    pub partitions: Mutex<[Vec<(u64, u64)>; 2]>,
    /// Objects released by the guest, waiting for the owner's next poll (never taken with the owner lock held).
    pub morgue: Mutex<Vec<Grave>>,
    /// The fence event watcher.
    pub watch: Arc<Watch>,
}

/// Locks a mutex, ignoring poison (no state here is left half-updated by a panic: the crate does not panic).
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    if let Some(s) = Section::current(Section::RECORD) {
        Stats::bump(&s.record_locks);
    }
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Runtime {
    /// Builds the runtime pieces that need no owner (see `lib.rs` for the order).
    pub(crate) fn page_map(xmem: &Xmem) -> Box<[AtomicU64]> {
        (0..xmem.bytes() >> PAGE_SHIFT).map(|_| AtomicU64::new(0)).collect()
    }

    /// The alias view covering the whole guest page space.
    pub(crate) fn alias_view() -> AliasBitmap {
        AliasBitmap::new(GUEST_PAGES as u32)
    }

    fn page_index(&self, va: u64) -> Option<usize> {
        let i = (va.checked_sub(self.xmem.base())? >> PAGE_SHIFT) as usize;
        (i < self.pages.len()).then_some(i)
    }

    /// Marks `[va, va + bytes)` (64 KiB-aligned, inside the window) as `W`.
    pub fn place_window(&self, va: u64, bytes: u64) {
        self.set_pages(va, bytes, W_PAGE);
    }

    /// Marks `[va, va + bytes)` as `H` through `place` (which outlives the mapping: it is freed only behind the GPU).
    pub fn place_host(&self, place: &HostPlace) {
        self.set_pages(place.base, place.bytes, std::ptr::from_ref(place) as u64);
    }

    /// Clears the placement of `[va, va + bytes)`.
    pub fn unplace(&self, va: u64, bytes: u64) {
        self.set_pages(va, bytes, 0);
    }

    fn set_pages(&self, va: u64, bytes: u64, v: u64) {
        let Some(first) = self.page_index(va) else { return };
        let n = (bytes >> PAGE_SHIFT) as usize;
        for p in self.pages.iter().skip(first).take(n) {
            p.store(v, Ordering::Release);
        }
    }

    /// Where `[va, va + len)` lives: one placement must hold the whole range contiguously. Every page of the range is
    /// checked (two `W` heaps with an unplaced or `H` gap between them share the `W` page value, so the endpoints
    /// alone prove nothing). Lock-free: one atomic load per 64 KiB page.
    pub fn host(&self, va: u64, len: u64) -> Option<HostRange> {
        let last = va.checked_add(len.max(1) - 1)?;
        let (a, b) = (self.page_index(va)?, self.page_index(last)?);
        let v = self.pages[a].load(Ordering::Acquire);
        if v == 0 || self.pages[a + 1..=b].iter().any(|p| p.load(Ordering::Acquire) != v) {
            return None;
        }
        let off = va - self.xmem.base();
        if v == W_PAGE {
            return Some(HostRange { buffer: self.window.buffer, offset: off, bda: self.window.address + off, window: true });
        }
        // SAFETY: a non-W value is a `HostPlace` published by `place_host`, freed only behind the GPU after `unplace`.
        let place = unsafe { &*(v as *const HostPlace) };
        let rel = va.checked_sub(place.base)?;
        (rel.checked_add(len)? <= place.bytes).then_some(HostRange { buffer: place.buffer, offset: rel, bda: place.bda + rel, window: false })
    }

    /// True when `point` completed (a timeline query, never a wait).
    pub fn completed(&self, point: Point) -> bool {
        if point.value == 0 {
            return true;
        }
        let raw = self.timelines[point.queue.index()].load(Ordering::Acquire);
        if raw == 0 {
            return false;
        }
        let sem = vk::Semaphore::from_raw(raw);
        // SAFETY: a live timeline semaphore registered by the owner (destroyed only at uninstall).
        unsafe { self.dev.device.get_semaphore_counter_value(sem) }.is_ok_and(|v| v >= point.value)
    }
}


/// Vulkan format of a DXGI format (the Slice 7 subset, values from the public `dxgiformat.h` **[A]**).
pub fn format(dxgi: u32) -> Option<vk::Format> {
    Some(match dxgi {
        2 => vk::Format::R32G32B32A32_SFLOAT,
        3 => vk::Format::R32G32B32A32_UINT,
        6 => vk::Format::R32G32B32_SFLOAT,
        10 => vk::Format::R16G16B16A16_SFLOAT,
        16 => vk::Format::R32G32_SFLOAT,
        28 => vk::Format::R8G8B8A8_UNORM,
        30 => vk::Format::R8G8B8A8_UINT,
        40 => vk::Format::D32_SFLOAT,
        41 => vk::Format::R32_SFLOAT,
        42 => vk::Format::R32_UINT,
        45 => vk::Format::D24_UNORM_S8_UINT,
        57 => vk::Format::R16_UINT,
        87 => vk::Format::B8G8R8A8_UNORM,
        _ => return None,
    })
}

/// Bytes per texel of a DXGI format of the Slice 7 subset (copy footprints, typed buffer views).
pub fn texel_bytes(dxgi: u32) -> Option<u32> {
    Some(match dxgi {
        2 | 3 => 16,
        6 => 12,
        10 | 16 => 8,
        28 | 30 | 40 | 41 | 42 | 45 | 87 => 4,
        57 => 2,
        _ => return None,
    })
}

/// A depth format.
pub fn is_depth(f: vk::Format) -> bool {
    matches!(f, vk::Format::D32_SFLOAT | vk::Format::D24_UNORM_S8_UINT)
}

#[cfg(test)]
mod tests {
    use super::WindowPages;

    #[test]
    fn released_pages_stay_charged_until_reclaimed() {
        let w = WindowPages::new(8);
        assert!(!w.reserve(9), "larger than the pool: impossible");
        assert!(w.reserve(6));
        assert!(!w.reserve(3), "overcommitted");
        assert_eq!(w.charged(), (6, 0), "a refusal charges nothing");
        assert!(w.reserve(2));
        w.release(6);
        assert!(!w.reserve(3), "released pages are not free until the pool reclaims them");
        let sample = w.retiring();
        w.release(2);
        w.reclaimed(sample);
        assert_eq!(w.charged(), (0, 2), "reclamation preserves a release after the sample");
        assert!(!w.reserve(7));
        w.reclaimed(w.retiring());
        assert!(w.reserve(8));
        w.cancel(8);
        assert_eq!(w.charged(), (0, 0));
    }
}
