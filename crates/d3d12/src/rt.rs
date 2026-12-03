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
use biscuit_gpu::{Device, PipelineCompiler, PushImages, SparseWindow};
use biscuit_gpu::heap::DescriptorHeaps;
use biscuit_lift::{HostFloatCaps, L1Cache, TargetCaps};
use biscuit_mem::page::{GUEST_PAGES, PAGE_SHIFT};
use biscuit_mem::timeline::{MAX_QUEUES, Point};
use biscuit_os::Xmem;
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

/// Counters the gate reads (spec 19 §8).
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
    /// Presents.
    pub presents: AtomicU64,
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
        }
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
    /// The recorders' alias view (spec 19 F3): written by the owner only.
    pub aliases: AliasBitmap,
    /// Raw timeline semaphore per queue id (0 = none), for lock-free polls.
    pub timelines: [AtomicU64; MAX_QUEUES],
    /// Counters.
    pub stats: Stats,
    /// The submission owner (spec 19 D5).
    pub owner: Mutex<Owner>,
    /// Push-backend sampler cache (sampler creation only, never recording).
    pub samplers: Mutex<Vec<([u32; 13], vk::Sampler)>>,
    /// Heap backend: free `(start, bytes)` ranges of the device resource (0) and sampler (1) heaps.
    pub partitions: Mutex<[Vec<(u64, u64)>; 2]>,
    /// Objects released by the guest, waiting for the owner's next poll (never taken with the owner lock held).
    pub morgue: Mutex<Vec<Grave>>,
    /// The fence event watcher.
    pub watch: Arc<Watch>,
}

/// Locks a mutex, ignoring poison (no state here is left half-updated by a panic: the crate does not panic).
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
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
