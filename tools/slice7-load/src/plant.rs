//! The harness's device shim: it hands the frontend a device whose function table forwards to the loader's, except
//! for the commands below.
//!
//! Under `--validate`, `vkQueueBindSparse` is followed by a host wait on the timeline values it signals, and later
//! `vkQueueSubmit2` waits on those semaphores (satisfied by then) are removed. Synchronization validation does not see
//! signals of sparse binds: a batch that waits a bind epoch would stay unresolved in its model together with all
//! batches ordered after it, and hazards would go unreported. Execution order is unchanged; only validated runs differ.
//!
//! Two planted faults are injected the same way, by dropping exactly the barrier under test:
//! - `--plant-skip-alias-barrier`: the owner's per-queue alias barrier buffer (`Submitter::prepare_segments`, the
//!   only buffer begun with `SIMULTANEOUS_USE`) records nothing, so a flagged segment starts with no barrier;
//! - `--plant-qfot-drop-release`: every release half (a barrier between two families whose destination stage is
//!   `NONE`) is not recorded; its acquire and its semaphore wait stay.

use crate::cli::Plant;
use ash::vk;
use ash::vk::Handle;
use biscuit_gpu::Device;
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

type Raw = unsafe extern "system" fn();

struct Originals {
    begin: vk::PFN_vkBeginCommandBuffer,
    barrier: vk::PFN_vkCmdPipelineBarrier2,
    bind: vk::PFN_vkQueueBindSparse,
    wait: vk::PFN_vkWaitSemaphores,
    submit: vk::PFN_vkQueueSubmit2,
    device: vk::Device,
}

/// Semaphores sparse binds signal.
static BIND_SEMAPHORES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

unsafe extern "system" fn submit(queue: vk::Queue, n: u32, infos: *const vk::SubmitInfo2<'_>, fence: vk::Fence) -> vk::Result {
    let Some(o) = ORIGINALS.get() else { return vk::Result::ERROR_UNKNOWN };
    if n == 0 {
        // SAFETY: the caller's own arguments.
        return unsafe { (o.submit)(queue, n, infos, fence) };
    }
    // SAFETY: the Vulkan contract: `n` readable submit infos.
    let infos = unsafe { std::slice::from_raw_parts(infos, n as usize) };
    {
        let alias = ALIAS_BUFFERS.lock().unwrap_or_else(PoisonError::into_inner);
        for i in infos {
            // SAFETY: as above: each info's command buffer array holds its count of entries.
            let cbs = (0..i.command_buffer_info_count as usize).map(|k| unsafe { *i.p_command_buffer_infos.add(k) });
            PLACED.fetch_add(cbs.filter(|c| alias.contains(&c.command_buffer.as_raw())).count() as u64, Ordering::Relaxed);
        }
    }
    let settled = BIND_SEMAPHORES.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let waits: Vec<Vec<vk::SemaphoreSubmitInfo<'_>>> = infos
        .iter()
        .map(|i| {
            // SAFETY: as above: each info's wait array holds its count of entries.
            let all = (0..i.wait_semaphore_info_count as usize).map(|k| unsafe { *i.p_wait_semaphore_infos.add(k) });
            all.filter(|w| !settled.contains(&w.semaphore.as_raw())).collect()
        })
        .collect();
    let patched: Vec<vk::SubmitInfo2<'_>> = infos.iter().zip(&waits).map(|(i, w)| vk::SubmitInfo2 { wait_semaphore_info_count: w.len() as u32, p_wait_semaphore_infos: w.as_ptr(), ..*i }).collect();
    // SAFETY: the caller's infos with only wait entries removed; `waits` and `patched` outlive the call.
    unsafe { (o.submit)(queue, n, patched.as_ptr(), fence) }
}

static SETTLE_BINDS: AtomicBool = AtomicBool::new(false);
static BINDS: AtomicU64 = AtomicU64::new(0);
/// Longest host wait for one bind signal.
const BIND_NS: u64 = 10_000_000_000;

/// Sparse bind batches whose signals were host-waited.
pub fn settled() -> u64 {
    BINDS.load(Ordering::Relaxed)
}

unsafe extern "system" fn bind(queue: vk::Queue, n: u32, infos: *const vk::BindSparseInfo<'_>, fence: vk::Fence) -> vk::Result {
    let Some(o) = ORIGINALS.get() else { return vk::Result::ERROR_UNKNOWN };
    // SAFETY: the caller's own arguments.
    let r = unsafe { (o.bind)(queue, n, infos, fence) };
    if r != vk::Result::SUCCESS || !SETTLE_BINDS.load(Ordering::Relaxed) {
        return r;
    }
    for k in 0..n as usize {
        // SAFETY: the Vulkan contract: `n` readable bind infos and their `pNext` chains.
        let info = unsafe { &*infos.add(k) };
        let mut next = info.p_next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: as above.
        while let Some(s) = unsafe { next.as_ref() } {
            if s.s_type == vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
                // SAFETY: the structure type names this layout.
                let t = unsafe { &*next.cast::<vk::TimelineSemaphoreSubmitInfo<'_>>() };
                let count = info.signal_semaphore_count.min(t.signal_semaphore_value_count);
                let wait = vk::SemaphoreWaitInfo { semaphore_count: count, p_semaphores: info.p_signal_semaphores, p_values: t.p_signal_semaphore_values, ..vk::SemaphoreWaitInfo::default() };
                // SAFETY: the semaphores and values the caller just submitted for signalling.
                if unsafe { (o.wait)(o.device, &wait, BIND_NS) } == vk::Result::SUCCESS {
                    BINDS.fetch_add(1, Ordering::Relaxed);
                    let mut seen = BIND_SEMAPHORES.lock().unwrap_or_else(PoisonError::into_inner);
                    for j in 0..count as usize {
                        // SAFETY: as above: `count` signal semaphores.
                        let raw = unsafe { *info.p_signal_semaphores.add(j) }.as_raw();
                        if !seen.contains(&raw) {
                            seen.push(raw);
                        }
                    }
                }
            }
            next = s.p_next;
        }
    }
    r
}

static ORIGINALS: OnceLock<Originals> = OnceLock::new();
static SKIP_ALIAS: AtomicBool = AtomicBool::new(false);
static DROP_RELEASE: AtomicBool = AtomicBool::new(false);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static ALIAS_BUFFERS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

static PLACED: AtomicU64 = AtomicU64::new(0);

/// Times a submission carried an alias barrier buffer (the owner's segment barriers, spec 19 D3).
pub fn placed() -> u64 {
    PLACED.load(Ordering::Relaxed)
}

/// Barriers not recorded since [`arm`].
pub fn dropped() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

unsafe extern "system" fn begin(cb: vk::CommandBuffer, info: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
    // SAFETY: the Vulkan contract: a readable begin info.
    if unsafe { info.as_ref() }.is_some_and(|i| i.flags.contains(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)) {
        ALIAS_BUFFERS.lock().unwrap_or_else(PoisonError::into_inner).push(cb.as_raw());
    }
    let Some(o) = ORIGINALS.get() else { return vk::Result::ERROR_UNKNOWN };
    // SAFETY: the caller's own arguments.
    unsafe { (o.begin)(cb, info) }
}

fn release(src: u32, dst: u32, to: vk::PipelineStageFlags2) -> bool {
    src != dst && to == vk::PipelineStageFlags2::NONE
}

unsafe extern "system" fn barrier(cb: vk::CommandBuffer, info: *const vk::DependencyInfo<'_>) {
    if SKIP_ALIAS.load(Ordering::Relaxed) && ALIAS_BUFFERS.lock().unwrap_or_else(PoisonError::into_inner).contains(&cb.as_raw()) {
        DROPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    // SAFETY: the Vulkan contract: a readable dependency info and its arrays.
    let dependency = unsafe { info.as_ref() };
    if DROP_RELEASE.load(Ordering::Relaxed)
        && let Some(i) = dependency
    {
        // SAFETY: as above.
        let buffers = (0..i.buffer_memory_barrier_count as usize).map(|k| unsafe { &*i.p_buffer_memory_barriers.add(k) });
        // SAFETY: as above.
        let images = (0..i.image_memory_barrier_count as usize).map(|k| unsafe { &*i.p_image_memory_barriers.add(k) });
        let found = buffers.map(|b| release(b.src_queue_family_index, b.dst_queue_family_index, b.dst_stage_mask)).chain(images.map(|b| release(b.src_queue_family_index, b.dst_queue_family_index, b.dst_stage_mask))).any(|r| r);
        if found {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    if let Some(o) = ORIGINALS.get() {
        // SAFETY: the caller's own arguments.
        unsafe { (o.barrier)(cb, info) };
    }
}

/// Replaces `dev`'s function table when the run is validated or the plant needs it. Call before the frontend takes
/// `dev`; once per process.
pub fn arm(dev: &mut Device, plant: Option<Plant>, validated: bool) -> Result<(), &'static str> {
    if !validated && !matches!(plant, Some(Plant::SkipAliasBarrier | Plant::QfotDropRelease)) {
        return Ok(());
    }
    let gdpa = dev.instance.fp_v1_0().get_device_proc_addr;
    let handle = dev.device.handle();
    // SAFETY: a live device of this instance and a NUL-terminated name.
    let get = move |name: *const c_char| unsafe { gdpa(handle, name) };
    let find = |name: &CStr| get(name.as_ptr()).ok_or("device function missing");
    let (b, p) = (find(c"vkBeginCommandBuffer")?, find(c"vkCmdPipelineBarrier2")?);
    let (s, w) = (find(c"vkQueueBindSparse")?, find(c"vkWaitSemaphores")?);
    let q = find(c"vkQueueSubmit2")?;
    // SAFETY: the loader returned these under exactly these names, so each has that command's signature.
    let originals = unsafe {
        Originals {
            begin: std::mem::transmute::<Raw, vk::PFN_vkBeginCommandBuffer>(b),
            barrier: std::mem::transmute::<Raw, vk::PFN_vkCmdPipelineBarrier2>(p),
            bind: std::mem::transmute::<Raw, vk::PFN_vkQueueBindSparse>(s),
            wait: std::mem::transmute::<Raw, vk::PFN_vkWaitSemaphores>(w),
            submit: std::mem::transmute::<Raw, vk::PFN_vkQueueSubmit2>(q),
            device: handle,
        }
    };
    ORIGINALS.set(originals).map_err(|_| "a planted device is already armed")?;
    SKIP_ALIAS.store(plant == Some(Plant::SkipAliasBarrier), Ordering::Relaxed);
    DROP_RELEASE.store(plant == Some(Plant::QfotDropRelease), Ordering::Relaxed);
    SETTLE_BINDS.store(validated, Ordering::Relaxed);
    PLACED.store(0, Ordering::Relaxed);
    let load = move |name: &CStr| -> *const std::ffi::c_void {
        if name == c"vkBeginCommandBuffer" {
            begin as vk::PFN_vkBeginCommandBuffer as *const _
        } else if name == c"vkCmdPipelineBarrier2" {
            barrier as vk::PFN_vkCmdPipelineBarrier2 as *const _
        } else if name == c"vkQueueBindSparse" {
            bind as vk::PFN_vkQueueBindSparse as *const _
        } else if name == c"vkQueueSubmit2" {
            submit as vk::PFN_vkQueueSubmit2 as *const _
        } else {
            get(name.as_ptr()).map_or(std::ptr::null(), |f| f as *const _)
        }
    };
    // SAFETY: the same device handle; every entry is the loader's own except the four forwarding wrappers above.
    dev.device = unsafe { ash::Device::load_with(load, handle) };
    Ok(())
}
