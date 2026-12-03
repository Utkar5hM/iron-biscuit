//! The harness's device shim: it hands the frontend a device whose function table forwards to the loader's, except
//! for the commands below. It is installed only for validated runs and the two plants that act on Vulkan commands;
//! the production (layers-off) runs use the loader's table untouched and never wait on the host.
//!
//! It also feeds the independent causal trackers (`causal.rs`: cross-alias order and descriptor identity in flight):
//! sparse binds, buffer copies, push descriptors (`vkCmdPushDescriptorSetKHR`), heap descriptor writes
//! (`vkWriteResourceDescriptorsEXT`), timeline queries and submissions, each observed as the runtime issued it.
//!
//! Validation-only bind settling (`--validate`): synchronization validation does not model signals of sparse binds
//! (`vkQueueBindSparse`), so a batch that waits a bind epoch would stay unresolved in its model together with every
//! batch ordered after it, and hazards would go unreported [M] (Stage 7C). Each bind is followed by a host wait on the
//! exact timeline values it signals; a later `vkQueueSubmit2` wait on one of those semaphores is removed only when
//! its value is at or below a value already reached on the host, so execution order is unchanged. A bind wait that
//! does not complete is counted and fails the run instead of being stripped.
//!
//! Plants, each dropping exactly the barrier under test:
//! - `--plant-skip-alias-barrier`: the owner's per-queue alias barrier buffer (`Submitter::prepare_segments`, the
//!   only buffer begun with `SIMULTANEOUS_USE`) records nothing, so a flagged segment starts with no barrier;
//! - `--plant-qfot-drop-release`: every release half (a barrier between two families whose destination stage is
//!   `NONE`) is not recorded; its acquire and its semaphore wait stay.
//!
//! Causal alias detector (every shimmed run, clean or planted). Synchronization validation does not detect hazards
//! of aliased memory and has no dedicated support for sparse resources [A] (Khronos `Vulkan-ValidationLayers`
//! `docs/syncval_usage.md`, Known Limitations, read 2026-12-03), so a cross-alias write then read in the sparse window
//! is invisible to it. The shim counts the barriers that actually reach the driver per command buffer since its
//! last begin. An alias barrier buffer is placed only before a segment whose head the tracker flagged as a cross-alias
//! hazard (spec 19 D3). It is an unordered hazard when that buffer reaches the queue with no barrier in it, and no
//! command buffer between the batch-leading buffer (the owner's `pre`, which ends with a full barrier) and it
//! carried a barrier either: the flagged head then runs unordered against every command since the batch started. A
//! flagged head right after `pre` is excluded (its conflict is with an earlier batch, which `pre` orders).

use crate::causal;
use crate::cli::Plant;
use ash::vk;
use ash::vk::Handle;
use biscuit_gpu::{Device, ext};
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

type Raw = unsafe extern "system" fn();

struct Originals {
    begin: vk::PFN_vkBeginCommandBuffer,
    barrier: vk::PFN_vkCmdPipelineBarrier2,
    bind: vk::PFN_vkQueueBindSparse,
    wait: vk::PFN_vkWaitSemaphores,
    submit: vk::PFN_vkQueueSubmit2,
    copy: vk::PFN_vkCmdCopyBuffer,
    counter: vk::PFN_vkGetSemaphoreCounterValue,
    gdpa: vk::PFN_vkGetDeviceProcAddr,
    device: vk::Device,
}

type PushSet = vk::PFN_vkCmdPushDescriptorSetKHR;
type WriteResources = unsafe extern "system" fn(vk::Device, u32, *const ext::ResourceDescriptorInfo, *const ext::HostAddressRange) -> vk::Result;

static PUSH: OnceLock<PushSet> = OnceLock::new();
static WRITE: OnceLock<WriteResources> = OnceLock::new();

static ORIGINALS: OnceLock<Originals> = OnceLock::new();
static SKIP_ALIAS: AtomicBool = AtomicBool::new(false);
static DROP_RELEASE: AtomicBool = AtomicBool::new(false);
static SETTLE_BINDS: AtomicBool = AtomicBool::new(false);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static PLACED: AtomicU64 = AtomicU64::new(0);
static HAZARDS: AtomicU64 = AtomicU64::new(0);
static BINDS: AtomicU64 = AtomicU64::new(0);
static BIND_FAILS: AtomicU64 = AtomicU64::new(0);
/// Alias barrier buffers (begun with `SIMULTANEOUS_USE`; owner thread only, never on a recording path).
static ALIAS_BUFFERS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Per bind semaphore, the highest value reached on the host.
static SETTLED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Longest host wait for one bind signal.
const BIND_NS: u64 = 10_000_000_000;

/// Barriers forwarded per command buffer since its last begin: an open-addressed table of atomics, so the recording
/// threads' `vkBeginCommandBuffer` and `vkCmdPipelineBarrier2` never allocate (the allocation probe counts them).
const MARKS: usize = 8192;
static KEYS: [AtomicU64; MARKS] = [const { AtomicU64::new(0) }; MARKS];
static COUNTS: [AtomicU32; MARKS] = [const { AtomicU32::new(0) }; MARKS];
/// Set when the table is full: the detector's counts are then unknown and the run fails.
static OVERFLOW: AtomicBool = AtomicBool::new(false);

fn mark(cb: u64) -> Option<&'static AtomicU32> {
    let start = (cb.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 51) as usize % MARKS;
    for k in 0..MARKS {
        let i = (start + k) % MARKS;
        match KEYS[i].compare_exchange(0, cb, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(&COUNTS[i]),
            Err(found) if found == cb => return Some(&COUNTS[i]),
            Err(_) => {}
        }
    }
    OVERFLOW.store(true, Ordering::Relaxed);
    None
}

fn forwarded(cb: u64) -> u32 {
    mark(cb).map_or(0, |c| c.load(Ordering::Acquire))
}

/// Sparse bind batches whose signals were host-waited, and those whose wait did not complete.
pub fn settled() -> (u64, u64) {
    (BINDS.load(Ordering::Relaxed), BIND_FAILS.load(Ordering::Relaxed))
}

/// Times a submission carried an alias barrier buffer (the owner's segment barriers, spec 19 D3).
pub fn placed() -> u64 {
    PLACED.load(Ordering::Relaxed)
}

/// Barriers not recorded since [`arm`].
pub fn dropped() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Unordered cross-alias heads seen by the causal detector; `None` when its table overflowed (unknown).
pub fn hazards() -> Option<u64> {
    (!OVERFLOW.load(Ordering::Relaxed)).then(|| HAZARDS.load(Ordering::Relaxed))
}

/// The causal detector over one submit info's command buffers (see the module notes).
fn detect(cbs: &[u64], alias: &[u64]) {
    for (i, cb) in cbs.iter().enumerate() {
        if !alias.contains(cb) {
            continue;
        }
        PLACED.fetch_add(1, Ordering::Relaxed);
        if i >= 2 && forwarded(*cb) == 0 && cbs[1..i].iter().all(|&c| forwarded(c) == 0) {
            HAZARDS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

unsafe extern "system" fn submit(queue: vk::Queue, n: u32, infos: *const vk::SubmitInfo2<'_>, fence: vk::Fence) -> vk::Result {
    let Some(o) = ORIGINALS.get() else { return vk::Result::ERROR_UNKNOWN };
    if n == 0 {
        // SAFETY: the caller's own arguments.
        return unsafe { (o.submit)(queue, n, infos, fence) };
    }
    // SAFETY: the Vulkan contract: `n` readable submit infos.
    let infos = unsafe { std::slice::from_raw_parts(infos, n as usize) };
    for i in infos {
        // SAFETY: as above: a non-empty info's first command buffer.
        let leading = i.command_buffer_info_count > 0 && forwarded(unsafe { (*i.p_command_buffer_infos).command_buffer }.as_raw()) > 0;
        // The runtime's own waits, before any settled bind wait is removed below.
        // SAFETY: as above.
        unsafe { causal::submitted(queue, i, leading) };
    }
    {
        let alias = ALIAS_BUFFERS.lock().unwrap_or_else(PoisonError::into_inner);
        for i in infos {
            // SAFETY: as above: each info's command buffer array holds its count of entries.
            let cbs: Vec<u64> = (0..i.command_buffer_info_count as usize).map(|k| unsafe { *i.p_command_buffer_infos.add(k) }.command_buffer.as_raw()).collect();
            detect(&cbs, &alias);
        }
    }
    let settled = SETTLED.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let reached = |w: &vk::SemaphoreSubmitInfo<'_>| settled.iter().any(|&(s, v)| s == w.semaphore.as_raw() && w.value <= v);
    let waits: Vec<Vec<vk::SemaphoreSubmitInfo<'_>>> = infos
        .iter()
        .map(|i| {
            // SAFETY: as above: each info's wait array holds its count of entries.
            let all = (0..i.wait_semaphore_info_count as usize).map(|k| unsafe { *i.p_wait_semaphore_infos.add(k) });
            all.filter(|w| !reached(w)).collect()
        })
        .collect();
    let patched: Vec<vk::SubmitInfo2<'_>> = infos.iter().zip(&waits).map(|(i, w)| vk::SubmitInfo2 { wait_semaphore_info_count: w.len() as u32, p_wait_semaphore_infos: w.as_ptr(), ..*i }).collect();
    // SAFETY: the caller's infos with only already-reached waits removed; `waits` and `patched` outlive the call.
    unsafe { (o.submit)(queue, n, patched.as_ptr(), fence) }
}

unsafe extern "system" fn bind(queue: vk::Queue, n: u32, infos: *const vk::BindSparseInfo<'_>, fence: vk::Fence) -> vk::Result {
    let Some(o) = ORIGINALS.get() else { return vk::Result::ERROR_UNKNOWN };
    // SAFETY: the caller's own arguments.
    let r = unsafe { (o.bind)(queue, n, infos, fence) };
    if r != vk::Result::SUCCESS {
        return r;
    }
    for k in 0..n as usize {
        // SAFETY: the Vulkan contract: `n` readable bind infos.
        unsafe { causal::bound(&*infos.add(k)) };
    }
    if !SETTLE_BINDS.load(Ordering::Relaxed) {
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
                if unsafe { (o.wait)(o.device, &wait, BIND_NS) } != vk::Result::SUCCESS {
                    BIND_FAILS.fetch_add(1, Ordering::Relaxed);
                } else {
                    BINDS.fetch_add(1, Ordering::Relaxed);
                    let mut seen = SETTLED.lock().unwrap_or_else(PoisonError::into_inner);
                    for j in 0..count as usize {
                        // SAFETY: as above: `count` signal semaphores and values.
                        let (raw, value) = unsafe { ((*info.p_signal_semaphores.add(j)).as_raw(), *t.p_signal_semaphore_values.add(j)) };
                        match seen.iter_mut().find(|e| e.0 == raw) {
                            Some(e) => e.1 = e.1.max(value),
                            None => seen.push((raw, value)),
                        }
                    }
                }
            }
            next = s.p_next;
        }
    }
    r
}

unsafe extern "system" fn begin(cb: vk::CommandBuffer, info: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
    // SAFETY: the Vulkan contract: a readable begin info.
    if unsafe { info.as_ref() }.is_some_and(|i| i.flags.contains(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)) {
        ALIAS_BUFFERS.lock().unwrap_or_else(PoisonError::into_inner).push(cb.as_raw());
    }
    if let Some(c) = mark(cb.as_raw()) {
        c.store(0, Ordering::Release);
    }
    causal::begin_commands(cb);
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
        if let Some(c) = mark(cb.as_raw()) {
            c.fetch_add(1, Ordering::AcqRel);
        }
        // SAFETY: the caller's own arguments.
        unsafe { (o.barrier)(cb, info) };
    }
}

unsafe extern "system" fn copy(cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, n: u32, regions: *const vk::BufferCopy) {
    if n > 0 {
        // SAFETY: the Vulkan contract: `n` readable regions.
        causal::copy(cb, src, dst, unsafe { std::slice::from_raw_parts(regions, n as usize) });
    }
    if let Some(o) = ORIGINALS.get() {
        // SAFETY: the caller's own arguments.
        unsafe { (o.copy)(cb, src, dst, n, regions) };
    }
}

unsafe extern "system" fn counter(device: vk::Device, semaphore: vk::Semaphore, value: *mut u64) -> vk::Result {
    let Some(o) = ORIGINALS.get() else { return vk::Result::ERROR_UNKNOWN };
    // SAFETY: the caller's own arguments.
    let r = unsafe { (o.counter)(device, semaphore, value) };
    if r == vk::Result::SUCCESS {
        // SAFETY: the successful query wrote `value`.
        causal::observed(semaphore, unsafe { *value });
    }
    r
}

unsafe extern "system" fn push_set(cb: vk::CommandBuffer, point: vk::PipelineBindPoint, layout: vk::PipelineLayout, set: u32, n: u32, writes: *const vk::WriteDescriptorSet<'_>) {
    for k in 0..n as usize {
        // SAFETY: the Vulkan contract: `n` readable writes.
        let w = unsafe { &*writes.add(k) };
        if w.descriptor_type == vk::DescriptorType::STORAGE_BUFFER && !w.p_buffer_info.is_null() {
            for j in 0..w.descriptor_count as usize {
                // SAFETY: as above: a buffer write holds `descriptor_count` buffer infos.
                let b = unsafe { *w.p_buffer_info.add(j) };
                causal::pushed(cb, b.buffer, b.offset);
            }
        }
    }
    if let Some(f) = PUSH.get() {
        // SAFETY: the caller's own arguments.
        unsafe { f(cb, point, layout, set, n, writes) };
    }
}

unsafe extern "system" fn write_resources(device: vk::Device, n: u32, infos: *const ext::ResourceDescriptorInfo, ranges: *const ext::HostAddressRange) -> vk::Result {
    let Some(f) = WRITE.get() else { return vk::Result::ERROR_UNKNOWN };
    // SAFETY: the caller's own arguments.
    let r = unsafe { f(device, n, infos, ranges) };
    if r == vk::Result::SUCCESS {
        for k in 0..n as usize {
            // SAFETY: the command's contract: `n` readable destination ranges.
            causal::descriptor_written(unsafe { (*ranges.add(k)).address } as u64);
        }
    }
    r
}

/// `vkGetDeviceProcAddr` as `ash` calls it to build the push-descriptor table: the wrapper for the one command.
unsafe extern "system" fn proc_addr(device: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: a NUL-terminated command name.
    if unsafe { CStr::from_ptr(name) } == c"vkCmdPushDescriptorSetKHR" {
        // SAFETY: the caller casts this back to the named command's signature, which `push_set` has.
        return Some(unsafe { std::mem::transmute::<PushSet, Raw>(push_set) });
    }
    // SAFETY: the loader's own resolver with the caller's arguments.
    ORIGINALS.get().and_then(|o| unsafe { (o.gdpa)(device, name) })
}

/// Routes the descriptor commands of both backends through the shim.
fn wrap_descriptors(dev: &mut Device, find: impl Fn(&CStr) -> Result<Raw, &'static str>) -> Result<(), &'static str> {
    if dev.push_descriptor.is_some() {
        // SAFETY: the loader returned it under exactly this name.
        let real = unsafe { std::mem::transmute::<Raw, PushSet>(find(c"vkCmdPushDescriptorSetKHR")?) };
        PUSH.set(real).map_err(|_| "a planted device is already armed")?;
        // SAFETY: only `vkGetDeviceProcAddr` is resolved through this table, and nothing else of it is ever called
        // (`ash` fills the unresolved entries with stubs that panic).
        let table = unsafe {
            ash::Instance::load_with(
                |name| if name == c"vkGetDeviceProcAddr" { proc_addr as vk::PFN_vkGetDeviceProcAddr as *const _ } else { std::ptr::null() },
                dev.instance.handle(),
            )
        };
        dev.push_descriptor = Some(ash::khr::push_descriptor::Device::new(&table, &dev.device));
    }
    if let Some(fns) = dev.heap_fns.as_mut() {
        WRITE.set(fns.write_resource_descriptors).map_err(|_| "a planted device is already armed")?;
        fns.write_resource_descriptors = write_resources;
    }
    Ok(())
}

/// Replaces `dev`'s function table when the run is validated or the plant acts on Vulkan commands. Call before the
/// frontend takes `dev`; once per process. Returns whether the shim is installed.
pub fn arm(dev: &mut Device, plant: Option<Plant>, validated: bool) -> Result<bool, &'static str> {
    if !validated && !matches!(plant, Some(Plant::SkipAliasBarrier | Plant::QfotDropRelease)) {
        return Ok(false);
    }
    let gdpa = dev.instance.fp_v1_0().get_device_proc_addr;
    let handle = dev.device.handle();
    // SAFETY: a live device of this instance and a NUL-terminated name.
    let get = move |name: *const c_char| unsafe { gdpa(handle, name) };
    let find = |name: &CStr| get(name.as_ptr()).ok_or("device function missing");
    let (b, p) = (find(c"vkBeginCommandBuffer")?, find(c"vkCmdPipelineBarrier2")?);
    let (s, w) = (find(c"vkQueueBindSparse")?, find(c"vkWaitSemaphores")?);
    let q = find(c"vkQueueSubmit2")?;
    let (c, v) = (find(c"vkCmdCopyBuffer")?, find(c"vkGetSemaphoreCounterValue")?);
    // SAFETY: the loader returned these under exactly these names, so each has that command's signature.
    let originals = unsafe {
        Originals {
            begin: std::mem::transmute::<Raw, vk::PFN_vkBeginCommandBuffer>(b),
            barrier: std::mem::transmute::<Raw, vk::PFN_vkCmdPipelineBarrier2>(p),
            bind: std::mem::transmute::<Raw, vk::PFN_vkQueueBindSparse>(s),
            wait: std::mem::transmute::<Raw, vk::PFN_vkWaitSemaphores>(w),
            submit: std::mem::transmute::<Raw, vk::PFN_vkQueueSubmit2>(q),
            copy: std::mem::transmute::<Raw, vk::PFN_vkCmdCopyBuffer>(c),
            counter: std::mem::transmute::<Raw, vk::PFN_vkGetSemaphoreCounterValue>(v),
            gdpa,
            device: handle,
        }
    };
    ORIGINALS.set(originals).map_err(|_| "a planted device is already armed")?;
    SKIP_ALIAS.store(plant == Some(Plant::SkipAliasBarrier), Ordering::Relaxed);
    DROP_RELEASE.store(plant == Some(Plant::QfotDropRelease), Ordering::Relaxed);
    SETTLE_BINDS.store(validated, Ordering::Relaxed);
    let load = move |name: &CStr| -> *const std::ffi::c_void {
        if name == c"vkBeginCommandBuffer" {
            begin as vk::PFN_vkBeginCommandBuffer as *const _
        } else if name == c"vkCmdPipelineBarrier2" {
            barrier as vk::PFN_vkCmdPipelineBarrier2 as *const _
        } else if name == c"vkQueueBindSparse" {
            bind as vk::PFN_vkQueueBindSparse as *const _
        } else if name == c"vkQueueSubmit2" {
            submit as vk::PFN_vkQueueSubmit2 as *const _
        } else if name == c"vkCmdCopyBuffer" {
            copy as vk::PFN_vkCmdCopyBuffer as *const _
        } else if name == c"vkGetSemaphoreCounterValue" {
            counter as vk::PFN_vkGetSemaphoreCounterValue as *const _
        } else {
            get(name.as_ptr()).map_or(std::ptr::null(), |f| f as *const _)
        }
    };
    // SAFETY: the same device handle; every entry is the loader's own except the forwarding wrappers above.
    dev.device = unsafe { ash::Device::load_with(load, handle) };
    wrap_descriptors(dev, find)?;
    Ok(true)
}
