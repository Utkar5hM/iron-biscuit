//! Spec 24 H0 items 2 to 4: a harness device-table shim (the `gputime.rs` technique, no production counter). It counts
//! the calls of a steady-state window to the five object-creating commands of [`COUNTED`], times every
//! `vkCreateShaderModule` and `vkCreate*Pipelines` call for the cold PSO split, and samples `VK_EXT_memory_budget`
//! heap usage once per frame. The window opens after frame [`window_from`] and closes when the guest returns.
//!
//! Armed last: the table it installs keeps every hook an earlier shim installed ([`KEPT`]) and forwards its own
//! commands through the table it replaces.

use ash::vk;
use biscuit_gpu::Device;
use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

/// The counted commands, in report order.
pub const COUNTED: [&str; 5] = ["vkAllocateMemory", "vkCreateBuffer", "vkCreateImage", "vkAllocateCommandBuffers", "vkCreateDescriptorPool"];
/// Commands an earlier shim (`plant.rs`, `gputime.rs`) may hook: taken from the replaced table, not the loader.
const KEPT: [&CStr; 7] =
    [c"vkQueueSubmit2", c"vkBeginCommandBuffer", c"vkCmdPipelineBarrier2", c"vkQueueBindSparse", c"vkCmdCopyBuffer", c"vkGetSemaphoreCounterValue", c"vkWaitSemaphores"];

struct Fwd {
    allocate_memory: vk::PFN_vkAllocateMemory,
    create_buffer: vk::PFN_vkCreateBuffer,
    create_image: vk::PFN_vkCreateImage,
    allocate_command_buffers: vk::PFN_vkAllocateCommandBuffers,
    create_descriptor_pool: vk::PFN_vkCreateDescriptorPool,
    create_shader_module: vk::PFN_vkCreateShaderModule,
    create_graphics_pipelines: vk::PFN_vkCreateGraphicsPipelines,
    create_compute_pipelines: vk::PFN_vkCreateComputePipelines,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    budget: bool,
}

static FWD: OnceLock<Fwd> = OnceLock::new();
static WINDOW: AtomicBool = AtomicBool::new(false);
static FROM: AtomicU32 = AtomicU32::new(u32::MAX);
static TOTAL: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static STEADY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// `vkCreateShaderModule`, `vkCreate*Pipelines`: calls and wall nanoseconds.
static MODULES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PIPELINES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Per-heap peak usage, the budget at that peak, and the usage at the window's first frame.
static PEAK: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());

/// What the shim saw.
pub struct Counts {
    /// Calls per [`COUNTED`] command over the whole run and inside the window.
    pub total: [u64; 5],
    pub steady: [u64; 5],
    /// The first frame of the window.
    pub from: u32,
    /// (calls, ns) of `vkCreateShaderModule` and of `vkCreate*Pipelines`.
    pub modules: (u64, u64),
    pub pipelines: (u64, u64),
    /// Per heap: peak usage, its budget, usage when the window opened (`VK_EXT_memory_budget`; empty without it).
    pub heaps: Vec<(u64, u64, u64)>,
}

/// The first frame counted: frame 200 of a long run (spec 24 E7), the second half of a shorter one.
pub fn window_from(frames: u32) -> u32 {
    if frames >= 400 { 200 } else { frames / 2 }
}

fn bump(i: usize) {
    TOTAL[i].fetch_add(1, Ordering::Relaxed);
    if WINDOW.load(Ordering::Relaxed) {
        STEADY[i].fetch_add(1, Ordering::Relaxed);
    }
}

fn timed(slot: &[AtomicU64; 2], f: impl FnOnce() -> vk::Result) -> vk::Result {
    let from = Instant::now();
    let r = f();
    slot[0].fetch_add(1, Ordering::Relaxed);
    slot[1].fetch_add(from.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

/// Installs the shim on `dev` (after any other shim); `frames` sets the window.
pub fn arm(dev: &mut Device, frames: u32) -> Result<(), &'static str> {
    let old = dev.device.clone();
    let gdpa = dev.instance.fp_v1_0().get_device_proc_addr;
    let handle = old.handle();
    // SAFETY: a live device of this instance and a NUL-terminated name.
    let get = move |name: &CStr| unsafe { gdpa(handle, name.as_ptr()) };
    // SAFETY: a physical device of this instance.
    let exts = unsafe { dev.instance.enumerate_device_extension_properties(dev.physical) }.unwrap_or_default();
    let budget = exts.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
    let (v0, v1, v3) = (old.fp_v1_0(), old.fp_v1_2(), old.fp_v1_3());
    let fwd = Fwd {
        allocate_memory: v0.allocate_memory,
        create_buffer: v0.create_buffer,
        create_image: v0.create_image,
        allocate_command_buffers: v0.allocate_command_buffers,
        create_descriptor_pool: v0.create_descriptor_pool,
        create_shader_module: v0.create_shader_module,
        create_graphics_pipelines: v0.create_graphics_pipelines,
        create_compute_pipelines: v0.create_compute_pipelines,
        instance: dev.instance.clone(),
        physical: dev.physical,
        budget,
    };
    FWD.set(fwd).map_err(|_| "the counting shim is already armed")?;
    FROM.store(window_from(frames), Ordering::Relaxed);
    let kept: [*const c_void; 7] = [
        v3.queue_submit2 as *const _,
        v0.begin_command_buffer as *const _,
        v3.cmd_pipeline_barrier2 as *const _,
        v0.queue_bind_sparse as *const _,
        v0.cmd_copy_buffer as *const _,
        v1.get_semaphore_counter_value as *const _,
        v1.wait_semaphores as *const _,
    ];
    let load = move |name: &CStr| -> *const c_void {
        if let Some(i) = KEPT.iter().position(|k| *k == name) {
            return kept[i];
        }
        let hook: *const c_void = match name.to_bytes() {
            b"vkAllocateMemory" => allocate_memory as vk::PFN_vkAllocateMemory as *const _,
            b"vkCreateBuffer" => create_buffer as vk::PFN_vkCreateBuffer as *const _,
            b"vkCreateImage" => create_image as vk::PFN_vkCreateImage as *const _,
            b"vkAllocateCommandBuffers" => allocate_command_buffers as vk::PFN_vkAllocateCommandBuffers as *const _,
            b"vkCreateDescriptorPool" => create_descriptor_pool as vk::PFN_vkCreateDescriptorPool as *const _,
            b"vkCreateShaderModule" => create_shader_module as vk::PFN_vkCreateShaderModule as *const _,
            b"vkCreateGraphicsPipelines" => create_graphics_pipelines as vk::PFN_vkCreateGraphicsPipelines as *const _,
            b"vkCreateComputePipelines" => create_compute_pipelines as vk::PFN_vkCreateComputePipelines as *const _,
            _ => return get(name).map_or(std::ptr::null(), |f| f as *const _),
        };
        hook
    };
    // SAFETY: the same device handle; every entry is the replaced table's or the loader's, except the forwarding hooks.
    dev.device = unsafe { ash::Device::load_with(load, handle) };
    Ok(())
}

/// Frame `n` finished: opens the window at [`window_from`] and samples the memory budget.
pub fn frame(n: u32) {
    let Some(f) = FWD.get() else { return };
    let opens = n + 1 == FROM.load(Ordering::Relaxed);
    if opens {
        WINDOW.store(true, Ordering::Relaxed);
    }
    if !f.budget {
        return;
    }
    let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
    // SAFETY: a live physical device that supports `VK_EXT_memory_budget`.
    unsafe { f.instance.get_physical_device_memory_properties2(f.physical, &mut p) };
    let heaps = p.memory_properties.memory_heap_count as usize;
    let mut peak = PEAK.lock().unwrap_or_else(PoisonError::into_inner);
    peak.resize(heaps, (0, 0, 0));
    for (i, e) in peak.iter_mut().enumerate() {
        let (usage, budget) = (b.heap_usage[i], b.heap_budget[i]);
        if usage > e.0 {
            (e.0, e.1) = (usage, budget);
        }
        if opens {
            e.2 = usage;
        }
    }
}

/// Closes the window (the guest returned). `None` when the shim was never armed.
pub fn finish() -> Option<Counts> {
    FWD.get()?;
    WINDOW.store(false, Ordering::Relaxed);
    let load = |a: &[AtomicU64; 5]| a.each_ref().map(|c| c.load(Ordering::Relaxed));
    let pair = |a: &[AtomicU64; 2]| (a[0].load(Ordering::Relaxed), a[1].load(Ordering::Relaxed));
    Some(Counts {
        total: load(&TOTAL),
        steady: load(&STEADY),
        from: FROM.load(Ordering::Relaxed),
        modules: pair(&MODULES),
        pipelines: pair(&PIPELINES),
        heaps: PEAK.lock().unwrap_or_else(PoisonError::into_inner).clone(),
    })
}

fn fwd() -> &'static Fwd {
    // Hooks are reachable only through the table `arm` installs after setting `FWD`.
    FWD.get().unwrap_or_else(|| std::process::abort())
}

unsafe extern "system" fn allocate_memory(d: vk::Device, i: *const vk::MemoryAllocateInfo<'_>, a: *const vk::AllocationCallbacks<'_>, m: *mut vk::DeviceMemory) -> vk::Result {
    bump(0);
    // SAFETY: the caller's own arguments, forwarded.
    unsafe { (fwd().allocate_memory)(d, i, a, m) }
}

unsafe extern "system" fn create_buffer(d: vk::Device, i: *const vk::BufferCreateInfo<'_>, a: *const vk::AllocationCallbacks<'_>, b: *mut vk::Buffer) -> vk::Result {
    bump(1);
    // SAFETY: as above.
    unsafe { (fwd().create_buffer)(d, i, a, b) }
}

unsafe extern "system" fn create_image(d: vk::Device, i: *const vk::ImageCreateInfo<'_>, a: *const vk::AllocationCallbacks<'_>, m: *mut vk::Image) -> vk::Result {
    bump(2);
    // SAFETY: as above.
    unsafe { (fwd().create_image)(d, i, a, m) }
}

unsafe extern "system" fn allocate_command_buffers(d: vk::Device, i: *const vk::CommandBufferAllocateInfo<'_>, c: *mut vk::CommandBuffer) -> vk::Result {
    bump(3);
    // SAFETY: as above.
    unsafe { (fwd().allocate_command_buffers)(d, i, c) }
}

unsafe extern "system" fn create_descriptor_pool(d: vk::Device, i: *const vk::DescriptorPoolCreateInfo<'_>, a: *const vk::AllocationCallbacks<'_>, p: *mut vk::DescriptorPool) -> vk::Result {
    bump(4);
    // SAFETY: as above.
    unsafe { (fwd().create_descriptor_pool)(d, i, a, p) }
}

unsafe extern "system" fn create_shader_module(d: vk::Device, i: *const vk::ShaderModuleCreateInfo<'_>, a: *const vk::AllocationCallbacks<'_>, m: *mut vk::ShaderModule) -> vk::Result {
    // SAFETY: as above.
    timed(&MODULES, || unsafe { (fwd().create_shader_module)(d, i, a, m) })
}

unsafe extern "system" fn create_graphics_pipelines(
    d: vk::Device,
    c: vk::PipelineCache,
    n: u32,
    i: *const vk::GraphicsPipelineCreateInfo<'_>,
    a: *const vk::AllocationCallbacks<'_>,
    p: *mut vk::Pipeline,
) -> vk::Result {
    // SAFETY: as above.
    timed(&PIPELINES, || unsafe { (fwd().create_graphics_pipelines)(d, c, n, i, a, p) })
}

unsafe extern "system" fn create_compute_pipelines(
    d: vk::Device,
    c: vk::PipelineCache,
    n: u32,
    i: *const vk::ComputePipelineCreateInfo<'_>,
    a: *const vk::AllocationCallbacks<'_>,
    p: *mut vk::Pipeline,
) -> vk::Result {
    // SAFETY: as above.
    timed(&PIPELINES, || unsafe { (fwd().create_compute_pipelines)(d, c, n, i, a, p) })
}

