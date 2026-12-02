//! Device, probe compute shader and timing helpers shared by E9, E10 and the ring check.
//!
//! Every choice here comes from a capability query (memory property flags, extensions, queue flags), never from
//! a device name, vendor or index. The probe waits on fences freely: it is an experiment runner, not runtime code.

use crate::Res;
use crate::vk::Vk;
use ash::vk;
use std::ffi::c_void;

/// Memory property flags.
pub type Flags = vk::MemoryPropertyFlags;

/// Threads per workgroup in the probe shader.
const LOCAL: u32 = 256;
/// Workgroups per dispatch.
const GROUPS: u32 = 512;
/// Accumulator bytes per slot: each thread leaves one 16-byte XOR.
pub const ACC_SLOT: u64 = (GROUPS * LOCAL) as u64 * 16;
/// Accumulator slots (frames in flight in the ring check).
pub const ACC_SLOTS: u64 = 4;
/// Random reads or atomics per thread in modes 2 and 3.
pub const RAND_PER_THREAD: u64 = 64;
/// Random reads or atomics per dispatch in modes 2 and 3.
pub const RAND_OPS: u64 = (GROUPS * LOCAL) as u64 * RAND_PER_THREAD;

/// Mode 0 XOR-reads `count` 16-byte elements from `src` into one uvec4 per thread at `dst`; mode 1 writes a
/// formula pattern (see [`formula_xor`]) to `count` elements at `dst`. Modes 2 and 3 treat `src` as `count` u32
/// words (`count` a power of two): mode 2 does [`RAND_PER_THREAD`] hashed random reads per thread (XOR into
/// `dst`), mode 3 does as many `atomicAdd(.., 1)` at hashed random words. All use raw device addresses.
const SHADER: &str = r#"#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Words { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Ints { uint v[]; };
layout(push_constant) uniform Push { Words src; Words dst; uint count; uint mode; } pc;
uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
void main() {
    uint stride = gl_NumWorkGroups.x * 256u;
    uint gid = gl_GlobalInvocationID.x;
    if (pc.mode == 0u) {
        uvec4 acc = uvec4(0u);
        for (uint i = gid; i < pc.count; i += stride) acc ^= pc.src.v[i];
        pc.dst.v[gid] = acc;
    } else if (pc.mode == 1u) {
        for (uint i = gid; i < pc.count; i += stride)
            pc.dst.v[i] = uvec4(i, i ^ 0x5a5a5a5au, ~i, i * 2654435761u);
    } else {
        Ints w = Ints(uint64_t(pc.src));
        uint mask = pc.count - 1u;
        uint acc = 0u;
        for (uint j = 0u; j < 64u; j++) {
            uint idx = hash(gid * 64u + j) & mask;
            if (pc.mode == 2u) acc ^= w.v[idx]; else atomicAdd(w.v[idx], 1u);
        }
        if (pc.mode == 2u) pc.dst.v[gid] = uvec4(acc, 0u, 0u, 0u);
    }
}
"#;

/// XOR over the mode-1 pattern of `count` elements, as the CPU expects it.
pub fn formula_xor(count: u32) -> [u32; 4] {
    let mut x = [0u32; 4];
    for i in 0..count {
        x[0] ^= i;
        x[1] ^= i ^ 0x5a5a_5a5a;
        x[2] ^= !i;
        x[3] ^= i.wrapping_mul(2_654_435_761);
    }
    x
}

/// A buffer bound to its own memory, with its device address and, when host-visible, its CPU pointer.
pub struct Buf {
    /// The buffer.
    pub buf: vk::Buffer,
    /// Its memory (allocated or imported).
    pub mem: vk::DeviceMemory,
    /// Buffer device address.
    pub addr: u64,
    /// CPU pointer, null when the memory is not host-visible.
    pub ptr: *mut u8,
    /// Size in bytes.
    pub size: u64,
    /// Memory type index.
    pub ty: u32,
}

/// One logical device with a compute+transfer queue, the probe pipeline and timestamp queries.
pub struct Ctx {
    /// The device.
    pub dev: ash::Device,
    host: Option<ash::ext::external_memory_host::Device>,
    /// The queue used for everything.
    pub queue: vk::Queue,
    /// Memory types and heaps.
    pub mem: vk::PhysicalDeviceMemoryProperties,
    /// `minImportedHostPointerAlignment`, 0 when host import is unsupported.
    pub min_import: u64,
    /// Sparse binding (with buffer residency) is enabled on `queue`.
    pub sparse: bool,
    /// Sparse aliasing is enabled.
    pub aliased: bool,
    /// Command pool (resettable buffers).
    pub pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    qpool: vk::QueryPool,
    tick_ns: f64,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    module: vk::ShaderModule,
    /// Device-side accumulator, `ACC_SLOT * ACC_SLOTS` bytes.
    pub acc: Buf,
    /// Host-readable copy of the accumulator.
    pub rb: Buf,
}

/// Usage given to every probe buffer.
fn usage() -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
}

/// First type in `bits` that has all of `want` and none of `avoid`, trying each preference in order.
pub fn pick(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, prefs: &[(Flags, Flags)]) -> Option<u32> {
    prefs.iter().find_map(|(want, avoid)| {
        mem.memory_types_as_slice()
            .iter()
            .enumerate()
            .find(|(i, t)| bits & (1 << i) != 0 && t.property_flags.contains(*want) && !t.property_flags.intersects(*avoid))
            .map(|(i, _)| i as u32)
    })
}

/// Compiles GLSL with the Vulkan SDK's `glslc` (from `%VULKAN_SDK%\Bin` or `PATH`); the stage comes from the extension of
/// `name` (`.comp`, `.vert`, `.frag`). The result is checked with `spirv-val` when the SDK has it.
pub fn compile_glsl(name: &str, glsl: &str) -> Res<Vec<u32>> {
    let dir = std::env::temp_dir().join(format!("biscuit-vkprobe-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let (src, out) = (dir.join(name), dir.join(format!("{name}.spv")));
    std::fs::write(&src, glsl)?;
    let tool = |t: &str| match std::env::var_os("VULKAN_SDK") {
        Some(sdk) => std::path::Path::new(&sdk).join("Bin").join(t),
        None => t.into(),
    };
    let glslc = tool("glslc");
    let status = std::process::Command::new(&glslc)
        .args(["--target-env=vulkan1.3", "-O"])
        .arg(&src)
        .arg("-o")
        .arg(&out)
        .status()
        .map_err(|e| format!("cannot run {}: {e}", glslc.display()))?;
    if !status.success() {
        return Err(format!("glslc failed on {name}").into());
    }
    if let Ok(val) = std::process::Command::new(tool("spirv-val")).args(["--target-env", "vulkan1.3"]).arg(&out).status() {
        if !val.success() {
            return Err(format!("spirv-val rejected {name}").into());
        }
    }
    let words = ash::util::read_spv(&mut std::io::Cursor::new(std::fs::read(&out)?))?;
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&out);
    Ok(words)
}

impl Ctx {
    /// Creates the device. Requires buffer device address and timeline semaphores; enables host import if present.
    pub fn new(vk: &Vk, pd: vk::PhysicalDevice) -> Res<Self> {
        let inst = &vk.instance;
        let exts = vk.extensions(pd)?;
        let has_import = exts.iter().any(|e| e == "VK_EXT_external_memory_host");
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
        // SAFETY: `pd` belongs to this instance; the chained struct outlives the call.
        unsafe { inst.get_physical_device_features2(pd, &mut feats) };
        let have = feats.features;
        let int64 = have.shader_int64;
        if f12.buffer_device_address == 0 || f12.timeline_semaphore == 0 {
            return Err("device lacks bufferDeviceAddress or timelineSemaphore".into());
        }
        // SAFETY: `pd` belongs to this instance.
        let families = unsafe { inst.get_physical_device_queue_family_properties(pd) };
        let sparse = have.sparse_binding != 0 && have.sparse_residency_buffer != 0;
        let aliased = sparse && have.sparse_residency_aliased != 0;
        let usable = |q: &vk::QueueFamilyProperties| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.timestamp_valid_bits > 0;
        let family = families
            .iter()
            .position(|q| usable(q) && (!sparse || q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)))
            .or_else(|| families.iter().position(usable))
            .ok_or("no compute queue family with timestamps")? as u32;
        let sparse = sparse && families[family as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING);
        let mut min_import = 0;
        let mut props = vk::PhysicalDeviceProperties2::default();
        let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        if has_import {
            props = props.push_next(&mut host_props);
        }
        // SAFETY: as above.
        unsafe { inst.get_physical_device_properties2(pd, &mut props) };
        let tick_ns = f64::from(props.properties.limits.timestamp_period);
        if has_import {
            min_import = host_props.min_imported_host_pointer_alignment;
        }

        let core = vk::PhysicalDeviceFeatures::default()
            .shader_int64(int64 != 0)
            .sparse_binding(sparse)
            .sparse_residency_buffer(sparse)
            .sparse_residency_aliased(aliased && sparse);
        let mut en12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true).timeline_semaphore(true);
        let mut en = vk::PhysicalDeviceFeatures2::default().features(core).push_next(&mut en12);
        let ext_names = [ash::ext::external_memory_host::NAME.as_ptr()];
        let enabled: &[*const std::ffi::c_char] = if has_import { &ext_names } else { &[] };
        let prio = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(enabled).push_next(&mut en);
        // SAFETY: every create-info struct outlives the call; the device is destroyed in `Drop`.
        let dev = unsafe { inst.create_device(pd, &info, None)? };
        let host = has_import.then(|| ash::ext::external_memory_host::Device::new(inst, &dev));
        // SAFETY: queue 0 of `family` was requested.
        let queue = unsafe { dev.get_device_queue(family, 0) };
        // SAFETY: `pd` belongs to this instance.
        let mem = unsafe { inst.get_physical_device_memory_properties(pd) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create infos below; all objects are destroyed in `Drop`.
        let pool = unsafe { dev.create_command_pool(&pool_info, None)? };
        let cb_info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
        // SAFETY: as above.
        let cb = *unsafe { dev.allocate_command_buffers(&cb_info)? }.first().ok_or("no command buffer")?;
        // SAFETY: as above.
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let q_info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
        // SAFETY: as above.
        let qpool = unsafe { dev.create_query_pool(&q_info, None)? };
        let code = compile_glsl("probe.comp", SHADER)?;
        // SAFETY: `code` is SPIR-V produced by glslc.
        let module = unsafe { dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)? };
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(24)];
        // SAFETY: as above.
        let layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)? };
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipe_info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        // SAFETY: as above.
        let pipe = *unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &pipe_info, None) }
            .map_err(|(_, e)| e)?
            .first()
            .ok_or("no pipeline")?;

        let mut ctx = Self {
            dev, host, queue, mem, min_import, sparse, aliased: aliased && sparse, pool, cb, fence, qpool, tick_ns, layout, pipe, module,
            acc: Buf { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), addr: 0, ptr: std::ptr::null_mut(), size: 0, ty: 0 },
            rb: Buf { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), addr: 0, ptr: std::ptr::null_mut(), size: 0, ty: 0 },
        };
        let size = ACC_SLOT * ACC_SLOTS;
        let dl = Flags::DEVICE_LOCAL;
        let hv = Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
        ctx.acc = ctx.alloc(size, &[(dl, Flags::HOST_VISIBLE), (dl, Flags::empty())])?.ok_or("no device-local type")?;
        ctx.rb = ctx.alloc(size, &[(hv | Flags::HOST_CACHED, Flags::empty()), (hv, Flags::empty())])?.ok_or("no host-coherent type")?;
        Ok(ctx)
    }

    /// Allocates a BDA buffer of `size` bytes from the first type matching `prefs`; maps it if host-visible.
    /// `Ok(None)` when no type matches.
    pub fn alloc(&self, size: u64, prefs: &[(Flags, Flags)]) -> Res<Option<Buf>> {
        let info = vk::BufferCreateInfo::default().size(size).usage(usage());
        // SAFETY: valid create info; destroyed on the failure path or by `free`.
        let buf = unsafe { self.dev.create_buffer(&info, None)? };
        // SAFETY: live buffer.
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        let Some(ty) = pick(&self.mem, req.memory_type_bits, prefs) else {
            // SAFETY: unused buffer.
            unsafe { self.dev.destroy_buffer(buf, None) };
            return Ok(None);
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags);
        // SAFETY: valid allocate info.
        let mem = match unsafe { self.dev.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused buffer.
                unsafe { self.dev.destroy_buffer(buf, None) };
                return Err(format!("allocating {} MiB from type {ty}: {e}", size >> 20).into());
            }
        };
        self.finish(buf, mem, size, ty, std::ptr::null_mut())
    }

    /// Imports `size` bytes of host memory at `ptr` (VK_EXT_external_memory_host) as a BDA buffer.
    pub fn import(&self, ptr: *mut u8, size: u64) -> Res<Buf> {
        let host = self.host.as_ref().ok_or("VK_EXT_external_memory_host is not supported")?;
        let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `ptr` is a live host allocation of at least `size` bytes, aligned to `min_import` (caller).
        unsafe { (host.fp().get_memory_host_pointer_properties_ext)(host.device(), handle, ptr.cast::<c_void>().cast_const(), &mut hp) }
            .result()
            .map_err(|e| format!("vkGetMemoryHostPointerPropertiesEXT: {e}"))?;
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
        let info = vk::BufferCreateInfo::default().size(size).usage(usage()).push_next(&mut ext);
        // SAFETY: valid create info.
        let buf = unsafe { self.dev.create_buffer(&info, None)? };
        // SAFETY: live buffer.
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        let bits = req.memory_type_bits & hp.memory_type_bits;
        let Some(ty) = pick(&self.mem, bits, &[(Flags::HOST_CACHED, Flags::empty()), (Flags::empty(), Flags::empty())]) else {
            // SAFETY: unused buffer.
            unsafe { self.dev.destroy_buffer(buf, None) };
            return Err(format!("no common type (buffer 0x{:x}, host pointer 0x{:x})", req.memory_type_bits, hp.memory_type_bits).into());
        };
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(handle).host_pointer(ptr.cast());
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty)
            .push_next(&mut import)
            .push_next(&mut flags);
        // SAFETY: valid allocate info; the host range outlives the import (caller).
        let mem = match unsafe { self.dev.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused buffer.
                unsafe { self.dev.destroy_buffer(buf, None) };
                return Err(format!("import failed: {e}").into());
            }
        };
        self.finish(buf, mem, size, ty, ptr)?.ok_or_else(|| "import bind failed".into())
    }

    /// Binds, maps when host-visible (unless `ptr` is given), and reads the device address.
    fn finish(&self, buf: vk::Buffer, mem: vk::DeviceMemory, size: u64, ty: u32, mut ptr: *mut u8) -> Res<Option<Buf>> {
        // SAFETY: fresh buffer and memory of matching requirements.
        unsafe { self.dev.bind_buffer_memory(buf, mem, 0)? };
        let host_visible = self.mem.memory_types[ty as usize].property_flags.contains(Flags::HOST_VISIBLE);
        if ptr.is_null() && host_visible {
            // SAFETY: host-visible memory, mapped once; freeing unmaps it.
            ptr = unsafe { self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? }.cast();
        }
        // SAFETY: the buffer has SHADER_DEVICE_ADDRESS usage and BDA is enabled.
        let addr = unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        Ok(Some(Buf { buf, mem, addr, ptr, size, ty }))
    }

    /// Destroys a buffer and frees (or releases the import of) its memory. No GPU work may still use it.
    pub fn free(&self, b: Buf) {
        // SAFETY: the caller has waited for all GPU work using `b`.
        unsafe {
            self.dev.destroy_buffer(b.buf, None);
            self.dev.free_memory(b.mem, None);
        }
    }

    /// Records one probe dispatch (`mode` 0 = XOR read, 1 = pattern write).
    pub fn dispatch(&self, cb: vk::CommandBuffer, src: u64, dst: u64, count: u32, mode: u32) {
        let mut push = [0u8; 24];
        push[0..8].copy_from_slice(&src.to_le_bytes());
        push[8..16].copy_from_slice(&dst.to_le_bytes());
        push[16..20].copy_from_slice(&count.to_le_bytes());
        push[20..24].copy_from_slice(&mode.to_le_bytes());
        // SAFETY: `cb` is recording; the pipeline layout declares 24 bytes of compute push constants.
        unsafe {
            self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe);
            self.dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            self.dev.cmd_dispatch(cb, GROUPS, 1, 1);
        }
    }

    /// A global memory barrier.
    pub fn barrier(&self, cb: vk::CommandBuffer, src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags, dst_access: vk::AccessFlags) {
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(dst_access)];
        // SAFETY: `cb` is recording.
        unsafe { self.dev.cmd_pipeline_barrier(cb, src, dst, vk::DependencyFlags::empty(), &mb, &[], &[]) };
    }

    /// Records the accumulator-slot copy to the readback buffer, made visible to the host.
    pub fn copy_slot(&self, cb: vk::CommandBuffer, slot: u64) {
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        self.barrier(cb, all, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
        let region = [vk::BufferCopy::default().src_offset(slot * ACC_SLOT).dst_offset(slot * ACC_SLOT).size(ACC_SLOT)];
        // SAFETY: `cb` is recording; both regions lie inside the buffers.
        unsafe { self.dev.cmd_copy_buffer(cb, self.acc.buf, self.rb.buf, &region) };
        self.barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
    }

    /// XOR-folds readback slot `slot`. Its producing work must have completed.
    pub fn fold_slot(&self, slot: u64) -> [u32; 4] {
        let words = (ACC_SLOT / 4) as usize;
        // SAFETY: `rb` is mapped, coherent, `ACC_SLOT * ACC_SLOTS` bytes, and its writer has completed (caller).
        let s = unsafe { std::slice::from_raw_parts(self.rb.ptr.add((slot * ACC_SLOT) as usize).cast::<u32>(), words) };
        let mut x = [0u32; 4];
        for (i, w) in s.iter().enumerate() {
            x[i & 3] ^= *w;
        }
        x
    }

    /// Runs `timed` between two timestamps, then `after`, submits, waits; returns the GPU time of `timed` in ns.
    pub fn run(&self, timed: impl FnOnce(vk::CommandBuffer), after: impl FnOnce(vk::CommandBuffer)) -> Res<f64> {
        let cb = self.cb;
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        // SAFETY: the pool allows resetting single buffers; the previous submission has completed.
        unsafe {
            self.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
            self.dev.cmd_reset_query_pool(cb, self.qpool, 0, 2);
        }
        self.barrier(cb, all, all, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        // SAFETY: `cb` is recording; queries were reset above.
        unsafe { self.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, self.qpool, 0) };
        timed(cb);
        // SAFETY: as above.
        unsafe { self.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.qpool, 1) };
        after(cb);
        self.barrier(cb, all, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
        let cbs = [cb];
        // SAFETY: recording ends; the submission is waited on before returning.
        unsafe {
            self.dev.end_command_buffer(cb)?;
            self.dev.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], self.fence)?;
            self.dev.wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.dev.reset_fences(&[self.fence])?;
        }
        let mut ts = [0u64; 2];
        // SAFETY: both queries were written by the completed submission.
        unsafe { self.dev.get_query_pool_results(self.qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
        Ok(ts[1].saturating_sub(ts[0]) as f64 * self.tick_ns)
    }
}

impl Drop for Ctx {
    fn drop(&mut self) {
        // SAFETY: idle device; children destroyed before the device.
        unsafe {
            let _ = self.dev.device_wait_idle();
            for b in [&self.acc, &self.rb] {
                self.dev.destroy_buffer(b.buf, None);
                self.dev.free_memory(b.mem, None);
            }
            self.dev.destroy_pipeline(self.pipe, None);
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_shader_module(self.module, None);
            self.dev.destroy_query_pool(self.qpool, None);
            self.dev.destroy_fence(self.fence, None);
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
        }
    }
}
