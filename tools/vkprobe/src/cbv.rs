//! `cbv-bench`: cost of rebinding one 16-byte constant block per draw (spec 08 section 4).
//!
//! Each iteration records `draws` one-point draws into a `W`×`H` `R32G32B32A32_UINT` target with dynamic rendering. Draw `i`
//! reads the 16-byte block at offset `16 i` of a constant buffer (so bases cycle +0/+16/+32/+48 mod 64) and its fragment
//! writes the block to pixel `i`. Every iteration is read back and compared with the expected payload.
//! GPU time: timestamps around the render pass. CPU time: the bind + draw recording loop only. Medians after warm-up.
//!
//! Paths (chosen by capability, never by vendor):
//! - `P1`  descriptor heap, UBO mapped to `PUSH_ADDRESS`; address rounded down to `minUniformBufferOffsetAlignment`
//!   (VUID-vkCmdDraw-None-11441), block index in push data.
//! - `P1s` descriptor heap, SSBO mapped to `PUSH_ADDRESS` at the exact base (needs `minStorageBufferOffsetAlignment` ≤ 16).
//! - `P1x` (`--invalid` only) heap UBO at the exact base: violates 11441 where the UBO alignment is above 16.
//! - `P2`  push-descriptor UBO at the base rounded down to `minUniformBufferOffsetAlignment`, index in a push constant
//!   (pushed per draw only when the alignment is above 16); `P2/64` forces a 64-byte rebase.
//! - `P3`  push-descriptor SSBO at the exact base.
//! - `P4`  64-bit buffer device address in push constants, `PhysicalStorageBuffer` load.

use crate::Res;
use crate::ctx::{Flags, compile_glsl, pick};
use crate::vk::Vk;
use ash::vk;
use biscuit_gpu::ext;
use std::ffi::c_void;
use std::time::Instant;

/// Render-target width in pixels (one pixel per draw).
const W: u32 = 128;
/// Warm-up iterations per path, not measured.
const WARMUP: usize = 3;
/// Bytes of each block.
const BLOCK: u64 = 16;
/// Bytes the UBO paths bind: four blocks, so a 64-byte rebase still covers the block.
const UBO_RANGE: u64 = 64;

const VERT: &str = r#"#version 460
layout(constant_id = 0) const uint W = 128;
layout(constant_id = 1) const uint H = 1;
void main() {
    uint i = uint(gl_InstanceIndex);
    vec2 p = (vec2(float(i % W), float(i / W)) + 0.5) / vec2(float(W), float(H)) * 2.0 - 1.0;
    gl_Position = vec4(p, 0.0, 1.0);
    gl_PointSize = 1.0;
}
"#;
const FRAG_UBO: &str = r#"#version 460
layout(set = 0, binding = 0, std140) uniform U { uvec4 v[4]; } u;
layout(push_constant) uniform P { layout(offset = 8) uint idx; } pc;
layout(location = 0) out uvec4 o;
void main() { o = u.v[pc.idx]; }
"#;
const FRAG_SSBO: &str = r#"#version 460
layout(set = 0, binding = 0, std430) readonly buffer S { uvec4 v; } s;
layout(location = 0) out uvec4 o;
void main() { o = s.v; }
"#;
const FRAG_BDA: &str = r#"#version 460
#extension GL_EXT_buffer_reference : require
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer C { uvec4 v; };
layout(push_constant) uniform P { C c; } pc;
layout(location = 0) out uvec4 o;
void main() { o = pc.c.v; }
"#;

/// The 16-byte payload of draw `i`.
fn payload(i: u32) -> [u32; 4] {
    [i, i ^ 0xA5A5_A5A5, !i, i.wrapping_mul(0x9E37_79B1)]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mech {
    HeapUbo,
    HeapSsbo,
    PushUbo,
    PushSsbo,
    Bda,
}

/// One benchmarked path: mechanism and the address rounding applied to the UBO paths.
#[derive(Clone, Copy)]
struct Path {
    name: &'static str,
    mech: Mech,
    align: u64,
}

/// A buffer with its memory, device address and (when host-visible) CPU pointer.
#[derive(Clone, Copy)]
struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    addr: u64,
    ptr: *mut u8,
}

/// Heap state of a device with `VK_EXT_descriptor_heap`.
struct Heap {
    fns: ext::DescriptorHeapFns,
    props: ext::DescriptorHeapProperties,
}

/// The bench device and every object it creates (destroyed in `Drop`).
struct Bench {
    dev: ash::Device,
    push: Option<ash::khr::push_descriptor::Device>,
    heap: Option<Heap>,
    queue: vk::Queue,
    mem: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    qpool: vk::QueryPool,
    bufs: Vec<Buf>,
    image: vk::Image,
    image_mem: vk::DeviceMemory,
    view: vk::ImageView,
    modules: Vec<vk::ShaderModule>,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    layouts: Vec<vk::PipelineLayout>,
    pipes: Vec<vk::Pipeline>,
}

/// Median of `v` (sorted in place).
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// Runs the benchmark on `pd`: `draws` draws per iteration, `iters` measured iterations per path.
pub fn run(vk: &Vk, pd: vk::PhysicalDevice, draws: u32, iters: usize, invalid: bool) -> Res<()> {
    if draws == 0 || iters == 0 {
        return Err("--draws and --iters must be positive".into());
    }
    let mut b = Bench::new(vk, pd)?;
    let h = draws.div_ceil(W);
    let (ubo, ssbo) = (b.limits.min_uniform_buffer_offset_alignment.max(BLOCK), b.limits.min_storage_buffer_offset_alignment);
    println!(
        "cbv-bench: {draws} draws x {iters} iters (+{WARMUP} warm-up), minUniformBufferOffsetAlignment {ubo}, minStorageBufferOffsetAlignment {ssbo}, heap {}, push descriptors {}",
        b.heap.is_some(),
        b.push.is_some()
    );
    let mut paths = Vec::new();
    if b.heap.is_some() {
        paths.push(Path { name: "P1  heap PUSH_ADDRESS ubo (rebased)", mech: Mech::HeapUbo, align: ubo });
        if ssbo <= BLOCK {
            paths.push(Path { name: "P1s heap PUSH_ADDRESS ssbo", mech: Mech::HeapSsbo, align: BLOCK });
        }
        if invalid && ubo > BLOCK {
            paths.push(Path { name: "P1x heap PUSH_ADDRESS ubo @16 (INVALID)", mech: Mech::HeapUbo, align: BLOCK });
        }
    }
    if b.push.is_some() {
        paths.push(Path { name: "P2  push-descriptor ubo (rebased)", mech: Mech::PushUbo, align: ubo });
        if ubo < 64 {
            paths.push(Path { name: "P2/64 push-descriptor ubo (64 B rebase)", mech: Mech::PushUbo, align: 64 });
        }
        if ssbo <= BLOCK {
            paths.push(Path { name: "P3  push-descriptor ssbo", mech: Mech::PushSsbo, align: BLOCK });
        }
    }
    paths.push(Path { name: "P4  bda push constant", mech: Mech::Bda, align: BLOCK });

    let consts = b.consts(draws)?;
    let rb = b.buffer(u64::from(W * h) * 16, vk::BufferUsageFlags::TRANSFER_DST, &[
        (Flags::HOST_VISIBLE | Flags::HOST_COHERENT | Flags::HOST_CACHED, Flags::empty()),
        (Flags::HOST_VISIBLE | Flags::HOST_COHERENT, Flags::empty()),
    ])?;
    let heap_buf = b.heap_buffer()?;
    b.target(h)?;
    let vert = b.module("cbv.vert", VERT)?;
    let mut failed = false;
    for p in &paths {
        let (pipe, layout) = b.pipeline(p.mech, vert, h)?;
        let mut gpu = Vec::with_capacity(iters);
        let mut cpu = Vec::with_capacity(iters);
        let mut bad = [0u64; 4];
        for it in 0..WARMUP + iters {
            let (g, c) = b.iteration(p, pipe, layout, consts, heap_buf, rb, draws, h)?;
            b.verify(rb, draws, &mut bad);
            if it >= WARMUP {
                gpu.push(g);
                cpu.push(c);
            }
        }
        let total: u64 = bad.iter().sum();
        failed |= total != 0;
        let n = f64::from(draws);
        let (g, c) = (median(&mut gpu), median(&mut cpu));
        println!(
            "  {:<42} gpu {:>8.4} ms {:>7.1} ns/draw (min {:.4}) | cpu {:>8.4} ms {:>7.1} ns/draw | mismatches {total}/{} by base mod 64 +0/+16/+32/+48: {bad:?}",
            p.name,
            g / 1e6,
            g / n,
            gpu.first().copied().unwrap_or(f64::NAN) / 1e6,
            c / 1e6,
            c / n,
            u64::from(draws) * (WARMUP + iters) as u64
        );
    }
    if failed {
        return Err("readback mismatches".into());
    }
    Ok(())
}

impl Bench {
    fn new(vk: &Vk, pd: vk::PhysicalDevice) -> Res<Self> {
        let inst = &vk.instance;
        let exts = vk.extensions(pd)?;
        let has = |n: &str| exts.iter().any(|e| e == n);
        // SAFETY: `pd` belongs to this instance.
        let props = unsafe { inst.get_physical_device_properties(pd) };
        let mut heapf = ext::DescriptorHeapFeatures::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let heap_ok = has("VK_EXT_descriptor_heap") && props.api_version >= ext::API_VERSION_1_4;
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
        if heap_ok {
            f2 = f2.push_next(&mut heapf);
        }
        // SAFETY: `pd` belongs to this instance; the chained structs outlive the call.
        unsafe { inst.get_physical_device_features2(pd, &mut f2) };
        if f12.buffer_device_address == 0 {
            return Err("bufferDeviceAddress is required".into());
        }
        let heap_ok = heap_ok && heapf.descriptor_heap != 0;
        let push_ok = has("VK_KHR_push_descriptor");
        let mut hp = ext::DescriptorHeapProperties::default();
        if heap_ok {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
            // SAFETY: as above.
            unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
        }
        // SAFETY: as above.
        let families = unsafe { inst.get_physical_device_queue_family_properties(pd) };
        let family = families
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS) && q.timestamp_valid_bits > 0)
            .ok_or("no graphics queue family with timestamps")? as u32;

        let mut names = Vec::new();
        if push_ok {
            names.push(ash::khr::push_descriptor::NAME.as_ptr());
        }
        if heap_ok {
            names.push(ext::DESCRIPTOR_HEAP.as_ptr());
        }
        let mut en12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut en13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
        let mut en_heap = ext::DescriptorHeapFeatures { descriptor_heap: vk::TRUE, ..Default::default() };
        let mut en = vk::PhysicalDeviceFeatures2::default().push_next(&mut en12).push_next(&mut en13);
        if heap_ok {
            en = en.push_next(&mut m5).push_next(&mut en_heap);
        }
        let prio = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&names).push_next(&mut en);
        // SAFETY: every create-info struct outlives the call; the device is destroyed in `Drop`.
        let dev = unsafe { inst.create_device(pd, &info, None)? };
        // SAFETY: `dev` was created from `inst` with the extension enabled when `heap_ok`.
        let fns = if heap_ok { unsafe { ext::DescriptorHeapFns::load(inst, &dev) } } else { None };
        let heap = fns.map(|fns| Heap { fns, props: hp });
        let push = push_ok.then(|| ash::khr::push_descriptor::Device::new(inst, &dev));
        // SAFETY: queue 0 of `family` was requested.
        let queue = unsafe { dev.get_device_queue(family, 0) };
        // SAFETY: `pd` belongs to this instance.
        let mem = unsafe { inst.get_physical_device_memory_properties(pd) };
        let mut b = Self {
            dev,
            push,
            heap,
            queue,
            mem,
            limits: props.limits,
            pool: vk::CommandPool::null(),
            cb: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            qpool: vk::QueryPool::null(),
            bufs: Vec::new(),
            image: vk::Image::null(),
            image_mem: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            modules: Vec::new(),
            set_layouts: Vec::new(),
            layouts: Vec::new(),
            pipes: Vec::new(),
        };
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create infos; every object is destroyed in `Drop`.
        unsafe {
            b.pool = b.dev.create_command_pool(&pool_info, None)?;
            let cb_info = vk::CommandBufferAllocateInfo::default().command_pool(b.pool).command_buffer_count(1);
            b.cb = *b.dev.allocate_command_buffers(&cb_info)?.first().ok_or("no command buffer")?;
            b.fence = b.dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            b.qpool = b.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)?;
        }
        Ok(b)
    }

    /// Creates a buffer bound to its own memory from the first type matching `prefs`; maps it when host-visible.
    fn buffer(&mut self, size: u64, usage: vk::BufferUsageFlags, prefs: &[(Flags, Flags)]) -> Res<Buf> {
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        // SAFETY: valid create info; destroyed in `Drop` (pushed to `bufs` below, or destroyed on failure).
        let buf = unsafe { self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)? };
        let mut out = Buf { buf, mem: vk::DeviceMemory::null(), addr: 0, ptr: std::ptr::null_mut() };
        self.bufs.push(out);
        // SAFETY: live buffer.
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        let ty = pick(&self.mem, req.memory_type_bits, prefs).ok_or("no matching memory type")?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags);
        // SAFETY: valid allocate info; freed in `Drop`.
        out.mem = unsafe { self.dev.allocate_memory(&alloc, None)? };
        if let Some(last) = self.bufs.last_mut() {
            last.mem = out.mem;
        }
        // SAFETY: fresh buffer and memory of a type it accepts, at offset 0.
        unsafe { self.dev.bind_buffer_memory(buf, out.mem, 0)? };
        if self.mem.memory_types[ty as usize].property_flags.contains(Flags::HOST_VISIBLE) {
            // SAFETY: host-visible memory, mapped once and never unmapped before it is freed.
            out.ptr = unsafe { self.dev.map_memory(out.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? }.cast();
        }
        // SAFETY: the buffer has SHADER_DEVICE_ADDRESS usage and bound memory.
        out.addr = unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        Ok(out)
    }

    /// The constant buffer: `draws` payload blocks plus one UBO range of zero padding.
    fn consts(&mut self, draws: u32) -> Res<Buf> {
        let size = u64::from(draws) * BLOCK + UBO_RANGE;
        let usage = vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER;
        let (hv, hc, dl) = (Flags::HOST_VISIBLE, Flags::HOST_COHERENT, Flags::DEVICE_LOCAL);
        let b = self.buffer(size, usage, &[(dl | hv | hc, Flags::empty()), (hv | hc, Flags::empty())])?;
        let mut words = Vec::with_capacity(size as usize / 4);
        (0..draws).for_each(|i| words.extend_from_slice(&payload(i)));
        words.resize(size as usize / 4, 0);
        // SAFETY: `ptr` maps `size` bytes of host-coherent memory not in use by the GPU.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), b.ptr, size as usize) };
        Ok(b)
    }

    /// A resource heap (reserved range only) bound by the heap paths, as the runtime always has one bound.
    fn heap_buffer(&mut self) -> Res<Option<ext::DeviceAddressRange>> {
        let Some(h) = &self.heap else { return Ok(None) };
        let (reserved, align) = (h.props.min_resource_heap_reserved_range, h.props.resource_heap_alignment.max(1));
        let size = reserved.next_multiple_of(align) + 64 * 1024;
        let b = self.buffer(size, ext::BUFFER_USAGE_DESCRIPTOR_HEAP_BIT, &[(Flags::DEVICE_LOCAL, Flags::empty())])?;
        if b.addr % align != 0 {
            return Err(format!("heap buffer address {:#x} is not {align}-aligned", b.addr).into());
        }
        Ok(Some(ext::DeviceAddressRange { address: b.addr, size }))
    }

    /// The `W`×`h` render target and its view.
    fn target(&mut self, h: u32) -> Res<()> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32G32B32A32_UINT)
            .extent(vk::Extent3D { width: W, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        // SAFETY: valid create infos; destroyed in `Drop`.
        unsafe {
            self.image = self.dev.create_image(&info, None)?;
            let req = self.dev.get_image_memory_requirements(self.image);
            let ty = pick(&self.mem, req.memory_type_bits, &[(Flags::DEVICE_LOCAL, Flags::empty()), (Flags::empty(), Flags::empty())]).ok_or("no image memory type")?;
            self.image_mem = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None)?;
            self.dev.bind_image_memory(self.image, self.image_mem, 0)?;
            let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
            let view = vk::ImageViewCreateInfo::default().image(self.image).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R32G32B32A32_UINT).subresource_range(range);
            self.view = self.dev.create_image_view(&view, None)?;
        }
        Ok(())
    }

    fn module(&mut self, name: &str, glsl: &str) -> Res<vk::ShaderModule> {
        let code = compile_glsl(name, glsl)?;
        // SAFETY: SPIR-V from glslc, checked by spirv-val; destroyed in `Drop`.
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)? };
        self.modules.push(m);
        Ok(m)
    }

    /// Pipeline (and layout; null for heap pipelines) for `mech`.
    fn pipeline(&mut self, mech: Mech, vert: vk::ShaderModule, h: u32) -> Res<(vk::Pipeline, vk::PipelineLayout)> {
        let (name, glsl) = match mech {
            Mech::HeapUbo | Mech::PushUbo => ("ubo.frag", FRAG_UBO),
            Mech::HeapSsbo | Mech::PushSsbo => ("ssbo.frag", FRAG_SSBO),
            Mech::Bda => ("bda.frag", FRAG_BDA),
        };
        let frag = self.module(name, glsl)?;
        let fs = vk::ShaderStageFlags::FRAGMENT;
        let layout = match mech {
            Mech::HeapUbo | Mech::HeapSsbo => vk::PipelineLayout::null(),
            Mech::PushUbo | Mech::PushSsbo => {
                let ty = if mech == Mech::PushUbo { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER };
                let bindings = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(ty).descriptor_count(1).stage_flags(fs)];
                let info = vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&bindings);
                // SAFETY: valid create info; destroyed in `Drop`.
                let set = unsafe { self.dev.create_descriptor_set_layout(&info, None)? };
                self.set_layouts.push(set);
                let ranges = [vk::PushConstantRange::default().stage_flags(fs).offset(8).size(4)];
                let sets = [set];
                let n = if mech == Mech::PushUbo { 1 } else { 0 };
                // SAFETY: as above.
                unsafe { self.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges[..n]), None)? }
            }
            Mech::Bda => {
                let ranges = [vk::PushConstantRange::default().stage_flags(fs).size(8)];
                // SAFETY: as above.
                unsafe { self.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)? }
            }
        };
        if layout != vk::PipelineLayout::null() {
            self.layouts.push(layout);
        }
        let spec_data = [W, h];
        let entries = [
            vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4),
            vk::SpecializationMapEntry::default().constant_id(1).offset(4).size(4),
        ];
        // SAFETY: `spec_data` is plain `u32`s; viewing them as bytes is sound.
        let bytes = unsafe { std::slice::from_raw_parts(spec_data.as_ptr().cast::<u8>(), 8) };
        let spec = vk::SpecializationInfo::default().map_entries(&entries).data(bytes);
        let mask = if mech == Mech::HeapUbo {
            ext::SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT
        } else {
            ext::SPIRV_RESOURCE_TYPE_READ_ONLY_STORAGE_BUFFER_BIT | ext::SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT
        };
        let mappings = [ext::DescriptorSetAndBindingMapping::push_address(0, 0, mask, 0)];
        let mut map_info = ext::ShaderDescriptorSetAndBindingMappingInfo {
            s_type: ext::STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO,
            p_next: std::ptr::null(),
            mapping_count: 1,
            p_mappings: mappings.as_ptr(),
        };
        let heap = matches!(mech, Mech::HeapUbo | Mech::HeapSsbo);
        let mut fstage = vk::PipelineShaderStageCreateInfo::default().stage(fs).module(frag).name(c"main");
        if heap {
            fstage = fstage.push_next(&mut map_info);
        }
        let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(c"main").specialization_info(&spec), fstage];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::POINT_LIST);
        let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: W as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }];
        let scissors = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: h } }];
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let formats = [vk::Format::R32G32B32A32_UINT];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(ext::PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cbs)
            .layout(layout)
            .push_next(&mut rendering);
        if heap {
            info = info.push_next(&mut flags2);
        }
        // SAFETY: every create-info struct outlives the call; the pipeline is destroyed in `Drop`.
        let pipe = *unsafe { self.dev.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }.map_err(|(_, e)| e)?.first().ok_or("no pipeline")?;
        self.pipes.push(pipe);
        Ok((pipe, layout))
    }

    /// Records, submits and waits for one iteration; returns (GPU ns, CPU recording ns of the draw loop).
    #[allow(clippy::too_many_arguments)]
    fn iteration(&self, p: &Path, pipe: vk::Pipeline, layout: vk::PipelineLayout, consts: Buf, heap: Option<ext::DeviceAddressRange>, rb: Buf, draws: u32, h: u32) -> Res<(f64, f64)> {
        let (d, cb) = (&self.dev, self.cb);
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let to_att = vk::ImageMemoryBarrier::default()
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image(self.image)
            .subresource_range(range);
        let to_src = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(self.image)
            .subresource_range(range);
        let to_host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(self.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { uint32: [0; 4] } })];
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: h } };
        let rendering = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color);
        let fs = vk::ShaderStageFlags::FRAGMENT;
        let gfx = vk::PipelineBindPoint::GRAPHICS;
        let (heap_fns, push) = (self.heap.as_ref().map(|h| h.fns), self.push.as_ref());
        let cpu_ns;
        // SAFETY: the command buffer is idle (the previous submission was waited on); every handle is live.
        unsafe {
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            d.cmd_reset_query_pool(cb, self.qpool, 0, 2);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::DependencyFlags::empty(), &[], &[], &[to_att]);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, self.qpool, 0);
            d.cmd_begin_rendering(cb, &rendering);
            let t0 = Instant::now();
            d.cmd_bind_pipeline(cb, gfx, pipe);
            if let (Some(hp), Some(range)) = (&self.heap, heap) {
                if matches!(p.mech, Mech::HeapUbo | Mech::HeapSsbo) {
                    let bind = ext::BindHeapInfo {
                        s_type: ext::STRUCTURE_TYPE_BIND_HEAP_INFO,
                        p_next: std::ptr::null(),
                        heap_range: range,
                        reserved_range_offset: 0,
                        reserved_range_size: hp.props.min_resource_heap_reserved_range,
                    };
                    (hp.fns.cmd_bind_resource_heap)(cb, &bind);
                }
            }
            if p.mech == Mech::PushUbo && p.align <= BLOCK {
                d.cmd_push_constants(cb, layout, fs, 8, &0u32.to_ne_bytes());
            }
            for i in 0..draws {
                let off = u64::from(i) * BLOCK;
                match p.mech {
                    Mech::HeapUbo | Mech::HeapSsbo => {
                        let fns = heap_fns.ok_or("no heap")?;
                        let base = off - off % p.align;
                        let addr = consts.addr + base;
                        let data = [addr as u32, (addr >> 32) as u32, ((off - base) / BLOCK) as u32];
                        let n = if p.mech == Mech::HeapUbo { 12 } else { 8 };
                        let info = ext::PushDataInfo {
                            s_type: ext::STRUCTURE_TYPE_PUSH_DATA_INFO,
                            p_next: std::ptr::null(),
                            offset: 0,
                            data: ext::HostAddressRangeConst { address: data.as_ptr().cast::<c_void>(), size: n },
                        };
                        (fns.cmd_push_data)(cb, &info);
                    }
                    Mech::PushUbo | Mech::PushSsbo => {
                        let push = push.ok_or("no push descriptors")?;
                        let (base, size, ty) = if p.mech == Mech::PushUbo {
                            (off - off % p.align, UBO_RANGE, vk::DescriptorType::UNIFORM_BUFFER)
                        } else {
                            (off, BLOCK, vk::DescriptorType::STORAGE_BUFFER)
                        };
                        let info = [vk::DescriptorBufferInfo { buffer: consts.buf, offset: base, range: size }];
                        let write = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(ty).buffer_info(&info)];
                        push.cmd_push_descriptor_set(cb, gfx, layout, 0, &write);
                        if p.mech == Mech::PushUbo && p.align > BLOCK {
                            d.cmd_push_constants(cb, layout, fs, 8, &(((off - base) / BLOCK) as u32).to_ne_bytes());
                        }
                    }
                    Mech::Bda => d.cmd_push_constants(cb, layout, fs, 0, &(consts.addr + off).to_ne_bytes()),
                }
                d.cmd_draw(cb, 1, 1, 0, i);
            }
            cpu_ns = t0.elapsed().as_nanos() as f64;
            d.cmd_end_rendering(cb);
            d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.qpool, 1);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: W, height: h, depth: 1 });
            d.cmd_copy_image_to_buffer(cb, self.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buf, &[region]);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[to_host], &[], &[]);
            d.end_command_buffer(cb)?;
            let cbs = [cb];
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], self.fence)?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
            d.reset_fences(&[self.fence])?;
        }
        let mut ts = [0u64; 2];
        // SAFETY: both queries were written by the completed submission.
        unsafe { d.get_query_pool_results(self.qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
        let gpu_ns = ts[1].wrapping_sub(ts[0]) as f64 * f64::from(self.limits.timestamp_period);
        Ok((gpu_ns, cpu_ns))
    }

    /// Counts draws whose pixel differs from the expected payload, by base offset mod 64.
    fn verify(&self, rb: Buf, draws: u32, bad: &mut [u64; 4]) {
        // SAFETY: `rb` maps at least `draws` 16-byte texels of host-coherent memory written by the completed copy.
        let px = unsafe { std::slice::from_raw_parts(rb.ptr.cast::<[u32; 4]>(), draws as usize) };
        for (i, got) in px.iter().enumerate() {
            if *got != payload(i as u32) {
                bad[i % 4] += 1;
            }
        }
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        // SAFETY: the device is idle after the wait; every object was created from it and is destroyed once.
        unsafe {
            let _ = self.dev.device_wait_idle();
            for &p in &self.pipes {
                self.dev.destroy_pipeline(p, None);
            }
            for &l in &self.layouts {
                self.dev.destroy_pipeline_layout(l, None);
            }
            for &s in &self.set_layouts {
                self.dev.destroy_descriptor_set_layout(s, None);
            }
            for &m in &self.modules {
                self.dev.destroy_shader_module(m, None);
            }
            self.dev.destroy_image_view(self.view, None);
            self.dev.destroy_image(self.image, None);
            self.dev.free_memory(self.image_mem, None);
            for b in &self.bufs {
                self.dev.destroy_buffer(b.buf, None);
                self.dev.free_memory(b.mem, None);
            }
            self.dev.destroy_query_pool(self.qpool, None);
            self.dev.destroy_fence(self.fence, None);
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
        }
    }
}
