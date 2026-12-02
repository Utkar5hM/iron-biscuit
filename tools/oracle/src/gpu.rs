//! Vulkan compute runner: opens a device by `deviceUUID`, dispatches one SPIR-V compute shader over an input and an
//! output storage buffer (set 0, bindings 0 and 1) plus push constants, and returns the output, GPU timestamps and,
//! when the device has `VK_AMD_shader_info`, the driver's compiled ELF image and disassembly.
//!
//! Buffers live in host-visible coherent memory (works on UMA and discrete devices alike); the output buffer is
//! re-zeroed before every repetition so the golden output cannot be a leftover.

use crate::Res;
use ash::{amd, vk};
use biscuit_gpu::ext;

/// Device facts the corpus and the runner gate on.
pub struct Caps {
    /// Default subgroup size.
    pub subgroup_size: u32,
    /// Smallest and largest selectable subgroup sizes.
    pub sg_range: (u32, u32),
    /// `subgroupSizeControl`, `computeFullSubgroups`, and compute is in `requiredSubgroupSizeStages`.
    pub can_require_sg: bool,
    /// Subgroup ballot, shuffle and arithmetic operations in compute.
    pub sg_ops: bool,
    /// `shaderDenormPreserveFloat32`.
    pub denorm_preserve: bool,
    /// `shaderDenormFlushToZeroFloat32`.
    pub denorm_ftz: bool,
    /// `shaderSignedZeroInfNanPreserveFloat32`.
    pub sz_inf_nan: bool,
    /// `bufferDeviceAddress` enabled.
    pub bda: bool,
    /// `subgroupBroadcastDynamicId` enabled (non-constant lane id in `OpGroupNonUniformBroadcast`).
    pub broadcast_dyn: bool,
    /// `shaderSubgroupUniformControlFlow` enabled (`VK_KHR_shader_subgroup_uniform_control_flow`).
    pub ucf: bool,
    /// `shaderFmaFloat32` enabled (`VK_KHR_shader_fma`).
    pub fma_f32: bool,
    /// `maxPushConstantsSize`.
    pub max_push: u32,
    /// `VK_AMD_shader_info` enabled.
    pub amd_info: bool,
    /// Graphics features enabled for `gfx-diff` (spec 15 §3 `TargetCaps`).
    pub gfx: GfxCaps,
}

/// Graphics features of the device, enabled when supported (the lifter's `TargetCaps` mirror these).
#[derive(Clone, Copy, Debug, Default)]
pub struct GfxCaps {
    /// The queue family supports graphics, `dynamicRendering`, `synchronization2` and
    /// `shaderDemoteToHelperInvocation` are on.
    pub graphics: bool,
    /// `shaderFloat16`.
    pub float16: bool,
    /// `shaderSignedZeroInfNanPreserveFloat16`, `shaderDenormPreserveFloat16` and independent 16-bit denormals.
    pub float16_controls: bool,
    /// Sampled and storage image array dynamic and non-uniform indexing.
    pub nonuniform: bool,
    /// `imageCubeArray`.
    pub cube_array: bool,
}

/// An open device with one compute queue.
pub struct Ctx {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    mem: vk::PhysicalDeviceMemoryProperties,
    ts_period: f32,
    ts_bits: u32,
    amd: Option<amd::shader_info::Device>,
    /// Device name.
    pub name: String,
    /// Capabilities.
    pub caps: Caps,
}

impl Ctx {
    /// The logical device.
    pub(crate) fn dev(&self) -> &ash::Device {
        &self.device
    }

    /// The queue and its family.
    pub(crate) fn queue(&self) -> (vk::Queue, u32) {
        (self.queue, self.family)
    }

    /// Memory properties.
    pub(crate) fn mem_props(&self) -> &vk::PhysicalDeviceMemoryProperties {
        &self.mem
    }

    /// `VK_AMD_shader_info` functions, when enabled.
    pub(crate) fn amd_info(&self) -> Option<&amd::shader_info::Device> {
        self.amd.as_ref()
    }
}

/// One push-constant item, resolved to 32-bit words when the buffers exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Push {
    /// A literal word.
    Word(u32),
    /// Device address of the input buffer (two words).
    InAddr,
    /// Device address of the output buffer (two words).
    OutAddr,
}

/// What to dispatch.
pub struct Spec<'a> {
    /// SPIR-V words; entry point `main`.
    pub spv: &'a [u32],
    /// Contents of the binding 0 buffer.
    pub input: &'a [u32],
    /// Size of the binding 1 buffer in words.
    pub out_words: usize,
    /// Push constants.
    pub push: &'a [Push],
    /// Push-constant range size in bytes: the resolved `push` is zero-padded up to it (a multiple of 4, at most
    /// `maxPushConstantsSize`, at least the size of `push`). `None` uses the size of `push` exactly.
    pub push_bytes: Option<u32>,
    /// Workgroup count in x.
    pub groups_x: u32,
    /// `requiredSubgroupSize` (plus full subgroups when `full`).
    pub req_subgroup: Option<u32>,
    /// The shader's `local_size_x` is a multiple of the required size: also request full subgroups.
    pub full: bool,
    /// Submissions (at least 1); the output of each must be identical.
    pub reps: u32,
}

/// The AMD driver's compiled shader.
pub struct Isa {
    /// `VK_SHADER_INFO_TYPE_BINARY_AMD` payload (an ELF image).
    pub binary: Vec<u8>,
    /// `VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD` text.
    pub disasm: String,
}

/// Result of [`Ctx::run`].
pub struct Run {
    /// Output buffer of the first repetition.
    pub out: Vec<u32>,
    /// Every repetition produced the same output.
    pub stable: bool,
    /// Fastest repetition in nanoseconds, when the queue has valid timestamp bits.
    pub gpu_ns: Option<f64>,
    /// Compiled ELF and disassembly, when `VK_AMD_shader_info` is available and answered.
    pub isa: Option<Isa>,
}

fn vkr<T>(what: &str, r: Result<T, vk::Result>) -> Res<T> {
    r.map_err(|e| format!("{what}: {e}").into())
}

/// Opens the Vulkan device whose `deviceUUID` is `uuid`.
pub fn open(uuid: [u8; vk::UUID_SIZE]) -> Res<Ctx> {
    // SAFETY: loads the system Vulkan loader; no other Vulkan state exists yet.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader: {e}"))?;
    let app = vk::ApplicationInfo::default().application_name(c"iron-biscuit-oracle").api_version(vk::API_VERSION_1_3);
    // SAFETY: valid create info; destroyed by `Ctx::drop`, or below on failure.
    let instance = vkr("vkCreateInstance", unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) })?;
    match build(&instance, uuid) {
        Ok(p) => Ok(Ctx { _entry: entry, instance, device: p.device, queue: p.queue, family: p.family, mem: p.mem, ts_period: p.ts_period, ts_bits: p.ts_bits, amd: p.amd, name: p.name, caps: p.caps }),
        Err(e) => {
            // SAFETY: `build` leaves no child objects behind when it fails.
            unsafe { instance.destroy_instance(None) };
            Err(e)
        }
    }
}

/// Everything of a [`Ctx`] except the loader and the instance.
struct Parts {
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    mem: vk::PhysicalDeviceMemoryProperties,
    ts_period: f32,
    ts_bits: u32,
    amd: Option<amd::shader_info::Device>,
    name: String,
    caps: Caps,
}

fn build(inst: &ash::Instance, uuid: [u8; vk::UUID_SIZE]) -> Res<Parts> {
    // SAFETY: valid instance.
    let pds = vkr("vkEnumeratePhysicalDevices", unsafe { inst.enumerate_physical_devices() })?;
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut found = None;
    for pd in pds {
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        // SAFETY: `pd` came from this instance; the chained struct outlives the call.
        unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
        if id.device_uuid == uuid {
            found = Some(pd);
            break;
        }
    }
    let pd = found.ok_or("no Vulkan device has that UUID")?;
    let (mut p11, mut p12, mut p13) = (vk::PhysicalDeviceVulkan11Properties::default(), vk::PhysicalDeviceVulkan12Properties::default(), vk::PhysicalDeviceVulkan13Properties::default());
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p12).push_next(&mut p13);
    // SAFETY: as above.
    unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
    let props = p2.properties;
    let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    if props.api_version < vk::API_VERSION_1_3 {
        return Err(format!("{name}: Vulkan 1.3 required").into());
    }
    // SAFETY: as above.
    let exts = vkr("vkEnumerateDeviceExtensionProperties", unsafe { inst.enumerate_device_extension_properties(pd) })?;
    let has = |name: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name));
    let amd_info = has(amd::shader_info::NAME);
    let (ucf_ext, fma_ext) = (has(ash::khr::shader_subgroup_uniform_control_flow::NAME), has(ext::SHADER_FMA));
    // SAFETY: as above.
    let families = unsafe { inst.get_physical_device_queue_family_properties(pd) };
    let gc = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
    let family = families
        .iter()
        .position(|q| q.queue_flags.contains(gc))
        .or_else(|| families.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
        .ok_or("no compute queue family")? as u32;
    let graphics_family = families.get(family as usize).is_some_and(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS));
    let ts_bits = families.get(family as usize).map_or(0, |q| q.timestamp_valid_bits);
    let (mut h12, mut h13) = (vk::PhysicalDeviceVulkan12Features::default(), vk::PhysicalDeviceVulkan13Features::default());
    let (mut h_ucf, mut h_fma) = (vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default(), ext::ShaderFmaFeatures::default());
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut h12).push_next(&mut h13);
    if ucf_ext {
        f2 = f2.push_next(&mut h_ucf);
    }
    if fma_ext {
        f2 = f2.push_next(&mut h_fma);
    }
    // SAFETY: as above.
    unsafe { inst.get_physical_device_features2(pd, &mut f2) };
    let int64 = f2.features.shader_int64 != 0;
    let core = f2.features;
    let graphics = graphics_family && h13.dynamic_rendering != 0 && h13.synchronization2 != 0 && h13.shader_demote_to_helper_invocation != 0;
    let float16 = h12.shader_float16 != 0;
    let nonuniform = core.shader_sampled_image_array_dynamic_indexing != 0
        && core.shader_storage_image_array_dynamic_indexing != 0
        && h12.shader_sampled_image_array_non_uniform_indexing != 0
        && h12.shader_storage_image_array_non_uniform_indexing != 0;
    let cube_array = core.image_cube_array != 0;
    let (ucf, fma_f32) = (ucf_ext && h_ucf.shader_subgroup_uniform_control_flow != 0, fma_ext && h_fma.shader_fma_float32 != 0);
    let bda = h12.buffer_device_address != 0;
    let mm = h12.vulkan_memory_model != 0;
    let mm_dev = mm && h12.vulkan_memory_model_device_scope != 0;
    let broadcast_dyn = h12.subgroup_broadcast_dynamic_id != 0;
    let (size_control, full_subgroups) = (h13.subgroup_size_control != 0, h13.compute_full_subgroups != 0);
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
        .buffer_device_address(bda)
        .vulkan_memory_model(mm)
        .vulkan_memory_model_device_scope(mm_dev)
        .subgroup_broadcast_dynamic_id(broadcast_dyn)
        .shader_float16(float16)
        .shader_sampled_image_array_non_uniform_indexing(nonuniform)
        .shader_storage_image_array_non_uniform_indexing(nonuniform);
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
        .subgroup_size_control(size_control)
        .compute_full_subgroups(full_subgroups)
        .dynamic_rendering(graphics)
        .synchronization2(graphics)
        .shader_demote_to_helper_invocation(graphics);
    let f10 = vk::PhysicalDeviceFeatures::default()
        .shader_int64(int64)
        // Native goldens (the fp16 corpus PS uses 16-bit integers); lifted modules never declare `Int16`.
        .shader_int16(core.shader_int16 != 0)
        .image_cube_array(cube_array)
        .shader_sampled_image_array_dynamic_indexing(nonuniform)
        .shader_storage_image_array_dynamic_indexing(nonuniform);
    let mut feats = vk::PhysicalDeviceFeatures2::default().features(f10).push_next(&mut f12).push_next(&mut f13);
    let mut on_ucf = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default().shader_subgroup_uniform_control_flow(true);
    let mut on_fma = ext::ShaderFmaFeatures { shader_fma_float32: vk::TRUE, ..Default::default() };
    let mut enabled = Vec::new();
    if amd_info {
        enabled.push(amd::shader_info::NAME.as_ptr());
    }
    if ucf {
        enabled.push(ash::khr::shader_subgroup_uniform_control_flow::NAME.as_ptr());
        feats = feats.push_next(&mut on_ucf);
    }
    if fma_f32 {
        enabled.push(ext::SHADER_FMA.as_ptr());
        feats = feats.push_next(&mut on_fma);
    }
    let prio = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&enabled).push_next(&mut feats);
    // SAFETY: every create-info struct outlives the call; the device is destroyed by `Ctx::drop`.
    let device = vkr("vkCreateDevice", unsafe { inst.create_device(pd, &info, None) })?;
    // SAFETY: queue 0 of `family` was requested above.
    let queue = unsafe { device.get_device_queue(family, 0) };
    // SAFETY: `pd` came from this instance.
    let mem = unsafe { inst.get_physical_device_memory_properties(pd) };
    let ops = vk::SubgroupFeatureFlags::BALLOT | vk::SubgroupFeatureFlags::SHUFFLE | vk::SubgroupFeatureFlags::ARITHMETIC;
    let caps = Caps {
        subgroup_size: p11.subgroup_size,
        sg_range: (p13.min_subgroup_size, p13.max_subgroup_size),
        can_require_sg: size_control && full_subgroups && p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE),
        sg_ops: p11.subgroup_supported_operations.contains(ops) && p11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE),
        denorm_preserve: p12.shader_denorm_preserve_float32 != 0,
        denorm_ftz: p12.shader_denorm_flush_to_zero_float32 != 0,
        sz_inf_nan: p12.shader_signed_zero_inf_nan_preserve_float32 != 0,
        bda,
        broadcast_dyn,
        ucf,
        fma_f32,
        max_push: props.limits.max_push_constants_size,
        amd_info,
        gfx: GfxCaps {
            graphics,
            float16,
            float16_controls: p12.shader_signed_zero_inf_nan_preserve_float16 != 0
                && p12.shader_denorm_preserve_float16 != 0
                && p12.denorm_behavior_independence != vk::ShaderFloatControlsIndependence::NONE,
            nonuniform,
            cube_array,
        },
    };
    let amd = amd_info.then(|| amd::shader_info::Device::new(inst, &device));
    Ok(Parts { device, queue, family, mem, ts_period: props.limits.timestamp_period, ts_bits, amd, name, caps })
}

impl Drop for Ctx {
    fn drop(&mut self) {
        // SAFETY: last owner; every `Job` borrowed `self` and is gone; device before instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Handles of one dispatch; null handles are legal arguments to every destroy call, so `Drop` frees whatever exists.
struct Job<'a> {
    dev: &'a ash::Device,
    bufs: Vec<(vk::Buffer, vk::DeviceMemory)>,
    module: vk::ShaderModule,
    dsl: vk::DescriptorSetLayout,
    dpool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    qpool: vk::QueryPool,
    cpool: vk::CommandPool,
    fence: vk::Fence,
}

impl Drop for Job<'_> {
    fn drop(&mut self) {
        let d = self.dev;
        // SAFETY: the device is idle after the wait; each handle is null or was created from `d` by this job.
        unsafe {
            let _ = d.device_wait_idle();
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.cpool, None);
            d.destroy_query_pool(self.qpool, None);
            d.destroy_pipeline(self.pipe, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.dpool, None);
            d.destroy_descriptor_set_layout(self.dsl, None);
            d.destroy_shader_module(self.module, None);
            for &(b, m) in &self.bufs {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
        }
    }
}

impl Ctx {
    /// A host-visible coherent buffer of `bytes` bytes: its handle, device address (0 without BDA) and mapping.
    fn buffer(&self, job: &mut Job<'_>, bytes: u64) -> Res<(vk::Buffer, u64, *mut u8)> {
        let d = &self.device;
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        if self.caps.bda {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        // SAFETY: valid create info; the buffer is owned by `job`.
        let buf = vkr("vkCreateBuffer", unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(usage), None) })?;
        job.bufs.push((buf, vk::DeviceMemory::null()));
        // SAFETY: live buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let types = self.mem.memory_types_as_slice();
        let local = |i: usize| types.get(i).is_some_and(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
        let ty = (0..types.len())
            .filter(|&i| req.memory_type_bits & (1 << i) != 0 && types.get(i).is_some_and(|t| t.property_flags.contains(want)))
            .max_by_key(|&i| local(i))
            .ok_or("no host-visible coherent memory type")?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty as u32);
        if self.caps.bda {
            ai = ai.push_next(&mut flags);
        }
        // SAFETY: valid allocate info; the memory is freed by `job`, bound once and mapped whole.
        unsafe {
            let mem = vkr("vkAllocateMemory", d.allocate_memory(&ai, None))?;
            if let Some(slot) = job.bufs.last_mut() {
                slot.1 = mem;
            }
            vkr("vkBindBufferMemory", d.bind_buffer_memory(buf, mem, 0))?;
            let ptr = vkr("vkMapMemory", d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))?.cast::<u8>();
            let addr = if self.caps.bda { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
            Ok((buf, addr, ptr))
        }
    }

    /// Dispatches `s` `reps` times and reads everything back.
    pub fn run(&self, s: &Spec<'_>) -> Res<Run> {
        if let Some(n) = s.req_subgroup {
            if !self.caps.can_require_sg || n < self.caps.sg_range.0 || n > self.caps.sg_range.1 {
                return Err(format!("{}: cannot require subgroup size {n}", self.name).into());
            }
        }
        if !self.caps.bda && s.push.iter().any(|p| matches!(p, Push::InAddr | Push::OutAddr)) {
            return Err("push constants need buffer device addresses, which this device lacks".into());
        }
        let d = &self.device;
        let mut job = Job {
            dev: d,
            bufs: Vec::new(),
            module: vk::ShaderModule::null(),
            dsl: vk::DescriptorSetLayout::null(),
            dpool: vk::DescriptorPool::null(),
            layout: vk::PipelineLayout::null(),
            pipe: vk::Pipeline::null(),
            qpool: vk::QueryPool::null(),
            cpool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
        };
        let (in_bytes, out_bytes) = ((s.input.len().max(1) * 4) as u64, (s.out_words.max(1) * 4) as u64);
        let (in_buf, in_addr, in_ptr) = self.buffer(&mut job, in_bytes)?;
        let (out_buf, out_addr, out_ptr) = self.buffer(&mut job, out_bytes)?;
        // SAFETY: `in_ptr` maps at least `in_bytes` bytes; the source slice is `input.len() * 4` bytes.
        unsafe { std::ptr::copy_nonoverlapping(s.input.as_ptr().cast::<u8>(), in_ptr, s.input.len() * 4) };
        let mut push_bytes: Vec<u8> = s
            .push
            .iter()
            .flat_map(|p| match *p {
                Push::Word(w) => vec![w],
                Push::InAddr => vec![in_addr as u32, (in_addr >> 32) as u32],
                Push::OutAddr => vec![out_addr as u32, (out_addr >> 32) as u32],
            })
            .flat_map(u32::to_le_bytes)
            .collect();
        if let Some(n) = s.push_bytes {
            if n % 4 != 0 || push_bytes.len() > n as usize {
                return Err(format!("push constants are {} bytes; --push-bytes {n} must be a multiple of 4 and at least that", push_bytes.len()).into());
            }
            push_bytes.resize(n as usize, 0);
        }
        if push_bytes.len() > self.caps.max_push as usize {
            return Err(format!("{}: {} push-constant bytes exceed maxPushConstantsSize {}", self.name, push_bytes.len(), self.caps.max_push).into());
        }
        let binds = [0, 1].map(|b| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE));
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_bytes.len() as u32)];
        let infos = [vk::DescriptorBufferInfo::default().buffer(in_buf).range(vk::WHOLE_SIZE), vk::DescriptorBufferInfo::default().buffer(out_buf).range(vk::WHOLE_SIZE)];
        let pool_sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(2)];
        // SAFETY: valid create infos outliving each call; every object is owned by `job`.
        let set = unsafe {
            job.module = vkr("vkCreateShaderModule", d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(s.spv), None))?;
            job.dsl = vkr("vkCreateDescriptorSetLayout", d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None))?;
            let dsls = [job.dsl];
            let mut li = vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls);
            if !push_bytes.is_empty() {
                li = li.push_constant_ranges(&range);
            }
            job.layout = vkr("vkCreatePipelineLayout", d.create_pipeline_layout(&li, None))?;
            job.dpool = vkr("vkCreateDescriptorPool", d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes), None))?;
            let set = vkr("vkAllocateDescriptorSets", d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(job.dpool).set_layouts(&dsls)))?[0];
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(std::slice::from_ref(info)))
                .collect();
            d.update_descriptor_sets(&writes, &[]);
            set
        };
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(s.req_subgroup.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(job.module).name(c"main");
        if s.req_subgroup.is_some() {
            stage = stage.push_next(&mut req);
            if s.full {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
        }
        let pci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(job.layout)];
        // SAFETY: valid create info; the pipeline is owned by `job`.
        let pipes = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &pci, None) }.map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))?;
        job.pipe = pipes.first().copied().ok_or("no pipeline returned")?;
        let isa = self.amd.as_ref().and_then(|a| {
            // SAFETY: the pipeline is live and was created from this device; its only stage is compute.
            let (bin, dis) = unsafe { (a.get_shader_info_binary(job.pipe, vk::ShaderStageFlags::COMPUTE), a.get_shader_info_disassembly(job.pipe, vk::ShaderStageFlags::COMPUTE)) };
            match (bin, dis) {
                (Ok(binary), Ok(dis)) => Some(Isa { binary, disasm: String::from_utf8_lossy(&dis).trim_end_matches('\0').to_owned() }),
                (b, c) => {
                    eprintln!("oracle: vkGetShaderInfoAMD failed (binary: {:?}, disassembly: {:?})", b.err(), c.err());
                    None
                }
            }
        });
        let timed = self.ts_bits > 0;
        // SAFETY: valid create infos; the objects are owned by `job`; the buffer is recorded once and submitted below.
        let cb = unsafe {
            if timed {
                job.qpool = vkr("vkCreateQueryPool", d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None))?;
            }
            job.cpool = vkr("vkCreateCommandPool", d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.family), None))?;
            job.fence = vkr("vkCreateFence", d.create_fence(&vk::FenceCreateInfo::default(), None))?;
            let cb = vkr("vkAllocateCommandBuffers", d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(job.cpool).command_buffer_count(1)))?[0];
            vkr("vkBeginCommandBuffer", d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()))?;
            if timed {
                d.cmd_reset_query_pool(cb, job.qpool, 0, 2);
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, job.qpool, 0);
            }
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, job.pipe);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, job.layout, 0, &[set], &[]);
            if !push_bytes.is_empty() {
                d.cmd_push_constants(cb, job.layout, vk::ShaderStageFlags::COMPUTE, 0, &push_bytes);
            }
            d.cmd_dispatch(cb, s.groups_x, 1, 1);
            if timed {
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, job.qpool, 1);
            }
            let barrier = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &barrier, &[], &[]);
            vkr("vkEndCommandBuffer", d.end_command_buffer(cb))?;
            cb
        };
        let cbs = [cb];
        let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
        let mut first: Option<Vec<u32>> = None;
        let (mut stable, mut best) = (true, None::<f64>);
        for _ in 0..s.reps.max(1) {
            // SAFETY: the queue is idle (the previous repetition waited on its fence), so zeroing and reading the
            // coherent mapping of `out_bytes` bytes cannot race the GPU; only this thread submits to the queue.
            let (out, ticks) = unsafe {
                std::ptr::write_bytes(out_ptr, 0, out_bytes as usize);
                vkr("vkResetFences", d.reset_fences(&[job.fence]))?;
                vkr("vkQueueSubmit", d.queue_submit(self.queue, &submit, job.fence))?;
                vkr("vkWaitForFences", d.wait_for_fences(&[job.fence], true, u64::MAX))?;
                let mut t = [0u64; 2];
                let ts = if timed { d.get_query_pool_results(job.qpool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).ok().map(|()| t) } else { None };
                (std::slice::from_raw_parts(out_ptr.cast::<u32>(), s.out_words).to_vec(), ts)
            };
            if let Some(t) = ticks {
                let mask = if self.ts_bits >= 64 { u64::MAX } else { (1u64 << self.ts_bits) - 1 };
                let ticks = (t[1] & mask).wrapping_sub(t[0] & mask) & mask;
                let ns = ticks as f64 * f64::from(self.ts_period);
                best = Some(best.map_or(ns, |b: f64| b.min(ns)));
            }
            match &first {
                None => first = Some(out),
                Some(f) => stable &= *f == out,
            }
        }
        Ok(Run { out: first.unwrap_or_default(), stable, gpu_ns: best, isa })
    }
}
