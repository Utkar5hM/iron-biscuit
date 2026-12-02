//! Graphics runner for `oracle gfx-diff`: draws one VS + PS pair (no vertex input: the vertex shader builds its
//! geometry from `VertexIndex`) into a 64 x 64 `R8G8B8A8_UNORM` offscreen target with dynamic rendering, reads the
//! pixels back and, on a device with `VK_AMD_shader_info`, returns the driver's VS and PS binaries.
//!
//! Every draw owns its objects (fixed textures, one sampler, the target, a readback buffer) and frees them on drop. The
//! textures are uploaded by a one-time submission; the draw is then submitted `reps` times, each after the readback
//! buffer is re-zeroed, and every repetition must produce the same pixels.

use crate::Res;
use crate::gpu::{Ctx, Isa};
use ash::vk;

/// Side of the square render target in pixels.
pub const SIZE: u32 = 64;
const TARGET: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// One of the fixed textures every case may bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tex {
    /// 8 x 8 `R8G8B8A8_UNORM`.
    Pattern,
    /// 4 x 4 x 6 cube-compatible `R8G8B8A8_UNORM`.
    Cube,
    /// 8 x 8 `R8G8B8A8_SRGB` (sampled-only: no `STORAGE_IMAGE` feature on either GPU).
    Srgb,
    /// 8 x 8 `R4G4_UNORM_PACK8` (sampled-only on both GPUs; `k / 15` reaches an 8-bit target exactly as `17 k`).
    Unorm4,
    /// 4 x 4 `R8G8B8A8_UNORM` elements of the bindless array (0..4).
    Array(u8),
}

impl Tex {
    const ALL: [Tex; 8] =
        [Tex::Pattern, Tex::Cube, Tex::Srgb, Tex::Unorm4, Tex::Array(0), Tex::Array(1), Tex::Array(2), Tex::Array(3)];

    fn shape(self) -> (u32, u32, vk::Format) {
        match self {
            Tex::Pattern => (8, 1, TARGET),
            Tex::Cube => (4, 6, TARGET),
            Tex::Srgb => (8, 1, vk::Format::R8G8B8A8_SRGB),
            Tex::Unorm4 => (8, 1, vk::Format::R4G4_UNORM_PACK8),
            Tex::Array(_) => (4, 1, TARGET),
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|&t| t == self).unwrap_or(0)
    }

    /// Deterministic texel bytes (xorshift32 seeded per texture).
    fn data(self) -> Vec<u8> {
        let (side, layers, format) = self.shape();
        let texel = if format == vk::Format::R4G4_UNORM_PACK8 { 1 } else { 4 };
        let mut x = 0x9e37_79b9u32 ^ (self.index() as u32).wrapping_mul(0x85eb_ca6b);
        (0..side * side * layers)
            .flat_map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x.to_le_bytes().into_iter().take(texel)
            })
            .collect()
    }
}

/// Image view type of a binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// 2D.
    D2,
    /// Cube (6 layers).
    Cube,
    /// Cube array (one cube).
    CubeArray,
    /// 2D array over every layer (cube texel access, spec 15 §3).
    D2Array,
}

/// What one binding of descriptor set 0 holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Desc {
    /// `COMBINED_IMAGE_SAMPLER` with the shared sampler.
    Combined(Tex, View),
    /// `SAMPLED_IMAGE` array (one element per texture).
    Sampled(Vec<Tex>, View),
    /// `SAMPLER` (the shared nearest-filter sampler).
    Sampler,
}

impl Desc {
    fn ty(&self) -> vk::DescriptorType {
        match self {
            Desc::Combined(..) => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            Desc::Sampled(..) => vk::DescriptorType::SAMPLED_IMAGE,
            Desc::Sampler => vk::DescriptorType::SAMPLER,
        }
    }

    fn count(&self) -> u32 {
        match self {
            Desc::Sampled(t, _) => t.len() as u32,
            _ => 1,
        }
    }
}

/// What to draw.
pub struct Draw<'a> {
    /// Vertex shader SPIR-V (entry `main`).
    pub vs: &'a [u32],
    /// Fragment shader SPIR-V (entry `main`).
    pub fs: &'a [u32],
    /// Vertices of the triangle list.
    pub vertices: u32,
    /// Descriptor set 0: `(binding, contents)`, visible to both stages.
    pub set: &'a [(u32, Desc)],
    /// Submissions (at least 1).
    pub reps: u32,
}

/// Result of [`Ctx::draw`].
pub struct DrawOut {
    /// `SIZE * SIZE` packed `R8G8B8A8_UNORM` pixels, row-major.
    pub pixels: Vec<u32>,
    /// Every repetition produced the same pixels.
    pub stable: bool,
    /// AMD VS and PS binaries (`VK_AMD_shader_info`).
    pub isa: [Option<Isa>; 2],
}

fn vkr<T>(what: &str, r: Result<T, vk::Result>) -> Res<T> {
    r.map_err(|e| format!("{what}: {e}").into())
}

/// Handles of one draw; null handles are legal arguments to every destroy call, so `Drop` frees whatever exists.
struct Job<'a> {
    dev: &'a ash::Device,
    bufs: Vec<(vk::Buffer, vk::DeviceMemory)>,
    images: Vec<(vk::Image, vk::DeviceMemory)>,
    views: Vec<vk::ImageView>,
    sampler: vk::Sampler,
    modules: Vec<vk::ShaderModule>,
    dsl: vk::DescriptorSetLayout,
    dpool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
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
            d.destroy_pipeline(self.pipe, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.dpool, None);
            d.destroy_descriptor_set_layout(self.dsl, None);
            for &m in &self.modules {
                d.destroy_shader_module(m, None);
            }
            d.destroy_sampler(self.sampler, None);
            for &v in &self.views {
                d.destroy_image_view(v, None);
            }
            for &(i, m) in &self.images {
                d.destroy_image(i, None);
                d.free_memory(m, None);
            }
            for &(b, m) in &self.bufs {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
        }
    }
}

impl Job<'_> {
    fn memory(&self, ctx: &Ctx, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags) -> Res<vk::DeviceMemory> {
        let types = ctx.mem_props().memory_types_as_slice();
        let ty = (0..types.len())
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && types.get(i).is_some_and(|t| t.property_flags.contains(want)))
            .ok_or("no suitable memory type")?;
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty as u32);
        // SAFETY: valid allocate info; the memory is freed by this job.
        vkr("vkAllocateMemory", unsafe { self.dev.allocate_memory(&ai, None) })
    }

    /// A host-visible coherent buffer and its mapping.
    fn host_buffer(&mut self, ctx: &Ctx, bytes: u64, usage: vk::BufferUsageFlags) -> Res<(vk::Buffer, *mut u8)> {
        let d = self.dev;
        // SAFETY: valid create info; the buffer is owned by this job.
        let buf = vkr("vkCreateBuffer", unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(usage), None) })?;
        self.bufs.push((buf, vk::DeviceMemory::null()));
        // SAFETY: live buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let mem = self.memory(ctx, req, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        if let Some(slot) = self.bufs.last_mut() {
            slot.1 = mem;
        }
        // SAFETY: fresh allocation bound once and mapped whole.
        unsafe {
            vkr("vkBindBufferMemory", d.bind_buffer_memory(buf, mem, 0))?;
            let ptr = vkr("vkMapMemory", d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))?.cast::<u8>();
            Ok((buf, ptr))
        }
    }

    /// A device-local optimal-tiling 2D image (`layers` layers, cube-compatible when 6).
    fn image(&mut self, ctx: &Ctx, side: u32, layers: u32, format: vk::Format, usage: vk::ImageUsageFlags) -> Res<vk::Image> {
        let d = self.dev;
        let flags = if layers == 6 { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() };
        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: side, height: side, depth: 1 })
            .mip_levels(1)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info; the image is owned by this job.
        let img = vkr("vkCreateImage", unsafe { d.create_image(&info, None) })?;
        self.images.push((img, vk::DeviceMemory::null()));
        // SAFETY: live image.
        let req = unsafe { d.get_image_memory_requirements(img) };
        let mem = self.memory(ctx, req, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        if let Some(slot) = self.images.last_mut() {
            slot.1 = mem;
        }
        // SAFETY: fresh allocation bound once.
        vkr("vkBindImageMemory", unsafe { d.bind_image_memory(img, mem, 0) })?;
        Ok(img)
    }

    fn view(&mut self, img: vk::Image, ty: vk::ImageViewType, format: vk::Format, layers: u32) -> Res<vk::ImageView> {
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(layers);
        let info = vk::ImageViewCreateInfo::default().image(img).view_type(ty).format(format).subresource_range(range);
        // SAFETY: valid create info over a live image; the view is owned by this job.
        let v = vkr("vkCreateImageView", unsafe { self.dev.create_image_view(&info, None) })?;
        self.views.push(v);
        Ok(v)
    }

    /// Records, submits and waits for one command buffer.
    fn once(&self, ctx: &Ctx, record: impl FnOnce(vk::CommandBuffer)) -> Res<()> {
        let d = self.dev;
        let (queue, _) = ctx.queue();
        // SAFETY: the pool and fence are live; the buffer is recorded, submitted and waited before returning.
        unsafe {
            let cb = vkr("vkAllocateCommandBuffers", d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.cpool).command_buffer_count(1)))?[0];
            vkr("vkBeginCommandBuffer", d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)))?;
            record(cb);
            vkr("vkEndCommandBuffer", d.end_command_buffer(cb))?;
            let cbs = [cb];
            vkr("vkResetFences", d.reset_fences(&[self.fence]))?;
            vkr("vkQueueSubmit", d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], self.fence))?;
            vkr("vkWaitForFences", d.wait_for_fences(&[self.fence], true, u64::MAX))?;
            d.free_command_buffers(self.cpool, &cbs);
        }
        Ok(())
    }
}

fn layout_barrier(img: vk::Image, layers: u32, from: (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout), to: (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout)) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(from.0)
        .src_access_mask(from.1)
        .old_layout(from.2)
        .dst_stage_mask(to.0)
        .dst_access_mask(to.1)
        .new_layout(to.2)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(layers))
}

impl Ctx {
    /// Draws `d` `reps` times and reads the pixels back.
    pub fn draw(&self, d: &Draw<'_>) -> Res<DrawOut> {
        if !self.caps.gfx.graphics {
            return Err(format!("{}: no graphics queue with dynamic rendering, synchronization2 and demote", self.name).into());
        }
        let dev = self.dev();
        let (queue, family) = self.queue();
        let mut job = Job {
            dev,
            bufs: Vec::new(),
            images: Vec::new(),
            views: Vec::new(),
            sampler: vk::Sampler::null(),
            modules: Vec::new(),
            dsl: vk::DescriptorSetLayout::null(),
            dpool: vk::DescriptorPool::null(),
            layout: vk::PipelineLayout::null(),
            pipe: vk::Pipeline::null(),
            cpool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
        };
        // SAFETY: valid create infos; the objects are owned by `job`.
        unsafe {
            job.cpool = vkr("vkCreateCommandPool", dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None))?;
            job.fence = vkr("vkCreateFence", dev.create_fence(&vk::FenceCreateInfo::default(), None))?;
            let si = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .max_lod(0.0);
            job.sampler = vkr("vkCreateSampler", dev.create_sampler(&si, None))?;
        }
        // Textures used by the set, uploaded once.
        let mut used: Vec<Tex> = Vec::new();
        for (_, desc) in d.set {
            let texs: &[Tex] = match desc {
                Desc::Combined(t, _) => std::slice::from_ref(t),
                Desc::Sampled(t, _) => t,
                Desc::Sampler => &[],
            };
            for &t in texs {
                if !used.contains(&t) {
                    used.push(t);
                }
            }
        }
        let mut imgs = Vec::new();
        let total: usize = used.iter().map(|t| t.data().len()).sum();
        let (staging, sptr) = job.host_buffer(self, total.max(4) as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let mut at = 0usize;
        for &t in &used {
            let (side, layers, format) = t.shape();
            let img = job.image(self, side, layers, format, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)?;
            let bytes = t.data();
            // SAFETY: the staging mapping holds `total` bytes and `at + bytes.len() <= total`.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), sptr.add(at), bytes.len()) };
            imgs.push((t, img, at as u64));
            at += bytes.len();
        }
        job.once(self, |cb| {
            let none = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE, vk::ImageLayout::UNDEFINED);
            let dst = (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let read = (vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::VERTEX_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let pre: Vec<_> = imgs.iter().map(|&(t, i, _)| layout_barrier(i, t.shape().1, none, dst)).collect();
            let post: Vec<_> = imgs.iter().map(|&(t, i, _)| layout_barrier(i, t.shape().1, dst, read)).collect();
            // SAFETY: `cb` is recording; every image and the staging buffer are live.
            unsafe {
                dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&pre));
                for &(t, img, off) in &imgs {
                    let (side, layers, _) = t.shape();
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(off)
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(layers))
                        .image_extent(vk::Extent3D { width: side, height: side, depth: 1 });
                    dev.cmd_copy_buffer_to_image(cb, staging, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
                }
                dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&post));
            }
        })?;
        // Descriptor set.
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let binds: Vec<_> = d.set.iter().map(|(b, desc)| vk::DescriptorSetLayoutBinding::default().binding(*b).descriptor_type(desc.ty()).descriptor_count(desc.count()).stage_flags(stages)).collect();
        let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
        for (_, desc) in d.set {
            match sizes.iter_mut().find(|s| s.ty == desc.ty()) {
                Some(s) => s.descriptor_count += desc.count(),
                None => sizes.push(vk::DescriptorPoolSize::default().ty(desc.ty()).descriptor_count(desc.count())),
            }
        }
        let mut infos: Vec<Vec<vk::DescriptorImageInfo>> = Vec::new();
        for (_, desc) in d.set {
            let mut list = Vec::new();
            let texs: Vec<(Tex, View)> = match desc {
                Desc::Combined(t, v) => vec![(*t, *v)],
                Desc::Sampled(ts, v) => ts.iter().map(|&t| (t, *v)).collect(),
                Desc::Sampler => Vec::new(),
            };
            for (t, v) in texs {
                let img = imgs.iter().find(|x| x.0 == t).map(|x| x.1).ok_or("texture not uploaded")?;
                let (_, layers, format) = t.shape();
                let ty = match v {
                    View::D2 => vk::ImageViewType::TYPE_2D,
                    View::Cube => vk::ImageViewType::CUBE,
                    View::CubeArray => vk::ImageViewType::CUBE_ARRAY,
                    View::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
                };
                if v != View::D2 && layers != 6 {
                    return Err(format!("{t:?} cannot be viewed as {v:?}").into());
                }
                let view = job.view(img, ty, format, layers)?;
                list.push(vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).sampler(job.sampler));
            }
            if matches!(desc, Desc::Sampler) {
                list.push(vk::DescriptorImageInfo::default().sampler(job.sampler));
            }
            infos.push(list);
        }
        let set = if d.set.is_empty() {
            None
        } else {
            // SAFETY: valid create infos outliving each call; the objects are owned by `job`.
            unsafe {
                job.dsl = vkr("vkCreateDescriptorSetLayout", dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None))?;
                job.dpool = vkr("vkCreateDescriptorPool", dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None))?;
                let dsls = [job.dsl];
                let set = vkr("vkAllocateDescriptorSets", dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(job.dpool).set_layouts(&dsls)))?[0];
                let writes: Vec<_> = d.set.iter().zip(&infos).map(|((b, desc), info)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(*b).descriptor_type(desc.ty()).image_info(info)).collect();
                dev.update_descriptor_sets(&writes, &[]);
                Some(set)
            }
        };
        // Pipeline.
        let dsls = [job.dsl];
        // SAFETY: valid create infos; the objects are owned by `job`.
        unsafe {
            let li = if set.is_some() { vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls) } else { vk::PipelineLayoutCreateInfo::default() };
            job.layout = vkr("vkCreatePipelineLayout", dev.create_pipeline_layout(&li, None))?;
            for code in [d.vs, d.fs] {
                let m = vkr("vkCreateShaderModule", dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None))?;
                job.modules.push(m);
            }
        }
        let stage_infos = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(job.modules[0]).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(job.modules[1]).name(c"main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let formats = [TARGET];
        let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let gpi = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stage_infos)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cbs)
            .dynamic_state(&ds)
            .layout(job.layout)
            .push_next(&mut ri)];
        // SAFETY: valid create info; the pipeline is owned by `job`.
        let pipes = unsafe { dev.create_graphics_pipelines(vk::PipelineCache::null(), &gpi, None) }.map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))?;
        job.pipe = pipes.first().copied().ok_or("no pipeline returned")?;
        let isa = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT].map(|st| {
            let a = self.amd_info()?;
            // SAFETY: the pipeline is live and was created from this device with both stages.
            let (bin, dis) = unsafe { (a.get_shader_info_binary(job.pipe, st), a.get_shader_info_disassembly(job.pipe, st)) };
            match (bin, dis) {
                (Ok(binary), Ok(dis)) => Some(Isa { binary, disasm: String::from_utf8_lossy(&dis).trim_end_matches('\0').to_owned() }),
                (b, c) => {
                    eprintln!("oracle: vkGetShaderInfoAMD({st:?}) failed (binary: {:?}, disassembly: {:?})", b.err(), c.err());
                    None
                }
            }
        });
        // Target and readback.
        let target = job.image(self, SIZE, 1, TARGET, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)?;
        let tview = job.view(target, vk::ImageViewType::TYPE_2D, TARGET, 1)?;
        let bytes = (SIZE * SIZE * 4) as usize;
        let (rb, rptr) = job.host_buffer(self, bytes as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
        // SAFETY: valid allocate info; the pool owns the buffer.
        let cb = unsafe { vkr("vkAllocateCommandBuffers", dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(job.cpool).command_buffer_count(1)))?[0] };
        let full = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: SIZE, height: SIZE } };
        // SAFETY: `cb` is recorded once; every object it names is live and owned by `job`.
        unsafe {
            vkr("vkBeginCommandBuffer", dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()))?;
            let pre = [layout_barrier(target, 1, (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::NONE, vk::ImageLayout::UNDEFINED), (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL))];
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&pre));
            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(tview)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
            dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(full).layer_count(1).color_attachments(&att));
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, job.pipe);
            dev.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 }]);
            dev.cmd_set_scissor(cb, 0, &[full]);
            if let Some(s) = set {
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, job.layout, 0, &[s], &[]);
            }
            dev.cmd_draw(cb, d.vertices, 1, 0, 0);
            dev.cmd_end_rendering(cb);
            let post = [layout_barrier(target, 1, (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL), (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ, vk::ImageLayout::TRANSFER_SRC_OPTIMAL))];
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&post));
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 });
            dev.cmd_copy_image_to_buffer(cb, target, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb, &[region]);
            let host = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(rb)
                .size(vk::WHOLE_SIZE)];
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().buffer_memory_barriers(&host));
            vkr("vkEndCommandBuffer", dev.end_command_buffer(cb))?;
        }
        let cbs = [cb];
        let (mut first, mut stable) = (None::<Vec<u32>>, true);
        for _ in 0..d.reps.max(1) {
            // SAFETY: the queue is idle (the previous repetition waited on its fence), so zeroing and reading the
            // coherent mapping of `bytes` bytes cannot race the GPU; only this thread submits to the queue.
            let px = unsafe {
                std::ptr::write_bytes(rptr, 0, bytes);
                vkr("vkResetFences", dev.reset_fences(&[job.fence]))?;
                vkr("vkQueueSubmit", dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], job.fence))?;
                vkr("vkWaitForFences", dev.wait_for_fences(&[job.fence], true, u64::MAX))?;
                std::slice::from_raw_parts(rptr.cast::<u32>(), bytes / 4).to_vec()
            };
            match &first {
                None => first = Some(px),
                Some(f) => stable &= *f == px,
            }
        }
        Ok(DrawOut { pixels: first.unwrap_or_default(), stable, isa })
    }
}
