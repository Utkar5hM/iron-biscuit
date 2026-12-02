//! Vulkan objects the harness needs around the production binding code: shaders (`glslc`, then `spirv-val` when
//! the SDK has it), one pipeline per constant path and per image/sampler mapping, the sampled images and the render
//! target. Everything is destroyed by [`Gfx::destroy`] after the device is idle.

use crate::Res;
use ash::vk;
use biscuit_gpu::{Device, ext};

/// Render-target width in pixels; draw `i` writes pixel `i`.
pub const W: u32 = 128;
/// Sampled images are `TEX`×`TEX` `R32G32B32A32_SFLOAT`.
pub const TEX: u32 = 4;
/// Format of the render target (one `uvec4` per draw).
const TARGET: vk::Format = vk::Format::R32G32B32A32_UINT;
const FS: vk::ShaderStageFlags = vk::ShaderStageFlags::FRAGMENT;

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
/// `HeapPushAddress`, bank 0: push data 16..24 = UBO address (rebased), 24..28 = 16 B block index.
const FRAG_HEAP_UBO: &str = r#"#version 460
layout(set = 0, binding = 0, std140) uniform U { uvec4 v[4]; } u;
layout(push_constant) uniform P { layout(offset = 24) uint idx; } pc;
layout(location = 0) out uvec4 o;
void main() { o = u.v[pc.idx]; }
"#;
/// `PushUbo`, bank 0: push-descriptor UBO at binding 0, exact base.
const FRAG_PUSH_UBO: &str = r#"#version 460
layout(set = 0, binding = 0, std140) uniform U { uvec4 v; } u;
layout(location = 0) out uvec4 o;
void main() { o = u.v; }
"#;
/// `Bda`, bank 0: 8 B device address at push-constant offset 16.
const FRAG_BDA: &str = r#"#version 460
#extension GL_EXT_buffer_reference : require
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer C { uvec4 v; };
layout(push_constant) uniform P { layout(offset = 16) C c; } pc;
layout(location = 0) out uvec4 o;
void main() { o = pc.c.v; }
"#;
/// Image + separate sampler. Push bytes 0..16 (the image region): image heap offset, sampler heap offset (heap
/// mappings only), uv.
const FRAG_IMG: &str = r#"#version 460
layout(set = 0, binding = 1) uniform texture2D tex;
layout(set = 0, binding = 2) uniform sampler smp;
layout(push_constant) uniform P { layout(offset = 0) uint img; uint smpi; vec2 uv; } pc;
layout(location = 0) out uvec4 o;
void main() { o = uvec4(texture(sampler2D(tex, smp), pc.uv)); }
"#;

/// Push offset of the image region (`biscuit-gpu`'s layout); the shaders above hard-code these offsets.
pub const IMG_PUSH: u32 = biscuit_gpu::IMAGE_PUSH_OFFSET;
const _: () = assert!(IMG_PUSH == 0 && biscuit_gpu::IMAGE_PUSH_BYTES == 16 && biscuit_gpu::CONSTANT_PUSH_OFFSET == 16);

/// Compiles `glsl` with `glslc` and validates it with `spirv-val` (vulkan1.3) when the SDK has it.
fn compile(name: &str, glsl: &str, spirv_val: &mut u32) -> Res<Vec<u32>> {
    let dir = std::env::temp_dir().join(format!("biscuit-slice2-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let (src, out) = (dir.join(name), dir.join(format!("{name}.spv")));
    std::fs::write(&src, glsl)?;
    let tool = |t: &str| match std::env::var_os("VULKAN_SDK") {
        Some(sdk) => std::path::Path::new(&sdk).join("Bin").join(t),
        None => t.into(),
    };
    let glslc = tool("glslc");
    let status = std::process::Command::new(&glslc).args(["--target-env=vulkan1.3", "-O"]).arg(&src).arg("-o").arg(&out).status();
    if !status.map_err(|e| format!("cannot run {}: {e}", glslc.display()))?.success() {
        return Err(format!("glslc failed on {name}").into());
    }
    if let Ok(val) = std::process::Command::new(tool("spirv-val")).args(["--target-env", "vulkan1.3"]).arg(&out).status() {
        if !val.success() {
            return Err(format!("spirv-val rejected {name}").into());
        }
        *spirv_val += 1;
    }
    let words = ash::util::read_spv(&mut std::io::Cursor::new(std::fs::read(&out)?))?;
    let _ = std::fs::remove_dir_all(&dir);
    Ok(words)
}

/// The sampler state of address mode `mode`: nearest filtering, so every sample is one exact texel.
pub fn sampler_info(mode: vk::SamplerAddressMode) -> vk::SamplerCreateInfo<'static> {
    vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(mode)
        .address_mode_v(mode)
        .address_mode_w(mode)
        .max_lod(0.0)
}

/// A graphics pipeline and the layout its push state is recorded against (null on heap pipelines).
#[derive(Clone, Copy)]
pub struct Pipe {
    pub pipe: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

/// One sampled image.
pub struct Image {
    pub image: vk::Image,
    memory: vk::DeviceMemory,
    pub view: vk::ImageView,
}

/// Owner of the harness's Vulkan objects.
pub struct Gfx {
    dev: ash::Device,
    mem: vk::PhysicalDeviceMemoryProperties,
    vert: vk::ShaderModule,
    img: Option<vk::ShaderModule>,
    modules: Vec<vk::ShaderModule>,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    layouts: Vec<vk::PipelineLayout>,
    pipes: Vec<vk::Pipeline>,
    pub images: Vec<Image>,
    pub target: Option<Image>,
    /// Target height in pixels.
    pub h: u32,
    /// Shaders accepted by `spirv-val`.
    pub spirv_val: u32,
}

impl Gfx {
    /// Compiles the shared vertex shader; `h` is the render-target height.
    pub fn new(dev: &Device, h: u32) -> Res<Self> {
        let mut g = Self {
            dev: dev.device.clone(),
            mem: dev.memory,
            vert: vk::ShaderModule::null(),
            img: None,
            modules: Vec::new(),
            set_layouts: Vec::new(),
            layouts: Vec::new(),
            pipes: Vec::new(),
            images: Vec::new(),
            target: None,
            h,
            spirv_val: 0,
        };
        g.vert = g.module("s2.vert", VERT)?;
        Ok(g)
    }

    fn module(&mut self, name: &str, glsl: &str) -> Res<vk::ShaderModule> {
        let code = compile(name, glsl, &mut self.spirv_val)?;
        // SAFETY: SPIR-V from glslc (validated by spirv-val when present); destroyed in `destroy`.
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)? };
        self.modules.push(m);
        Ok(m)
    }

    /// The image fragment shader, compiled once.
    fn img_module(&mut self) -> Res<vk::ShaderModule> {
        if let Some(m) = self.img {
            return Ok(m);
        }
        let m = self.module("img.frag", FRAG_IMG)?;
        self.img = Some(m);
        Ok(m)
    }

    /// A push-descriptor set layout of `bindings` and a pipeline layout with it and `push` (offset, size).
    fn push_layout(&mut self, bindings: &[(u32, vk::DescriptorType)], push: Option<(u32, u32)>) -> Res<vk::PipelineLayout> {
        let b: Vec<_> = bindings.iter().map(|&(n, ty)| vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(ty).descriptor_count(1).stage_flags(FS)).collect();
        let mut sets = Vec::new();
        if !b.is_empty() {
            let info = vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&b);
            // SAFETY: valid create info; destroyed in `destroy`.
            let set = unsafe { self.dev.create_descriptor_set_layout(&info, None)? };
            self.set_layouts.push(set);
            sets.push(set);
        }
        let ranges: Vec<_> = push.iter().map(|&(offset, size)| vk::PushConstantRange::default().stage_flags(FS).offset(offset).size(size)).collect();
        // SAFETY: as above.
        let layout = unsafe { self.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges), None)? };
        self.layouts.push(layout);
        Ok(layout)
    }

    /// A point-list pipeline writing `TARGET`; heap pipelines take `mappings` and no layout.
    fn pipeline(&mut self, frag: vk::ShaderModule, layout: vk::PipelineLayout, mappings: &[ext::DescriptorSetAndBindingMapping]) -> Res<Pipe> {
        let spec_data = [W, self.h];
        let entries = [vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4), vk::SpecializationMapEntry::default().constant_id(1).offset(4).size(4)];
        // SAFETY: `spec_data` is plain `u32`s; viewing them as bytes is sound.
        let bytes = unsafe { std::slice::from_raw_parts(spec_data.as_ptr().cast::<u8>(), 8) };
        let spec = vk::SpecializationInfo::default().map_entries(&entries).data(bytes);
        let mut map_info = ext::ShaderDescriptorSetAndBindingMappingInfo {
            s_type: ext::STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO,
            p_next: std::ptr::null(),
            mapping_count: mappings.len() as u32,
            p_mappings: mappings.as_ptr(),
        };
        let heap = layout == vk::PipelineLayout::null();
        let mut fstage = vk::PipelineShaderStageCreateInfo::default().stage(FS).module(frag).name(c"main");
        if heap {
            fstage = fstage.push_next(&mut map_info);
        }
        let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(self.vert).name(c"main").specialization_info(&spec), fstage];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::POINT_LIST);
        let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: W as f32, height: self.h as f32, min_depth: 0.0, max_depth: 1.0 }];
        let scissors = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: self.h } }];
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let formats = [TARGET];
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
        // SAFETY: every create-info struct outlives the call; the pipeline is destroyed in `destroy`.
        let pipe = *unsafe { self.dev.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }.map_err(|(_, e)| e)?.first().ok_or("no pipeline")?;
        self.pipes.push(pipe);
        Ok(Pipe { pipe, layout })
    }

    /// The constant-bank-0 pipeline of `path` (spec 08 section 3 shader layouts).
    pub fn constant_pipeline(&mut self, path: biscuit_gpu::ConstantPath) -> Res<Pipe> {
        use biscuit_gpu::ConstantPath as P;
        match path {
            P::HeapPushAddress => {
                let frag = self.module("heap_ubo.frag", FRAG_HEAP_UBO)?;
                let map = [ext::DescriptorSetAndBindingMapping::push_address(0, 0, ext::SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT, biscuit_gpu::CONSTANT_PUSH_OFFSET)];
                self.pipeline(frag, vk::PipelineLayout::null(), &map)
            }
            P::PushUbo => {
                let frag = self.module("push_ubo.frag", FRAG_PUSH_UBO)?;
                let layout = self.push_layout(&[(0, vk::DescriptorType::UNIFORM_BUFFER)], None)?;
                self.pipeline(frag, layout, &[])
            }
            P::Bda => {
                let frag = self.module("bda.frag", FRAG_BDA)?;
                let layout = self.push_layout(&[], Some((biscuit_gpu::CONSTANT_PUSH_OFFSET, 8)))?;
                self.pipeline(frag, layout, &[])
            }
        }
    }

    /// Heap image pipeline: image at push-index byte offset (push data 0); sampler embedded (`Some`) or at the
    /// push-index byte offset of the sampler heap (push data 4).
    pub fn heap_image_pipeline(&mut self, embedded: Option<&vk::SamplerCreateInfo<'static>>) -> Res<Pipe> {
        let frag = self.img_module()?;
        let push_index = |binding: u32, mask: u32, push_offset: u32| ext::DescriptorSetAndBindingMapping {
            s_type: ext::STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING,
            p_next: std::ptr::null(),
            descriptor_set: 0,
            first_binding: binding,
            binding_count: 1,
            resource_mask: mask,
            source: ext::DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX,
            source_data: ext::DescriptorMappingSourceData {
                push_index: ext::DescriptorMappingSourcePushIndex {
                    heap_offset: 0,
                    push_offset,
                    heap_index_stride: 1,
                    heap_array_stride: 0,
                    p_embedded_sampler: std::ptr::null(),
                    use_combined_image_sampler_index: vk::FALSE,
                    sampler_heap_offset: 0,
                    sampler_push_offset: 0,
                    sampler_heap_index_stride: 0,
                    sampler_heap_array_stride: 0,
                },
            },
        };
        let image = push_index(1, ext::SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT, IMG_PUSH);
        let sampler = match embedded {
            Some(info) => ext::DescriptorSetAndBindingMapping {
                source: ext::DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET,
                source_data: ext::DescriptorMappingSourceData {
                    constant_offset: ext::DescriptorMappingSourceConstantOffset {
                        heap_offset: 0,
                        heap_array_stride: 0,
                        p_embedded_sampler: info,
                        sampler_heap_offset: 0,
                        sampler_heap_array_stride: 0,
                    },
                },
                ..push_index(2, ext::SPIRV_RESOURCE_TYPE_SAMPLER_BIT, 0)
            },
            None => push_index(2, ext::SPIRV_RESOURCE_TYPE_SAMPLER_BIT, IMG_PUSH + 4),
        };
        self.pipeline(frag, vk::PipelineLayout::null(), &[image, sampler])
    }

    /// Push-descriptor image pipeline: image at binding 1, sampler at binding 2, push constants 0..16.
    pub fn push_image_pipeline(&mut self) -> Res<Pipe> {
        let frag = self.img_module()?;
        let layout = self.push_layout(&[(1, vk::DescriptorType::SAMPLED_IMAGE), (2, vk::DescriptorType::SAMPLER)], Some((IMG_PUSH, biscuit_gpu::IMAGE_PUSH_BYTES)))?;
        self.pipeline(frag, layout, &[])
    }

    fn image(&mut self, w: u32, h: u32, format: vk::Format, usage: vk::ImageUsageFlags) -> Res<Image> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage);
        type F = vk::MemoryPropertyFlags;
        // SAFETY: valid create infos; destroyed in `destroy` (also on the failure paths, via `images`/`target`).
        unsafe {
            let image = self.dev.create_image(&info, None)?;
            let mut img = Image { image, memory: vk::DeviceMemory::null(), view: vk::ImageView::null() };
            let req = self.dev.get_image_memory_requirements(image);
            let Some(ty) = biscuit_gpu::caps::pick(&self.mem, req.memory_type_bits, &[(F::DEVICE_LOCAL, F::empty()), (F::empty(), F::empty())]) else {
                self.dev.destroy_image(image, None);
                return Err("no image memory type".into());
            };
            img.memory = self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None)?;
            self.dev.bind_image_memory(image, img.memory, 0)?;
            img.view = self.dev.create_image_view(&view_info(image, format), None)?;
            Ok(img)
        }
    }

    /// `n` sampled images; filled by [`Gfx::upload`].
    pub fn sampled_images(&mut self, n: usize) -> Res<()> {
        for _ in 0..n {
            let img = self.image(TEX, TEX, vk::Format::R32G32B32A32_SFLOAT, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)?;
            self.images.push(img);
        }
        Ok(())
    }

    /// The `W`×`h` render target.
    pub fn render_target(&mut self) -> Res<()> {
        let t = self.image(W, self.h, TARGET, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)?;
        self.target = Some(t);
        Ok(())
    }

    /// Records the upload of every sampled image from `staging` at `offset` (image `k` texel data `k`) and the
    /// transition to `sampled` (the production `layout_for(unified, Sampled)`). With unified layouts the copy also
    /// runs in `GENERAL`.
    ///
    /// # Safety
    /// `cb` is recording outside a render pass; `staging` holds the texels.
    pub unsafe fn upload(&self, cb: vk::CommandBuffer, staging: vk::Buffer, offset: u64, unified: bool, sampled: vk::ImageLayout) {
        let copy_layout = if unified { vk::ImageLayout::GENERAL } else { vk::ImageLayout::TRANSFER_DST_OPTIMAL };
        let bytes = u64::from(TEX * TEX) * 16;
        for (k, img) in self.images.iter().enumerate() {
            let to_dst = image_barrier(img.image, vk::ImageLayout::UNDEFINED, copy_layout, (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE), (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE));
            let to_read = image_barrier(img.image, copy_layout, sampled, (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE), (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ));
            let region = vk::BufferImageCopy::default()
                .buffer_offset(offset + k as u64 * bytes)
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: TEX, height: TEX, depth: 1 });
            // SAFETY: caller contract; the image and buffer are live and the region lies inside both.
            unsafe {
                self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&[to_dst]));
                self.dev.cmd_copy_buffer_to_image(cb, staging, img.image, copy_layout, &[region]);
                self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&[to_read]));
            }
        }
    }

    /// Destroys every object.
    ///
    /// # Safety
    /// The device is idle.
    pub unsafe fn destroy(&mut self) {
        let d = &self.dev;
        // SAFETY: caller contract; every handle was created from `d` and is destroyed once.
        unsafe {
            for p in self.pipes.drain(..) {
                d.destroy_pipeline(p, None);
            }
            for l in self.layouts.drain(..) {
                d.destroy_pipeline_layout(l, None);
            }
            for s in self.set_layouts.drain(..) {
                d.destroy_descriptor_set_layout(s, None);
            }
            for m in self.modules.drain(..) {
                d.destroy_shader_module(m, None);
            }
            for img in self.images.drain(..).chain(self.target.take()) {
                d.destroy_image_view(img.view, None);
                d.destroy_image(img.image, None);
                d.free_memory(img.memory, None);
            }
        }
    }
}

/// The 2D colour view of `image` (also the `pView` of a heap image descriptor).
pub fn view_info(image: vk::Image, format: vk::Format) -> vk::ImageViewCreateInfo<'static> {
    let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
    vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range)
}

/// A colour image barrier from `(stage, access)` in `old` to `(stage, access)` in `new`.
pub fn image_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) -> vk::ImageMemoryBarrier2<'static> {
    let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)
        .old_layout(old)
        .new_layout(new)
        .image(image)
        .subresource_range(range)
}
