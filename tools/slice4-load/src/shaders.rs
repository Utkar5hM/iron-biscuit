//! Tool-side shaders and pipelines (spec 12 §9): `glslc` + `spirv-val` from the Vulkan SDK, the generated
//! `quad.frag` texture switches, the instgen compute pipelines (lifted and glslc, classic layout, 32 B push) and the
//! two graphics pipelines of P4 (descriptor heap on the RTX, push descriptors on the iGPU). Everything is destroyed
//! by [`Pipes::destroy`] once the device is idle.

use crate::{Res, abi};
use ash::vk;
use biscuit_gpu::{Device, ext};
use std::path::{Path, PathBuf};
use std::process::Command;

/// `$VULKAN_SDK/Bin/<tool>`, or the bare name.
fn tool(name: &str) -> PathBuf {
    match std::env::var_os("VULKAN_SDK") {
        Some(sdk) => Path::new(&sdk).join("Bin").join(name),
        None => name.into(),
    }
}

/// Scratch directory for shader files (per process).
pub fn scratch() -> Res<PathBuf> {
    let dir = std::env::temp_dir().join(format!("biscuit-slice4-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// `spirv-val --target-env <env>` on `words`; `Err` carries the log.
pub fn spirv_val(name: &str, words: &[u32], envs: &[&str]) -> Res<()> {
    let path = scratch()?.join(format!("{name}.val.spv"));
    std::fs::write(&path, words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
    for env in envs {
        let out = Command::new(tool("spirv-val")).args(["--target-env", env]).arg(&path).output().map_err(|e| format!("cannot run spirv-val: {e}"))?;
        if !out.status.success() {
            return Err(format!("spirv-val {env} rejected {name}: {}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)).into());
        }
    }
    Ok(())
}

/// Compiles GLSL `src` (stage from `stage`, e.g. "comp") with `glslc --target-env=vulkan1.3 -O` plus `defines`, then
/// `spirv-val` vulkan1.3.
pub fn glslc(name: &str, stage: &str, src: &str, defines: &[&str]) -> Res<Vec<u32>> {
    let dir = scratch()?;
    let (input, out) = (dir.join(format!("{name}.{stage}")), dir.join(format!("{name}.{stage}.spv")));
    std::fs::write(&input, src)?;
    let mut cmd = Command::new(tool("glslc"));
    cmd.args(["--target-env=vulkan1.3", "-O"]).args(defines.iter().map(|d| format!("-D{d}"))).arg(&input).arg("-o").arg(&out);
    let o = cmd.output().map_err(|e| format!("cannot run glslc: {e}"))?;
    if !o.status.success() {
        return Err(format!("glslc failed on {name}: {}", String::from_utf8_lossy(&o.stderr)).into());
    }
    let words = ash::util::read_spv(&mut std::io::Cursor::new(std::fs::read(&out)?))?;
    spirv_val(name, &words, &["vulkan1.3"])?;
    Ok(words)
}

/// How P4 binds textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// Descriptor heap: `texture2DArray tex[slots]` over the resource heap (`first` = heap offset of slot 0,
    /// `stride` = slot stride); one draw per path, `tex_slot` = heap slot index.
    Heap { slots: u32, first: u64, stride: u64 },
    /// Push descriptors: 8 images at bindings 1..=8 per draw batch, `tex_slot` = 0..8.
    Push,
}

/// `quad.frag` with the `@TEXTURES@` marker replaced by declarations and the constant-index switches.
pub fn quad_frag(b: Binding) -> String {
    let n = match b {
        Binding::Heap { slots, .. } => slots,
        Binding::Push => abi::TEXTURES_PER_DRAW as u32,
    };
    let tex = |k: u32| match b {
        Binding::Heap { .. } => format!("tex[{k}]"),
        Binding::Push => format!("t{k}"),
    };
    let mut s = String::new();
    match b {
        Binding::Heap { slots, .. } => s.push_str(&format!("layout(set = 0, binding = 1) uniform texture2DArray tex[{slots}];\n")),
        Binding::Push => {
            for k in 0..n {
                s.push_str(&format!("layout(set = 0, binding = {}) uniform texture2DArray t{k};\n", k + 1));
            }
        }
    }
    let switch = |sig: &str, body: &dyn Fn(&str) -> String, default: &str| {
        let mut f = format!("{sig} {{\n    switch (s) {{\n");
        for k in 0..n {
            f.push_str(&format!("    case {k}u: return {};\n", body(&tex(k))));
        }
        f.push_str(&format!("    default: return {default};\n    }}\n}}\n"));
        f
    };
    s.push_str(&switch("int levels(uint s)", &|t| format!("textureQueryLevels({t})"), "1"));
    s.push_str(&switch("ivec3 dims(uint s, int l)", &|t| format!("textureSize({t}, l)"), "ivec3(1)"));
    s.push_str(&switch("vec4 fetch(uint s, ivec3 p, int l)", &|t| format!("texelFetch({t}, p, l)"), "vec4(0.0)"));
    abi::QUAD_FRAG.replace("// @TEXTURES@", &s)
}

/// A pipeline and the layout its push state is recorded against (null on heap pipelines).
#[derive(Clone, Copy)]
pub struct Pipe {
    pub pipe: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

/// Owner of the harness pipelines.
pub struct Pipes {
    dev: ash::Device,
    modules: Vec<vk::ShaderModule>,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    layouts: Vec<vk::PipelineLayout>,
    pipes: Vec<vk::Pipeline>,
}

/// Colour and depth formats of P4.
pub const COLOR: vk::Format = vk::Format::R8G8B8A8_UNORM;
pub const DEPTH: vk::Format = vk::Format::D32_SFLOAT;

impl Pipes {
    pub fn new(dev: &Device) -> Self {
        Self { dev: dev.device.clone(), modules: Vec::new(), set_layouts: Vec::new(), layouts: Vec::new(), pipes: Vec::new() }
    }

    fn module(&mut self, code: &[u32]) -> Res<vk::ShaderModule> {
        // SAFETY: validated SPIR-V; destroyed in `destroy`.
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)? };
        self.modules.push(m);
        Ok(m)
    }

    /// Instgen: classic compute pipeline, no sets, `push_bytes` of push constants; `subgroup` = `requiredSubgroupSize`
    /// (+ full subgroups when `full`).
    pub fn compute(&mut self, code: &[u32], push_bytes: u32, subgroup: Option<u32>, full: bool) -> Res<Pipe> {
        let module = self.module(code)?;
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_bytes)];
        // SAFETY: valid create info; destroyed in `destroy`.
        let layout = unsafe { self.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None)? };
        self.layouts.push(layout);
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(subgroup.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        if subgroup.is_some() {
            stage = stage.push_next(&mut req);
            if full {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
        }
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        // SAFETY: valid create info; destroyed in `destroy`.
        let pipe = *unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }.map_err(|(_, e)| e)?.first().ok_or("no pipeline")?;
        self.pipes.push(pipe);
        Ok(Pipe { pipe, layout })
    }

    /// The P4 graphics pipeline for `binding` (vertex + fragment from `quad.vert` / generated `quad.frag`).
    pub fn graphics(&mut self, binding: Binding) -> Res<Pipe> {
        let heap = matches!(binding, Binding::Heap { .. });
        let vs = glslc(if heap { "quad_heap" } else { "quad_push" }, "vert", abi::QUAD_VERT, if heap { &["HEAP"] } else { &[] })?;
        let fs = glslc(if heap { "quad_heap" } else { "quad_push" }, "frag", &quad_frag(binding), &[])?;
        let (vs, fs) = (self.module(&vs)?, self.module(&fs)?);
        let layout = if heap {
            vk::PipelineLayout::null()
        } else {
            let mut b = vec![vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::VERTEX)];
            for k in 0..abi::TEXTURES_PER_DRAW as u32 {
                b.push(vk::DescriptorSetLayoutBinding::default().binding(k + 1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT));
            }
            let info = vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&b);
            // SAFETY: valid create infos; destroyed in `destroy`.
            let set = unsafe { self.dev.create_descriptor_set_layout(&info, None)? };
            self.set_layouts.push(set);
            let sets = [set];
            // SAFETY: as above.
            let layout = unsafe { self.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None)? };
            self.layouts.push(layout);
            layout
        };
        let vmap = [ext::DescriptorSetAndBindingMapping::push_address(0, 0, ext::SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT, biscuit_gpu::CONSTANT_PUSH_OFFSET)];
        let fmap = match binding {
            // One array binding (`slots` elements): element k at `first + k * stride`.
            Binding::Heap { first, stride, .. } => [ext::DescriptorSetAndBindingMapping {
                first_binding: 1,
                binding_count: 1,
                resource_mask: ext::SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT,
                source: ext::DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET,
                source_data: ext::DescriptorMappingSourceData {
                    constant_offset: ext::DescriptorMappingSourceConstantOffset {
                        heap_offset: u32::try_from(first)?,
                        heap_array_stride: u32::try_from(stride)?,
                        p_embedded_sampler: std::ptr::null(),
                        sampler_heap_offset: 0,
                        sampler_heap_array_stride: 0,
                    },
                },
                ..vmap[0]
            }],
            Binding::Push => vmap,
        };
        let info = |m: &[ext::DescriptorSetAndBindingMapping]| ext::ShaderDescriptorSetAndBindingMappingInfo {
            s_type: ext::STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO,
            p_next: std::ptr::null(),
            mapping_count: m.len() as u32,
            p_mappings: m.as_ptr(),
        };
        let (mut vinfo, mut finfo) = (info(&vmap), info(&fmap));
        let mut vstage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main");
        let mut fstage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main");
        if heap {
            vstage = vstage.push_next(&mut vinfo);
            fstage = fstage.push_next(&mut finfo);
        }
        let stages = [vstage, fstage];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: abi::RT_W as f32, height: abi::RT_H as f32, min_depth: 0.0, max_depth: 1.0 }];
        let scissors = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: abi::RT_W, height: abi::RT_H } }];
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::LESS);
        let att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let formats = [COLOR];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(DEPTH);
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(ext::PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cbs)
            .layout(layout)
            .push_next(&mut rendering);
        if heap {
            info = info.push_next(&mut flags2);
        }
        // SAFETY: every create-info struct outlives the call; destroyed in `destroy`.
        let pipe = *unsafe { self.dev.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }.map_err(|(_, e)| e)?.first().ok_or("no pipeline")?;
        self.pipes.push(pipe);
        Ok(Pipe { pipe, layout })
    }

    /// Destroys every object.
    ///
    /// # Safety
    /// No pending GPU work uses them.
    pub unsafe fn destroy(&mut self) {
        let d = &self.dev;
        // SAFETY: caller contract; each handle was created from `d` and is destroyed once.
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
        }
    }
}

/// One plain image with memory and view (render targets).
pub struct Plain {
    pub image: vk::Image,
    memory: vk::DeviceMemory,
    pub view: vk::ImageView,
}

impl Plain {
    /// A `RT_W`×`RT_H` attachment of `format` (colour or depth), copyable to a buffer.
    pub fn target(dev: &Device, format: vk::Format) -> Res<Self> {
        let depth = format == DEPTH;
        let usage = vk::ImageUsageFlags::TRANSFER_SRC | if depth { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::COLOR_ATTACHMENT };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: abi::RT_W, height: abi::RT_H, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage);
        let d = &dev.device;
        type F = vk::MemoryPropertyFlags;
        // SAFETY: valid create infos; destroyed by `destroy` (also on the failure paths below).
        unsafe {
            let image = d.create_image(&info, None)?;
            let mut p = Self { image, memory: vk::DeviceMemory::null(), view: vk::ImageView::null() };
            let req = d.get_image_memory_requirements(image);
            let Some(ty) = biscuit_gpu::caps::pick(&dev.memory, req.memory_type_bits, &[(F::DEVICE_LOCAL, F::empty()), (F::empty(), F::empty())]) else {
                p.destroy(dev);
                return Err("no render-target memory type".into());
            };
            match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None) {
                Ok(m) => p.memory = m,
                Err(e) => {
                    p.destroy(dev);
                    return Err(e.into());
                }
            }
            let aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
            let view = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range(aspect));
            match d.bind_image_memory(image, p.memory, 0).and_then(|()| d.create_image_view(&view, None)) {
                Ok(v) => p.view = v,
                Err(e) => {
                    p.destroy(dev);
                    return Err(e.into());
                }
            }
            Ok(p)
        }
    }

    /// Destroys the image.
    ///
    /// # Safety
    /// No pending GPU work uses it.
    pub unsafe fn destroy(&self, dev: &Device) {
        // SAFETY: caller contract; null handles are ignored.
        unsafe {
            dev.device.destroy_image_view(self.view, None);
            dev.device.destroy_image(self.image, None);
            dev.device.free_memory(self.memory, None);
        }
    }
}

/// The single-mip, single-layer range of `aspect`.
pub fn range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}
