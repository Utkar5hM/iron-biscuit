//! The external reference (spec 19 §7): what every frame's readback must hold. The render target of each variant is
//! drawn natively with Vulkan from authored GLSL on the same device (exact-parity class of Slice 5: same device,
//! same operations, byte for byte); the compute outputs are computed on the CPU from the kernel's definition.
//!
//! Baseline GPU time (reported only, never the guest's): each variant's render pass is bracketed by timestamps at
//! `ALL_COMMANDS` [A Vulkan 1.3 `vkCmdWriteTimestamp2`], so a sample is the GPU time of `DRAWS` native draws, their
//! attachment loads and stores, on this separate reference device. `None` when the queue family has no timestamp bits.

use crate::Res;
use ash::vk;
use biscuit_gpu::{BoundBuffer, Choice, Device, ResidentImage, TextureDesc, TextureSpec};
use biscuit_guests::slice7::*;
use std::path::Path;

const VERT: &str = "#version 460
layout(push_constant) uniform P { vec4 rect; vec4 depth; uvec4 color; } p;
layout(location = 0) out vec4 col;
void main() {
    uint vi = uint(gl_VertexIndex);
    float fx = float(vi & 1u);
    precise float fy = 0.5 * float(vi & 2u);
    precise float x = p.rect.z * fx + p.rect.x;
    precise float y = p.rect.w * fy + p.rect.y;
    gl_Position = vec4(x, y, p.depth.x, 1.0);
    float unorm = uintBitsToFloat(0x3B808081u);
    precise float r = fx * (unorm * float(p.color.x & 255u));
    precise float g = fy * (unorm * float(p.color.y & 255u));
    precise float b = unorm * float(p.color.z & 255u);
    col = vec4(r, g, b, 1.0);
}
";

const FRAG: &str = "#version 460
layout(location = 0) in vec4 col;
layout(location = 0) out vec4 o;
void main() { o = col; }
";

const PUSH: u32 = 48;
const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::VERTEX;

/// The reference pipeline, built here with plain Vulkan: nothing of the runtime's compiler or layouts is involved.
fn pipeline(d: &ash::Device, vert: &[u32], frag: &[u32]) -> Res<(vk::Pipeline, vk::PipelineLayout)> {
    let ranges = [vk::PushConstantRange::default().stage_flags(STAGES).size(PUSH)];
    // SAFETY: valid create infos; every object is destroyed by the caller (the pipeline and its layout) or below.
    unsafe {
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)?;
        let vs = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(vert), None)?;
        let fs = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(frag), None)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
        ];
        let vertex = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::LESS);
        let attachment = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachment);
        let states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
        let formats = [vk::Format::R8G8B8A8_UNORM];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(vk::Format::D32_SFLOAT);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex)
            .input_assembly_state(&assembly)
            .viewport_state(&viewports)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);
        let built = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
        d.destroy_shader_module(vs, None);
        d.destroy_shader_module(fs, None);
        Ok((built.map_err(|(_, e)| e)?[0], layout))
    }
}

/// The compute outputs of variant `v`, in readback order.
fn outputs(v: u32) -> Vec<u32> {
    let (n, k) = (elements(v), addend(v));
    let region = |src: &dyn Fn(u32) -> u32| (0..REGION_WORDS as u32).map(|i| tail(src, n, k, i)).collect::<Vec<_>>();
    let streams = [Stream::Shared, Stream::X, Stream::Y, Stream::PublishFirst, Stream::PublishSecond];
    let mut out: Vec<u32> = streams.iter().flat_map(|&s| region(&|i| input(s, v, i))).collect();
    let first = region(&|i| input(Stream::X, v, i));
    out.extend(region(&|i| first[i as usize]));
    // The third-queue scene copies, with no kernel: its first reader and its observer both see the writer's words.
    for _ in 0..2 {
        out.extend((0..REGION_WORDS as u32).map(|i| input(Stream::Scene, v, i)));
    }
    out
}

fn compile(dir: &Path, stage: &str, glsl: &str) -> Res<Vec<u32>> {
    let (src, spv) = (dir.join(format!("native.{stage}")), dir.join(format!("native.{stage}.spv")));
    std::fs::write(&src, glsl)?;
    let tool = std::env::var("GLSLANG_VALIDATOR").unwrap_or_else(|_| "glslangValidator".into());
    let out = std::process::Command::new(&tool).args(["-V", "--target-env", "vulkan1.3", "-S", stage, "-o"]).arg(&spv).arg(&src).output().map_err(|e| format!("cannot run `{tool}`: {e}"))?;
    if !out.status.success() {
        return Err(format!("glslangValidator: {}", String::from_utf8_lossy(&out.stdout)).into());
    }
    Ok(std::fs::read(&spv)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Every variant's expected readback and the baseline render pass GPU times, nanoseconds (`None`: no timestamp bits).
type Reference = (Vec<Vec<u8>>, Option<Vec<f64>>);

struct Targets {
    color: ResidentImage,
    depth: ResidentImage,
    read: BoundBuffer,
    pool: vk::CommandPool,
    /// Two timestamp queries, when the family has timestamp bits.
    queries: Option<vk::QueryPool>,
}

fn image(dev: &Device, format: vk::Format, usage: vk::ImageUsageFlags) -> Res<ResidentImage> {
    let desc = TextureDesc { format, width: RT, height: RT, mips: 1, layers: 1, array_view: false };
    let usage = usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    Ok(ResidentImage::new_with_spec(dev, None, TextureSpec::from(desc).usage(usage))?)
}

fn full_barrier(d: &ash::Device, cb: vk::CommandBuffer) {
    // SAFETY: `cb` is recording outside rendering.
    unsafe { biscuit_gpu::alias_barrier(d, cb) };
}

/// Draws the scene of variant `v` with the color words `colors` and returns the texels and the render pass GPU time
/// in nanoseconds (when timed).
fn draw(dev: &Device, t: &Targets, pipeline: vk::Pipeline, layout: vk::PipelineLayout, v: u32, colors: &[u32]) -> Res<(Vec<u8>, Option<f64>)> {
    let d = &dev.device;
    let alloc = vk::CommandBufferAllocateInfo::default().command_pool(t.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
    // SAFETY: a live pool of this thread.
    let cb = unsafe { d.allocate_command_buffers(&alloc)? }[0];
    let ranges = [t.color.subresource_range(0, 1), t.depth.subresource_range(0, 1)];
    let init = [(t.color.image, ranges[0]), (t.depth.image, ranges[1])].map(|(image, range)| {
        vk::ImageMemoryBarrier2::default()
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(image)
            .subresource_range(range)
    });
    let colors_at = [vk::RenderingAttachmentInfo::default().image_view(t.color.view).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
    let depth_at = vk::RenderingAttachmentInfo::default().image_view(t.depth.view).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
    let extent = vk::Extent2D { width: RT, height: RT };
    let info = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent }).layer_count(1).color_attachments(&colors_at).depth_attachment(&depth_at);
    // The guest's y-up clip space, as the frontend sets it (negative height).
    let viewport = vk::Viewport { x: 0.0, y: RT as f32, width: RT as f32, height: -(RT as f32), min_depth: 0.0, max_depth: 1.0 };
    let region = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
        .image_extent(vk::Extent3D { width: RT, height: RT, depth: 1 });
    // SAFETY: a fresh primary buffer; images, pipeline and readback buffer are live; the push range covers `PUSH`
    // bytes of the vertex stage; every access is separated by the global barriers.
    unsafe {
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&init));
        d.cmd_clear_color_image(cb, t.color.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: CLEAR }, &ranges[..1]);
        d.cmd_clear_depth_stencil_image(cb, t.depth.image, vk::ImageLayout::GENERAL, &vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 }, &ranges[1..]);
        full_barrier(d, cb);
        if let Some(q) = t.queries {
            d.cmd_reset_query_pool(cb, q, 0, 2);
            d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, q, 0);
        }
        d.cmd_begin_rendering(cb, &info);
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
        d.cmd_set_viewport(cb, 0, &[viewport]);
        d.cmd_set_scissor(cb, 0, &[vk::Rect2D { offset: vk::Offset2D::default(), extent }]);
        for n in 0..DRAWS {
            let g = geometry(v, n);
            let at = color_word(n) as usize;
            let words = [g[0].to_bits(), g[1].to_bits(), g[2].to_bits(), g[3].to_bits(), g[4].to_bits(), 0, 0, 0, colors[at], colors[at + 1], colors[at + 2], colors[at + 3]];
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            d.cmd_push_constants(cb, layout, STAGES, 0, &bytes);
            d.cmd_draw(cb, 3, 1, 0, 0);
        }
        d.cmd_end_rendering(cb);
        if let Some(q) = t.queries {
            d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, q, 1);
        }
        full_barrier(d, cb);
        d.cmd_copy_image_to_buffer(cb, t.color.image, vk::ImageLayout::GENERAL, t.read.buffer, &[region]);
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&host));
        d.end_command_buffer(cb)?;
        let cbs = [cb];
        d.queue_submit(dev.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null())?;
        d.queue_wait_idle(dev.queue)?;
        d.free_command_buffers(t.pool, &cbs);
    }
    let bits = dev.binding.timestamp_bits;
    let ns = match t.queries {
        Some(q) => {
            let mut ticks = [0u64; 2];
            // SAFETY: a live pool whose two queries the completed submission wrote.
            unsafe { d.get_query_pool_results(q, 0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            Some((ticks[1].wrapping_sub(ticks[0]) & mask) as f64 * f64::from(dev.binding.timestamp_period))
        }
        None => None,
    };
    // SAFETY: the host-coherent readback is mapped for `RT_BYTES` and the copy completed.
    Ok((unsafe { std::slice::from_raw_parts(t.read.ptr, RT_BYTES) }.to_vec(), ns))
}

fn render(dev: &Device, dir: &Path) -> Res<Reference> {
    let (pipeline, layout) = pipeline(&dev.device, &compile(dir, "vert", VERT)?, &compile(dir, "frag", FRAG)?)?;
    let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let host = biscuit_gpu::caps::pick(&dev.memory, u32::MAX, &[(flags, vk::MemoryPropertyFlags::empty())]).ok_or("no host-coherent memory")?;
    let pool = vk::CommandPoolCreateInfo::default().queue_family_index(dev.family);
    let t = Targets {
        color: image(dev, vk::Format::R8G8B8A8_UNORM, vk::ImageUsageFlags::COLOR_ATTACHMENT)?,
        depth: image(dev, vk::Format::D32_SFLOAT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)?,
        read: BoundBuffer::new(dev, RT_BYTES as u64, host)?,
        // SAFETY: valid create info; destroyed below.
        pool: unsafe { dev.device.create_command_pool(&pool, None)? },
        queries: match dev.binding.timestamp_bits {
            0 => None,
            // SAFETY: valid create info; destroyed below.
            _ => Some(unsafe { dev.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)? }),
        },
    };
    let (mut out, mut gpu) = (Vec::new(), Vec::new());
    for v in 0..VARIANTS {
        let words = outputs(v);
        let (mut frame, ns) = draw(dev, &t, pipeline, layout, v, &words[..REGION_WORDS])?;
        frame.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        out.push(frame);
        gpu.extend(ns);
    }
    // SAFETY: the queue is idle; nothing uses these objects any more.
    unsafe {
        dev.device.destroy_pipeline(pipeline, None);
        dev.device.destroy_pipeline_layout(layout, None);
        dev.device.destroy_command_pool(t.pool, None);
        if let Some(q) = t.queries {
            dev.device.destroy_query_pool(q, None);
        }
        t.read.destroy(dev);
        t.color.destroy(dev);
        t.depth.destroy(dev);
    }
    Ok((out, t.queries.map(|_| gpu)))
}

/// The expected readback of every variant, from a device of its own (opened and dropped before the guest's), and the
/// baseline render pass GPU time per variant in nanoseconds (`None`: no timestamp bits).
pub fn expected(uuid: [u8; 16], dir: &Path) -> Res<Reference> {
    let dev = Device::new(Choice::Uuid(uuid))?;
    let (frames, gpu) = render(&dev, dir)?;
    // A scene that draws nothing would compare clean for the wrong reason.
    let clear = frames.iter().any(|f| f[..RT_BYTES].chunks_exact(4).filter(|t| *t != &f[..4]).count() < RT_BYTES / 64);
    if clear {
        return Err("the native reference is blank".into());
    }
    Ok((frames, gpu))
}
