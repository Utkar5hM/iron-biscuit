//! The Slice 5 frame path on the aliased pages (spec 17 §7.2): each frame draws the lifted vertex and pixel programs into
//! an offscreen `ResidentImage` (the same pipeline, `PipelineCompiler` and `Swapchain` as `slice5-load`), then copies eight
//! 64 KiB pages of the sparse window into it as 128 x 128 RGBA8 tiles: row 0 reads four pages through alias A, row 1 the
//! same four pages through alias B. The target is read back and every tile must equal the bytes the guest wrote through
//! the CPU mapping of that alias. With a window the target is also blitted to the acquired swapchain image and presented.

use crate::Res;
use crate::boot::Views;
use crate::gfx;
use crate::gpu::Gpu;
use crate::window::AppWindow;
use ash::vk;
use biscuit_gpu::{Acquire, BoundBuffer, Device, Frame, PipelineCompiler, PipelineState, ResidentImage, Swapchain, TextureDesc, TextureSpec};
use biscuit_lift::L1Cache;
use biscuit_mem::timeline::{Point, QueueId, RetireAt};

/// Offscreen target size (also the swapchain's first extent).
pub const WIDTH: u32 = 640;
/// Offscreen target size.
pub const HEIGHT: u32 = 360;
/// Pages of the big view the tiles show: all published by the guest, one of them (3) twice.
pub const TILE_PAGES: [u32; 4] = [2, 3, 17, 40];
const TILE: u32 = 128;
const PAGE: u64 = 64 << 10;
const SPIN_LIMIT: u64 = 5_000_000;
/// Frames in flight.
const SLOTS: usize = 3;

/// What the frames showed.
#[derive(Default, Debug)]
pub struct PassReport {
    pub frames: u32,
    pub presented: u32,
    pub tiles_checked: u32,
    pub tiles_wrong: u32,
}

struct Target {
    image: ResidentImage,
    tiles: BoundBuffer,
    cb: vk::CommandBuffer,
}

fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

fn barrier(image: vk::Image, src: (vk::PipelineStageFlags2, vk::AccessFlags2), dst: (vk::PipelineStageFlags2, vk::AccessFlags2), layouts: (vk::ImageLayout, vk::ImageLayout)) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)
        .old_layout(layouts.0)
        .new_layout(layouts.1)
        .image(image)
        .subresource_range(range())
}

/// Records and submits one frame; returns its point.
fn frame(gpu: &mut Gpu<'_>, t: &Target, pipeline: vk::Pipeline, views: &Views, wsi: Option<&Frame>) -> Res<Point> {
    let d = &gpu.dev.device;
    let (cb, image, view) = (t.cb, t.image.image, t.image.view);
    let extent = vk::Extent2D { width: WIDTH, height: HEIGHT };
    let full = vk::Rect2D { offset: vk::Offset2D::default(), extent };
    let viewport = vk::Viewport { x: 0.0, y: 0.0, width: WIDTH as f32, height: HEIGHT as f32, min_depth: 0.0, max_depth: 1.0 };
    let clear = vk::ClearValue { color: vk::ClearColorValue { float32: [0.1, 0.2, 0.5, 1.0] } };
    let attachment = [vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(clear)];
    let rendering = vk::RenderingInfo::default().render_area(full).layer_count(1).color_attachments(&attachment);
    let (all, color, copy, blit) = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags2::COPY, vk::PipelineStageFlags2::BLIT);
    let (rw, cw, tw, tr) = (
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::AccessFlags2::TRANSFER_READ,
    );
    let to_color = [barrier(image, (all, rw), (color, cw), (vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL))];
    let to_dst = [barrier(image, (color, cw), (copy, tw), (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL))];
    let to_src = [barrier(image, (copy, tw), (copy | blit, tr), (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL))];
    let mut waits = RetireAt::NOW;
    let (mut in_regions, mut out_regions) = (Vec::new(), Vec::new());
    for (row, base) in [views.a, views.b].into_iter().enumerate() {
        for (col, idx) in TILE_PAGES.iter().enumerate() {
            let page = ((base >> 16) as u32) + idx;
            waits = waits.merge(gpu.epoch(page, 1));
            let at = vk::Offset3D { x: (col as u32 * TILE) as i32, y: (row as u32 * TILE) as i32, z: 0 };
            let sub = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
            let extent3 = vk::Extent3D { width: TILE, height: TILE, depth: 1 };
            in_regions.push(vk::BufferImageCopy::default().buffer_offset((u64::from(page) - u64::from(gpu.first_page)) * PAGE).image_subresource(sub).image_offset(at).image_extent(extent3));
            out_regions.push(vk::BufferImageCopy::default().buffer_offset((row * TILE_PAGES.len() + col) as u64 * PAGE).image_subresource(sub).image_offset(at).image_extent(extent3));
        }
    }
    let host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
    // SAFETY: `cb` is this target's command buffer, idle (every frame is waited before the next) and from a pool with
    // RESET_COMMAND_BUFFER; the pipeline is a finished dynamic-rendering pipeline for `COLOR` with dynamic viewport and
    // scissor; the regions lie inside the sparse window (bound, or waited by the epoch), the image and the tile buffer;
    // synchronization2 and dynamic rendering are enabled at device creation.
    unsafe {
        d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_color));
        d.cmd_begin_rendering(cb, &rendering);
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
        d.cmd_set_viewport(cb, 0, &[viewport]);
        d.cmd_set_scissor(cb, 0, &[full]);
        d.cmd_draw(cb, 3, 1, 0, 0);
        d.cmd_end_rendering(cb);
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_dst));
        d.cmd_copy_buffer_to_image(cb, gpu.window.buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &in_regions);
        d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_src));
        d.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, t.tiles.buffer, &out_regions);
        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &host, &[], &[]);
        if let Some(f) = wsi {
            f.record_blit(d, cb, image, extent);
        }
        d.end_command_buffer(cb)?;
    }
    let point = Point { queue: QueueId::MAIN, value: gpu.tl.peek_next() };
    // SAFETY: `cb` is recorded and executable; the point exceeds every value signalled or pending; a presenting frame
    // was acquired from a live swapchain of this device, not yet submitted, and this is its main queue.
    unsafe {
        match wsi {
            Some(f) => gpu.sub.submit_frame(&[cb], &waits, &[], point, f.sync(vk::PipelineStageFlags2::BLIT))?,
            None => gpu.sub.submit(&[cb], &waits, point)?,
        }
    }
    gpu.tl.next_value();
    Ok(point)
}

/// Tiles of the last frame that differ from the CPU bytes of their alias.
fn tiles_wrong(t: &Target, views: &Views) -> (u32, u32) {
    let (mut checked, mut wrong) = (0, 0);
    for (row, base) in [views.a, views.b].into_iter().enumerate() {
        for (col, idx) in TILE_PAGES.iter().enumerate() {
            // SAFETY: the tile buffer is a mapped host-coherent buffer of eight pages, read after the frame retired; the
            // CPU view is the live guest mapping of the alias (the guest has not unmapped it yet).
            let (gpu_bytes, cpu_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(t.tiles.ptr.add((row * TILE_PAGES.len() + col) * PAGE as usize), PAGE as usize),
                    std::slice::from_raw_parts((base + u64::from(*idx) * PAGE) as usize as *const u8, PAGE as usize),
                )
            };
            checked += 1;
            wrong += u32::from(gpu_bytes != cpu_bytes);
        }
    }
    (checked, wrong)
}

fn extent_of(win: &AppWindow) -> vk::Extent2D {
    let (width, height) = win.client();
    vk::Extent2D { width, height }
}

/// Runs `frames` frames (presenting them when `win` is given) and checks the tiles of every one.
pub fn run(gpu: &mut Gpu<'_>, dev: &Device, win: Option<&AppWindow>, views: &Views, frames: u32, cache: &std::path::Path) -> Res<PassReport> {
    let l1 = L1Cache::open(cache)?;
    let lifted = gfx::lift_all(&l1, dev)?;
    let compiler = PipelineCompiler::new(dev, Some(cache), 2)?;
    let ids = gfx::register(&compiler, &lifted)?;
    let id = compiler.request(&gfx::base_desc(&ids, &lifted)?)?;
    let mut spins = 0u64;
    let pipeline = loop {
        match compiler.poll(id) {
            PipelineState::Ready(p) => break p,
            PipelineState::Pending => {
                spins += 1;
                if spins > SPIN_LIMIT {
                    return Err("the frame pipeline never finished compiling".into());
                }
                std::thread::yield_now();
            }
            PipelineState::Failed(e) => return Err(format!("the frame pipeline failed to compile: {e:?}").into()),
        }
    };
    let desc = TextureDesc { format: gfx::COLOR, width: WIDTH, height: HEIGHT, mips: 1, layers: 1, array_view: false };
    let spec = TextureSpec::from(desc).usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
    let mut targets: Vec<(Target, Option<Point>)> = Vec::new();
    for _ in 0..SLOTS {
        targets.push((Target { image: ResidentImage::new_with_spec(dev, None, spec)?, tiles: BoundBuffer::new(dev, 8 * PAGE, crate::gpu::host_memory_type(dev)?)?, cb: gpu.new_cb()? }, None));
    }
    let mut report = PassReport::default();
    let mut sw = match win {
        Some(w) => Some(Swapchain::new(dev, extent_of(w))?),
        None => None,
    };
    let outcome = (|| -> Res<()> {
        for n in 0..frames as usize {
            let slot = n % SLOTS;
            // The slot's previous frame must have retired (and is verified) before its command buffer and tiles are reused.
            if let Some(prev) = targets[slot].1.take() {
                gpu.wait(prev)?;
                let (checked, wrong) = tiles_wrong(&targets[slot].0, views);
                report.tiles_checked += checked;
                report.tiles_wrong += wrong;
            }
            let wsi = match (sw.as_mut(), win) {
                (Some(sw), Some(win)) => {
                    let mut spins = 0u64;
                    loop {
                        if !win.pump() {
                            return Err("the window was closed during the run".into());
                        }
                        gpu.refresh()?;
                        sw.collect(&gpu.done);
                        match sw.acquire(&gpu.done, 0)? {
                            Acquire::Frame(f) => break Some(f),
                            Acquire::Minimized | Acquire::Busy => {
                                spins += 1;
                                if spins > SPIN_LIMIT {
                                    return Err("no swapchain image became available".into());
                                }
                                std::thread::yield_now();
                            }
                        }
                    }
                }
                _ => None,
            };
            let point = frame(gpu, &targets[slot].0, pipeline, views, wsi.as_ref())?;
            targets[slot].1 = Some(point);
            if let (Some(sw), Some(f)) = (sw.as_mut(), wsi) {
                sw.submitted(&f, point);
                sw.present(&mut gpu.sub, f)?;
                report.presented += 1;
            }
            report.frames += 1;
            gpu.refresh()?;
        }
        for (target, point) in &mut targets {
            if let Some(p) = point.take() {
                gpu.wait(p)?;
                let (checked, wrong) = tiles_wrong(target, views);
                report.tiles_checked += checked;
                report.tiles_wrong += wrong;
            }
        }
        Ok(())
    })();
    // Teardown runs whatever the loop returned: drain, collect, destroy the swapchain, the compiler and the target.
    let last = Point { queue: QueueId::MAIN, value: gpu.tl.last_value() };
    let _ = gpu.wait(last);
    if let Some(sw) = sw {
        let mut sw = sw;
        sw.collect(&gpu.done);
        // SAFETY: the drain waited every submit; no other thread uses the queue; every frame was presented or dropped.
        unsafe { sw.destroy(&mut gpu.sub) };
    }
    // SAFETY: the drain waited every submit, so no pending GPU work uses a pipeline, the image or the tile buffer.
    unsafe {
        let _ = compiler.shutdown();
        for (target, _) in targets {
            target.image.destroy(dev);
            target.tiles.destroy(dev);
        }
    }
    outcome?;
    Ok(report)
}
