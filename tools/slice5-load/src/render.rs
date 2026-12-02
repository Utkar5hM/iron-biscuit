//! Offscreen frame slots (spec 15 §5 frame path). Each frame draws the lifted vertex and pixel programs into one slot's
//! offscreen `ResidentImage`; a presenting frame then blits it to the acquired swapchain image (`Frame::record_blit`).
//! A slot is reused only when the polled timeline reached its last submit (a query, never a fence wait, I9).

use crate::Res;
use crate::gfx::COLOR;
use ash::vk;
use biscuit_gpu::{Device, Frame, ResidentImage, Submitter, TextureDesc, TextureSpec, Timeline};
use biscuit_mem::timeline::{Completed, Point, QueueId, RetireAt};

/// Offscreen target size.
pub const WIDTH: u32 = 640;
/// Offscreen target size.
pub const HEIGHT: u32 = 360;
/// Frame slots (frames in flight).
pub const SLOTS: usize = 3;
/// Longest wait of the teardown drain.
const DRAIN_NS: u64 = 20_000_000_000;

struct Slot {
    cb: vk::CommandBuffer,
    target: ResidentImage,
    point: Option<Point>,
}

/// Work queue, its timeline and the frame slots.
pub struct Renderer<'d> {
    dev: &'d Device,
    pub sub: Submitter,
    tl: Timeline,
    pool: vk::CommandPool,
    slots: Vec<Slot>,
    pub done: Completed,
    frames: u64,
}

impl<'d> Renderer<'d> {
    pub fn new(dev: &'d Device) -> Res<Self> {
        let tl = Timeline::new(dev)?;
        let mut sub = Submitter::new(dev, QueueId::MAIN);
        sub.set_timeline(QueueId::MAIN, tl.semaphore());
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(dev.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create info; destroyed by `destroy`.
        let pool = unsafe { dev.device.create_command_pool(&info, None)? };
        let mut this = Self { dev, sub, tl, pool, slots: Vec::new(), done: Completed::default(), frames: 0 };
        if let Err(e) = this.fill() {
            // SAFETY: nothing was submitted.
            unsafe { this.destroy() };
            return Err(e);
        }
        Ok(this)
    }

    fn fill(&mut self) -> Res<()> {
        let alloc = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(SLOTS as u32);
        // SAFETY: live pool; freed with it.
        let cbs = unsafe { self.dev.device.allocate_command_buffers(&alloc)? };
        let desc = TextureDesc { format: COLOR, width: WIDTH, height: HEIGHT, mips: 1, layers: 1, array_view: false };
        let spec = TextureSpec::from(desc).usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        for cb in cbs {
            let target = ResidentImage::new_with_spec(self.dev, None, spec)?;
            self.slots.push(Slot { cb, target, point: None });
        }
        Ok(())
    }

    /// The offscreen extent.
    pub fn extent(&self) -> vk::Extent2D {
        vk::Extent2D { width: WIDTH, height: HEIGHT }
    }

    /// Polls every timeline (a query, never a wait).
    pub fn poll(&mut self) -> Res<()> {
        self.done = self.sub.completed()?;
        Ok(())
    }

    /// A slot whose last submit the polled timeline has reached.
    pub fn free_slot(&self) -> Option<usize> {
        self.slots.iter().position(|s| s.point.is_none_or(|p| RetireAt::NOW.after(p).is_retired(&self.done)))
    }

    /// Records slot `slot`: clear + draw with `pipeline`, then the blit onto `wsi`'s image when presenting.
    pub fn record(&mut self, slot: usize, pipeline: vk::Pipeline, wsi: Option<&Frame>) -> Res<()> {
        let d = &self.dev.device;
        let s = self.slots.get(slot).ok_or("frame slot out of range")?;
        let (cb, image, view) = (s.cb, s.target.image, s.target.view);
        let range = s.target.subresource_range(0, 1);
        let n = self.frames;
        let full = vk::Rect2D { offset: vk::Offset2D::default(), extent: self.extent() };
        let margin = (n % 32) as i32;
        let scissor = vk::Rect2D { offset: vk::Offset2D { x: margin, y: margin }, extent: vk::Extent2D { width: WIDTH - 2 * margin as u32, height: HEIGHT - 2 * margin as u32 } };
        let viewport = vk::Viewport { x: 0.0, y: 0.0, width: WIDTH as f32, height: HEIGHT as f32, min_depth: 0.0, max_depth: 1.0 };
        let clear = vk::ClearValue { color: vk::ClearColorValue { float32: [(n % 64) as f32 / 63.0, (n / 64 % 64) as f32 / 63.0, 0.5, 1.0] } };
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear)];
        let rendering = vk::RenderingInfo::default().render_area(full).layer_count(1).color_attachments(&attachment);
        let (blit, color) = (vk::PipelineStageFlags2::BLIT, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
        // The slot's previous use (a blit read or a color write) is ordered before this frame's color writes.
        let to_color = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(blit | color)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(color)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image(image)
            .subresource_range(range)];
        let to_src = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(color)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(blit)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(image)
            .subresource_range(range)];
        // SAFETY: `cb` is this slot's command buffer, idle (`free_slot`) and from a pool with RESET_COMMAND_BUFFER;
        // the pipeline is a finished dynamic-rendering pipeline for `COLOR` with dynamic viewport and scissor; the image
        // is a live color target with `COLOR_ATTACHMENT | TRANSFER_SRC` usage; synchronization2 and dynamic rendering
        // are enabled at device creation.
        unsafe {
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_color));
            d.cmd_begin_rendering(cb, &rendering);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_set_viewport(cb, 0, &[viewport]);
            d.cmd_set_scissor(cb, 0, &[scissor]);
            d.cmd_draw(cb, 3, 1, 0, 0);
            d.cmd_end_rendering(cb);
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_src));
            if let Some(f) = wsi {
                f.record_blit(d, cb, image, self.extent());
            }
            d.end_command_buffer(cb)?;
        }
        Ok(())
    }

    /// Submits slot `slot` (recorded by [`Renderer::record`]); a presenting frame carries its WSI semaphores. The point
    /// is claimed from the timeline only after the submit was accepted.
    pub fn submit(&mut self, slot: usize, wsi: Option<&Frame>) -> Res<Point> {
        let cb = self.slots.get(slot).ok_or("frame slot out of range")?.cb;
        let point = Point { queue: QueueId::MAIN, value: self.tl.peek_next() };
        // SAFETY: `cb` is recorded and executable; the point exceeds every value signalled or pending; a presenting
        // frame was acquired from a live swapchain of this device, not yet submitted, and this is its main queue.
        unsafe {
            match wsi {
                Some(f) => self.sub.submit_frame(&[cb], &RetireAt::NOW, &[], point, f.sync(vk::PipelineStageFlags2::BLIT))?,
                None => self.sub.submit(&[cb], &RetireAt::NOW, point)?,
            }
        }
        self.tl.next_value();
        if let Some(s) = self.slots.get_mut(slot) {
            s.point = Some(point);
        }
        self.frames += 1;
        Ok(point)
    }

    /// Blocks until every submit completed (teardown only; false on timeout).
    pub fn drain(&self) -> Res<bool> {
        Ok(self.tl.wait(self.dev, self.tl.last_value(), DRAIN_NS)?)
    }

    /// Drains the queue, then destroys the targets, the pool and the timeline.
    ///
    /// # Safety
    /// Nothing else (a swapchain present, another thread) still uses the targets or the timeline.
    pub unsafe fn destroy(self) {
        let _ = self.drain();
        // SAFETY: caller contract; the drain waited every submit (or the device is lost and nothing runs).
        unsafe {
            for s in self.slots {
                s.target.destroy(self.dev);
            }
            self.dev.device.destroy_command_pool(self.pool, None);
            self.tl.destroy(self.dev);
        }
    }
}
