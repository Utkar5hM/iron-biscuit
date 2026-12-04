//! `VK_KHR_swapchain` presentation (Slice 5, spec 15 §5).
//!
//! One [`Swapchain`] per presenting device. Per frame: [`Swapchain::acquire`] (a query of the acquire slots, then
//! `vkAcquireNextImageKHR`), record the blit into [`Frame::image`] ([`Frame::record_blit`]), submit with
//! `Submitter::submit_frame` and the frame's [`WsiSync`], report the submit's `Point` with [`Swapchain::submitted`],
//! then [`Swapchain::present`]. [`Swapchain::collect`] destroys retired generations once their submits completed.
//!
//! - **Semaphores**: binary only, never the queue timelines. One present semaphore per image, reused only when that image
//!   is acquired again; `image_count + 1` acquire semaphores, each reusable once the polled `Completed` reached the point
//!   of the submit that waited it (VUID-vkAcquireNextImageKHR-semaphore-01779). Nothing here waits on a fence (I9); a
//!   full slot ring is `Acquire::Busy`.
//! - **Results**: acquire `SUCCESS` is a frame; `SUBOPTIMAL_KHR` a frame (its semaphore signals, so it is rendered and
//!   presented) and dirty; `TIMEOUT` / `NOT_READY` `Busy`; `ERROR_OUT_OF_DATE_KHR` (no image, semaphore untouched)
//!   recreates now and retries once, then `Busy`. Present `SUBOPTIMAL_KHR` / `ERROR_OUT_OF_DATE_KHR` releases the image
//!   and still runs the semaphore wait [A]: dirty. Anything else (surface lost, device lost) is `Error::Vk`.
//! - **Recreate** only inside `acquire`, never with a frame outstanding, and only once every submit of the live generation
//!   completed: the polled `Completed` reached them, or a wait of at most the acquire's `timeout_ns` on the timelines
//!   registered with [`Swapchain::set_timeline`] saw them complete (else `Busy`). A `0x0` current or maximum extent creates
//!   nothing (VUID-VkSwapchainCreateInfoKHR-imageExtent-01689): `Acquire::Minimized` until it is nonzero. Otherwise the
//!   new swapchain takes `oldSwapchain`, `generation` is bumped, and the old swapchain, views and semaphores park in a
//!   retired entry holding the merged `RetireAt` of its `submitted` points.

use crate::device::{Device, DeviceOwner, Error, Result};
use crate::memory::Timeline;
use crate::submit::Submitter;
use crate::wsi::{AcquireSlots, RetiredList, WsiSync, Wsi};
use ash::vk;
use biscuit_mem::timeline::{Completed, MAX_QUEUES, Point, QueueId, RetireAt};
use std::sync::Arc;

/// Result of [`Swapchain::acquire`].
#[derive(Debug)]
pub enum Acquire {
    /// An image to render, submit and present.
    Frame(Frame),
    /// The surface extent is `0x0`: nothing was created; skip present work, keep polling timelines, acquire again later.
    Minimized,
    /// No free acquire slot, the acquire timed out, or the swapchain is out of date with a frame still outstanding.
    Busy,
}

/// One acquired swapchain image. Submit work that waits `acquire` and signals `present` (`Submitter::submit_frame`
/// with [`Frame::sync`]), report it with [`Swapchain::submitted`], then hand it to [`Swapchain::present`].
#[must_use = "an acquired frame must be submitted, then presented"]
#[derive(Debug)]
pub struct Frame {
    /// Swapchain image index.
    pub index: u32,
    /// The image.
    pub image: vk::Image,
    /// Its color view.
    pub view: vk::ImageView,
    /// Its extent.
    pub extent: vk::Extent2D,
    /// Binary semaphore signalled by the acquire; the frame submit waits it.
    pub acquire: vk::Semaphore,
    /// Binary semaphore of this image; the frame submit signals it, the present waits it.
    pub present: vk::Semaphore,
    /// Swapchain generation the image belongs to (bumped by every recreate).
    pub generation: u32,
}

impl Frame {
    /// The binary semaphores of this frame's submit, the acquire waited at `acquire_stage`.
    pub fn sync(&self, acquire_stage: vk::PipelineStageFlags2) -> WsiSync {
        WsiSync { acquire: self.acquire, acquire_stage, present: self.present }
    }

    /// Records the spec 15 §5 frame path into `cb`: `acquire_stage (BLIT) / NONE, UNDEFINED -> TRANSFER_DST_OPTIMAL`,
    /// `vkCmdBlitImage` of `src` (all of `src_extent`, mip 0, layer 0, color, `NEAREST`) onto the whole image, then
    /// `BLIT / TRANSFER_WRITE -> NONE / NONE, -> PRESENT_SRC_KHR`. Submit with `acquire_stage = BLIT`.
    ///
    /// # Safety
    /// `cb` is a recording command buffer of `device`, outside a render pass; `src` is a color image of `device` in
    /// `TRANSFER_SRC_OPTIMAL` whose format supports `BLIT_SRC` and whose writes are visible to `BLIT` reads.
    pub unsafe fn record_blit(&self, device: &ash::Device, cb: vk::CommandBuffer, src: vk::Image, src_extent: vk::Extent2D) {
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let blit = vk::PipelineStageFlags2::BLIT;
        let to_dst = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(blit)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(blit)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(self.image)
            .subresource_range(range)];
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let corner = |e: vk::Extent2D| vk::Offset3D { x: e.width.min(i32::MAX as u32) as i32, y: e.height.min(i32::MAX as u32) as i32, z: 1 };
        let region = [vk::ImageBlit { src_subresource: layers, src_offsets: [vk::Offset3D::default(), corner(src_extent)], dst_subresource: layers, dst_offsets: [vk::Offset3D::default(), corner(self.extent)] }];
        let to_present = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(blit)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_access_mask(vk::AccessFlags2::NONE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .image(self.image)
            .subresource_range(range)];
        // SAFETY: caller contract; synchronization2 is enabled; the swapchain usage includes `TRANSFER_DST`.
        unsafe {
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_dst));
            device.cmd_blit_image(cb, src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &region, vk::Filter::NEAREST);
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_present));
        }
    }
}

/// One `VkSwapchainKHR` with its views and semaphores.
struct Generation {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    /// Per image.
    present: Vec<vk::Semaphore>,
    /// `images.len() + 1` slots.
    acquire: Vec<vk::Semaphore>,
    slots: AcquireSlots,
    /// Present fences (`VK_EXT_swapchain_maintenance1`): `(fence, in_flight)`. Empty when the extension is absent.
    present_fences: Vec<(vk::Fence, bool)>,
    /// True when a present ran without a guaranteed present fence (no `swapchain_maintenance1` or `OUT_OF_DATE`).
    needs_idle: bool,
    /// Merged points of every `submitted` frame of this generation.
    uses: RetireAt,
    extent: vk::Extent2D,
}

/// Outcome of a recreate.
enum Recreated {
    /// A new generation is live.
    Created,
    /// `0x0` extent: nothing created.
    Minimized,
    /// `vkCreateSwapchainKHR` reported the surface changed again: still dirty, retried at the next acquire.
    Retry,
}

/// Swapchain usage: the frame path blits into the image (spec 15 §5).
const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw());

/// First available of `B8G8R8A8_UNORM`, `R8G8B8A8_UNORM` in `SRGB_NONLINEAR`, else the first reported.
pub fn pick_format(formats: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
    let srgb = vk::ColorSpaceKHR::SRGB_NONLINEAR;
    [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM]
        .into_iter()
        .find_map(|f| formats.iter().copied().find(|s| s.format == f && s.color_space == srgb))
        .or_else(|| formats.first().copied())
}

/// `minImageCount = max(min + 1, 3)`, clamped to a nonzero `maxImageCount`.
pub fn image_count(caps: &vk::SurfaceCapabilitiesKHR) -> u32 {
    let n = caps.min_image_count.saturating_add(1).max(3);
    if caps.max_image_count == 0 { n } else { n.min(caps.max_image_count) }
}

/// The extent to create: `currentExtent`, or the hint clamped to the surface limits when it is `0xFFFF_FFFF`. `None`
/// when minimized (a `0x0` current or maximum extent): nothing may be created.
pub fn plan_extent(caps: &vk::SurfaceCapabilitiesKHR, hint: vk::Extent2D) -> Option<vk::Extent2D> {
    let (cur, min, max) = (caps.current_extent, caps.min_image_extent, caps.max_image_extent);
    if max.width == 0 || max.height == 0 {
        return None;
    }
    let e = if cur.width == u32::MAX {
        vk::Extent2D { width: hint.width.clamp(min.width, max.width), height: hint.height.clamp(min.height, max.height) }
    } else {
        cur
    };
    (e.width != 0 && e.height != 0).then_some(e)
}

/// A swapchain of the device's surface (spec 15 §5). Presents on `Device::queue`.
pub struct Swapchain {
    _owner: Arc<DeviceOwner>,
    device: ash::Device,
    wsi: Wsi,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    hint: vk::Extent2D,
    format: vk::SurfaceFormatKHR,
    live: Option<Generation>,
    generation: u32,
    dirty: bool,
    outstanding: u32,
    retired: RetiredList<Generation>,
    /// Timeline semaphore per queue id ([`Swapchain::set_timeline`]); null when not registered.
    timelines: [vk::Semaphore; MAX_QUEUES],
}

impl Swapchain {
    /// Creates the first generation (none while minimized: the first `acquire` retries). `Error::Invalid` when the
    /// device has no surface, the surface lacks `COLOR_ATTACHMENT | TRANSFER_DST` usage, or its format lacks `BLIT_DST`.
    pub fn new(dev: &Device, extent_hint: vk::Extent2D) -> Result<Self> {
        let wsi = dev.wsi.clone().ok_or(Error::Invalid("device has no surface: open it with Device::new_presenting"))?;
        // SAFETY: the surface and physical device belong to the device's instance and are live.
        let formats = unsafe { wsi.surface_fns.get_physical_device_surface_formats(dev.physical, wsi.surface)? };
        let format = pick_format(&formats).ok_or(Error::Invalid("surface reports no format"))?;
        // SAFETY: as above.
        let features = unsafe { dev.instance.get_physical_device_format_properties(dev.physical, format.format) }.optimal_tiling_features;
        if !features.contains(vk::FormatFeatureFlags::BLIT_DST) {
            return Err(Error::Invalid("swapchain format lacks BLIT_DST"));
        }
        let mut this = Self {
            _owner: dev.owner.clone(),
            device: dev.device.clone(),
            wsi,
            physical: dev.physical,
            queue: dev.queue,
            hint: extent_hint,
            format,
            live: None,
            generation: 0,
            dirty: true,
            outstanding: 0,
            retired: RetiredList::default(),
            timelines: [vk::Semaphore::null(); MAX_QUEUES],
        };
        this.recreate()?;
        Ok(this)
    }

    /// The surface format in use.
    pub fn format(&self) -> vk::SurfaceFormatKHR {
        self.format
    }

    /// Extent of the live generation (`None` before the first successful create).
    pub fn extent(&self) -> Option<vk::Extent2D> {
        self.live.as_ref().map(|g| g.extent)
    }

    /// The live generation (0 before the first successful create).
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// Retired generations not yet collected.
    pub fn retired(&self) -> usize {
        self.retired.len()
    }

    /// Frames acquired and not yet presented.
    pub fn outstanding(&self) -> u32 {
        self.outstanding
    }

    /// Most frames with unfinished submits at once, for a caller that presents every frame: `acquire` needs a free slot,
    /// so at most `slots - 1` earlier frame submits were unfinished per the `done` it polled, and the work queued behind
    /// the oldest of them spans the frame after the last finished one, those `slots - 1` and the one being recorded.
    pub fn frames_in_flight(&self) -> usize {
        self.live.as_ref().map_or(0, |g| g.slots.len()) + 1
    }

    /// Registers the timeline semaphore that `queue`'s frame submits signal, so that a recreate can wait for them.
    pub fn set_timeline(&mut self, queue: QueueId, semaphore: vk::Semaphore) {
        self.timelines[queue.index()] = semaphore;
    }

    /// Requests a recreate at the next `acquire` (a window resize), with the extent used when the surface leaves it to
    /// the application (`currentExtent = 0xFFFF_FFFF`).
    pub fn resize(&mut self, extent_hint: vk::Extent2D) {
        self.hint = extent_hint;
        self.dirty = true;
    }

    /// Acquires the next image (spec 15 §5 result handling). Recreates first when dirty and no frame is outstanding.
    /// `timeout_ns` bounds the acquire itself; the slot check before it is a query of `done`, never a wait.
    pub fn acquire(&mut self, done: &Completed, timeout_ns: u64) -> Result<Acquire> {
        if self.dirty || self.live.is_none() {
            if !self.can_recreate(done, timeout_ns)? {
                return Ok(Acquire::Busy);
            }
            match self.recreate()? {
                Recreated::Created => {}
                Recreated::Minimized => return Ok(Acquire::Minimized),
                Recreated::Retry => return Ok(Acquire::Busy),
            }
        }
        for retry in [true, false] {
            let Some(g) = self.live.as_mut() else { return Ok(Acquire::Minimized) };
            let Some(slot) = g.slots.find_free(done) else { return Ok(Acquire::Busy) };
            let sem = g.acquire[slot];
            // SAFETY: live swapchain of this device; `sem` is unsignalled with no pending operation (free slot).
            match unsafe { self.wsi.swapchain_fns.acquire_next_image(g.swapchain, timeout_ns, sem, vk::Fence::null()) } {
                Ok((index, suboptimal)) => {
                    let i = index as usize;
                    let (Some(&image), Some(&view), Some(&present)) = (g.images.get(i), g.views.get(i), g.present.get(i)) else {
                        return Err(Error::Invalid("driver returned an image index out of range"));
                    };
                    g.slots.acquired(slot);
                    self.dirty |= suboptimal;
                    self.outstanding += 1;
                    return Ok(Acquire::Frame(Frame { index, image, view, extent: g.extent, acquire: sem, present, generation: self.generation }));
                }
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Ok(Acquire::Busy),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.dirty = true;
                    if !retry || !self.can_recreate(done, timeout_ns)? {
                        return Ok(Acquire::Busy);
                    }
                    match self.recreate()? {
                        Recreated::Created => {}
                        Recreated::Minimized => return Ok(Acquire::Minimized),
                        Recreated::Retry => return Ok(Acquire::Busy),
                    }
                }
                Err(e) => return Err(Error::Vk(e)),
            }
        }
        Ok(Acquire::Busy)
    }

    /// Records that `frame` was submitted by the submit signalling `point` (the one that waited its `acquire`): its
    /// acquire slot frees once `point` completes, and its generation retires no earlier.
    pub fn submitted(&mut self, frame: &Frame, point: Point) {
        if frame.generation != self.generation {
            return;
        }
        let Some(g) = self.live.as_mut() else { return };
        if g.acquire.iter().position(|s| *s == frame.acquire).is_some_and(|slot| g.slots.submitted(slot, point)) {
            g.uses = g.uses.after(point);
        }
    }

    /// Gives back `frame` unpresented when nothing could be recorded for it: one batch on `sub` with no command buffers
    /// [A] waits its acquire (and signals its present semaphore, never waited) and signals `tl`'s next point, claimed and
    /// returned. The generation retires no earlier than that point and is recreated at the next acquire, so its acquire
    /// semaphore is not destroyed with the acquire's signal pending, and that slot and present semaphore are never used
    /// again. A refused batch is returned; the frame is given back either way.
    ///
    /// # Safety
    /// `sub` submits on the device's main queue and signals `tl`; `frame` was acquired and not submitted.
    pub unsafe fn abandon(&mut self, sub: &mut Submitter, tl: &mut Timeline, frame: Frame) -> Result<Point> {
        self.outstanding = self.outstanding.saturating_sub(1);
        self.dirty = true;
        let point = Point { queue: sub.queue_id(), value: tl.peek_next() };
        // SAFETY: caller contract; `point` is the queue's next timeline value, claimed only once the batch is accepted.
        unsafe { sub.submit_frame(&[], &RetireAt::NOW, &[], point, frame.sync(vk::PipelineStageFlags2::ALL_COMMANDS)) }?;
        tl.next_value();
        self.submitted(&frame, point);
        Ok(point)
    }

    /// Presents `frame` on `sub`'s queue (the device's main queue). `Ok(false)`: suboptimal or out of date, recreated at
    /// the next acquire. A frame never reported with [`Swapchain::submitted`] is refused (`Invalid`) and marks the
    /// swapchain dirty, so its generation is retired.
    pub fn present(&mut self, sub: &mut Submitter, frame: Frame) -> Result<bool> {
        self.outstanding = self.outstanding.saturating_sub(1);
        if sub.queue() != self.queue {
            self.dirty = true;
            return Err(Error::Invalid("present must use the device's main queue"));
        }
        let Some(g) = self.live.as_mut().filter(|_| frame.generation == self.generation) else {
            return Err(Error::Invalid("frame of a retired swapchain generation"));
        };
        let Some(slot) = g.acquire.iter().position(|s| *s == frame.acquire).filter(|&i| g.slots.is_waited(i)) else {
            self.dirty = true;
            return Err(Error::Invalid("frame presented before its submit was recorded"));
        };
        g.slots.presented(slot);
        let fence_slot = if self.wsi.swapchain_maintenance1 {
            let mut found = None;
            for (i, (f, armed)) in g.present_fences.iter_mut().enumerate() {
                if !*armed {
                    found = Some(i);
                    break;
                }
                // SAFETY: live fence of this device.
                if unsafe { self.device.get_fence_status(*f) } == Ok(true) {
                    // SAFETY: fence is signalled and no longer in use.
                    unsafe { self.device.reset_fences(&[*f])? };
                    *armed = false;
                    found = Some(i);
                    break;
                }
            }
            match found {
                Some(i) => Some(i),
                None => {
                    // SAFETY: valid unsignalled fence; destroyed by `destroy_generation`.
                    let f = unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
                    g.present_fences.push((f, false));
                    Some(g.present_fences.len() - 1)
                }
            }
        } else {
            None
        };
        let (waits, swapchains, indices) = ([frame.present], [g.swapchain], [frame.index]);
        let fences = [fence_slot.map_or(vk::Fence::null(), |i| g.present_fences[i].0)];
        let mut fence_info = vk::SwapchainPresentFenceInfoEXT::default().fences(&fences);
        let mut info = vk::PresentInfoKHR::default().wait_semaphores(&waits).swapchains(&swapchains).image_indices(&indices);
        if fence_slot.is_some() {
            info = info.push_next(&mut fence_info);
        }
        // SAFETY: `&mut Submitter` externally synchronizes the queue; the image was acquired and its present semaphore
        // is signalled by a submitted batch.
        match unsafe { self.wsi.swapchain_fns.queue_present(self.queue, &info) } {
            Ok(false) => {
                if let Some(i) = fence_slot {
                    g.present_fences[i].1 = true;
                } else {
                    g.needs_idle = true;
                }
                Ok(true)
            }
            Ok(true) => {
                if let Some(i) = fence_slot {
                    g.present_fences[i].1 = true;
                } else {
                    g.needs_idle = true;
                }
                self.dirty = true;
                Ok(false)
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                // `OUT_OF_DATE` is not guaranteed to signal a present fence, while the semaphore wait may still run.
                if let Some(i) = fence_slot {
                    g.present_fences[i].1 = true;
                }
                g.needs_idle = true;
                self.dirty = true;
                Ok(false)
            }
            Err(e) => {
                if let Some(i) = fence_slot {
                    g.present_fences[i].1 = true;
                }
                g.needs_idle = true;
                Err(Error::Vk(e))
            }
        }
    }

    /// Destroys every retired generation whose submits `done` has reached and whose presents have finished: views,
    /// `vkDestroySwapchainKHR`, then the semaphores and fences. Returns how many.
    pub fn collect(&mut self, done: &Completed) -> usize {
        let (device, fns) = (&self.device, &self.wsi.swapchain_fns);
        // SAFETY: each collected generation is retired, its submits have completed, and either every present fence has
        // signalled (`VK_EXT_swapchain_maintenance1`) or the present queue was idled on recreate.
        self.retired.collect_if(
            done,
            |g| !g.needs_idle && g.present_fences.iter().all(|&(f, armed)| !armed || unsafe { device.get_fence_status(f) } == Ok(true)),
            |g| unsafe { destroy_generation(device, fns, g) },
        )
    }

    /// Teardown: `vkQueueWaitIdle` on `sub`'s queue, then destroys every generation.
    ///
    /// # Safety
    /// No other thread uses the queue; nothing outside `sub`'s queue still uses the images or semaphores.
    pub unsafe fn destroy(mut self, sub: &mut Submitter) {
        // SAFETY: caller contract; `&mut Submitter` synchronizes the queue.
        let _ = unsafe { self.device.queue_wait_idle(sub.queue()) };
        let (device, fns) = (&self.device, &self.wsi.swapchain_fns);
        for g in self.retired.drain().chain(self.live.take()) {
            // SAFETY: the queue is idle; each handle is destroyed once.
            unsafe { destroy_generation(device, fns, g) };
        }
    }

    /// No frame is outstanding and every submit of the live generation completed: `done` reached it, or a wait of at
    /// most `timeout_ns` on the registered timelines saw it (false when one of its queues is not registered). Creating
    /// with `oldSwapchain` while frame submits of it (each waiting an acquire semaphore) are still queued blocked
    /// `vkCreateSwapchainKHR` in one desktop driver indefinitely [M: `slice5-load --mode present`], so recreate never
    /// starts before they completed; polling alone drops the present of every frame whose `done` predates the last one.
    /// Device loss in that wait is returned.
    fn can_recreate(&self, done: &Completed, timeout_ns: u64) -> Result<bool> {
        if self.outstanding != 0 {
            return Ok(false);
        }
        let Some(g) = self.live.as_ref().filter(|g| !g.uses.is_retired(done)) else { return Ok(true) };
        let (mut sems, mut values, mut n) = ([vk::Semaphore::null(); MAX_QUEUES], [0; MAX_QUEUES], 0);
        for q in (0..MAX_QUEUES as u8).filter_map(QueueId::new).filter(|&q| g.uses.value(q) > done.get(q)) {
            if self.timelines[q.index()] == vk::Semaphore::null() {
                return Ok(false);
            }
            (sems[n], values[n], n) = (self.timelines[q.index()], g.uses.value(q), n + 1);
        }
        let info = vk::SemaphoreWaitInfo::default().semaphores(&sems[..n]).values(&values[..n]);
        // SAFETY: timeline semaphores of this device's queues, live while the swapchain is (registered by the owner).
        match unsafe { self.device.wait_semaphores(&info, timeout_ns) } {
            Err(vk::Result::ERROR_DEVICE_LOST) => Err(Error::Vk(vk::Result::ERROR_DEVICE_LOST)),
            r => Ok(r.is_ok()),
        }
    }

    /// Re-queries the surface and creates a new generation (retiring the live one).
    fn recreate(&mut self) -> Result<Recreated> {
        let fns = &self.wsi.surface_fns;
        // SAFETY: live surface and physical device of this instance.
        let caps = unsafe { fns.get_physical_device_surface_capabilities(self.physical, self.wsi.surface)? };
        let Some(extent) = plan_extent(&caps, self.hint) else { return Ok(Recreated::Minimized) };
        if !caps.supported_usage_flags.contains(USAGE) {
            return Err(Error::Invalid("surface lacks COLOR_ATTACHMENT | TRANSFER_DST usage"));
        }
        let alpha = if caps.supported_composite_alpha.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else {
            vk::CompositeAlphaFlagsKHR::from_raw(caps.supported_composite_alpha.as_raw() & caps.supported_composite_alpha.as_raw().wrapping_neg())
        };
        let old = self.live.as_ref().map_or(vk::SwapchainKHR::null(), |g| g.swapchain);
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.wsi.surface)
            .min_image_count(image_count(&caps))
            .image_format(self.format.format)
            .image_color_space(self.format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(USAGE)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(alpha)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true)
            .old_swapchain(old);
        let sc_fns = &self.wsi.swapchain_fns;
        // SAFETY: valid create info (extent nonzero and within limits, usage supported, FIFO always present [A]); `old`
        // has no outstanding frame. Destroyed by `destroy_generation`. Passing non-null `oldSwapchain` permanently
        // retires `old` regardless of whether `create_swapchain` succeeds or fails (VUID 01933). Never wait here (I9):
        // generations with `needs_idle` (no `VK_EXT_swapchain_maintenance1` or `OUT_OF_DATE` present) stay parked until
        // `Swapchain::destroy`, which owns `&mut Submitter` and idles the queue.
        let created = unsafe { sc_fns.create_swapchain(&info, None) };
        if let Some(old) = self.live.take() {
            self.retired.push(old.uses, old);
        }
        self.dirty = true;
        let swapchain = match created {
            Ok(s) => s,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(Recreated::Retry),
            Err(e) => return Err(Error::Vk(e)),
        };
        let mut g = Generation { swapchain, images: Vec::new(), views: Vec::new(), present: Vec::new(), acquire: Vec::new(), slots: AcquireSlots::new(0), present_fences: Vec::new(), needs_idle: false, uses: RetireAt::NOW, extent };
        if let Err(e) = self.fill(&mut g) {
            // SAFETY: nothing was submitted against the new generation.
            unsafe { destroy_generation(&self.device, sc_fns, g) };
            return Err(e);
        }
        self.live = Some(g);
        self.generation = self.generation.wrapping_add(1);
        self.dirty = false;
        Ok(Recreated::Created)
    }

    /// Images, views, one present semaphore per image and `images + 1` acquire semaphores of a new generation.
    fn fill(&self, g: &mut Generation) -> Result<()> {
        let d = &self.device;
        // SAFETY: live swapchain.
        g.images = unsafe { self.wsi.swapchain_fns.get_swapchain_images(g.swapchain)? };
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        for &image in &g.images {
            let info = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(self.format.format).subresource_range(range);
            // SAFETY: valid view of a swapchain image; destroyed by `destroy_generation`.
            g.views.push(unsafe { d.create_image_view(&info, None)? });
        }
        let binary = vk::SemaphoreCreateInfo::default();
        for _ in 0..g.images.len() {
            // SAFETY: binary semaphore; destroyed by `destroy_generation`.
            g.present.push(unsafe { d.create_semaphore(&binary, None)? });
        }
        for _ in 0..=g.images.len() {
            // SAFETY: as above.
            g.acquire.push(unsafe { d.create_semaphore(&binary, None)? });
        }
        g.slots = AcquireSlots::new(g.acquire.len());
        Ok(())
    }
}

/// Destroys a generation: views, the swapchain, then its semaphores.
///
/// # Safety
/// No pending GPU work or present uses any of its objects; no frame of it is outstanding.
unsafe fn destroy_generation(device: &ash::Device, fns: &ash::khr::swapchain::Device, g: Generation) {
    // SAFETY: caller contract; null handles are ignored; each handle is destroyed once.
    unsafe {
        for v in g.views {
            device.destroy_image_view(v, None);
        }
        fns.destroy_swapchain(g.swapchain, None);
        for s in g.present.into_iter().chain(g.acquire) {
            device.destroy_semaphore(s, None);
        }
        for (f, _) in g.present_fences {
            device.destroy_fence(f, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(cur: (u32, u32), max: (u32, u32), counts: (u32, u32)) -> vk::SurfaceCapabilitiesKHR {
        vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D { width: cur.0, height: cur.1 },
            min_image_extent: vk::Extent2D { width: 1, height: 1 },
            max_image_extent: vk::Extent2D { width: max.0, height: max.1 },
            min_image_count: counts.0,
            max_image_count: counts.1,
            ..Default::default()
        }
    }

    /// A `0x0` current or maximum extent is minimized: nothing may be created.
    #[test]
    fn minimized_extent_creates_nothing() {
        let hint = vk::Extent2D { width: 800, height: 600 };
        assert_eq!(plan_extent(&caps((0, 0), (0, 0), (2, 0)), hint), None);
        assert_eq!(plan_extent(&caps((0, 0), (4096, 4096), (2, 0)), hint), None);
        assert_eq!(plan_extent(&caps((640, 0), (4096, 4096), (2, 0)), hint), None);
        assert_eq!(plan_extent(&caps((640, 480), (4096, 4096), (2, 0)), hint), Some(vk::Extent2D { width: 640, height: 480 }));
        let free = caps((u32::MAX, u32::MAX), (1024, 512), (2, 0));
        assert_eq!(plan_extent(&free, hint), Some(vk::Extent2D { width: 800, height: 512 }), "hint clamped to the maximum");
    }

    /// `max(min + 1, 3)` clamped to a nonzero maximum.
    #[test]
    fn image_count_rule() {
        assert_eq!(image_count(&caps((1, 1), (1, 1), (2, 0))), 3);
        assert_eq!(image_count(&caps((1, 1), (1, 1), (3, 0))), 4);
        assert_eq!(image_count(&caps((1, 1), (1, 1), (2, 2))), 2);
        assert_eq!(image_count(&caps((1, 1), (1, 1), (1, 8))), 3);
    }

    /// `B8G8R8A8_UNORM` then `R8G8B8A8_UNORM` in `SRGB_NONLINEAR`, else the first reported.
    #[test]
    fn format_preference() {
        let f = |format, color_space| vk::SurfaceFormatKHR { format, color_space };
        let srgb = vk::ColorSpaceKHR::SRGB_NONLINEAR;
        let list = [f(vk::Format::B8G8R8A8_SRGB, srgb), f(vk::Format::R8G8B8A8_UNORM, srgb), f(vk::Format::B8G8R8A8_UNORM, srgb)];
        assert_eq!(pick_format(&list), Some(list[2]));
        assert_eq!(pick_format(&list[..2]), Some(list[1]));
        assert_eq!(pick_format(&list[..1]), Some(list[0]));
        assert_eq!(pick_format(&[]), None);
    }
}
