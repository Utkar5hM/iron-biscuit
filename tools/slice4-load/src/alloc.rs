//! `--mode alloc`: the Slice 4.5 allocation and root-layout surfaces under the validation layer (audit P1-11, P1-12).
//!
//! 1. **Slab suballocation:** 4,200 plain 16x16 textures bound through one `ImageAllocator` (more than the 4,096
//!    `maxMemoryAllocationCount` floor) must use at most 8 `VkDeviceMemory` objects. Half are freed and as many
//!    reallocated (no new memory object: freed ranges are reused), then all are freed (only the last slab of the
//!    memory type stays, the others are released), then the allocator is destroyed.
//! 2. **Shapes:** `ResidentImage::new_with_spec` for 2D (full chain), 3D, cube and 4x MSAA, pooled, each moved
//!    `UNDEFINED -> GENERAL` by one barrier batch that the validation layer and SyncVal check on submit.
//! 3. **Root layouts:** `ConstantBinder::set_bank_base` moves the banks above a 64 B root region (bad bases are
//!    refused) and `push_raw` records root words below the banks (an overlapping range is refused) in the same command
//!    buffer.

use crate::Res;
use crate::ctx::{Ctx, MAIN};
use ash::vk;
use biscuit_gpu::alloc::DEFAULT_SLAB;
use biscuit_gpu::{CONSTANT_PUSH_OFFSET, ConstantBinder, ConstantPath, ImageAllocator, PushTarget, ResidentImage, TextureDesc, TextureSpec};
use biscuit_mem::timeline::RetireAt;

/// Small textures bound through the allocator (above the 4,096 allocation-count floor).
const SMALL: usize = 4200;
/// Memory objects the small textures may use.
const MAX_OBJECTS: usize = 8;
/// Root region below the moved constant banks.
const ROOT_BYTES: u32 = 64;

fn desc(format: vk::Format, size: u32, mips: u32, layers: u32) -> TextureDesc {
    TextureDesc { format, width: size, height: size, mips, layers, array_view: false }
}

/// One allocator, the images it placed and a pipeline layout, destroyed together on every exit path (success or
/// error). While `in_flight`, submitted GPU work may still use them: dropping then leaks them instead (never a destroy
/// under the GPU), which only happens when neither the submission's wait nor a device-wide wait succeeded.
struct Scope<'d> {
    dev: &'d biscuit_gpu::Device,
    alloc: Option<ImageAllocator>,
    imgs: Vec<ResidentImage>,
    layout: vk::PipelineLayout,
    in_flight: bool,
}

impl<'d> Scope<'d> {
    fn new(dev: &'d biscuit_gpu::Device) -> Res<Self> {
        Ok(Self { dev, alloc: Some(ImageAllocator::new(dev, DEFAULT_SLAB)?), imgs: Vec::new(), layout: vk::PipelineLayout::null(), in_flight: false })
    }

    fn alloc(&mut self) -> Res<&mut ImageAllocator> {
        Ok(self.alloc.as_mut().ok_or("allocator destroyed")?)
    }

    /// Places one image of `spec` in the allocator and keeps it.
    fn place(&mut self, spec: TextureSpec) -> Res<&ResidentImage> {
        let dev = self.dev;
        let img = ResidentImage::new_with_spec(dev, Some(self.alloc()?), spec)?;
        self.imgs.push(img);
        Ok(&self.imgs[self.imgs.len() - 1])
    }

    /// Destroys the images at the odd positions, keeping the rest in order.
    fn free_every_other(&mut self) -> Res<()> {
        let (dev, imgs) = (self.dev, std::mem::take(&mut self.imgs));
        let alloc = self.alloc()?;
        let mut kept = Vec::with_capacity(imgs.len() / 2 + 1);
        for (i, img) in imgs.into_iter().enumerate() {
            if i % 2 == 1 {
                // SAFETY: never used by the GPU; freed once.
                unsafe { img.destroy_in(dev, alloc) };
            } else {
                kept.push(img);
            }
        }
        self.imgs = kept;
        Ok(())
    }

    /// Destroys every image (the allocator stays).
    fn free_all(&mut self) {
        let Some(alloc) = self.alloc.as_mut() else { return };
        for img in self.imgs.drain(..) {
            // SAFETY: no GPU work uses them (`in_flight` is clear whenever this runs); freed once.
            unsafe { img.destroy_in(self.dev, alloc) };
        }
    }

    /// Submits `cb` on the main queue and waits for it; on any failure waits for the whole device, so the images may
    /// be destroyed whatever happened.
    fn submit_and_wait(&mut self, ctx: &mut Ctx, cb: vk::CommandBuffer) -> Res<()> {
        self.in_flight = true;
        let done = ctx.submit(self.dev.queue, &[cb], &RetireAt::NOW, &[], MAIN).and_then(|v| ctx.wait(MAIN, v));
        // SAFETY: the device is live; waiting for it idle is always valid.
        if done.is_ok() || unsafe { self.dev.device.device_wait_idle() }.is_ok() {
            self.in_flight = false;
        }
        done
    }
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        if self.in_flight {
            return;
        }
        self.free_all();
        // SAFETY: every image placed in a slab was destroyed above and no GPU work uses the slabs or the layout
        // (`in_flight` is clear); a null layout is ignored.
        unsafe {
            if let Some(alloc) = self.alloc.take() {
                alloc.destroy(self.dev);
            }
            self.dev.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

fn small(scope: &mut Scope) -> Res<()> {
    scope.place(desc(vk::Format::R8G8B8A8_UNORM, 16, 1, 1).into()).map(|_| ())
}

/// Phase 1: slab suballocation and release. Returns whether every check held.
fn slabs(ctx: &Ctx) -> Res<bool> {
    let mut scope = Scope::new(ctx.dev)?;
    for _ in 0..SMALL {
        small(&mut scope)?;
    }
    let pooled = scope.imgs.iter().filter(|i| i.pooled().is_some_and(|p| !p.dedicated())).count();
    let full = scope.alloc()?.memory_objects();
    scope.free_every_other()?;
    let half = scope.alloc()?.memory_objects();
    for _ in 0..SMALL - scope.imgs.len() {
        small(&mut scope)?;
    }
    let refilled = scope.alloc()?.memory_objects();
    scope.free_all();
    let empty = scope.alloc()?.memory_objects();
    drop(scope);
    let ok = pooled == SMALL && full <= MAX_OBJECTS && half == full && refilled == full && empty == 1;
    println!(
        "alloc: {SMALL} textures, {pooled} pooled, memory objects {full} (<= {MAX_OBJECTS}), after freeing half {half}, refilled {refilled}, all freed {empty} (last slab kept) -> {}",
        if ok { "PASS" } else { "FAIL" }
    );
    Ok(ok)
}

/// A pipeline layout whose push-constant range covers the whole push budget (the non-heap `push_raw` target).
fn push_layout(ctx: &Ctx, bytes: u32) -> Res<vk::PipelineLayout> {
    let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: bytes }];
    // SAFETY: valid create info; destroyed by the caller.
    Ok(unsafe { ctx.dev.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None)? })
}

/// Phases 2 and 3: image shapes and root layouts, recorded into one submission. Every image and the layout are
/// destroyed on every exit path, after the submission (if any) completed.
fn shapes_and_roots(ctx: &mut Ctx) -> Res<bool> {
    let dev = ctx.dev;
    let mut scope = Scope::new(dev)?;
    let rgba = vk::Format::R8G8B8A8_UNORM;
    let msaa_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
    let specs: [(&str, TextureSpec); 4] = [
        ("2D", desc(rgba, 256, 9, 1).into()),
        ("3D", TextureSpec::from(desc(rgba, 32, 6, 1)).volume(16)),
        ("cube", TextureSpec::from(desc(rgba, 64, 7, 6)).cube(true)),
        ("MSAA x4", TextureSpec::from(desc(rgba, 128, 1, 1)).usage(msaa_usage).samples(vk::SampleCountFlags::TYPE_4)),
    ];
    for (name, spec) in specs {
        let img = scope.place(spec)?;
        println!("alloc: {name} image {}x{} mips {} layers {} pooled {}", img.desc.width, img.desc.height, img.desc.mips, img.desc.layers, img.pooled().is_some_and(|p| !p.dedicated()));
    }
    let mut binder = ConstantBinder::new(dev, None)?;
    let budget = u32::try_from(binder.push_budget()).unwrap_or(u32::MAX);
    let base = CONSTANT_PUSH_OFFSET + ROOT_BYTES;
    let refused = binder.set_bank_base(dev, 4).is_err() && binder.set_bank_base(dev, budget.saturating_add(8)).is_err();
    binder.set_bank_base(dev, base)?;
    let heap = binder.path() == ConstantPath::HeapPushAddress;
    if !heap {
        scope.layout = push_layout(ctx, budget)?;
    }
    let target = PushTarget { bind_point: vk::PipelineBindPoint::COMPUTE, layout: scope.layout, set: 0, stages: vk::ShaderStageFlags::COMPUTE };
    let root: Vec<u8> = (0..ROOT_BYTES).map(|b| b as u8).collect();
    let cb = ctx.command_buffers(1)?[0];
    ctx.begin(cb)?;
    let barriers: Vec<vk::ImageMemoryBarrier2> = scope
        .imgs
        .iter()
        .map(|i| {
            vk::ImageMemoryBarrier2::default()
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(i.image)
                .subresource_range(i.subresource_range(0, i.desc.mips))
        })
        .collect();
    // SAFETY: `cb` is recording; the images are live and unused; the push ranges are checked by `push_raw`. A failure
    // here leaves `cb` unsubmitted, so the scope may destroy what it references.
    let overlap = unsafe {
        dev.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        binder.push_raw(cb, CONSTANT_PUSH_OFFSET, &root, &target)?;
        binder.push_raw(cb, base - 8, &[0u8; 16], &target).is_err()
    };
    ctx.end(cb)?;
    scope.submit_and_wait(ctx, cb)?;
    drop(scope);
    // Push-descriptor banks take no push space, so only the push-space paths refuse an overlapping root range.
    let overlap_ok = overlap || binder.path() == ConstantPath::PushUbo;
    let ok = refused && overlap_ok && binder.bank_base() == base;
    println!(
        "alloc: constants path {:?}, push budget {budget} B, bank base {} ({} banks), bad bases refused {refused}, root words pushed, overlap refused {overlap} -> {}",
        binder.path(),
        binder.bank_base(),
        binder.banks(),
        if ok { "PASS" } else { "FAIL" }
    );
    Ok(ok)
}

/// Runs the mode; `Ok(true)` when every check held.
pub fn run(ctx: &mut Ctx) -> Res<bool> {
    let a = slabs(ctx)?;
    let b = shapes_and_roots(ctx)?;
    Ok(a && b)
}
