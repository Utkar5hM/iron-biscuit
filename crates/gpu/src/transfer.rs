//! Slice 4 recording helpers (spec 12 §7): the B1–B4 and readback barriers and the W → texture copy, sync2 only
//! (`vkCmdPipelineBarrier2`, `vkCmdCopyBufferToImage2`). With `VK_KHR_unified_image_layouts` every layout below is
//! `GENERAL` ([`crate::layout_for`]); otherwise the usual optimal layouts.
//!
//! Host → detile needs no barrier: the `vkQueueSubmit2` is the host → device domain operation (flush first if the
//! staging memory is non-coherent). W-output reuse before a detile is decided by `frame::track` (`SlotWriters`).
//! Every function records into `cb`, which must be a recording command buffer of `dev`, outside any render pass
//! instance (dynamic rendering included), and is `unsafe` for that reason alone.
//!
//! Sampling consumers (audit P1-8): the default helpers synchronize against [`SAMPLE_STAGES`] (vertex, fragment and
//! compute shaders), valid on every queue of the main family (graphics + compute) and on devices without mesh or
//! tessellation. The `_for` variants take the consumer stages explicitly: a compute-only queue passes
//! `COMPUTE_SHADER`, a mesh pipeline adds `MESH_SHADER_EXT`. Every stage passed must be a shader stage the queue
//! supports (`SHADER_SAMPLED_READ` is only valid with shader stages).

use crate::device::{Device, Error, Result};
use crate::heap::{ImageUse, layout_for};
use crate::texture::{ResidentImage, texel_block};
use ash::vk;

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

/// Default consumer stages of a sampled texture: `VERTEX_SHADER | FRAGMENT_SHADER | COMPUTE_SHADER`.
pub const SAMPLE_STAGES: S = S::from_raw(S::VERTEX_SHADER.as_raw() | S::FRAGMENT_SHADER.as_raw() | S::COMPUTE_SHADER.as_raw());

/// `(stages, SHADER_SAMPLED_READ)`, or `(NONE, NONE)` for empty stages.
fn sampled(stages: S) -> (S, A) {
    if stages.is_empty() { (S::NONE, A::NONE) } else { (stages, A::SHADER_SAMPLED_READ) }
}

/// Layout of a copy destination: `TRANSFER_DST_OPTIMAL`, or `GENERAL` with unified layouts.
pub fn copy_dst_layout(unified: bool) -> vk::ImageLayout {
    if unified { vk::ImageLayout::GENERAL } else { vk::ImageLayout::TRANSFER_DST_OPTIMAL }
}

/// Layout of a copy source (readback): `TRANSFER_SRC_OPTIMAL`, or `GENERAL` with unified layouts.
pub fn copy_src_layout(unified: bool) -> vk::ImageLayout {
    if unified { vk::ImageLayout::GENERAL } else { vk::ImageLayout::TRANSFER_SRC_OPTIMAL }
}

/// Records one buffer barrier.
///
/// # Safety
/// See the module notes; `buffer` is a live buffer of `dev` and `[offset, offset + size)` lies in it (or `size` is
/// `VK_WHOLE_SIZE`).
#[allow(clippy::too_many_arguments)]
unsafe fn buffer_barrier(dev: &Device, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64, src: (S, A), dst: (S, A)) {
    let b = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(offset)
        .size(size)];
    // SAFETY: caller contract; synchronization2 is enabled at device creation.
    unsafe { dev.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().buffer_memory_barriers(&b)) };
}

/// Records one image barrier with a layout transition.
///
/// # Safety
/// See the module notes; `image` is a live image of `dev`, `range` lies in it, and those subresources are in `old`
/// (or `old` is `UNDEFINED`, discarding them) when the barrier runs.
unsafe fn image_barrier(dev: &Device, cb: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, (old, new): (vk::ImageLayout, vk::ImageLayout), src: (S, A), dst: (S, A)) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)];
    // SAFETY: caller contract; synchronization2 is enabled at device creation.
    unsafe { dev.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

/// **B1** detile → copy: `COMPUTE_SHADER / SHADER_STORAGE_WRITE` → `COPY / TRANSFER_READ` on the W output range.
///
/// # Safety
/// See [`buffer_barrier`].
pub unsafe fn barrier_detile_to_copy(dev: &Device, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64) {
    // SAFETY: caller contract.
    unsafe { buffer_barrier(dev, cb, buffer, offset, size, (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE), (S::COPY, A::TRANSFER_READ)) };
}

/// Fresh texture slot: every mip and layer `UNDEFINED` → `SHADER_READ_ONLY_OPTIMAL` (or `GENERAL`), `NONE` →
/// [`SAMPLE_STAGES`] `/ SHADER_SAMPLED_READ`. Record it before any draw or dispatch can sample the slot's view (the
/// view covers every mip, so a draw reads levels that are not streamed yet in the validation model,
/// VUID-vkCmdDraw-None-09600); each streamed mip then goes through B2 (`after_sampling`) and B3.
///
/// # Safety
/// See [`image_barrier`]; nothing has used `image` yet; `cb`'s queue supports [`SAMPLE_STAGES`].
pub unsafe fn barrier_image_init(dev: &Device, cb: vk::CommandBuffer, image: &ResidentImage) {
    // SAFETY: caller contract.
    unsafe { barrier_image_init_for(dev, cb, image, SAMPLE_STAGES) };
}

/// [`barrier_image_init`] for consumers in `dst_stages` (shader stages `cb`'s queue supports).
///
/// # Safety
/// As [`barrier_image_init`], with `dst_stages` in place of [`SAMPLE_STAGES`].
pub unsafe fn barrier_image_init_for(dev: &Device, cb: vk::CommandBuffer, image: &ResidentImage, dst_stages: S) {
    let layouts = (vk::ImageLayout::UNDEFINED, layout_for(dev.binding.unified_layouts, ImageUse::Sampled));
    let range = image.subresource_range(0, image.desc.mips);
    // SAFETY: caller contract.
    unsafe { image_barrier(dev, cb, image.image, range, layouts, (S::NONE, A::NONE), sampled(dst_stages)) };
}

/// **B2** image prep: `NONE` (fresh, `old = UNDEFINED`) or, when `after_sampling`, [`SAMPLE_STAGES`] `/
/// SHADER_SAMPLED_READ` (recycled slot) → `COPY / TRANSFER_WRITE`, `old` → [`copy_dst_layout`].
///
/// # Safety
/// See [`image_barrier`]; `cb`'s queue supports [`SAMPLE_STAGES`] when `after_sampling`.
pub unsafe fn barrier_image_prep(dev: &Device, cb: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, old: vk::ImageLayout, after_sampling: bool) {
    let stages = if after_sampling { SAMPLE_STAGES } else { S::NONE };
    // SAFETY: caller contract.
    unsafe { barrier_image_prep_for(dev, cb, image, range, old, stages) };
}

/// [`barrier_image_prep`] after sampling in `src_stages` (`NONE` for a fresh slot).
///
/// # Safety
/// As [`barrier_image_prep`], with `src_stages` (shader stages `cb`'s queue supports, or `NONE`).
pub unsafe fn barrier_image_prep_for(dev: &Device, cb: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, old: vk::ImageLayout, src_stages: S) {
    let layouts = (old, copy_dst_layout(dev.binding.unified_layouts));
    // SAFETY: caller contract.
    unsafe { image_barrier(dev, cb, image, range, layouts, sampled(src_stages), (S::COPY, A::TRANSFER_WRITE)) };
}

/// **B3** copy → sample: `COPY / TRANSFER_WRITE` → [`SAMPLE_STAGES`] `/ SHADER_SAMPLED_READ`, [`copy_dst_layout`] →
/// `SHADER_READ_ONLY_OPTIMAL` (or `GENERAL`).
///
/// # Safety
/// See [`image_barrier`]; `cb`'s queue supports [`SAMPLE_STAGES`].
pub unsafe fn barrier_copy_to_sample(dev: &Device, cb: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange) {
    // SAFETY: caller contract.
    unsafe { barrier_copy_to_sample_for(dev, cb, image, range, SAMPLE_STAGES) };
}

/// [`barrier_copy_to_sample`] for consumers in `dst_stages`.
///
/// # Safety
/// As [`barrier_copy_to_sample`], with `dst_stages` (shader stages `cb`'s queue supports) in place of [`SAMPLE_STAGES`].
pub unsafe fn barrier_copy_to_sample_for(dev: &Device, cb: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, dst_stages: S) {
    let unified = dev.binding.unified_layouts;
    let layouts = (copy_dst_layout(unified), layout_for(unified, ImageUse::Sampled));
    // SAFETY: caller contract.
    unsafe { image_barrier(dev, cb, image, range, layouts, (S::COPY, A::TRANSFER_WRITE), sampled(dst_stages)) };
}

/// **B4** instgen → draw: `COMPUTE_SHADER / SHADER_STORAGE_WRITE` → `VERTEX_ATTRIBUTE_INPUT | INDEX_INPUT |
/// DRAW_INDIRECT | VERTEX_SHADER` / `VERTEX_ATTRIBUTE_READ | INDEX_READ | INDIRECT_COMMAND_READ |
/// SHADER_STORAGE_READ` on the W range (the vertex shader reads the instance records by BDA).
///
/// # Safety
/// See [`buffer_barrier`].
pub unsafe fn barrier_compute_to_draw(dev: &Device, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64) {
    let dst = (
        S::VERTEX_ATTRIBUTE_INPUT | S::INDEX_INPUT | S::DRAW_INDIRECT | S::VERTEX_SHADER,
        A::VERTEX_ATTRIBUTE_READ | A::INDEX_READ | A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ,
    );
    // SAFETY: caller contract.
    unsafe { buffer_barrier(dev, cb, buffer, offset, size, (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE), dst) };
}

/// RT → readback: the attachment's writes → `COPY / TRANSFER_READ`, `old` → [`copy_src_layout`]. Colour:
/// `COLOR_ATTACHMENT_OUTPUT / COLOR_ATTACHMENT_WRITE`; depth: `EARLY|LATE_FRAGMENT_TESTS /
/// DEPTH_STENCIL_ATTACHMENT_WRITE` (chosen by `range.aspect_mask`).
///
/// # Safety
/// See [`image_barrier`].
pub unsafe fn barrier_rt_to_readback(dev: &Device, cb: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, old: vk::ImageLayout) {
    let src = if range.aspect_mask.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        (S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS, A::DEPTH_STENCIL_ATTACHMENT_WRITE)
    } else {
        (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE)
    };
    let layouts = (old, copy_src_layout(dev.binding.unified_layouts));
    // SAFETY: caller contract.
    unsafe { image_barrier(dev, cb, image, range, layouts, src, (S::COPY, A::TRANSFER_READ)) };
}

/// Readback → host: `COPY / TRANSFER_WRITE` → `HOST / HOST_READ` on the readback buffer range. The CPU reads only
/// after polling the submission's timeline point.
///
/// # Safety
/// See [`buffer_barrier`].
pub unsafe fn barrier_readback_to_host(dev: &Device, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64) {
    // SAFETY: caller contract.
    unsafe { buffer_barrier(dev, cb, buffer, offset, size, (S::COPY, A::TRANSFER_WRITE), (S::HOST, A::HOST_READ)) };
}

/// One (mip, layer) region of a W → texture copy: rows of `row_bytes` (the detile `dst_row_pitch`) at `buffer_offset`,
/// covering the whole mip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyRegion {
    /// Byte offset of the first row in the source buffer.
    pub buffer_offset: u64,
    /// Bytes per row of elements (texel blocks for BCn).
    pub row_bytes: u32,
    /// Mip level.
    pub mip: u32,
    /// Array layer.
    pub layer: u32,
}

/// `vkCmdCopyBufferToImage2` of whole mips into `image`, which must be in [`copy_dst_layout`]. `bufferRowLength` is
/// in **texels**: `row_bytes / bpe × block width` (for BCn: row blocks × 4), and must cover the mip width;
/// `bufferImageHeight` = 0 (rows tightly packed). Offsets must be multiples of the texel block size (8/16 B for BCn,
/// 4 B for D32's DEPTH aspect, which also requires a graphics-capable queue).
///
/// # Safety
/// See the module notes; `src` is a live buffer of `dev` with `TRANSFER_SRC` usage containing every region's rows
/// when the copy runs, and the regions' subresources are bound (sparse) and ordered by B1/B2.
pub unsafe fn copy_buffer_to_image(dev: &Device, cb: vk::CommandBuffer, src: vk::Buffer, image: &ResidentImage, regions: &[CopyRegion]) -> Result<()> {
    let (bw, _, bpe) = texel_block(image.desc.format).ok_or(Error::Invalid("texture format outside spec 12 §2"))?;
    let mut out = Vec::with_capacity(regions.len());
    for r in regions {
        if r.mip >= image.desc.mips || r.layer >= image.desc.layers {
            return Err(Error::Invalid("copy region outside the image"));
        }
        if r.row_bytes % bpe != 0 || r.buffer_offset % u64::from(bpe) != 0 {
            return Err(Error::Invalid("copy row pitch or offset not a multiple of the texel block size"));
        }
        let (w, h) = image.mip_extent(r.mip);
        let row_texels = (r.row_bytes / bpe).checked_mul(bw).ok_or(Error::Invalid("copy row pitch overflows"))?;
        if row_texels < w {
            return Err(Error::Invalid("copy row pitch shorter than the mip width"));
        }
        out.push(
            vk::BufferImageCopy2::default()
                .buffer_offset(r.buffer_offset)
                .buffer_row_length(row_texels)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: image.aspect(), mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                .image_offset(vk::Offset3D::default())
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 }),
        );
    }
    if out.is_empty() {
        return Ok(());
    }
    let info = vk::CopyBufferToImageInfo2::default()
        .src_buffer(src)
        .dst_image(image.image)
        .dst_image_layout(copy_dst_layout(dev.binding.unified_layouts))
        .regions(&out);
    // SAFETY: caller contract; every region lies in the image, with texel-block-aligned offsets and a row length
    // covering the extent (checked above).
    unsafe { dev.device.cmd_copy_buffer_to_image2(cb, &info) };
    Ok(())
}
