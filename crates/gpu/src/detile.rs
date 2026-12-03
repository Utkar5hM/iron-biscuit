//! GPU detile pipeline (spec 12 §5, spec 21 W3): one compute dispatch per (mip, slice) region turns a GFX10.3
//! 64KB-block or linear staging span into packed rows in W, ready for `vkCmdCopyBufferToImage2`. An *ext* dispatch
//! (`shape` bit 13: 3D, or MSAA with bit 14) covers every z or sample of the region as `ez` packed planes.
//!
//! The shader (`shaders/detile.comp`, committed SPIR-V rebuilt by `cargo xtask check`) reads and writes memory by BDA
//! only and takes the 128 B push words `biscuit_stream::tile` returns; this module never interprets them beyond the
//! extent. Two pipeline variants, both 128 B of push data at offset 0:
//! - [`DetileMode::Classic`]: classic `VkPipelineLayout` (no sets, one 128 B compute push range), `vkCmdPushConstants`.
//!   Spec 12 §5's default on every device, including between descriptor-heap draws (4C confirms 0 VUID).
//! - [`DetileMode::Heap`]: `VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT`, no layout, `vkCmdPushDataEXT`: the
//!   fallback if mixing a classic pipeline into a heap command buffer is ever refused.
//!
//! No subgroup ops, LDS or barriers: wave-size independent, so no `requiredSubgroupSize`. 1 B / 2 B elements use
//! core 32-bit storage-buffer atomics on the destination dword, so no 8/16-bit storage feature is required; an
//! unknown element size writes nothing. Because a 1 B / 2 B dispatch reads and rewrites whole dwords, it is recorded
//! only through [`DetilePipeline::record_dispatch_subdword`], which checks that the caller's source and destination
//! spans are dword-padded and cover the dispatch's padded footprint ([`subdword_footprint`]); the caller orders every
//! other access to the padded destination range against the dispatch.

use crate::device::{Device, DeviceOwner, Error, Result};
use crate::ext;
use ash::vk;
use std::ops::Range;
use std::sync::Arc;

/// The committed SPIR-V of `shaders/detile.comp`.
const SPV: &[u8] = include_bytes!("../shaders/detile.comp.spv");
/// SPIR-V magic number (little-endian words).
const SPIRV_MAGIC: u32 = 0x0723_0203;
/// Push bytes of the detile ABI.
pub const DETILE_PUSH_BYTES: u32 = 128;
/// Workgroup size in x and y (`local_size_x/y`).
pub const DETILE_GROUP: u32 = 8;

/// How the pipeline receives its 128 push bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetileMode {
    /// Classic pipeline layout and `vkCmdPushConstants`.
    Classic,
    /// Descriptor-heap pipeline and `vkCmdPushDataEXT` (needs `VK_EXT_descriptor_heap`, `maxPushDataSize` ≥ 128).
    Heap,
}

/// The detile compute pipeline. Destroyed on drop: drop it after the GPU has finished every dispatch recorded with it.
pub struct DetilePipeline {
    _owner: Arc<DeviceOwner>,
    device: ash::Device,
    mode: DetileMode,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    push_data: Option<ext::DescriptorHeapFns>,
}

/// The committed SPIR-V as words.
fn words() -> Result<Vec<u32>> {
    if SPV.len() % 4 != 0 {
        return Err(Error::Invalid("detile SPIR-V is not a whole number of words"));
    }
    let words: Vec<u32> = SPV.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    if words.first() != Some(&SPIRV_MAGIC) {
        return Err(Error::Invalid("detile SPIR-V has no magic number"));
    }
    Ok(words)
}

impl DetilePipeline {
    /// Builds the pipeline for `mode`. Needs `shaderInt64` (enabled by [`Device`] when present); `Heap` also needs the
    /// descriptor heap enabled with `maxPushDataSize` ≥ 128.
    pub fn new(dev: &Device, mode: DetileMode) -> Result<Self> {
        if !dev.image_caps.shader_int64 {
            return Err(Error::Invalid("detile needs shaderInt64"));
        }
        let push_data = match mode {
            DetileMode::Classic => None,
            DetileMode::Heap => {
                let caps = dev.binding.heap.ok_or(Error::Invalid("descriptor heap not enabled"))?;
                if caps.max_push_data < u64::from(DETILE_PUSH_BYTES) {
                    return Err(Error::Invalid("maxPushDataSize below the 128 B detile push"));
                }
                Some(dev.heap_fns.ok_or(Error::Invalid("descriptor heap commands not loaded"))?)
            }
        };
        let d = &dev.device;
        let code = words()?;
        let mut this = Self { _owner: dev.owner.clone(), device: d.clone(), mode, layout: vk::PipelineLayout::null(), pipeline: vk::Pipeline::null(), push_data };
        if mode == DetileMode::Classic {
            let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: DETILE_PUSH_BYTES }];
            // SAFETY: valid create info; destroyed in `Drop`.
            this.layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)? };
        }
        // SAFETY: `code` is validated SPIR-V (vulkan1.3 / 1.4, `cargo xtask check`); destroyed right after pipeline creation.
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)? };
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(ext::PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT);
        let mut info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(this.layout);
        if mode == DetileMode::Heap {
            info = info.push_next(&mut flags2);
        }
        // SAFETY: every create-info struct outlives the call; the module is no longer needed once the call returns.
        let created = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        // SAFETY: unused by any pending work (pipelines do not keep their module).
        unsafe { d.destroy_shader_module(module, None) };
        this.pipeline = created.map_err(|(_, e)| e)?.first().copied().ok_or(Error::Invalid("no pipeline returned"))?;
        Ok(this)
    }

    /// The variant this pipeline was built for.
    pub fn mode(&self) -> DetileMode {
        self.mode
    }

    /// The pipeline.
    pub fn pipeline(&self) -> vk::Pipeline {
        self.pipeline
    }

    /// The classic layout (null for [`DetileMode::Heap`]).
    pub fn layout(&self) -> vk::PipelineLayout {
        self.layout
    }

    /// Binds the pipeline, pushes `push` and dispatches `(ceil(ex/8), ceil(ey/8), ez)` for one (mip, slice) region of
    /// 4, 8 or 16 B elements (1 B / 2 B: [`DetilePipeline::record_dispatch_subdword`]); `ez` is 1, or word 13's planes
    /// for an ext push (which also needs `shaderInt64` reads of its 64 B ext row, live while the dispatch runs).
    /// `extent` (elements) must equal the push words' `extent` field (word 6); an empty extent records nothing.
    ///
    /// # Safety
    /// `cb` is a recording command buffer of this device outside a render pass instance, on a compute-capable queue;
    /// for [`DetileMode::Heap`], descriptor heaps are bound in `cb`. When it runs, `push`'s `src` span and `dst` rows
    /// lie in live BDA buffers and every read/write of them is ordered by barriers (spec 12 §7).
    pub unsafe fn record_dispatch(&self, cb: vk::CommandBuffer, push: &[u32; 32], extent: (u32, u32)) -> Result<()> {
        if !(2..=4).contains(&(push[10] & 0xF)) {
            return Err(Error::Invalid("detile element size is not 4, 8 or 16 B (1 B / 2 B: record_dispatch_subdword)"));
        }
        // SAFETY: caller contract.
        unsafe { self.record(cb, push, extent) }
    }

    /// [`DetilePipeline::record_dispatch`] for 1 B / 2 B elements, which read whole source dwords and atomically
    /// rewrite whole destination dwords. `src` and `dst` are the device-address spans the caller owns for this
    /// dispatch (the staging span and the W output); both must start and end on a dword and contain the dispatch's
    /// dword-padded footprint ([`subdword_footprint`]), else nothing is recorded.
    ///
    /// # Safety
    /// As [`DetilePipeline::record_dispatch`], for the whole spans: when it runs, no other work reads or writes any
    /// byte of `dst` and no other work writes any byte of `src` unless ordered against the dispatch by barriers
    /// (the padded dwords are shared with neighbouring bytes outside the element extent).
    pub unsafe fn record_dispatch_subdword(&self, cb: vk::CommandBuffer, push: &[u32; 32], extent: (u32, u32), src: Range<u64>, dst: Range<u64>) -> Result<()> {
        if push[10] & 0xF >= 2 {
            return Err(Error::Invalid("detile element size is not 1 or 2 B"));
        }
        check_subdword_spans(push, extent, &src, &dst)?;
        // SAFETY: caller contract; the spans cover the padded footprint (checked).
        unsafe { self.record(cb, push, extent) }
    }

    /// Records one dispatch (element size already checked).
    ///
    /// # Safety
    /// As [`DetilePipeline::record_dispatch`].
    unsafe fn record(&self, cb: vk::CommandBuffer, push: &[u32; 32], (ex, ey): (u32, u32)) -> Result<()> {
        if ex > 0xFFFF || ey > 0xFFFF || push[6] != ex | (ey << 16) {
            return Err(Error::Invalid("dispatch extent differs from the push words' extent"));
        }
        let ez = planes(push)?;
        if ex == 0 || ey == 0 {
            return Ok(());
        }
        let mut bytes = [0u8; DETILE_PUSH_BYTES as usize];
        for (b, w) in bytes.chunks_exact_mut(4).zip(push) {
            b.copy_from_slice(&w.to_le_bytes());
        }
        let d = &self.device;
        // SAFETY: caller contract; the push covers exactly the 128 B range of the layout / `maxPushDataSize` (checked in
        // `new`), offset 0, a multiple of 4.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            match self.push_data {
                None => d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes),
                Some(fns) => {
                    let info = ext::PushDataInfo {
                        s_type: ext::STRUCTURE_TYPE_PUSH_DATA_INFO,
                        p_next: std::ptr::null(),
                        offset: 0,
                        data: ext::HostAddressRangeConst { address: bytes.as_ptr().cast(), size: bytes.len() },
                    };
                    (fns.cmd_push_data)(cb, &info);
                }
            }
            d.cmd_dispatch(cb, ex.div_ceil(DETILE_GROUP), ey.div_ceil(DETILE_GROUP), ez);
        }
        Ok(())
    }
}

/// Dispatch z of `push`: 1, or the planes of an ext push (`shape` bit 13, word 13 low half, 1..=0xFFFF).
fn planes(push: &[u32; 32]) -> Result<u32> {
    if push[10] & 0x2000 == 0 {
        return Ok(1);
    }
    match push[13] & 0xFFFF {
        0 => Err(Error::Invalid("ext detile with zero planes")),
        ez => Ok(ez),
    }
}

/// The dword-padded device-address footprints `(source, destination)` of a 1 B / 2 B detile of `push` over
/// `(ex, ey)` elements, from the push words alone (spec 12 §5, spec 21 W3 ABI): linear sources exactly, swizzled ones as
/// the 64 KiB blocks between the first block the extent reaches and the last one of the last 3D z plane; destinations
/// as the rows' bytes of every plane. Both widen to whole dwords. `Invalid` for an empty extent or an address overflow.
pub fn subdword_footprint(push: &[u32; 32], (ex, ey): (u32, u32)) -> Result<(Range<u64>, Range<u64>)> {
    const BAD: Error = Error::Invalid("detile footprint out of range");
    if ex == 0 || ey == 0 {
        return Err(BAD);
    }
    let w = |i: usize| u64::from(push[i]);
    let (src, dst, base, pitch, row, shape) = (w(0) | w(1) << 32, w(2) | w(3) << 32, w(4), w(5), w(8), push[10]);
    let bpe_log2 = shape & 0xF;
    let (ex, ey) = (u64::from(ex), u64::from(ey));
    let ez = u64::from(planes(push)?);
    // 3D: the last z plane starts `(ez - 1) >> bd_log2` planes of `plane_blocks` blocks later; samples share blocks.
    let last_plane = if shape & 0x6000 == 0x2000 { ((ez - 1) >> (push[13] >> 16 & 0xF)) * w(14) } else { 0 };
    let rel = if shape & 0x1000 != 0 {
        base..base + (((ey - 1) * row + ex) << bpe_log2)
    } else {
        let (tx, ty) = (u64::from(push[7] & 0xFFFF), u64::from(push[7] >> 16));
        let (bw, bh) = ((shape >> 4) & 0xF, (shape >> 8) & 0xF);
        let block = |x: u64, y: u64| ((y >> bh) * row + (x >> bw)) << 16;
        base + block(tx, ty)..base + (last_plane << 16) + block(ex - 1 + tx, ey - 1 + ty) + (1 << 16)
    };
    let source = src.wrapping_add(rel.start)..src.wrapping_add(rel.end);
    let rows = (ey - 1).checked_mul(pitch).and_then(|r| r.checked_add(ex << bpe_log2));
    let rows = rows.and_then(|r| (ez - 1).checked_mul(w(15))?.checked_add(r)).ok_or(BAD)?;
    let dest = dst..dst.checked_add(rows).ok_or(BAD)?;
    let pad = |r: Range<u64>| -> Option<Range<u64>> { (r.start < r.end).then_some(r.start & !3..r.end.checked_next_multiple_of(4)?) };
    Ok((pad(source).ok_or(BAD)?, pad(dest).ok_or(BAD)?))
}

/// Checks the caller's spans of a 1 B / 2 B dispatch: dword-aligned at both ends and containing the padded footprint.
fn check_subdword_spans(push: &[u32; 32], extent: (u32, u32), src: &Range<u64>, dst: &Range<u64>) -> Result<()> {
    if extent.0 == 0 || extent.1 == 0 {
        return Ok(());
    }
    if [src.start, src.end, dst.start, dst.end].iter().any(|a| a % 4 != 0) {
        return Err(Error::Invalid("1 B / 2 B detile spans must be dword-padded"));
    }
    let (need_src, need_dst) = subdword_footprint(push, extent)?;
    let covers = |have: &Range<u64>, need: &Range<u64>| have.start <= need.start && need.end <= have.end;
    if !covers(src, &need_src) || !covers(dst, &need_dst) {
        return Err(Error::Invalid("1 B / 2 B detile spans do not cover the dword-padded footprint"));
    }
    Ok(())
}

impl Drop for DetilePipeline {
    fn drop(&mut self) {
        // SAFETY: owned handles (null ones are ignored); the GPU is done with them (type contract).
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Linear push words: `bpe_log2`, `ex` x `ey` elements, source row pitch `row` elements, destination pitch `pitch`.
    fn linear(src: u64, dst: u64, bpe_log2: u32, (ex, ey): (u32, u32), row: u32, pitch: u32) -> [u32; 32] {
        let mut w = [0u32; 32];
        (w[0], w[1], w[2], w[3]) = (src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32);
        (w[5], w[6], w[8], w[10]) = (pitch, ex | ey << 16, row, bpe_log2 | 1 << 12);
        w
    }

    /// A 3 x 2 region of 1 B elements: 3 B rows end mid-dword, so the padded footprint reaches the next dword and an
    /// unpadded or short span is refused.
    #[test]
    fn subdword_spans_cover_padded_dwords() -> Result<()> {
        let w = linear(0x1000, 0x2000, 0, (3, 2), 256, 3);
        let (src, dst) = subdword_footprint(&w, (3, 2))?;
        assert_eq!((src, dst.clone()), (0x1000..0x1104, 0x2000..0x2008), "259 B and 6 B, padded");
        check_subdword_spans(&w, (3, 2), &(0x1000..0x1104), &(0x2000..0x2008))?;
        assert!(check_subdword_spans(&w, (3, 2), &(0x1000..0x1104), &(0x2000..0x2006)).is_err(), "unpadded destination");
        assert!(check_subdword_spans(&w, (3, 2), &(0x1000..0x1103), &dst).is_err(), "unpadded source");
        assert!(check_subdword_spans(&w, (3, 2), &(0x1004..0x1104), &dst).is_err(), "source misses the first dword");
        // A destination starting mid-dword pads down: the caller owns the whole first dword.
        let w = linear(0x1000, 0x2002, 1, (1, 1), 1, 2);
        assert_eq!(subdword_footprint(&w, (1, 1))?.1, 0x2000..0x2004);
        assert!(check_subdword_spans(&w, (1, 1), &(0x1000..0x1004), &(0x2000..0x2004)).is_ok());
        Ok(())
    }

    /// Swizzled: the footprint spans the 64 KiB blocks of the extent (a chunk's `tail` word carries `y0`).
    #[test]
    fn subdword_swizzled_blocks() -> Result<()> {
        let mut w = linear(0x10_0000, 0x2000, 0, (300, 10), 2, 300);
        (w[7], w[10]) = (256 << 16, 8 << 4 | 8 << 8);
        let (src, _) = subdword_footprint(&w, (300, 10))?;
        assert_eq!(src, 0x10_0000 + (2 << 16)..0x10_0000 + (4 << 16), "block row 1, blocks 0 and 1");
        // 3D ext: 3 z planes 5 blocks apart, destination planes 3000 B apart; MSAA (bit 14): samples share blocks.
        (w[10], w[13], w[14], w[15]) = (8 << 4 | 8 << 8 | 1 << 13, 3, 5, 3000);
        let (src, dst) = subdword_footprint(&w, (300, 10))?;
        assert_eq!((src.end, dst), (0x10_0000 + ((10 + 4) << 16), 0x2000..0x2000 + 2 * 3000 + 9 * 300 + 300));
        w[10] |= 1 << 14;
        assert_eq!(subdword_footprint(&w, (300, 10))?.0.end, 0x10_0000 + (4 << 16));
        w[13] = 0;
        assert!(subdword_footprint(&w, (300, 10)).is_err(), "zero planes");
        Ok(())
    }
}
