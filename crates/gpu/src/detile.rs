//! GPU detile pipeline (spec 12 §5): one compute dispatch per (mip, slice) region turns a GFX10.3 64KB-block or linear
//! staging span into packed rows in W, ready for `vkCmdCopyBufferToImage2`.
//!
//! The shader (`shaders/detile.comp`, committed SPIR-V rebuilt by `cargo xtask check`) reads and writes memory by BDA
//! only and takes the 128 B push words `biscuit_stream::tile` returns; this module never interprets them beyond the
//! extent. Two pipeline variants, both 128 B of push data at offset 0:
//! - [`DetileMode::Classic`]: classic `VkPipelineLayout` (no sets, one 128 B compute push range), `vkCmdPushConstants`.
//!   Spec 12 §5's default on every device, including between descriptor-heap draws (4C confirms 0 VUID).
//! - [`DetileMode::Heap`]: `VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT`, no layout, `vkCmdPushDataEXT`: the
//!   fallback if mixing a classic pipeline into a heap command buffer is ever refused.
//!
//! No subgroup ops, LDS or barriers: wave-size independent, so no `requiredSubgroupSize`.

use crate::device::{Device, DeviceOwner, Error, Result};
use crate::ext;
use ash::vk;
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
        if !dev.slice4.shader_int64 {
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

    /// Binds the pipeline, pushes `push` and dispatches `(ceil(ex/8), ceil(ey/8), 1)` for one (mip, slice) region.
    /// `extent` (elements) must equal the push words' `extent` field (word 6); an empty extent records nothing.
    ///
    /// # Safety
    /// `cb` is a recording command buffer of this device outside a render pass instance, on a compute-capable queue;
    /// for [`DetileMode::Heap`], descriptor heaps are bound in `cb`. When it runs, `push`'s `src` span and `dst` rows
    /// lie in live BDA buffers and every read/write of them is ordered by barriers (spec 12 §7).
    pub unsafe fn record_dispatch(&self, cb: vk::CommandBuffer, push: &[u32; 32], (ex, ey): (u32, u32)) -> Result<()> {
        if ex > 0xFFFF || ey > 0xFFFF || push[6] != ex | (ey << 16) {
            return Err(Error::Invalid("dispatch extent differs from the push words' extent"));
        }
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
            d.cmd_dispatch(cb, ex.div_ceil(DETILE_GROUP), ey.div_ceil(DETILE_GROUP), 1);
        }
        Ok(())
    }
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
