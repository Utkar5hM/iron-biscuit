//! Constant-buffer bases (spec 08 sections 3-4): one command per guest constant bank, on the path chosen at device
//! creation ([`crate::BindingCaps::path`]) or a supported fallback requested explicitly.
//!
//! Push-data / push-constant layout (the translator follows it; the regions never overlap):
//!
//! ```text
//! [IMAGE_PUSH_OFFSET, +IMAGE_PUSH_BYTES)   image/sampler indices (heap push-index mappings, or push constants)
//! [CONSTANT_PUSH_OFFSET, budget)           constant banks
//! ```
//! Per bank `b`:
//! - `HeapPushAddress`: push data at `CONSTANT_PUSH_OFFSET + b * HEAP_PUSH_STRIDE`: `PUSH_ADDRESS` mapping of the UBO
//!   (8 B, base rounded down to `minUniformBufferOffsetAlignment`, VUID-vkCmdDraw-None-11441) then the 16 B block index.
//! - `PushUbo`: push-descriptor UBO at binding `b` of the push set; the 16 B-aligned base is already a legal offset.
//! - `Bda`: 8 B device address in push constants at `CONSTANT_PUSH_OFFSET + b * BDA_PUSH_STRIDE`, read as
//!   `PhysicalStorageBuffer`.
//!
//! Root layouts (Slice 4.5, audit P1-12): a D3D12 root signature carries several table offsets, root CBVs and up to
//! 64 DWORDs of root constants, more than the 16 B image/sampler prefix. [`ConstantBinder::set_bank_base`] moves the
//! banks above a larger root region (`CONSTANT_PUSH_OFFSET` stays the default), and [`ConstantBinder::push_raw`]
//! writes arbitrary root words below the banks on the binder's push mechanism (push data or push constants).

use crate::caps::{BindingCaps, ConstantPath, HEAP_PUSH_BYTES};
use crate::device::{Device, DeviceOwner, Error, Result};
use crate::ext;
use ash::vk;
use biscuit_frame::cbv::{CBV_ALIGN, rebase};
use std::ffi::c_void;
use std::sync::Arc;

/// Start of the image/sampler region of push data (heap path) or push constants (push-descriptor fallback).
pub const IMAGE_PUSH_OFFSET: u32 = 0;
/// Size of the image/sampler region: image index, sampler index and 8 B for the translator.
pub const IMAGE_PUSH_BYTES: u32 = 16;
/// Start of the constant banks, after the image/sampler region.
pub const CONSTANT_PUSH_OFFSET: u32 = IMAGE_PUSH_OFFSET + IMAGE_PUSH_BYTES;
/// Push-data bytes per bank on the heap path (12 used, 16 keeps every address 8-byte aligned: VUID-11247).
pub const HEAP_PUSH_STRIDE: u32 = 16;
/// Push-constant bytes per bank on the BDA path.
pub const BDA_PUSH_STRIDE: u32 = 8;
const _: () = assert!(IMAGE_PUSH_OFFSET + IMAGE_PUSH_BYTES <= CONSTANT_PUSH_OFFSET && CONSTANT_PUSH_OFFSET % 8 == 0);

/// Banks of `stride` bytes that fit `budget` bytes of push space above `base`.
fn push_banks(budget: u64, base: u32, stride: u32) -> u32 {
    u32::try_from(budget.saturating_sub(u64::from(base)) / u64::from(stride)).unwrap_or(u32::MAX)
}

/// Where a constant buffer lives: `offset` bytes into `buffer` (normally the sparse window, created with
/// `UNIFORM_BUFFER` usage), whose byte 0 is at device address `address`.
#[derive(Clone, Copy, Debug)]
pub struct ConstantSource {
    /// The buffer.
    pub buffer: vk::Buffer,
    /// Size of `buffer` in bytes.
    pub buffer_size: u64,
    /// Device address of its byte 0.
    pub address: u64,
    /// Guest base inside the buffer (16-byte aligned).
    pub offset: u64,
    /// Bytes the shader may read from the guest base (push-descriptor range).
    pub range: u64,
}

/// The pipeline state push descriptors and push constants are recorded against (unused on the heap path).
#[derive(Clone, Copy, Debug)]
pub struct PushTarget {
    /// Graphics or compute.
    pub bind_point: vk::PipelineBindPoint,
    /// Pipeline layout holding the push set and the push-constant range.
    pub layout: vk::PipelineLayout,
    /// Index of the push-descriptor set.
    pub set: u32,
    /// Stages of the push-constant range.
    pub stages: vk::ShaderStageFlags,
}

/// Records constant-buffer bases on one path.
pub struct ConstantBinder {
    _owner: Arc<DeviceOwner>,
    path: ConstantPath,
    device: ash::Device,
    min_ubo_align: u64,
    max_ubo_range: u64,
    banks: u32,
    bank_base: u32,
    push_budget: u64,
    heap: Option<ext::DescriptorHeapFns>,
    push: Option<ash::khr::push_descriptor::Device>,
}

impl ConstantBinder {
    /// True when `path` can run on a device with `caps` (the locked order picks the first supported one).
    pub fn supports(caps: &BindingCaps, path: ConstantPath) -> bool {
        match path {
            ConstantPath::HeapPushAddress => caps.heap.is_some_and(|h| push_banks(h.max_push_data, CONSTANT_PUSH_OFFSET, HEAP_PUSH_STRIDE) > 0),
            ConstantPath::PushUbo => caps.max_push_descriptors.is_some_and(|n| n > 0) && caps.min_ubo_align <= CBV_ALIGN,
            ConstantPath::Bda => push_banks(u64::from(caps.max_push_constants), CONSTANT_PUSH_OFFSET, BDA_PUSH_STRIDE) > 0,
        }
    }

    /// A binder on `path`, or on the device's chosen path when `None`. `Invalid` when the device cannot run it.
    pub fn new(dev: &Device, path: Option<ConstantPath>) -> Result<Self> {
        let caps = &dev.binding;
        let path = path.unwrap_or(caps.path);
        if !Self::supports(caps, path) {
            return Err(Error::Invalid("constant path not supported by this device"));
        }
        let (heap, push) = match path {
            ConstantPath::HeapPushAddress => (Some(dev.heap_fns.ok_or(Error::Invalid("descriptor heap commands not loaded"))?), None),
            ConstantPath::PushUbo => (None, Some(dev.push_descriptor.clone().ok_or(Error::Invalid("push descriptors not enabled"))?)),
            ConstantPath::Bda => (None, None),
        };
        let push_budget = match path {
            ConstantPath::HeapPushAddress => caps.heap.map_or(0, |h| h.max_push_data),
            _ => u64::from(caps.max_push_constants),
        };
        let max_ubo_range = u64::from(caps.max_ubo_range);
        let mut this = Self {
            _owner: dev.owner.clone(),
            path,
            device: dev.device.clone(),
            min_ubo_align: caps.min_ubo_align,
            max_ubo_range,
            banks: 0,
            bank_base: CONSTANT_PUSH_OFFSET,
            push_budget,
            heap,
            push,
        };
        this.banks = this.banks_at(CONSTANT_PUSH_OFFSET, caps);
        Ok(this)
    }

    /// Banks addressable with the banks starting at push byte `base`.
    fn banks_at(&self, base: u32, caps: &BindingCaps) -> u32 {
        match self.path {
            ConstantPath::HeapPushAddress => push_banks(self.push_budget, base, HEAP_PUSH_STRIDE),
            ConstantPath::PushUbo => caps.max_push_descriptors.unwrap_or(0),
            ConstantPath::Bda => push_banks(self.push_budget, base, BDA_PUSH_STRIDE),
        }
    }

    /// Moves the constant banks to start at push byte `base` (a multiple of 8, at least [`CONSTANT_PUSH_OFFSET`]), so
    /// `[0, base)` is free for root words written with [`ConstantBinder::push_raw`]. `Invalid` when no bank would fit.
    /// The push-UBO path keeps its banks in the push set (only the root region grows). The translator must use the
    /// same base.
    pub fn set_bank_base(&mut self, dev: &Device, base: u32) -> Result<()> {
        if base < CONSTANT_PUSH_OFFSET || base % 8 != 0 {
            return Err(Error::Invalid("bank base below the image/sampler region or not 8-byte aligned"));
        }
        if u64::from(base) > self.push_budget {
            return Err(Error::Invalid("bank base beyond the push budget"));
        }
        let banks = self.banks_at(base, &dev.binding);
        if banks == 0 {
            return Err(Error::Invalid("no constant bank fits above the bank base"));
        }
        (self.bank_base, self.banks) = (base, banks);
        Ok(())
    }

    /// Push byte where bank 0 starts (heap and BDA paths).
    pub fn bank_base(&self) -> u32 {
        self.bank_base
    }

    /// Push bytes available on this path (`maxPushDataSize` or `maxPushConstantsSize`).
    pub fn push_budget(&self) -> u64 {
        self.push_budget
    }

    /// Writes `data` (root constants, table offsets, root descriptor addresses, ...) at push byte `offset`, on the
    /// path's push mechanism: `vkCmdPushDataEXT` (heap) or `vkCmdPushConstants` (push-UBO, BDA). `offset` and the
    /// length are multiples of 4, the range is non-empty, inside the push budget and never overlaps the banks.
    ///
    /// # Safety
    /// `cb` is recording; on the push-constant paths `target.layout` matches the bound pipeline and its push range
    /// for `target.stages` covers `[offset, offset + data.len())`.
    pub unsafe fn push_raw(&self, cb: vk::CommandBuffer, offset: u32, data: &[u8], target: &PushTarget) -> Result<()> {
        let len = u32::try_from(data.len()).map_err(|_| Error::Invalid("push range too long"))?;
        let end = offset.checked_add(len).ok_or(Error::Invalid("push range overflows"))?;
        if len == 0 || offset % 4 != 0 || len % 4 != 0 || u64::from(end) > self.push_budget {
            return Err(Error::Invalid("push range empty, not 4-byte aligned, or beyond the push budget"));
        }
        let bank_end = match self.path {
            ConstantPath::HeapPushAddress => self.bank_base.saturating_add(self.banks.saturating_mul(HEAP_PUSH_STRIDE)),
            ConstantPath::Bda => self.bank_base.saturating_add(self.banks.saturating_mul(BDA_PUSH_STRIDE)),
            // Push-UBO banks live in the push set: the whole push range is free for root words.
            ConstantPath::PushUbo => 0,
        };
        if bank_end > 0 && offset < bank_end && end > self.bank_base {
            return Err(Error::Invalid("push range overlaps the constant banks"));
        }
        match self.heap {
            Some(fns) => {
                let info = ext::PushDataInfo {
                    s_type: ext::STRUCTURE_TYPE_PUSH_DATA_INFO,
                    p_next: std::ptr::null(),
                    offset,
                    data: ext::HostAddressRangeConst { address: data.as_ptr().cast::<c_void>(), size: data.len() },
                };
                // SAFETY: recording command buffer (caller); `info` and `data` outlive the call; offset and size are
                // multiples of 4 inside maxPushDataSize (checked above).
                unsafe { (fns.cmd_push_data)(cb, &info) };
            }
            // SAFETY: caller contract; the range is 4-aligned inside maxPushConstantsSize (checked above).
            None => unsafe { self.device.cmd_push_constants(cb, target.layout, target.stages, offset, data) },
        }
        Ok(())
    }

    /// The path in use.
    pub fn path(&self) -> ConstantPath {
        self.path
    }

    /// Banks this path can address at once (push descriptors, or push space above the image/sampler region).
    pub fn banks(&self) -> u32 {
        self.banks
    }

    /// Records bank `bank`'s base for the following draws or dispatches.
    ///
    /// # Safety
    /// `cb` is recording; `src.buffer` is live with `UNIFORM_BUFFER` usage and `src.address` is its address; on the
    /// push paths `target.layout` matches the bound pipeline (push set `target.set`, push constants for `bank`).
    pub unsafe fn bind(&self, cb: vk::CommandBuffer, bank: u32, src: &ConstantSource, target: &PushTarget) -> Result<()> {
        if bank >= self.banks {
            return Err(Error::Invalid("constant bank beyond the path's budget"));
        }
        if src.offset % CBV_ALIGN != 0 {
            return Err(Error::Invalid("constant base not 16-byte aligned"));
        }
        // VUID-VkDescriptorBufferInfo-offset-00340, -range-00341, -range-00342: a non-empty range inside the buffer.
        if src.range == 0 || src.offset.checked_add(src.range).is_none_or(|end| end > src.buffer_size) {
            return Err(Error::Invalid("constant range empty or outside the buffer"));
        }
        // VUID-VkWriteDescriptorSet-descriptorType-00332: a UBO descriptor range is at most maxUniformBufferRange.
        if self.path == ConstantPath::PushUbo && src.range > self.max_ubo_range {
            return Err(Error::Invalid("constant range above maxUniformBufferRange"));
        }
        let addr = src.address.checked_add(src.offset).ok_or(Error::Invalid("constant address overflows"))?;
        match (self.path, self.heap, &self.push) {
            (ConstantPath::HeapPushAddress, Some(fns), _) => {
                let r = rebase(addr, self.min_ubo_align).map_err(|_| Error::Invalid("constant base"))?;
                // The rebased UBO must stay inside `src.buffer` (VUID-vkCmdDraw-None-11441 reads from `r.base`).
                if r.base < src.address {
                    return Err(Error::Invalid("rebased constant base falls before the buffer start"));
                }
                let data = [r.base as u32, (r.base >> 32) as u32, r.block];
                let info = ext::PushDataInfo {
                    s_type: ext::STRUCTURE_TYPE_PUSH_DATA_INFO,
                    p_next: std::ptr::null(),
                    offset: self.bank_base + bank * HEAP_PUSH_STRIDE,
                    data: ext::HostAddressRangeConst { address: data.as_ptr().cast::<c_void>(), size: HEAP_PUSH_BYTES as usize },
                };
                // SAFETY: recording command buffer (caller); `info` and `data` outlive the call; offset + 12 is within
                // maxPushDataSize (bank < banks) and both are multiples of 4 (VUID-VkPushDataInfoEXT-offset-11243/11418);
                // the bank lies above the image/sampler region.
                unsafe { (fns.cmd_push_data)(cb, &info) };
            }
            (ConstantPath::PushUbo, _, Some(push)) => {
                let info = [vk::DescriptorBufferInfo { buffer: src.buffer, offset: src.offset, range: src.range }];
                let write = [vk::WriteDescriptorSet::default().dst_binding(bank).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&info)];
                // SAFETY: caller contract; the offset is 16-aligned and `min_ubo_align` <= 16 (checked in `new`).
                unsafe { push.cmd_push_descriptor_set(cb, target.bind_point, target.layout, target.set, &write) };
            }
            (ConstantPath::Bda, _, _) => {
                let offset = self.bank_base + bank * BDA_PUSH_STRIDE;
                // SAFETY: caller contract; offset + 8 <= maxPushConstantsSize (bank < banks), above the image region.
                unsafe { self.device.cmd_push_constants(cb, target.layout, target.stages, offset, &addr.to_ne_bytes()) };
            }
            _ => return Err(Error::Invalid("constant path functions missing")),
        }
        Ok(())
    }
}
