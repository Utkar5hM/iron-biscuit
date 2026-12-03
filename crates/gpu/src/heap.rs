//! Image and sampler descriptors (spec 08 section 5), selected once per device:
//! - [`DescriptorHeaps`] (`VK_EXT_descriptor_heap`): a resource heap (32 B image / 16 B buffer descriptors) and a
//!   sampler heap (32 B), host-visible and coherent, written from the CPU with `vkWrite{Resource,Sampler}DescriptorsEXT`
//!   at slot offsets from `biscuit_frame::slots::SlotSpace` and bound with `vkCmdBind{Resource,Sampler}HeapEXT`. The
//!   sampler heap always reserves `minSamplerHeapReservedRangeWithEmbedded`, so pipelines may use up to
//!   `maxDescriptorHeapEmbeddedSamplers` embedded samplers (driver-owned, never written here; VUID-vkCmdDraw-pBindInfo-11375).
//! - [`PushImages`] (fallback, no heap): `vkCmdPushDescriptorSet` with `VkImageView`/`VkSampler` objects; samplers are
//!   created once per interned state.
//!
//! Host writes need no barrier: a queue submission makes earlier host writes to coherent memory visible. Slots in
//! flight must never be rewritten (`SlotSpace::is_writable`).
//!
//! Threads (Slice 4.5, audit P1-12): [`DescriptorHeaps`] is `Send + Sync`. Its `write_*` methods take `&self` and
//! write only the descriptor-sized range at the given offset (`vkWrite*DescriptorsEXT` writes host memory and needs no
//! external synchronization of the device), so recording threads may write disjoint slots concurrently; writing the
//! same slot from two threads at once is excluded by the `unsafe` contract of each `write_*` method. Every object here is destroyed on drop: drop it after the
//! GPU has finished every submission that used it. Each holds the device's owner, so the `VkDevice` outlives it.

pub mod root;

use crate::caps::{HeapCaps, pick};
use crate::constants::PushTarget;
use crate::device::{Device, DeviceOwner, Error, Result};
use crate::ext;
use ash::vk;
use biscuit_frame::slots::SpaceLayout;
use std::sync::Arc;

type Flags = vk::MemoryPropertyFlags;

/// How a shader uses an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageUse {
    /// Sampled or read-only.
    Sampled,
    /// Storage (read-write).
    Storage,
}

/// The layout an image is in for `use_`: `GENERAL` for everything with `VK_KHR_unified_image_layouts`, otherwise the
/// usual read-only layout for sampling and `GENERAL` for storage.
pub fn layout_for(unified: bool, use_: ImageUse) -> vk::ImageLayout {
    match (unified, use_) {
        (false, ImageUse::Sampled) => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        _ => vk::ImageLayout::GENERAL,
    }
}

/// One mapped heap buffer; `range.address` is aligned to the heap's base alignment.
struct HeapBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    range: ext::DeviceAddressRange,
    ptr: *mut u8,
    reserved: u64,
}

impl HeapBuffer {
    fn new(dev: &Device, bytes: u64, align: u64, reserved: u64) -> Result<Self> {
        let d = &dev.device;
        let usage = ext::BUFFER_USAGE_DESCRIPTOR_HEAP_BIT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let size = bytes.checked_add(align).ok_or(Error::Invalid("heap size"))?;
        // SAFETY: valid create info; destroyed in `Drop` or on the failure paths below.
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)? };
        let mut this = Self { buffer, memory: vk::DeviceMemory::null(), range: ext::DeviceAddressRange::default(), ptr: std::ptr::null_mut(), reserved };
        // SAFETY: live buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let (dl, hv, hc) = (Flags::DEVICE_LOCAL, Flags::HOST_VISIBLE, Flags::HOST_COHERENT);
        let Some(ty) = pick(&dev.memory, req.memory_type_bits, &[(dl | hv | hc, Flags::empty()), (hv | hc, Flags::empty())]) else {
            this.destroy(d);
            return Err(Error::Invalid("no host-visible coherent memory type for a descriptor heap"));
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags);
        // SAFETY: valid allocate info; the buffer is unbound and its memory is freed in `destroy`; mapped once.
        let mapped = unsafe {
            d.allocate_memory(&info, None).and_then(|m| {
                this.memory = m;
                d.bind_buffer_memory(buffer, m, 0)?;
                d.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            })
        };
        let ptr = match mapped {
            Ok(p) => p.cast::<u8>(),
            Err(e) => {
                this.destroy(d);
                return Err(e.into());
            }
        };
        // SAFETY: SHADER_DEVICE_ADDRESS usage and the feature are enabled.
        let base = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let address = base.next_multiple_of(align);
        // SAFETY: `address - base` < `align`, and the buffer is `bytes + align` long, so the offset stays in the mapping.
        this.ptr = unsafe { ptr.add((address - base) as usize) };
        this.range = ext::DeviceAddressRange { address, size: bytes };
        Ok(this)
    }

    /// The CPU range of `size` bytes at heap `offset`, which must lie above the reserved range.
    fn dst(&self, offset: u64, size: u64, align: u64) -> Result<ext::HostAddressRange> {
        if align > 1 && offset % align != 0 {
            return Err(Error::Invalid("descriptor offset misaligned"));
        }
        let end = offset.checked_add(size).ok_or(Error::Invalid("descriptor offset overflows"))?;
        if offset < self.reserved || end > self.range.size {
            return Err(Error::Invalid("descriptor outside the heap's slot range"));
        }
        // SAFETY: `[offset, end)` lies inside the mapped heap (checked above).
        Ok(ext::HostAddressRange { address: unsafe { self.ptr.add(offset as usize) }.cast(), size: size as usize })
    }

    fn bind_info(&self) -> ext::BindHeapInfo {
        ext::BindHeapInfo {
            s_type: ext::STRUCTURE_TYPE_BIND_HEAP_INFO,
            p_next: std::ptr::null(),
            heap_range: self.range,
            reserved_range_offset: 0,
            reserved_range_size: self.reserved,
        }
    }

    fn destroy(&mut self, d: &ash::Device) {
        // SAFETY: owned handles (null ones are ignored); freeing the memory unmaps it. The GPU is done (module contract).
        unsafe {
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
        (self.buffer, self.memory) = (vk::Buffer::null(), vk::DeviceMemory::null());
    }
}

/// Resource and sampler descriptor heaps. `Send + Sync`: see the module notes.
pub struct DescriptorHeaps {
    _owner: Arc<DeviceOwner>,
    device: ash::Device,
    fns: ext::DescriptorHeapFns,
    caps: HeapCaps,
    resource: HeapBuffer,
    sampler: HeapBuffer,
    embedded: Vec<vk::SamplerCreateInfo<'static>>,
}

// SAFETY: the raw pointers are the heaps' persistent mappings, valid for the object's lifetime and owned by it; the
// stored embedded-sampler infos have a null `p_next` (`set_embedded`). Mutation of `self` is through `&mut self`.
unsafe impl Send for DescriptorHeaps {}
// SAFETY: `&self` methods write host memory only through `HeapBuffer::dst` ranges, whose disjointness between
// concurrent callers is part of each `unsafe` method's contract; `bind` records into a caller-synchronized command
// buffer; every other `&self` access is a read of immutable state.
unsafe impl Sync for DescriptorHeaps {}

impl DescriptorHeaps {
    /// A `resource_bytes` resource heap and a `sampler_bytes` sampler heap, each including its reserved range.
    pub fn new(dev: &Device, resource_bytes: u64, sampler_bytes: u64) -> Result<Self> {
        let caps = dev.binding.heap.ok_or(Error::Invalid("descriptor heap not enabled"))?;
        let fns = dev.heap_fns.ok_or(Error::Invalid("descriptor heap commands not loaded"))?;
        let s_res = caps.min_sampler_reserved_embedded.max(caps.min_sampler_reserved);
        if resource_bytes <= caps.min_resource_reserved || resource_bytes > caps.max_resource_heap || sampler_bytes <= s_res || sampler_bytes > caps.max_sampler_heap {
            return Err(Error::Invalid("heap size outside (reserved range, max heap size]"));
        }
        let resource = HeapBuffer::new(dev, resource_bytes, caps.resource_heap_align.max(1), caps.min_resource_reserved)?;
        let sampler = match HeapBuffer::new(dev, sampler_bytes, caps.sampler_heap_align.max(1), s_res) {
            Ok(s) => s,
            Err(e) => {
                let mut r = resource;
                r.destroy(&dev.device);
                return Err(e);
            }
        };
        Ok(Self { _owner: dev.owner.clone(), device: dev.device.clone(), fns, caps, resource, sampler, embedded: Vec::new() })
    }

    /// Slot layout of the resource heap: one 32 B slot holds an image or a buffer descriptor.
    pub fn resource_layout(&self) -> SpaceLayout {
        let c = &self.caps;
        SpaceLayout {
            reserved: self.resource.reserved,
            size: c.image_size.max(c.buffer_size),
            align: c.image_align.max(c.buffer_align),
            heap_bytes: self.resource.range.size,
        }
    }

    /// Pushes `bytes` of push data at `offset` (`vkCmdPushDataEXT`): root constants, addresses and slot indices.
    ///
    /// # Safety
    /// `cb` is a recording command buffer of this device; `offset + bytes.len()` is within `maxPushDataSize`.
    pub unsafe fn push_data(&self, cb: vk::CommandBuffer, offset: u32, bytes: &[u8]) {
        let info = ext::PushDataInfo {
            s_type: ext::STRUCTURE_TYPE_PUSH_DATA_INFO,
            p_next: std::ptr::null(),
            offset,
            data: ext::HostAddressRangeConst { address: bytes.as_ptr().cast(), size: bytes.len() },
        };
        // SAFETY: caller contract; `info` borrows `bytes` for the call.
        unsafe { (self.fns.cmd_push_data)(cb, &info) };
    }

    /// Slot layout of the sampler heap, above the embedded-sampler reserve.
    pub fn sampler_layout(&self) -> SpaceLayout {
        SpaceLayout { reserved: self.sampler.reserved, size: self.caps.sampler_size, align: self.caps.sampler_align, heap_bytes: self.sampler.range.size }
    }

    /// Writes an image descriptor (`ty` = `SAMPLED_IMAGE` or `STORAGE_IMAGE`) at resource-heap `offset`.
    ///
    /// # Safety
    /// `view.image` is a live image of this device; `view.p_next` is valid; the slot is not in use by the GPU, and
    /// no other thread writes the same slot concurrently.
    pub unsafe fn write_image(&self, offset: u64, ty: vk::DescriptorType, view: &vk::ImageViewCreateInfo<'_>, layout: vk::ImageLayout) -> Result<()> {
        let dst = self.resource.dst(offset, self.caps.image_size, self.caps.image_align)?;
        let image = ext::ImageDescriptorInfo { s_type: ext::STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO, p_next: std::ptr::null(), p_view: std::ptr::from_ref(view).cast(), layout };
        let info = ext::ResourceDescriptorInfo { s_type: ext::STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO, p_next: std::ptr::null(), ty, data: ext::ResourceDescriptorData { p_image: &image } };
        // SAFETY: caller contract; `dst` covers `imageDescriptorSize` bytes of the mapping (VUID-...-size-11207).
        unsafe { (self.fns.write_resource_descriptors)(self.device.handle(), 1, &info, &dst) }.result()?;
        Ok(())
    }

    /// Writes a buffer descriptor (`UNIFORM_BUFFER` or `STORAGE_BUFFER`) for `range` at resource-heap `offset`.
    ///
    /// # Safety
    /// `range` lies in a live buffer of this device with the matching usage; the slot is not in use by the GPU, and
    /// no other thread writes the same slot concurrently.
    pub unsafe fn write_buffer(&self, offset: u64, ty: vk::DescriptorType, range: ext::DeviceAddressRange) -> Result<()> {
        let dst = self.resource.dst(offset, self.caps.buffer_size, self.caps.buffer_align)?;
        let info = ext::ResourceDescriptorInfo { s_type: ext::STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO, p_next: std::ptr::null(), ty, data: ext::ResourceDescriptorData { p_address_range: &range } };
        // SAFETY: caller contract; `dst` covers `bufferDescriptorSize` bytes of the mapping.
        unsafe { (self.fns.write_resource_descriptors)(self.device.handle(), 1, &info, &dst) }.result()?;
        Ok(())
    }

    /// Writes a sampler descriptor at sampler-heap `offset` (above the embedded reserve).
    ///
    /// # Safety
    /// `info.p_next` is valid and has no YCbCr conversion (VUID-vkWriteSamplerDescriptorsEXT-pSamplers-11204); the
    /// slot is not in use by the GPU, and no other thread writes the same slot concurrently.
    pub unsafe fn write_sampler(&self, offset: u64, info: &vk::SamplerCreateInfo<'_>) -> Result<()> {
        let dst = self.sampler.dst(offset, self.caps.sampler_size, self.caps.sampler_align)?;
        // SAFETY: caller contract; `dst` covers `samplerDescriptorSize` bytes of the mapping.
        unsafe { (self.fns.write_sampler_descriptors)(self.device.handle(), 1, std::ptr::from_ref(info).cast(), &dst) }.result()?;
        Ok(())
    }

    /// Records embedded sampler `index` (the next index `EmbeddedSamplers::intern` handed out), for pipeline mappings.
    /// `info.p_next` must be null (extension structs are not stored).
    pub fn set_embedded(&mut self, index: u32, info: vk::SamplerCreateInfo<'static>) -> Result<()> {
        if index as usize != self.embedded.len() || index >= self.caps.max_embedded_samplers {
            return Err(Error::Invalid("embedded sampler index not the next one, or beyond maxDescriptorHeapEmbeddedSamplers"));
        }
        if !info.p_next.is_null() {
            return Err(Error::Invalid("embedded sampler info with a p_next chain"));
        }
        self.embedded.push(info);
        Ok(())
    }

    /// Embedded sampler `index`: the `pEmbeddedSampler` of a descriptor mapping.
    pub fn embedded(&self, index: u32) -> Option<&vk::SamplerCreateInfo<'static>> {
        self.embedded.get(index as usize)
    }

    /// Binds both heaps; they stay bound for the rest of the command buffer.
    ///
    /// # Safety
    /// `cb` is a recording primary command buffer of this device.
    pub unsafe fn bind(&self, cb: vk::CommandBuffer) {
        let (r, s) = (self.resource.bind_info(), self.sampler.bind_info());
        // SAFETY: caller contract; ranges were checked against the heap limits in `new`, base addresses are aligned,
        // and reserved ranges start at 0 with at least the minimum size (VUID-11232..11236, 11223..11226).
        unsafe {
            (self.fns.cmd_bind_resource_heap)(cb, &r);
            (self.fns.cmd_bind_sampler_heap)(cb, &s);
        }
    }
}

impl Drop for DescriptorHeaps {
    fn drop(&mut self) {
        self.resource.destroy(&self.device);
        self.sampler.destroy(&self.device);
    }
}

/// One push-descriptor image binding.
#[derive(Clone, Copy, Debug)]
pub struct PushImage {
    /// Binding in the push set.
    pub binding: u32,
    /// `SAMPLED_IMAGE`, `STORAGE_IMAGE`, `COMBINED_IMAGE_SAMPLER` or `SAMPLER`.
    pub ty: vk::DescriptorType,
    /// View, sampler and layout ([`layout_for`]).
    pub info: vk::DescriptorImageInfo,
}

/// Fallback without a descriptor heap: push descriptors and one `VkSampler` per interned sampler state.
pub struct PushImages {
    _owner: Arc<DeviceOwner>,
    device: ash::Device,
    push: ash::khr::push_descriptor::Device,
    max: u32,
    samplers: Vec<vk::Sampler>,
}

impl PushImages {
    /// Needs `VK_KHR_push_descriptor`.
    pub fn new(dev: &Device) -> Result<Self> {
        let push = dev.push_descriptor.clone().ok_or(Error::Invalid("push descriptors not enabled"))?;
        Ok(Self { _owner: dev.owner.clone(), device: dev.device.clone(), push, max: dev.binding.max_push_descriptors.unwrap_or(0), samplers: Vec::new() })
    }

    /// Creates sampler `index` (the next index `EmbeddedSamplers::intern` handed out).
    ///
    /// # Safety
    /// `info.p_next` is valid.
    pub unsafe fn add_sampler(&mut self, index: u32, info: &vk::SamplerCreateInfo<'_>) -> Result<vk::Sampler> {
        if index as usize != self.samplers.len() {
            return Err(Error::Invalid("sampler index not the next one"));
        }
        // SAFETY: caller contract; destroyed in `Drop`.
        let s = unsafe { self.device.create_sampler(info, None)? };
        self.samplers.push(s);
        Ok(s)
    }

    /// Sampler `index`.
    pub fn sampler(&self, index: u32) -> Option<vk::Sampler> {
        self.samplers.get(index as usize).copied()
    }

    /// Pushes `images` into the push set of `target`.
    ///
    /// # Safety
    /// `cb` is recording; views and samplers are live; `target.layout`'s set `target.set` is a push set declaring
    /// each binding with the given type; images are in the given layouts when the commands run.
    pub unsafe fn push(&self, cb: vk::CommandBuffer, target: &PushTarget, images: &[PushImage]) -> Result<()> {
        if images.is_empty() || images.len() > self.max as usize {
            return Err(Error::Invalid("push-descriptor count outside 1..=maxPushDescriptors"));
        }
        let writes: Vec<_> = images
            .iter()
            .map(|i| vk::WriteDescriptorSet::default().dst_binding(i.binding).descriptor_type(i.ty).image_info(std::slice::from_ref(&i.info)))
            .collect();
        // SAFETY: caller contract; `writes` borrows `images` for the call.
        unsafe { self.push.cmd_push_descriptor_set(cb, target.bind_point, target.layout, target.set, &writes) };
        Ok(())
    }
}

/// What one push-descriptor write holds (spec 19 G2, push backend).
#[derive(Clone, Copy, Debug)]
pub enum PushInfo {
    /// An image or sampler.
    Image(vk::DescriptorImageInfo),
    /// A buffer range.
    Buffer(vk::DescriptorBufferInfo),
}

/// One push-descriptor write of any kind.
#[derive(Clone, Copy, Debug)]
pub struct PushWrite {
    /// Binding in the push set.
    pub binding: u32,
    /// Descriptor type.
    pub ty: vk::DescriptorType,
    /// Contents.
    pub info: PushInfo,
}

/// Most writes [`PushImages::push_writes`] takes in one call (no allocation: a fixed array on the stack).
pub const MAX_PUSH_WRITES: usize = 32;

impl PushImages {
    /// The device's `maxPushDescriptors`.
    pub fn max_descriptors(&self) -> u32 {
        self.max
    }

    /// Pushes `writes` (images, samplers and buffers) into the push set of `target`, without allocating.
    ///
    /// # Safety
    /// As [`PushImages::push`]; buffers are live with the usage their type needs.
    pub unsafe fn push_writes(&self, cb: vk::CommandBuffer, target: &PushTarget, writes: &[PushWrite]) -> Result<()> {
        if writes.is_empty() || writes.len() > (self.max as usize).min(MAX_PUSH_WRITES) {
            return Err(Error::Invalid("push-descriptor count outside 1..=min(maxPushDescriptors, 32)"));
        }
        let mut sets = [vk::WriteDescriptorSet::default(); MAX_PUSH_WRITES];
        for (out, w) in sets.iter_mut().zip(writes) {
            *out = vk::WriteDescriptorSet::default().dst_binding(w.binding).descriptor_type(w.ty);
            out.descriptor_count = 1;
            match &w.info {
                PushInfo::Image(i) => out.p_image_info = i,
                PushInfo::Buffer(b) => out.p_buffer_info = b,
            }
        }
        // SAFETY: caller contract; every write points into `writes`, which outlives the call.
        unsafe { self.push.cmd_push_descriptor_set(cb, target.bind_point, target.layout, target.set, &sets[..writes.len()]) };
        Ok(())
    }
}

impl Drop for PushImages {
    fn drop(&mut self) {
        for s in self.samplers.drain(..) {
            // SAFETY: owned sampler; the GPU is done with it (module contract).
            unsafe { self.device.destroy_sampler(s, None) };
        }
    }
}

/// The image/sampler backend chosen once per device: heaps when enabled, else push descriptors.
pub enum ImageBackend {
    /// `VK_EXT_descriptor_heap`.
    Heap(Box<DescriptorHeaps>),
    /// `VK_KHR_push_descriptor`.
    Push(Box<PushImages>),
}

impl ImageBackend {
    /// Heaps of the given sizes when the device has them, else the push-descriptor fallback.
    pub fn new(dev: &Device, resource_bytes: u64, sampler_bytes: u64) -> Result<Self> {
        if dev.binding.heap.is_some() {
            DescriptorHeaps::new(dev, resource_bytes, sampler_bytes).map(|h| Self::Heap(Box::new(h)))
        } else {
            PushImages::new(dev).map(|p| Self::Push(Box::new(p)))
        }
    }
}
