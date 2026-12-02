//! Struct layouts of extensions newer than `ash` 0.38 (Vulkan 1.3.281), transcribed from the Khronos registry
//! (`vk.xml` / `vulkan_core.h`, provenance **[A]**): `VK_EXT_descriptor_heap`, `VK_KHR_unified_image_layouts` and
//! `VK_KHR_shader_fma`.
//! Field names mirror the specification, so they are not documented one by one.
#![allow(missing_docs)]

use ash::vk::{self, ExtendsDeviceCreateInfo, ExtendsPhysicalDeviceFeatures2, ExtendsPhysicalDeviceProperties2, TaggedStructure};
use std::ffi::{CStr, c_void};
use std::ptr;

/// Vulkan 1.4 (not in `ash` 0.38).
pub const API_VERSION_1_4: u32 = vk::make_api_version(0, 1, 4, 0);
pub const DESCRIPTOR_HEAP: &CStr = c"VK_EXT_descriptor_heap";
pub const UNIFIED_IMAGE_LAYOUTS: &CStr = c"VK_KHR_unified_image_layouts";
pub const SHADER_FMA: &CStr = c"VK_KHR_shader_fma";

/// `VkPhysicalDeviceShaderFmaFeaturesKHR`.
#[repr(C)]
pub struct ShaderFmaFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub shader_fma_float16: vk::Bool32,
    pub shader_fma_float32: vk::Bool32,
    pub shader_fma_float64: vk::Bool32,
}

/// `VkPhysicalDeviceDescriptorHeapFeaturesEXT`.
#[repr(C)]
pub struct DescriptorHeapFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub descriptor_heap: vk::Bool32,
    pub descriptor_heap_capture_replay: vk::Bool32,
}

/// `VkPhysicalDeviceDescriptorHeapPropertiesEXT`.
#[repr(C)]
pub struct DescriptorHeapProperties {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub sampler_heap_alignment: vk::DeviceSize,
    pub resource_heap_alignment: vk::DeviceSize,
    pub max_sampler_heap_size: vk::DeviceSize,
    pub max_resource_heap_size: vk::DeviceSize,
    pub min_sampler_heap_reserved_range: vk::DeviceSize,
    pub min_sampler_heap_reserved_range_with_embedded: vk::DeviceSize,
    pub min_resource_heap_reserved_range: vk::DeviceSize,
    pub sampler_descriptor_size: vk::DeviceSize,
    pub image_descriptor_size: vk::DeviceSize,
    pub buffer_descriptor_size: vk::DeviceSize,
    pub sampler_descriptor_alignment: vk::DeviceSize,
    pub image_descriptor_alignment: vk::DeviceSize,
    pub buffer_descriptor_alignment: vk::DeviceSize,
    pub max_push_data_size: vk::DeviceSize,
    pub image_capture_replay_opaque_data_size: usize,
    pub max_descriptor_heap_embedded_samplers: u32,
    pub sampler_ycbcr_conversion_count: u32,
    pub sparse_descriptor_heaps: vk::Bool32,
    pub protected_descriptor_heaps: vk::Bool32,
}

/// `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR`.
#[repr(C)]
pub struct UnifiedImageLayoutsFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub unified_image_layouts: vk::Bool32,
    pub unified_image_layouts_video: vk::Bool32,
}

// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl TaggedStructure for DescriptorHeapFeatures {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1000135009);
}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl ExtendsPhysicalDeviceFeatures2 for DescriptorHeapFeatures {}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl ExtendsDeviceCreateInfo for DescriptorHeapFeatures {}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl TaggedStructure for DescriptorHeapProperties {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1000135008);
}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl ExtendsPhysicalDeviceProperties2 for DescriptorHeapProperties {}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl TaggedStructure for UnifiedImageLayoutsFeatures {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1000527000);
}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl ExtendsPhysicalDeviceFeatures2 for UnifiedImageLayoutsFeatures {}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl ExtendsDeviceCreateInfo for UnifiedImageLayoutsFeatures {}

macro_rules! zeroed_default {
    ($($t:ty),*) => {$(
        impl Default for $t {
            fn default() -> Self {
                // SAFETY: plain integers and a null pointer; all-zero is valid.
                let mut s: Self = unsafe { std::mem::zeroed() };
                s.s_type = Self::STRUCTURE_TYPE;
                s.p_next = ptr::null_mut();
                s
            }
        }
    )*};
}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl TaggedStructure for ShaderFmaFeatures {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1000579000);
}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl ExtendsPhysicalDeviceFeatures2 for ShaderFmaFeatures {}
// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl ExtendsDeviceCreateInfo for ShaderFmaFeatures {}

zeroed_default!(DescriptorHeapFeatures, DescriptorHeapProperties, UnifiedImageLayoutsFeatures, ShaderFmaFeatures);

// ---- VK_EXT_descriptor_heap: commands, bind / push-data / mapping structs (vulkan_core.h of SDK 1.4.363, [A]) ----

/// `VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT` (`VkPipelineCreateFlagBits2`).
pub const PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT: vk::PipelineCreateFlags2KHR = vk::PipelineCreateFlags2KHR::from_raw(0x10_0000_0000);
/// `VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT`.
pub const BUFFER_USAGE_DESCRIPTOR_HEAP_BIT: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(0x1000_0000);
pub const STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO: vk::StructureType = vk::StructureType::from_raw(1000135001);
pub const STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO: vk::StructureType = vk::StructureType::from_raw(1000135002);
pub const STRUCTURE_TYPE_BIND_HEAP_INFO: vk::StructureType = vk::StructureType::from_raw(1000135003);
pub const STRUCTURE_TYPE_PUSH_DATA_INFO: vk::StructureType = vk::StructureType::from_raw(1000135004);
pub const STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING: vk::StructureType = vk::StructureType::from_raw(1000135005);
pub const STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO: vk::StructureType = vk::StructureType::from_raw(1000135006);

/// `VkDescriptorMappingSourceEXT`.
pub type DescriptorMappingSource = i32;
pub const DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET: DescriptorMappingSource = 0;
pub const DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX: DescriptorMappingSource = 1;
pub const DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX: DescriptorMappingSource = 2;
pub const DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_ARRAY: DescriptorMappingSource = 3;
pub const DESCRIPTOR_MAPPING_SOURCE_RESOURCE_HEAP_DATA: DescriptorMappingSource = 4;
pub const DESCRIPTOR_MAPPING_SOURCE_PUSH_DATA: DescriptorMappingSource = 5;
pub const DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS: DescriptorMappingSource = 6;
pub const DESCRIPTOR_MAPPING_SOURCE_INDIRECT_ADDRESS: DescriptorMappingSource = 7;

/// `VkSpirvResourceTypeFlagsEXT` (a `VkFlags`) and its bits.
pub type SpirvResourceTypeFlags = u32;
pub const SPIRV_RESOURCE_TYPE_ALL: SpirvResourceTypeFlags = 0x7FFF_FFFF;
pub const SPIRV_RESOURCE_TYPE_SAMPLER_BIT: SpirvResourceTypeFlags = 0x1;
pub const SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT: SpirvResourceTypeFlags = 0x2;
pub const SPIRV_RESOURCE_TYPE_READ_ONLY_IMAGE_BIT: SpirvResourceTypeFlags = 0x4;
pub const SPIRV_RESOURCE_TYPE_READ_WRITE_IMAGE_BIT: SpirvResourceTypeFlags = 0x8;
pub const SPIRV_RESOURCE_TYPE_COMBINED_SAMPLED_IMAGE_BIT: SpirvResourceTypeFlags = 0x10;
pub const SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT: SpirvResourceTypeFlags = 0x20;
pub const SPIRV_RESOURCE_TYPE_READ_ONLY_STORAGE_BUFFER_BIT: SpirvResourceTypeFlags = 0x40;
pub const SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT: SpirvResourceTypeFlags = 0x80;

/// `VkHostAddressRangeEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostAddressRange {
    pub address: *mut c_void,
    pub size: usize,
}

/// `VkHostAddressRangeConstEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostAddressRangeConst {
    pub address: *const c_void,
    pub size: usize,
}

/// `VkDeviceAddressRangeEXT` (= `VkDeviceAddressRangeKHR`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DeviceAddressRange {
    pub address: vk::DeviceAddress,
    pub size: vk::DeviceSize,
}

/// `VkTexelBufferDescriptorInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TexelBufferDescriptorInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub format: vk::Format,
    pub address_range: DeviceAddressRange,
}

/// `VkImageDescriptorInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageDescriptorInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub p_view: *const vk::ImageViewCreateInfo<'static>,
    pub layout: vk::ImageLayout,
}

/// `VkResourceDescriptorDataEXT` (the ARM tensor member is a pointer like the others).
#[repr(C)]
#[derive(Clone, Copy)]
pub union ResourceDescriptorData {
    pub p_image: *const ImageDescriptorInfo,
    pub p_texel_buffer: *const TexelBufferDescriptorInfo,
    pub p_address_range: *const DeviceAddressRange,
    pub p_tensor_arm: *const c_void,
}

/// `VkResourceDescriptorInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ResourceDescriptorInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub ty: vk::DescriptorType,
    pub data: ResourceDescriptorData,
}

/// `VkBindHeapInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BindHeapInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub heap_range: DeviceAddressRange,
    pub reserved_range_offset: vk::DeviceSize,
    pub reserved_range_size: vk::DeviceSize,
}

/// `VkPushDataInfoEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PushDataInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub offset: u32,
    pub data: HostAddressRangeConst,
}

/// `VkDescriptorMappingSourceConstantOffsetEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorMappingSourceConstantOffset {
    pub heap_offset: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub sampler_heap_offset: u32,
    pub sampler_heap_array_stride: u32,
}

/// `VkDescriptorMappingSourcePushIndexEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorMappingSourcePushIndex {
    pub heap_offset: u32,
    pub push_offset: u32,
    pub heap_index_stride: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub use_combined_image_sampler_index: vk::Bool32,
    pub sampler_heap_offset: u32,
    pub sampler_push_offset: u32,
    pub sampler_heap_index_stride: u32,
    pub sampler_heap_array_stride: u32,
}

/// `VkDescriptorMappingSourceIndirectIndexEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorMappingSourceIndirectIndex {
    pub heap_offset: u32,
    pub push_offset: u32,
    pub address_offset: u32,
    pub heap_index_stride: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub use_combined_image_sampler_index: vk::Bool32,
    pub sampler_heap_offset: u32,
    pub sampler_push_offset: u32,
    pub sampler_address_offset: u32,
    pub sampler_heap_index_stride: u32,
    pub sampler_heap_array_stride: u32,
}

/// `VkDescriptorMappingSourceIndirectIndexArrayEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorMappingSourceIndirectIndexArray {
    pub heap_offset: u32,
    pub push_offset: u32,
    pub address_offset: u32,
    pub heap_index_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub use_combined_image_sampler_index: vk::Bool32,
    pub sampler_heap_offset: u32,
    pub sampler_push_offset: u32,
    pub sampler_address_offset: u32,
    pub sampler_heap_index_stride: u32,
}

/// `VkDescriptorMappingSourceHeapDataEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorMappingSourceHeapData {
    pub heap_offset: u32,
    pub push_offset: u32,
}

/// `VkDescriptorMappingSourceIndirectAddressEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorMappingSourceIndirectAddress {
    pub push_offset: u32,
    pub address_offset: u32,
}

/// `VkDescriptorMappingSourceShaderRecordIndexEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorMappingSourceShaderRecordIndex {
    pub heap_offset: u32,
    pub shader_record_offset: u32,
    pub heap_index_stride: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub use_combined_image_sampler_index: vk::Bool32,
    pub sampler_heap_offset: u32,
    pub sampler_shader_record_offset: u32,
    pub sampler_heap_index_stride: u32,
    pub sampler_heap_array_stride: u32,
}

/// `VkDescriptorMappingSourceDataEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub union DescriptorMappingSourceData {
    pub constant_offset: DescriptorMappingSourceConstantOffset,
    pub push_index: DescriptorMappingSourcePushIndex,
    pub indirect_index: DescriptorMappingSourceIndirectIndex,
    pub indirect_index_array: DescriptorMappingSourceIndirectIndexArray,
    pub heap_data: DescriptorMappingSourceHeapData,
    pub push_data_offset: u32,
    pub push_address_offset: u32,
    pub indirect_address: DescriptorMappingSourceIndirectAddress,
    pub shader_record_index: DescriptorMappingSourceShaderRecordIndex,
    pub shader_record_data_offset: u32,
    pub shader_record_address_offset: u32,
}

/// `VkDescriptorSetAndBindingMappingEXT`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorSetAndBindingMapping {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub descriptor_set: u32,
    pub first_binding: u32,
    pub binding_count: u32,
    pub resource_mask: SpirvResourceTypeFlags,
    pub source: DescriptorMappingSource,
    pub source_data: DescriptorMappingSourceData,
}

impl DescriptorSetAndBindingMapping {
    /// `set`/`binding` read through the 8-byte device address at `push_offset` of push data (`PUSH_ADDRESS`).
    pub fn push_address(set: u32, binding: u32, mask: SpirvResourceTypeFlags, push_offset: u32) -> Self {
        Self {
            s_type: STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING,
            p_next: ptr::null(),
            descriptor_set: set,
            first_binding: binding,
            binding_count: 1,
            resource_mask: mask,
            source: DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS,
            source_data: DescriptorMappingSourceData { push_address_offset: push_offset },
        }
    }
}

/// `VkShaderDescriptorSetAndBindingMappingInfoEXT`; extends `VkPipelineShaderStageCreateInfo`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShaderDescriptorSetAndBindingMappingInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub mapping_count: u32,
    pub p_mappings: *const DescriptorSetAndBindingMapping,
}

// SAFETY: `#[repr(C)]` with `s_type`, `p_next` first and the registry structure type; extends what the registry lists.
unsafe impl TaggedStructure for ShaderDescriptorSetAndBindingMappingInfo {
    const STRUCTURE_TYPE: vk::StructureType = STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO;
}
// SAFETY: as above.
unsafe impl vk::ExtendsPipelineShaderStageCreateInfo for ShaderDescriptorSetAndBindingMappingInfo {}

// C layout of the header structs on 64-bit targets, derived from `vulkan_core.h` by the C struct rules.
#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<HostAddressRangeConst>() == 16);
    assert!(size_of::<BindHeapInfo>() == 48 && offset_of!(BindHeapInfo, heap_range) == 16);
    assert!(size_of::<PushDataInfo>() == 40 && offset_of!(PushDataInfo, data) == 24);
    assert!(size_of::<ResourceDescriptorInfo>() == 32 && offset_of!(ResourceDescriptorInfo, data) == 24);
    assert!(size_of::<ImageDescriptorInfo>() == 32 && offset_of!(ImageDescriptorInfo, layout) == 24);
    assert!(size_of::<HostAddressRange>() == 16 && size_of::<DeviceAddressRange>() == 16);
    assert!(size_of::<DescriptorMappingSourceIndirectIndex>() == 56);
    assert!(size_of::<DescriptorMappingSourceData>() == 56);
    assert!(size_of::<DescriptorSetAndBindingMapping>() == 96 && offset_of!(DescriptorSetAndBindingMapping, source_data) == 40);
    assert!(size_of::<ShaderDescriptorSetAndBindingMappingInfo>() == 32);
};

type PfnBindHeap = unsafe extern "system" fn(vk::CommandBuffer, *const BindHeapInfo);
type PfnPushData = unsafe extern "system" fn(vk::CommandBuffer, *const PushDataInfo);
type PfnWriteResources = unsafe extern "system" fn(vk::Device, u32, *const ResourceDescriptorInfo, *const HostAddressRange) -> vk::Result;
type PfnWriteSamplers = unsafe extern "system" fn(vk::Device, u32, *const vk::SamplerCreateInfo<'static>, *const HostAddressRange) -> vk::Result;

/// `VK_EXT_descriptor_heap` device commands (`ash` 0.38 has none), loaded with `vkGetDeviceProcAddr`.
#[derive(Clone, Copy)]
pub struct DescriptorHeapFns {
    /// `vkCmdBindResourceHeapEXT`.
    pub cmd_bind_resource_heap: PfnBindHeap,
    /// `vkCmdBindSamplerHeapEXT`.
    pub cmd_bind_sampler_heap: PfnBindHeap,
    /// `vkCmdPushDataEXT`.
    pub cmd_push_data: PfnPushData,
    /// `vkWriteResourceDescriptorsEXT`.
    pub write_resource_descriptors: PfnWriteResources,
    /// `vkWriteSamplerDescriptorsEXT`.
    pub write_sampler_descriptors: PfnWriteSamplers,
}

impl DescriptorHeapFns {
    /// Loads the commands; `None` when any is missing (the extension is not enabled on `device`).
    ///
    /// # Safety
    /// `device` must have been created from `instance`.
    pub unsafe fn load(instance: &ash::Instance, device: &ash::Device) -> Option<Self> {
        type Void = unsafe extern "system" fn();
        // SAFETY: valid device (caller contract) and NUL-terminated names.
        let get = |name: &CStr| unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) };
        // SAFETY: each pointer was returned for the named command, whose C signature the target type transcribes.
        unsafe {
            Some(Self {
                cmd_bind_resource_heap: std::mem::transmute::<Void, PfnBindHeap>(get(c"vkCmdBindResourceHeapEXT")?),
                cmd_bind_sampler_heap: std::mem::transmute::<Void, PfnBindHeap>(get(c"vkCmdBindSamplerHeapEXT")?),
                cmd_push_data: std::mem::transmute::<Void, PfnPushData>(get(c"vkCmdPushDataEXT")?),
                write_resource_descriptors: std::mem::transmute::<Void, PfnWriteResources>(get(c"vkWriteResourceDescriptorsEXT")?),
                write_sampler_descriptors: std::mem::transmute::<Void, PfnWriteSamplers>(get(c"vkWriteSamplerDescriptorsEXT")?),
            })
        }
    }
}
