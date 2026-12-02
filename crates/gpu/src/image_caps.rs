//! Image and queue capability probes (spec 12 §11; the module was `slice4` before Slice 4.5): queue families, BC /
//! depth / sparse-image support of the texture formats, copy alignment, and image memory requirements. Every value comes from a Vulkan query on the device in hand (Gate 2
//! policy): no vendor or device name is consulted.
//!
//! [`probe`] works on any physical device, so `vkprobe` prints the same numbers [`crate::Device`] acts on.

use ash::vk;

/// Formats probed, in [`ImageCaps::formats`] order.
pub const FORMATS: [vk::Format; 6] = [
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::BC1_RGBA_UNORM_BLOCK,
    vk::Format::BC3_UNORM_BLOCK,
    vk::Format::BC5_UNORM_BLOCK,
    vk::Format::BC7_UNORM_BLOCK,
    vk::Format::D32_SFLOAT,
];

/// Flags of the main family: the single work queue does graphics, compute and sparse binds (spec 06 §6).
pub const MAIN_FAMILY: vk::QueueFlags =
    vk::QueueFlags::from_raw(vk::QueueFlags::GRAPHICS.as_raw() | vk::QueueFlags::COMPUTE.as_raw() | vk::QueueFlags::SPARSE_BINDING.as_raw());

/// Usage of a streamed texture: copied into, then sampled (spec 12 §7, §8).
pub const TEXTURE_USAGE: vk::ImageUsageFlags =
    vk::ImageUsageFlags::from_raw(vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw());

/// Sparse-resident 2D image create flags.
const SPARSE: vk::ImageCreateFlags =
    vk::ImageCreateFlags::from_raw(vk::ImageCreateFlags::SPARSE_BINDING.as_raw() | vk::ImageCreateFlags::SPARSE_RESIDENCY.as_raw());

/// Index of the first family with [`MAIN_FAMILY`]: the one predicate both `Device` and `vkprobe` use.
pub fn main_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    families.iter().position(|q| q.queue_flags.contains(MAIN_FAMILY)).map(|i| i as u32)
}

/// Queues `Device` requests on the main family: 0 = work, 1 = binds (when ≥ 2), 2 = async stream (when ≥ 3, spec 12 §7).
pub fn main_queue_count(queue_count: u32) -> u32 {
    queue_count.clamp(1, 3)
}

/// One queue family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueRole {
    /// Queue family index.
    pub family: u32,
    /// `queueCount`.
    pub count: u32,
    /// `queueFlags`.
    pub flags: vk::QueueFlags,
    /// `minImageTransferGranularity`.
    pub min_image_transfer_granularity: vk::Extent3D,
}

/// Optimal-tiling support of one format for 2D texture use.
#[derive(Clone, Copy, Debug)]
pub struct FormatCaps {
    /// The format.
    pub format: vk::Format,
    /// `optimalTilingFeatures`.
    pub optimal: vk::FormatFeatureFlags,
    /// `(maxExtent.width, maxMipLevels, maxArrayLayers)` of a 2D optimal image with [`TEXTURE_USAGE`]; `None` when refused.
    pub texture: Option<(u32, u32, u32)>,
    /// The same image is accepted with `SPARSE_BINDING | SPARSE_RESIDENCY`, with these single-sample sparse properties
    /// (granularity, `SINGLE_MIPTAIL` / `ALIGNED_MIP_SIZE` / `NONSTANDARD_BLOCK_SIZE` flags, aspect).
    pub sparse: Option<vk::SparseImageFormatProperties>,
    /// The format can be a 2D optimal depth attachment (feature bit and image query with that usage).
    pub depth_attachment: bool,
}

/// Image, format and queue-family capabilities of a physical device.
#[derive(Clone, Copy, Debug)]
pub struct ImageCaps {
    /// The main family ([`main_family`]).
    pub main: QueueRole,
    /// First transfer-only family (no graphics or compute), when one exists (`Device::dedicated_transfer` opens queue 0).
    pub transfer: Option<QueueRole>,
    /// First compute family without graphics, when one exists (`Device::dedicated_compute` opens queue 0).
    pub compute: Option<QueueRole>,
    /// `textureCompressionBC`.
    pub texture_compression_bc: bool,
    /// `shaderInt64` (the detile shader's 64-bit device addresses, spec 12 §5).
    pub shader_int64: bool,
    /// `sparseResidencyImage2D`.
    pub sparse_residency_image2d: bool,
    /// `imageCubeArray` (`CUBE_ARRAY` views); [`crate::Device`] enables it when supported.
    pub image_cube_array: bool,
    /// `shaderStorageImageMultisample` (multisampled storage images); [`crate::Device`] enables it when supported.
    pub shader_storage_image_multisample: bool,
    /// `residencyStandard2DBlockShape`.
    pub sparse_standard_2d_block_shape: bool,
    /// `residencyAlignedMipSize`.
    pub sparse_aligned_mip_size: bool,
    /// `optimalBufferCopyOffsetAlignment`.
    pub optimal_buffer_copy_offset_alignment: u64,
    /// `optimalBufferCopyRowPitchAlignment`.
    pub optimal_buffer_copy_row_pitch_alignment: u64,
    /// [`FORMATS`], in order.
    pub formats: [FormatCaps; 6],
}

/// Reads the image capabilities of `pd`; `None` when it has no [`MAIN_FAMILY`] family.
pub fn probe(inst: &ash::Instance, pd: vk::PhysicalDevice) -> Option<ImageCaps> {
    // SAFETY: `pd` came from `inst`.
    let f = unsafe { inst.get_physical_device_features(pd) };
    // SAFETY: as above.
    let props = unsafe { inst.get_physical_device_properties(pd) };
    let (limits, sparse) = (props.limits, props.sparse_properties);
    // SAFETY: as above.
    let families = unsafe { inst.get_physical_device_queue_family_properties(pd) };
    let role = |i: usize| QueueRole {
        family: i as u32,
        count: families[i].queue_count,
        flags: families[i].queue_flags,
        min_image_transfer_granularity: families[i].min_image_transfer_granularity,
    };
    let find = |want: vk::QueueFlags, avoid: vk::QueueFlags| (0..families.len()).find(|&i| families[i].queue_flags.contains(want) && !families[i].queue_flags.intersects(avoid)).map(role);
    let sparse_feature = f.sparse_residency_image2_d != 0;
    Some(ImageCaps {
        main: role(main_family(&families)? as usize),
        transfer: find(vk::QueueFlags::TRANSFER, vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
        compute: find(vk::QueueFlags::COMPUTE, vk::QueueFlags::GRAPHICS),
        texture_compression_bc: f.texture_compression_bc != 0,
        shader_int64: f.shader_int64 != 0,
        sparse_residency_image2d: sparse_feature,
        image_cube_array: f.image_cube_array != 0,
        shader_storage_image_multisample: f.shader_storage_image_multisample != 0,
        sparse_standard_2d_block_shape: sparse.residency_standard2_d_block_shape != 0,
        sparse_aligned_mip_size: sparse.residency_aligned_mip_size != 0,
        optimal_buffer_copy_offset_alignment: limits.optimal_buffer_copy_offset_alignment,
        optimal_buffer_copy_row_pitch_alignment: limits.optimal_buffer_copy_row_pitch_alignment,
        formats: FORMATS.map(|fmt| format_caps(inst, pd, fmt, sparse_feature)),
    })
}

/// Texture, sparse and depth-attachment support of one format.
fn format_caps(inst: &ash::Instance, pd: vk::PhysicalDevice, format: vk::Format, sparse_feature: bool) -> FormatCaps {
    let mut fp = vk::FormatProperties2::default();
    // SAFETY: `pd` came from `inst`; `fp` outlives the call.
    unsafe { inst.get_physical_device_format_properties2(pd, format, &mut fp) };
    let optimal = fp.format_properties.optimal_tiling_features;
    let query = |usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags| -> Option<vk::ImageFormatProperties> {
        let info = vk::PhysicalDeviceImageFormatInfo2::default().format(format).ty(vk::ImageType::TYPE_2D).tiling(vk::ImageTiling::OPTIMAL).usage(usage).flags(flags);
        let mut out = vk::ImageFormatProperties2::default();
        // SAFETY: as above; `info` and `out` outlive the call.
        unsafe { inst.get_physical_device_image_format_properties2(pd, &info, &mut out) }.ok().map(|()| out.image_format_properties)
    };
    let sparse = (sparse_feature && query(TEXTURE_USAGE, SPARSE).is_some()).then(|| {
        let info = vk::PhysicalDeviceSparseImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(TEXTURE_USAGE)
            .tiling(vk::ImageTiling::OPTIMAL);
        // SAFETY: as above.
        let n = unsafe { inst.get_physical_device_sparse_image_format_properties2_len(pd, &info) };
        let mut out = vec![vk::SparseImageFormatProperties2::default(); n];
        // SAFETY: as above; the slice is sized by the length query just before.
        unsafe { inst.get_physical_device_sparse_image_format_properties2(pd, &info, &mut out) };
        out.first().map(|p| p.properties)
    });
    let depth_attachment = optimal.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        && query(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::ImageCreateFlags::empty()).is_some();
    FormatCaps {
        format,
        optimal,
        texture: query(TEXTURE_USAGE, vk::ImageCreateFlags::empty()).map(|p| (p.max_extent.width, p.max_mip_levels, p.max_array_layers)),
        sparse: sparse.flatten(),
        depth_attachment,
    }
}

/// Memory requirements of a 2D [`TEXTURE_USAGE`] image, from its create info alone (core 1.3).
#[derive(Clone, Copy, Debug)]
pub struct ImageMemory {
    /// `memoryTypeBits`.
    pub type_bits: u32,
    /// `size`.
    pub size: u64,
    /// `alignment` (the sparse block size for a sparse image).
    pub alignment: u64,
    /// Sparse requirements of the first aspect (mip-tail first LOD / size / offset / stride); `None` when not sparse.
    pub sparse: Option<vk::SparseImageMemoryRequirements>,
}

/// Queries [`ImageMemory`] of a `width`×`height`×`layers` image with `mips` levels; sparse-resident when `sparse`, which
/// needs `sparseResidencyImage2D` enabled on `dev` and the format's [`FormatCaps::sparse`]. The sparse part comes from
/// a transient, never-bound image (`vkGetImageSparseMemoryRequirements2`): `vkGetDeviceImageSparseMemoryRequirements`
/// crashed the RDNA2 iGPU driver 25.10.30.02 [M], so it is not used on any device.
pub fn image_memory(dev: &ash::Device, format: vk::Format, (width, height): (u32, u32), mips: u32, layers: u32, sparse: bool) -> crate::Result<ImageMemory> {
    let info = vk::ImageCreateInfo::default()
        .flags(if sparse { SPARSE } else { vk::ImageCreateFlags::empty() })
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width, height, depth: 1 })
        .mip_levels(mips)
        .array_layers(layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(TEXTURE_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let req = vk::DeviceImageMemoryRequirements::default().create_info(&info);
    let mut out = vk::MemoryRequirements2::default();
    // SAFETY: `dev` is a Vulkan 1.3 device; `info`, `req` and `out` outlive the call.
    unsafe { dev.get_device_image_memory_requirements(&req, &mut out) };
    let m = out.memory_requirements;
    let mut tail = None;
    if sparse {
        // SAFETY: valid create info (the caller checked sparse support); destroyed right after the query, never bound.
        let image = unsafe { dev.create_image(&info, None)? };
        let q = vk::ImageSparseMemoryRequirementsInfo2::default().image(image);
        // SAFETY: live image; `q` outlives the calls.
        let n = unsafe { dev.get_image_sparse_memory_requirements2_len(&q) };
        let mut s = vec![vk::SparseImageMemoryRequirements2::default(); n];
        // SAFETY: as above; the slice is sized by the length query just before.
        unsafe { dev.get_image_sparse_memory_requirements2(&q, &mut s) };
        // SAFETY: unused image.
        unsafe { dev.destroy_image(image, None) };
        tail = s.first().map(|r| r.memory_requirements);
    }
    Ok(ImageMemory { type_bits: m.memory_type_bits, size: m.size, alignment: m.alignment, sparse: tail })
}
