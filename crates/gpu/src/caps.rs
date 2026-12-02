//! Memory capability selection. Every choice below comes from a Vulkan query on the device in hand: no vendor,
//! device name, index or driver version is consulted (Gate 2 policy).
//!
//! | Decision | Query | Rule |
//! |---|---|---|
//! | UMA | device type, memory types | integrated GPU, or every DEVICE_LOCAL type is also HOST_VISIBLE |
//! | Window type / coherency | `memoryTypeBits` of a sparse BDA buffer | `direct` when it accepts DEVICE_LOCAL\|HOST_VISIBLE, or (UMA) any HOST_VISIBLE type |
//! | Write ring | DEVICE_LOCAL\|HOST_VISIBLE heap vs largest DEVICE_LOCAL heap, `VK_EXT_memory_budget` | none when `direct` or UMA; full BAR: clamp(pow2 ≤ budget/16, 256 MiB, 1 GiB); small BAR: pow2 ≤ BAR/2; no BAR: system memory |
//! | Slab size | budget of the window type's heap | clamp(pow2 ≤ budget/16, 256 MiB, 1 GiB) |

use ash::vk;

const MIB: u64 = 1 << 20;
/// Smallest slab or full-BAR ring.
pub const SLAB_MIN: u64 = 256 * MIB;
/// Largest slab or ring.
pub const SLAB_MAX: u64 = 1024 * MIB;
/// Smallest ring the allocator accepts (one 64 KiB page).
const RING_MIN: u64 = 64 * 1024;

type Flags = vk::MemoryPropertyFlags;

/// Where the write ring lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingKind {
    /// Device-local, host-visible, and the BAR covers (≥ 90% of) the largest device-local heap.
    FullBar,
    /// Device-local, host-visible, through a small BAR window.
    SmallBar,
    /// No device-local host-visible type: host-visible system memory.
    System,
}

/// Memory type and size of the write ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingPlan {
    /// Memory type index.
    pub memory_type: u32,
    /// Ring size in bytes (a power of two).
    pub bytes: u64,
    /// Where it lives.
    pub kind: RingKind,
}

/// Memory capabilities of the chosen device.
#[derive(Clone, Copy, Debug)]
pub struct MemCaps {
    /// Unified memory architecture.
    pub uma: bool,
    /// The sparse window can be CPU-written directly: publish is a no-op and there is no write ring.
    pub direct: bool,
    /// Memory type of the window's page-pool slabs (accepted by a sparse BDA buffer).
    pub window_type: u32,
    /// Size of each page-pool slab.
    pub slab_bytes: u64,
    /// The write ring; `None` when `direct` (which includes every UMA device seen so far) or on UMA.
    pub ring: Option<RingPlan>,
    /// Sparse aliasing (two buffer pages on one memory page) is supported.
    pub sparse_aliased: bool,
    /// Reads of unbound sparse pages are guaranteed to return zero (`residencyNonResidentStrict`).
    pub non_resident_zero: bool,
    /// `sparseAddressSpaceSize`: upper bound on the window.
    pub sparse_address_space: u64,
    /// `minImportedHostPointerAlignment` when `VK_EXT_external_memory_host` is enabled.
    pub import_alignment: Option<u64>,
    /// `nonCoherentAtomSize`.
    pub non_coherent_atom: u64,
}

/// Largest power of two not above `x` (1 for 0).
fn prev_pow2(x: u64) -> u64 {
    1 << (63 - x.max(1).leading_zeros())
}

/// First type in `bits` having all of `want` and none of `avoid`, trying each preference in order.
pub fn pick(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, prefs: &[(Flags, Flags)]) -> Option<u32> {
    prefs.iter().find_map(|(want, avoid)| {
        mem.memory_types_as_slice()
            .iter()
            .enumerate()
            .find(|(i, t)| bits & (1 << i) != 0 && t.property_flags.contains(*want) && !t.property_flags.intersects(*avoid))
            .map(|(i, _)| i as u32)
    })
}

/// Inputs gathered by [`crate::Device`] for [`MemCaps::select`].
pub(crate) struct Facts<'a> {
    pub props: &'a vk::PhysicalDeviceProperties,
    pub mem: &'a vk::PhysicalDeviceMemoryProperties,
    /// Per-heap budget, or heap sizes without `VK_EXT_memory_budget`.
    pub budgets: &'a [u64],
    /// `memoryTypeBits` of a sparse BDA buffer.
    pub sparse_bits: u32,
    pub sparse_aliased: bool,
    pub import_alignment: Option<u64>,
}

impl MemCaps {
    /// Applies the selection rules in the module table. `None` when the sparse window has no usable type.
    pub(crate) fn select(f: &Facts<'_>) -> Option<Self> {
        let (dl, hv, hc) = (Flags::DEVICE_LOCAL, Flags::HOST_VISIBLE, Flags::HOST_COHERENT);
        let types = f.mem.memory_types_as_slice();
        let heaps = f.mem.memory_heaps_as_slice();
        let uma = f.props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
            || types.iter().filter(|t| t.property_flags.contains(dl)).all(|t| t.property_flags.contains(hv));

        let direct_type = pick(f.mem, f.sparse_bits, &[(dl | hv | hc, Flags::empty()), (dl | hv, Flags::empty())])
            .or_else(|| if uma { pick(f.mem, f.sparse_bits, &[(hv | hc, Flags::empty()), (hv, Flags::empty())]) } else { None });
        let direct = direct_type.is_some();
        let window_type = match direct_type {
            Some(t) => t,
            None => pick(f.mem, f.sparse_bits, &[(dl, hv), (dl, Flags::empty())])?,
        };
        let budget_of = |ty: u32| -> u64 {
            let heap = types.get(ty as usize).map_or(0, |t| t.heap_index as usize);
            f.budgets.get(heap).copied().unwrap_or(0)
        };
        let slab_bytes = prev_pow2(budget_of(window_type) / 16).clamp(SLAB_MIN, SLAB_MAX);

        let ring = if direct || uma {
            None
        } else {
            let largest_dl = heaps.iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0);
            match pick(f.mem, u32::MAX, &[(dl | hv | hc, Flags::empty()), (dl | hv, Flags::empty())]) {
                Some(t) => {
                    let heap = heaps.get(types[t as usize].heap_index as usize).map_or(0, |h| h.size);
                    if heap * 10 >= largest_dl * 9 {
                        Some(RingPlan { memory_type: t, bytes: prev_pow2(budget_of(t) / 16).clamp(SLAB_MIN, SLAB_MAX), kind: RingKind::FullBar })
                    } else {
                        Some(RingPlan { memory_type: t, bytes: prev_pow2(heap / 2).clamp(RING_MIN, SLAB_MAX), kind: RingKind::SmallBar })
                    }
                }
                None => pick(f.mem, u32::MAX, &[(hv | hc, dl | Flags::HOST_CACHED), (hv | hc, dl)])
                    .map(|t| RingPlan { memory_type: t, bytes: SLAB_MIN, kind: RingKind::System }),
            }
        };
        Some(Self {
            uma,
            direct,
            window_type,
            slab_bytes,
            ring,
            sparse_aliased: f.sparse_aliased,
            non_resident_zero: f.props.sparse_properties.residency_non_resident_strict != 0,
            sparse_address_space: f.props.limits.sparse_address_space_size,
            import_alignment: f.import_alignment,
            non_coherent_atom: f.props.limits.non_coherent_atom_size,
        })
    }
}

/// Descriptor-heap limits (`VK_EXT_descriptor_heap`); present only when the extension and feature are enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapCaps {
    /// Buffer descriptor size in bytes.
    pub buffer_size: u64,
    /// Image descriptor size in bytes.
    pub image_size: u64,
    /// Sampler descriptor size in bytes.
    pub sampler_size: u64,
    /// Buffer descriptor alignment.
    pub buffer_align: u64,
    /// Image descriptor alignment.
    pub image_align: u64,
    /// Sampler descriptor alignment.
    pub sampler_align: u64,
    /// Alignment of the resource heap's base address.
    pub resource_heap_align: u64,
    /// Alignment of the sampler heap's base address.
    pub sampler_heap_align: u64,
    /// Bytes at the start of the resource heap reserved by the driver.
    pub min_resource_reserved: u64,
    /// Same for the sampler heap without embedded samplers.
    pub min_sampler_reserved: u64,
    /// Same for the sampler heap when embedded samplers are used.
    pub min_sampler_reserved_embedded: u64,
    /// Largest resource heap.
    pub max_resource_heap: u64,
    /// Largest sampler heap.
    pub max_sampler_heap: u64,
    /// `maxPushDataSize`.
    pub max_push_data: u64,
    /// `maxDescriptorHeapEmbeddedSamplers`.
    pub max_embedded_samplers: u32,
}

/// Push-data bytes the heap path uses per constant base: 8 B address + 4 B block index (spec 08 section 4).
pub const HEAP_PUSH_BYTES: u64 = 12;

/// How a 16-byte-aligned guest constant-buffer base reaches the shader. Order locked by the Stage 2B `cbv-bench`
/// measurements (spec 08 section 4); a push-descriptor SSBO path was measured and is never selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstantPath {
    /// Descriptor heap, UBO mapped to `PUSH_ADDRESS`: one `vkCmdPushDataEXT` per base carrying the address rounded down to
    /// `min_ubo_align` (VUID-vkCmdDraw-None-11441) and the 16-byte block index of the remainder.
    HeapPushAddress,
    /// Push-descriptor UBO at the exact base; chosen only when `min_ubo_align` ≤ 16, so no rebase push is needed.
    PushUbo,
    /// Raw buffer device address in push constants (always available: the device requires BDA).
    Bda,
}

/// Binding capabilities of the chosen device (Slice 2).
#[derive(Clone, Copy, Debug)]
pub struct BindingCaps {
    /// Descriptor heap limits; `None` when the extension, its feature or Vulkan 1.4 is missing.
    pub heap: Option<HeapCaps>,
    /// `maxPushDescriptors` when `VK_KHR_push_descriptor` is enabled.
    pub max_push_descriptors: Option<u32>,
    /// `unifiedImageLayouts` enabled: any layout may be used for any access, so a layout tracker is not needed.
    pub unified_layouts: bool,
    /// `minUniformBufferOffsetAlignment`.
    pub min_ubo_align: u64,
    /// `minStorageBufferOffsetAlignment`.
    pub min_ssbo_align: u64,
    /// `maxPushConstantsSize`.
    pub max_push_constants: u32,
    /// `maxUniformBufferRange`: largest range of a UBO descriptor (`PushUbo`, VUID-VkWriteDescriptorSet-descriptorType-00332).
    pub max_ubo_range: u32,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period: f32,
    /// Valid timestamp bits of the chosen queue family (0 = no timestamps).
    pub timestamp_bits: u32,
    /// Constant path chosen once here (order locked in spec 08 section 4).
    pub path: ConstantPath,
    /// Descriptor indexing features (enabled when supported) and update-after-bind limits (Slice 5).
    pub indexing: IndexingCaps,
}

/// Descriptor indexing (Vulkan 1.2 core, Slice 5): the features are the ones `Device::new` enabled, the limits are
/// `VkPhysicalDeviceVulkan12Properties`. The descriptor-heap path (`BindingCaps::heap`) has no such arrays to size: it
/// indexes the heap directly, so these matter for the push-descriptor / descriptor-set fallback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexingCaps {
    /// `descriptorIndexing` as reported by the driver (the umbrella flag; not itself enabled, the members below are).
    pub descriptor_indexing: bool,
    /// `shaderSampledImageArrayNonUniformIndexing` (enabled when supported).
    pub sampled_image_nonuniform: bool,
    /// `shaderStorageImageArrayNonUniformIndexing` (enabled when supported).
    pub storage_image_nonuniform: bool,
    /// `descriptorBindingPartiallyBound` (enabled when supported).
    pub partially_bound: bool,
    /// `runtimeDescriptorArray` (enabled when supported): `OpTypeRuntimeArray` of descriptors.
    pub runtime_array: bool,
    /// `descriptorBindingVariableDescriptorCount` (enabled when supported).
    pub variable_count: bool,
    /// `descriptorBindingSampledImageUpdateAfterBind` (enabled when supported).
    pub sampled_image_update_after_bind: bool,
    /// `maxPerStageDescriptorUpdateAfterBindSampledImages`.
    pub max_per_stage_update_after_bind_sampled_images: u32,
    /// `maxDescriptorSetUpdateAfterBindSampledImages`.
    pub max_set_update_after_bind_sampled_images: u32,
    /// `maxPerStageUpdateAfterBindResources`.
    pub max_per_stage_update_after_bind_resources: u32,
}

/// Subgroup and fp32 float-control capabilities (Slice 3): Vulkan 1.3 core properties plus two probed extensions,
/// `VK_KHR_shader_subgroup_uniform_control_flow` and `VK_KHR_shader_fma`.
#[derive(Clone, Copy, Debug)]
pub struct ShaderCaps {
    /// `subgroupSize` of the default (driver-chosen) subgroup.
    pub subgroup_size: u32,
    /// `minSubgroupSize`.
    pub min_subgroup_size: u32,
    /// `maxSubgroupSize`.
    pub max_subgroup_size: u32,
    /// `requiredSubgroupSizeStages`: stages that accept a required subgroup size.
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
    /// `maxComputeWorkgroupSubgroups`.
    pub max_compute_workgroup_subgroups: u32,
    /// `subgroupSupportedStages`.
    pub subgroup_stages: vk::ShaderStageFlags,
    /// `subgroupSupportedOperations`.
    pub subgroup_ops: vk::SubgroupFeatureFlags,
    /// `subgroupSizeControl` (enabled when supported).
    pub subgroup_size_control: bool,
    /// `computeFullSubgroups` (enabled when supported).
    pub compute_full_subgroups: bool,
    /// `shaderSubgroupExtendedTypes` (enabled when supported).
    pub subgroup_extended_types: bool,
    /// `subgroupBroadcastDynamicId` (enabled when supported): `OpGroupNonUniformBroadcast` with a non-constant lane id.
    pub subgroup_broadcast_dynamic_id: bool,
    /// `shaderSubgroupUniformControlFlow` (enabled when supported): `SubgroupUniformControlFlowKHR` execution mode.
    pub subgroup_uniform_control_flow: bool,
    /// `shaderFmaFloat32` of `VK_KHR_shader_fma` (enabled when supported): `OpFmaKHR` on f32.
    pub shader_fma_f32: bool,
    /// `denormBehaviorIndependence`.
    pub denorm_independence: vk::ShaderFloatControlsIndependence,
    /// `roundingModeIndependence`.
    pub rounding_independence: vk::ShaderFloatControlsIndependence,
    /// `shaderSignedZeroInfNanPreserveFloat32`.
    pub signed_zero_inf_nan_preserve_f32: bool,
    /// `shaderDenormPreserveFloat32`.
    pub denorm_preserve_f32: bool,
    /// `shaderDenormFlushToZeroFloat32`.
    pub denorm_flush_f32: bool,
    /// `shaderRoundingModeRTEFloat32`.
    pub rte_f32: bool,
    /// `shaderRoundingModeRTZFloat32`.
    pub rtz_f32: bool,
    /// `subgroupQuadOperationsInAllStages`: quad operations in every `subgroup_stages` stage, not only fragment and compute.
    pub subgroup_quad_all_stages: bool,
    /// `shaderFloat16` (enabled when supported): `Float16` capability, half-precision ALU in shaders (Slice 5).
    pub shader_float16: bool,
    /// `shaderInt16` (enabled when supported): `Int16` capability (Slice 5).
    pub shader_int16: bool,
    /// `shaderDemoteToHelperInvocation` (enabled when supported): `OpDemoteToHelperInvocation` (Slice 5).
    pub demote_to_helper: bool,
    /// `shaderSignedZeroInfNanPreserveFloat16` (Slice 5, spec 15 §7).
    pub signed_zero_inf_nan_preserve_f16: bool,
    /// `shaderDenormPreserveFloat16` (Slice 5, spec 15 §7); whether it may differ from the fp32 mode is
    /// `denorm_independence`.
    pub denorm_preserve_f16: bool,
}

impl ShaderCaps {
    /// A graphics `stage` (or compute) accepts `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` with `size`:
    /// `subgroupSizeControl` is enabled and `requiredSubgroupSizeStages` lists the stage. The AMD RDNA2 iGPU lists
    /// `COMPUTE` only, so a vertex or fragment stage never carries a required size there.
    pub fn stage_required_size(&self, stage: vk::ShaderStageFlags, size: u32) -> bool {
        self.subgroup_size_control
            && self.required_subgroup_size_stages.contains(stage)
            && (self.min_subgroup_size..=self.max_subgroup_size).contains(&size)
            && size.is_power_of_two()
    }

    /// A compute pipeline can pin the subgroup size to `size` (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`).
    /// When this is false for 64, wave64 workgroups need 2x32 paired emulation. Requires `computeFullSubgroups` too: a
    /// pinned size is only usable with `VUID-VkPipelineShaderStageCreateInfo-flags-02785` satisfied.
    pub fn compute_required_size(&self, size: u32) -> bool {
        self.subgroup_size_control
            && self.compute_full_subgroups
            && self.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)
            && (self.min_subgroup_size..=self.max_subgroup_size).contains(&size)
            && size.is_power_of_two()
    }
}

/// Graphics-stage features and limits (Slice 5, spec 15 §3 and §7). Each `bool` feature is enabled by `Device::new` when
/// the device reports it, so `true` means usable. The lifter's `TargetCaps` is filled from these; a missing one becomes
/// `MissingCap`, never a silent fallback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphicsCaps {
    /// `shaderClipDistance`.
    pub clip_distance: bool,
    /// `shaderCullDistance`.
    pub cull_distance: bool,
    /// `sampleRateShading`: `Sample` interpolation and `SampleId`.
    pub sample_rate_shading: bool,
    /// `independentBlend`: distinct per-target blend states across MRT color attachments.
    pub independent_blend: bool,
    /// `geometryShader`: enables the SPIR-V `Geometry` capability (fragment `PrimitiveId`).
    pub geometry_shader: bool,
    /// `shaderSampledImageArrayDynamicIndexing`.
    pub sampled_image_dynamic_indexing: bool,
    /// `shaderStorageImageArrayDynamicIndexing`.
    pub storage_image_dynamic_indexing: bool,
    /// `imageCubeArray`: `CUBE_ARRAY` views and the `SampledCubeArray` capability.
    pub image_cube_array: bool,
    /// `VK_EXT_shader_stencil_export` enabled: `FragStencilRefEXT`.
    pub stencil_export: bool,
    /// `maxTessellationControlPerPatchOutputComponents`.
    pub max_patch_components: u32,
    /// `maxClipDistances`.
    pub max_clip_distances: u32,
    /// `maxCullDistances`.
    pub max_cull_distances: u32,
    /// `maxCombinedClipAndCullDistances`.
    pub max_combined_clip_cull_distances: u32,
}

impl GraphicsCaps {
    /// Bindless non-uniform image indexing (spec 15 §3 `nonuniform_indexing`): both `*ArrayDynamicIndexing` features here
    /// and both `*ArrayNonUniformIndexing` features of `indexing`.
    pub fn nonuniform_indexing(&self, indexing: &IndexingCaps) -> bool {
        self.sampled_image_dynamic_indexing && self.storage_image_dynamic_indexing && indexing.sampled_image_nonuniform && indexing.storage_image_nonuniform
    }
}

/// The physical device's identity as `VkPhysicalDeviceProperties` reports it. Names and validates the L2 pipeline cache
/// file (spec 15 §6); the driver checks the same fields in its own `VkPipelineCacheHeaderVersionOne`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DeviceIdentity {
    /// `vendorID`.
    pub vendor_id: u32,
    /// `deviceID`.
    pub device_id: u32,
    /// `driverVersion`.
    pub driver_version: u32,
    /// `pipelineCacheUUID`.
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
}

impl DeviceIdentity {
    /// From the core properties.
    pub fn from_props(props: &vk::PhysicalDeviceProperties) -> Self {
        Self { vendor_id: props.vendor_id, device_id: props.device_id, driver_version: props.driver_version, pipeline_cache_uuid: props.pipeline_cache_uuid }
    }
}

/// Inputs gathered by [`crate::Device`] for [`BindingCaps::select`].
pub(crate) struct BindFacts<'a> {
    pub limits: &'a vk::PhysicalDeviceLimits,
    pub heap: Option<HeapCaps>,
    pub max_push_descriptors: Option<u32>,
    pub unified_layouts: bool,
    pub timestamp_bits: u32,
    pub indexing: IndexingCaps,
}

impl BindingCaps {
    /// Locked order (spec 08 section 4): heap `PUSH_ADDRESS` UBO when push data has room for one bank (`HEAP_PUSH_STRIDE`
    /// above the image/sampler region, `crate::constants::CONSTANT_PUSH_OFFSET`); else a
    /// push-descriptor UBO when no rebase is needed (`min_ubo_align` ≤ 16); else raw BDA. A rebased push-descriptor UBO needs
    /// a second push per draw: +12% GPU time over BDA on the RTX 5070, 1.8x BDA's CPU cost on the iGPU.
    pub(crate) fn select(f: &BindFacts<'_>) -> Self {
        let path = if f.heap.is_some_and(|h| h.max_push_data >= u64::from(crate::constants::CONSTANT_PUSH_OFFSET + crate::constants::HEAP_PUSH_STRIDE)) {
            ConstantPath::HeapPushAddress
        } else if f.max_push_descriptors.is_some_and(|n| n > 0) && f.limits.min_uniform_buffer_offset_alignment <= 16 {
            ConstantPath::PushUbo
        } else {
            ConstantPath::Bda
        };
        Self {
            heap: f.heap,
            max_push_descriptors: f.max_push_descriptors,
            unified_layouts: f.unified_layouts,
            min_ubo_align: f.limits.min_uniform_buffer_offset_alignment,
            min_ssbo_align: f.limits.min_storage_buffer_offset_alignment,
            max_push_constants: f.limits.max_push_constants_size,
            max_ubo_range: f.limits.max_uniform_buffer_range,
            timestamp_period: f.limits.timestamp_period,
            timestamp_bits: f.timestamp_bits,
            path,
            indexing: f.indexing,
        }
    }
}

/// Presentation capabilities of one surface on one physical device (Slice 5). Plain data: the caller owns the window and
/// the `VkSurfaceKHR` and passes the `VK_KHR_surface` loader of the instance that created it, so this crate needs no
/// windowing dependency. Create the swapchain only when `Device::swapchain` is set and `family_presents` is true.
#[derive(Clone, Debug)]
pub struct SurfaceCaps {
    /// `vkGetPhysicalDeviceSurfaceFormatsKHR`.
    pub formats: Vec<vk::SurfaceFormatKHR>,
    /// `vkGetPhysicalDeviceSurfacePresentModesKHR`.
    pub present_modes: Vec<vk::PresentModeKHR>,
    /// The surface capabilities (image counts, extents, transforms, composite alpha, usage).
    pub caps: vk::SurfaceCapabilitiesKHR,
    /// The queue family can present to this surface.
    pub family_presents: bool,
}

impl SurfaceCaps {
    /// Queries `surface` for `pd` and `family`.
    ///
    /// # Safety
    /// `pd` and `surface` must belong to the instance `loader` was created from, and `surface` must be live.
    pub unsafe fn query(loader: &ash::khr::surface::Instance, pd: vk::PhysicalDevice, surface: vk::SurfaceKHR, family: u32) -> crate::Result<Self> {
        // SAFETY: the caller guarantees `pd` and `surface` are live and from the same instance as `loader`.
        unsafe {
            Ok(Self {
                formats: loader.get_physical_device_surface_formats(pd, surface)?,
                present_modes: loader.get_physical_device_surface_present_modes(pd, surface)?,
                caps: loader.get_physical_device_surface_capabilities(pd, surface)?,
                family_presents: loader.get_physical_device_surface_support(pd, family, surface)?,
            })
        }
    }

    /// Smallest image count that is at least `want` and within the surface limits (`maxImageCount` 0 = no upper bound).
    pub fn image_count(&self, want: u32) -> u32 {
        let n = want.max(self.caps.min_image_count);
        if self.caps.max_image_count == 0 { n } else { n.min(self.caps.max_image_count) }
    }
}
