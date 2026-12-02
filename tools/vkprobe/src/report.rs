//! `vkprobe report`: live query of the E1-E8 fields that the `ash` bindings expose.
//! Fields of extensions newer than the bindings are reported as present/absent; read their values with `parse`.

use crate::Res;
use crate::vk::{Vk, driver_version, version};
use ash::vk;
use biscuit_gpu::ext;

/// Extensions whose presence is part of checks E1-E8.
const EXTENSIONS: &[&str] = &[
    "VK_EXT_descriptor_heap", "VK_NV_push_constant_bank", "VK_EXT_descriptor_buffer", "VK_KHR_push_descriptor",
    "VK_EXT_map_memory_placed", "VK_EXT_external_memory_host", "VK_EXT_memory_budget", "VK_EXT_memory_priority",
    "VK_EXT_pageable_device_local_memory", "VK_KHR_unified_image_layouts", "VK_NV_extended_sparse_address_space",
    "VK_KHR_ray_query", "VK_KHR_acceleration_structure", "VK_EXT_mesh_shader", "VK_KHR_shader_float_controls2",
    "VK_KHR_shader_subgroup_uniform_control_flow", "VK_KHR_shader_fma",
];

/// Prints the report for one physical device.
pub fn run(vk: &Vk, pd: vk::PhysicalDevice) -> Res<()> {
    let inst = &vk.instance;
    let exts = vk.extensions(pd)?;
    let has = |name: &str| exts.iter().any(|e| e == name);

    let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut heap = ext::DescriptorHeapProperties::default();
    let mut push = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p12).push_next(&mut p13);
    if has("VK_EXT_external_memory_host") {
        props = props.push_next(&mut host);
    }
    if has("VK_EXT_descriptor_heap") {
        props = props.push_next(&mut heap);
    }
    if has("VK_KHR_push_descriptor") {
        props = props.push_next(&mut push);
    }
    // SAFETY: `pd` belongs to this instance and every chained struct outlives the call.
    unsafe { inst.get_physical_device_properties2(pd, &mut props) };
    let p = props.properties;
    let (limits, sparse) = (p.limits, p.sparse_properties);

    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let (mut heap_f, mut unified_f) = (ext::DescriptorHeapFeatures::default(), ext::UnifiedImageLayoutsFeatures::default());
    let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
    if has("VK_EXT_descriptor_heap") {
        feats = feats.push_next(&mut heap_f);
    }
    if has("VK_KHR_unified_image_layouts") {
        feats = feats.push_next(&mut unified_f);
    }
    let (mut ucf_f, mut fma_f) = (vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default(), ext::ShaderFmaFeatures::default());
    if has("VK_KHR_shader_subgroup_uniform_control_flow") {
        feats = feats.push_next(&mut ucf_f);
    }
    if has("VK_KHR_shader_fma") {
        feats = feats.push_next(&mut fma_f);
    }
    // SAFETY: as above.
    unsafe { inst.get_physical_device_features2(pd, &mut feats) };
    let f = feats.features;

    let name = p.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let driver = p12.driver_info_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    println!("== device\n  {name} ({:?}), vendor 0x{:04x}, API {}", p.device_type, p.vendor_id, version(p.api_version));
    println!("  driver {} [{driver}]", driver_version(p.vendor_id, p.driver_version));
    let uuid: String = p11.device_uuid.iter().map(|x| format!("{x:02x}")).collect();
    println!("  deviceUUID {uuid}");

    println!("== E1 sparse + BDA");
    println!("  sparseBinding={} sparseResidencyBuffer={} sparseResidencyAliased={}", b(f.sparse_binding),
        b(f.sparse_residency_buffer), b(f.sparse_residency_aliased));
    println!("  residencyNonResidentStrict={} residencyAlignedMipSize={} sparseAddressSpaceSize={} GiB",
        b(sparse.residency_non_resident_strict), b(sparse.residency_aligned_mip_size),
        limits.sparse_address_space_size >> 30);
    println!("  bufferDeviceAddress={} captureReplay={}", b(f12.buffer_device_address),
        b(f12.buffer_device_address_capture_replay));
    // SAFETY: as above.
    let families = unsafe { inst.get_physical_device_queue_family_properties(pd) };
    for (i, fam) in families.iter().enumerate() {
        println!("  queue family {i}: {:?} x{}", fam.queue_flags, fam.queue_count);
    }
    println!("  memoryTypeBits of a sparse buffer: run `vkprobe e1`");

    println!("== E2/E3/E8 extensions");
    for ext in EXTENSIONS {
        println!("  {ext}: {}", if has(ext) { "yes" } else { "no" });
    }
    if has("VK_EXT_external_memory_host") {
        println!("  minImportedHostPointerAlignment={}", host.min_imported_host_pointer_alignment);
    }

    memory(vk, pd, has("VK_EXT_memory_budget"));

    println!("== E6 alignment limits");
    println!("  minUniformBufferOffsetAlignment={} minStorageBufferOffsetAlignment={} maxUniformBufferRange={}",
        limits.min_uniform_buffer_offset_alignment, limits.min_storage_buffer_offset_alignment,
        limits.max_uniform_buffer_range);
    println!("  maxPushConstantsSize={} nonCoherentAtomSize={} minMemoryMapAlignment={}",
        limits.max_push_constants_size, limits.non_coherent_atom_size, limits.min_memory_map_alignment);

    binding(&heap, &push, &heap_f, &unified_f, limits.timestamp_period, limits.timestamp_compute_and_graphics, &has);
    for (i, fam) in families.iter().enumerate().filter(|(_, f)| f.timestamp_valid_bits > 0) {
        println!("  queue family {i}: timestampValidBits={}", fam.timestamp_valid_bits);
    }

    slice4(inst, pd, p11.device_uuid, &f13, &f, &limits);

    println!("== E7 subgroups + float controls");
    println!("  subgroupSize={} min={} max={} requiredSubgroupSizeStages={:?} maxComputeWorkgroupSubgroups={}", p11.subgroup_size,
        p13.min_subgroup_size, p13.max_subgroup_size, p13.required_subgroup_size_stages, p13.max_compute_workgroup_subgroups);
    println!("  subgroupSupportedStages={:?}", p11.subgroup_supported_stages);
    println!("  subgroupSupportedOperations={:?}", p11.subgroup_supported_operations);
    println!("  subgroupSizeControl={} computeFullSubgroups={} shaderSubgroupExtendedTypes={} subgroupBroadcastDynamicId={}", b(f13.subgroup_size_control),
        b(f13.compute_full_subgroups), b(f12.shader_subgroup_extended_types), b(f12.subgroup_broadcast_dynamic_id));
    println!("  signedZeroInfNanPreserveF32={} denormPreserveF32={} denormFlushToZeroF32={} rteF32={} rtzF32={}",
        b(p12.shader_signed_zero_inf_nan_preserve_float32), b(p12.shader_denorm_preserve_float32),
        b(p12.shader_denorm_flush_to_zero_float32), b(p12.shader_rounding_mode_rte_float32), b(p12.shader_rounding_mode_rtz_float32));
    println!("  denormBehaviorIndependence={:?} roundingModeIndependence={:?}", p12.denorm_behavior_independence,
        p12.rounding_mode_independence);
    println!("  shaderSubgroupUniformControlFlow={} shaderFmaFloat16={} shaderFmaFloat32={} shaderFmaFloat64={}",
        b(ucf_f.shader_subgroup_uniform_control_flow), b(fma_f.shader_fma_float16), b(fma_f.shader_fma_float32),
        b(fma_f.shader_fma_float64));
    crate::slice5::run(vk, pd, p11.device_uuid);
    Ok(())
}

/// Slice 2 binding fields: descriptor heap, push descriptors, unified image layouts, timestamps.
/// The heap properties are only meaningful when `VK_EXT_descriptor_heap` is listed (otherwise they print as zero).
/// The spec has no `maxResourceHeapCount`/`maxSamplerHeapCount`: heap capacity is `max*HeapSize` minus the reserved range.
fn binding(h: &ext::DescriptorHeapProperties, push: &vk::PhysicalDevicePushDescriptorPropertiesKHR, hf: &ext::DescriptorHeapFeatures,
    uf: &ext::UnifiedImageLayoutsFeatures, period: f32, ts_both: vk::Bool32, has: &dyn Fn(&str) -> bool) {
    println!("== Slice 2 binding");
    println!("  descriptorHeap={} descriptorHeapCaptureReplay={} (ext {})", b(hf.descriptor_heap), b(hf.descriptor_heap_capture_replay),
        has("VK_EXT_descriptor_heap"));
    println!("  heap descriptor size buffer/image/sampler={}/{}/{} align={}/{}/{}", h.buffer_descriptor_size, h.image_descriptor_size,
        h.sampler_descriptor_size, h.buffer_descriptor_alignment, h.image_descriptor_alignment, h.sampler_descriptor_alignment);
    println!("  heap base align resource/sampler={}/{} maxResourceHeapSize={} maxSamplerHeapSize={}", h.resource_heap_alignment,
        h.sampler_heap_alignment, h.max_resource_heap_size, h.max_sampler_heap_size);
    println!("  reserved resource={:#x} sampler={:#x} sampler+embedded={:#x} maxPushDataSize={} maxEmbeddedSamplers={} sparseDescriptorHeaps={}",
        h.min_resource_heap_reserved_range, h.min_sampler_heap_reserved_range, h.min_sampler_heap_reserved_range_with_embedded,
        h.max_push_data_size, h.max_descriptor_heap_embedded_samplers, b(h.sparse_descriptor_heaps));
    println!("  VK_KHR_push_descriptor={} maxPushDescriptors={}", has("VK_KHR_push_descriptor"), push.max_push_descriptors);
    println!("  VK_KHR_unified_image_layouts={} unifiedImageLayouts={}", has("VK_KHR_unified_image_layouts"), b(uf.unified_image_layouts));
    println!("  timestampPeriod={period} ns timestampComputeAndGraphics={}", b(ts_both));
}

/// Slice 4 (spec 12 §11): features, queue families, per-format texture / depth / sparse support, then, on a
/// `biscuit_gpu::Device` opened by UUID (so sparse-image features are enabled), image memory and the ring plan.
fn slice4(inst: &ash::Instance, pd: vk::PhysicalDevice, uuid: [u8; vk::UUID_SIZE], f13: &vk::PhysicalDeviceVulkan13Features, f: &vk::PhysicalDeviceFeatures,
    limits: &vk::PhysicalDeviceLimits) {
    println!("== Slice 4 (spec 12 section 11)");
    let Some(c) = biscuit_gpu::image_caps::probe(inst, pd) else {
        println!("  no GRAPHICS|COMPUTE|SPARSE_BINDING family: device does not qualify");
        return;
    };
    println!("  synchronization2={} dynamicRendering={} textureCompressionBC={} shaderInt64={} sparseResidencyAliased={}", b(f13.synchronization2),
        b(f13.dynamic_rendering), c.texture_compression_bc, c.shader_int64, b(f.sparse_residency_aliased));
    println!("  optimalBufferCopyOffsetAlignment={} optimalBufferCopyRowPitchAlignment={} nonCoherentAtomSize={}",
        c.optimal_buffer_copy_offset_alignment, c.optimal_buffer_copy_row_pitch_alignment, limits.non_coherent_atom_size);
    println!("  sparseResidencyImage2D={} residencyStandard2DBlockShape={} residencyAlignedMipSize={}", c.sparse_residency_image2d,
        c.sparse_standard_2d_block_shape, c.sparse_aligned_mip_size);
    let q = |r: &biscuit_gpu::QueueRole| {
        let g = r.min_image_transfer_granularity;
        format!("family {} x{} {:?} minImageTransferGranularity={}x{}x{}", r.family, r.count, r.flags, g.width, g.height, g.depth)
    };
    let free = c.main.count >= 3;
    println!("  main: {} -> queue 0 work, bind {}, secondQueueFree={free} (async = queue 2)", q(&c.main),
        if c.main.count >= 2 { "queue 1" } else { "shares queue 0" });
    println!("  transfer-only: {}", c.transfer.as_ref().map_or("none".into(), q));
    println!("  compute-only: {}", c.compute.as_ref().map_or("none".into(), q));
    for fc in &c.formats {
        let feats = [
            ("SAMPLED", vk::FormatFeatureFlags::SAMPLED_IMAGE), ("XFER_DST", vk::FormatFeatureFlags::TRANSFER_DST),
            ("XFER_SRC", vk::FormatFeatureFlags::TRANSFER_SRC), ("COLOR", vk::FormatFeatureFlags::COLOR_ATTACHMENT),
            ("DEPTH", vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT), ("STORAGE", vk::FormatFeatureFlags::STORAGE_IMAGE),
        ];
        let names: Vec<&str> = feats.iter().filter(|(_, bit)| fc.optimal.contains(*bit)).map(|(n, _)| *n).collect();
        let tex = fc.texture.map_or("refused".into(), |(w, m, l)| format!("maxExtent={w} maxMips={m} maxLayers={l}"));
        let sparse = fc.sparse.map_or("no".into(), |s| {
            let g = s.image_granularity;
            format!("granularity={}x{}x{} flags=[{:?}] aspect={:?}", g.width, g.height, g.depth, s.flags, s.aspect_mask)
        });
        println!("  {:?}: optimal=[{}] texture(SAMPLED|XFER_DST) {tex} depthAttachment={} sparse2D: {sparse}", fc.format, names.join("|"),
            fc.depth_attachment);
    }
    let dev = match biscuit_gpu::Device::new(biscuit_gpu::Choice::Uuid(uuid)) {
        Ok(d) => d,
        Err(e) => return println!("  biscuit_gpu::Device: {e}"),
    };
    let m = &dev.caps;
    let ring = m.ring.map_or(format!("none (direct={} uma={})", m.direct, m.uma), |r| format!("{:?} {} MiB type {}", r.kind, r.bytes >> 20, r.memory_type));
    println!("  Device: ring={ring} slab type={} ({} MiB) asyncQueue={}", m.window_type, m.slab_bytes >> 20, dev.async_queue.is_some());
    let slab = 1u32 << m.window_type;
    for fc in dev.image_caps.formats.iter().filter(|fc| [37, 133, 145, 126].contains(&fc.format.as_raw())) {
        for sparse in [false, true].into_iter().filter(|&s| !s || fc.sparse.is_some()) {
            let r = match biscuit_gpu::image_caps::image_memory(&dev.device, fc.format, (4096, 4096), 13, 6, sparse) {
                Ok(r) => r,
                Err(e) => return println!("  {:?} sparse={sparse}: {e}", fc.format),
            };
            let tail = r.sparse.map_or(String::new(), |t| {
                format!(" tailFirstLod={} tailSize={} tailOffset={:#x} tailStride={}", t.image_mip_tail_first_lod, t.image_mip_tail_size,
                    t.image_mip_tail_offset, t.image_mip_tail_stride)
            });
            println!("  {:?} 4096x4096x6 13 mips sparse={sparse}: memoryTypeBits={:#x} slab={} size={} MiB align={}{tail}", fc.format, r.type_bits,
                r.type_bits & slab != 0, r.size >> 20, r.alignment);
        }
    }
}

/// E5: memory types, heaps and (if exposed) the current budget.
fn memory(vk: &Vk, pd: vk::PhysicalDevice, has_budget: bool) {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut mem = vk::PhysicalDeviceMemoryProperties2::default();
    if has_budget {
        mem = mem.push_next(&mut budget);
    }
    // SAFETY: `pd` belongs to this instance and the chained struct outlives the call.
    unsafe { vk.instance.get_physical_device_memory_properties2(pd, &mut mem) };
    let m = mem.memory_properties;
    println!("== E5 memory");
    for (i, heap) in m.memory_heaps_as_slice().iter().enumerate() {
        let used = if has_budget { format!(" budget {} MiB", budget.heap_budget[i] >> 20) } else { String::new() };
        println!("  heap {i}: {} MiB {:?}{used}", heap.size >> 20, heap.flags);
    }
    for (i, ty) in m.memory_types_as_slice().iter().enumerate() {
        println!("  type {i}: heap {} {:?}", ty.heap_index, ty.property_flags);
    }
}

fn b(value: vk::Bool32) -> bool {
    value != vk::FALSE
}
