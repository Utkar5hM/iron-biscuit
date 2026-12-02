//! `vkprobe report` Slice 5 section: what the driver supports, what `biscuit_gpu::Device` enabled, and the swapchain /
//! surface capabilities (Windows: a hidden window, see `wsi`).

use crate::vk::Vk;
use ash::vk;

fn b(value: vk::Bool32) -> bool {
    value != vk::FALSE
}

/// Prints the section for `pd`; `uuid` re-opens it as a `biscuit_gpu::Device` to read the enabled flags.
pub fn run(vk: &Vk, pd: vk::PhysicalDevice, uuid: [u8; vk::UUID_SIZE]) {
    let inst = &vk.instance;
    let (mut p11, mut p12, mut p13) = (vk::PhysicalDeviceVulkan11Properties::default(), vk::PhysicalDeviceVulkan12Properties::default(), vk::PhysicalDeviceVulkan13Properties::default());
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p12).push_next(&mut p13);
    // SAFETY: `pd` belongs to this instance and every chained struct outlives the call.
    unsafe { inst.get_physical_device_properties2(pd, &mut props) };
    let (mut f12, mut f13) = (vk::PhysicalDeviceVulkan12Features::default(), vk::PhysicalDeviceVulkan13Features::default());
    let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
    // SAFETY: as above.
    unsafe { inst.get_physical_device_features2(pd, &mut feats) };
    let core = feats.features;
    println!("== Slice 5 (supported by the driver)");
    println!("  shaderFloat16={} shaderInt16={} shaderDemoteToHelperInvocation={}", b(f12.shader_float16), b(core.shader_int16),
        b(f13.shader_demote_to_helper_invocation));
    println!("  descriptorIndexing={} shaderSampledImageArrayNonUniformIndexing={} shaderStorageImageArrayNonUniformIndexing={}",
        b(f12.descriptor_indexing), b(f12.shader_sampled_image_array_non_uniform_indexing), b(f12.shader_storage_image_array_non_uniform_indexing));
    println!("  descriptorBindingPartiallyBound={} runtimeDescriptorArray={} descriptorBindingVariableDescriptorCount={} descriptorBindingSampledImageUpdateAfterBind={}",
        b(f12.descriptor_binding_partially_bound), b(f12.runtime_descriptor_array), b(f12.descriptor_binding_variable_descriptor_count),
        b(f12.descriptor_binding_sampled_image_update_after_bind));
    println!("  maxPerStageDescriptorUpdateAfterBindSampledImages={} maxDescriptorSetUpdateAfterBindSampledImages={} maxPerStageUpdateAfterBindResources={}",
        p12.max_per_stage_descriptor_update_after_bind_sampled_images, p12.max_descriptor_set_update_after_bind_sampled_images,
        p12.max_per_stage_update_after_bind_resources);
    println!("  subgroup: size={} min={} max={} supportedStages={:?} quadOperationsInAllStages={}", p11.subgroup_size, p13.min_subgroup_size,
        p13.max_subgroup_size, p11.subgroup_supported_stages, b(p11.subgroup_quad_operations_in_all_stages));
    println!("  subgroup: supportedOperations={:?}", p11.subgroup_supported_operations);
    println!("  subgroup: subgroupSizeControl={} requiredSubgroupSizeStages={:?}", b(f13.subgroup_size_control), p13.required_subgroup_size_stages);
    let stages = p13.required_subgroup_size_stages;
    let req = |s| f13.subgroup_size_control != 0 && stages.contains(s);
    println!("  required subgroup size accepted: VS={} FS={} CS={}", req(vk::ShaderStageFlags::VERTEX), req(vk::ShaderStageFlags::FRAGMENT),
        req(vk::ShaderStageFlags::COMPUTE));

    println!("== Slice 5 (enabled by biscuit_gpu::Device)");
    let dev = match biscuit_gpu::Device::new(biscuit_gpu::Choice::Uuid(uuid)) {
        Ok(d) => d,
        Err(e) => return println!("  biscuit_gpu::Device: {e}"),
    };
    let (s, ix) = (&dev.shader, &dev.binding.indexing);
    println!("  shaderFloat16={} shaderInt16={} shaderDemoteToHelperInvocation={}", s.shader_float16, s.shader_int16, s.demote_to_helper);
    println!("  sampledImageNonUniform={} storageImageNonUniform={} partiallyBound={} runtimeArray={} variableCount={} sampledImageUpdateAfterBind={}",
        ix.sampled_image_nonuniform, ix.storage_image_nonuniform, ix.partially_bound, ix.runtime_array, ix.variable_count, ix.sampled_image_update_after_bind);
    println!("  indexing limits: perStageSampled={} perSetSampled={} perStageResources={}", ix.max_per_stage_update_after_bind_sampled_images,
        ix.max_set_update_after_bind_sampled_images, ix.max_per_stage_update_after_bind_resources);
    println!("  subgroup: quadAllStages={} sizeControl={} stages={:?}", s.subgroup_quad_all_stages, s.subgroup_size_control, s.subgroup_stages);
    println!("  VK_KHR_swapchain enabled={} descriptorHeap={} mainFamily={}", dev.swapchain, dev.binding.heap.is_some(), dev.family);

    println!("== Slice 5 WSI");
    #[cfg(windows)]
    if let Err(e) = crate::wsi::run(vk, pd, dev.family) {
        println!("  surface probe failed: {e}");
    }
    #[cfg(not(windows))]
    println!("  surface probe is Windows only");
}
