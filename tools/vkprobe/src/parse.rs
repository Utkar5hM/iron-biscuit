//! `vkprobe parse`: extract the E1-E8 fields from a saved `vulkaninfo` text dump.
//!
//! Works for extensions newer than the `ash` bindings, because it only matches field names in the text.
//! PowerShell's `>` writes UTF-16LE, so both encodings are accepted.

use crate::Res;

/// Field and extension names per check, from `docs/specs/03-nvidia-vk14-binding-and-sparse-rules.md` (end).
pub const GROUPS: &[(&str, &[&str])] = &[
    ("device", &["deviceName", "deviceType", "apiVersion", "driverVersion", "driverName", "driverInfo"]),
    ("E1 sparse + BDA", &[
        "sparseBinding", "sparseResidencyBuffer", "sparseResidencyAliased", "residencyNonResidentStrict",
        "residencyAlignedMipSize", "sparseAddressSpaceSize", "extendedSparseAddressSpace", "bufferDeviceAddress",
        "bufferDeviceAddressCaptureReplay", "VK_NV_extended_sparse_address_space",
    ]),
    ("E2 descriptor heap", &[
        "VK_EXT_descriptor_heap", "descriptorHeap", "maxPushDataSize", "bufferDescriptorSize",
        "bufferDescriptorAlignment", "VK_NV_push_constant_bank", "pushConstantBank", "maxGraphicsPushDataBanks",
    ]),
    ("E3 placed / host memory", &[
        "VK_EXT_map_memory_placed", "memoryMapPlaced", "memoryMapRangePlaced", "memoryUnmapReserve",
        "minPlacedMemoryMapAlignment", "VK_EXT_external_memory_host", "minImportedHostPointerAlignment",
    ]),
    ("E5 memory budget", &["VK_EXT_memory_budget", "heapBudget", "heapUsage"]),
    ("E6 alignment limits", &[
        "minUniformBufferOffsetAlignment", "minStorageBufferOffsetAlignment", "maxUniformBufferRange",
        "maxPushConstantsSize", "nonCoherentAtomSize", "minMemoryMapAlignment", "maxMemoryAllocationSize",
        "VK_EXT_descriptor_buffer", "descriptorBufferOffsetAlignment", "uniformBufferDescriptorSize",
    ]),
    ("E7 subgroups + float controls", &[
        "minSubgroupSize", "maxSubgroupSize", "requiredSubgroupSizeStages", "subgroupSizeControl",
        "computeFullSubgroups", "subgroupBroadcastDynamicId", "shaderSignedZeroInfNanPreserveFloat32", "shaderDenormPreserveFloat32",
        "shaderDenormFlushToZeroFloat32", "denormBehaviorIndependence", "roundingModeIndependence",
    ]),
    ("E8 other extensions", &[
        "VK_KHR_unified_image_layouts", "unifiedImageLayouts", "VK_EXT_memory_priority", "memoryPriority",
        "VK_EXT_pageable_device_local_memory", "pageableDeviceLocalMemory", "VK_KHR_ray_query", "rayQuery",
        "VK_KHR_acceleration_structure", "VK_EXT_mesh_shader",
    ]),
];

/// Prints every line of the dump that starts with an E1-E8 key, grouped by check.
pub fn run(path: &str) -> Res<()> {
    let text = decode(&std::fs::read(path)?);
    println!("E4 (mapping addresses) needs `vkprobe e4`; E5 memory types are easier to read in `vkprobe report`.");
    for (group, keys) in GROUPS {
        println!("\n== {group}");
        for key in *keys {
            let hits: Vec<&str> = text.lines().map(str::trim).filter(|line| starts_with_key(line, key)).collect();
            if hits.is_empty() {
                println!("  {key}: NOT FOUND");
            }
            let mut seen = Vec::new();
            for hit in hits {
                if !seen.contains(&hit) && seen.len() < 6 {
                    println!("  {hit}");
                    seen.push(hit);
                }
            }
        }
    }
    Ok(())
}

fn starts_with_key(line: &str, key: &str) -> bool {
    line.strip_prefix(key).is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_'))
}

fn decode(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xff, 0xfe]) {
        let units: Vec<u16> = rest.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        return String::from_utf16_lossy(&units);
    }
    String::from_utf8_lossy(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes)).into_owned()
}
