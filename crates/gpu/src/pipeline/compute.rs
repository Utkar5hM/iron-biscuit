//! Compute and deferred requests for the asynchronous compiler (spec 19 G1), and the descriptor-heap mapping both
//! pipeline kinds share. Compute pipelines use the same worker, cache and layouts as the graphics path, built with
//! `vkCreateComputePipelines`; a deferred request runs its job (the lift) on a worker before the compile.

use super::{Built, Core, DescKind, DescSource, GraphicsDesc, LayoutPlan, PipelineState, SetMode, ShaderId, StageBindings, VkBackend};
use crate::device::Result;
use crate::ext;
use ash::vk;

/// A compute pipeline: plain data, deduplicated by full equality.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComputeDesc {
    /// Compute shader.
    pub cs: ShaderId,
    /// Its bindings (a required subgroup size is honoured where `requiredSubgroupSizeStages` lists `COMPUTE`).
    pub bindings: StageBindings,
}

/// What a deferred job hands back: SPIR-V and bindings per stage (spec 19 G1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stages {
    /// Vertex and fragment stages.
    Graphics {
        /// Vertex SPIR-V.
        vs: Vec<u32>,
        /// Fragment SPIR-V.
        fs: Vec<u32>,
        /// Vertex bindings.
        vs_bindings: StageBindings,
        /// Fragment bindings.
        fs_bindings: StageBindings,
    },
    /// One compute stage.
    Compute {
        /// Compute SPIR-V.
        cs: Vec<u32>,
        /// Its bindings.
        bindings: StageBindings,
    },
}

/// The state a deferred request completes with its job's [`Stages`]: graphics fixed-function state (its shader ids
/// and bindings are replaced) or a compute pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeferredDesc {
    /// Graphics; `vs`, `fs`, `vs_bindings` and `fs_bindings` come from the job.
    Graphics(GraphicsDesc),
    /// Compute.
    Compute,
}

/// Work run on a compiler worker before the Vulkan compile (lifting, off the caller and without a `gpu -> lift` edge).
pub type DeferredJob = Box<dyn FnOnce() -> Result<Stages> + Send>;

/// The heap mappings of one stage (`plan` checked every binding's source).
pub(super) fn heap_mappings(s: &StageBindings) -> Vec<ext::DescriptorSetAndBindingMapping> {
    s.bindings
        .iter()
        .map(|b| {
            let mask = match b.kind {
                DescKind::UniformBuffer => ext::SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT,
                DescKind::StorageBuffer => ext::SPIRV_RESOURCE_TYPE_READ_ONLY_STORAGE_BUFFER_BIT | ext::SPIRV_RESOURCE_TYPE_READ_WRITE_STORAGE_BUFFER_BIT,
                DescKind::SampledImage => ext::SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT,
                DescKind::StorageImage => ext::SPIRV_RESOURCE_TYPE_READ_ONLY_IMAGE_BIT | ext::SPIRV_RESOURCE_TYPE_READ_WRITE_IMAGE_BIT,
                DescKind::Sampler => ext::SPIRV_RESOURCE_TYPE_SAMPLER_BIT,
            };
            match b.source {
                DescSource::PushAddress { push_offset } => ext::DescriptorSetAndBindingMapping::push_address(0, b.binding, mask, push_offset),
                DescSource::Heap { offset, stride } => ext::DescriptorSetAndBindingMapping {
                    source: ext::DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET,
                    // A sampler binding names the sampler heap; both offset pairs carry it.
                    source_data: ext::DescriptorMappingSourceData {
                        constant_offset: ext::DescriptorMappingSourceConstantOffset {
                            heap_offset: offset,
                            heap_array_stride: stride,
                            p_embedded_sampler: std::ptr::null(),
                            sampler_heap_offset: if b.kind == DescKind::Sampler { offset } else { 0 },
                            sampler_heap_array_stride: if b.kind == DescKind::Sampler { stride } else { 0 },
                        },
                    },
                    ..ext::DescriptorSetAndBindingMapping::push_address(0, b.binding, mask, 0)
                },
                DescSource::PushIndex { heap_offset, push_offset, stride } => {
                    // A sampler binding reads the sampler heap; both field groups carry it (as above).
                    let sampler = b.kind == DescKind::Sampler;
                    let pick = |v: u32| if sampler { v } else { 0 };
                    ext::DescriptorSetAndBindingMapping {
                        source: ext::DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX,
                        source_data: ext::DescriptorMappingSourceData {
                            push_index: ext::DescriptorMappingSourcePushIndex {
                                heap_offset,
                                push_offset,
                                heap_index_stride: stride,
                                heap_array_stride: 0,
                                p_embedded_sampler: std::ptr::null(),
                                use_combined_image_sampler_index: vk::FALSE,
                                sampler_heap_offset: pick(heap_offset),
                                sampler_push_offset: pick(push_offset),
                                sampler_heap_index_stride: pick(stride),
                                sampler_heap_array_stride: 0,
                            },
                        },
                        ..ext::DescriptorSetAndBindingMapping::push_address(0, b.binding, mask, 0)
                    }
                }
                DescSource::Set => ext::DescriptorSetAndBindingMapping::push_address(0, b.binding, mask, 0),
            }
        })
        .collect()
}


impl VkBackend {
    /// Builds one compute pipeline. Worker threads only.
    pub(super) fn build_compute(&self, core: &Core, desc: &ComputeDesc, plan: &LayoutPlan) -> std::result::Result<Built, vk::Result> {
        let module = self.module(core, desc.cs)?;
        let (set_layout, layout) = self.layout(plan)?;
        let heap = plan.mode == SetMode::Heap;
        let map = if heap { heap_mappings(&desc.bindings) } else { Vec::new() };
        let mut map_info = ext::ShaderDescriptorSetAndBindingMappingInfo {
            s_type: ext::STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO,
            p_next: std::ptr::null(),
            mapping_count: map.len() as u32,
            p_mappings: map.as_ptr(),
        };
        let stage = vk::ShaderStageFlags::COMPUTE;
        let want = core.ctx.subgroup.required(stage, desc.bindings.required_subgroup_size).unwrap_or(0);
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(want);
        let mut info = vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main");
        if heap {
            info = info.push_next(&mut map_info);
        }
        if want != 0 {
            info = info.push_next(&mut size);
        }
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(ext::PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT);
        let mut feedback = vk::PipelineCreationFeedback::default();
        let mut fb = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
        let mut create = vk::ComputePipelineCreateInfo::default().stage(info).layout(layout).push_next(&mut fb);
        if heap {
            create = create.push_next(&mut flags2);
        }
        // SAFETY: every create-info struct outlives the call; the cache is internally synchronized; the pipeline is
        // destroyed at shutdown with the graphics ones.
        let pipes = unsafe { self.device.create_compute_pipelines(self.cache, &[create], None) }.map_err(|(_, e)| e)?;
        let pipe = pipes.first().copied().ok_or(vk::Result::ERROR_UNKNOWN)?;
        core.record_feedback(&feedback);
        Ok(Built { state: PipelineState::Ready(pipe), layout, set_layout })
    }
}
