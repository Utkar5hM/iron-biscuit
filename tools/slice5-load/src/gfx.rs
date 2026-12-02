//! Lifting the guest programs through the L1 cache and describing graphics pipelines for the L2-backed compiler.

use crate::Res;
use ash::vk;
use biscuit_gpu::{BlendState, Device, GraphicsDesc, PipelineCompiler, ShaderId, StageBindings};
use biscuit_lift::{BindingDesc, L1Cache, L1Source, LiftOutput};
use std::sync::Arc;

/// Shader variants per stage (the storm picks `4 x 4` pairs).
pub const VARIANTS: u32 = 4;
/// Color format of every offscreen target and pipeline.
pub const COLOR: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// Lifted modules of every variant, and where each came from.
pub struct Lifted {
    pub vs: Vec<Arc<LiftOutput>>,
    pub ps: Vec<Arc<LiftOutput>>,
    /// Results served from `[memory, disk, lifted]`.
    pub sources: [u32; 3],
}

/// Lifts every vertex and pixel variant through `l1` (`get_or_lift`: memory, then disk, then a cold lift).
pub fn lift_all(l1: &L1Cache, dev: &Device) -> Res<Lifted> {
    let mut out = Lifted { vs: Vec::new(), ps: Vec::new(), sources: [0; 3] };
    let (vcfg, pcfg) = (crate::shaders::vertex_cfg(dev), crate::shaders::pixel_cfg(dev));
    for variant in 0..VARIANTS {
        for (code, cfg, list) in [(crate::shaders::vertex(variant), &vcfg, &mut out.vs), (crate::shaders::pixel(variant), &pcfg, &mut out.ps)] {
            let (lifted, source) = l1.get_or_lift(&code, cfg)?;
            out.sources[match source {
                L1Source::Memory => 0,
                L1Source::Disk => 1,
                L1Source::Lifted => 2,
            }] += 1;
            list.push(lifted);
        }
    }
    Ok(out)
}

/// The compiler's ids of the lifted modules.
pub struct Ids {
    pub vs: Vec<ShaderId>,
    pub ps: Vec<ShaderId>,
}

/// Registers every module with `compiler` (deduplicated by words; no Vulkan call).
pub fn register(compiler: &PipelineCompiler, lifted: &Lifted) -> Res<Ids> {
    let ids = |list: &[Arc<LiftOutput>]| list.iter().map(|o| compiler.shader(&o.spirv)).collect::<Result<Vec<_>, _>>();
    Ok(Ids { vs: ids(&lifted.vs)?, ps: ids(&lifted.ps)? })
}

/// The pipeline-facing bindings of one lifted stage: the harness programs read no resource and no push data.
pub fn stage_bindings(b: &BindingDesc) -> Res<StageBindings> {
    if !(b.push.is_empty() && b.banks.is_empty() && b.buffers.is_empty() && b.images.is_empty() && b.samplers.is_empty() && b.bda.is_empty()) {
        return Err("a harness program unexpectedly binds resources".into());
    }
    Ok(StageBindings { required_subgroup_size: b.required_subgroup_size, ..StageBindings::default() })
}

/// The base pipeline: variant 0 of both stages, no blend, no culling, no depth.
pub fn base_desc(ids: &Ids, lifted: &Lifted) -> Res<GraphicsDesc> {
    storm_desc(0, ids, lifted)
}

/// Description number `i` of the 256 distinct ones: bits 0-1 vertex variant, 2-3 pixel variant, 4 cull, 5 depth test and
/// write, 6 alpha blend, 7 color mask without alpha.
pub fn storm_desc(i: u32, ids: &Ids, lifted: &Lifted) -> Res<GraphicsDesc> {
    let (vi, pi) = ((i & 3) as usize, (i >> 2 & 3) as usize);
    let (Some(&vs), Some(&fs), Some(vo), Some(po)) = (ids.vs.get(vi), ids.ps.get(pi), lifted.vs.get(vi), lifted.ps.get(pi)) else {
        return Err("shader variant out of range".into());
    };
    let blend = BlendState {
        enable: i >> 6 & 1 == 1,
        src_color: vk::BlendFactor::SRC_ALPHA,
        dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        write_mask: if i >> 7 & 1 == 1 { vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B } else { vk::ColorComponentFlags::RGBA },
        ..BlendState::REPLACE
    };
    let mut d = GraphicsDesc::new(vs, fs).color(COLOR, blend);
    d.vs_bindings = stage_bindings(&vo.binding)?;
    d.fs_bindings = stage_bindings(&po.binding)?;
    if i >> 4 & 1 == 1 {
        d.cull = vk::CullModeFlags::BACK;
    }
    if i >> 5 & 1 == 1 {
        d.depth_test = true;
        d.depth_write = true;
        d.depth_compare = vk::CompareOp::LESS_OR_EQUAL;
        d.depth_format = vk::Format::D32_SFLOAT;
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use biscuit_lift::BindingDesc;

    fn empty() -> BindingDesc {
        BindingDesc {
            push: Vec::new(),
            banks: Vec::new(),
            buffers: Vec::new(),
            images: Vec::new(),
            samplers: Vec::new(),
            bda: Vec::new(),
            lds_bytes: 0,
            local_size: [1, 1, 1],
            required_subgroup_size: None,
            full_subgroups: false,
            float: biscuit_lift::FloatModes::default(),
        }
    }

    #[test]
    fn resource_free_stage_maps_to_default_bindings() -> Res<()> {
        assert_eq!(stage_bindings(&empty())?, StageBindings::default());
        let mut b = empty();
        b.lds_bytes = 16;
        assert!(stage_bindings(&b).is_ok(), "LDS is not a pipeline binding");
        b.push.push(biscuit_lift::PushField { offset: 0, bytes: 4 });
        assert!(stage_bindings(&b).is_err());
        Ok(())
    }
}
