//! The harness's guest programs: a gfx1030 vertex shader and pixel shader written word by word from the RDNA2 ISA
//! microcode formats (VOP1, VOP2, VINTRP, EXP, SOPP [A], spec 15 §2), and the lift configuration of each stage.
//! No game or driver code is involved. The vertex shader draws one oversized triangle from the vertex index alone (no
//! vertex fetch); the pixel shader interpolates its parameter and exports it to `mrt0`. `variant` changes only
//! literal constants, so every variant lifts to different SPIR-V (the 256-pipeline storm needs distinct modules).

use biscuit_gpu::Device;
use biscuit_isa::{SoppOp, VintrpOp, Vop1Op, Vop2Op};
use biscuit_lift::{
    BaryMode, EntryAbi, HostFloatCaps, ImageSampledType, LiftConfig, ParamLink, Stage, StageIo, TargetCaps, UserVgprBinding, VgprSource,
};

/// Inline constants (RDNA2 source operand codes [A]).
const ONE: u32 = 242;
const NEG_ONE: u32 = 243;
const TWO: u32 = 244;
const LIT: u32 = 255;
/// `exp` targets and flags.
const MRT0: u32 = 0;
const POS0: u32 = 12;
const PARAM0: u32 = 32;
const DONE: u32 = 1;

/// Inline integer `i` (0..=64).
const fn ic(i: u32) -> u32 {
    128 + i
}

/// VGPR `n` as a 9-bit source code.
const fn v(n: u32) -> u32 {
    256 + n
}

/// Minimal encoder: only the formats the two programs use.
#[derive(Default)]
struct Asm(Vec<u32>);

impl Asm {
    fn vop1(&mut self, op: Vop1Op, d: u32, s0: u32) -> &mut Self {
        self.0.push(0x7E00_0000 | d << 17 | u32::from(op.raw()) << 9 | s0);
        self
    }

    /// `D = op(S0, V[vs1])`; `s0` is a 9-bit source code (a literal follows when it is `LIT`).
    fn vop2(&mut self, op: Vop2Op, d: u32, s0: u32, vs1: u32) -> &mut Self {
        self.0.push(u32::from(op.raw()) << 25 | d << 17 | vs1 << 9 | s0);
        self
    }

    fn lit(&mut self, bits: u32) -> &mut Self {
        self.0.push(bits);
        self
    }

    /// `v_interp_p1_f32` then `v_interp_p2_f32`: `v<d> = attr<attr>.<chan>` with the barycentrics in `v<i>`, `v<i + 1>`.
    fn interp(&mut self, d: u32, i: u32, attr: u32, chan: u32) -> &mut Self {
        for (op, src) in [(VintrpOp::VInterpP1F32, i), (VintrpOp::VInterpP2F32, i + 1)] {
            self.0.push(0xC800_0000 | d << 18 | u32::from(op.raw()) << 16 | attr << 10 | chan << 8 | src);
        }
        self
    }

    /// `exp <target> v.. [done]`, all four components enabled.
    fn exp(&mut self, target: u32, s: [u32; 4], flags: u32) -> &mut Self {
        self.0.extend([0xF800_0000 | (flags & 1) << 11 | target << 4 | 0xF, s[3] << 24 | s[2] << 16 | s[1] << 8 | s[0]]);
        self
    }

    fn finish(mut self) -> Vec<u32> {
        self.0.push(0xBF80_0000 | u32::from(SoppOp::SEndpgm.raw()) << 16);
        self.0
    }
}

/// Vertex program (`v0` = vertex index): vertices 0, 1, 2 at (-1,-1), (3,-1), (-1,3); `param0` = (x01, y01, c, 1).
pub fn vertex(variant: u32) -> Vec<u32> {
    let z = (variant as f32 * 1.0e-4).to_bits();
    let blue = (0.25 + 0.2 * variant as f32).to_bits();
    let mut a = Asm::default();
    a.vop2(Vop2Op::VAndB32, 1, ic(2), 0) // v1 = vertex & 2: y bit, 0 or 2
        .vop2(Vop2Op::VLshlrevB32, 2, ic(1), 0)
        .vop2(Vop2Op::VAndB32, 2, ic(2), 2) // v2 = (vertex << 1) & 2: x bit, 0 or 2
        .vop1(Vop1Op::VCvtF32U32, 3, v(2))
        .vop1(Vop1Op::VCvtF32U32, 4, v(1))
        .vop2(Vop2Op::VMulF32, 5, TWO, 3)
        .vop2(Vop2Op::VAddF32, 5, NEG_ONE, 5) // x = 2 * bit - 1
        .vop2(Vop2Op::VMulF32, 6, TWO, 4)
        .vop2(Vop2Op::VAddF32, 6, NEG_ONE, 6)
        .vop1(Vop1Op::VMovB32, 7, LIT)
        .lit(z)
        .vop1(Vop1Op::VMovB32, 8, ONE)
        .vop1(Vop1Op::VMovB32, 9, LIT)
        .lit(blue)
        .exp(POS0, [5, 6, 7, 8], DONE)
        .exp(PARAM0, [3, 4, 9, 8], DONE);
    a.finish()
}

/// Pixel program (`v0`, `v1` = perspective-centre barycentrics): `mrt0` = `attr0` with its red and green scaled.
pub fn pixel(variant: u32) -> Vec<u32> {
    let scale = (1.0 - 0.1 * variant as f32).to_bits();
    let mut a = Asm::default();
    a.interp(4, 0, 0, 0).interp(5, 0, 0, 1).interp(6, 0, 0, 2).interp(7, 0, 0, 3);
    a.vop2(Vop2Op::VMulF32, 4, LIT, 4).lit(scale).vop2(Vop2Op::VMulF32, 5, LIT, 5).lit(scale);
    a.exp(MRT0, [4, 5, 6, 7], DONE);
    a.finish()
}

/// Host float and feature caps the lifter may use, read from the opened device.
fn host(dev: &Device) -> HostFloatCaps {
    let s = &dev.shader;
    HostFloatCaps {
        denorm_preserve_f32: s.denorm_preserve_f32,
        denorm_flush_to_zero_f32: s.denorm_flush_f32,
        signed_zero_inf_nan_preserve_f32: s.signed_zero_inf_nan_preserve_f32,
        subgroup_uniform_control_flow: s.subgroup_uniform_control_flow,
        subgroup_broadcast_dynamic_id: s.subgroup_broadcast_dynamic_id,
        shader_fma_f32: s.shader_fma_f32,
    }
}

fn target(dev: &Device) -> TargetCaps {
    let (s, g) = (&dev.shader, &dev.graphics);
    TargetCaps {
        float16: s.shader_float16,
        float16_controls: s.signed_zero_inf_nan_preserve_f16 && s.denorm_preserve_f16,
        nonuniform_indexing: g.nonuniform_indexing(&dev.binding.indexing),
        cube_array: g.image_cube_array,
        sample_rate_shading: g.sample_rate_shading,
        clip_cull_distance: g.clip_distance && g.cull_distance,
        stencil_export: g.stencil_export,
        geometry_shader: g.geometry_shader,
        max_patch_components: g.max_patch_components,
    }
}

/// One smooth parameter (`param0` / `attr0`) and one float color target, shared by both stages.
fn io() -> StageIo {
    let mut mrt = [None; 8];
    mrt[0] = Some(ImageSampledType::Float);
    StageIo { links: vec![ParamLink { attr: 0, slot: 0, flat: false }], mrt, ..StageIo::default() }
}

/// Lift configuration of [`vertex`].
pub fn vertex_cfg(dev: &Device) -> LiftConfig {
    vertex_cfg_for(host(dev), target(dev))
}

/// Lift configuration of [`pixel`].
pub fn pixel_cfg(dev: &Device) -> LiftConfig {
    pixel_cfg_for(host(dev), target(dev))
}

/// [`vertex_cfg`] with default host caps (no device), for the CPU-only fault test.
#[cfg(test)]
pub fn vertex_cfg_default() -> LiftConfig {
    vertex_cfg_for(HostFloatCaps::default(), TargetCaps::default())
}

fn vertex_cfg_for(host: HostFloatCaps, target: TargetCaps) -> LiftConfig {
    let abi = EntryAbi { vgprs: vec![UserVgprBinding { vgpr: 0, source: VgprSource::VertexIndex }], ..EntryAbi::default() };
    LiftConfig { stage: Stage::Vertex, host, abi, io: io(), target, ..LiftConfig::default() }
}

fn pixel_cfg_for(host: HostFloatCaps, target: TargetCaps) -> LiftConfig {
    let bary = |vgpr, axis| UserVgprBinding { vgpr, source: VgprSource::Bary { mode: BaryMode::PerspCenter, axis } };
    let abi = EntryAbi { vgprs: vec![bary(0, 0), bary(1, 1)], ..EntryAbi::default() };
    LiftConfig { stage: Stage::Fragment, host, abi, io: io(), target, ..LiftConfig::default() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use biscuit_isa::{ControlFlow, Decoder, Gfx1030, MaskWidth};

    /// Every instruction of both programs decodes (VOP1, VOP2, VINTRP, EXP, SOPP) up to `s_endpgm`, and the variants
    /// differ only in literals.
    #[test]
    fn programs_decode_and_variants_differ() -> Result<(), String> {
        let dec = Gfx1030 { wave: MaskWidth::Wave32 };
        for code in [vertex(0), pixel(0), vertex(3), pixel(3)] {
            assert_eq!(code.last(), Some(&0xBF81_0000), "ends with s_endpgm");
            let (mut off, mut n) = (0u32, 0);
            loop {
                let inst = dec.decode_one(&code, off).map_err(|e| format!("offset {off}: {e:?}"))?;
                n += 1;
                if matches!(inst.flow, ControlFlow::End) {
                    break;
                }
                off = inst.next_offset();
            }
            assert!(n >= 5, "{n} instructions");
        }
        assert_ne!(vertex(0), vertex(1));
        assert_ne!(pixel(0), pixel(1));
        assert_eq!(vertex(2).len(), vertex(0).len());
        Ok(())
    }

    /// Both programs lift (default host caps) for every variant to distinct, resource-free SPIR-V with the magic number.
    #[test]
    fn programs_lift_to_resource_free_spirv() -> Result<(), String> {
        let (vcfg, pcfg) = (vertex_cfg_for(HostFloatCaps::default(), TargetCaps::default()), pixel_cfg_for(HostFloatCaps::default(), TargetCaps::default()));
        let mut seen = Vec::new();
        for variant in 0..4 {
            for (code, cfg) in [(vertex(variant), &vcfg), (pixel(variant), &pcfg)] {
                let out = biscuit_lift::lift_program(&code, cfg).map_err(|e| format!("variant {variant}: {e}"))?;
                assert_eq!(out.spirv.first(), Some(&0x0723_0203));
                let b = &out.binding;
                assert!(b.push.is_empty() && b.banks.is_empty() && b.buffers.is_empty() && b.images.is_empty() && b.samplers.is_empty() && b.bda.is_empty());
                seen.push(out.spirv);
            }
        }
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 8, "four vertex and four pixel modules, all different");
        Ok(())
    }
}
