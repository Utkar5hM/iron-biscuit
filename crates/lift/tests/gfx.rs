//! Slice 5 graphics lifting on decoded gfx1030 machine code (spec 15 §3): the one-lane wave model, vertex exports,
//! VINTRP linkage, pixel exports, kills and helper lanes, `s_wqm`, derivatives and tessellation-control LDS.
//! Every module that lifts is checked by `spirv-val` (vulkan1.3 and vulkan1.4).

mod common;

use biscuit_isa::{DsOp, MaskWidth, Sop1Op, Sop2Op, SopcOp, SoppOp, VintrpOp, Vop1Op, Vop2Op, VopcOp};
use biscuit_lift::{
    BaryMode, EntryAbi, ImageSampledType, LiftConfig, LiftError, LiftOutput, ParamLink, PosSlot, SgprSource, Stage,
    StageIo, UserSgprBinding, UserVgprBinding, VgprSource, WaveStrategy, lift_program,
};
use common::asm::{Asm, EXEC, LIT, ONE, VCC, ic, quad, v};
use common::{R, count, decorated, has_builtin, has_cap, has_mode, validate};

const OP_KILL: u16 = 252;
const OP_TERMINATE: u16 = 4416;
const OP_DEMOTE: u16 = 5380;
const OP_F_NEGATE: u16 = 127;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_BALLOT: u16 = 339;
/// `exp` flags.
const DONE: u32 = 1;
const COMPR: u32 = 2;
const VM: u32 = 4;
/// `exp` targets.
const MRT0: u32 = 0;
const MRTZ: u32 = 8;
const NULL: u32 = 9;
const POS0: u32 = 12;
const PRIM: u32 = 20;
const PARAM0: u32 = 32;

fn lift(name: &str, code: &[u32], cfg: &LiftConfig) -> R<LiftOutput> {
    let out = lift_program(code, cfg)?;
    validate(name, &out.spirv)?;
    Ok(out)
}

fn unsupported(code: &[u32], cfg: &LiftConfig, what: &str) {
    let e = lift_program(code, cfg);
    assert!(matches!(e, Err(LiftError::UnsupportedOp { .. })), "{what}: {e:?}");
}

fn wave_refused(code: &[u32], cfg: &LiftConfig, what: &str) {
    let e = lift_program(code, cfg);
    assert!(matches!(e, Err(LiftError::UnsupportedGraphicsWaveOp { .. })), "{what}: {e:?}");
}

fn vgpr(n: u8, source: VgprSource) -> UserVgprBinding {
    UserVgprBinding { vgpr: n, source }
}

fn bary(n: u8, mode: BaryMode) -> [UserVgprBinding; 2] {
    [vgpr(n, VgprSource::Bary { mode, axis: 0 }), vgpr(n + 1, VgprSource::Bary { mode, axis: 1 })]
}

/// Vertex stage: `v0` = vertex index, `v1` = instance index, `s4` = `wave` (a wave-info word).
fn vertex(wave: SgprSource) -> LiftConfig {
    LiftConfig {
        stage: Stage::Vertex,
        abi: EntryAbi {
            sgprs: vec![UserSgprBinding { sgpr: 4, source: wave }],
            vgprs: vec![vgpr(0, VgprSource::VertexIndex), vgpr(1, VgprSource::InstanceIndex)],
            ..EntryAbi::default()
        },
        io: StageIo {
            links: vec![ParamLink { attr: 0, slot: 0, flat: false }, ParamLink { attr: 1, slot: 1, flat: true }],
            ..StageIo::default()
        },
        ..LiftConfig::default()
    }
}

/// Pixel stage: `v0:1` perspective-centre barycentrics, `v2:3` linear-centroid, `v4` = `FragCoord.x`; `attr0` and
/// `attr2` smooth, `attr1` flat, `attr5` the constant `(1,1,1,1)`; `mrt0` float, `mrt1` uint, `mrt2` sint.
fn pixel() -> LiftConfig {
    let mut vgprs = bary(0, BaryMode::PerspCenter).to_vec();
    vgprs.extend(bary(2, BaryMode::LinearCentroid));
    vgprs.push(vgpr(4, VgprSource::FragCoord { axis: 0 }));
    let mut mrt = [None; 8];
    mrt[..3].copy_from_slice(&[ImageSampledType::Float, ImageSampledType::Uint, ImageSampledType::Sint].map(Some));
    LiftConfig {
        stage: Stage::Fragment,
        abi: EntryAbi { vgprs, ..EntryAbi::default() },
        io: StageIo {
            links: vec![
                ParamLink { attr: 0, slot: 0, flat: false },
                ParamLink { attr: 1, slot: 1, flat: true },
                ParamLink { attr: 2, slot: 2, flat: false },
            ],
            defaults: vec![(5, 3)],
            mrt,
            ..StageIo::default()
        },
        ..LiftConfig::default()
    }
}

/// `v<d> = attr<attr>.<chan>` interpolated with the pair at `v<i>`, `v<i + 1>`.
fn interp(a: &mut Asm, d: u32, i: u32, attr: u32, chan: u32) -> &mut Asm {
    a.vintrp(VintrpOp::VInterpP1F32, d, i, attr, chan).vintrp(VintrpOp::VInterpP2F32, d, i + 1, attr, chan)
}

/// Vertex shader: position from the indices, one smooth and one flat parameter; lifted one lane per invocation at
/// both wave widths, whatever the strategy, with no host subgroup.
#[test]
fn vertex_outputs() -> R {
    let code = Asm::default()
        .vop1(Vop1Op::VCvtF32U32, 2, v(0))
        .vop1(Vop1Op::VCvtF32U32, 3, v(1))
        .vop1(Vop1Op::VMovB32, 4, ONE)
        .sopp(SoppOp::SSendmsg)
        .exp(POS0, 0xF, [2, 3, 4, 4], DONE)
        .exp(PARAM0, 0x7, [2, 3, 4, 0], 0)
        .exp(PARAM0 + 1, 0xF, [0, 1, 0, 1], DONE)
        .done()?;
    for (wave, strategy) in [
        (MaskWidth::Wave32, WaveStrategy::Native32),
        (MaskWidth::Wave32, WaveStrategy::Native64),
        (MaskWidth::Wave64, WaveStrategy::Native64),
        (MaskWidth::Wave64, WaveStrategy::Paired64),
    ] {
        let c = LiftConfig { wave, strategy, ..vertex(SgprSource::Const(0)) };
        let o = lift(&format!("vs_outputs_{wave:?}_{strategy:?}"), &code, &c)?;
        assert_eq!(o.binding.required_subgroup_size, None);
        assert_eq!(o.binding.local_size, [1, 1, 1]);
        assert!(has_builtin(&o.spirv, 0) && has_builtin(&o.spirv, 42) && has_builtin(&o.spirv, 43), "builtins");
        assert_eq!(decorated(&o.spirv, 30), 2, "two parameter locations");
        assert_eq!(count(&o.spirv, OP_BALLOT), 0);
        assert!(!has_cap(&o.spirv, 61), "GroupNonUniform in a graphics stage");
    }
    // `s_sendmsg` has no meaning outside the vertex stages; the same strategy pair is still refused for compute.
    let mut c = vertex(SgprSource::Const(0));
    c.stage = Stage::Compute;
    c.abi.vgprs.clear();
    unsupported(&Asm::default().sopp(SoppOp::SSendmsg).done()?, &c, "s_sendmsg in compute");
    Ok(())
}

/// `exp pos1..3` follow the declared slots: point size, clip and cull distances by mask rank.
#[test]
fn vertex_position_slots() -> R {
    let mut c = vertex(SgprSource::Const(0));
    c.io.pos = [PosSlot::Position, PosSlot::PointSize, PosSlot::ClipCull { first: 0 }, PosSlot::Unused];
    (c.io.clip_mask, c.io.cull_mask) = (0b0011, 0b0100);
    let body = |pos1_en: u32, last: u32| {
        Asm::default()
            .vop1(Vop1Op::VCvtF32U32, 2, v(0))
            .exp(POS0, 0xF, [2, 2, 2, 2], 0)
            .exp(POS0 + 1, pos1_en, [2, 2, 0, 0], 0)
            .exp(last, 0xF, [2, 2, 2, 2], DONE)
            .done()
    };
    let code = body(1, POS0 + 2)?;
    let e = lift_program(&code, &c);
    assert!(matches!(e, Err(LiftError::MissingCap { cap: "shaderClipDistance", .. })), "{e:?}");
    c.target.clip_cull_distance = true;
    let o = lift("vs_clip_cull", &code, &c)?;
    assert!(has_builtin(&o.spirv, 1) && has_builtin(&o.spirv, 3) && has_builtin(&o.spirv, 4), "builtins");
    assert!(has_cap(&o.spirv, 32) && has_cap(&o.spirv, 33), "ClipDistance / CullDistance");
    unsupported(&body(3, POS0 + 2)?, &c, "point size with a second component");
    unsupported(&body(1, POS0 + 3)?, &c, "undeclared position slot");
    Ok(())
}

/// Export rules: no `compr` on positions, no repeated target on a path, nothing after `done`, no pixel target or
/// valid mask in a vertex shader; exports on disjoint paths are fine.
#[test]
fn vertex_export_rules() -> R {
    let c = vertex(SgprSource::Const(0));
    let mov = |a: &mut Asm| {
        a.vop1(Vop1Op::VMovB32, 2, ONE);
    };
    let one = |f: &dyn Fn(&mut Asm)| -> Result<Vec<u32>, String> {
        let mut a = Asm::default();
        mov(&mut a);
        f(&mut a);
        a.done()
    };
    let exports = |list: &[(u32, u32)]| {
        one(&|a| {
            for (target, flags) in list {
                a.exp(*target, 0xF, [2; 4], *flags);
            }
        })
    };
    unsupported(&exports(&[(POS0, DONE | COMPR)])?, &c, "compr on pos");
    unsupported(&exports(&[(POS0, 0), (POS0, DONE)])?, &c, "pos0 twice");
    unsupported(&exports(&[(PARAM0, DONE), (PARAM0 + 1, 0)])?, &c, "after done");
    unsupported(&exports(&[(MRT0, DONE)])?, &c, "mrt in a vertex shader");
    unsupported(&exports(&[(POS0, DONE | VM)])?, &c, "vm in a vertex shader");
    let mut both = Asm::default();
    mov(&mut both);
    let branches = both
        .sopc(SopcOp::SCmpEqU32, 4, ic(0))
        .br(SoppOp::SCbranchScc1, "other")
        .exp(POS0, 0xF, [2; 4], DONE)
        .br(SoppOp::SBranch, "end")
        .label("other")
        .exp(POS0, 0x3, [2; 4], DONE)
        .label("end")
        .done()?;
    lift("vs_export_two_paths", &branches, &vertex(SgprSource::Push { offset: 32 }))?;
    Ok(())
}

/// The NGG primitive export of a one-vertex wave: dead when the declared wave-info constant clears EXEC, refused
/// when it could run.
#[test]
fn vertex_prim_export_dead_or_refused() -> R {
    let code = Asm::default()
        .vop1(Vop1Op::VMovB32, 2, ONE)
        .sop1(Sop1Op::SMovB32, 20, EXEC)
        .sop1(Sop1Op::SMovB32, EXEC, 4)
        .exp(PRIM, 0x1, [0, 0, 0, 0], DONE)
        .sop1(Sop1Op::SMovB32, EXEC, 20)
        .exp(POS0, 0xF, [2; 4], DONE)
        .done()?;
    let o = lift("vs_prim_dead", &code, &vertex(SgprSource::Const(0)))?;
    assert!(has_builtin(&o.spirv, 0));
    // A set bit 0 (the lane itself) keeps it live; an unknown wave-info word cannot prove it dead.
    for wave in [SgprSource::Const(1), SgprSource::Const(3), SgprSource::Push { offset: 32 }] {
        let e = lift_program(&code, &vertex(wave));
        assert!(matches!(e, Err(LiftError::UnsupportedOp { op: "exp prim", .. })), "{wave:?}: {e:?}");
    }
    // A constant mask contributes its bit 0: 2 is "lane 1 only", so lane 0 is off.
    lift("vs_prim_dead_bit0", &code, &vertex(SgprSource::Const(2)))?;
    Ok(())
}

/// VINTRP linkage: interleaved `p1` / `p2` pairs, a linear-centroid pair, a flat `mov p0`, a default constant; the
/// valid-mask export demotes helper lanes and never kills.
#[test]
fn pixel_interpolation_and_export() -> R {
    let mut a = Asm::default();
    a.vintrp(VintrpOp::VInterpP1F32, 8, 0, 0, 0)
        .vintrp(VintrpOp::VInterpP1F32, 9, 0, 0, 1)
        .vintrp(VintrpOp::VInterpP2F32, 8, 1, 0, 0)
        .vintrp(VintrpOp::VInterpP2F32, 9, 1, 0, 1);
    interp(&mut a, 10, 2, 2, 2).vintrp(VintrpOp::VInterpMovF32, 11, 2, 1, 3);
    interp(&mut a, 12, 0, 5, 3);
    let code = a.vop2(Vop2Op::VAddF32, 11, v(11), 12).exp(MRT0, 0xF, [8, 9, 10, 11], DONE | VM).done()?;
    for wave in [MaskWidth::Wave32, MaskWidth::Wave64] {
        let o = lift(&format!("ps_interp_{wave:?}"), &code, &LiftConfig { wave, ..pixel() })?;
        assert_eq!(decorated(&o.spirv, 30), 4, "three inputs and one colour target");
        assert_eq!((decorated(&o.spirv, 13), decorated(&o.spirv, 16), decorated(&o.spirv, 14)), (1, 1, 1));
        assert!(has_builtin(&o.spirv, 23), "launch EXEC is !HelperInvocation");
        assert_eq!(count(&o.spirv, OP_DEMOTE), 1);
        assert_eq!(count(&o.spirv, OP_KILL) + count(&o.spirv, OP_TERMINATE), 0, "never OpKill");
        assert_eq!(o.binding.required_subgroup_size, None);
    }
    // `Sample` interpolation needs the feature.
    let mut c = pixel();
    c.abi.vgprs = bary(0, BaryMode::PerspSample).to_vec();
    let mut s = Asm::default();
    let sample = interp(&mut s, 8, 0, 0, 0).exp(MRT0, 0xF, [8; 4], DONE | VM).done()?;
    let e = lift_program(&sample, &c);
    assert!(matches!(e, Err(LiftError::MissingCap { cap: "sampleRateShading", .. })), "{e:?}");
    c.target.sample_rate_shading = true;
    let o = lift("ps_interp_sample", &sample, &c)?;
    assert!(decorated(&o.spirv, 17) == 1 && has_cap(&o.spirv, 35));
    Ok(())
}

/// Fail-closed VINTRP: unpaired `p1` / `p2`, a foreign or swapped barycentric, two modes on one location, `p0` on a
/// smooth link, `p10`, an unlinked attribute, and VINTRP outside the pixel stage.
#[test]
fn pixel_interpolation_refusals() -> R {
    let c = pixel();
    let export = |a: &mut Asm| a.exp(MRT0, 0xF, [8; 4], DONE | VM).done();
    let p1 = VintrpOp::VInterpP1F32;
    let p2 = VintrpOp::VInterpP2F32;
    let mov = VintrpOp::VInterpMovF32;
    unsupported(&export(Asm::default().vintrp(p2, 8, 1, 0, 0))?, &c, "p2 without p1");
    unsupported(&export(Asm::default().vintrp(p1, 8, 0, 0, 0))?, &c, "p1 without p2");
    unsupported(&export(Asm::default().vintrp(p1, 8, 0, 0, 0).vintrp(p2, 8, 3, 0, 0))?, &c, "j of another pair");
    unsupported(&export(Asm::default().vintrp(p1, 8, 1, 0, 0).vintrp(p2, 8, 0, 0, 0))?, &c, "swapped pair");
    unsupported(&export(Asm::default().vintrp(p1, 8, 0, 0, 0).vintrp(p2, 8, 1, 0, 1))?, &c, "channel mismatch");
    unsupported(&export(Asm::default().vintrp(p1, 8, 4, 0, 0).vintrp(p2, 8, 1, 0, 0))?, &c, "i is not a barycentric");
    let mut two = Asm::default();
    interp(&mut two, 8, 0, 0, 0);
    interp(&mut two, 9, 2, 0, 1);
    unsupported(&two.exp(MRT0, 0xF, [8, 9, 8, 9], DONE | VM).done()?, &c, "two modes on one location");
    unsupported(&export(Asm::default().vintrp(mov, 8, 2, 0, 0))?, &c, "p0 on a smooth link");
    unsupported(&export(Asm::default().vintrp(mov, 8, 0, 1, 0))?, &c, "p10");
    let mut unlinked = Asm::default();
    let e = lift_program(&export(interp(&mut unlinked, 8, 0, 7, 0))?, &c);
    assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{e:?}");
    let mut vs = vertex(SgprSource::Const(0));
    vs.abi.vgprs.clear();
    unsupported(&Asm::default().vintrp(mov, 8, 2, 1, 0).done()?, &vs, "VINTRP in a vertex shader");
    // A barycentric source outside the pixel stage is refused at entry.
    vs.abi.vgprs = bary(0, BaryMode::PerspCenter).to_vec();
    unsupported(&Asm::default().done()?, &vs, "barycentric in a vertex shader");
    Ok(())
}

/// Colour targets of every component type, `compr` halves, depth / sample mask / stencil, and `exp null`.
#[test]
fn pixel_targets() -> R {
    let mut c = pixel();
    let body = |z_en: u32| {
        Asm::default()
            .vop1(Vop1Op::VMovB32, 8, LIT)
            .lit(0x3C00_BC00)
            .vop1(Vop1Op::VMovB32, 9, v(4))
            .exp(MRT0, 0xF, [8, 9, 0, 0], COMPR)
            .exp(MRT0 + 1, 0x7, [8, 9, 0, 0], COMPR)
            .exp(MRT0 + 2, 0xF, [8, 9, 0, 0], COMPR)
            .exp(MRTZ, z_en, [9, 8, 8, 0], DONE | VM)
            .done()
    };
    let code = body(0b101)?;
    let e = lift_program(&code, &c);
    assert!(matches!(e, Err(LiftError::MissingCap { cap: "shaderFloat16", .. })), "{e:?}");
    c.target.float16 = true;
    let o = lift("ps_targets", &code, &c)?;
    assert!(has_builtin(&o.spirv, 22) && has_builtin(&o.spirv, 20), "FragDepth and SampleMask");
    assert!(has_mode(&o.spirv, 12), "DepthReplacing");
    assert!(has_cap(&o.spirv, 9) && !has_cap(&o.spirv, 22), "Float16 without Int16");
    let stencil = body(0b111)?;
    let e = lift_program(&stencil, &c);
    assert!(matches!(e, Err(LiftError::MissingCap { cap: "VK_EXT_shader_stencil_export", .. })), "{e:?}");
    c.target.stencil_export = true;
    let o = lift("ps_stencil", &stencil, &c)?;
    assert!(has_builtin(&o.spirv, 5014) && has_mode(&o.spirv, 5027));
    unsupported(&body(0b1001)?, &c, "mrtz component 3");
    unsupported(&Asm::default().exp(MRT0 + 3, 0xF, [4; 4], DONE | VM).done()?, &c, "undeclared colour target");
    unsupported(&Asm::default().exp(POS0, 0xF, [4; 4], DONE).done()?, &c, "position from a pixel shader");
    let o = lift("ps_null", &Asm::default().exp(NULL, 0, [0; 4], DONE | VM).done()?, &c)?;
    assert_eq!(count(&o.spirv, OP_DEMOTE), 1);
    Ok(())
}

/// `v8 = attr0.x` in whole-quad mode, `v11 = fetch(A) - fetch(B)`, back to exact mode, export.
fn derivative(fetches: impl FnOnce(&mut Asm), wqm: bool) -> Result<Vec<u32>, String> {
    let mut a = Asm::default();
    if wqm {
        a.sop1(Sop1Op::SMovB32, 20, EXEC).sop1(Sop1Op::SWqmB32, EXEC, EXEC);
    }
    interp(&mut a, 8, 0, 0, 0);
    fetches(&mut a);
    if wqm {
        a.sop2(Sop2Op::SAndB32, EXEC, EXEC, 20);
    }
    a.exp(MRT0, 0xF, [11; 4], DONE | VM).done()
}

/// Two `v_mov_b32_dpp` fetches and a `v_sub_f32`.
fn two_movs(pa: [u32; 4], pb: [u32; 4]) -> impl FnOnce(&mut Asm) {
    move |a| {
        a.vop1_dpp(Vop1Op::VMovB32, 9, 8, quad(pa))
            .vop1_dpp(Vop1Op::VMovB32, 10, 8, quad(pb))
            .vop2(Vop2Op::VSubF32, 11, v(9), 10);
    }
}

/// Quad-permute subtractions become fine / coarse derivatives (negated when swapped), in every instruction shape.
#[test]
fn pixel_derivatives() -> R {
    let c = pixel();
    let table = [
        ([1, 1, 3, 3], [0, 0, 2, 2], 210),
        ([2, 3, 2, 3], [0, 1, 0, 1], 211),
        ([1, 1, 1, 1], [0, 0, 0, 0], 213),
        ([2, 2, 2, 2], [0, 0, 0, 0], 214),
    ];
    for (pa, pb, opcode) in table {
        let o = lift(&format!("ps_deriv_{opcode}"), &derivative(two_movs(pa, pb), true)?, &c)?;
        assert_eq!((count(&o.spirv, opcode), count(&o.spirv, OP_F_NEGATE)), (1, 0), "{opcode}");
        assert!(has_cap(&o.spirv, 51), "DerivativeControl");
        let o = lift(&format!("ps_deriv_neg_{opcode}"), &derivative(two_movs(pb, pa), true)?, &c)?;
        assert_eq!((count(&o.spirv, opcode), count(&o.spirv, OP_F_NEGATE)), (1, 1), "{opcode} negated");
    }
    // The fetch folded into the subtraction, and the equal DPP8 lane select.
    let folded = derivative(
        |a| {
            a.vop1_dpp(Vop1Op::VMovB32, 10, 8, quad([0, 0, 2, 2])).vop2_dpp(Vop2Op::VSubF32, 11, 8, 10, quad([1, 1, 3, 3]));
        },
        true,
    )?;
    assert_eq!(count(&lift("ps_deriv_folded", &folded, &c)?.spirv, 210), 1);
    let dpp8 = derivative(
        |a| {
            a.vop1_dpp8(Vop1Op::VMovB32, 9, 8, [2, 3, 2, 3, 6, 7, 6, 7], true)
                .vop1_dpp8(Vop1Op::VMovB32, 10, 8, [0, 1, 0, 1, 4, 5, 4, 5], false)
                .vop2(Vop2Op::VSubF32, 11, v(9), 10);
        },
        true,
    )?;
    assert_eq!(count(&lift("ps_deriv_dpp8", &dpp8, &c)?.spirv, 211), 1);
    // Refused: outside whole-quad mode, a pair outside the table, a lone fetch, a row shift, a DPP8 that is not a
    // quad permutation, and any DPP in a vertex shader.
    wave_refused(&derivative(two_movs([1, 1, 3, 3], [0, 0, 2, 2]), false)?, &c, "derivative in exact mode");
    wave_refused(&derivative(two_movs([3, 3, 3, 3], [0, 0, 0, 0]), true)?, &c, "unknown pair");
    let lone = |ctrl: u32| {
        derivative(
            move |a| {
                a.vop1_dpp(Vop1Op::VMovB32, 11, 8, ctrl);
            },
            true,
        )
    };
    wave_refused(&lone(quad([1, 1, 3, 3]))?, &c, "lone fetch");
    wave_refused(&lone(0x101)?, &c, "row shift");
    let odd = derivative(
        |a| {
            a.vop1_dpp8(Vop1Op::VMovB32, 11, 8, [1, 0, 3, 2, 4, 5, 6, 7], true);
        },
        true,
    )?;
    wave_refused(&odd, &c, "dpp8 lane select");
    let mut vs = vertex(SgprSource::Const(0));
    vs.abi.vgprs.clear();
    let dpp = Asm::default().vop1(Vop1Op::VMovB32, 8, ONE).vop1_dpp(Vop1Op::VMovB32, 9, 8, quad([1, 1, 3, 3])).done()?;
    wave_refused(&dpp, &vs, "dpp in a vertex shader");
    Ok(())
}

/// Kill in whole-quad mode: the live mask is narrowed, EXEC returns to it before the export, and the export demotes.
/// `s_wqm` of a mask narrowed by control flow, or in a stage without quads, is refused.
#[test]
fn pixel_kill_and_wqm() -> R {
    let c = pixel();
    let mut a = Asm::default();
    a.sop1(Sop1Op::SMovB32, 20, EXEC).sop1(Sop1Op::SWqmB32, EXEC, EXEC);
    let kill = interp(&mut a, 8, 0, 0, 0)
        .vopc(VopcOp::VCmpLtF32, ic(0), 8)
        .sop2(Sop2Op::SAndn2B32, 20, 20, VCC)
        .sop2(Sop2Op::SAndB32, EXEC, EXEC, 20)
        .exp(MRT0, 0xF, [8; 4], DONE | VM)
        .done()?;
    let o = lift("ps_kill", &kill, &c)?;
    assert_eq!(count(&o.spirv, OP_DEMOTE), 1);
    assert_eq!(count(&o.spirv, OP_KILL) + count(&o.spirv, OP_TERMINATE) + count(&o.spirv, OP_BALLOT), 0);
    let mut b = Asm::default();
    b.sop1(Sop1Op::SMovB64, 20, EXEC).sop1(Sop1Op::SWqmB64, EXEC, EXEC);
    let kill64 = interp(&mut b, 8, 0, 0, 0)
        .vopc(VopcOp::VCmpLtF32, ic(0), 8)
        .sop2(Sop2Op::SAndn2B64, 20, 20, VCC)
        .sop2(Sop2Op::SAndB64, EXEC, EXEC, 20)
        .exp(MRT0, 0xF, [8; 4], DONE | VM)
        .done()?;
    lift("ps_kill_wave64", &kill64, &LiftConfig { wave: MaskWidth::Wave64, ..pixel() })?;
    // Narrowed by an `if`, widened, then restored: lanes outside the `if` would wrongly run the body.
    let narrowed = Asm::default()
        .vopc(VopcOp::VCmpLtF32, ic(0), 4)
        .sop1(Sop1Op::SAndSaveexecB32, 22, VCC)
        .sop1(Sop1Op::SWqmB32, EXEC, EXEC)
        .vop1(Vop1Op::VMovB32, 8, ONE)
        .sop2(Sop2Op::SOrB32, EXEC, EXEC, 22)
        .exp(MRT0, 0xF, [8; 4], DONE | VM)
        .done()?;
    wave_refused(&narrowed, &c, "s_wqm of a control-flow mask");
    // The mask is a number there: there are no quads to widen to.
    let wqm = Asm::default().sop1(Sop1Op::SWqmB32, EXEC, EXEC).done()?;
    let mut vs = vertex(SgprSource::Const(0));
    vs.abi.vgprs.clear();
    wave_refused(&wqm, &vs, "s_wqm in a vertex shader");
    unsupported(&wqm, &LiftConfig::default(), "s_wqm in compute");
    Ok(())
}

/// AMD driver pixel idioms met by `oracle gfx-diff` on the iGPU:
/// - the kill early-out (`s_cbranch_scc1` past `exec = 0; exp mrt0 off done vm; s_endpgm 1`) takes the live side on
///   every lane, and the live side may overwrite a barycentric register under its `s_wqm` EXEC;
/// - a waterfall loop (`v_readfirstlane` / `v_cmpx_eq` / `s_andn2_wrexec` / `s_cbranch_execnz`) runs once per lane
///   with the lane's own value; one that reads another value's first lane is refused.
#[test]
fn pixel_driver_idioms() -> R {
    let c = pixel();
    let mut a = Asm::default();
    a.sop1(Sop1Op::SMovB32, 20, EXEC)
        .vop1(Vop1Op::VCvtU32F32, 5, v(4))
        .vop2(Vop2Op::VAndB32, 5, ic(1), 5)
        .vopc(VopcOp::VCmpEqU32, ic(0), 5)
        .sop2(Sop2Op::SAndn2B32, 20, 20, VCC)
        .br(SoppOp::SCbranchScc1, "live")
        .sop1(Sop1Op::SMovB32, EXEC, ic(0))
        .exp(MRT0, 0, [0; 4], DONE | VM)
        // `s_endpgm 1`.
        .lit(0xBF81_0001)
        .label("live")
        .sop1(Sop1Op::SWqmB32, 22, 20)
        .sop2(Sop2Op::SAndB32, EXEC, EXEC, 22);
    let early = interp(&mut a, 0, 0, 0, 0).sop1(Sop1Op::SMovB32, EXEC, 20).exp(MRT0, 0xF, [0; 4], DONE | VM).done()?;
    let o = lift("ps_kill_early_out", &early, &c)?;
    assert_eq!(count(&o.spirv, OP_BALLOT), 0);

    let waterfall = |first: u32| {
        Asm::default()
            .vop1(Vop1Op::VCvtU32F32, 5, v(4))
            .vop2(Vop2Op::VAndB32, 5, ic(3), 5)
            .sop1(Sop1Op::SMovB32, 20, EXEC)
            .sop1(Sop1Op::SMovB32, 21, EXEC)
            .label("loop")
            .vop1(Vop1Op::VReadfirstlaneB32, 8, v(5))
            .vopc(VopcOp::VCmpxEqU32, 8, 5)
            .vop1(Vop1Op::VReadfirstlaneB32, 9, first)
            .vop1(Vop1Op::VMovB32, 6, 9)
            .sop1(Sop1Op::SAndn2WrexecB32, 21, 21)
            .br(SoppOp::SCbranchExecnz, "loop")
            .sop1(Sop1Op::SMovB32, EXEC, 20)
            .vop1(Vop1Op::VCvtF32U32, 6, v(6))
            .exp(MRT0, 0xF, [6; 4], DONE | VM)
            .done()
    };
    let o = lift("ps_waterfall", &waterfall(v(5))?, &c)?;
    assert_eq!(count(&o.spirv, OP_BALLOT), 0);
    wave_refused(&waterfall(v(4))?, &c, "waterfall reading another value's first lane");
    Ok(())
}

/// Tessellation control: `v0` = invocation id, `s4` a push dword, 64 bytes of patch LDS.
fn hull() -> LiftConfig {
    LiftConfig {
        stage: Stage::TessControl,
        abi: EntryAbi {
            sgprs: vec![UserSgprBinding { sgpr: 4, source: SgprSource::Push { offset: 32 } }],
            vgprs: vec![vgpr(0, VgprSource::InvocationId)],
            lds_bytes: 64,
            ..EntryAbi::default()
        },
        ..LiftConfig::default()
    }
}

/// `v1 = 4 * invocation`; `lds[v1] = v0`.
fn hull_write(a: &mut Asm) -> &mut Asm {
    a.vop2(Vop2Op::VLshlrevB32, 1, ic(2), 0).ds(DsOp::DsWriteB32, 0, 1, [0, 0], [0, 0])
}

/// Patch-shared LDS is a `Patch` output; a barrier separates a neighbour's read from the writes; own reads need none.
#[test]
fn tess_control_lds() -> R {
    let c = hull();
    let mut a = Asm::default();
    let code = hull_write(&mut a)
        .sopp(SoppOp::SBarrier)
        .vop1(Vop1Op::VMovB32, 3, ic(0))
        .ds(DsOp::DsReadB32, 2, 3, [0, 0], [0, 0])
        .ds(DsOp::DsWriteB32, 0, 1, [2, 0], [32, 0])
        .done()?;
    for wave in [MaskWidth::Wave32, MaskWidth::Wave64] {
        let o = lift(&format!("tcs_lds_{wave:?}"), &code, &LiftConfig { wave, ..hull() })?;
        assert_eq!(decorated(&o.spirv, 15), 1, "one Patch output");
        assert_eq!(count(&o.spirv, OP_CONTROL_BARRIER), 1);
        assert!(has_builtin(&o.spirv, 8), "InvocationId");
        assert_eq!(o.binding.lds_bytes, 64);
    }
    // The value read is stored back to this invocation's own slot so the read is live and race-free.
    let mut own = Asm::default();
    let own_code = hull_write(&mut own)
        .ds(DsOp::DsReadB32, 2, 1, [0, 0], [0, 0])
        .ds(DsOp::DsWriteB32, 0, 1, [2, 0], [0, 0])
        .done()?;
    lift("tcs_lds_own_read", &own_code, &c)?;
    // A later may-aliasing store in the same barrier phase can race with an earlier read from another invocation.
    let mut war = Asm::default();
    let war_code = war
        .vop2(Vop2Op::VLshlrevB32, 1, ic(2), 0)
        .vop1(Vop1Op::VMovB32, 3, ic(0))
        .ds(DsOp::DsReadB32, 2, 3, [0, 0], [0, 0])
        .ds(DsOp::DsWriteB32, 0, 1, [2, 0], [0, 0])
        .done()?;
    unsupported(&war_code, &c, "read before may-aliasing write without a barrier");
    let mut other = Asm::default();
    let cross = hull_write(&mut other)
        .vop1(Vop1Op::VMovB32, 3, ic(0))
        .ds(DsOp::DsReadB32, 2, 3, [0, 0], [0, 0])
        .ds(DsOp::DsWriteB32, 0, 1, [2, 0], [32, 0])
        .done()?;
    unsupported(&cross, &c, "cross-lane read without a barrier");
    let mut atomic = Asm::default();
    unsupported(&hull_write(&mut atomic).ds(DsOp::DsAddU32, 0, 1, [0, 0], [0, 0]).done()?, &c, "LDS atomic");
    let mut branch = Asm::default();
    let divergent = hull_write(&mut branch)
        .sopc(SopcOp::SCmpEqU32, 4, ic(0))
        .br(SoppOp::SCbranchScc1, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .done()?;
    let e = lift_program(&divergent, &c);
    assert!(matches!(e, Err(LiftError::DivergentBarrier { .. })), "{e:?}");
    // 31 vec4s are 124 components: over the 120 the target guarantees.
    let mut big = hull();
    big.abi.lds_bytes = 16 * 31;
    let mut w = Asm::default();
    let e = lift_program(&hull_write(&mut w).done()?, &big);
    let cap = "maxTessellationControlPerPatchOutputComponents";
    assert!(matches!(e, Err(LiftError::MissingCap { cap: got, .. }) if got == cap), "{e:?}");
    big.target.max_patch_components = 124;
    let mut w = Asm::default();
    lift("tcs_lds_124", &hull_write(&mut w).done()?, &big)?;
    Ok(())
}

/// Spec 15 §4: the lift is a pure function of (code, config); two lifts in one process give identical words even
/// though every `HashMap` inside gets a fresh seed.
#[test]
fn graphics_lifts_are_deterministic() -> R {
    let mut a = Asm::default();
    a.sop1(Sop1Op::SMovB32, 20, EXEC).sop1(Sop1Op::SWqmB32, EXEC, EXEC);
    interp(&mut a, 8, 0, 0, 0);
    interp(&mut a, 12, 2, 2, 1);
    two_movs([1, 1, 3, 3], [0, 0, 2, 2])(&mut a);
    let ps = a
        .vopc(VopcOp::VCmpLtF32, ic(0), 12)
        .sop2(Sop2Op::SAndn2B32, 20, 20, VCC)
        .sop2(Sop2Op::SAndB32, EXEC, EXEC, 20)
        .exp(MRT0, 0xF, [8, 12, 11, 11], DONE | VM)
        .done()?;
    let first = lift_program(&ps, &pixel())?;
    for _ in 0..8 {
        assert_eq!(lift_program(&ps, &pixel())?, first);
    }
    Ok(())
}
