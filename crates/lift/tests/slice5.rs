//! Slice 5 lifting on decoded gfx1030 machine code (spec 15 §2-§3): FP16 ALU and packed 16-bit ops, cube sampling,
//! texel fetch on sampled-only locations, MIMG `a16`, bindless descriptor tables and the refused Slice 9 ops.
//! Every module that lifts is checked by `spirv-val` (vulkan1.3 and vulkan1.4).

mod common;

use biscuit_isa::{ImgOp, Sop1Op, SmemOp, Vop1Op, Vop2Op, Vop3Op, Vop3pOp, VopcOp};
use biscuit_lift::{
    DescSource, DescTable, EntryAbi, ImageDim, ImageKind, LiftConfig, LiftError, LiftOutput, SgprSource, Stage,
    UserSgprBinding, lift_program,
};
use common::asm::{Asm, HALF, Img, ONE, Pk, ic, v};
use common::{R, count, decorated, has_cap, has_mode, ops, validate};

const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const CAP_FLOAT16: u32 = 9;
const CAP_INT16: u32 = 22;

fn lift(name: &str, code: &[u32], cfg: &LiftConfig) -> R<LiftOutput> {
    let out = lift_program(code, cfg)?;
    validate(name, &out.spirv)?;
    Ok(out)
}

fn unsupported(code: &[u32], cfg: &LiftConfig, what: &str) {
    let e = lift_program(code, cfg);
    assert!(matches!(e, Err(LiftError::UnsupportedOp { .. })), "{what}: {e:?}");
}

fn missing(code: &[u32], cfg: &LiftConfig, cap: &str) {
    let e = lift_program(code, cfg);
    assert!(matches!(e, Err(LiftError::MissingCap { cap: got, .. }) if got == cap), "{cap}: {e:?}");
}

fn push(sgpr: u8, offset: u32) -> UserSgprBinding {
    UserSgprBinding { sgpr, source: SgprSource::Push { offset } }
}

/// Compute: `s[0:1]` input pointer, `s[2:3]` output pointer, `s8..s19` an image T# and a sampler S# (push data).
fn compute() -> LiftConfig {
    let sgprs = (0..4u8).chain(8..20).map(|s| push(s, 4 * u32::from(s) + 64));
    LiftConfig { abi: EntryAbi { sgprs: sgprs.collect(), ..EntryAbi::default() }, ..LiftConfig::default() }
}

fn half() -> LiftConfig {
    let mut c = compute();
    c.target.float16 = true;
    c.host.denorm_preserve_f32 = true;
    c
}

/// True when the module declares `OpTypeInt <bits>` / `OpTypeFloat <bits>`.
fn has_type(words: &[u32], opcode: u16, bits: u32) -> bool {
    ops(words).iter().any(|(o, a)| *o == opcode && a.get(1) == Some(&bits))
}

/// `(dim, arrayed, multisampled, sampled)` of every `OpTypeImage`.
fn image_types(words: &[u32]) -> Vec<(u32, u32, u32, u32)> {
    ops(words).iter().filter(|(o, _)| *o == OP_TYPE_IMAGE).map(|(_, a)| (a[2], a[4], a[5], a[6])).collect()
}

/// Scalar FP16 converts, ALU, rounding and compares: only `Float16` is declared, never a 16-bit integer type.
#[test]
fn fp16_scalar() -> R {
    let code = Asm::default()
        .load_input()
        .vop1(Vop1Op::VCvtF16F32, 2, v(1))
        .vop1(Vop1Op::VCvtF32F16, 3, v(2))
        .vop2(Vop2Op::VAddF16, 4, v(2), 2)
        .vop2(Vop2Op::VMulF16, 4, ONE, 4)
        .vop2(Vop2Op::VSubrevF16, 4, HALF, 4)
        .vop2(Vop2Op::VMaxF16, 5, v(2), 4)
        .vop2(Vop2Op::VMinF16, 5, v(5), 4)
        .vop2(Vop2Op::VFmacF16, 5, v(2), 4)
        // `v_fma_f16 v6, v2, v4, v5` with the result in the high half and source 0 from its high half.
        .vop3_only(Vop3Op::VFmaF16, 6, [v(2), v(4), v(5)], 0b1001)
        // `v_add_f16` promoted to VOP3 with `clamp`.
        .vop3(0x100 + u32::from(Vop2Op::VAddF16.raw()), 6, [v(6), v(2), 0], 0, true)
        .vop1(Vop1Op::VFloorF16, 7, v(2))
        .vop1(Vop1Op::VCeilF16, 7, v(7))
        .vop1(Vop1Op::VTruncF16, 7, v(7))
        .vop1(Vop1Op::VRndneF16, 7, v(7))
        .vop1(Vop1Op::VFractF16, 7, v(7))
        .vop2(Vop2Op::VCvtPkrtzF16F32, 8, v(1), 3)
        .vop1(Vop1Op::VCvtF16U16, 10, v(1))
        .vop1(Vop1Op::VCvtF16I16, 10, v(10))
        .vop1(Vop1Op::VCvtU16F16, 11, v(10))
        .vop1(Vop1Op::VCvtI16F16, 11, v(11))
        .vopc(VopcOp::VCmpLtF16, v(2), 4)
        .vop2(Vop2Op::VCndmaskB32, 12, v(5), 6)
        .vopc(VopcOp::VCmpGtI16, v(11), 10)
        .vop2(Vop2Op::VCndmaskB32, 12, v(12), 7)
        .vopc(VopcOp::VCmpGeU16, v(11), 10)
        .vop2(Vop2Op::VCndmaskB32, 12, v(12), 8)
        .vopc(VopcOp::VCmpNltF16, HALF, 4)
        .vop2(Vop2Op::VCndmaskB32, 12, v(12), 3)
        .store(12)
        .done()?;
    let c = half();
    let o = lift("fp16_scalar", &code, &c)?;
    assert!(has_cap(&o.spirv, CAP_FLOAT16) && !has_cap(&o.spirv, CAP_INT16), "Float16 only");
    assert!(!has_cap(&o.spirv, 4433) && !has_cap(&o.spirv, 4435), "no 16-bit storage");
    assert!(has_type(&o.spirv, OP_TYPE_FLOAT, 16) && !has_type(&o.spirv, OP_TYPE_INT, 16));
    // No Float16 float controls: 16-bit denormals are host-divergent and no 16-bit mode is declared.
    assert!(o.binding.float.host_divergent && !o.binding.float.denorm_preserve16);
    let mut ctl = half();
    ctl.target.float16_controls = true;
    let o = lift("fp16_controls", &code, &ctl)?;
    assert!(o.binding.float.denorm_preserve16 && o.binding.float.signed_zero_inf_nan_preserve16);
    assert!(!o.binding.float.host_divergent);
    let modes16 = ops(&o.spirv).iter().filter(|(op, a)| *op == 16 && a.get(2) == Some(&16)).count();
    assert_eq!(modes16, 2, "DenormPreserve 16 and SignedZeroInfNanPreserve 16");
    // A 16-bit flush mode has no host mode: divergent, and `DenormPreserve 16` is not declared.
    ctl.float.denorm16 = 0;
    let o = lift("fp16_flush_mode", &code, &ctl)?;
    assert!(o.binding.float.host_divergent && !o.binding.float.denorm_preserve16);
    assert!(!has_mode(&o.spirv, 4460), "no DenormFlushToZero");
    missing(&code, &compute(), "shaderFloat16");
    Ok(())
}

/// Every `v_pk_*`: float ops with `op_sel`, `op_sel_hi`, `neg_lo`, `neg_hi` and `clamp`; integer ops run in 32-bit
/// arithmetic on extracted halves and need no capability.
#[test]
fn fp16_packed() -> R {
    let all = Pk { op_sel: 0b01, op_sel_hi: 0b10, neg_lo: 0b01, neg_hi: 0b10, clamp: true };
    let hi = Pk { op_sel_hi: 0b111, ..Pk::default() };
    let floats = Asm::default()
        .load_input()
        .vop3p(Vop3pOp::VPkAddF16, 2, [v(1), v(1), 0], all)
        .vop3p(Vop3pOp::VPkMulF16, 3, [v(2), ONE, 0], hi)
        .vop3p(Vop3pOp::VPkMinF16, 4, [v(2), v(3), 0], hi)
        .vop3p(Vop3pOp::VPkMaxF16, 4, [v(4), v(1), 0], hi)
        .vop3p(Vop3pOp::VPkFmaF16, 5, [v(2), v(3), v(4)], hi)
        .store(5)
        .done()?;
    let o = lift("fp16_packed_float", &floats, &half())?;
    assert!(has_cap(&o.spirv, CAP_FLOAT16) && !has_cap(&o.spirv, CAP_INT16));
    missing(&floats, &compute(), "shaderFloat16");
    let ints = [
        Vop3pOp::VPkMulLoU16,
        Vop3pOp::VPkAddI16,
        Vop3pOp::VPkSubI16,
        Vop3pOp::VPkLshlrevB16,
        Vop3pOp::VPkLshrrevB16,
        Vop3pOp::VPkAshrrevI16,
        Vop3pOp::VPkMaxI16,
        Vop3pOp::VPkMinI16,
        Vop3pOp::VPkAddU16,
        Vop3pOp::VPkSubU16,
        Vop3pOp::VPkMaxU16,
        Vop3pOp::VPkMinU16,
    ];
    let mut a = Asm::default();
    a.load_input().vop1(Vop1Op::VMovB32, 2, v(1));
    for op in ints {
        a.vop3p(op, 2, [v(2), v(1), 0], hi);
    }
    let code = a
        .vop3p(Vop3pOp::VPkMadI16, 2, [v(2), v(1), ic(3)], hi)
        .vop3p(Vop3pOp::VPkMadU16, 2, [v(2), v(1), v(2)], Pk { op_sel: 0b100, ..hi })
        .store(2)
        .done()?;
    let o = lift("fp16_packed_int", &code, &compute())?;
    assert!(!has_cap(&o.spirv, CAP_FLOAT16) && !has_cap(&o.spirv, CAP_INT16), "32-bit integer arithmetic");
    Ok(())
}

/// Outside the lifted FP16 surface: dot products, mixed-precision FMA, transcendentals, integer `clamp` / `neg`.
#[test]
fn fp16_refusals() -> R {
    let c = half();
    let hi = Pk { op_sel_hi: 0b111, ..Pk::default() };
    let one = |f: &dyn Fn(&mut Asm)| {
        let mut a = Asm::default();
        a.load_input();
        f(&mut a);
        a.store(1).done()
    };
    let pk = |op: Vop3pOp, m: Pk| {
        one(&move |a| {
            let third = if op.sources() == 3 { v(1) } else { 0 };
            a.vop3p(op, 2, [v(1), v(1), third], m);
        })
    };
    unsupported(&pk(Vop3pOp::VDot2F32F16, hi)?, &c, "v_dot2_f32_f16");
    unsupported(&pk(Vop3pOp::VDot4I32I8, Pk::default())?, &c, "v_dot4_i32_i8");
    unsupported(&pk(Vop3pOp::VFmaMixF32, Pk::default())?, &c, "v_fma_mix_f32");
    unsupported(&pk(Vop3pOp::VPkAddI16, Pk { clamp: true, ..hi })?, &c, "packed integer clamp");
    unsupported(&pk(Vop3pOp::VPkAddU16, Pk { neg_lo: 1, ..hi })?, &c, "packed integer neg");
    for op in [Vop1Op::VRcpF16, Vop1Op::VSqrtF16, Vop1Op::VSinF16, Vop1Op::VFrexpMantF16] {
        let code = one(&move |a| {
            a.vop1(op, 2, v(1));
        })?;
        unsupported(&code, &c, op.mnemonic());
    }
    let ldexp = one(&|a| {
        a.vop2(Vop2Op::VLdexpF16, 2, v(1), 1);
    })?;
    unsupported(&ldexp, &c, "v_ldexp_f16");
    Ok(())
}

/// `v1` = input as a float in `v1..v7` (coordinates, gradients), then one MIMG op and a store of `v<out>`.
fn image_program(op: ImgOp, m: Img, float: bool, out: u32) -> Result<Vec<u32>, String> {
    let mut a = Asm::default();
    a.load_input();
    if float {
        a.vop1(Vop1Op::VCvtF32U32, 1, v(1));
    }
    for r in 2..8 {
        a.vop1(Vop1Op::VMovB32, r, v(1));
    }
    a.mimg(op, 10, 1, 2, m).store(out).done()
}

/// Cube sampling rebuilds the direction from `(s, t, face)`: a `Cube` image, or `CubeArray` when the target has
/// cube arrays; gathers and explicit gradients work; texel access to a cube uses a 2D-array binding of the T#.
#[test]
fn cube_sampling() -> R {
    let cube = Img { dim: 3, sampler: true, ..Img::default() };
    let sample = image_program(ImgOp::ImageSampleLz, cube, true, 10)?;
    let c = compute();
    let o = lift("cube_sample", &sample, &c)?;
    assert_eq!(image_types(&o.spirv), [(3, 0, 0, 1)], "Dim Cube, not arrayed, sampled");
    assert_eq!(o.binding.images[0].dim, ImageDim::Cube);
    let mut arr = compute();
    arr.target.cube_array = true;
    let o = lift("cube_array_sample", &sample, &arr)?;
    assert_eq!(image_types(&o.spirv), [(3, 1, 0, 1)], "Dim Cube, arrayed");
    assert!(has_cap(&o.spirv, 45), "SampledCubeArray");
    assert_eq!(o.binding.images[0].dim, ImageDim::CubeArray);
    for (name, op) in [("grad", ImgOp::ImageSampleD), ("lod", ImgOp::ImageSampleL), ("dref", ImgOp::ImageSampleCLz)] {
        lift(&format!("cube_{name}"), &image_program(op, Img { dmask: 1, ..cube }, true, 10)?, &c)?;
        lift(&format!("cube_array_{name}"), &image_program(op, Img { dmask: 1, ..cube }, true, 10)?, &arr)?;
    }
    lift("cube_gather", &image_program(ImgOp::ImageGather4Lz, Img { dmask: 2, ..cube }, true, 10)?, &c)?;
    let mut ps = compute();
    ps.stage = Stage::Fragment;
    lift("cube_implicit", &image_program(ImgOp::ImageSample, cube, true, 10)?, &ps)?;
    // `image_load` and `image_get_resinfo` on the same cube T#: a second, 2D-array binding read with `OpImageFetch`.
    let texel = Img { dim: 3, ..Img::default() };
    let mut both = Asm::default();
    both.load_input().vop1(Vop1Op::VCvtF32U32, 2, v(1)).vop1(Vop1Op::VMovB32, 3, v(2)).vop1(Vop1Op::VMovB32, 4, v(2));
    let code = both
        .mimg(ImgOp::ImageSampleLz, 10, 2, 2, cube)
        .vop1(Vop1Op::VMovB32, 5, v(1))
        .vop1(Vop1Op::VMovB32, 6, v(1))
        .vop1(Vop1Op::VMovB32, 7, v(1))
        .mimg(ImgOp::ImageLoad, 11, 5, 2, texel)
        .mimg(ImgOp::ImageGetResinfo, 12, 5, 2, texel)
        .vop2(Vop2Op::VXorB32, 10, v(10), 11)
        .vop2(Vop2Op::VXorB32, 10, v(10), 12)
        .store(10)
        .done()?;
    let o = lift("cube_sample_and_fetch", &code, &c)?;
    let dims: Vec<ImageDim> = o.binding.images.iter().map(|i| i.dim).collect();
    assert_eq!(dims, [ImageDim::Cube, ImageDim::D2Array]);
    assert!(o.binding.images.iter().all(|i| i.source == o.binding.images[0].source && i.kind == ImageKind::Sampled));
    assert_eq!(count(&o.spirv, OP_IMAGE_FETCH), 1);
    Ok(())
}

/// A T# the program only loads is a sampled image read with `OpImageFetch` (mip level and MSAA sample included);
/// one it also stores stays a storage image.
#[test]
fn fetch_on_sampled_only_locations() -> R {
    let c = compute();
    let load = image_program(ImgOp::ImageLoad, Img::default(), false, 10)?;
    let o = lift("fetch_load", &load, &c)?;
    assert_eq!(o.binding.images[0].kind, ImageKind::Sampled);
    assert_eq!((count(&o.spirv, OP_IMAGE_FETCH), count(&o.spirv, OP_IMAGE_READ)), (1, 0));
    assert!(!has_cap(&o.spirv, 55), "no StorageImageReadWithoutFormat");
    // `image_load_mip`: the level is the `Lod` image operand (mask 2).
    let o = lift("fetch_load_mip", &image_program(ImgOp::ImageLoadMip, Img::default(), false, 10)?, &c)?;
    let fetch = ops(&o.spirv).into_iter().find(|(op, _)| *op == OP_IMAGE_FETCH).map(|(_, a)| a.to_vec());
    assert_eq!(fetch.as_ref().and_then(|a| a.get(4)), Some(&2), "{fetch:?}");
    // 2D MSAA: the fragment index is the `Sample` operand (mask 0x40).
    let o = lift("fetch_load_msaa", &image_program(ImgOp::ImageLoad, Img { dim: 6, ..Img::default() }, false, 10)?, &c)?;
    let fetch = ops(&o.spirv).into_iter().find(|(op, _)| *op == OP_IMAGE_FETCH).map(|(_, a)| a.to_vec());
    assert_eq!(fetch.as_ref().and_then(|a| a.get(4)), Some(&0x40), "{fetch:?}");
    assert_eq!(image_types(&o.spirv), [(1, 0, 1, 1)]);
    // Load and store through one T#: a storage image, read with `OpImageRead`.
    let stored = |op: ImgOp| {
        let mut a = Asm::default();
        a.load_input();
        for r in 2..8 {
            a.vop1(Vop1Op::VMovB32, r, v(1));
        }
        a.mimg(op, 10, 1, 2, Img::default()).mimg(ImgOp::ImageStore, 10, 1, 2, Img::default()).store(10).done()
    };
    let o = lift("fetch_load_store", &stored(ImgOp::ImageLoad)?, &c)?;
    assert_eq!(o.binding.images[0].kind, ImageKind::Storage);
    assert_eq!((count(&o.spirv, OP_IMAGE_FETCH), count(&o.spirv, OP_IMAGE_READ), count(&o.spirv, OP_IMAGE_WRITE)), (0, 1, 1));
    let e = lift_program(&stored(ImgOp::ImageLoadMip)?, &c);
    assert!(matches!(e, Err(LiftError::UnsupportedOp { op: "image_load_mip on a storage image", .. })), "{e:?}");
    Ok(())
}

/// MIMG `a16`: texel coordinates and the mip are 16-bit halves (no capability); sample coordinates, lod and bias are
/// binary16 halves converted to F32 (`Float16`).
#[test]
fn mimg_a16() -> R {
    let a16 = Img { a16: true, ..Img::default() };
    let c = compute();
    for (name, op) in [("load", ImgOp::ImageLoad), ("load_mip", ImgOp::ImageLoadMip), ("resinfo", ImgOp::ImageGetResinfo)] {
        let o = lift(&format!("a16_{name}"), &image_program(op, a16, false, 10)?, &c)?;
        assert!(!has_cap(&o.spirv, CAP_FLOAT16) && !has_cap(&o.spirv, CAP_INT16), "{name}");
    }
    let a3 = Img { dim: 2, ..a16 };
    lift("a16_load_3d", &image_program(ImgOp::ImageLoad, a3, false, 10)?, &c)?;
    let sampled = Img { sampler: true, ..a16 };
    let h = half();
    for (name, op) in [("lz", ImgOp::ImageSampleLz), ("l", ImgOp::ImageSampleL), ("d", ImgOp::ImageSampleD)] {
        let code = image_program(op, sampled, true, 10)?;
        let o = lift(&format!("a16_sample_{name}"), &code, &h)?;
        assert!(has_cap(&o.spirv, CAP_FLOAT16) && !has_cap(&o.spirv, CAP_INT16), "{name}");
        missing(&code, &c, "shaderFloat16");
    }
    let mut ps = half();
    ps.stage = Stage::Fragment;
    for (name, op) in [("implicit", ImgOp::ImageSample), ("b", ImgOp::ImageSampleB), ("c_b", ImgOp::ImageSampleCB)] {
        lift(&format!("a16_sample_{name}"), &image_program(op, Img { dmask: 1, ..sampled }, true, 10)?, &ps)?;
    }
    // 16-bit gradients stay refused.
    unsupported(&image_program(ImgOp::ImageSampleDG16, sampled, true, 10)?, &h, "image_sample_d_g16");
    Ok(())
}

/// Bindless: `s[0:1]` = bank 0, `s[2:3]` = output pointer, `s6` / `s7` run-time byte offsets into the bank.
fn bindless() -> LiftConfig {
    let mut sgprs = vec![UserSgprBinding { sgpr: 0, source: SgprSource::BankAddress { bank: 0 } }];
    sgprs.extend([push(2, 64), push(3, 68), push(6, 72), push(7, 76)]);
    let mut c = LiftConfig { abi: EntryAbi { sgprs, ..EntryAbi::default() }, ..LiftConfig::default() };
    c.target.nonuniform_indexing = true;
    c.tables = vec![
        DescTable { bank: 0, offset: 64, stride: 32, len: 8 },
        DescTable { bank: 0, offset: 512, stride: 16, len: 4 },
    ];
    c
}

/// A T# and an S# loaded at run-time bank offsets index declared tables: sized array bindings, guarded element
/// indices, `NonUniform` decorations, no runtime descriptor array.
#[test]
fn bindless_tables() -> R {
    let code = Asm::default()
        .vop1(Vop1Op::VMovB32, 9, ic(0))
        .smem(SmemOp::SLoadDwordx8, 8, 0, 64, Some(6))
        .smem(SmemOp::SLoadDwordx4, 16, 0, 512, Some(7))
        .vop1(Vop1Op::VMovB32, 1, HALF)
        .vop1(Vop1Op::VMovB32, 2, HALF)
        .mimg(ImgOp::ImageSampleLz, 10, 1, 2, Img { sampler: true, ..Img::default() })
        .vop1(Vop1Op::VMovB32, 1, ic(3))
        .vop1(Vop1Op::VMovB32, 2, ic(4))
        .mimg(ImgOp::ImageLoad, 14, 1, 2, Img::default())
        .mimg(ImgOp::ImageStore, 14, 1, 2, Img::default())
        .mimg(ImgOp::ImageGetResinfo, 18, 1, 2, Img::default())
        .vop2(Vop2Op::VXorB32, 10, v(10), 14)
        .vop2(Vop2Op::VXorB32, 10, v(10), 18)
        .store(10)
        .done()?;
    let c = bindless();
    let o = lift("bindless", &code, &c)?;
    let table = DescSource::Bank { bank: 0, offset: 64 };
    let images: Vec<_> = o.binding.images.iter().map(|i| (i.source, i.kind, i.count, i.stride)).collect();
    assert_eq!(images, [(table, ImageKind::Sampled, 8, 32), (table, ImageKind::Storage, 8, 32)]);
    let s = &o.binding.samplers;
    assert_eq!((s.len(), s[0].source, s[0].count, s[0].stride), (1, DescSource::Bank { bank: 0, offset: 512 }, 4, 16));
    assert!(decorated(&o.spirv, 5300) >= 8, "NonUniform on index, access chain, load and sampled image");
    for cap in [5301, 5307, 5309, 29, 31] {
        assert!(has_cap(&o.spirv, cap), "capability {cap}");
    }
    assert!(!has_cap(&o.spirv, 5302), "no RuntimeDescriptorArray");
    assert_eq!(count(&o.spirv, OP_TYPE_RUNTIME_ARRAY), 0);
    // Deterministic, like every lift.
    assert_eq!(lift_program(&code, &c)?, o);
    let mut none = bindless();
    none.target.nonuniform_indexing = false;
    missing(&code, &none, "shaderSampledImageArrayNonUniformIndexing");
    let mut untabled = bindless();
    untabled.tables.clear();
    let e = lift_program(&code, &untabled);
    assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{e:?}");
    // A table too narrow for the descriptor is not a table for it.
    let mut narrow = bindless();
    narrow.tables[0].stride = 16;
    let e = lift_program(&code, &narrow);
    assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{e:?}");
    Ok(())
}

/// AMD driver idioms met by `oracle gfx-diff` on the iGPU: `v_mad_u32_u24` / `v_mad_i32_i24`,
/// `v_cvt_f32_ubyte0..3` and `v_cube{id,sc,tc,ma}_f32` lift; a PAL 32-bit descriptor-table pointer (a declared bank
/// address's low dword beside the `s_getpc_b64` high dword, null `soffset`) is a static image binding, and the bank
/// read only for that T# leaves no bank binding and no push field behind.
#[test]
fn driver_idioms() -> R {
    let mut a = Asm::default();
    a.load_input()
        .vop3_only(Vop3Op::VMadU32U24, 2, [v(1), v(1), v(1)], 0)
        .vop3_only(Vop3Op::VMadI32I24, 2, [v(2), v(1), v(2)], 0);
    let bytes = [Vop1Op::VCvtF32Ubyte0, Vop1Op::VCvtF32Ubyte1, Vop1Op::VCvtF32Ubyte2, Vop1Op::VCvtF32Ubyte3];
    let cube = [Vop3Op::VCubeidF32, Vop3Op::VCubescF32, Vop3Op::VCubetcF32, Vop3Op::VCubemaF32];
    for (k, op) in (3..).zip(bytes) {
        a.vop1(op, k, v(2));
    }
    for (k, op) in (7..).zip(cube) {
        a.vop3_only(op, k, [v(3), v(4), v(5)], 0);
    }
    for k in 3..11 {
        a.vop2(Vop2Op::VXorB32, 2, v(k), 2);
    }
    let alu = a.store(2).done()?;
    lift("driver_alu", &alu, &compute())?;

    let code = Asm::default()
        .load_input()
        .sop1(Sop1Op::SGetpcB64, 6, ic(0))
        .sop1(Sop1Op::SMovB32, 5, 7)
        .smem(SmemOp::SLoadDwordx8, 8, 4, 0, None)
        .vop1(Vop1Op::VMovB32, 10, ic(1))
        .vop1(Vop1Op::VMovB32, 11, ic(2))
        .mimg(ImgOp::ImageLoad, 12, 10, 2, Img::default())
        .store(12)
        .done()?;
    let mut sgprs: Vec<_> = (0..4u8).map(|s| push(s, 64 + 4 * u32::from(s))).collect();
    sgprs.push(UserSgprBinding { sgpr: 4, source: SgprSource::BankAddress { bank: 0 } });
    let c = LiftConfig { abi: EntryAbi { sgprs, ..EntryAbi::default() }, ..LiftConfig::default() };
    let o = lift("pal_table_pointer", &code, &c)?;
    let images: Vec<_> = o.binding.images.iter().map(|i| (i.source, i.count)).collect();
    assert_eq!(images, [(DescSource::Bank { bank: 0, offset: 0 }, 1)]);
    assert!(o.binding.banks.is_empty(), "{:?}", o.binding.banks);
    assert!(o.binding.push.iter().all(|f| (64..80).contains(&f.offset)), "{:?}", o.binding.push);
    Ok(())
}

/// `image_bvh*_intersect_ray` decode since Slice 5 but are not lifted until Slice 9.
#[test]
fn bvh_refused() -> R {
    let bvh = Img { dim: 0, r128: true, unorm: true, ..Img::default() };
    for op in [ImgOp::ImageBvhIntersectRay, ImgOp::ImageBvh64IntersectRay] {
        let code = Asm::default().mimg(op, 20, 1, 2, bvh).done()?;
        let e = lift_program(&code, &compute());
        assert!(matches!(e, Err(LiftError::UnsupportedOp { op: name, .. }) if name == op.mnemonic()), "{e:?}");
    }
    Ok(())
}
