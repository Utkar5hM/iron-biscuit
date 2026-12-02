//! Per-format decode and print tests for the gfx1030 decoder, Wave32 and Wave64.
//!
//! Words are assembled from the field layouts in `bits.rs` (themselves checked against AMD's XML); a few well-known
//! LLVM encodings (`s_mov_b32 s0, s1` = `0xBE800301`, `s_load_dwordx4` = `F4080002 FA000010`, ...) are pinned verbatim.

use biscuit_isa::*;

const W32: Gfx1030 = Gfx1030 { wave: MaskWidth::Wave32 };
const W64: Gfx1030 = Gfx1030 { wave: MaskWidth::Wave64 };

fn dec(d: &Gfx1030, words: &[u32]) -> Result<Inst, DecodeError> {
    d.decode_one(words, 0)
}

/// Disassembly text, or `ERR <error>`.
fn text(d: &Gfx1030, words: &[u32]) -> String {
    match dec(d, words) {
        Ok(i) => i.display(d.wave).to_string(),
        Err(e) => format!("ERR {e}"),
    }
}

fn sop1(op: Sop1Op, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | u32::from(op.raw()) << 8 | ssrc0
}
fn sop2(op: Sop2Op, sdst: u32, s0: u32, s1: u32) -> u32 {
    0x8000_0000 | u32::from(op.raw()) << 23 | sdst << 16 | s1 << 8 | s0
}
fn sopc(op: SopcOp, s0: u32, s1: u32) -> u32 {
    0xBF00_0000 | u32::from(op.raw()) << 16 | s1 << 8 | s0
}
fn sopk(op: SopkOp, sdst: u32, imm: u32) -> u32 {
    0xB000_0000 | u32::from(op.raw()) << 23 | sdst << 16 | imm
}
fn sopp(op: SoppOp, imm: u32) -> u32 {
    0xBF80_0000 | u32::from(op.raw()) << 16 | imm
}
fn vop1(op: Vop1Op, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | u32::from(op.raw()) << 9 | src0
}
fn vop2(op: Vop2Op, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    u32::from(op.raw()) << 25 | vdst << 17 | vsrc1 << 9 | src0
}
fn vopc(op: VopcOp, vsrc1: u32, src0: u32) -> u32 {
    0x7C00_0000 | u32::from(op.raw()) << 17 | vsrc1 << 9 | src0
}
/// VOP3 words from a full 10-bit opcode; `w0_low` holds vdst/abs/sdst/op_sel/clamp bits.
fn vop3(op: u32, w0_low: u32, s0: u32, s1: u32, s2: u32, omod: u32, neg: u32) -> [u32; 2] {
    [0x35 << 26 | op << 16 | w0_low, s0 | s1 << 9 | s2 << 18 | omod << 27 | neg << 29]
}
const V: u32 = 256;
const CLAMP: u32 = 1 << 15;

#[test]
fn sop1_sop2_sopc_sopk() {
    assert_eq!(sop1(Sop1Op::SMovB32, 0, 1), 0xBE80_0301);
    assert_eq!(text(&W32, &[0xBE80_0301]), "s_mov_b32 s0, s1");
    assert_eq!(text(&W32, &[sop1(Sop1Op::SMovB64, 2, 4)]), "s_mov_b64 s[2:3], s[4:5]");
    assert_eq!(text(&W64, &[sop1(Sop1Op::SMovB64, 126, 106)]), "s_mov_b64 exec, vcc");
    assert_eq!(text(&W32, &[sop1(Sop1Op::SMovB32, 126, 106)]), "s_mov_b32 exec_lo, vcc_lo");
    assert_eq!(text(&W32, &[sop1(Sop1Op::SMovB32, 0, 255), 0x1234_5678]), "s_mov_b32 s0, 0x12345678");
    assert_eq!(dec(&W32, &[sop1(Sop1Op::SMovB32, 0, 255), 7]).map(|i| i.dwords), Ok(2));
    assert_eq!(text(&W32, &[sop1(Sop1Op::SMovB32, 0, 255)]), "ERR 0x0: truncated, needs 2 dwords");
    // An unused source field may hold inline 0 (128): the driver encodes `s_getpc_b64` so [M].
    assert_eq!(text(&W32, &[sop1(Sop1Op::SGetpcB64, 6, 128)]), "s_getpc_b64 s[6:7]");
    assert!(matches!(dec(&W32, &[sop1(Sop1Op::SGetpcB64, 6, 129)]), Err(DecodeError::ReservedField { .. })));
    // Inline constants.
    assert_eq!(text(&W32, &[sop1(Sop1Op::SMovB32, 0, 128 + 64)]), "s_mov_b32 s0, 64");
    assert_eq!(text(&W32, &[sop1(Sop1Op::SMovB32, 0, 192 + 16)]), "s_mov_b32 s0, -16");
    assert_eq!(text(&W32, &[sop1(Sop1Op::SMovB32, 0, 242)]), "s_mov_b32 s0, 1.0");
    // Saveexec: implicit EXEC read+write and SCC write, operand width follows the opcode suffix.
    let i = dec(&W32, &[sop1(Sop1Op::SAndSaveexecB32, 4, 5)]);
    assert!(i.as_ref().is_ok_and(|i| i.implicit.contains(Implicit::READ_EXEC.with(Implicit::WRITE_EXEC))));
    assert_eq!(text(&W64, &[sop1(Sop1Op::SAndSaveexecB64, 4, 106)]), "s_and_saveexec_b64 s[4:5], vcc");
    // Indirect branches.
    assert_eq!(dec(&W32, &[sop1(Sop1Op::SSetpcB64, 0, 2)]).map(|i| i.flow), Ok(ControlFlow::Indirect));
    // SOP2 with SCC effects.
    assert_eq!(sop2(Sop2Op::SAddU32, 0, 1, 2), 0x8000_0201);
    assert_eq!(text(&W32, &[0x8000_0201]), "s_add_u32 s0, s1, s2");
    let i = dec(&W32, &[0x8000_0201]);
    assert!(i.is_ok_and(|i| i.implicit == Implicit::WRITE_SCC));
    assert!(dec(&W32, &[sop2(Sop2Op::SAddcU32, 0, 1, 2)]).is_ok_and(|i| i.implicit == Implicit::READ_SCC.with(Implicit::WRITE_SCC)));
    assert_eq!(text(&W64, &[sop2(Sop2Op::SAndB64, 126, 126, 2)]), "s_and_b64 exec, exec, s[2:3]");
    assert_eq!(text(&W32, &[sop2(Sop2Op::SAndB32, 126, 126, 2)]), "s_and_b32 exec_lo, exec_lo, s2");
    assert_eq!(text(&W32, &[sop2(Sop2Op::SMulI32, 0, 255, 255), 9]), "s_mul_i32 s0, 0x9, 0x9");
    assert_eq!(text(&W32, &[sop2(Sop2Op::SLshlB64, 0, 2, 4)]), "s_lshl_b64 s[0:1], s[2:3], s4");
    // SOPC writes SCC only.
    assert_eq!(text(&W32, &[sopc(SopcOp::SCmpEqU32, 0, 1)]), "s_cmp_eq_u32 s0, s1");
    assert!(dec(&W32, &[sopc(SopcOp::SCmpEqU32, 0, 1)]).is_ok_and(|i| i.dst.is_empty() && i.implicit == Implicit::WRITE_SCC));
    // SOPK.
    assert_eq!(sopk(SopkOp::SMovkI32, 0, 0x1234), 0xB000_1234);
    assert_eq!(text(&W32, &[0xB000_1234]), "s_movk_i32 s0, 0x1234");
    assert_eq!(text(&W32, &[sopk(SopkOp::SCmpkEqI32, 3, 0xFFFF)]), "s_cmpk_eq_i32 s3, 0xffff");
    assert_eq!(text(&W32, &[sopk(SopkOp::SGetregB32, 1, 0x1801)]), "s_getreg_b32 s1, hwreg(1, 0, 4)");
    assert_eq!(
        text(&W32, &[sopk(SopkOp::SSetregImm32B32, 0, 0x0001), 0xDEAD_BEEF]),
        "s_setreg_imm32_b32 hwreg(1, 0, 1), 0xdeadbeef"
    );
    assert_eq!(dec(&W32, &[sopk(SopkOp::SSetregImm32B32, 0, 1), 5]).map(|i| i.dwords), Ok(2));
    assert_eq!(dec(&W32, &[sopk(SopkOp::SCallB64, 0, 1)]).map(|i| i.flow), Ok(ControlFlow::Indirect));
}

#[test]
fn sopp_ops() {
    assert_eq!(text(&W32, &[0xBF81_0000]), "s_endpgm");
    assert_eq!(text(&W32, &[sopp(SoppOp::SNop, 3)]), "s_nop 3");
    assert_eq!(text(&W32, &[sopp(SoppOp::SBarrier, 0)]), "s_barrier");
    assert_eq!(text(&W32, &[0xBF8C_C07F]), "s_waitcnt lgkmcnt(0)");
    assert_eq!(text(&W32, &[sopp(SoppOp::SWaitcnt, 0)]), "s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)");
    assert_eq!(dec(&W32, &[sopp(SoppOp::SEndpgm, 0)]).map(|i| i.flow), Ok(ControlFlow::End));
    // A branch to itself: simm16 = -1 dword from the next instruction.
    assert_eq!(
        dec(&W32, &[sopp(SoppOp::SBranch, 0xFFFF)]).map(|i| i.flow),
        Ok(ControlFlow::Jump { target: 0 })
    );
    let code = [sopp(SoppOp::SCbranchVccz, 1), sopp(SoppOp::SNop, 0), sopp(SoppOp::SEndpgm, 0)];
    let i = dec(&W64, &code);
    assert!(i.as_ref().is_ok_and(|i| i.flow == ControlFlow::CondJump { cond: BranchCond::Vccz, target: 8 }));
    assert!(i.is_ok_and(|i| i.implicit == Implicit::READ_VCC));
    assert_eq!(text(&W32, &code), "s_cbranch_vccz 1");
    assert!(dec(&W32, &[sopp(SoppOp::SCbranchScc1, 0), 0]).is_ok_and(|i| i.implicit == Implicit::READ_SCC));
    assert!(dec(&W32, &[sopp(SoppOp::SCbranchExecnz, 0), 0]).is_ok_and(|i| i.implicit == Implicit::READ_EXEC));
    assert_eq!(dec(&W32, &[sopp(SoppOp::SCodeEnd, 0)]).map(|i| i.flow), Ok(ControlFlow::Indirect));
    // `s_endpgm` takes an optional immediate (driver pixel-shader early-out `s_endpgm 1` [M; B LLVM]).
    assert_eq!(dec(&W32, &[sopp(SoppOp::SEndpgm, 1)]).map(|i| i.flow), Ok(ControlFlow::End));
    assert_eq!(text(&W32, &[sopp(SoppOp::SEndpgm, 1)]), "s_endpgm 1");
    // Other ops without an immediate must carry zero.
    assert!(matches!(dec(&W32, &[sopp(SoppOp::SBarrier, 1)]), Err(DecodeError::ReservedField { .. })));
}

#[test]
fn vop_e32() {
    assert_eq!(vop1(Vop1Op::VMovB32, 0, V + 1), 0x7E00_0301);
    assert_eq!(text(&W32, &[0x7E00_0301]), "v_mov_b32_e32 v0, v1");
    assert_eq!(vop2(Vop2Op::VAddF32, 0, 2, V + 1), 0x0600_0501);
    assert_eq!(text(&W32, &[0x0600_0501]), "v_add_f32_e32 v0, v1, v2");
    assert_eq!(text(&W32, &[vop2(Vop2Op::VAddF32, 5, 2, 255), 0x3F80_0000]), "v_add_f32_e32 v5, 0x3f800000, v2");
    assert_eq!(text(&W32, &[vop1(Vop1Op::VMovB32, 0, 255), 0xFFFF_FFFF]), "v_mov_b32_e32 v0, 0xffffffff");
    // 64-bit operands.
    assert_eq!(text(&W32, &[vop2(Vop2Op::VAddF32, 0, 2, 128 + 5)]), "v_add_f32_e32 v0, 5, v2");
    assert_eq!(text(&W32, &[vop1(Vop1Op::VCvtF64F32, 2, V + 1)]), "v_cvt_f64_f32_e32 v[2:3], v1");
    assert_eq!(text(&W32, &[vop1(Vop1Op::VCvtF32F64, 2, V + 4)]), "v_cvt_f32_f64_e32 v2, v[4:5]");
    // Literal-carrying VOP2 ops: fmaak (K last) and fmamk (K in the middle).
    assert_eq!(
        text(&W32, &[vop2(Vop2Op::VFmaakF32, 0, 2, V + 1), 0x4000_0000]),
        "v_fmaak_f32_e32 v0, v1, v2, 0x40000000"
    );
    assert_eq!(
        text(&W32, &[vop2(Vop2Op::VFmamkF32, 0, 2, V + 1), 0x4000_0000]),
        "v_fmamk_f32_e32 v0, v1, 0x40000000, v2"
    );
    // `src` stays in field order [src0, vsrc1, K]; only the printer reorders.
    let mk = dec(&W32, &[vop2(Vop2Op::VFmamkF32, 0, 2, V + 1), 0x4000_0000]);
    assert_eq!(mk.map(|i| i.src.to_vec()), Ok(vec![SrcOperand::Reg(RegRange { reg: Reg::Vgpr(1), dwords: 1 }), SrcOperand::Reg(RegRange { reg: Reg::Vgpr(2), dwords: 1 }), SrcOperand::Literal32(0x4000_0000)]));
    assert_eq!(dec(&W32, &[vop2(Vop2Op::VFmaakF32, 0, 2, V + 1), 1]).map(|i| i.dwords), Ok(2));
    assert_eq!(text(&W32, &[vop2(Vop2Op::VFmaakF32, 0, 2, V + 1)]), "ERR 0x0: truncated, needs 2 dwords");
    assert_eq!(text(&W32, &[vop2(Vop2Op::VFmaakF16, 0, 2, V + 1), 0x3C00]), "v_fmaak_f16_e32 v0, v1, v2, 0x3c00");
    // VOPC writes VCC (named by wave); v_cmpx writes EXEC.
    assert_eq!(vopc(VopcOp::VCmpEqU32, 2, V + 1), 0x7D84_0501);
    assert_eq!(text(&W32, &[0x7D84_0501]), "v_cmp_eq_u32_e32 vcc_lo, v1, v2");
    assert_eq!(text(&W64, &[0x7D84_0501]), "v_cmp_eq_u32_e32 vcc, v1, v2");
    assert!(dec(&W32, &[0x7D84_0501]).is_ok_and(|i| i.dst.is_empty() && i.implicit == Implicit::WRITE_VCC));
    assert_eq!(text(&W32, &[vopc(VopcOp::VCmpxLtF32, 2, V + 1)]), "v_cmpx_lt_f32_e32 v1, v2");
    assert!(dec(&W32, &[vopc(VopcOp::VCmpxLtF32, 2, V + 1)]).is_ok_and(|i| i.implicit == Implicit::WRITE_EXEC));
    // v_cndmask reads VCC; v_add_co_ci writes and reads it.
    assert_eq!(text(&W32, &[vop2(Vop2Op::VCndmaskB32, 0, 2, V + 1)]), "v_cndmask_b32_e32 v0, v1, v2, vcc_lo");
    assert_eq!(text(&W64, &[vop2(Vop2Op::VCndmaskB32, 0, 2, V + 1)]), "v_cndmask_b32_e32 v0, v1, v2, vcc");
    assert_eq!(
        text(&W64, &[vop2(Vop2Op::VAddCoCiU32, 0, 2, V + 1)]),
        "v_add_co_ci_u32_e32 v0, vcc, v1, v2, vcc"
    );
    assert!(dec(&W64, &[vop2(Vop2Op::VAddCoCiU32, 0, 2, V + 1)])
        .is_ok_and(|i| i.implicit == Implicit::READ_VCC.with(Implicit::WRITE_VCC)));
    // v_readfirstlane writes an SGPR through the vdst field; its source must be a VGPR.
    assert_eq!(text(&W32, &[vop1(Vop1Op::VReadfirstlaneB32, 7, V + 3)]), "v_readfirstlane_b32_e32 s7, v3");
    assert!(matches!(dec(&W32, &[vop1(Vop1Op::VReadfirstlaneB32, 7, 3)]), Err(DecodeError::UnsupportedOperand { .. })));
    // v_swap writes both registers.
    assert!(dec(&W32, &[vop1(Vop1Op::VSwapB32, 1, V + 2)]).is_ok_and(|i| i.dst.len() == 2));
    // v_nop takes no operands.
    assert_eq!(text(&W32, &[vop1(Vop1Op::VNop, 0, 0)]), "v_nop_e32");
    assert!(matches!(dec(&W32, &[vop1(Vop1Op::VNop, 3, 0)]), Err(DecodeError::ReservedField { .. })));
}

#[test]
fn vop3_forms() {
    let fma = Vop3Op::VFmaF32.raw().into();
    let w = vop3(fma, 0, V + 1, V + 2, V + 3, 0, 0);
    assert_eq!(text(&W32, &w), "v_fma_f32 v0, v1, v2, v3");
    // abs / neg / clamp / omod.
    let w = vop3(fma, 4 | 0b011 << 8 | CLAMP, V + 1, V + 2, V + 3, 2, 0b101);
    assert_eq!(text(&W32, &w), "v_fma_f32 v4, -|v1|, |v2|, -v3 clamp mul:4");
    assert_eq!(
        dec(&W32, &w).map(|i| i.mods),
        Ok(Modifiers::Vop(VopModifiers { abs: 3, neg: 5, clamp: true, omod: Omod::Mul4, op_sel: 0 }))
    );
    // op_sel is decoded (the lifter refuses non-zero).
    let w = vop3(fma, 0b0110 << 11, V + 1, V + 2, V + 3, 0, 0);
    assert_eq!(text(&W32, &w), "v_fma_f32 v0, v1, v2, v3 op_sel:[0,1,1,0]");
    // Promoted VOP2 keeps its base opcode with the VOP3 encoding.
    let w = vop3(0x100 + u32::from(Vop2Op::VAddF32.raw()), 1, V + 2, V + 3, 0, 0, 0);
    assert_eq!(text(&W32, &w), "v_add_f32_e64 v1, v2, v3");
    assert!(dec(&W32, &w).is_ok_and(|i| i.encoding == Encoding::Vop3 && i.op == Opcode::Vop2(Vop2Op::VAddF32)));
    let w = vop3(0x180 + u32::from(Vop1Op::VMovB32.raw()), 0, 255, 0, 0, 0, 0);
    assert_eq!(text(&W32, &[w[0], w[1], 0xCAFE_F00D]), "v_mov_b32_e64 v0, 0xcafef00d");
    assert_eq!(dec(&W32, &[w[0], w[1], 0xCAFE_F00D]).map(|i| i.dwords), Ok(3));
    assert_eq!(text(&W32, &w), "ERR 0x0: truncated, needs 3 dwords");
    // VOP3 literals on a three-source op, shared by two sources.
    let w = vop3(fma, 0, 255, V + 2, 255, 0, 0);
    assert_eq!(text(&W32, &[w[0], w[1], 0x1234]), "v_fma_f32 v0, 0x1234, v2, 0x1234");
    // VOP3 compare: scalar destination sized by wave.
    let cmp = u32::from(VopcOp::VCmpLtF32.raw());
    let w = vop3(cmp, 4, V + 1, V + 2, 0, 0, 0);
    assert_eq!(text(&W32, &w), "v_cmp_lt_f32_e64 s4, v1, v2");
    assert_eq!(text(&W64, &w), "v_cmp_lt_f32_e64 s[4:5], v1, v2");
    assert_eq!(text(&W64, &vop3(cmp, 5, V + 1, V + 2, 0, 0, 0)), "ERR 0x0: unsupported operand code 5");
    assert_eq!(text(&W64, &vop3(cmp, 106, V + 1, V + 2, 0, 0, 0)), "v_cmp_lt_f32_e64 vcc, v1, v2");
    assert_eq!(text(&W32, &vop3(cmp, 106, V + 1, V + 2, 0, 0, 0)), "v_cmp_lt_f32_e64 vcc_lo, v1, v2");
    // v_cmpx: EXEC is implicit.
    let w = vop3(u32::from(VopcOp::VCmpxLtF32.raw()), 0, V + 1, V + 2, 0, 0, 0);
    assert_eq!(text(&W32, &w), "v_cmpx_lt_f32_e64 v1, v2");
    assert!(dec(&W32, &w).is_ok_and(|i| i.implicit == Implicit::WRITE_EXEC && i.dst.is_empty()));
    // VOP3B: vdst plus a wave-sized scalar destination; carry-in is a mask source.
    let co = 0x100 + u32::from(Vop2Op::VAddCoCiU32.raw());
    let w = vop3(co, 2 | 8 << 8, V + 1, V + 2, 12, 0, 0);
    assert_eq!(text(&W32, &w), "v_add_co_ci_u32_e64 v2, s8, v1, v2, s12");
    assert_eq!(text(&W64, &w), "v_add_co_ci_u32_e64 v2, s[8:9], v1, v2, s[12:13]");
    assert!(matches!(dec(&W64, &vop3(co, 2 | 8 << 8, V + 1, V + 2, 13, 0, 0)), Err(DecodeError::UnsupportedOperand { .. })));
    let w = vop3(u32::from(Vop3Op::VAddCoU32.raw()), 1 | 106 << 8, V + 2, V + 3, 0, 0, 0);
    assert_eq!(text(&W64, &w), "v_add_co_u32 v1, vcc, v2, v3");
    assert!(dec(&W32, &w).is_ok_and(|i| i.dst.len() == 2 && i.mods == Modifiers::Vop(VopModifiers::default())));
    // v_cndmask e64 takes its mask from src2.
    let w = vop3(0x100 + u32::from(Vop2Op::VCndmaskB32.raw()), 0, V + 1, V + 2, 106, 0, 0);
    assert_eq!(text(&W64, &w), "v_cndmask_b32_e64 v0, v1, v2, vcc");
    // Unused source fields and modifier bits for absent sources are reserved.
    assert!(dec(&W32, &vop3(fma, 0, V + 1, V + 2, 0, 0, 0)).is_ok());
    let mov = 0x180 + u32::from(Vop1Op::VMovB32.raw());
    assert!(matches!(dec(&W32, &vop3(mov, 0, V + 1, 1, 0, 0, 0)), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &vop3(mov, 0, V + 1, 0, 0, 0, 0b010)), Err(DecodeError::ReservedField { .. })));
    // Interpolation ops are VINTRP family.
    assert_eq!(
        dec(&W32, &vop3(0x200, 0, 0, 0, 0, 0, 0)),
        Err(DecodeError::UnsupportedEncoding { offset: 0, encoding: Encoding::Vintrp })
    );
    // 64-bit VOP3 ops and their operand widths.
    let w = vop3(u32::from(Vop3Op::VAddF64.raw()), 2, V + 4, V + 6, 0, 0, 0);
    assert_eq!(text(&W32, &w), "v_add_f64 v[2:3], v[4:5], v[6:7]");
    // v_readlane writes an SGPR; v_writelane reads one.
    let w = vop3(u32::from(Vop3Op::VReadlaneB32.raw()), 3, V + 1, 4, 0, 0, 0);
    assert_eq!(text(&W32, &w), "v_readlane_b32 s3, v1, s4");
}

#[test]
fn smem() {
    assert_eq!(text(&W32, &[0xF408_0002, 0xFA00_0010]), "s_load_dwordx4 s[0:3], s[4:5], 0x10");
    let d = dec(&W32, &[0xF408_0002, 0xFA00_0010]);
    assert!(d.as_ref().is_ok_and(|i| i.dwords == 2 && i.dst.len() == 1 && i.src.len() == 1));
    assert_eq!(
        d.map(|i| i.mods),
        Ok(Modifiers::Smem(SmemModifiers { offset: SmemOffset { imm: 16, sgpr: None }, glc: false, dlc: false }))
    );
    let load = |op: SmemOp, sdata: u32, sbase: u32| 0xF400_0000 | u32::from(op.raw()) << 18 | sdata << 6 | sbase;
    // SGPR offset, plus an immediate, plus flags.
    let w = [load(SmemOp::SLoadDword, 1, 1) | 1 << 16 | 1 << 14, 5 << 25 | 0x20];
    assert_eq!(text(&W32, &w), "s_load_dword s1, s[2:3], s5 offset:0x20 glc dlc");
    // Negative immediate offsets (21-bit signed).
    assert_eq!(dec(&W32, &[load(SmemOp::SLoadDword, 0, 0), 125 << 25 | 0x1F_FFFF]).map(|i| i.mods), {
        Ok(Modifiers::Smem(SmemModifiers { offset: SmemOffset { imm: -1, sgpr: None }, glc: false, dlc: false }))
    });
    assert_eq!(text(&W32, &[load(SmemOp::SBufferLoadDword, 4, 2), 125 << 25 | 4]), "s_buffer_load_dword s4, s[4:7], 0x4");
    assert_eq!(text(&W64, &[load(SmemOp::SLoadDwordx16, 16, 0), 125 << 25]), "s_load_dwordx16 s[16:31], s[0:1], 0x0");
    assert_eq!(text(&W32, &[load(SmemOp::SMemtime, 2, 0), 125 << 25]), "s_memtime s[2:3]");
    assert_eq!(text(&W32, &[load(SmemOp::SDcacheInv, 0, 0), 125 << 25]), "s_dcache_inv");
    // Misaligned buffer base (odd pair index), unaligned destination, reserved bits, TTMP offset.
    assert!(matches!(dec(&W32, &[load(SmemOp::SBufferLoadDword, 0, 1), 125 << 25]), Err(DecodeError::UnsupportedOperand { .. })));
    assert!(matches!(dec(&W32, &[load(SmemOp::SLoadDwordx4, 2, 0), 125 << 25]), Err(DecodeError::UnsupportedOperand { .. })));
    assert!(matches!(dec(&W32, &[load(SmemOp::SLoadDword, 0, 0) | 1 << 13, 125 << 25]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[load(SmemOp::SLoadDword, 0, 0), 125 << 25 | 1 << 21]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[load(SmemOp::SLoadDword, 0, 0), 108 << 25]), Err(DecodeError::UnsupportedOperand { .. })));
    assert!(matches!(dec(&W32, &[load(SmemOp::SLoadDword, 0, 0)]), Err(DecodeError::Truncated { need: 2, .. })));
    // s_store_dword (opcode 0x18) is not in the gfx1030 table.
    assert!(matches!(dec(&W32, &[0xF400_0000 | 0x18 << 18, 0]), Err(DecodeError::UnsupportedOpcode { .. })));
}

#[test]
fn ds() {
    let ds = |op: DsOp, o0: u32, o1: u32, gds: u32| 0xD800_0000 | u32::from(op.raw()) << 18 | gds << 17 | o1 << 8 | o0;
    let w1 = |addr: u32, d0: u32, d1: u32, vdst: u32| addr | d0 << 8 | d1 << 16 | vdst << 24;
    assert_eq!(text(&W32, &[ds(DsOp::DsReadB32, 16, 0, 0), w1(2, 0, 0, 1)]), "ds_read_b32 v1, v2 offset:16");
    assert_eq!(text(&W32, &[ds(DsOp::DsWriteB32, 0, 1, 0), w1(2, 3, 0, 0)]), "ds_write_b32 v2, v3 offset:256");
    assert_eq!(
        text(&W32, &[ds(DsOp::DsWrite2B32, 1, 2, 0), w1(4, 5, 6, 0)]),
        "ds_write2_b32 v4, v5, v6 offset0:1 offset1:2"
    );
    assert_eq!(text(&W32, &[ds(DsOp::DsRead2B64, 1, 3, 0), w1(4, 0, 0, 8)]), "ds_read2_b64 v[8:11], v4 offset0:1 offset1:3");
    assert_eq!(text(&W64, &[ds(DsOp::DsAddRtnU32, 0, 0, 0), w1(1, 2, 0, 3)]), "ds_add_rtn_u32 v3, v1, v2");
    assert_eq!(text(&W32, &[ds(DsOp::DsAddU32, 0, 0, 0), w1(1, 2, 0, 0)]), "ds_add_u32 v1, v2");
    assert_eq!(text(&W32, &[ds(DsOp::DsBpermuteB32, 0, 0, 0), w1(1, 2, 0, 3)]), "ds_bpermute_b32 v3, v1, v2");
    assert_eq!(text(&W32, &[ds(DsOp::DsWriteB128, 0, 0, 0), w1(1, 4, 0, 0)]), "ds_write_b128 v1, v[4:7]");
    assert_eq!(text(&W32, &[ds(DsOp::DsReadB32, 0, 0, 1), w1(2, 0, 0, 1)]), "ds_read_b32 v1, v2 gds");
    assert!(dec(&W32, &[ds(DsOp::DsReadB32, 0, 0, 1), w1(2, 0, 0, 1)])
        .is_ok_and(|i| matches!(i.mods, Modifiers::Ds(DsModifiers { gds: true, .. }))));
    assert!(dec(&W32, &[ds(DsOp::DsReadAddtidB32, 0, 0, 0), w1(0, 0, 0, 1)]).is_ok_and(|i| i.implicit == Implicit::READ_M0));
    // Unused data / address fields must be zero; bit 16 is reserved.
    assert!(matches!(dec(&W32, &[ds(DsOp::DsReadB32, 0, 0, 0), w1(2, 5, 0, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[ds(DsOp::DsReadB32, 0, 0, 0) | 1 << 16, w1(2, 0, 0, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[ds(DsOp::DsReadB32, 0, 0, 0)]), Err(DecodeError::Truncated { need: 2, .. })));
}

#[test]
fn flat_global_scratch() {
    let f = |op: FlatOp, off: u32| 0xDC00_0000 | u32::from(op.raw() & 0xFF) << 18 | (u32::from(op.raw()) >> 8) << 14 | off;
    let w1 = |addr: u32, data: u32, saddr: u32, vdst: u32| addr | data << 8 | saddr << 16 | vdst << 24;
    assert_eq!(f(FlatOp::GlobalLoadDword, 0), 0xDC30_8000);
    assert_eq!(text(&W32, &[0xDC30_8000, 0x017D_0002]), "global_load_dword v1, v[2:3], off");
    assert_eq!(text(&W32, &[f(FlatOp::GlobalLoadDword, 16), w1(2, 0, 4, 1)]), "global_load_dword v1, v2, s[4:5] offset:16");
    assert_eq!(text(&W32, &[f(FlatOp::GlobalLoadDword, 0xFF0), w1(2, 0, 125, 1)]), "global_load_dword v1, v[2:3], off offset:-16");
    assert_eq!(text(&W32, &[f(FlatOp::GlobalStoreDword, 0), w1(2, 5, 125, 0)]), "global_store_dword v[2:3], v5, off");
    assert_eq!(text(&W64, &[f(FlatOp::GlobalLoadDwordx4, 0) | 1 << 16 | 1 << 17, w1(2, 0, 125, 8)]), "global_load_dwordx4 v[8:11], v[2:3], off glc slc");
    assert_eq!(text(&W32, &[f(FlatOp::FlatLoadDword, 8), w1(2, 0, 125, 1)]), "flat_load_dword v1, v[2:3] offset:8");
    assert_eq!(text(&W32, &[f(FlatOp::FlatStoreDwordx2, 0), w1(2, 4, 125, 0)]), "flat_store_dwordx2 v[2:3], v[4:5]");
    assert_eq!(text(&W32, &[f(FlatOp::ScratchLoadDword, 4), w1(2, 0, 125, 1)]), "scratch_load_dword v1, v2, off offset:4");
    assert_eq!(text(&W32, &[f(FlatOp::ScratchLoadDword, 0), w1(0, 0, 3, 1)]), "scratch_load_dword v1, off, s3");
    assert_eq!(text(&W32, &[f(FlatOp::ScratchStoreDword, 0), w1(0, 7, 3, 0)]), "scratch_store_dword off, v7, s3");
    assert_eq!(text(&W32, &[f(FlatOp::GlobalLoadDwordAddtid, 0), w1(0, 0, 2, 1)]), "global_load_dword_addtid v1, s[2:3]");
    // Atomics return only with glc.
    assert_eq!(
        text(&W32, &[f(FlatOp::GlobalAtomicAdd, 0) | 1 << 16, w1(2, 5, 125, 6)]),
        "global_atomic_add v6, v[2:3], v5, off glc"
    );
    assert_eq!(text(&W32, &[f(FlatOp::GlobalAtomicAdd, 0), w1(2, 5, 125, 0)]), "global_atomic_add v[2:3], v5, off");
    assert!(dec(&W32, &[f(FlatOp::GlobalAtomicAdd, 0), w1(2, 5, 125, 0)]).is_ok_and(|i| i.dst.is_empty()));
    assert!(matches!(dec(&W32, &[f(FlatOp::GlobalAtomicAdd, 0), w1(2, 5, 125, 6)]), Err(DecodeError::ReservedField { .. })));
    assert_eq!(
        text(&W32, &[f(FlatOp::GlobalAtomicCmpswap, 0) | 1 << 16, w1(2, 4, 125, 6)]),
        "global_atomic_cmpswap v6, v[2:3], v[4:5], off glc"
    );
    assert!(dec(&W32, &[f(FlatOp::GlobalLoadDword, 0), w1(2, 0, 125, 1)])
        .is_ok_and(|i| i.implicit == Implicit::NONE && matches!(i.mods, Modifiers::Flat(FlatModifiers { seg: FlatSegment::Global, .. }))));
    // Flat: saddr must be `off`, offset is unsigned 11-bit; lds and reserved bits refused; seg 3 reserved.
    assert!(matches!(dec(&W32, &[f(FlatOp::FlatLoadDword, 0), w1(2, 0, 4, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[f(FlatOp::FlatLoadDword, 0x800), w1(2, 0, 125, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[f(FlatOp::GlobalLoadDword, 0) | 1 << 13, w1(2, 0, 125, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[f(FlatOp::GlobalLoadDword, 0) | 3 << 14, w1(2, 0, 125, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[f(FlatOp::GlobalLoadDword, 0) | 1 << 25, w1(2, 0, 125, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[f(FlatOp::GlobalLoadDword, 0), w1(2, 0, 125, 1) | 1 << 23]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[f(FlatOp::GlobalLoadDword, 0), w1(2, 0, 5, 1)]), Err(DecodeError::UnsupportedOperand { .. })));
    // Segments share opcode numbers but are distinct table entries.
    assert_eq!(FlatOp::GlobalLoadDword.raw() & 0xFF, FlatOp::FlatLoadDword.raw() & 0xFF);
    assert_eq!(FlatOp::GlobalLoadDword.segment(), FlatSegment::Global);
    assert_eq!(FlatOp::ScratchStoreDword.segment(), FlatSegment::Scratch);
}

#[test]
fn mubuf_mtbuf() {
    let mb = |op: BufOp, bits: u32| 0xE000_0000 | u32::from(op.raw() & 0x7F) << 18 | u32::from(op.raw() >> 7) << 25 | bits;
    let w1 = |vaddr: u32, vdata: u32, srsrc: u32, soffset: u32, slc: u32, tfe: u32| {
        vaddr | vdata << 8 | srsrc << 16 | slc << 22 | tfe << 23 | soffset << 24
    };
    let (offen, idxen, glc) = (1 << 12, 1 << 13, 1 << 14);
    assert_eq!(
        text(&W32, &[mb(BufOp::BufferLoadDword, offen | 16), w1(2, 1, 1, 128, 0, 0)]),
        "buffer_load_dword v1, v2, s[4:7], 0 offen offset:16"
    );
    assert_eq!(
        text(&W32, &[mb(BufOp::BufferLoadDword, 0), w1(0, 1, 1, 128, 0, 0)]),
        "buffer_load_dword v1, off, s[4:7], 0"
    );
    assert_eq!(
        text(&W64, &[mb(BufOp::BufferStoreDwordx4, offen | idxen), w1(2, 4, 2, 5, 1, 0)]),
        "buffer_store_dwordx4 v[4:7], v[2:3], s[8:11], s5 offen idxen slc"
    );
    assert_eq!(
        text(&W32, &[mb(BufOp::BufferAtomicAdd, glc), w1(0, 3, 0, 128, 0, 0)]),
        "buffer_atomic_add v3, off, s[0:3], 0 glc"
    );
    assert_eq!(
        text(&W32, &[mb(BufOp::BufferAtomicCmpswap, glc | offen), w1(1, 4, 0, 128, 0, 0)]),
        "buffer_atomic_cmpswap v[4:5], v1, s[0:3], 0 offen glc"
    );
    assert!(dec(&W32, &[mb(BufOp::BufferAtomicCmpswap, glc), w1(0, 4, 0, 128, 0, 0)]).is_ok_and(|i| i.dst[0].dwords == 1));
    assert!(dec(&W32, &[mb(BufOp::BufferAtomicAdd, 0), w1(0, 3, 0, 128, 0, 0)]).is_ok_and(|i| i.dst.is_empty()));
    // tfe adds a dword to a load.
    assert!(dec(&W32, &[mb(BufOp::BufferLoadDword, 0), w1(0, 1, 0, 128, 0, 1)]).is_ok_and(|i| i.dst[0].dwords == 2));
    // lds loads have no data register and read M0.
    assert!(dec(&W32, &[mb(BufOp::BufferLoadDword, 1 << 16), w1(0, 0, 0, 128, 0, 0)])
        .is_ok_and(|i| i.dst.is_empty() && i.implicit == Implicit::READ_M0));
    assert!(matches!(dec(&W32, &[mb(BufOp::BufferStoreDword, 1 << 16), w1(0, 1, 0, 128, 0, 0)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[mb(BufOp::BufferLoadDword, 1 << 17), w1(0, 1, 0, 128, 0, 0)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[mb(BufOp::BufferLoadDword, 0), w1(0, 1, 0, 128, 0, 0) | 1 << 21]), Err(DecodeError::ReservedField { .. })));
    // A vaddr without offen/idxen is reserved; a literal soffset is not a source.
    assert!(matches!(dec(&W32, &[mb(BufOp::BufferLoadDword, 0), w1(3, 1, 0, 128, 0, 0)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[mb(BufOp::BufferLoadDword, 0), w1(0, 1, 0, 255, 0, 0)]), Err(DecodeError::UnsupportedOperand { .. })));
    assert!(dec(&W32, &[mb(BufOp::BufferLoadDword, 0), w1(0, 1, 1, 128, 0, 0)]).is_ok());
    // MTBUF: its opcode space overlaps MUBUF's and is tagged apart.
    let mt = |op: BufOp, bits: u32| 0xE800_0000 | (u32::from(op.raw()) & 0x7) << 16 | bits;
    assert!(BufOp::TbufferLoadFormatX.is_typed() && !BufOp::BufferLoadDword.is_typed());
    assert_eq!(
        text(&W32, &[mt(BufOp::TbufferLoadFormatX, offen | 22 << 19), w1(2, 1, 1, 128, 0, 0)]),
        "tbuffer_load_format_x v1, v2, s[4:7], 0 format:22 offen"
    );
    assert_eq!(
        text(&W32, &[mt(BufOp::TbufferStoreFormatXyzw, 5 << 19), w1(0, 8, 0, 128, 0, 0)]),
        "tbuffer_store_format_xyzw v[8:11], off, s[0:3], 0 format:5"
    );
    // MTBUF opcode bit 3 lives in word 1 bit 21.
    let hi = BufOp::TbufferLoadFormatD16Xyzw;
    assert!(hi.raw() & 0x8 != 0);
    assert!(dec(&W32, &[mt(hi, 0), w1(0, 1, 0, 128, 0, 0) | 1 << 21]).is_ok_and(|i| i.op == Opcode::Buf(hi)));
    // Cache invalidate ops take no operands.
    assert_eq!(text(&W32, &[mb(BufOp::BufferGl0Inv, 0), 0]), "buffer_gl0_inv");
    assert!(matches!(dec(&W32, &[mb(BufOp::BufferGl0Inv, 0), 1 << 8]), Err(DecodeError::ReservedField { .. })));
    // Offset, glc, dlc (word 0) and slc (word 1) are reserved on the invalidates too.
    for op in [BufOp::BufferGl0Inv, BufOp::BufferGl1Inv] {
        for (w0, w1) in [(1, 0), (1 << 14, 0), (1 << 15, 0), (0, 1 << 22)] {
            assert!(matches!(dec(&W32, &[mb(op, w0), w1]), Err(DecodeError::ReservedField { .. })), "{op:?} {w0:#x} {w1:#x}");
        }
    }
}

#[test]
fn mimg_and_nsa() {
    let im = |op: ImgOp, dim: u32, dmask: u32, bits: u32| {
        let raw = u32::from(op.raw());
        0xF000_0000 | (raw >> 7) | dim << 3 | dmask << 8 | (raw & 0x7F) << 18 | bits
    };
    let w1 = |vaddr: u32, vdata: u32, srsrc: u32, ssamp: u32| vaddr | vdata << 8 | srsrc << 16 | ssamp << 21;
    // Contiguous addresses: 2D sample = 2 dwords.
    assert_eq!(
        text(&W32, &[im(ImgOp::ImageSample, 1, 0xF, 0), w1(4, 0, 2, 1)]),
        "image_sample v[0:3], v[4:5], s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D"
    );
    assert_eq!(
        text(&W64, &[im(ImgOp::ImageLoad, 2, 0x3, 1 << 12 | 1 << 13), w1(8, 4, 0, 0)]),
        "image_load v[4:5], v[8:10], s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_3D unorm glc"
    );
    assert_eq!(
        text(&W32, &[im(ImgOp::ImageStore, 1, 0x7, 0), w1(8, 4, 0, 0)]),
        "image_store v[4:6], v[8:9], s[0:7] dmask:0x7 dim:SQ_RSRC_IMG_2D"
    );
    assert_eq!(
        text(&W32, &[im(ImgOp::ImageSampleCDClO, 1, 0x1, 0), w1(0, 0, 0, 0)]),
        "image_sample_c_d_cl_o v0, v[0:8], s[0:7], s[0:3] dmask:0x1 dim:SQ_RSRC_IMG_2D"
    );
    // d16 halves the data, tfe adds a dword, r128 shrinks the resource.
    assert!(dec(&W32, &[im(ImgOp::ImageSample, 1, 0xF, 0), w1(4, 0, 2, 1) | 1 << 31]).is_ok_and(|i| i.dst[0].dwords == 2));
    assert!(dec(&W32, &[im(ImgOp::ImageSample, 1, 0xF, 1 << 16), w1(4, 0, 2, 1)]).is_ok_and(|i| i.dst[0].dwords == 5));
    assert!(dec(&W32, &[im(ImgOp::ImageLoad, 1, 0xF, 1 << 15), w1(4, 0, 2, 0)]).is_ok_and(|i| i.src[1].to_string() == "s[8:11]"));
    // Gather returns four components for a one-hot dmask.
    assert!(dec(&W32, &[im(ImgOp::ImageGather4, 1, 0x4, 0), w1(4, 0, 2, 1)]).is_ok_and(|i| i.dst[0].dwords == 4));
    assert!(matches!(dec(&W32, &[im(ImgOp::ImageGather4, 1, 0x3, 0), w1(4, 0, 2, 1)]), Err(DecodeError::ReservedField { .. })));
    // Atomics: return only with glc, cmpswap data is two dwords and returns one.
    assert_eq!(
        text(&W32, &[im(ImgOp::ImageAtomicAdd, 1, 0x1, 1 << 13), w1(4, 6, 0, 0)]),
        "image_atomic_add v6, v[4:5], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D glc"
    );
    assert!(dec(&W32, &[im(ImgOp::ImageAtomicCmpswap, 1, 0x3, 1 << 13), w1(4, 6, 0, 0)])
        .is_ok_and(|i| i.dst[0].dwords == 1 && i.src.last().is_some_and(|s| s.to_string() == "v[6:7]")));
    assert!(matches!(dec(&W32, &[im(ImgOp::ImageAtomicAdd, 1, 0x3, 0), w1(4, 6, 0, 0)]), Err(DecodeError::ReservedField { .. })));
    assert_eq!(
        text(&W32, &[im(ImgOp::ImageGetResinfo, 1, 0x3, 0), w1(4, 0, 0, 0)]),
        "image_get_resinfo v[0:1], v4, s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_2D"
    );
    // NSA: 5 addresses (3D sample_c_b_o: offset, bias, z, x, y, z = 6) need ceil((n-1)/4) extra dwords.
    let nsa = |k: u32| k << 1;
    let w = [im(ImgOp::ImageSampleCBO, 2, 0x1, nsa(2)), w1(10, 0, 0, 0), 11 | 12 << 8 | 13 << 16 | 14 << 24, 15];
    assert_eq!(
        text(&W32, &w),
        "image_sample_c_b_o v0, [v10, v11, v12, v13, v14, v15], s[0:7], s[0:3] dmask:0x1 dim:SQ_RSRC_IMG_3D"
    );
    assert_eq!(dec(&W32, &w).map(|i| i.dwords), Ok(4));
    assert!(matches!(dec(&W32, &w[..3]), Err(DecodeError::Truncated { need: 4, .. })));
    // Wrong NSA dword count for the address count, or nonzero padding bytes.
    let bad = [im(ImgOp::ImageSampleCBO, 2, 0x1, nsa(1)), w1(10, 0, 0, 0), 11 | 12 << 8 | 13 << 16 | 14 << 24];
    assert!(matches!(dec(&W32, &bad), Err(DecodeError::ReservedField { .. })));
    let pad = [im(ImgOp::ImageSampleCBO, 2, 0x1, nsa(2)), w1(10, 0, 0, 0), 11 | 12 << 8 | 13 << 16 | 14 << 24, 15 | 9 << 8];
    assert!(matches!(dec(&W32, &pad), Err(DecodeError::ReservedField { .. })));
    let two = [im(ImgOp::ImageSample, 1, 0xF, nsa(1)), w1(4, 0, 2, 1), 9];
    assert_eq!(text(&W32, &two), "image_sample v[0:3], [v4, v9], s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D");
    let long = [im(ImgOp::ImageSample, 1, 0xF, nsa(2)), w1(4, 0, 2, 1), 9, 0];
    assert!(matches!(dec(&W32, &long), Err(DecodeError::ReservedField { .. })));
    // Packed 16-bit addresses (spec 15 §2), DA / reserved bits / MSAA on a sample are reserved, 228 is no opcode.
    assert_eq!(
        text(&W32, &[im(ImgOp::ImageSample, 1, 0xF, 0), w1(4, 0, 2, 1) | 1 << 30]),
        "image_sample v[0:3], v4, s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D a16"
    );
    assert!(matches!(dec(&W32, &[im(ImgOp::ImageSample, 1, 0xF, 1 << 14), w1(4, 0, 2, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[im(ImgOp::ImageSample, 1, 0xF, 1 << 6), w1(4, 0, 2, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[im(ImgOp::ImageSample, 1, 0xF, 0), w1(4, 0, 2, 1) | 1 << 26]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[im(ImgOp::ImageSample, 6, 0xF, 0), w1(4, 0, 2, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(dec(&W32, &[im(ImgOp::ImageLoad, 7, 0xF, 0), w1(4, 0, 2, 0)]).is_ok_and(|i| i.src[0].to_string() == "v[4:7]"));
    assert!(matches!(
        dec(&W32, &[0xF000_0000 | (228 >> 7) | (228 & 0x7F) << 18, 0]),
        Err(DecodeError::UnsupportedOpcode { opcode: 228, .. })
    ));
    assert!(matches!(dec(&W32, &[im(ImgOp::ImageSample, 1, 0, 0), w1(4, 0, 2, 1)]), Err(DecodeError::ReservedField { .. })));
    assert!(matches!(dec(&W32, &[im(ImgOp::ImageSample, 1, 0xF, 0), w1(4, 0, 2, 1) | 5 << 26]), Err(DecodeError::ReservedField { .. })));
}

#[test]
fn errors_and_unsupported() {
    // Misaligned offset, truncation of every multi-dword format, unknown prefixes.
    assert_eq!(W32.decode_one(&[0xBF81_0000], 2), Err(DecodeError::Misaligned { offset: 2 }));
    assert_eq!(W32.decode_one(&[0xBF81_0000], 4), Err(DecodeError::Truncated { offset: 4, need: 1 }));
    assert_eq!(dec(&W32, &[]), Err(DecodeError::Truncated { offset: 0, need: 1 }));
    for w in [0xD400_0000u32, 0xD800_0000, 0xDC00_0000, 0xE000_0000, 0xE800_0000, 0xF000_0000, 0xF400_0000] {
        assert_eq!(dec(&W32, &[w]), Err(DecodeError::Truncated { offset: 0, need: 2 }), "{w:#x}");
    }
    for w in [0xE400_0000u32, 0xFC00_0000, 0xD000_0000, 0xEC00_0000] {
        assert_eq!(dec(&W32, &[w, 0]), Err(DecodeError::UnknownEncoding { offset: 0, word: w }), "{w:#x}");
    }
    // The Slice 5 formats (VOP3P, VINTRP, EXP, DPP8) are covered by `slice5.rs` and `slice5_oracle.rs`.
    // DPP16 / SDWA (spec 10 §2 amendment 3C): words and texts are the AMD driver's own (VK_AMD_shader_info) disassembly.
    for (w, want) in [
        ([0x4A0C_0CFA, 0xFF01_1106], "v_add_nc_u32_dpp v6, v6, v6 row_shr:1 row_mask:0xf bank_mask:0xf"),
        ([0x3402_00F9, 0x0086_0682], "v_lshlrev_b32_sdwa v1, 2, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:BYTE_0"),
        ([0x4E04_04F9, 0x0486_0600], "v_subrev_nc_u32_sdwa v2, s0, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0"),
        ([0x7D04_0EF9, 0x0086_0009], "v_cmp_eq_i32_sdwa vcc_lo, s9, v7 src0_sel:DWORD src1_sel:BYTE_0"),
    ] {
        assert_eq!(text(&W32, &w), want);
    }
    // gfx9-only DPP control (wave_shl), DPP reserved bit, SDWA literal source and reserved bits fail closed.
    let reserved = |w: &[u32], e: Encoding| assert_eq!(dec(&W32, w), Err(DecodeError::ReservedField { offset: 0, encoding: e }));
    reserved(&[0x4A0C_0CFA, 0xFF01_3006], Encoding::Dpp16);
    reserved(&[0x4A0C_0CFA, 0xFF03_1106], Encoding::Dpp16);
    reserved(&[0x3402_00F9, 0x0046_0682], Encoding::Sdwa);
    assert_eq!(dec(&W32, &[0x3402_00F9, 0x0086_06FF]), Err(DecodeError::UnsupportedOperand { offset: 0, code: 255 }));
    // Out-of-scope operands: TTMP, apertures, lds_direct, reserved codes, VGPR in a scalar slot.
    assert_eq!(dec(&W32, &[sop1(Sop1Op::SMovB32, 0, 108)]), Err(DecodeError::UnsupportedOperand { offset: 0, code: 108 }));
    assert_eq!(dec(&W32, &[sop1(Sop1Op::SMovB32, 108, 0)]), Err(DecodeError::UnsupportedOperand { offset: 0, code: 108 }));
    assert_eq!(dec(&W32, &[sop1(Sop1Op::SMovB32, 0, 235)]), Err(DecodeError::UnsupportedOperand { offset: 0, code: 235 }));
    assert_eq!(dec(&W32, &[sop1(Sop1Op::SMovB32, 0, 254)]), Err(DecodeError::UnsupportedOperand { offset: 0, code: 254 }));
    assert_eq!(dec(&W32, &[vop1(Vop1Op::VMovB32, 0, 254)]), Err(DecodeError::UnsupportedOperand { offset: 0, code: 254 }));
    assert_eq!(dec(&W32, &[vop2(Vop2Op::VAddF32, 0, 1, 108)]), Err(DecodeError::UnsupportedOperand { offset: 0, code: 108 }));
    // Unaligned SGPR ranges: pairs start even, quads start at a multiple of four.
    assert!(matches!(dec(&W32, &[sop1(Sop1Op::SMovB64, 1, 0)]), Err(DecodeError::UnsupportedOperand { .. })));
    assert!(matches!(dec(&W32, &[sop1(Sop1Op::SMovB64, 0, 3)]), Err(DecodeError::UnsupportedOperand { .. })));
    assert!(dec(&W32, &[sop1(Sop1Op::SMovB64, 104, 0)]).is_ok());
    assert!(matches!(dec(&W32, &[sop1(Sop1Op::SMovB64, 105, 0)]), Err(DecodeError::UnsupportedOperand { .. })));
    // Register-only slots refuse constants (`s_setpc_b64` takes an SGPR pair, not an inline constant).
    assert!(matches!(dec(&W32, &[sop1(Sop1Op::SSetpcB64, 0, 128)]), Err(DecodeError::UnsupportedOperand { .. })));
    // v_cmpx (VOP3) has no destination operand: its vdst slot must be 0 (or exec_lo).
    let cmpx = u32::from(VopcOp::VCmpxLtF32.raw());
    assert!(dec(&W32, &vop3(cmpx, 126, V + 1, V + 2, 0, 0, 0)).is_ok());
    assert!(matches!(dec(&W32, &vop3(cmpx, 5, V + 1, V + 2, 0, 0, 0)), Err(DecodeError::ReservedField { .. })));
    // SOP1 with the SDST field set where the op has none.
    assert!(matches!(dec(&W32, &[sop1(Sop1Op::SSetpcB64, 3, 2)]), Err(DecodeError::ReservedField { .. })));
    // Unsupported opcode inside a known format.
    assert!(matches!(dec(&W32, &[0xBE80_0000 | 0xFF << 8]), Err(DecodeError::UnsupportedOpcode { encoding: Encoding::Sop1, opcode: 0xFF, .. })));
    // Branches outside the program, both directions, including the arithmetic edge of the slice.
    assert_eq!(
        dec(&W32, &[sopp(SoppOp::SBranch, 0x7FFF)]),
        Err(DecodeError::BranchOutOfRange { offset: 0, target: 4 + 4 * 0x7FFF })
    );
    assert_eq!(dec(&W32, &[sopp(SoppOp::SBranch, 0x8000)]), Err(DecodeError::BranchOutOfRange { offset: 0, target: 4 - 4 * 0x8000 }));
    assert_eq!(dec(&W32, &[sopp(SoppOp::SBranch, 0)]).map(|i| i.flow), Err(DecodeError::BranchOutOfRange { offset: 0, target: 4 }));
    assert_eq!(
        dec(&W32, &[sopp(SoppOp::SBranch, 0), 0]).map(|i| i.flow),
        Ok(ControlFlow::Jump { target: 4 })
    );
}

#[test]
fn stream_and_sweep_helpers() {
    let code = [sopp(SoppOp::SNop, 0), sop1(Sop1Op::SMovB32, 0, 255), 7, 0xBF81_0000];
    let all = decode_all(&W32, &code);
    assert_eq!(all.as_ref().map(Vec::len), Ok(3));
    assert_eq!(all.map(|v| v.iter().map(|i| i.offset).collect::<Vec<_>>()), Ok(vec![0, 4, 12]));
    // The stream stops after the first error and is fused.
    let bad = [0xBF81_0000, 0xE400_0000, 0xBF81_0000];
    let mut it = InstStream::new(&W32, &bad);
    assert!(matches!(it.next(), Some(Ok(_))));
    assert!(matches!(it.next(), Some(Err(DecodeError::UnknownEncoding { .. }))));
    assert!(it.next().is_none() && it.next().is_none());
    assert!(decode_all(&W32, &bad).is_err());
    // Display of a bare instruction is Wave32; Wave64 differs only for implicit masks.
    let v = dec(&W64, &[0x7D84_0501]);
    assert_eq!(v.as_ref().map(|i| i.to_string()), Ok("v_cmp_eq_u32_e32 vcc_lo, v1, v2".to_string()));
    assert_eq!(v.map(|i| i.display(MaskWidth::Wave64).to_string()), Ok("v_cmp_eq_u32_e32 vcc, v1, v2".to_string()));
}

#[test]
fn mimg_cube_gradients() {
    let im = |op: ImgOp, nsa: u32| 0xF000_0000 | (u32::from(op.raw()) >> 7) | 3 << 3 | 1 << 8 | (u32::from(op.raw()) & 0x7F) << 18 | nsa << 1;
    let w1 = 4 | 2 << 16 | 1 << 21;
    // Cube: dx/dy over 2 face axes = 4 gradient dwords (2 for _g16) + 3 coordinates.
    assert!(dec(&W32, &[im(ImgOp::ImageSampleD, 0), w1]).is_ok_and(|i| i.src[0].to_string() == "v[4:10]"));
    assert!(dec(&W32, &[im(ImgOp::ImageSampleDG16, 0), w1]).is_ok_and(|i| i.src[0].to_string() == "v[4:8]"));
    // NSA: ceil((n - 1) / 4) extra words for n address dwords (n = 7: 2 words, n = 5: 1 word); src = n + srsrc + ssamp.
    let nsa7 = [im(ImgOp::ImageSampleD, 2), w1, 0x0908_0706, 0x0A09];
    assert!(dec(&W32, &nsa7).is_ok_and(|i| i.src.len() == 7 + 2));
    let nsa5 = [im(ImgOp::ImageSampleDG16, 1), w1, 0x0908_0706];
    assert!(dec(&W32, &nsa5).is_ok_and(|i| i.src.len() == 5 + 2));
    // The old 6-gradient layout is no longer accepted.
    assert!(dec(&W32, &[im(ImgOp::ImageSampleD, 3), w1, 0x0908_0706, 0x0D0C_0B0A]).is_err());
}

#[test]
fn reads_dst_flag() {
    let r = |i: Result<Inst, DecodeError>| i.is_ok_and(|i| i.implicit.contains(Implicit::READS_DST));
    let e32 = |op| r(dec(&W32, &[vop2(op, 0, 2, V + 1)]));
    for op in [Vop2Op::VFmacF32, Vop2Op::VFmacF16, Vop2Op::VFmacLegacyF32, Vop2Op::VDot2cF32F16, Vop2Op::VDot4cI32I8, Vop2Op::VPkFmacF16] {
        assert!(e32(op), "{op:?}");
    }
    // Promoted VOP3 forms (those that exist).
    for op in [Vop2Op::VFmacF32, Vop2Op::VFmacF16, Vop2Op::VFmacLegacyF32] {
        assert!(r(dec(&W32, &vop3(0x100 + u32::from(op.raw()), 0, V + 1, V + 2, 0, 0, 0))), "{op:?} e64");
    }
    assert!(!r(dec(&W32, &vop3(0x100 + u32::from(Vop2Op::VAddF32.raw()), 0, V + 1, V + 2, 0, 0, 0))));
    assert!(!e32(Vop2Op::VAddF32));
    for op in [Sop1Op::SCmovB32, Sop1Op::SBitset0B32, Sop1Op::SBitset1B32] {
        assert!(r(dec(&W32, &[sop1(op, 0, 1)])), "{op:?}");
    }
    assert!(r(dec(&W32, &[sop1(Sop1Op::SCmovB64, 2, 4)])));
    assert!(r(dec(&W32, &[sop1(Sop1Op::SBitset0B64, 2, 4)])));
    assert!(!r(dec(&W32, &[sop1(Sop1Op::SMovB32, 0, 1)])));
    for op in [SopkOp::SAddkI32, SopkOp::SMulkI32, SopkOp::SCmovkI32] {
        assert!(r(dec(&W32, &[sopk(op, 0, 1)])), "{op:?}");
    }
    assert!(!r(dec(&W32, &[sopk(SopkOp::SMovkI32, 0, 1)])));
    let wl = vop3(u32::from(Vop3Op::VWritelaneB32.raw()), 0, 2, 128 + 3, 0, 0, 0);
    assert!(r(dec(&W32, &wl)));
}
