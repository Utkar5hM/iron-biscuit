//! Scalar and vector ALU opcode tables (SOP1/2/C/K/P, VOP1/2/C/3) and their operand signatures.
//!
//! Source: `amdgpu_isa_rdna2.xml` from `AMD_GPU_MR_ISA_XML_2026_08_06.zip` (SHA-256
//! `82404f1126761b7877595b622afa7e1f311f2f41e89a3abe9aaf8ad045c082e2`), AMD Public Use, MIT license. Every opcode number
//! was cross-checked against the XML's `EncodingIdentifier` values and bit layouts (provenance tier [A]).
//! Variant names are the CamelCase of the instruction name; mnemonics are the lower-case instruction names. This file is
//! mechanically generated; do not edit by hand.
//!
//! Copyright (c) 2026 Advanced Micro Devices, Inc., or its affiliates.
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//! documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
//! rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and
//! this permission notice shall be included in all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
//! WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
//! COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//! OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

use crate::inst::{opcodes, BranchCond, Implicit};
use crate::shape::{o, Flow, Sig, AN, F, MASK, R, RG, RW, SC, VG, W};

opcodes!(
    /// SOP1 opcodes.
    Sop1Op {
        SMovB32 = 0x3 => "s_mov_b32",
        SMovB64 = 0x4 => "s_mov_b64",
        SCmovB32 = 0x5 => "s_cmov_b32",
        SCmovB64 = 0x6 => "s_cmov_b64",
        SNotB32 = 0x7 => "s_not_b32",
        SNotB64 = 0x8 => "s_not_b64",
        SWqmB32 = 0x9 => "s_wqm_b32",
        SWqmB64 = 0xa => "s_wqm_b64",
        SBrevB32 = 0xb => "s_brev_b32",
        SBrevB64 = 0xc => "s_brev_b64",
        SBcnt0I32B32 = 0xd => "s_bcnt0_i32_b32",
        SBcnt0I32B64 = 0xe => "s_bcnt0_i32_b64",
        SBcnt1I32B32 = 0xf => "s_bcnt1_i32_b32",
        SBcnt1I32B64 = 0x10 => "s_bcnt1_i32_b64",
        SFf0I32B32 = 0x11 => "s_ff0_i32_b32",
        SFf0I32B64 = 0x12 => "s_ff0_i32_b64",
        SFf1I32B32 = 0x13 => "s_ff1_i32_b32",
        SFf1I32B64 = 0x14 => "s_ff1_i32_b64",
        SFlbitI32B32 = 0x15 => "s_flbit_i32_b32",
        SFlbitI32B64 = 0x16 => "s_flbit_i32_b64",
        SFlbitI32 = 0x17 => "s_flbit_i32",
        SFlbitI32I64 = 0x18 => "s_flbit_i32_i64",
        SSextI32I8 = 0x19 => "s_sext_i32_i8",
        SSextI32I16 = 0x1a => "s_sext_i32_i16",
        SBitset0B32 = 0x1b => "s_bitset0_b32",
        SBitset0B64 = 0x1c => "s_bitset0_b64",
        SBitset1B32 = 0x1d => "s_bitset1_b32",
        SBitset1B64 = 0x1e => "s_bitset1_b64",
        SGetpcB64 = 0x1f => "s_getpc_b64",
        SSetpcB64 = 0x20 => "s_setpc_b64",
        SSwappcB64 = 0x21 => "s_swappc_b64",
        SRfeB64 = 0x22 => "s_rfe_b64",
        SAndSaveexecB64 = 0x24 => "s_and_saveexec_b64",
        SOrSaveexecB64 = 0x25 => "s_or_saveexec_b64",
        SXorSaveexecB64 = 0x26 => "s_xor_saveexec_b64",
        SAndn2SaveexecB64 = 0x27 => "s_andn2_saveexec_b64",
        SOrn2SaveexecB64 = 0x28 => "s_orn2_saveexec_b64",
        SNandSaveexecB64 = 0x29 => "s_nand_saveexec_b64",
        SNorSaveexecB64 = 0x2a => "s_nor_saveexec_b64",
        SXnorSaveexecB64 = 0x2b => "s_xnor_saveexec_b64",
        SQuadmaskB32 = 0x2c => "s_quadmask_b32",
        SQuadmaskB64 = 0x2d => "s_quadmask_b64",
        SMovrelsB32 = 0x2e => "s_movrels_b32",
        SMovrelsB64 = 0x2f => "s_movrels_b64",
        SMovreldB32 = 0x30 => "s_movreld_b32",
        SMovreldB64 = 0x31 => "s_movreld_b64",
        SAbsI32 = 0x34 => "s_abs_i32",
        SAndn1SaveexecB64 = 0x37 => "s_andn1_saveexec_b64",
        SOrn1SaveexecB64 = 0x38 => "s_orn1_saveexec_b64",
        SAndn1WrexecB64 = 0x39 => "s_andn1_wrexec_b64",
        SAndn2WrexecB64 = 0x3a => "s_andn2_wrexec_b64",
        SBitreplicateB64B32 = 0x3b => "s_bitreplicate_b64_b32",
        SAndSaveexecB32 = 0x3c => "s_and_saveexec_b32",
        SOrSaveexecB32 = 0x3d => "s_or_saveexec_b32",
        SXorSaveexecB32 = 0x3e => "s_xor_saveexec_b32",
        SAndn2SaveexecB32 = 0x3f => "s_andn2_saveexec_b32",
        SOrn2SaveexecB32 = 0x40 => "s_orn2_saveexec_b32",
        SNandSaveexecB32 = 0x41 => "s_nand_saveexec_b32",
        SNorSaveexecB32 = 0x42 => "s_nor_saveexec_b32",
        SXnorSaveexecB32 = 0x43 => "s_xnor_saveexec_b32",
        SAndn1SaveexecB32 = 0x44 => "s_andn1_saveexec_b32",
        SOrn1SaveexecB32 = 0x45 => "s_orn1_saveexec_b32",
        SAndn1WrexecB32 = 0x46 => "s_andn1_wrexec_b32",
        SAndn2WrexecB32 = 0x47 => "s_andn2_wrexec_b32",
        SMovrelsd2B32 = 0x49 => "s_movrelsd_2_b32",
    }
);
opcodes!(
    /// SOP2 opcodes.
    Sop2Op {
        SAddU32 = 0x0 => "s_add_u32",
        SSubU32 = 0x1 => "s_sub_u32",
        SAddI32 = 0x2 => "s_add_i32",
        SSubI32 = 0x3 => "s_sub_i32",
        SAddcU32 = 0x4 => "s_addc_u32",
        SSubbU32 = 0x5 => "s_subb_u32",
        SMinI32 = 0x6 => "s_min_i32",
        SMinU32 = 0x7 => "s_min_u32",
        SMaxI32 = 0x8 => "s_max_i32",
        SMaxU32 = 0x9 => "s_max_u32",
        SCselectB32 = 0xa => "s_cselect_b32",
        SCselectB64 = 0xb => "s_cselect_b64",
        SAndB32 = 0xe => "s_and_b32",
        SAndB64 = 0xf => "s_and_b64",
        SOrB32 = 0x10 => "s_or_b32",
        SOrB64 = 0x11 => "s_or_b64",
        SXorB32 = 0x12 => "s_xor_b32",
        SXorB64 = 0x13 => "s_xor_b64",
        SAndn2B32 = 0x14 => "s_andn2_b32",
        SAndn2B64 = 0x15 => "s_andn2_b64",
        SOrn2B32 = 0x16 => "s_orn2_b32",
        SOrn2B64 = 0x17 => "s_orn2_b64",
        SNandB32 = 0x18 => "s_nand_b32",
        SNandB64 = 0x19 => "s_nand_b64",
        SNorB32 = 0x1a => "s_nor_b32",
        SNorB64 = 0x1b => "s_nor_b64",
        SXnorB32 = 0x1c => "s_xnor_b32",
        SXnorB64 = 0x1d => "s_xnor_b64",
        SLshlB32 = 0x1e => "s_lshl_b32",
        SLshlB64 = 0x1f => "s_lshl_b64",
        SLshrB32 = 0x20 => "s_lshr_b32",
        SLshrB64 = 0x21 => "s_lshr_b64",
        SAshrI32 = 0x22 => "s_ashr_i32",
        SAshrI64 = 0x23 => "s_ashr_i64",
        SBfmB32 = 0x24 => "s_bfm_b32",
        SBfmB64 = 0x25 => "s_bfm_b64",
        SMulI32 = 0x26 => "s_mul_i32",
        SBfeU32 = 0x27 => "s_bfe_u32",
        SBfeI32 = 0x28 => "s_bfe_i32",
        SBfeU64 = 0x29 => "s_bfe_u64",
        SBfeI64 = 0x2a => "s_bfe_i64",
        SAbsdiffI32 = 0x2c => "s_absdiff_i32",
        SLshl1AddU32 = 0x2e => "s_lshl1_add_u32",
        SLshl2AddU32 = 0x2f => "s_lshl2_add_u32",
        SLshl3AddU32 = 0x30 => "s_lshl3_add_u32",
        SLshl4AddU32 = 0x31 => "s_lshl4_add_u32",
        SPackLlB32B16 = 0x32 => "s_pack_ll_b32_b16",
        SPackLhB32B16 = 0x33 => "s_pack_lh_b32_b16",
        SPackHhB32B16 = 0x34 => "s_pack_hh_b32_b16",
        SMulHiU32 = 0x35 => "s_mul_hi_u32",
        SMulHiI32 = 0x36 => "s_mul_hi_i32",
    }
);
opcodes!(
    /// SOPC opcodes.
    SopcOp {
        SCmpEqI32 = 0x0 => "s_cmp_eq_i32",
        SCmpLgI32 = 0x1 => "s_cmp_lg_i32",
        SCmpGtI32 = 0x2 => "s_cmp_gt_i32",
        SCmpGeI32 = 0x3 => "s_cmp_ge_i32",
        SCmpLtI32 = 0x4 => "s_cmp_lt_i32",
        SCmpLeI32 = 0x5 => "s_cmp_le_i32",
        SCmpEqU32 = 0x6 => "s_cmp_eq_u32",
        SCmpLgU32 = 0x7 => "s_cmp_lg_u32",
        SCmpGtU32 = 0x8 => "s_cmp_gt_u32",
        SCmpGeU32 = 0x9 => "s_cmp_ge_u32",
        SCmpLtU32 = 0xa => "s_cmp_lt_u32",
        SCmpLeU32 = 0xb => "s_cmp_le_u32",
        SBitcmp0B32 = 0xc => "s_bitcmp0_b32",
        SBitcmp1B32 = 0xd => "s_bitcmp1_b32",
        SBitcmp0B64 = 0xe => "s_bitcmp0_b64",
        SBitcmp1B64 = 0xf => "s_bitcmp1_b64",
        SCmpEqU64 = 0x12 => "s_cmp_eq_u64",
        SCmpLgU64 = 0x13 => "s_cmp_lg_u64",
    }
);
opcodes!(
    /// SOPK opcodes (includes the literal-carrying `s_setreg_imm32_b32`).
    SopkOp {
        SMovkI32 = 0x0 => "s_movk_i32",
        SVersion = 0x1 => "s_version",
        SCmovkI32 = 0x2 => "s_cmovk_i32",
        SCmpkEqI32 = 0x3 => "s_cmpk_eq_i32",
        SCmpkLgI32 = 0x4 => "s_cmpk_lg_i32",
        SCmpkGtI32 = 0x5 => "s_cmpk_gt_i32",
        SCmpkGeI32 = 0x6 => "s_cmpk_ge_i32",
        SCmpkLtI32 = 0x7 => "s_cmpk_lt_i32",
        SCmpkLeI32 = 0x8 => "s_cmpk_le_i32",
        SCmpkEqU32 = 0x9 => "s_cmpk_eq_u32",
        SCmpkLgU32 = 0xa => "s_cmpk_lg_u32",
        SCmpkGtU32 = 0xb => "s_cmpk_gt_u32",
        SCmpkGeU32 = 0xc => "s_cmpk_ge_u32",
        SCmpkLtU32 = 0xd => "s_cmpk_lt_u32",
        SCmpkLeU32 = 0xe => "s_cmpk_le_u32",
        SAddkI32 = 0xf => "s_addk_i32",
        SMulkI32 = 0x10 => "s_mulk_i32",
        SGetregB32 = 0x12 => "s_getreg_b32",
        SSetregB32 = 0x13 => "s_setreg_b32",
        SSetregImm32B32 = 0x15 => "s_setreg_imm32_b32",
        SCallB64 = 0x16 => "s_call_b64",
        SWaitcntVscnt = 0x17 => "s_waitcnt_vscnt",
        SWaitcntVmcnt = 0x18 => "s_waitcnt_vmcnt",
        SWaitcntExpcnt = 0x19 => "s_waitcnt_expcnt",
        SWaitcntLgkmcnt = 0x1a => "s_waitcnt_lgkmcnt",
        SSubvectorLoopBegin = 0x1b => "s_subvector_loop_begin",
        SSubvectorLoopEnd = 0x1c => "s_subvector_loop_end",
    }
);
opcodes!(
    /// SOPP opcodes.
    SoppOp {
        SNop = 0x0 => "s_nop",
        SEndpgm = 0x1 => "s_endpgm",
        SBranch = 0x2 => "s_branch",
        SWakeup = 0x3 => "s_wakeup",
        SCbranchScc0 = 0x4 => "s_cbranch_scc0",
        SCbranchScc1 = 0x5 => "s_cbranch_scc1",
        SCbranchVccz = 0x6 => "s_cbranch_vccz",
        SCbranchVccnz = 0x7 => "s_cbranch_vccnz",
        SCbranchExecz = 0x8 => "s_cbranch_execz",
        SCbranchExecnz = 0x9 => "s_cbranch_execnz",
        SBarrier = 0xa => "s_barrier",
        SSetkill = 0xb => "s_setkill",
        SWaitcnt = 0xc => "s_waitcnt",
        SSethalt = 0xd => "s_sethalt",
        SSleep = 0xe => "s_sleep",
        SSetprio = 0xf => "s_setprio",
        SSendmsg = 0x10 => "s_sendmsg",
        SSendmsghalt = 0x11 => "s_sendmsghalt",
        STrap = 0x12 => "s_trap",
        SIcacheInv = 0x13 => "s_icache_inv",
        SIncperflevel = 0x14 => "s_incperflevel",
        SDecperflevel = 0x15 => "s_decperflevel",
        STtracedata = 0x16 => "s_ttracedata",
        SCbranchCdbgsys = 0x17 => "s_cbranch_cdbgsys",
        SCbranchCdbguser = 0x18 => "s_cbranch_cdbguser",
        SCbranchCdbgsysOrUser = 0x19 => "s_cbranch_cdbgsys_or_user",
        SCbranchCdbgsysAndUser = 0x1a => "s_cbranch_cdbgsys_and_user",
        SEndpgmSaved = 0x1b => "s_endpgm_saved",
        SEndpgmOrderedPsDone = 0x1e => "s_endpgm_ordered_ps_done",
        SCodeEnd = 0x1f => "s_code_end",
        SInstPrefetch = 0x20 => "s_inst_prefetch",
        SClause = 0x21 => "s_clause",
        SWaitcntDepctr = 0x23 => "s_waitcnt_depctr",
        SRoundMode = 0x24 => "s_round_mode",
        SDenormMode = 0x25 => "s_denorm_mode",
        STtracedataImm = 0x28 => "s_ttracedata_imm",
    }
);
opcodes!(
    /// VOP1 opcodes (also their VOP3-promoted forms, VOP3 opcode `0x180 + raw`).
    Vop1Op {
        VNop = 0x0 => "v_nop",
        VMovB32 = 0x1 => "v_mov_b32",
        VReadfirstlaneB32 = 0x2 => "v_readfirstlane_b32",
        VCvtI32F64 = 0x3 => "v_cvt_i32_f64",
        VCvtF64I32 = 0x4 => "v_cvt_f64_i32",
        VCvtF32I32 = 0x5 => "v_cvt_f32_i32",
        VCvtF32U32 = 0x6 => "v_cvt_f32_u32",
        VCvtU32F32 = 0x7 => "v_cvt_u32_f32",
        VCvtI32F32 = 0x8 => "v_cvt_i32_f32",
        VCvtF16F32 = 0xa => "v_cvt_f16_f32",
        VCvtF32F16 = 0xb => "v_cvt_f32_f16",
        VCvtRpiI32F32 = 0xc => "v_cvt_rpi_i32_f32",
        VCvtFlrI32F32 = 0xd => "v_cvt_flr_i32_f32",
        VCvtOffF32I4 = 0xe => "v_cvt_off_f32_i4",
        VCvtF32F64 = 0xf => "v_cvt_f32_f64",
        VCvtF64F32 = 0x10 => "v_cvt_f64_f32",
        VCvtF32Ubyte0 = 0x11 => "v_cvt_f32_ubyte0",
        VCvtF32Ubyte1 = 0x12 => "v_cvt_f32_ubyte1",
        VCvtF32Ubyte2 = 0x13 => "v_cvt_f32_ubyte2",
        VCvtF32Ubyte3 = 0x14 => "v_cvt_f32_ubyte3",
        VCvtU32F64 = 0x15 => "v_cvt_u32_f64",
        VCvtF64U32 = 0x16 => "v_cvt_f64_u32",
        VTruncF64 = 0x17 => "v_trunc_f64",
        VCeilF64 = 0x18 => "v_ceil_f64",
        VRndneF64 = 0x19 => "v_rndne_f64",
        VFloorF64 = 0x1a => "v_floor_f64",
        VPipeflush = 0x1b => "v_pipeflush",
        VFractF32 = 0x20 => "v_fract_f32",
        VTruncF32 = 0x21 => "v_trunc_f32",
        VCeilF32 = 0x22 => "v_ceil_f32",
        VRndneF32 = 0x23 => "v_rndne_f32",
        VFloorF32 = 0x24 => "v_floor_f32",
        VExpF32 = 0x25 => "v_exp_f32",
        VLogF32 = 0x27 => "v_log_f32",
        VRcpF32 = 0x2a => "v_rcp_f32",
        VRcpIflagF32 = 0x2b => "v_rcp_iflag_f32",
        VRsqF32 = 0x2e => "v_rsq_f32",
        VRcpF64 = 0x2f => "v_rcp_f64",
        VRsqF64 = 0x31 => "v_rsq_f64",
        VSqrtF32 = 0x33 => "v_sqrt_f32",
        VSqrtF64 = 0x34 => "v_sqrt_f64",
        VSinF32 = 0x35 => "v_sin_f32",
        VCosF32 = 0x36 => "v_cos_f32",
        VNotB32 = 0x37 => "v_not_b32",
        VBfrevB32 = 0x38 => "v_bfrev_b32",
        VFfbhU32 = 0x39 => "v_ffbh_u32",
        VFfblB32 = 0x3a => "v_ffbl_b32",
        VFfbhI32 = 0x3b => "v_ffbh_i32",
        VFrexpExpI32F64 = 0x3c => "v_frexp_exp_i32_f64",
        VFrexpMantF64 = 0x3d => "v_frexp_mant_f64",
        VFractF64 = 0x3e => "v_fract_f64",
        VFrexpExpI32F32 = 0x3f => "v_frexp_exp_i32_f32",
        VFrexpMantF32 = 0x40 => "v_frexp_mant_f32",
        VClrexcp = 0x41 => "v_clrexcp",
        VMovreldB32 = 0x42 => "v_movreld_b32",
        VMovrelsB32 = 0x43 => "v_movrels_b32",
        VMovrelsdB32 = 0x44 => "v_movrelsd_b32",
        VMovrelsd2B32 = 0x48 => "v_movrelsd_2_b32",
        VCvtF16U16 = 0x50 => "v_cvt_f16_u16",
        VCvtF16I16 = 0x51 => "v_cvt_f16_i16",
        VCvtU16F16 = 0x52 => "v_cvt_u16_f16",
        VCvtI16F16 = 0x53 => "v_cvt_i16_f16",
        VRcpF16 = 0x54 => "v_rcp_f16",
        VSqrtF16 = 0x55 => "v_sqrt_f16",
        VRsqF16 = 0x56 => "v_rsq_f16",
        VLogF16 = 0x57 => "v_log_f16",
        VExpF16 = 0x58 => "v_exp_f16",
        VFrexpMantF16 = 0x59 => "v_frexp_mant_f16",
        VFrexpExpI16F16 = 0x5a => "v_frexp_exp_i16_f16",
        VFloorF16 = 0x5b => "v_floor_f16",
        VCeilF16 = 0x5c => "v_ceil_f16",
        VTruncF16 = 0x5d => "v_trunc_f16",
        VRndneF16 = 0x5e => "v_rndne_f16",
        VFractF16 = 0x5f => "v_fract_f16",
        VSinF16 = 0x60 => "v_sin_f16",
        VCosF16 = 0x61 => "v_cos_f16",
        VSatPkU8I16 = 0x62 => "v_sat_pk_u8_i16",
        VCvtNormI16F16 = 0x63 => "v_cvt_norm_i16_f16",
        VCvtNormU16F16 = 0x64 => "v_cvt_norm_u16_f16",
        VSwapB32 = 0x65 => "v_swap_b32",
        VSwaprelB32 = 0x68 => "v_swaprel_b32",
    }
);
opcodes!(
    /// VOP2 opcodes (also their VOP3-promoted forms, VOP3 opcode `0x100 + raw`).
    Vop2Op {
        VCndmaskB32 = 0x1 => "v_cndmask_b32",
        VDot2cF32F16 = 0x2 => "v_dot2c_f32_f16",
        VAddF32 = 0x3 => "v_add_f32",
        VSubF32 = 0x4 => "v_sub_f32",
        VSubrevF32 = 0x5 => "v_subrev_f32",
        VFmacLegacyF32 = 0x6 => "v_fmac_legacy_f32",
        VMulLegacyF32 = 0x7 => "v_mul_legacy_f32",
        VMulF32 = 0x8 => "v_mul_f32",
        VMulI32I24 = 0x9 => "v_mul_i32_i24",
        VMulHiI32I24 = 0xa => "v_mul_hi_i32_i24",
        VMulU32U24 = 0xb => "v_mul_u32_u24",
        VMulHiU32U24 = 0xc => "v_mul_hi_u32_u24",
        VDot4cI32I8 = 0xd => "v_dot4c_i32_i8",
        VMinF32 = 0xf => "v_min_f32",
        VMaxF32 = 0x10 => "v_max_f32",
        VMinI32 = 0x11 => "v_min_i32",
        VMaxI32 = 0x12 => "v_max_i32",
        VMinU32 = 0x13 => "v_min_u32",
        VMaxU32 = 0x14 => "v_max_u32",
        VLshrrevB32 = 0x16 => "v_lshrrev_b32",
        VAshrrevI32 = 0x18 => "v_ashrrev_i32",
        VLshlrevB32 = 0x1a => "v_lshlrev_b32",
        VAndB32 = 0x1b => "v_and_b32",
        VOrB32 = 0x1c => "v_or_b32",
        VXorB32 = 0x1d => "v_xor_b32",
        VXnorB32 = 0x1e => "v_xnor_b32",
        VAddNcU32 = 0x25 => "v_add_nc_u32",
        VSubNcU32 = 0x26 => "v_sub_nc_u32",
        VSubrevNcU32 = 0x27 => "v_subrev_nc_u32",
        VAddCoCiU32 = 0x28 => "v_add_co_ci_u32",
        VSubCoCiU32 = 0x29 => "v_sub_co_ci_u32",
        VSubrevCoCiU32 = 0x2a => "v_subrev_co_ci_u32",
        VFmacF32 = 0x2b => "v_fmac_f32",
        VFmamkF32 = 0x2c => "v_fmamk_f32",
        VFmaakF32 = 0x2d => "v_fmaak_f32",
        VCvtPkrtzF16F32 = 0x2f => "v_cvt_pkrtz_f16_f32",
        VAddF16 = 0x32 => "v_add_f16",
        VSubF16 = 0x33 => "v_sub_f16",
        VSubrevF16 = 0x34 => "v_subrev_f16",
        VMulF16 = 0x35 => "v_mul_f16",
        VFmacF16 = 0x36 => "v_fmac_f16",
        VFmamkF16 = 0x37 => "v_fmamk_f16",
        VFmaakF16 = 0x38 => "v_fmaak_f16",
        VMaxF16 = 0x39 => "v_max_f16",
        VMinF16 = 0x3a => "v_min_f16",
        VLdexpF16 = 0x3b => "v_ldexp_f16",
        VPkFmacF16 = 0x3c => "v_pk_fmac_f16",
    }
);
opcodes!(
    /// VOPC opcodes (also their VOP3-promoted forms, same raw value).
    VopcOp {
        VCmpFF32 = 0x0 => "v_cmp_f_f32",
        VCmpLtF32 = 0x1 => "v_cmp_lt_f32",
        VCmpEqF32 = 0x2 => "v_cmp_eq_f32",
        VCmpLeF32 = 0x3 => "v_cmp_le_f32",
        VCmpGtF32 = 0x4 => "v_cmp_gt_f32",
        VCmpLgF32 = 0x5 => "v_cmp_lg_f32",
        VCmpGeF32 = 0x6 => "v_cmp_ge_f32",
        VCmpOF32 = 0x7 => "v_cmp_o_f32",
        VCmpUF32 = 0x8 => "v_cmp_u_f32",
        VCmpNgeF32 = 0x9 => "v_cmp_nge_f32",
        VCmpNlgF32 = 0xa => "v_cmp_nlg_f32",
        VCmpNgtF32 = 0xb => "v_cmp_ngt_f32",
        VCmpNleF32 = 0xc => "v_cmp_nle_f32",
        VCmpNeqF32 = 0xd => "v_cmp_neq_f32",
        VCmpNltF32 = 0xe => "v_cmp_nlt_f32",
        VCmpTruF32 = 0xf => "v_cmp_tru_f32",
        VCmpxFF32 = 0x10 => "v_cmpx_f_f32",
        VCmpxLtF32 = 0x11 => "v_cmpx_lt_f32",
        VCmpxEqF32 = 0x12 => "v_cmpx_eq_f32",
        VCmpxLeF32 = 0x13 => "v_cmpx_le_f32",
        VCmpxGtF32 = 0x14 => "v_cmpx_gt_f32",
        VCmpxLgF32 = 0x15 => "v_cmpx_lg_f32",
        VCmpxGeF32 = 0x16 => "v_cmpx_ge_f32",
        VCmpxOF32 = 0x17 => "v_cmpx_o_f32",
        VCmpxUF32 = 0x18 => "v_cmpx_u_f32",
        VCmpxNgeF32 = 0x19 => "v_cmpx_nge_f32",
        VCmpxNlgF32 = 0x1a => "v_cmpx_nlg_f32",
        VCmpxNgtF32 = 0x1b => "v_cmpx_ngt_f32",
        VCmpxNleF32 = 0x1c => "v_cmpx_nle_f32",
        VCmpxNeqF32 = 0x1d => "v_cmpx_neq_f32",
        VCmpxNltF32 = 0x1e => "v_cmpx_nlt_f32",
        VCmpxTruF32 = 0x1f => "v_cmpx_tru_f32",
        VCmpFF64 = 0x20 => "v_cmp_f_f64",
        VCmpLtF64 = 0x21 => "v_cmp_lt_f64",
        VCmpEqF64 = 0x22 => "v_cmp_eq_f64",
        VCmpLeF64 = 0x23 => "v_cmp_le_f64",
        VCmpGtF64 = 0x24 => "v_cmp_gt_f64",
        VCmpLgF64 = 0x25 => "v_cmp_lg_f64",
        VCmpGeF64 = 0x26 => "v_cmp_ge_f64",
        VCmpOF64 = 0x27 => "v_cmp_o_f64",
        VCmpUF64 = 0x28 => "v_cmp_u_f64",
        VCmpNgeF64 = 0x29 => "v_cmp_nge_f64",
        VCmpNlgF64 = 0x2a => "v_cmp_nlg_f64",
        VCmpNgtF64 = 0x2b => "v_cmp_ngt_f64",
        VCmpNleF64 = 0x2c => "v_cmp_nle_f64",
        VCmpNeqF64 = 0x2d => "v_cmp_neq_f64",
        VCmpNltF64 = 0x2e => "v_cmp_nlt_f64",
        VCmpTruF64 = 0x2f => "v_cmp_tru_f64",
        VCmpxFF64 = 0x30 => "v_cmpx_f_f64",
        VCmpxLtF64 = 0x31 => "v_cmpx_lt_f64",
        VCmpxEqF64 = 0x32 => "v_cmpx_eq_f64",
        VCmpxLeF64 = 0x33 => "v_cmpx_le_f64",
        VCmpxGtF64 = 0x34 => "v_cmpx_gt_f64",
        VCmpxLgF64 = 0x35 => "v_cmpx_lg_f64",
        VCmpxGeF64 = 0x36 => "v_cmpx_ge_f64",
        VCmpxOF64 = 0x37 => "v_cmpx_o_f64",
        VCmpxUF64 = 0x38 => "v_cmpx_u_f64",
        VCmpxNgeF64 = 0x39 => "v_cmpx_nge_f64",
        VCmpxNlgF64 = 0x3a => "v_cmpx_nlg_f64",
        VCmpxNgtF64 = 0x3b => "v_cmpx_ngt_f64",
        VCmpxNleF64 = 0x3c => "v_cmpx_nle_f64",
        VCmpxNeqF64 = 0x3d => "v_cmpx_neq_f64",
        VCmpxNltF64 = 0x3e => "v_cmpx_nlt_f64",
        VCmpxTruF64 = 0x3f => "v_cmpx_tru_f64",
        VCmpFI32 = 0x80 => "v_cmp_f_i32",
        VCmpLtI32 = 0x81 => "v_cmp_lt_i32",
        VCmpEqI32 = 0x82 => "v_cmp_eq_i32",
        VCmpLeI32 = 0x83 => "v_cmp_le_i32",
        VCmpGtI32 = 0x84 => "v_cmp_gt_i32",
        VCmpNeI32 = 0x85 => "v_cmp_ne_i32",
        VCmpGeI32 = 0x86 => "v_cmp_ge_i32",
        VCmpTI32 = 0x87 => "v_cmp_t_i32",
        VCmpClassF32 = 0x88 => "v_cmp_class_f32",
        VCmpLtI16 = 0x89 => "v_cmp_lt_i16",
        VCmpEqI16 = 0x8a => "v_cmp_eq_i16",
        VCmpLeI16 = 0x8b => "v_cmp_le_i16",
        VCmpGtI16 = 0x8c => "v_cmp_gt_i16",
        VCmpNeI16 = 0x8d => "v_cmp_ne_i16",
        VCmpGeI16 = 0x8e => "v_cmp_ge_i16",
        VCmpClassF16 = 0x8f => "v_cmp_class_f16",
        VCmpxFI32 = 0x90 => "v_cmpx_f_i32",
        VCmpxLtI32 = 0x91 => "v_cmpx_lt_i32",
        VCmpxEqI32 = 0x92 => "v_cmpx_eq_i32",
        VCmpxLeI32 = 0x93 => "v_cmpx_le_i32",
        VCmpxGtI32 = 0x94 => "v_cmpx_gt_i32",
        VCmpxNeI32 = 0x95 => "v_cmpx_ne_i32",
        VCmpxGeI32 = 0x96 => "v_cmpx_ge_i32",
        VCmpxTI32 = 0x97 => "v_cmpx_t_i32",
        VCmpxClassF32 = 0x98 => "v_cmpx_class_f32",
        VCmpxLtI16 = 0x99 => "v_cmpx_lt_i16",
        VCmpxEqI16 = 0x9a => "v_cmpx_eq_i16",
        VCmpxLeI16 = 0x9b => "v_cmpx_le_i16",
        VCmpxGtI16 = 0x9c => "v_cmpx_gt_i16",
        VCmpxNeI16 = 0x9d => "v_cmpx_ne_i16",
        VCmpxGeI16 = 0x9e => "v_cmpx_ge_i16",
        VCmpxClassF16 = 0x9f => "v_cmpx_class_f16",
        VCmpFI64 = 0xa0 => "v_cmp_f_i64",
        VCmpLtI64 = 0xa1 => "v_cmp_lt_i64",
        VCmpEqI64 = 0xa2 => "v_cmp_eq_i64",
        VCmpLeI64 = 0xa3 => "v_cmp_le_i64",
        VCmpGtI64 = 0xa4 => "v_cmp_gt_i64",
        VCmpNeI64 = 0xa5 => "v_cmp_ne_i64",
        VCmpGeI64 = 0xa6 => "v_cmp_ge_i64",
        VCmpTI64 = 0xa7 => "v_cmp_t_i64",
        VCmpClassF64 = 0xa8 => "v_cmp_class_f64",
        VCmpLtU16 = 0xa9 => "v_cmp_lt_u16",
        VCmpEqU16 = 0xaa => "v_cmp_eq_u16",
        VCmpLeU16 = 0xab => "v_cmp_le_u16",
        VCmpGtU16 = 0xac => "v_cmp_gt_u16",
        VCmpNeU16 = 0xad => "v_cmp_ne_u16",
        VCmpGeU16 = 0xae => "v_cmp_ge_u16",
        VCmpxFI64 = 0xb0 => "v_cmpx_f_i64",
        VCmpxLtI64 = 0xb1 => "v_cmpx_lt_i64",
        VCmpxEqI64 = 0xb2 => "v_cmpx_eq_i64",
        VCmpxLeI64 = 0xb3 => "v_cmpx_le_i64",
        VCmpxGtI64 = 0xb4 => "v_cmpx_gt_i64",
        VCmpxNeI64 = 0xb5 => "v_cmpx_ne_i64",
        VCmpxGeI64 = 0xb6 => "v_cmpx_ge_i64",
        VCmpxTI64 = 0xb7 => "v_cmpx_t_i64",
        VCmpxClassF64 = 0xb8 => "v_cmpx_class_f64",
        VCmpxLtU16 = 0xb9 => "v_cmpx_lt_u16",
        VCmpxEqU16 = 0xba => "v_cmpx_eq_u16",
        VCmpxLeU16 = 0xbb => "v_cmpx_le_u16",
        VCmpxGtU16 = 0xbc => "v_cmpx_gt_u16",
        VCmpxNeU16 = 0xbd => "v_cmpx_ne_u16",
        VCmpxGeU16 = 0xbe => "v_cmpx_ge_u16",
        VCmpFU32 = 0xc0 => "v_cmp_f_u32",
        VCmpLtU32 = 0xc1 => "v_cmp_lt_u32",
        VCmpEqU32 = 0xc2 => "v_cmp_eq_u32",
        VCmpLeU32 = 0xc3 => "v_cmp_le_u32",
        VCmpGtU32 = 0xc4 => "v_cmp_gt_u32",
        VCmpNeU32 = 0xc5 => "v_cmp_ne_u32",
        VCmpGeU32 = 0xc6 => "v_cmp_ge_u32",
        VCmpTU32 = 0xc7 => "v_cmp_t_u32",
        VCmpFF16 = 0xc8 => "v_cmp_f_f16",
        VCmpLtF16 = 0xc9 => "v_cmp_lt_f16",
        VCmpEqF16 = 0xca => "v_cmp_eq_f16",
        VCmpLeF16 = 0xcb => "v_cmp_le_f16",
        VCmpGtF16 = 0xcc => "v_cmp_gt_f16",
        VCmpLgF16 = 0xcd => "v_cmp_lg_f16",
        VCmpGeF16 = 0xce => "v_cmp_ge_f16",
        VCmpOF16 = 0xcf => "v_cmp_o_f16",
        VCmpxFU32 = 0xd0 => "v_cmpx_f_u32",
        VCmpxLtU32 = 0xd1 => "v_cmpx_lt_u32",
        VCmpxEqU32 = 0xd2 => "v_cmpx_eq_u32",
        VCmpxLeU32 = 0xd3 => "v_cmpx_le_u32",
        VCmpxGtU32 = 0xd4 => "v_cmpx_gt_u32",
        VCmpxNeU32 = 0xd5 => "v_cmpx_ne_u32",
        VCmpxGeU32 = 0xd6 => "v_cmpx_ge_u32",
        VCmpxTU32 = 0xd7 => "v_cmpx_t_u32",
        VCmpxFF16 = 0xd8 => "v_cmpx_f_f16",
        VCmpxLtF16 = 0xd9 => "v_cmpx_lt_f16",
        VCmpxEqF16 = 0xda => "v_cmpx_eq_f16",
        VCmpxLeF16 = 0xdb => "v_cmpx_le_f16",
        VCmpxGtF16 = 0xdc => "v_cmpx_gt_f16",
        VCmpxLgF16 = 0xdd => "v_cmpx_lg_f16",
        VCmpxGeF16 = 0xde => "v_cmpx_ge_f16",
        VCmpxOF16 = 0xdf => "v_cmpx_o_f16",
        VCmpFU64 = 0xe0 => "v_cmp_f_u64",
        VCmpLtU64 = 0xe1 => "v_cmp_lt_u64",
        VCmpEqU64 = 0xe2 => "v_cmp_eq_u64",
        VCmpLeU64 = 0xe3 => "v_cmp_le_u64",
        VCmpGtU64 = 0xe4 => "v_cmp_gt_u64",
        VCmpNeU64 = 0xe5 => "v_cmp_ne_u64",
        VCmpGeU64 = 0xe6 => "v_cmp_ge_u64",
        VCmpTU64 = 0xe7 => "v_cmp_t_u64",
        VCmpUF16 = 0xe8 => "v_cmp_u_f16",
        VCmpNgeF16 = 0xe9 => "v_cmp_nge_f16",
        VCmpNlgF16 = 0xea => "v_cmp_nlg_f16",
        VCmpNgtF16 = 0xeb => "v_cmp_ngt_f16",
        VCmpNleF16 = 0xec => "v_cmp_nle_f16",
        VCmpNeqF16 = 0xed => "v_cmp_neq_f16",
        VCmpNltF16 = 0xee => "v_cmp_nlt_f16",
        VCmpTruF16 = 0xef => "v_cmp_tru_f16",
        VCmpxFU64 = 0xf0 => "v_cmpx_f_u64",
        VCmpxLtU64 = 0xf1 => "v_cmpx_lt_u64",
        VCmpxEqU64 = 0xf2 => "v_cmpx_eq_u64",
        VCmpxLeU64 = 0xf3 => "v_cmpx_le_u64",
        VCmpxGtU64 = 0xf4 => "v_cmpx_gt_u64",
        VCmpxNeU64 = 0xf5 => "v_cmpx_ne_u64",
        VCmpxGeU64 = 0xf6 => "v_cmpx_ge_u64",
        VCmpxTU64 = 0xf7 => "v_cmpx_t_u64",
        VCmpxUF16 = 0xf8 => "v_cmpx_u_f16",
        VCmpxNgeF16 = 0xf9 => "v_cmpx_nge_f16",
        VCmpxNlgF16 = 0xfa => "v_cmpx_nlg_f16",
        VCmpxNgtF16 = 0xfb => "v_cmpx_ngt_f16",
        VCmpxNleF16 = 0xfc => "v_cmpx_nle_f16",
        VCmpxNeqF16 = 0xfd => "v_cmpx_neq_f16",
        VCmpxNltF16 = 0xfe => "v_cmpx_nlt_f16",
        VCmpxTruF16 = 0xff => "v_cmpx_tru_f16",
    }
);
opcodes!(
    /// VOP3-only opcodes (full 10-bit VOP3 opcode; promoted VOP1/VOP2/VOPC ranges excluded).
    Vop3Op {
        VFmaLegacyF32 = 0x140 => "v_fma_legacy_f32",
        VMadI32I24 = 0x142 => "v_mad_i32_i24",
        VMadU32U24 = 0x143 => "v_mad_u32_u24",
        VCubeidF32 = 0x144 => "v_cubeid_f32",
        VCubescF32 = 0x145 => "v_cubesc_f32",
        VCubetcF32 = 0x146 => "v_cubetc_f32",
        VCubemaF32 = 0x147 => "v_cubema_f32",
        VBfeU32 = 0x148 => "v_bfe_u32",
        VBfeI32 = 0x149 => "v_bfe_i32",
        VBfiB32 = 0x14a => "v_bfi_b32",
        VFmaF32 = 0x14b => "v_fma_f32",
        VFmaF64 = 0x14c => "v_fma_f64",
        VLerpU8 = 0x14d => "v_lerp_u8",
        VAlignbitB32 = 0x14e => "v_alignbit_b32",
        VAlignbyteB32 = 0x14f => "v_alignbyte_b32",
        VMullitF32 = 0x150 => "v_mullit_f32",
        VMin3F32 = 0x151 => "v_min3_f32",
        VMin3I32 = 0x152 => "v_min3_i32",
        VMin3U32 = 0x153 => "v_min3_u32",
        VMax3F32 = 0x154 => "v_max3_f32",
        VMax3I32 = 0x155 => "v_max3_i32",
        VMax3U32 = 0x156 => "v_max3_u32",
        VMed3F32 = 0x157 => "v_med3_f32",
        VMed3I32 = 0x158 => "v_med3_i32",
        VMed3U32 = 0x159 => "v_med3_u32",
        VSadU8 = 0x15a => "v_sad_u8",
        VSadHiU8 = 0x15b => "v_sad_hi_u8",
        VSadU16 = 0x15c => "v_sad_u16",
        VSadU32 = 0x15d => "v_sad_u32",
        VCvtPkU8F32 = 0x15e => "v_cvt_pk_u8_f32",
        VDivFixupF32 = 0x15f => "v_div_fixup_f32",
        VDivFixupF64 = 0x160 => "v_div_fixup_f64",
        VAddF64 = 0x164 => "v_add_f64",
        VMulF64 = 0x165 => "v_mul_f64",
        VMinF64 = 0x166 => "v_min_f64",
        VMaxF64 = 0x167 => "v_max_f64",
        VLdexpF64 = 0x168 => "v_ldexp_f64",
        VMulLoU32 = 0x169 => "v_mul_lo_u32",
        VMulHiU32 = 0x16a => "v_mul_hi_u32",
        VMulHiI32 = 0x16c => "v_mul_hi_i32",
        VDivScaleF32 = 0x16d => "v_div_scale_f32",
        VDivScaleF64 = 0x16e => "v_div_scale_f64",
        VDivFmasF32 = 0x16f => "v_div_fmas_f32",
        VDivFmasF64 = 0x170 => "v_div_fmas_f64",
        VMsadU8 = 0x171 => "v_msad_u8",
        VQsadPkU16U8 = 0x172 => "v_qsad_pk_u16_u8",
        VMqsadPkU16U8 = 0x173 => "v_mqsad_pk_u16_u8",
        VTrigPreopF64 = 0x174 => "v_trig_preop_f64",
        VMqsadU32U8 = 0x175 => "v_mqsad_u32_u8",
        VMadU64U32 = 0x176 => "v_mad_u64_u32",
        VMadI64I32 = 0x177 => "v_mad_i64_i32",
        VXor3B32 = 0x178 => "v_xor3_b32",
        VLshlrevB64 = 0x2ff => "v_lshlrev_b64",
        VLshrrevB64 = 0x300 => "v_lshrrev_b64",
        VAshrrevI64 = 0x301 => "v_ashrrev_i64",
        VAddNcU16 = 0x303 => "v_add_nc_u16",
        VSubNcU16 = 0x304 => "v_sub_nc_u16",
        VMulLoU16 = 0x305 => "v_mul_lo_u16",
        VLshrrevB16 = 0x307 => "v_lshrrev_b16",
        VAshrrevI16 = 0x308 => "v_ashrrev_i16",
        VMaxU16 = 0x309 => "v_max_u16",
        VMaxI16 = 0x30a => "v_max_i16",
        VMinU16 = 0x30b => "v_min_u16",
        VMinI16 = 0x30c => "v_min_i16",
        VAddNcI16 = 0x30d => "v_add_nc_i16",
        VSubNcI16 = 0x30e => "v_sub_nc_i16",
        VAddCoU32 = 0x30f => "v_add_co_u32",
        VSubCoU32 = 0x310 => "v_sub_co_u32",
        VPackB32F16 = 0x311 => "v_pack_b32_f16",
        VCvtPknormI16F16 = 0x312 => "v_cvt_pknorm_i16_f16",
        VCvtPknormU16F16 = 0x313 => "v_cvt_pknorm_u16_f16",
        VLshlrevB16 = 0x314 => "v_lshlrev_b16",
        VSubrevCoU32 = 0x319 => "v_subrev_co_u32",
        VMadU16 = 0x340 => "v_mad_u16",
        VPermB32 = 0x344 => "v_perm_b32",
        VXadU32 = 0x345 => "v_xad_u32",
        VLshlAddU32 = 0x346 => "v_lshl_add_u32",
        VAddLshlU32 = 0x347 => "v_add_lshl_u32",
        VFmaF16 = 0x34b => "v_fma_f16",
        VMin3F16 = 0x351 => "v_min3_f16",
        VMin3I16 = 0x352 => "v_min3_i16",
        VMin3U16 = 0x353 => "v_min3_u16",
        VMax3F16 = 0x354 => "v_max3_f16",
        VMax3I16 = 0x355 => "v_max3_i16",
        VMax3U16 = 0x356 => "v_max3_u16",
        VMed3F16 = 0x357 => "v_med3_f16",
        VMed3I16 = 0x358 => "v_med3_i16",
        VMed3U16 = 0x359 => "v_med3_u16",
        VMadI16 = 0x35e => "v_mad_i16",
        VDivFixupF16 = 0x35f => "v_div_fixup_f16",
        VReadlaneB32 = 0x360 => "v_readlane_b32",
        VWritelaneB32 = 0x361 => "v_writelane_b32",
        VLdexpF32 = 0x362 => "v_ldexp_f32",
        VBfmB32 = 0x363 => "v_bfm_b32",
        VBcntU32B32 = 0x364 => "v_bcnt_u32_b32",
        VMbcntLoU32B32 = 0x365 => "v_mbcnt_lo_u32_b32",
        VMbcntHiU32B32 = 0x366 => "v_mbcnt_hi_u32_b32",
        VCvtPknormI16F32 = 0x368 => "v_cvt_pknorm_i16_f32",
        VCvtPknormU16F32 = 0x369 => "v_cvt_pknorm_u16_f32",
        VCvtPkU16U32 = 0x36a => "v_cvt_pk_u16_u32",
        VCvtPkI16I32 = 0x36b => "v_cvt_pk_i16_i32",
        VAdd3U32 = 0x36d => "v_add3_u32",
        VLshlOrB32 = 0x36f => "v_lshl_or_b32",
        VAndOrB32 = 0x371 => "v_and_or_b32",
        VOr3B32 = 0x372 => "v_or3_b32",
        VMadU32U16 = 0x373 => "v_mad_u32_u16",
        VMadI32I16 = 0x375 => "v_mad_i32_i16",
        VSubNcI32 = 0x376 => "v_sub_nc_i32",
        VPermlane16B32 = 0x377 => "v_permlane16_b32",
        VPermlanex16B32 = 0x378 => "v_permlanex16_b32",
        VAddNcI32 = 0x37f => "v_add_nc_i32",
    }
);

const G0: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G1: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, SC)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G4: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G5: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, SC)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G6: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 2, R, SC)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G7: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 2, R, SC)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G8: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 1, R, SC)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G9: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G10: Sig = Sig { opds: &[o(F::Ssrc0, 2, R, RG)], imp: Implicit::NONE, imm: false, flow: Flow::Indirect };
const G11: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, RG)], imp: Implicit::NONE, imm: false, flow: Flow::Indirect };
const G12: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, SC)], imp: Implicit::NONE.with(Implicit::READ_EXEC).with(Implicit::WRITE_EXEC).with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G13: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, RG)], imp: Implicit::NONE.with(Implicit::READ_M0), imm: false, flow: Flow::Next };
const G14: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, RG)], imp: Implicit::NONE.with(Implicit::READ_M0), imm: false, flow: Flow::Next };
const G15: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC)], imp: Implicit::NONE.with(Implicit::READ_M0), imm: false, flow: Flow::Next };
const G16: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, SC)], imp: Implicit::NONE.with(Implicit::READ_M0), imm: false, flow: Flow::Next };
const G17: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC)], imp: Implicit::NONE.with(Implicit::READ_EXEC).with(Implicit::WRITE_EXEC).with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G18: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC), o(F::Ssrc1, 1, R, SC)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G19: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC), o(F::Ssrc1, 1, R, SC)], imp: Implicit::NONE.with(Implicit::READ_SCC).with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G20: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC), o(F::Ssrc1, 1, R, SC)], imp: Implicit::NONE.with(Implicit::READ_SCC), imm: false, flow: Flow::Next };
const G21: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, SC), o(F::Ssrc1, 2, R, SC)], imp: Implicit::NONE.with(Implicit::READ_SCC), imm: false, flow: Flow::Next };
const G22: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, SC), o(F::Ssrc1, 2, R, SC)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G23: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, SC), o(F::Ssrc1, 1, R, SC)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G24: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC), o(F::Ssrc1, 1, R, SC)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G25: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 1, R, SC), o(F::Ssrc1, 1, R, SC)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G26: Sig = Sig { opds: &[o(F::Ssrc0, 1, R, SC), o(F::Ssrc1, 1, R, SC)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G27: Sig = Sig { opds: &[o(F::Ssrc0, 2, R, SC), o(F::Ssrc1, 1, R, SC)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G28: Sig = Sig { opds: &[o(F::Ssrc0, 2, R, SC), o(F::Ssrc1, 2, R, SC)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: false, flow: Flow::Next };
const G29: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN)], imp: Implicit::NONE, imm: true, flow: Flow::Next };
const G30: Sig = Sig { opds: &[], imp: Implicit::NONE, imm: true, flow: Flow::Next };
const G32: Sig = Sig { opds: &[o(F::Sdst, 1, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_SCC), imm: true, flow: Flow::Next };
const G34: Sig = Sig { opds: &[o(F::Sdst, 1, R, AN)], imp: Implicit::NONE, imm: true, flow: Flow::Next };
const G35: Sig = Sig { opds: &[o(F::Lit, 1, R, AN)], imp: Implicit::NONE, imm: true, flow: Flow::Next };
const G36: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN)], imp: Implicit::NONE, imm: true, flow: Flow::Indirect };
const G37: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN)], imp: Implicit::NONE.with(Implicit::READ_EXEC).with(Implicit::WRITE_EXEC), imm: true, flow: Flow::Indirect };
const G38: Sig = Sig { opds: &[], imp: Implicit::NONE, imm: false, flow: Flow::End };
const G39: Sig = Sig { opds: &[], imp: Implicit::NONE, imm: true, flow: Flow::Jump };
const G40: Sig = Sig { opds: &[], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G41: Sig = Sig { opds: &[], imp: Implicit::NONE.with(Implicit::READ_SCC), imm: true, flow: Flow::Cond(BranchCond::Scc0) };
const G42: Sig = Sig { opds: &[], imp: Implicit::NONE.with(Implicit::READ_SCC), imm: true, flow: Flow::Cond(BranchCond::Scc1) };
const G43: Sig = Sig { opds: &[], imp: Implicit::NONE.with(Implicit::READ_VCC), imm: true, flow: Flow::Cond(BranchCond::Vccz) };
const G44: Sig = Sig { opds: &[], imp: Implicit::NONE.with(Implicit::READ_VCC), imm: true, flow: Flow::Cond(BranchCond::Vccnz) };
const G45: Sig = Sig { opds: &[], imp: Implicit::NONE.with(Implicit::READ_EXEC), imm: true, flow: Flow::Cond(BranchCond::Execz) };
const G46: Sig = Sig { opds: &[], imp: Implicit::NONE.with(Implicit::READ_EXEC), imm: true, flow: Flow::Cond(BranchCond::Execnz) };
const G47: Sig = Sig { opds: &[], imp: Implicit::NONE.with(Implicit::READ_M0), imm: true, flow: Flow::Next };
const G48: Sig = Sig { opds: &[], imp: Implicit::NONE, imm: true, flow: Flow::Indirect };
const G49: Sig = Sig { opds: &[], imp: Implicit::NONE.with(Implicit::READ_M0), imm: false, flow: Flow::Next };
const G50: Sig = Sig { opds: &[], imp: Implicit::NONE, imm: false, flow: Flow::Indirect };
const G51: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G52: Sig = Sig { opds: &[o(F::Vsdst, 1, W, AN), o(F::Src0, 1, R, VG)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G53: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 2, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G54: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Src0, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G55: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Src0, 2, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G56: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN)], imp: Implicit::NONE.with(Implicit::READ_M0), imm: false, flow: Flow::Next };
const G57: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, VG)], imp: Implicit::NONE.with(Implicit::READ_M0), imm: false, flow: Flow::Next };
const G58: Sig = Sig { opds: &[o(F::Vdst, 1, RW, AN), o(F::Src0, 1, RW, VG)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G59: Sig = Sig { opds: &[o(F::Vdst, 1, RW, AN), o(F::Src0, 1, RW, VG)], imp: Implicit::NONE.with(Implicit::READ_M0), imm: false, flow: Flow::Next };
const G60: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Vsrc1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::READ_VCC), imm: false, flow: Flow::Next };
const G61: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN), o(F::Src2, MASK|1, R, RG)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G62: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Vsrc1, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G63: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G64: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Vsrc1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::READ_VCC).with(Implicit::WRITE_VCC), imm: false, flow: Flow::Next };
const G65: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Sdst3, MASK|1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN), o(F::Src2, MASK|1, R, RG)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G66: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Vsrc1, 1, R, AN), o(F::Lit, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G67: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Vsrc1, 1, R, AN), o(F::Lit, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G68: Sig = Sig { opds: &[o(F::Src0, 1, R, AN), o(F::Vsrc1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_VCC), imm: false, flow: Flow::Next };
const G69: Sig = Sig { opds: &[o(F::Vsdst, MASK|1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G70: Sig = Sig { opds: &[o(F::Src0, 1, R, AN), o(F::Vsrc1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_EXEC), imm: false, flow: Flow::Next };
const G71: Sig = Sig { opds: &[o(F::Cmpx, 0, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_EXEC), imm: false, flow: Flow::Next };
const G72: Sig = Sig { opds: &[o(F::Src0, 2, R, AN), o(F::Vsrc1, 2, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_VCC), imm: false, flow: Flow::Next };
const G73: Sig = Sig { opds: &[o(F::Vsdst, MASK|1, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 2, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G74: Sig = Sig { opds: &[o(F::Src0, 2, R, AN), o(F::Vsrc1, 2, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_EXEC), imm: false, flow: Flow::Next };
const G75: Sig = Sig { opds: &[o(F::Cmpx, 0, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 2, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_EXEC), imm: false, flow: Flow::Next };
const G76: Sig = Sig { opds: &[o(F::Src0, 2, R, AN), o(F::Vsrc1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_VCC), imm: false, flow: Flow::Next };
const G77: Sig = Sig { opds: &[o(F::Vsdst, MASK|1, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G78: Sig = Sig { opds: &[o(F::Src0, 2, R, AN), o(F::Vsrc1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_EXEC), imm: false, flow: Flow::Next };
const G79: Sig = Sig { opds: &[o(F::Cmpx, 0, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::WRITE_EXEC), imm: false, flow: Flow::Next };
const G80: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN), o(F::Src2, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G81: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 2, R, AN), o(F::Src2, 2, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G82: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 2, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G83: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G84: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Sdst3, MASK|1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN), o(F::Src2, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G85: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Sdst3, MASK|1, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 2, R, AN), o(F::Src2, 2, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G86: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN), o(F::Src2, 1, R, AN)], imp: Implicit::NONE.with(Implicit::READ_VCC), imm: false, flow: Flow::Next };
const G87: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 2, R, AN), o(F::Src2, 2, R, AN)], imp: Implicit::NONE.with(Implicit::READ_VCC), imm: false, flow: Flow::Next };
const G88: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 1, R, AN), o(F::Src2, 2, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G89: Sig = Sig { opds: &[o(F::Vdst, 4, W, AN), o(F::Src0, 2, R, AN), o(F::Src1, 1, R, AN), o(F::Src2, 4, R, VG)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G90: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Sdst3, MASK|1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN), o(F::Src2, 2, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G91: Sig = Sig { opds: &[o(F::Vdst, 2, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 2, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G92: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Sdst3, MASK|1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G93: Sig = Sig { opds: &[o(F::Vsdst, 1, W, AN), o(F::Src0, 1, R, VG), o(F::Src1, 1, R, SC)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
const G95: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, VG), o(F::Src1, 1, R, SC), o(F::Src2, 1, R, SC)], imp: Implicit::NONE, imm: false, flow: Flow::Next };
// Destination-reading variants (`Implicit::READS_DST`): the old `dst` value is an input but is not repeated in `src`.
const G96: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Vsrc1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::READS_DST), imm: false, flow: Flow::Next };
const G97: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN)], imp: Implicit::NONE.with(Implicit::READS_DST), imm: false, flow: Flow::Next };
const G98: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC)], imp: Implicit::NONE.with(Implicit::READ_SCC).with(Implicit::READS_DST), imm: false, flow: Flow::Next };
const G99: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 2, R, SC)], imp: Implicit::NONE.with(Implicit::READ_SCC).with(Implicit::READS_DST), imm: false, flow: Flow::Next };
const G100: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN)], imp: Implicit::NONE.with(Implicit::READ_SCC).with(Implicit::READS_DST), imm: true, flow: Flow::Next };
const G101: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN)], imp: Implicit::NONE.with(Implicit::WRITE_SCC).with(Implicit::READS_DST), imm: true, flow: Flow::Next };
const G102: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN)], imp: Implicit::NONE.with(Implicit::READS_DST), imm: true, flow: Flow::Next };
const G103: Sig = Sig { opds: &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, SC), o(F::Src1, 1, R, SC)], imp: Implicit::NONE.with(Implicit::READS_DST), imm: false, flow: Flow::Next };
const G104: Sig = Sig { opds: &[o(F::Sdst, 1, W, AN), o(F::Ssrc0, 1, R, SC)], imp: Implicit::NONE.with(Implicit::READS_DST), imm: false, flow: Flow::Next };
const G105: Sig = Sig { opds: &[o(F::Sdst, 2, W, AN), o(F::Ssrc0, 1, R, SC)], imp: Implicit::NONE.with(Implicit::READS_DST), imm: false, flow: Flow::Next };

impl Sop1Op {
    /// Operand signature (explicit operands, implicit effects, control flow).
    pub(crate) const fn sig(self) -> Sig {
        match self {
            Self::SMovB32 | Self::SBrevB32 | Self::SFf0I32B32 | Self::SFf1I32B32 | Self::SFlbitI32B32 | Self::SFlbitI32 | Self::SSextI32I8 | Self::SSextI32I16 => G0,
            Self::SBitset0B32 | Self::SBitset1B32 => G104,
            Self::SMovB64 | Self::SBrevB64 => G1,
            Self::SCmovB32 => G98,
            Self::SCmovB64 => G99,
            Self::SNotB32 | Self::SWqmB32 | Self::SBcnt0I32B32 | Self::SBcnt1I32B32 | Self::SQuadmaskB32 | Self::SAbsI32 => G4,
            Self::SNotB64 | Self::SWqmB64 | Self::SQuadmaskB64 => G5,
            Self::SBcnt0I32B64 | Self::SBcnt1I32B64 => G6,
            Self::SFf0I32B64 | Self::SFf1I32B64 | Self::SFlbitI32B64 | Self::SFlbitI32I64 => G7,
            Self::SBitreplicateB64B32 => G8,
            Self::SBitset0B64 | Self::SBitset1B64 => G105,
            Self::SGetpcB64 => G9,
            Self::SSetpcB64 | Self::SRfeB64 => G10,
            Self::SSwappcB64 => G11,
            Self::SAndSaveexecB64 | Self::SOrSaveexecB64 | Self::SXorSaveexecB64 | Self::SAndn2SaveexecB64 | Self::SOrn2SaveexecB64 | Self::SNandSaveexecB64 | Self::SNorSaveexecB64 | Self::SXnorSaveexecB64 | Self::SAndn1SaveexecB64 | Self::SOrn1SaveexecB64 | Self::SAndn1WrexecB64 | Self::SAndn2WrexecB64 => G12,
            Self::SMovrelsB32 | Self::SMovrelsd2B32 => G13,
            Self::SMovrelsB64 => G14,
            Self::SMovreldB32 => G15,
            Self::SMovreldB64 => G16,
            Self::SAndSaveexecB32 | Self::SOrSaveexecB32 | Self::SXorSaveexecB32 | Self::SAndn2SaveexecB32 | Self::SOrn2SaveexecB32 | Self::SNandSaveexecB32 | Self::SNorSaveexecB32 | Self::SXnorSaveexecB32 | Self::SAndn1SaveexecB32 | Self::SOrn1SaveexecB32 | Self::SAndn1WrexecB32 | Self::SAndn2WrexecB32 => G17,
        }
    }
}

impl Sop2Op {
    /// Operand signature (explicit operands, implicit effects, control flow).
    pub(crate) const fn sig(self) -> Sig {
        match self {
            Self::SAddU32 | Self::SSubU32 | Self::SAddI32 | Self::SSubI32 | Self::SMinI32 | Self::SMinU32 | Self::SMaxI32 | Self::SMaxU32 | Self::SAndB32 | Self::SOrB32 | Self::SXorB32 | Self::SAndn2B32 | Self::SOrn2B32 | Self::SNandB32 | Self::SNorB32 | Self::SXnorB32 | Self::SLshlB32 | Self::SLshrB32 | Self::SAshrI32 | Self::SBfeU32 | Self::SBfeI32 | Self::SAbsdiffI32 | Self::SLshl1AddU32 | Self::SLshl2AddU32 | Self::SLshl3AddU32 | Self::SLshl4AddU32 => G18,
            Self::SAddcU32 | Self::SSubbU32 => G19,
            Self::SCselectB32 => G20,
            Self::SCselectB64 => G21,
            Self::SAndB64 | Self::SOrB64 | Self::SXorB64 | Self::SAndn2B64 | Self::SOrn2B64 | Self::SNandB64 | Self::SNorB64 | Self::SXnorB64 => G22,
            Self::SLshlB64 | Self::SLshrB64 | Self::SAshrI64 | Self::SBfeU64 | Self::SBfeI64 => G23,
            Self::SBfmB32 | Self::SMulI32 | Self::SPackLlB32B16 | Self::SPackLhB32B16 | Self::SPackHhB32B16 | Self::SMulHiU32 | Self::SMulHiI32 => G24,
            Self::SBfmB64 => G25,
        }
    }
}

impl SopcOp {
    /// Operand signature (explicit operands, implicit effects, control flow).
    pub(crate) const fn sig(self) -> Sig {
        match self {
            Self::SCmpEqI32 | Self::SCmpLgI32 | Self::SCmpGtI32 | Self::SCmpGeI32 | Self::SCmpLtI32 | Self::SCmpLeI32 | Self::SCmpEqU32 | Self::SCmpLgU32 | Self::SCmpGtU32 | Self::SCmpGeU32 | Self::SCmpLtU32 | Self::SCmpLeU32 | Self::SBitcmp0B32 | Self::SBitcmp1B32 => G26,
            Self::SBitcmp0B64 | Self::SBitcmp1B64 => G27,
            Self::SCmpEqU64 | Self::SCmpLgU64 => G28,
        }
    }
}

impl SopkOp {
    /// Operand signature (explicit operands, implicit effects, control flow).
    pub(crate) const fn sig(self) -> Sig {
        match self {
            Self::SMovkI32 | Self::SGetregB32 => G29,
            Self::SMulkI32 => G102,
            Self::SVersion => G30,
            Self::SCmovkI32 => G100,
            Self::SCmpkEqI32 | Self::SCmpkLgI32 | Self::SCmpkGtI32 | Self::SCmpkGeI32 | Self::SCmpkLtI32 | Self::SCmpkLeI32 | Self::SCmpkEqU32 | Self::SCmpkLgU32 | Self::SCmpkGtU32 | Self::SCmpkGeU32 | Self::SCmpkLtU32 | Self::SCmpkLeU32 => G32,
            Self::SAddkI32 => G101,
            Self::SSetregB32 | Self::SWaitcntVscnt | Self::SWaitcntVmcnt | Self::SWaitcntExpcnt | Self::SWaitcntLgkmcnt => G34,
            Self::SSetregImm32B32 => G35,
            Self::SCallB64 => G36,
            Self::SSubvectorLoopBegin | Self::SSubvectorLoopEnd => G37,
        }
    }
}

impl SoppOp {
    /// Operand signature (explicit operands, implicit effects, control flow).
    pub(crate) const fn sig(self) -> Sig {
        match self {
            Self::SNop | Self::SSetkill | Self::SWaitcnt | Self::SSethalt | Self::SSleep | Self::SSetprio | Self::SIncperflevel | Self::SDecperflevel | Self::SInstPrefetch | Self::SClause | Self::SWaitcntDepctr | Self::SRoundMode | Self::SDenormMode | Self::STtracedataImm => G30,
            Self::SEndpgm | Self::SEndpgmSaved | Self::SEndpgmOrderedPsDone => G38,
            Self::SBranch => G39,
            Self::SWakeup | Self::SBarrier | Self::SIcacheInv => G40,
            Self::SCbranchScc0 => G41,
            Self::SCbranchScc1 => G42,
            Self::SCbranchVccz => G43,
            Self::SCbranchVccnz => G44,
            Self::SCbranchExecz => G45,
            Self::SCbranchExecnz => G46,
            Self::SSendmsg | Self::SSendmsghalt => G47,
            Self::STrap | Self::SCbranchCdbgsys | Self::SCbranchCdbguser | Self::SCbranchCdbgsysOrUser | Self::SCbranchCdbgsysAndUser => G48,
            Self::STtracedata => G49,
            Self::SCodeEnd => G50,
        }
    }
}

impl Vop1Op {
    /// Operand signature of the 32-bit (`_e32`) form.
    pub(crate) const fn sig32(self) -> Sig {
        match self {
            Self::VNop | Self::VPipeflush | Self::VClrexcp => G40,
            Self::VMovB32 | Self::VCvtF32I32 | Self::VCvtF32U32 | Self::VCvtU32F32 | Self::VCvtI32F32 | Self::VCvtF16F32 | Self::VCvtF32F16 | Self::VCvtRpiI32F32 | Self::VCvtFlrI32F32 | Self::VCvtOffF32I4 | Self::VCvtF32Ubyte0 | Self::VCvtF32Ubyte1 | Self::VCvtF32Ubyte2 | Self::VCvtF32Ubyte3 | Self::VFractF32 | Self::VTruncF32 | Self::VCeilF32 | Self::VRndneF32 | Self::VFloorF32 | Self::VExpF32 | Self::VLogF32 | Self::VRcpF32 | Self::VRcpIflagF32 | Self::VRsqF32 | Self::VSqrtF32 | Self::VSinF32 | Self::VCosF32 | Self::VNotB32 | Self::VBfrevB32 | Self::VFfbhU32 | Self::VFfblB32 | Self::VFfbhI32 | Self::VFrexpExpI32F32 | Self::VFrexpMantF32 | Self::VCvtF16U16 | Self::VCvtF16I16 | Self::VCvtU16F16 | Self::VCvtI16F16 | Self::VRcpF16 | Self::VSqrtF16 | Self::VRsqF16 | Self::VLogF16 | Self::VExpF16 | Self::VFrexpMantF16 | Self::VFrexpExpI16F16 | Self::VFloorF16 | Self::VCeilF16 | Self::VTruncF16 | Self::VRndneF16 | Self::VFractF16 | Self::VSinF16 | Self::VCosF16 | Self::VSatPkU8I16 | Self::VCvtNormI16F16 | Self::VCvtNormU16F16 => G51,
            Self::VReadfirstlaneB32 => G52,
            Self::VCvtI32F64 | Self::VCvtF32F64 | Self::VCvtU32F64 | Self::VFrexpExpI32F64 => G53,
            Self::VCvtF64I32 | Self::VCvtF64F32 | Self::VCvtF64U32 => G54,
            Self::VTruncF64 | Self::VCeilF64 | Self::VRndneF64 | Self::VFloorF64 | Self::VRcpF64 | Self::VRsqF64 | Self::VSqrtF64 | Self::VFrexpMantF64 | Self::VFractF64 => G55,
            Self::VMovreldB32 => G56,
            Self::VMovrelsB32 | Self::VMovrelsdB32 | Self::VMovrelsd2B32 => G57,
            Self::VSwapB32 => G58,
            Self::VSwaprelB32 => G59,
        }
    }

    /// Operand signature of the VOP3 (`_e64`) form, `None` if the op has no VOP3 encoding.
    pub(crate) const fn sig64(self) -> Option<Sig> {
        match self {
            Self::VNop | Self::VPipeflush | Self::VClrexcp => Some(G40),
            Self::VMovB32 | Self::VCvtF32I32 | Self::VCvtF32U32 | Self::VCvtU32F32 | Self::VCvtI32F32 | Self::VCvtF16F32 | Self::VCvtF32F16 | Self::VCvtRpiI32F32 | Self::VCvtFlrI32F32 | Self::VCvtOffF32I4 | Self::VCvtF32Ubyte0 | Self::VCvtF32Ubyte1 | Self::VCvtF32Ubyte2 | Self::VCvtF32Ubyte3 | Self::VFractF32 | Self::VTruncF32 | Self::VCeilF32 | Self::VRndneF32 | Self::VFloorF32 | Self::VExpF32 | Self::VLogF32 | Self::VRcpF32 | Self::VRcpIflagF32 | Self::VRsqF32 | Self::VSqrtF32 | Self::VSinF32 | Self::VCosF32 | Self::VNotB32 | Self::VBfrevB32 | Self::VFfbhU32 | Self::VFfblB32 | Self::VFfbhI32 | Self::VFrexpExpI32F32 | Self::VFrexpMantF32 | Self::VCvtF16U16 | Self::VCvtF16I16 | Self::VCvtU16F16 | Self::VCvtI16F16 | Self::VRcpF16 | Self::VSqrtF16 | Self::VRsqF16 | Self::VLogF16 | Self::VExpF16 | Self::VFrexpMantF16 | Self::VFrexpExpI16F16 | Self::VFloorF16 | Self::VCeilF16 | Self::VTruncF16 | Self::VRndneF16 | Self::VFractF16 | Self::VSinF16 | Self::VCosF16 | Self::VSatPkU8I16 | Self::VCvtNormI16F16 | Self::VCvtNormU16F16 => Some(G51),
            Self::VReadfirstlaneB32 => Some(G52),
            Self::VCvtI32F64 | Self::VCvtF32F64 | Self::VCvtU32F64 | Self::VFrexpExpI32F64 => Some(G53),
            Self::VCvtF64I32 | Self::VCvtF64F32 | Self::VCvtF64U32 => Some(G54),
            Self::VTruncF64 | Self::VCeilF64 | Self::VRndneF64 | Self::VFloorF64 | Self::VRcpF64 | Self::VRsqF64 | Self::VSqrtF64 | Self::VFrexpMantF64 | Self::VFractF64 => Some(G55),
            Self::VMovreldB32 => Some(G56),
            Self::VMovrelsB32 | Self::VMovrelsdB32 | Self::VMovrelsd2B32 => Some(G57),
            Self::VSwapB32 | Self::VSwaprelB32 => None,
        }
    }
}

impl Vop2Op {
    /// Operand signature of the 32-bit (`_e32`) form.
    pub(crate) const fn sig32(self) -> Sig {
        match self {
            Self::VCndmaskB32 => G60,
            Self::VAddF32 | Self::VSubF32 | Self::VSubrevF32 | Self::VMulLegacyF32 | Self::VMulF32 | Self::VMulI32I24 | Self::VMulHiI32I24 | Self::VMulU32U24 | Self::VMulHiU32U24 | Self::VMinF32 | Self::VMaxF32 | Self::VMinI32 | Self::VMaxI32 | Self::VMinU32 | Self::VMaxU32 | Self::VLshrrevB32 | Self::VAshrrevI32 | Self::VLshlrevB32 | Self::VAndB32 | Self::VOrB32 | Self::VXorB32 | Self::VXnorB32 | Self::VAddNcU32 | Self::VSubNcU32 | Self::VSubrevNcU32 | Self::VCvtPkrtzF16F32 | Self::VAddF16 | Self::VSubF16 | Self::VSubrevF16 | Self::VMulF16 | Self::VMaxF16 | Self::VMinF16 | Self::VLdexpF16 => G62,
            Self::VDot2cF32F16 | Self::VDot4cI32I8 | Self::VFmacLegacyF32 | Self::VFmacF32 | Self::VFmacF16 | Self::VPkFmacF16 => G96,
            Self::VAddCoCiU32 | Self::VSubCoCiU32 | Self::VSubrevCoCiU32 => G64,
            Self::VFmamkF32 | Self::VFmamkF16 => G66,
            Self::VFmaakF32 | Self::VFmaakF16 => G67,
        }
    }

    /// Operand signature of the VOP3 (`_e64`) form, `None` if the op has no VOP3 encoding.
    pub(crate) const fn sig64(self) -> Option<Sig> {
        match self {
            Self::VCndmaskB32 => Some(G61),
            Self::VAddF32 | Self::VSubF32 | Self::VSubrevF32 | Self::VMulLegacyF32 | Self::VMulF32 | Self::VMulI32I24 | Self::VMulHiI32I24 | Self::VMulU32U24 | Self::VMulHiU32U24 | Self::VMinF32 | Self::VMaxF32 | Self::VMinI32 | Self::VMaxI32 | Self::VMinU32 | Self::VMaxU32 | Self::VLshrrevB32 | Self::VAshrrevI32 | Self::VLshlrevB32 | Self::VAndB32 | Self::VOrB32 | Self::VXorB32 | Self::VXnorB32 | Self::VAddNcU32 | Self::VSubNcU32 | Self::VSubrevNcU32 | Self::VCvtPkrtzF16F32 | Self::VAddF16 | Self::VSubF16 | Self::VSubrevF16 | Self::VMulF16 | Self::VMaxF16 | Self::VMinF16 | Self::VLdexpF16 => Some(G63),
            Self::VFmacLegacyF32 | Self::VFmacF32 | Self::VFmacF16 => Some(G97),
            Self::VAddCoCiU32 | Self::VSubCoCiU32 | Self::VSubrevCoCiU32 => Some(G65),
            Self::VDot2cF32F16 | Self::VDot4cI32I8 | Self::VFmamkF32 | Self::VFmaakF32 | Self::VFmamkF16 | Self::VFmaakF16 | Self::VPkFmacF16 => None,
        }
    }
}

impl VopcOp {
    /// Operand signature of the 32-bit (`_e32`) form.
    pub(crate) const fn sig32(self) -> Sig {
        match self {
            Self::VCmpFF32 | Self::VCmpLtF32 | Self::VCmpEqF32 | Self::VCmpLeF32 | Self::VCmpGtF32 | Self::VCmpLgF32 | Self::VCmpGeF32 | Self::VCmpOF32 | Self::VCmpUF32 | Self::VCmpNgeF32 | Self::VCmpNlgF32 | Self::VCmpNgtF32 | Self::VCmpNleF32 | Self::VCmpNeqF32 | Self::VCmpNltF32 | Self::VCmpTruF32 | Self::VCmpFI32 | Self::VCmpLtI32 | Self::VCmpEqI32 | Self::VCmpLeI32 | Self::VCmpGtI32 | Self::VCmpNeI32 | Self::VCmpGeI32 | Self::VCmpTI32 | Self::VCmpClassF32 | Self::VCmpLtI16 | Self::VCmpEqI16 | Self::VCmpLeI16 | Self::VCmpGtI16 | Self::VCmpNeI16 | Self::VCmpGeI16 | Self::VCmpClassF16 | Self::VCmpLtU16 | Self::VCmpEqU16 | Self::VCmpLeU16 | Self::VCmpGtU16 | Self::VCmpNeU16 | Self::VCmpGeU16 | Self::VCmpFU32 | Self::VCmpLtU32 | Self::VCmpEqU32 | Self::VCmpLeU32 | Self::VCmpGtU32 | Self::VCmpNeU32 | Self::VCmpGeU32 | Self::VCmpTU32 | Self::VCmpFF16 | Self::VCmpLtF16 | Self::VCmpEqF16 | Self::VCmpLeF16 | Self::VCmpGtF16 | Self::VCmpLgF16 | Self::VCmpGeF16 | Self::VCmpOF16 | Self::VCmpUF16 | Self::VCmpNgeF16 | Self::VCmpNlgF16 | Self::VCmpNgtF16 | Self::VCmpNleF16 | Self::VCmpNeqF16 | Self::VCmpNltF16 | Self::VCmpTruF16 => G68,
            Self::VCmpxFF32 | Self::VCmpxLtF32 | Self::VCmpxEqF32 | Self::VCmpxLeF32 | Self::VCmpxGtF32 | Self::VCmpxLgF32 | Self::VCmpxGeF32 | Self::VCmpxOF32 | Self::VCmpxUF32 | Self::VCmpxNgeF32 | Self::VCmpxNlgF32 | Self::VCmpxNgtF32 | Self::VCmpxNleF32 | Self::VCmpxNeqF32 | Self::VCmpxNltF32 | Self::VCmpxTruF32 | Self::VCmpxFI32 | Self::VCmpxLtI32 | Self::VCmpxEqI32 | Self::VCmpxLeI32 | Self::VCmpxGtI32 | Self::VCmpxNeI32 | Self::VCmpxGeI32 | Self::VCmpxTI32 | Self::VCmpxClassF32 | Self::VCmpxLtI16 | Self::VCmpxEqI16 | Self::VCmpxLeI16 | Self::VCmpxGtI16 | Self::VCmpxNeI16 | Self::VCmpxGeI16 | Self::VCmpxClassF16 | Self::VCmpxLtU16 | Self::VCmpxEqU16 | Self::VCmpxLeU16 | Self::VCmpxGtU16 | Self::VCmpxNeU16 | Self::VCmpxGeU16 | Self::VCmpxFU32 | Self::VCmpxLtU32 | Self::VCmpxEqU32 | Self::VCmpxLeU32 | Self::VCmpxGtU32 | Self::VCmpxNeU32 | Self::VCmpxGeU32 | Self::VCmpxTU32 | Self::VCmpxFF16 | Self::VCmpxLtF16 | Self::VCmpxEqF16 | Self::VCmpxLeF16 | Self::VCmpxGtF16 | Self::VCmpxLgF16 | Self::VCmpxGeF16 | Self::VCmpxOF16 | Self::VCmpxUF16 | Self::VCmpxNgeF16 | Self::VCmpxNlgF16 | Self::VCmpxNgtF16 | Self::VCmpxNleF16 | Self::VCmpxNeqF16 | Self::VCmpxNltF16 | Self::VCmpxTruF16 => G70,
            Self::VCmpFF64 | Self::VCmpLtF64 | Self::VCmpEqF64 | Self::VCmpLeF64 | Self::VCmpGtF64 | Self::VCmpLgF64 | Self::VCmpGeF64 | Self::VCmpOF64 | Self::VCmpUF64 | Self::VCmpNgeF64 | Self::VCmpNlgF64 | Self::VCmpNgtF64 | Self::VCmpNleF64 | Self::VCmpNeqF64 | Self::VCmpNltF64 | Self::VCmpTruF64 | Self::VCmpFI64 | Self::VCmpLtI64 | Self::VCmpEqI64 | Self::VCmpLeI64 | Self::VCmpGtI64 | Self::VCmpNeI64 | Self::VCmpGeI64 | Self::VCmpTI64 | Self::VCmpFU64 | Self::VCmpLtU64 | Self::VCmpEqU64 | Self::VCmpLeU64 | Self::VCmpGtU64 | Self::VCmpNeU64 | Self::VCmpGeU64 | Self::VCmpTU64 => G72,
            Self::VCmpxFF64 | Self::VCmpxLtF64 | Self::VCmpxEqF64 | Self::VCmpxLeF64 | Self::VCmpxGtF64 | Self::VCmpxLgF64 | Self::VCmpxGeF64 | Self::VCmpxOF64 | Self::VCmpxUF64 | Self::VCmpxNgeF64 | Self::VCmpxNlgF64 | Self::VCmpxNgtF64 | Self::VCmpxNleF64 | Self::VCmpxNeqF64 | Self::VCmpxNltF64 | Self::VCmpxTruF64 | Self::VCmpxFI64 | Self::VCmpxLtI64 | Self::VCmpxEqI64 | Self::VCmpxLeI64 | Self::VCmpxGtI64 | Self::VCmpxNeI64 | Self::VCmpxGeI64 | Self::VCmpxTI64 | Self::VCmpxFU64 | Self::VCmpxLtU64 | Self::VCmpxEqU64 | Self::VCmpxLeU64 | Self::VCmpxGtU64 | Self::VCmpxNeU64 | Self::VCmpxGeU64 | Self::VCmpxTU64 => G74,
            Self::VCmpClassF64 => G76,
            Self::VCmpxClassF64 => G78,
        }
    }

    /// Operand signature of the VOP3 (`_e64`) form, `None` if the op has no VOP3 encoding.
    pub(crate) const fn sig64(self) -> Option<Sig> {
        match self {
            Self::VCmpFF32 | Self::VCmpLtF32 | Self::VCmpEqF32 | Self::VCmpLeF32 | Self::VCmpGtF32 | Self::VCmpLgF32 | Self::VCmpGeF32 | Self::VCmpOF32 | Self::VCmpUF32 | Self::VCmpNgeF32 | Self::VCmpNlgF32 | Self::VCmpNgtF32 | Self::VCmpNleF32 | Self::VCmpNeqF32 | Self::VCmpNltF32 | Self::VCmpTruF32 | Self::VCmpFI32 | Self::VCmpLtI32 | Self::VCmpEqI32 | Self::VCmpLeI32 | Self::VCmpGtI32 | Self::VCmpNeI32 | Self::VCmpGeI32 | Self::VCmpTI32 | Self::VCmpClassF32 | Self::VCmpLtI16 | Self::VCmpEqI16 | Self::VCmpLeI16 | Self::VCmpGtI16 | Self::VCmpNeI16 | Self::VCmpGeI16 | Self::VCmpClassF16 | Self::VCmpLtU16 | Self::VCmpEqU16 | Self::VCmpLeU16 | Self::VCmpGtU16 | Self::VCmpNeU16 | Self::VCmpGeU16 | Self::VCmpFU32 | Self::VCmpLtU32 | Self::VCmpEqU32 | Self::VCmpLeU32 | Self::VCmpGtU32 | Self::VCmpNeU32 | Self::VCmpGeU32 | Self::VCmpTU32 | Self::VCmpFF16 | Self::VCmpLtF16 | Self::VCmpEqF16 | Self::VCmpLeF16 | Self::VCmpGtF16 | Self::VCmpLgF16 | Self::VCmpGeF16 | Self::VCmpOF16 | Self::VCmpUF16 | Self::VCmpNgeF16 | Self::VCmpNlgF16 | Self::VCmpNgtF16 | Self::VCmpNleF16 | Self::VCmpNeqF16 | Self::VCmpNltF16 | Self::VCmpTruF16 => Some(G69),
            Self::VCmpxFF32 | Self::VCmpxLtF32 | Self::VCmpxEqF32 | Self::VCmpxLeF32 | Self::VCmpxGtF32 | Self::VCmpxLgF32 | Self::VCmpxGeF32 | Self::VCmpxOF32 | Self::VCmpxUF32 | Self::VCmpxNgeF32 | Self::VCmpxNlgF32 | Self::VCmpxNgtF32 | Self::VCmpxNleF32 | Self::VCmpxNeqF32 | Self::VCmpxNltF32 | Self::VCmpxTruF32 | Self::VCmpxFI32 | Self::VCmpxLtI32 | Self::VCmpxEqI32 | Self::VCmpxLeI32 | Self::VCmpxGtI32 | Self::VCmpxNeI32 | Self::VCmpxGeI32 | Self::VCmpxTI32 | Self::VCmpxClassF32 | Self::VCmpxLtI16 | Self::VCmpxEqI16 | Self::VCmpxLeI16 | Self::VCmpxGtI16 | Self::VCmpxNeI16 | Self::VCmpxGeI16 | Self::VCmpxClassF16 | Self::VCmpxLtU16 | Self::VCmpxEqU16 | Self::VCmpxLeU16 | Self::VCmpxGtU16 | Self::VCmpxNeU16 | Self::VCmpxGeU16 | Self::VCmpxFU32 | Self::VCmpxLtU32 | Self::VCmpxEqU32 | Self::VCmpxLeU32 | Self::VCmpxGtU32 | Self::VCmpxNeU32 | Self::VCmpxGeU32 | Self::VCmpxTU32 | Self::VCmpxFF16 | Self::VCmpxLtF16 | Self::VCmpxEqF16 | Self::VCmpxLeF16 | Self::VCmpxGtF16 | Self::VCmpxLgF16 | Self::VCmpxGeF16 | Self::VCmpxOF16 | Self::VCmpxUF16 | Self::VCmpxNgeF16 | Self::VCmpxNlgF16 | Self::VCmpxNgtF16 | Self::VCmpxNleF16 | Self::VCmpxNeqF16 | Self::VCmpxNltF16 | Self::VCmpxTruF16 => Some(G71),
            Self::VCmpFF64 | Self::VCmpLtF64 | Self::VCmpEqF64 | Self::VCmpLeF64 | Self::VCmpGtF64 | Self::VCmpLgF64 | Self::VCmpGeF64 | Self::VCmpOF64 | Self::VCmpUF64 | Self::VCmpNgeF64 | Self::VCmpNlgF64 | Self::VCmpNgtF64 | Self::VCmpNleF64 | Self::VCmpNeqF64 | Self::VCmpNltF64 | Self::VCmpTruF64 | Self::VCmpFI64 | Self::VCmpLtI64 | Self::VCmpEqI64 | Self::VCmpLeI64 | Self::VCmpGtI64 | Self::VCmpNeI64 | Self::VCmpGeI64 | Self::VCmpTI64 | Self::VCmpFU64 | Self::VCmpLtU64 | Self::VCmpEqU64 | Self::VCmpLeU64 | Self::VCmpGtU64 | Self::VCmpNeU64 | Self::VCmpGeU64 | Self::VCmpTU64 => Some(G73),
            Self::VCmpxFF64 | Self::VCmpxLtF64 | Self::VCmpxEqF64 | Self::VCmpxLeF64 | Self::VCmpxGtF64 | Self::VCmpxLgF64 | Self::VCmpxGeF64 | Self::VCmpxOF64 | Self::VCmpxUF64 | Self::VCmpxNgeF64 | Self::VCmpxNlgF64 | Self::VCmpxNgtF64 | Self::VCmpxNleF64 | Self::VCmpxNeqF64 | Self::VCmpxNltF64 | Self::VCmpxTruF64 | Self::VCmpxFI64 | Self::VCmpxLtI64 | Self::VCmpxEqI64 | Self::VCmpxLeI64 | Self::VCmpxGtI64 | Self::VCmpxNeI64 | Self::VCmpxGeI64 | Self::VCmpxTI64 | Self::VCmpxFU64 | Self::VCmpxLtU64 | Self::VCmpxEqU64 | Self::VCmpxLeU64 | Self::VCmpxGtU64 | Self::VCmpxNeU64 | Self::VCmpxGeU64 | Self::VCmpxTU64 => Some(G75),
            Self::VCmpClassF64 => Some(G77),
            Self::VCmpxClassF64 => Some(G79),
        }
    }
}

impl Vop3Op {
    /// Operand signature of the VOP3 form.
    pub(crate) const fn sig(self) -> Sig {
        match self {
            Self::VFmaLegacyF32 | Self::VMadI32I24 | Self::VMadU32U24 | Self::VCubeidF32 | Self::VCubescF32 | Self::VCubetcF32 | Self::VCubemaF32 | Self::VBfeU32 | Self::VBfeI32 | Self::VBfiB32 | Self::VFmaF32 | Self::VLerpU8 | Self::VAlignbitB32 | Self::VAlignbyteB32 | Self::VMullitF32 | Self::VMin3F32 | Self::VMin3I32 | Self::VMin3U32 | Self::VMax3F32 | Self::VMax3I32 | Self::VMax3U32 | Self::VMed3F32 | Self::VMed3I32 | Self::VMed3U32 | Self::VSadU8 | Self::VSadHiU8 | Self::VSadU16 | Self::VSadU32 | Self::VCvtPkU8F32 | Self::VDivFixupF32 | Self::VMsadU8 | Self::VXor3B32 | Self::VMadU16 | Self::VPermB32 | Self::VXadU32 | Self::VLshlAddU32 | Self::VAddLshlU32 | Self::VFmaF16 | Self::VMin3F16 | Self::VMin3I16 | Self::VMin3U16 | Self::VMax3F16 | Self::VMax3I16 | Self::VMax3U16 | Self::VMed3F16 | Self::VMed3I16 | Self::VMed3U16 | Self::VMadI16 | Self::VDivFixupF16 | Self::VAdd3U32 | Self::VLshlOrB32 | Self::VAndOrB32 | Self::VOr3B32 | Self::VMadU32U16 | Self::VMadI32I16 => G80,
            Self::VFmaF64 | Self::VDivFixupF64 => G81,
            Self::VAddF64 | Self::VMulF64 | Self::VMinF64 | Self::VMaxF64 => G82,
            Self::VLdexpF64 | Self::VTrigPreopF64 => G83,
            Self::VMulLoU32 | Self::VMulHiU32 | Self::VMulHiI32 | Self::VAddNcU16 | Self::VSubNcU16 | Self::VMulLoU16 | Self::VLshrrevB16 | Self::VAshrrevI16 | Self::VMaxU16 | Self::VMaxI16 | Self::VMinU16 | Self::VMinI16 | Self::VAddNcI16 | Self::VSubNcI16 | Self::VPackB32F16 | Self::VCvtPknormI16F16 | Self::VCvtPknormU16F16 | Self::VLshlrevB16 | Self::VLdexpF32 | Self::VBfmB32 | Self::VBcntU32B32 | Self::VMbcntLoU32B32 | Self::VMbcntHiU32B32 | Self::VCvtPknormI16F32 | Self::VCvtPknormU16F32 | Self::VCvtPkU16U32 | Self::VCvtPkI16I32 | Self::VSubNcI32 | Self::VAddNcI32 => G63,
            Self::VDivScaleF32 => G84,
            Self::VDivScaleF64 => G85,
            Self::VDivFmasF32 => G86,
            Self::VDivFmasF64 => G87,
            Self::VQsadPkU16U8 | Self::VMqsadPkU16U8 => G88,
            Self::VMqsadU32U8 => G89,
            Self::VMadU64U32 | Self::VMadI64I32 => G90,
            Self::VLshlrevB64 | Self::VLshrrevB64 | Self::VAshrrevI64 => G91,
            Self::VAddCoU32 | Self::VSubCoU32 | Self::VSubrevCoU32 => G92,
            Self::VReadlaneB32 => G93,
            Self::VWritelaneB32 => G103,
            Self::VPermlane16B32 | Self::VPermlanex16B32 => G95,
        }
    }
}

/// Raw VOP3 opcodes of the parameter-interpolation ops (`v_interp_*`): VINTRP family, out of Slice 3 scope.
pub(crate) const fn is_vop3_interp(raw: u16) -> bool {
    matches!(raw, 0x200 | 0x201 | 0x202 | 0x342 | 0x343 | 0x35a)
}
