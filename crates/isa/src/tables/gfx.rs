//! Slice 5 opcode tables (VINTRP, VOP3P) and the DPP-capable VOP1 / VOP2 opcode sets (spec 15 §2).
//!
//! Transcribed in Stage 5B from the same `amdgpu_isa_rdna2.xml` as the generated tables ([`crate::tables`], AMD Public
//! Use, MIT license): `ENC_VINTRP` and `ENC_VOP3P` opcode numbers and operand counts, and the `VOP1_VOP_DPP8` /
//! `VOP2_VOP_DPP8` instruction lists (identical to the `*_VOP_DPP16` lists; the XML has no VOPC DPP encoding). Every row
//! was checked against `llvm-objdump --mcpu=gfx1030` (LLVM 23.1.5) by the `slice5_oracle` fixture.

use crate::inst::opcodes;

opcodes!(
    /// VINTRP opcodes (`OP` field; 3 is unassigned).
    VintrpOp {
        VInterpP1F32 = 0x0 => "v_interp_p1_f32",
        VInterpP2F32 = 0x1 => "v_interp_p2_f32",
        VInterpMovF32 = 0x2 => "v_interp_mov_f32",
    }
);

opcodes!(
    /// VOP3P opcodes (packed 16-bit math, dot products and mixed-precision FMA).
    Vop3pOp {
        VPkMadI16 = 0x0 => "v_pk_mad_i16",
        VPkMulLoU16 = 0x1 => "v_pk_mul_lo_u16",
        VPkAddI16 = 0x2 => "v_pk_add_i16",
        VPkSubI16 = 0x3 => "v_pk_sub_i16",
        VPkLshlrevB16 = 0x4 => "v_pk_lshlrev_b16",
        VPkLshrrevB16 = 0x5 => "v_pk_lshrrev_b16",
        VPkAshrrevI16 = 0x6 => "v_pk_ashrrev_i16",
        VPkMaxI16 = 0x7 => "v_pk_max_i16",
        VPkMinI16 = 0x8 => "v_pk_min_i16",
        VPkMadU16 = 0x9 => "v_pk_mad_u16",
        VPkAddU16 = 0xa => "v_pk_add_u16",
        VPkSubU16 = 0xb => "v_pk_sub_u16",
        VPkMaxU16 = 0xc => "v_pk_max_u16",
        VPkMinU16 = 0xd => "v_pk_min_u16",
        VPkFmaF16 = 0xe => "v_pk_fma_f16",
        VPkAddF16 = 0xf => "v_pk_add_f16",
        VPkMulF16 = 0x10 => "v_pk_mul_f16",
        VPkMinF16 = 0x11 => "v_pk_min_f16",
        VPkMaxF16 = 0x12 => "v_pk_max_f16",
        VDot2F32F16 = 0x13 => "v_dot2_f32_f16",
        VDot2I32I16 = 0x14 => "v_dot2_i32_i16",
        VDot2U32U16 = 0x15 => "v_dot2_u32_u16",
        VDot4I32I8 = 0x16 => "v_dot4_i32_i8",
        VDot4U32U8 = 0x17 => "v_dot4_u32_u8",
        VDot8I32I4 = 0x18 => "v_dot8_i32_i4",
        VDot8U32U4 = 0x19 => "v_dot8_u32_u4",
        VFmaMixF32 = 0x20 => "v_fma_mix_f32",
        VFmaMixloF16 = 0x21 => "v_fma_mixlo_f16",
        VFmaMixhiF16 = 0x22 => "v_fma_mixhi_f16",
    }
);

impl Vop3pOp {
    /// Number of sources (2 or 3, from the XML operand list).
    pub const fn sources(self) -> u8 {
        match self {
            Self::VPkMadI16
            | Self::VPkMadU16
            | Self::VPkFmaF16
            | Self::VDot2F32F16
            | Self::VDot2I32I16
            | Self::VDot2U32U16
            | Self::VDot4I32I8
            | Self::VDot4U32U8
            | Self::VDot8I32I4
            | Self::VDot8U32U4
            | Self::VFmaMixF32
            | Self::VFmaMixloF16
            | Self::VFmaMixhiF16 => 3,
            _ => 2,
        }
    }

    /// `v_fma_mix*`: f32 / f16 mixed sources, `op_sel_hi` default zero, `neg_hi` is the absolute value.
    pub const fn is_mix(self) -> bool {
        matches!(self, Self::VFmaMixF32 | Self::VFmaMixloF16 | Self::VFmaMixhiF16)
    }

    /// Byte / nibble dot products: no `op_sel` (LLVM refuses it) and `op_sel_hi` has no meaning.
    pub const fn is_dot_byte(self) -> bool {
        matches!(self, Self::VDot4I32I8 | Self::VDot4U32U8 | Self::VDot8I32I4 | Self::VDot8U32U4)
    }

    /// `op_sel_hi` value printed as default (all ones on packed and `v_dot2*` ops, zero on `v_fma_mix*`).
    pub const fn op_sel_hi_default(self) -> u8 {
        if self.is_mix() { 0 } else { (1 << self.sources()) - 1 }
    }
}

/// VOP1 opcodes with a DPP16 / DPP8 form (`VOP1_VOP_DPP8`).
pub(crate) const fn dpp_vop1(raw: u16) -> bool {
    matches!(
        raw,
        0x01 | 0x05..=0x08
            | 0x0a..=0x0e
            | 0x11..=0x14
            | 0x20..=0x25
            | 0x27
            | 0x2a
            | 0x2b
            | 0x2e
            | 0x33
            | 0x35..=0x3b
            | 0x3f
            | 0x40
            | 0x42..=0x44
            | 0x48
            | 0x50..=0x64
    )
}

/// VOP2 opcodes with a DPP16 / DPP8 form (`VOP2_VOP_DPP8`).
pub(crate) const fn dpp_vop2(raw: u16) -> bool {
    matches!(
        raw,
        0x01..=0x05
            | 0x07..=0x0d
            | 0x0f..=0x14
            | 0x16
            | 0x18
            | 0x1a..=0x1e
            | 0x25..=0x2b
            | 0x2f
            | 0x32..=0x36
            | 0x39..=0x3c
    )
}
