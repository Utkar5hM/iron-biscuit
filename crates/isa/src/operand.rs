//! Registers, operands and per-encoding modifier fields (spec 10 section 3).
//!
//! Operand codes follow the RDNA2 ISA "scalar/vector source operand" table [A]; every code the Slice 3 scope does not
//! cover decodes to `None` so the caller can fail closed with [`crate::DecodeError::UnsupportedOperand`].

/// Guest wave width, a per-program fact (spec 02 invariant 1). It sizes EXEC, VCC and compare/carry masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaskWidth {
    /// 32 lanes: masks live in `exec_lo` / `vcc_lo` / one SGPR.
    Wave32,
    /// 64 lanes: masks are 64-bit SGPR pairs (`exec`, `vcc`).
    Wave64,
}

impl MaskWidth {
    /// Dwords a lane mask occupies (1 or 2).
    pub const fn dwords(self) -> u8 {
        match self {
            Self::Wave32 => 1,
            Self::Wave64 => 2,
        }
    }

    /// Lanes per wave.
    pub const fn lanes(self) -> u32 {
        match self {
            Self::Wave32 => 32,
            Self::Wave64 => 64,
        }
    }
}

/// Named scalar registers. 64-bit forms (`Exec`, `Vcc`) are produced only for 2-dword operands.
/// gfx10 has no `flat_scratch` operand code: it is reached only through `s_getreg/s_setreg` hardware registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecialReg {
    /// `vcc_lo` (code 106).
    VccLo,
    /// `vcc_hi` (code 107).
    VccHi,
    /// `vcc` pair (code 106, 2 dwords).
    Vcc,
    /// `m0` (code 124).
    M0,
    /// `null` (code 125): reads as zero, writes are discarded.
    Null,
    /// `exec_lo` (code 126).
    ExecLo,
    /// `exec_hi` (code 127).
    ExecHi,
    /// `exec` pair (code 126, 2 dwords).
    Exec,
    /// `vccz` (code 251, read-only): 1 when VCC is zero.
    Vccz,
    /// `execz` (code 252, read-only): 1 when EXEC is zero.
    Execz,
    /// `scc` (code 253): the scalar condition bit, read as 0/1.
    Scc,
}

/// A register file location.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reg {
    /// Scalar register `s<n>`, n in 0..=105.
    Sgpr(u8),
    /// Vector register `v<n>`, n in 0..=255.
    Vgpr(u8),
    /// Named special register.
    Special(SpecialReg),
}

/// A register operand of `dwords` consecutive 32-bit registers starting at `reg` (e.g. `s[4:7]` = `Sgpr(4)`, 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegRange {
    /// First register.
    pub reg: Reg,
    /// Width in dwords (1..=8 in Slice 3 scope; 16 for `s_buffer_load_dwordx16`).
    pub dwords: u8,
}

/// Destination operand: always a register range (`null` for a discarded result).
pub type DstOperand = RegRange;

/// Inline float constants (codes 240..=248). Their bit pattern depends on the operand type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InlineFloat {
    /// 0.5
    Half,
    /// -0.5
    NegHalf,
    /// 1.0
    One,
    /// -1.0
    NegOne,
    /// 2.0
    Two,
    /// -2.0
    NegTwo,
    /// 4.0
    Four,
    /// -4.0
    NegFour,
    /// 1 / (2 pi)
    InvTwoPi,
}

impl InlineFloat {
    /// IEEE binary32 encoding.
    pub const fn f32_bits(self) -> u32 {
        match self {
            Self::Half => 0x3F00_0000,
            Self::NegHalf => 0xBF00_0000,
            Self::One => 0x3F80_0000,
            Self::NegOne => 0xBF80_0000,
            Self::Two => 0x4000_0000,
            Self::NegTwo => 0xC000_0000,
            Self::Four => 0x4080_0000,
            Self::NegFour => 0xC080_0000,
            Self::InvTwoPi => 0x3E22_F983,
        }
    }

    /// IEEE binary64 encoding.
    pub const fn f64_bits(self) -> u64 {
        match self {
            Self::Half => 0x3FE0_0000_0000_0000,
            Self::NegHalf => 0xBFE0_0000_0000_0000,
            Self::One => 0x3FF0_0000_0000_0000,
            Self::NegOne => 0xBFF0_0000_0000_0000,
            Self::Two => 0x4000_0000_0000_0000,
            Self::NegTwo => 0xC000_0000_0000_0000,
            Self::Four => 0x4010_0000_0000_0000,
            Self::NegFour => 0xC010_0000_0000_0000,
            Self::InvTwoPi => 0x3FC4_5F30_6DC9_C882,
        }
    }
}

/// Source operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SrcOperand {
    /// Register range.
    Reg(RegRange),
    /// Inline integer, -16..=64; sign-extended to the operand width.
    InlineInt(i8),
    /// Inline float, typed by the consuming opcode.
    InlineFloat(InlineFloat),
    /// Trailing 32-bit literal dword (code 255). For a 64-bit float operand it supplies the high dword.
    Literal32(u32),
}

/// Literal operand code.
pub const LITERAL_CODE: u16 = 255;
const SGPR_MAX: u16 = 105;
const VGPR_BASE: u16 = 256;

/// Decodes a scalar/vector source code (8-bit SALU or 9-bit VALU field) for an operand of `dwords` dwords.
/// `literal` is the trailing literal dword if the instruction has one. Returns `None` for codes outside Slice 3 scope
/// (TTMPs, `lds_direct`, aperture registers, DPP/SDWA markers, reserved codes) and for ranges that overrun a file.
pub fn decode_src(code: u16, dwords: u8, literal: Option<u32>) -> Option<SrcOperand> {
    match code {
        128..=192 => Some(SrcOperand::InlineInt((code - 128) as i8)),
        193..=208 => Some(SrcOperand::InlineInt(-((code - 192) as i8))),
        240..=248 => Some(SrcOperand::InlineFloat(match code {
            240 => InlineFloat::Half,
            241 => InlineFloat::NegHalf,
            242 => InlineFloat::One,
            243 => InlineFloat::NegOne,
            244 => InlineFloat::Two,
            245 => InlineFloat::NegTwo,
            246 => InlineFloat::Four,
            247 => InlineFloat::NegFour,
            _ => InlineFloat::InvTwoPi,
        })),
        LITERAL_CODE => literal.map(SrcOperand::Literal32),
        251..=253 if dwords == 1 => Some(SrcOperand::Reg(RegRange {
            reg: Reg::Special(match code {
                251 => SpecialReg::Vccz,
                252 => SpecialReg::Execz,
                _ => SpecialReg::Scc,
            }),
            dwords,
        })),
        VGPR_BASE..=511 => {
            let first = code - VGPR_BASE;
            (dwords >= 1 && first + u16::from(dwords) <= 256)
                .then_some(SrcOperand::Reg(RegRange { reg: Reg::Vgpr(first as u8), dwords }))
        }
        _ => decode_sdst(code, dwords).map(SrcOperand::Reg),
    }
}

/// Decodes a 7-bit scalar destination code (also the scalar-register subset of source codes). Multi-dword SGPR
/// ranges must be aligned: 2 dwords to an even register, 4 or more to a multiple of 4.
pub fn decode_sdst(code: u16, dwords: u8) -> Option<RegRange> {
    let special = |reg| Some(RegRange { reg: Reg::Special(reg), dwords });
    let align = if dwords >= 4 { 4 } else { u16::from(dwords.max(1)) };
    match (code, dwords) {
        (0..=SGPR_MAX, 1..) if code + u16::from(dwords) <= SGPR_MAX + 1 && code % align == 0 => {
            Some(RegRange { reg: Reg::Sgpr(code as u8), dwords })
        }
        (106, 2) => special(SpecialReg::Vcc),
        (106, 1) => special(SpecialReg::VccLo),
        (107, 1) => special(SpecialReg::VccHi),
        (124, 1) => special(SpecialReg::M0),
        (125, 1..) => special(SpecialReg::Null),
        (126, 2) => special(SpecialReg::Exec),
        (126, 1) => special(SpecialReg::ExecLo),
        (127, 1) => special(SpecialReg::ExecHi),
        _ => None,
    }
}

/// Output modifier of VOP3 float ops (applied after the op, before clamp; spec 01 row 4).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Omod {
    /// No scaling.
    #[default]
    None,
    /// x2
    Mul2,
    /// x4
    Mul4,
    /// /2
    Div2,
}

impl Omod {
    /// From the 2-bit `omod` field.
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::None,
            1 => Self::Mul2,
            2 => Self::Mul4,
            _ => Self::Div2,
        }
    }
}

/// VOP3 input/output modifiers. Bit `i` of `abs`/`neg` applies to source `i`. VOP1/2/C instructions carry the default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct VopModifiers {
    /// Per-source absolute value (bits 0..=2).
    pub abs: u8,
    /// Per-source negate (bits 0..=2).
    pub neg: u8,
    /// Saturate to [0, 1] (float) or to the integer range (integer ops).
    pub clamp: bool,
    /// Output scale.
    pub omod: Omod,
    /// 16-bit half selects (bits 0..=3). Slice 3 lifts only `op_sel == 0`.
    pub op_sel: u8,
}

/// SDWA (sub-dword addressing) fields of a VOP1/VOP2/VOPC instruction (second dword; spec 10 §2 amendment 3C).
/// Selects: 0..=3 = byte 0..3, 4/5 = word 0/1, 6 = dword.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SdwaModifiers {
    /// Per-source abs/neg (bit 0 = src0, bit 1 = src1), clamp and omod (VOP1/VOP2 only); `op_sel` is always 0.
    pub vop: VopModifiers,
    /// Destination select (VOPC: 6).
    pub dst_sel: u8,
    /// Unused destination bits: 0 zero-pad, 1 sign-extend, 2 preserve.
    pub dst_unused: u8,
    /// Source selects `[src0, src1]`.
    pub src_sel: [u8; 2],
    /// Sign-extend the selected source (bit 0 = src0, bit 1 = src1).
    pub sext: u8,
}

/// DPP16 fields of a VOP1/VOP2/VOPC instruction (second dword; spec 10 §2 amendment 3C). `src0` is always a VGPR.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DppModifiers {
    /// Per-source abs/neg (bit 0 = src0, bit 1 = src1).
    pub vop: VopModifiers,
    /// `DPP_CTRL`: quad_perm 0x00..=0xFF, row_shl 0x101.., row_shr 0x111.., row_ror 0x121.., row_mirror 0x140,
    /// row_half_mirror 0x141, row_share 0x150.., row_xmask 0x160...
    pub ctrl: u16,
    /// `FI`: read the source lane even when EXEC disables it.
    pub fetch_inactive: bool,
    /// `BOUND_CTRL`: an invalid source lane reads 0 instead of disabling the write.
    pub bound_ctrl: bool,
    /// Rows (16 lanes) whose destination writes are enabled.
    pub row_mask: u8,
    /// Banks (lanes `4b..4b+3` of every row) whose destination writes are enabled.
    pub bank_mask: u8,
}

/// SMEM address offset:`imm` (signed 21-bit byte offset) plus an optional SGPR byte offset.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SmemOffset {
    /// Immediate byte offset.
    pub imm: i32,
    /// `soffset` SGPR, `None` when encoded as `null`.
    pub sgpr: Option<u8>,
}

/// SMEM fields beyond operands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SmemModifiers {
    /// Address offset.
    pub offset: SmemOffset,
    /// Globally coherent.
    pub glc: bool,
    /// Device-level coherent.
    pub dlc: bool,
}

/// FLAT address segment (same opcode space, `seg` field).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum FlatSegment {
    /// Generic address (LDS / scratch / global by aperture).
    #[default]
    Flat,
    /// `scratch_*`: per-lane private memory.
    Scratch,
    /// `global_*`: global memory, optional SGPR base.
    Global,
}

/// FLAT / GLOBAL / SCRATCH fields beyond operands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FlatModifiers {
    /// Segment.
    pub seg: FlatSegment,
    /// Signed immediate byte offset (12-bit; unsigned 11-bit for `Flat`, decoded per segment).
    pub offset: i16,
    /// Globally coherent.
    pub glc: bool,
    /// System-level coherent / streaming.
    pub slc: bool,
    /// Device-level coherent.
    pub dlc: bool,
}

/// MUBUF / MTBUF fields beyond operands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BufferModifiers {
    /// Unsigned 12-bit immediate byte offset.
    pub offset: u16,
    /// VGPR address supplies an offset.
    pub offen: bool,
    /// VGPR address supplies an index.
    pub idxen: bool,
    /// Globally coherent.
    pub glc: bool,
    /// System-level coherent / streaming.
    pub slc: bool,
    /// Device-level coherent.
    pub dlc: bool,
    /// Load to LDS (Slice 3 rejects).
    pub lds: bool,
    /// Texture-fail enable (Slice 3 rejects).
    pub tfe: bool,
    /// MTBUF unified buffer format (7-bit); `None` for MUBUF.
    pub format: Option<u8>,
}

/// MIMG fields beyond operands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ImageModifiers {
    /// Component enable mask (4 bits).
    pub dmask: u8,
    /// Raw `dim` field (3 bits, `SQ_RSRC_IMG_*`).
    pub dim: u8,
    /// Unnormalised coordinates.
    pub unorm: bool,
    /// Globally coherent.
    pub glc: bool,
    /// System-level coherent / streaming.
    pub slc: bool,
    /// Device-level coherent.
    pub dlc: bool,
    /// 128-bit resource descriptor (else 256-bit).
    pub r128: bool,
    /// 16-bit addresses.
    pub a16: bool,
    /// 16-bit data.
    pub d16: bool,
    /// Texture-fail enable (Slice 3 rejects).
    pub tfe: bool,
    /// LOD-warning enable (Slice 3 rejects).
    pub lwe: bool,
    /// Extra non-sequential-address dwords (gfx10 NSA, 0..=3).
    pub nsa_dwords: u8,
}

/// DS (LDS) fields beyond operands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DsModifiers {
    /// First offset (bytes, or elements for `*2*` ops).
    pub offset0: u8,
    /// Second offset.
    pub offset1: u8,
    /// Global data share (Slice 3 rejects).
    pub gds: bool,
}

/// `v_interp_mov_f32` source parameter (the `VSRC` field: 0 = `p10`, 1 = `p20`, 2 = `p0`; 3 is reserved).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VintrpParam {
    /// `P1 - P0` of the attribute (field value 0).
    P10,
    /// `P2 - P0` of the attribute (field value 1).
    P20,
    /// The provoking-vertex value `P0` (field value 2).
    P0,
}

/// VINTRP fields beyond operands (spec 15 §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VintrpModifiers {
    /// Attribute index, 0..=31.
    pub attr: u8,
    /// Attribute channel, 0..=3 (`x`, `y`, `z`, `w`).
    pub chan: u8,
    /// `v_interp_mov_f32` parameter; `None` for `p1` / `p2`, whose barycentric is `src[0]`.
    pub param: Option<VintrpParam>,
}

/// EXP target (`TARGET` field): raw 0..=7, 8, 9, 12..=15, 20, 32..=63.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpTarget {
    /// Colour render target 0..=7 (raw 0..=7).
    Mrt(u8),
    /// Depth / stencil / sample mask (raw 8).
    Mrtz,
    /// No output, only `done` / `vm` side effects (raw 9).
    Null,
    /// Position slot 0..=3 (raw 12..=15).
    Pos(u8),
    /// NGG primitive data (raw 20).
    Prim,
    /// Parameter (attribute) 0..=31 (raw 32..=63).
    Param(u8),
}

impl ExpTarget {
    /// Target for a raw 6-bit `TARGET` field, `None` if unlisted (fail closed).
    pub const fn from_raw(raw: u8) -> Option<Self> {
        Some(match raw {
            0..=7 => Self::Mrt(raw),
            8 => Self::Mrtz,
            9 => Self::Null,
            12..=15 => Self::Pos(raw - 12),
            20 => Self::Prim,
            32..=63 => Self::Param(raw - 32),
            _ => return None,
        })
    }

    /// Raw `TARGET` field value.
    pub const fn raw(self) -> u8 {
        match self {
            Self::Mrt(n) => n,
            Self::Mrtz => 8,
            Self::Null => 9,
            Self::Pos(n) => 12 + n,
            Self::Prim => 20,
            Self::Param(n) => 32 + n,
        }
    }
}

/// EXP fields beyond operands (spec 15 §2). `src` always holds the four `VSRC` fields; bit `i` of `en` enables the
/// printed operand `i`, which reads field `i / 2` under `compr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpModifiers {
    /// Export target.
    pub target: ExpTarget,
    /// Component enable mask (4 bits).
    pub en: u8,
    /// Each source holds two 16-bit values (low first).
    pub compr: bool,
    /// Last export of its class.
    pub done: bool,
    /// Valid mask: EXEC is the pixel-valid mask (pixel shaders).
    pub vm: bool,
}

/// VOP3P fields beyond operands (spec 15 §2). Bit `i` applies to source `i`; bits of absent sources are zero.
/// On `v_fma_mix*` `neg_hi` is the per-source absolute value (printed `|src|`) and `op_sel_hi` selects an f16 source.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Vop3pModifiers {
    /// Half select of the low result's sources (high half when set).
    pub op_sel: u8,
    /// Half select of the high result's sources.
    pub op_sel_hi: u8,
    /// Negate the low result's sources (`v_fma_mix*`: negate).
    pub neg_lo: u8,
    /// Negate the high result's sources (`v_fma_mix*`: absolute value).
    pub neg_hi: u8,
    /// Clamp the result.
    pub clamp: bool,
}

/// DPP8 fields of a VOP1/VOP2 instruction (second dword; spec 15 §2). `src0` is always a VGPR.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Dpp8Modifiers {
    /// Lane `8g + i` reads `src0` of lane `8g + lane_sel[i]` (each 0..=7).
    pub lane_sel: [u8; 8],
    /// `FI`: read the source lane even when EXEC disables it (`SRC0` code 234).
    pub fetch_inactive: bool,
}
