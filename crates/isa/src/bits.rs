//! Checked bitfields and the gfx10 encoding classifier (spec 10 section 2).
//!
//! Prefixes and every field layout (SALU, VALU, VOP3 and the memory formats SMEM, DS, FLAT, MUBUF, MTBUF, MIMG) were
//! verified in Stage 3B against AMD's machine-readable ISA XML `amdgpu_isa_rdna2.xml` (MIT, spec 01 section 1): each
//! encoding's `EncodingIdentifier` values reproduce its opcode table through these field positions. `RESERVED*` masks are the
//! dword bits the XML assigns to no field; a decoder that sees them set returns [`crate::DecodeError::ReservedField`].
//! The Slice 5 layouts (VINTRP, EXP, VOP3P, DPP8) were checked the same way in Stage 5B and against `llvm-objdump`.

use crate::inst::Encoding;

/// An inclusive bit range `[hi:lo]` of one dword. Ranges are validated when the constant is built (compile time).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Field {
    hi: u8,
    lo: u8,
}

impl Field {
    /// `[hi:lo]`; fails to compile if `hi < lo` or `hi > 31` when used in a `const`.
    pub const fn new(hi: u8, lo: u8) -> Self {
        assert!(hi >= lo && hi < 32, "bit range out of order or beyond bit 31");
        Self { hi, lo }
    }

    /// Width in bits.
    pub const fn width(self) -> u32 {
        (self.hi - self.lo) as u32 + 1
    }

    /// Unsigned field value.
    pub const fn get(self, word: u32) -> u32 {
        let mask = if self.width() == 32 { u32::MAX } else { (1 << self.width()) - 1 };
        (word >> self.lo) & mask
    }

    /// Sign-extended field value.
    pub const fn get_signed(self, word: u32) -> i32 {
        let shift = 32 - self.width();
        ((self.get(word) << shift) as i32) >> shift
    }

    /// True when bit `lo` (single-bit flag fields) is set.
    pub const fn flag(self, word: u32) -> bool {
        self.get(word) != 0
    }
}

/// Encoding prefix tests, ordered so carved-out spaces (SOP1/SOPC/SOPP inside SOPK, VOPC/VOP1 inside VOP2) match first.
const PREFIXES: &[(Field, u32, Encoding)] = &[
    (Field::new(31, 23), 0x17D, Encoding::Sop1),
    (Field::new(31, 23), 0x17E, Encoding::Sopc),
    (Field::new(31, 23), 0x17F, Encoding::Sopp),
    (Field::new(31, 28), 0b1011, Encoding::Sopk),
    (Field::new(31, 30), 0b10, Encoding::Sop2),
    (Field::new(31, 25), 0b011_1110, Encoding::Vopc),
    (Field::new(31, 25), 0b011_1111, Encoding::Vop1),
    (Field::new(31, 31), 0, Encoding::Vop2),
    (Field::new(31, 26), 0b11_0010, Encoding::Vintrp),
    (Field::new(31, 26), 0b11_0011, Encoding::Vop3p),
    (Field::new(31, 26), 0b11_0101, Encoding::Vop3),
    (Field::new(31, 26), 0b11_0110, Encoding::Ds),
    (Field::new(31, 26), 0b11_0111, Encoding::Flat),
    (Field::new(31, 26), 0b11_1000, Encoding::Mubuf),
    (Field::new(31, 26), 0b11_1010, Encoding::Mtbuf),
    (Field::new(31, 26), 0b11_1100, Encoding::Mimg),
    (Field::new(31, 26), 0b11_1101, Encoding::Smem),
    (Field::new(31, 26), 0b11_1110, Encoding::Exp),
];

/// VALU `src0` codes that turn a VOP1/VOP2/VOPC word into a DPP or SDWA form (second dword holds the control).
const SRC0_DPP8: u32 = 233;
/// DPP8 with `FI` (fetch inactive lanes) set.
pub(crate) const SRC0_DPP8_FI: u32 = 234;
const SRC0_SDWA: u32 = 249;
const SRC0_DPP16: u32 = 250;

/// Classifies the first dword of an instruction. VOP1/VOP2/VOPC words with a DPP/SDWA `src0` marker classify as
/// [`Encoding::Dpp8`], [`Encoding::Dpp16`] or [`Encoding::Sdwa`]. `None` = unknown prefix (fail closed).
pub fn classify(word0: u32) -> Option<Encoding> {
    let enc = PREFIXES.iter().find(|(f, v, _)| f.get(word0) == *v).map(|&(_, _, e)| e)?;
    if matches!(enc, Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc) {
        return Some(match vop::SRC0.get(word0) {
            SRC0_DPP8 | SRC0_DPP8_FI => Encoding::Dpp8,
            SRC0_SDWA => Encoding::Sdwa,
            SRC0_DPP16 => Encoding::Dpp16,
            _ => enc,
        });
    }
    Some(enc)
}

/// The VOP1/VOP2/VOPC format underneath a DPP or SDWA word.
pub fn vop_base(word0: u32) -> Option<Encoding> {
    PREFIXES
        .iter()
        .find(|(f, v, _)| f.get(word0) == *v)
        .map(|&(_, _, e)| e)
        .filter(|e| matches!(e, Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc))
}

/// Second dword of the SDWA (VOP1/VOP2) and SDWAB (VOPC) forms.
pub mod sdwa {
    use super::Field;
    /// Source 0 (VGPR number, or a scalar operand code when `S0`).
    pub const SRC0: Field = Field::new(7, 0);
    /// VOP1/VOP2 destination select.
    pub const DST_SEL: Field = Field::new(10, 8);
    /// VOP1/VOP2 unused-bits policy.
    pub const DST_UNUSED: Field = Field::new(12, 11);
    /// VOP1/VOP2 clamp.
    pub const CLAMP: Field = Field::new(13, 13);
    /// VOP1/VOP2 output modifier.
    pub const OMOD: Field = Field::new(15, 14);
    /// VOPC scalar destination code (used when `SD`).
    pub const SDST: Field = Field::new(14, 8);
    /// VOPC: `SDST` replaces VCC.
    pub const SD: Field = Field::new(15, 15);
    /// Source 0 select.
    pub const SRC0_SEL: Field = Field::new(18, 16);
    /// Source 0 sign extension.
    pub const SRC0_SEXT: Field = Field::new(19, 19);
    /// Source 0 negate.
    pub const SRC0_NEG: Field = Field::new(20, 20);
    /// Source 0 absolute value.
    pub const SRC0_ABS: Field = Field::new(21, 21);
    /// `src0` is a scalar operand code.
    pub const S0: Field = Field::new(23, 23);
    /// Source 1 select.
    pub const SRC1_SEL: Field = Field::new(26, 24);
    /// Source 1 sign extension.
    pub const SRC1_SEXT: Field = Field::new(27, 27);
    /// Source 1 negate.
    pub const SRC1_NEG: Field = Field::new(28, 28);
    /// Source 1 absolute value.
    pub const SRC1_ABS: Field = Field::new(29, 29);
    /// `vsrc1` is a scalar operand code.
    pub const S1: Field = Field::new(31, 31);
    /// Bits no field uses.
    pub const RESERVED: u32 = 1 << 22 | 1 << 30;
}

/// Second dword of the DPP16 form.
pub mod dpp {
    use super::Field;
    /// Source 0 VGPR.
    pub const SRC0: Field = Field::new(7, 0);
    /// Lane-select control.
    pub const CTRL: Field = Field::new(16, 8);
    /// Reserved (must be zero).
    pub const RESERVED: Field = Field::new(17, 17);
    /// Fetch inactive lanes.
    pub const FI: Field = Field::new(18, 18);
    /// Invalid source lanes read zero.
    pub const BOUND_CTRL: Field = Field::new(19, 19);
    /// Source 0 negate.
    pub const SRC0_NEG: Field = Field::new(20, 20);
    /// Source 0 absolute value.
    pub const SRC0_ABS: Field = Field::new(21, 21);
    /// Source 1 negate.
    pub const SRC1_NEG: Field = Field::new(22, 22);
    /// Source 1 absolute value.
    pub const SRC1_ABS: Field = Field::new(23, 23);
    /// Bank write mask.
    pub const BANK_MASK: Field = Field::new(27, 24);
    /// Row write mask.
    pub const ROW_MASK: Field = Field::new(31, 28);

    /// True for the `DPP_CTRL` codes gfx10 defines (the gfx9 wave shifts and broadcasts are gone).
    pub const fn valid_ctrl(c: u32) -> bool {
        matches!(c, 0x000..=0x0FF | 0x101..=0x10F | 0x111..=0x11F | 0x121..=0x12F | 0x140 | 0x141 | 0x150..=0x16F)
    }
}

/// Dwords before any trailing literal or MIMG NSA address dwords.
pub const fn base_dwords(enc: Encoding) -> u8 {
    match enc {
        Encoding::Sop1
        | Encoding::Sop2
        | Encoding::Sopc
        | Encoding::Sopk
        | Encoding::Sopp
        | Encoding::Vop1
        | Encoding::Vop2
        | Encoding::Vopc
        | Encoding::Vintrp => 1,
        _ => 2,
    }
}

/// SOP2: `s_op sdst, ssrc0, ssrc1`.
pub mod sop2 {
    use super::Field;
    /// Source 0 (8-bit code).
    pub const SSRC0: Field = Field::new(7, 0);
    /// Source 1 (8-bit code).
    pub const SSRC1: Field = Field::new(15, 8);
    /// Destination (7-bit code).
    pub const SDST: Field = Field::new(22, 16);
    /// Opcode.
    pub const OP: Field = Field::new(29, 23);
}

/// SOPK: `s_op sdst, simm16`.
pub mod sopk {
    use super::Field;
    /// 16-bit immediate (sign or zero extension is per opcode).
    pub const SIMM16: Field = Field::new(15, 0);
    /// Destination (7-bit code; a source for some opcodes).
    pub const SDST: Field = Field::new(22, 16);
    /// Opcode.
    pub const OP: Field = Field::new(27, 23);
}

/// SOP1: `s_op sdst, ssrc0`.
pub mod sop1 {
    use super::Field;
    /// Source 0 (8-bit code).
    pub const SSRC0: Field = Field::new(7, 0);
    /// Opcode.
    pub const OP: Field = Field::new(15, 8);
    /// Destination (7-bit code).
    pub const SDST: Field = Field::new(22, 16);
}

/// SOPC: `s_cmp ssrc0, ssrc1` (writes SCC).
pub mod sopc {
    use super::Field;
    /// Source 0 (8-bit code).
    pub const SSRC0: Field = Field::new(7, 0);
    /// Source 1 (8-bit code).
    pub const SSRC1: Field = Field::new(15, 8);
    /// Opcode.
    pub const OP: Field = Field::new(22, 16);
}

/// SOPP: `s_op simm16` (branches: signed dword offset from the next instruction).
pub mod sopp {
    use super::Field;
    /// 16-bit immediate.
    pub const SIMM16: Field = Field::new(15, 0);
    /// Opcode.
    pub const OP: Field = Field::new(22, 16);
}

/// VOP1 / VOP2 / VOPC (32-bit VALU).
pub mod vop {
    use super::Field;
    /// Source 0 (9-bit code; 255 = literal, 256+ = VGPR).
    pub const SRC0: Field = Field::new(8, 0);
    /// VOP2/VOPC source 1 (VGPR number).
    pub const VSRC1: Field = Field::new(16, 9);
    /// VOP1 opcode.
    pub const VOP1_OP: Field = Field::new(16, 9);
    /// VOP1/VOP2 destination VGPR.
    pub const VDST: Field = Field::new(24, 17);
    /// VOPC opcode (result to VCC).
    pub const VOPC_OP: Field = Field::new(24, 17);
    /// VOP2 opcode.
    pub const VOP2_OP: Field = Field::new(30, 25);
}

/// VOP3 (VOP3A, and VOP3B with a scalar carry/compare destination), two dwords.
pub mod vop3 {
    use super::Field;
    /// Word 0: destination VGPR (VOPC-promoted ops: scalar destination code).
    pub const VDST: Field = Field::new(7, 0);
    /// Word 0: per-source abs (VOP3A).
    pub const ABS: Field = Field::new(10, 8);
    /// Word 0: VOP3B scalar destination (carry-out / compare mask).
    pub const SDST: Field = Field::new(14, 8);
    /// Word 0: half selects (VOP3A).
    pub const OP_SEL: Field = Field::new(14, 11);
    /// Word 0: clamp.
    pub const CLAMP: Field = Field::new(15, 15);
    /// Word 0: 10-bit opcode (VOPC, VOP2 and VOP1 opcodes are promoted into sub-ranges of this space).
    pub const OP: Field = Field::new(25, 16);
    /// Word 1: source 0 (9-bit code).
    pub const SRC0: Field = Field::new(8, 0);
    /// Word 1: source 1 (9-bit code).
    pub const SRC1: Field = Field::new(17, 9);
    /// Word 1: source 2 (9-bit code).
    pub const SRC2: Field = Field::new(26, 18);
    /// Word 1: output modifier.
    pub const OMOD: Field = Field::new(28, 27);
    /// Word 1: per-source negate.
    pub const NEG: Field = Field::new(31, 29);
}

/// SMEM (two dwords).
pub mod smem {
    use super::Field;
    /// Word 0: base SGPR pair index (register = 2 * field).
    pub const SBASE: Field = Field::new(5, 0);
    /// Word 0: data SGPR (7-bit code).
    pub const SDATA: Field = Field::new(12, 6);
    /// Word 0: device-level coherent.
    pub const DLC: Field = Field::new(14, 14);
    /// Word 0: globally coherent.
    pub const GLC: Field = Field::new(16, 16);
    /// Word 0: opcode.
    pub const OP: Field = Field::new(25, 18);
    /// Word 0: bits 13, 15 and 17 are assigned to no field.
    pub const RESERVED0: u32 = 0x0002_A000;
    /// Word 1: signed 21-bit byte offset.
    pub const OFFSET: Field = Field::new(20, 0);
    /// Word 1: SGPR offset (7-bit code, 125 = `null` = none).
    pub const SOFFSET: Field = Field::new(31, 25);
    /// Word 1: bits 24:21 are assigned to no field.
    pub const RESERVED1: u32 = 0x01E0_0000;
}

/// DS (two dwords).
pub mod ds {
    use super::Field;
    /// Word 0: first offset.
    pub const OFFSET0: Field = Field::new(7, 0);
    /// Word 0: second offset.
    pub const OFFSET1: Field = Field::new(15, 8);
    /// Word 0: global data share.
    pub const GDS: Field = Field::new(17, 17);
    /// Word 0: opcode.
    pub const OP: Field = Field::new(25, 18);
    /// Word 0: bit 16 is assigned to no field.
    pub const RESERVED0: u32 = 0x0001_0000;
    /// Word 1: address VGPR.
    pub const ADDR: Field = Field::new(7, 0);
    /// Word 1: first data VGPR.
    pub const DATA0: Field = Field::new(15, 8);
    /// Word 1: second data VGPR.
    pub const DATA1: Field = Field::new(23, 16);
    /// Word 1: destination VGPR.
    pub const VDST: Field = Field::new(31, 24);
}

/// FLAT, GLOBAL and SCRATCH (two dwords; the segment is the `SEG` field).
pub mod flat {
    use super::Field;
    /// Word 0: 12-bit immediate byte offset.
    pub const OFFSET: Field = Field::new(11, 0);
    /// Word 0: device-level coherent.
    pub const DLC: Field = Field::new(12, 12);
    /// Word 0: load to LDS.
    pub const LDS: Field = Field::new(13, 13);
    /// Word 0: segment (0 flat, 1 scratch, 2 global).
    pub const SEG: Field = Field::new(15, 14);
    /// Word 0: globally coherent.
    pub const GLC: Field = Field::new(16, 16);
    /// Word 0: system-level coherent / streaming.
    pub const SLC: Field = Field::new(17, 17);
    /// Word 0: opcode.
    pub const OP: Field = Field::new(24, 18);
    /// Word 0: bit 25 is assigned to no field.
    pub const RESERVED0: u32 = 0x0200_0000;
    /// Word 1: address VGPR.
    pub const ADDR: Field = Field::new(7, 0);
    /// Word 1: data VGPR.
    pub const DATA: Field = Field::new(15, 8);
    /// Word 1: SGPR base (7-bit code, 125 = `null` = off).
    pub const SADDR: Field = Field::new(22, 16);
    /// Word 1: destination VGPR.
    pub const VDST: Field = Field::new(31, 24);
    /// Word 1: bit 23 is assigned to no field.
    pub const RESERVED1: u32 = 0x0080_0000;
    /// `SADDR` value meaning no SGPR base.
    pub const SADDR_OFF: u32 = 125;
}

/// MUBUF (two dwords).
pub mod mubuf {
    use super::Field;
    /// Word 0: 12-bit immediate byte offset.
    pub const OFFSET: Field = Field::new(11, 0);
    /// Word 0: VGPR supplies an offset.
    pub const OFFEN: Field = Field::new(12, 12);
    /// Word 0: VGPR supplies an index.
    pub const IDXEN: Field = Field::new(13, 13);
    /// Word 0: globally coherent.
    pub const GLC: Field = Field::new(14, 14);
    /// Word 0: device-level coherent.
    pub const DLC: Field = Field::new(15, 15);
    /// Word 0: load to LDS.
    pub const LDS: Field = Field::new(16, 16);
    /// Word 0: opcode bits 6:0.
    pub const OP_LO: Field = Field::new(24, 18);
    /// Word 0: opcode bit 7.
    pub const OP_HI: Field = Field::new(25, 25);
    /// Word 0: bit 17 is assigned to no field.
    pub const RESERVED0: u32 = 0x0002_0000;
    /// Word 1: address VGPR.
    pub const VADDR: Field = Field::new(7, 0);
    /// Word 1: data VGPR.
    pub const VDATA: Field = Field::new(15, 8);
    /// Word 1: resource SGPR quad index (register = 4 * field).
    pub const SRSRC: Field = Field::new(20, 16);
    /// Word 1: system-level coherent / streaming.
    pub const SLC: Field = Field::new(22, 22);
    /// Word 1: texture-fail enable.
    pub const TFE: Field = Field::new(23, 23);
    /// Word 1: SGPR offset (8-bit source code, no literal).
    pub const SOFFSET: Field = Field::new(31, 24);
    /// Word 1: bit 21 is assigned to no field.
    pub const RESERVED1: u32 = 0x0020_0000;
}

/// MTBUF (two dwords). Shares the word-0 low bits and all of word 1 with [`mubuf`] except for the opcode and format.
pub mod mtbuf {
    use super::Field;
    /// Word 0: opcode bits 2:0.
    pub const OP_LO: Field = Field::new(18, 16);
    /// Word 0: unified buffer format.
    pub const FORMAT: Field = Field::new(25, 19);
    /// Word 1: opcode bit 3 (a bit that MUBUF leaves unassigned).
    pub const OP_HI: Field = Field::new(21, 21);
}

/// MIMG (two dwords plus 0..=3 NSA address dwords).
pub mod mimg {
    use super::Field;
    /// Word 0: opcode bit 7.
    pub const OP_HI: Field = Field::new(0, 0);
    /// Word 0: number of extra NSA address dwords.
    pub const NSA: Field = Field::new(2, 1);
    /// Word 0: dimension (`SQ_RSRC_IMG_*`).
    pub const DIM: Field = Field::new(5, 3);
    /// Word 0: device-level coherent.
    pub const DLC: Field = Field::new(7, 7);
    /// Word 0: component mask.
    pub const DMASK: Field = Field::new(11, 8);
    /// Word 0: unnormalised coordinates.
    pub const UNORM: Field = Field::new(12, 12);
    /// Word 0: globally coherent.
    pub const GLC: Field = Field::new(13, 13);
    /// Word 0: `DA` (named by the XML; on gfx10 `DIM` carries arrayness, so a set `DA` is refused).
    pub const DA: Field = Field::new(14, 14);
    /// Word 0: 128-bit resource descriptor.
    pub const R128: Field = Field::new(15, 15);
    /// Word 0: texture-fail enable.
    pub const TFE: Field = Field::new(16, 16);
    /// Word 0: LOD-warning enable.
    pub const LWE: Field = Field::new(17, 17);
    /// Word 0: opcode bits 6:0.
    pub const OP_LO: Field = Field::new(24, 18);
    /// Word 0: system-level coherent / streaming.
    pub const SLC: Field = Field::new(25, 25);
    /// Word 0: bit 6 is assigned to no field.
    pub const RESERVED0: u32 = 0x0000_0040;
    /// Word 1: first address VGPR.
    pub const VADDR: Field = Field::new(7, 0);
    /// Word 1: data VGPR.
    pub const VDATA: Field = Field::new(15, 8);
    /// Word 1: resource SGPR quad index (register = 4 * field).
    pub const SRSRC: Field = Field::new(20, 16);
    /// Word 1: sampler SGPR quad index (register = 4 * field).
    pub const SSAMP: Field = Field::new(25, 21);
    /// Word 1: 16-bit addresses.
    pub const A16: Field = Field::new(30, 30);
    /// Word 1: 16-bit data.
    pub const D16: Field = Field::new(31, 31);
    /// Word 1: bits 29:26 are assigned to no field.
    pub const RESERVED1: u32 = 0x3C00_0000;
}

/// VINTRP (one dword).
pub mod vintrp {
    use super::Field;
    /// Barycentric source VGPR (`p1` / `p2`) or the `mov` parameter (0 `p10`, 1 `p20`, 2 `p0`).
    pub const VSRC: Field = Field::new(7, 0);
    /// Attribute channel.
    pub const CHAN: Field = Field::new(9, 8);
    /// Attribute index.
    pub const ATTR: Field = Field::new(15, 10);
    /// Opcode.
    pub const OP: Field = Field::new(17, 16);
    /// Destination VGPR.
    pub const VDST: Field = Field::new(25, 18);
}

/// EXP (two dwords).
pub mod exp {
    use super::Field;
    /// Word 0: component enable mask.
    pub const EN: Field = Field::new(3, 0);
    /// Word 0: export target.
    pub const TARGET: Field = Field::new(9, 4);
    /// Word 0: compressed (two 16-bit values per source).
    pub const COMPR: Field = Field::new(10, 10);
    /// Word 0: last export of its class.
    pub const DONE: Field = Field::new(11, 11);
    /// Word 0: valid mask.
    pub const VM: Field = Field::new(12, 12);
    /// Word 0: bits 25:13 are assigned to no field.
    pub const RESERVED0: u32 = 0x03FF_E000;
    /// Word 1: source VGPRs 0..=3, in field order.
    pub const VSRC: [Field; 4] = [Field::new(7, 0), Field::new(15, 8), Field::new(23, 16), Field::new(31, 24)];
}

/// VOP3P (two dwords plus an optional literal).
pub mod vop3p {
    use super::Field;
    /// Word 0: destination VGPR.
    pub const VDST: Field = Field::new(7, 0);
    /// Word 0: per-source negate of the high result.
    pub const NEG_HI: Field = Field::new(10, 8);
    /// Word 0: per-source half select of the low result.
    pub const OP_SEL: Field = Field::new(13, 11);
    /// Word 0: half select of source 2 for the high result.
    pub const OP_SEL_HI_2: Field = Field::new(14, 14);
    /// Word 0: clamp.
    pub const CLAMP: Field = Field::new(15, 15);
    /// Word 0: opcode.
    pub const OP: Field = Field::new(22, 16);
    /// Word 0: bits 25:23 are assigned to no field.
    pub const RESERVED0: u32 = 0x0380_0000;
    /// Word 1: source 0 (9-bit code).
    pub const SRC0: Field = Field::new(8, 0);
    /// Word 1: source 1 (9-bit code).
    pub const SRC1: Field = Field::new(17, 9);
    /// Word 1: source 2 (9-bit code).
    pub const SRC2: Field = Field::new(26, 18);
    /// Word 1: half select of sources 0 and 1 for the high result.
    pub const OP_SEL_HI: Field = Field::new(28, 27);
    /// Word 1: per-source negate of the low result.
    pub const NEG: Field = Field::new(31, 29);
}

/// Second dword of the DPP8 form (every bit is a field).
pub mod dpp8 {
    use super::Field;
    /// Source 0 VGPR.
    pub const SRC0: Field = Field::new(7, 0);

    /// `LANE_SEL<i>` (bits `3i + 10 : 3i + 8`), `i` in 0..=7.
    pub const fn lane_sel(word1: u32, i: u32) -> u8 {
        ((word1 >> (8 + 3 * i)) & 7) as u8
    }
}
