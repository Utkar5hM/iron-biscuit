//! gfx1030 decoder (spec 10 section 2): per-format `decode_*` bodies over the generated opcode tables.
//!
//! Every decoder follows the same discipline: classify, bounds-check, look the opcode up, walk the operand signature, and
//! fail closed. A field the signature does not use must be zero, a bit the ISA XML assigns to no field must be zero, and
//! any operand code outside Slice 3 scope (TTMP, aperture, `lds_direct`, DPP/SDWA markers) is an error, never a guess.
//! The Slice 5 formats (VINTRP, EXP, VOP3P, BVH) live in [`gfx`]; DPP8 shares [`Ctx::vop_ext`] with DPP16 and SDWA.

mod gfx;

use crate::bits::{self, dpp, dpp8, ds, flat, mimg, mtbuf, mubuf, sdwa, smem, sop1, sop2, sopc, sopk, sopp, vop, vop3, Field};
use crate::inst::{
    BufOp, ControlFlow, DecodeError, DstList, DsOp, Encoding, FlatOp, ImgOp, Implicit, Inst, Modifiers, Opcode, SmemOp, Sop1Op,
    Sop2Op, SopcOp, SopkOp, SoppOp, SrcList, Vop1Op, Vop2Op, Vop3Op, VopcOp,
};
use crate::operand::{
    decode_sdst, decode_src, BufferModifiers, Dpp8Modifiers, DppModifiers, DsModifiers, FlatModifiers, FlatSegment,
    ImageModifiers, MaskWidth, Omod, Reg, RegRange, SdwaModifiers, SmemModifiers, SmemOffset, SrcOperand, VopModifiers,
};
use crate::shape::{
    Flow, Sig, BUF_ATOMIC, BUF_LOAD, BUF_NONE, BUF_STORE, F, IMG_ATOMIC, IMG_BVH, IMG_STORE, MASK, R, RG, SC, VG, W,
};
use crate::tables::{dpp_vop1, dpp_vop2, is_vop3_interp};
use crate::operand_vec::OperandVec;
use crate::Decoder;

type Res<T> = Result<T, DecodeError>;

/// RDNA2 (gfx1030) decoder for one guest wave width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gfx1030 {
    /// Wave width of the program being decoded (sizes implicit VCC/EXEC and VOP3 compare destinations).
    pub wave: MaskWidth,
}

impl Decoder for Gfx1030 {
    fn wave(&self) -> MaskWidth {
        self.wave
    }

    fn decode_one(&self, code: &[u32], offset: u32) -> Result<Inst, DecodeError> {
        let mut c = Ctx::new(code, offset, self.wave)?;
        let w0 = c.word(0)?;
        let encoding = bits::classify(w0).ok_or(DecodeError::UnknownEncoding { offset, word: w0 })?;
        c.enc = encoding;
        c.word(usize::from(bits::base_dwords(encoding)) - 1)?;
        match encoding {
            Encoding::Sop1 => {
                let op = c.opcode(sop1::OP.get(w0), Sop1Op::from_raw)?;
                let f = Fields { sdst: sop1::SDST.get(w0), ssrc0: sop1::SSRC0.get(w0), ..Fields::default() };
                c.scalar(Opcode::Sop1(op), op.sig(), &f, 0)
            }
            Encoding::Sop2 => {
                let op = c.opcode(sop2::OP.get(w0), Sop2Op::from_raw)?;
                let f = Fields {
                    sdst: sop2::SDST.get(w0),
                    ssrc0: sop2::SSRC0.get(w0),
                    ssrc1: sop2::SSRC1.get(w0),
                    ..Fields::default()
                };
                c.scalar(Opcode::Sop2(op), op.sig(), &f, 0)
            }
            Encoding::Sopc => {
                let op = c.opcode(sopc::OP.get(w0), SopcOp::from_raw)?;
                let f = Fields { ssrc0: sopc::SSRC0.get(w0), ssrc1: sopc::SSRC1.get(w0), ..Fields::default() };
                c.scalar(Opcode::Sopc(op), op.sig(), &f, 0)
            }
            Encoding::Sopk => {
                let op = c.opcode(sopk::OP.get(w0), SopkOp::from_raw)?;
                let f = Fields { sdst: sopk::SDST.get(w0), ..Fields::default() };
                c.scalar(Opcode::Sopk(op), op.sig(), &f, sopk::SIMM16.get(w0))
            }
            Encoding::Sopp => {
                let op = c.opcode(sopp::OP.get(w0), SoppOp::from_raw)?;
                c.scalar(Opcode::Sopp(op), op.sig(), &Fields::default(), sopp::SIMM16.get(w0))
            }
            Encoding::Vop1 => {
                let op = c.opcode(vop::VOP1_OP.get(w0), Vop1Op::from_raw)?;
                let f = Fields { vdst: vop::VDST.get(w0), src0: vop::SRC0.get(w0), ..Fields::default() };
                c.vop32(Opcode::Vop1(op), op.sig32(), &f)
            }
            Encoding::Vop2 => {
                let op = c.opcode(vop::VOP2_OP.get(w0), Vop2Op::from_raw)?;
                let f = Fields {
                    vdst: vop::VDST.get(w0),
                    vsrc1: vop::VSRC1.get(w0),
                    src0: vop::SRC0.get(w0),
                    ..Fields::default()
                };
                c.vop32(Opcode::Vop2(op), op.sig32(), &f)
            }
            Encoding::Vopc => {
                let op = c.opcode(vop::VOPC_OP.get(w0), VopcOp::from_raw)?;
                let f = Fields { vsrc1: vop::VSRC1.get(w0), src0: vop::SRC0.get(w0), ..Fields::default() };
                c.vop32(Opcode::Vopc(op), op.sig32(), &f)
            }
            Encoding::Vop3 => c.vop3(w0),
            Encoding::Smem => c.smem(w0),
            Encoding::Ds => c.ds(w0),
            Encoding::Flat => c.flat(w0),
            Encoding::Mubuf | Encoding::Mtbuf => c.buffer(w0),
            Encoding::Mimg => c.mimg(w0),
            Encoding::Dpp16 | Encoding::Sdwa | Encoding::Dpp8 => c.vop_ext(w0),
            Encoding::Vintrp => c.vintrp(w0),
            Encoding::Exp => c.exp(w0),
            Encoding::Vop3p => c.vop3p(w0),
        }
    }
}

/// Raw field values of one SALU/VALU instruction, 0 where the format has no such field.
#[derive(Default)]
struct Fields {
    sdst: u32,
    ssrc0: u32,
    ssrc1: u32,
    vdst: u32,
    vsrc1: u32,
    src0: u32,
    src1: u32,
    src2: u32,
    sdst3: u32,
}

/// Field value used by an operand slot, and the slot a field's "unused means zero" check belongs to.
fn field_of(f: &Fields, slot: F) -> Option<u32> {
    Some(match slot {
        F::Sdst => f.sdst,
        F::Ssrc0 => f.ssrc0,
        F::Ssrc1 => f.ssrc1,
        F::Vdst | F::Vsdst | F::Cmpx => f.vdst,
        F::Vsrc1 => f.vsrc1,
        F::Src0 => f.src0,
        F::Src1 => f.src1,
        F::Src2 => f.src2,
        F::Sdst3 => f.sdst3,
        F::Lit => return None,
    })
}

/// A bounds-checked view of the instruction at `offset`.
struct Ctx<'a> {
    code: &'a [u32],
    offset: u32,
    index: usize,
    wave: MaskWidth,
    enc: Encoding,
}

impl<'a> Ctx<'a> {
    fn new(code: &'a [u32], offset: u32, wave: MaskWidth) -> Res<Self> {
        if offset % 4 != 0 {
            return Err(DecodeError::Misaligned { offset });
        }
        Ok(Self { code, offset, index: (offset / 4) as usize, wave, enc: Encoding::Sopp })
    }

    /// Dword `n` of the instruction; `Truncated` if past the slice.
    fn word(&self, n: usize) -> Res<u32> {
        self.code.get(self.index + n).copied().ok_or(DecodeError::Truncated {
            offset: self.offset,
            need: u8::try_from(n + 1).unwrap_or(u8::MAX),
        })
    }

    fn reserved(&self) -> DecodeError {
        DecodeError::ReservedField { offset: self.offset, encoding: self.enc }
    }

    fn bad_operand(&self, code: u32) -> DecodeError {
        DecodeError::UnsupportedOperand { offset: self.offset, code: u16::try_from(code).unwrap_or(u16::MAX) }
    }

    fn opcode<T>(&self, raw: u32, from_raw: fn(u16) -> Option<T>) -> Res<T> {
        let opcode = raw as u16;
        from_raw(opcode).ok_or(DecodeError::UnsupportedOpcode { offset: self.offset, encoding: self.enc, opcode })
    }

    /// `ReservedField` unless `value` is zero.
    fn zero(&self, value: u32) -> Res<()> {
        if value == 0 { Ok(()) } else { Err(self.reserved()) }
    }

    fn sdst(&self, code: u32, dwords: u8) -> Res<RegRange> {
        decode_sdst(code as u16, dwords).ok_or_else(|| self.bad_operand(code))
    }

    fn vgpr(&self, first: u32, dwords: u8) -> Res<RegRange> {
        if dwords == 0 || first + u32::from(dwords) > 256 {
            return Err(self.bad_operand(first + 256));
        }
        Ok(RegRange { reg: Reg::Vgpr(first as u8), dwords })
    }

    /// Source operand from a 8/9-bit code; `cls` restricts it to VGPRs or non-VGPRs.
    fn src(&self, code: u32, dwords: u8, cls: u8, literal: Option<u32>) -> Res<SrcOperand> {
        if (cls == VG && code < 256) || (cls == SC && code >= 256) {
            return Err(self.bad_operand(code));
        }
        match decode_src(code as u16, dwords, literal) {
            Some(s @ SrcOperand::Reg(_)) => Ok(s),
            Some(_) if cls == RG => Err(self.bad_operand(code)),
            Some(s) => Ok(s),
            None => Err(self.bad_operand(code)),
        }
    }

    fn unsupported_opcode(&self, opcode: u16) -> DecodeError {
        DecodeError::UnsupportedOpcode { offset: self.offset, encoding: self.enc, opcode }
    }

    /// Byte target of a SOPP branch: next instruction + `simm16` dwords, inside the slice.
    fn branch_target(&self, simm16: i32) -> Res<u32> {
        let target = i64::from(self.offset) + 4 + 4 * i64::from(simm16);
        let end = 4 * self.code.len() as i64;
        match u32::try_from(target) {
            Ok(t) if target < end => Ok(t),
            _ => Err(DecodeError::BranchOutOfRange { offset: self.offset, target }),
        }
    }

    /// Walks an operand signature: decodes each slot, collects `dst`/`src`, reads the trailing literal if any.
    /// Returns the operands and the number of literal dwords (0 or 1).
    fn operands(&self, sig: &Sig, f: &Fields, base: usize) -> Res<(DstList, SrcList, u8)> {
        // Fields no slot uses must be zero; an unused scalar or vector source may also hold 128, the inline constant
        // 0 (the AMD driver encodes `s_getpc_b64` with SSRC0 = 128; LLVM gfx1030 decodes it [B]).
        for slot in [F::Sdst, F::Ssrc0, F::Ssrc1, F::Vdst, F::Vsrc1, F::Src0, F::Src1, F::Src2, F::Sdst3] {
            let used =
                sig.opds.iter().any(|o| o.f == slot || (slot == F::Vdst && matches!(o.f, F::Vsdst | F::Cmpx)));
            let value = field_of(f, slot).unwrap_or(0);
            let zero_src = value == 128 && matches!(slot, F::Ssrc0 | F::Ssrc1 | F::Src0 | F::Src1 | F::Src2);
            if !used && !zero_src {
                self.zero(value)?;
            }
        }
        let needs_literal = sig.opds.iter().any(|o| {
            o.f == F::Lit
                || (matches!(o.f, F::Ssrc0 | F::Ssrc1 | F::Src0 | F::Src1 | F::Src2)
                    && field_of(f, o.f) == Some(u32::from(crate::operand::LITERAL_CODE)))
        });
        let literal = if needs_literal { Some(self.word(base)?) } else { None };
        let mut dst = OperandVec::new();
        let mut src = OperandVec::new();
        for o in sig.opds {
            let dwords = if o.dw & MASK != 0 { self.wave.dwords() } else { o.dw };
            let v = field_of(f, o.f).unwrap_or(0);
            let s = match o.f {
                F::Sdst | F::Sdst3 => SrcOperand::Reg(self.sdst(v, dwords)?),
                F::Vsdst => {
                    if v >= 128 {
                        return Err(self.bad_operand(v));
                    }
                    SrcOperand::Reg(self.sdst(v, dwords)?)
                }
                F::Vdst | F::Vsrc1 => SrcOperand::Reg(self.vgpr(v, dwords)?),
                F::Cmpx => {
                    if v != 0 && v != 126 {
                        return Err(self.reserved());
                    }
                    continue;
                }
                F::Lit => SrcOperand::Literal32(literal.unwrap_or(0)),
                F::Ssrc0 | F::Ssrc1 | F::Src0 | F::Src1 | F::Src2 => self.src(v, dwords, o.cls, literal)?,
            };
            if o.rw & R != 0 {
                src.push(s);
            }
            if o.rw & W != 0 {
                match s {
                    SrcOperand::Reg(r) => dst.push(r),
                    _ => return Err(self.reserved()),
                }
            }
        }
        Ok((dst, src, u8::from(needs_literal)))
    }

    /// SOP1/SOP2/SOPC/SOPK/SOPP. `simm16` is zero for the formats without one.
    fn scalar(&self, op: Opcode, sig: Sig, f: &Fields, simm16: u32) -> Res<Inst> {
        // `s_endpgm` carries an optional immediate the hardware ignores (LLVM prints `s_endpgm 1` [B]).
        if !sig.imm && !matches!(op, Opcode::Sopp(SoppOp::SEndpgm)) {
            self.zero(simm16)?;
        }
        let (dst, src, lit) = self.operands(&sig, f, usize::from(bits::base_dwords(self.enc)))?;
        let flow = match sig.flow {
            Flow::Next => ControlFlow::Next,
            Flow::End => ControlFlow::End,
            Flow::Indirect => ControlFlow::Indirect,
            Flow::Jump => ControlFlow::Jump { target: self.branch_target(Field::new(15, 0).get_signed(simm16))? },
            Flow::Cond(cond) => {
                ControlFlow::CondJump { cond, target: self.branch_target(Field::new(15, 0).get_signed(simm16))? }
            }
        };
        let mods = if matches!(self.enc, Encoding::Sopk | Encoding::Sopp) {
            Modifiers::Simm16(simm16 as u16)
        } else {
            Modifiers::None
        };
        Ok(Inst {
            offset: self.offset,
            dwords: bits::base_dwords(self.enc) + lit,
            encoding: self.enc,
            op,
            dst,
            src,
            mods,
            implicit: sig.imp,
            flow,
        })
    }

    /// VOP1/VOP2/VOPC in the 32-bit encoding.
    fn vop32(&self, op: Opcode, sig: Sig, f: &Fields) -> Res<Inst> {
        let (dst, src, lit) = self.operands(&sig, f, 1)?;
        Ok(Inst {
            offset: self.offset,
            dwords: 1 + lit,
            encoding: self.enc,
            op,
            dst,
            src,
            mods: Modifiers::None,
            implicit: sig.imp,
            flow: ControlFlow::Next,
        })
    }

    /// VOP3 (A and B): VOP3-only ops and the promoted VOP1/VOP2/VOPC forms.
    fn vop3(&self, w0: u32) -> Res<Inst> {
        let w1 = self.word(1)?;
        let raw = vop3::OP.get(w0) as u16;
        if is_vop3_interp(raw) {
            return Err(DecodeError::UnsupportedEncoding { offset: self.offset, encoding: Encoding::Vintrp });
        }
        let none = || self.unsupported_opcode(raw);
        let (op, sig) = match raw {
            0x000..=0x0FF => {
                let o = VopcOp::from_raw(raw).ok_or_else(none)?;
                (Opcode::Vopc(o), o.sig64().ok_or_else(none)?)
            }
            0x100..=0x13F => {
                let o = Vop2Op::from_raw(raw - 0x100).ok_or_else(none)?;
                (Opcode::Vop2(o), o.sig64().ok_or_else(none)?)
            }
            0x180..=0x1FF => {
                let o = Vop1Op::from_raw(raw - 0x180).ok_or_else(none)?;
                (Opcode::Vop1(o), o.sig64().ok_or_else(none)?)
            }
            _ => {
                let o = Vop3Op::from_raw(raw).ok_or_else(none)?;
                (Opcode::Vop3(o), o.sig())
            }
        };
        let has_sdst = sig.opds.iter().any(|o| o.f == F::Sdst3);
        let f = Fields {
            vdst: vop3::VDST.get(w0),
            sdst3: if has_sdst { vop3::SDST.get(w0) } else { 0 },
            src0: vop3::SRC0.get(w1),
            src1: vop3::SRC1.get(w1),
            src2: vop3::SRC2.get(w1),
            ..Fields::default()
        };
        let (abs, op_sel) =
            if has_sdst { (0, 0) } else { (vop3::ABS.get(w0) as u8, vop3::OP_SEL.get(w0) as u8) };
        let neg = vop3::NEG.get(w1) as u8;
        let nsrc = sig.opds.iter().filter(|o| matches!(o.f, F::Src0 | F::Src1 | F::Src2)).count();
        if (u32::from(abs) | u32::from(neg)) >> nsrc != 0 {
            return Err(self.reserved());
        }
        let (dst, src, lit) = self.operands(&sig, &f, 2)?;
        Ok(Inst {
            offset: self.offset,
            dwords: 2 + lit,
            encoding: Encoding::Vop3,
            op,
            dst,
            src,
            mods: Modifiers::Vop(VopModifiers {
                abs,
                neg,
                clamp: vop3::CLAMP.flag(w0),
                omod: Omod::from_bits(vop3::OMOD.get(w1)),
                op_sel,
            }),
            implicit: sig.imp,
            flow: ControlFlow::Next,
        })
    }

    /// SDWA / DPP16 forms of VOP1/VOP2/VOPC (spec 10 §2 amendment 3C) and DPP8 of VOP1/VOP2 (spec 15 §2, only the XML's
    /// `VOP*_VOP_DPP8` ops). Only 32-bit operand ops; no literal; DPP `src0` is a VGPR; SDWA `src0`/`vsrc1` may be scalar
    /// codes (`S0`/`S1`); VOPC SDWA writes `sdst` when `SD`.
    fn vop_ext(&self, w0: u32) -> Res<Inst> {
        let w1 = self.word(1)?;
        let base = bits::vop_base(w0).ok_or(DecodeError::UnknownEncoding { offset: self.offset, word: w0 })?;
        let (op, sig, mut f) = match base {
            Encoding::Vop1 => {
                let op = self.opcode(vop::VOP1_OP.get(w0), Vop1Op::from_raw)?;
                (Opcode::Vop1(op), op.sig32(), Fields { vdst: vop::VDST.get(w0), ..Fields::default() })
            }
            Encoding::Vop2 => {
                let op = self.opcode(vop::VOP2_OP.get(w0), Vop2Op::from_raw)?;
                let f = Fields { vdst: vop::VDST.get(w0), vsrc1: vop::VSRC1.get(w0), ..Fields::default() };
                (Opcode::Vop2(op), op.sig32(), f)
            }
            _ => {
                let op = self.opcode(vop::VOPC_OP.get(w0), VopcOp::from_raw)?;
                (Opcode::Vopc(op), op.sig32(), Fields { vsrc1: vop::VSRC1.get(w0), ..Fields::default() })
            }
        };
        let unsupported = DecodeError::UnsupportedEncoding { offset: self.offset, encoding: self.enc };
        if sig.opds.iter().any(|o| o.dw > 1 && o.dw & MASK == 0 || o.f == F::Lit) {
            return Err(unsupported);
        }
        let is_dpp8 = self.enc == Encoding::Dpp8;
        let dpp8_ok = match op {
            Opcode::Vop1(o) => dpp_vop1(o.raw()),
            Opcode::Vop2(o) => dpp_vop2(o.raw()),
            _ => false,
        };
        if is_dpp8 && !dpp8_ok {
            return Err(unsupported);
        }
        let is_sdwa = self.enc == Encoding::Sdwa;
        let vopc = base == Encoding::Vopc;
        let (s0, s1) = if is_sdwa { (sdwa::S0.flag(w1), sdwa::S1.flag(w1)) } else { (false, false) };
        let src0 = if is_sdwa { sdwa::SRC0.get(w1) } else { dpp::SRC0.get(w1) };
        if s0 && src0 == u32::from(crate::operand::LITERAL_CODE) {
            return Err(self.bad_operand(src0));
        }
        f.src0 = if s0 { src0 } else { 256 + src0 };
        let (mut dst, mut src, _) = self.operands(&sig, &f, 2)?;
        let mut implicit = sig.imp;
        let uses_src1 = sig.opds.iter().any(|o| o.f == F::Vsrc1);
        if s1 {
            let at = sig.opds.iter().filter(|o| o.rw & R != 0).position(|o| o.f == F::Vsrc1).ok_or(unsupported)?;
            let code = vop::VSRC1.get(w0);
            if code == u32::from(crate::operand::LITERAL_CODE) {
                return Err(self.bad_operand(code));
            }
            src[at] = self.src(code, 1, 0, None)?;
        }
        let bit = |fl: Field, i: u8| u8::from(fl.flag(w1)) << i;
        let mods = if is_dpp8 {
            let mut lane_sel = [0; 8];
            for (i, l) in (0..).zip(lane_sel.iter_mut()) {
                *l = dpp8::lane_sel(w1, i);
            }
            Modifiers::Dpp8(Dpp8Modifiers { lane_sel, fetch_inactive: vop::SRC0.get(w0) == bits::SRC0_DPP8_FI })
        } else if is_sdwa {
            if w1 & sdwa::RESERVED != 0 || (!uses_src1 && (s1 || w1 >> 27 & 0x7 != 0)) {
                return Err(self.reserved());
            }
            let mut m = SdwaModifiers {
                vop: VopModifiers {
                    abs: bit(sdwa::SRC0_ABS, 0) | bit(sdwa::SRC1_ABS, 1),
                    neg: bit(sdwa::SRC0_NEG, 0) | bit(sdwa::SRC1_NEG, 1),
                    ..VopModifiers::default()
                },
                dst_sel: 6,
                dst_unused: 0,
                src_sel: [sdwa::SRC0_SEL.get(w1) as u8, if uses_src1 { sdwa::SRC1_SEL.get(w1) as u8 } else { 6 }],
                sext: bit(sdwa::SRC0_SEXT, 0) | bit(sdwa::SRC1_SEXT, 1),
            };
            if m.src_sel.iter().any(|&s| s > 6) {
                return Err(self.reserved());
            }
            if vopc {
                if sdwa::SD.flag(w1) {
                    if implicit.contains(Implicit::WRITE_EXEC) {
                        return Err(self.reserved());
                    }
                    dst.push(self.sdst(sdwa::SDST.get(w1), self.wave.dwords())?);
                    implicit = implicit.without(Implicit::WRITE_VCC);
                } else {
                    self.zero(sdwa::SDST.get(w1))?;
                }
            } else {
                m.dst_sel = sdwa::DST_SEL.get(w1) as u8;
                m.dst_unused = sdwa::DST_UNUSED.get(w1) as u8;
                m.vop.clamp = sdwa::CLAMP.flag(w1);
                m.vop.omod = Omod::from_bits(sdwa::OMOD.get(w1));
                if m.dst_sel > 6 || m.dst_unused > 2 {
                    return Err(self.reserved());
                }
            }
            Modifiers::Sdwa(m)
        } else {
            let ctrl = dpp::CTRL.get(w1);
            if dpp::RESERVED.get(w1) != 0 || !dpp::valid_ctrl(ctrl) {
                return Err(self.reserved());
            }
            Modifiers::Dpp(DppModifiers {
                vop: VopModifiers {
                    abs: bit(dpp::SRC0_ABS, 0) | bit(dpp::SRC1_ABS, 1),
                    neg: bit(dpp::SRC0_NEG, 0) | bit(dpp::SRC1_NEG, 1),
                    ..VopModifiers::default()
                },
                ctrl: ctrl as u16,
                fetch_inactive: dpp::FI.flag(w1),
                bound_ctrl: dpp::BOUND_CTRL.flag(w1),
                row_mask: dpp::ROW_MASK.get(w1) as u8,
                bank_mask: dpp::BANK_MASK.get(w1) as u8,
            })
        };
        if !uses_src1 {
            let m = match mods {
                Modifiers::Sdwa(m) => m.vop,
                Modifiers::Dpp(m) => m.vop,
                _ => VopModifiers::default(),
            };
            if (m.abs | m.neg) >> 1 != 0 {
                return Err(self.reserved());
            }
        }
        Ok(Inst {
            offset: self.offset,
            dwords: 2,
            encoding: self.enc,
            op,
            dst,
            src,
            mods,
            implicit,
            flow: ControlFlow::Next,
        })
    }

    fn sgpr_src(&self, code: u32, dwords: u8) -> Res<SrcOperand> {
        Ok(SrcOperand::Reg(self.sdst(code, dwords)?))
    }

    /// SMEM: `s_load_*`, `s_buffer_load_*`, `s_memtime`, cache invalidates.
    fn smem(&self, w0: u32) -> Res<Inst> {
        let w1 = self.word(1)?;
        if w0 & smem::RESERVED0 != 0 || w1 & smem::RESERVED1 != 0 {
            return Err(self.reserved());
        }
        let op = self.opcode(smem::OP.get(w0), SmemOp::from_raw)?;
        let sh = op.shape();
        let mut dst = OperandVec::new();
        let mut src = OperandVec::new();
        let mut offset = SmemOffset { imm: smem::OFFSET.get_signed(w1), sgpr: None };
        let soffset = smem::SOFFSET.get(w1);
        if sh.sdata > 0 {
            dst.push(self.sdst(smem::SDATA.get(w0), sh.sdata)?);
        } else {
            self.zero(smem::SDATA.get(w0))?;
        }
        if sh.sbase > 0 {
            src.push(self.sgpr_src(smem::SBASE.get(w0) * 2, sh.sbase)?);
            match soffset {
                125 => {}
                0..=105 => {
                    offset.sgpr = Some(soffset as u8);
                    src.push(self.sgpr_src(soffset, 1)?);
                }
                _ => return Err(self.bad_operand(soffset)),
            }
        } else {
            self.zero(smem::SBASE.get(w0))?;
            self.zero(smem::OFFSET.get(w1))?;
            if soffset != 0 && soffset != 125 {
                return Err(self.reserved());
            }
            offset.sgpr = None;
        }
        Ok(Inst {
            offset: self.offset,
            dwords: 2,
            encoding: Encoding::Smem,
            op: Opcode::Smem(op),
            dst,
            src,
            mods: Modifiers::Smem(SmemModifiers { offset, glc: smem::GLC.flag(w0), dlc: smem::DLC.flag(w0) }),
            implicit: Implicit::NONE,
            flow: ControlFlow::Next,
        })
    }

    /// DS (LDS): reads, writes, atomics, `ds_bpermute_b32`, ...
    fn ds(&self, w0: u32) -> Res<Inst> {
        let w1 = self.word(1)?;
        if w0 & ds::RESERVED0 != 0 {
            return Err(self.reserved());
        }
        let op = self.opcode(ds::OP.get(w0), DsOp::from_raw)?;
        let sh = op.shape();
        let mut dst = OperandVec::new();
        let mut src = OperandVec::new();
        let slot = |field: Field, dwords: u8| -> Res<Option<RegRange>> {
            if dwords > 0 {
                Ok(Some(self.vgpr(field.get(w1), dwords)?))
            } else {
                self.zero(field.get(w1)).map(|()| None)
            }
        };
        dst.extend(slot(ds::VDST, sh.vdst)?);
        src.extend(slot(ds::ADDR, u8::from(sh.addr))?.map(SrcOperand::Reg));
        src.extend(slot(ds::DATA0, sh.data0)?.map(SrcOperand::Reg));
        src.extend(slot(ds::DATA1, sh.data1)?.map(SrcOperand::Reg));
        Ok(Inst {
            offset: self.offset,
            dwords: 2,
            encoding: Encoding::Ds,
            op: Opcode::Ds(op),
            dst,
            src,
            mods: Modifiers::Ds(DsModifiers {
                offset0: ds::OFFSET0.get(w0) as u8,
                offset1: ds::OFFSET1.get(w0) as u8,
                gds: ds::GDS.flag(w0),
            }),
            implicit: if sh.m0 { Implicit::READ_M0 } else { Implicit::NONE },
            flow: ControlFlow::Next,
        })
    }

    /// FLAT / SCRATCH / GLOBAL.
    fn flat(&self, w0: u32) -> Res<Inst> {
        let w1 = self.word(1)?;
        if w0 & flat::RESERVED0 != 0 || w1 & flat::RESERVED1 != 0 || flat::LDS.flag(w0) {
            return Err(self.reserved());
        }
        let seg = flat::SEG.get(w0);
        if seg > 2 {
            return Err(self.reserved());
        }
        let raw = (seg << 8) | flat::OP.get(w0);
        let op = self.opcode(raw, FlatOp::from_raw)?;
        let sh = op.shape();
        let segment = op.segment();
        let saddr = flat::SADDR.get(w1);
        let glc = flat::GLC.flag(w0);
        let off = flat::OFFSET.get(w0);
        let offset = match segment {
            FlatSegment::Flat => {
                // Generic addresses take an unsigned 11-bit offset; bit 11 is reserved.
                self.zero(off >> 11)?;
                off as i16
            }
            _ => flat::OFFSET.get_signed(w0) as i16,
        };
        let mut src = OperandVec::new();
        let addr = flat::ADDR.get(w1);
        match segment {
            FlatSegment::Flat => {
                if saddr != flat::SADDR_OFF {
                    return Err(self.reserved());
                }
                src.push(SrcOperand::Reg(self.vgpr(addr, 2)?));
            }
            FlatSegment::Global if saddr == flat::SADDR_OFF => {
                if !sh.addr {
                    return Err(self.reserved());
                }
                src.push(SrcOperand::Reg(self.vgpr(addr, 2)?));
            }
            FlatSegment::Global => {
                if sh.addr {
                    src.push(SrcOperand::Reg(self.vgpr(addr, 1)?));
                } else {
                    self.zero(addr)?;
                }
                src.push(self.sgpr_src(saddr, 2)?);
            }
            FlatSegment::Scratch if saddr == flat::SADDR_OFF => {
                if !sh.addr {
                    return Err(self.reserved());
                }
                src.push(SrcOperand::Reg(self.vgpr(addr, 1)?));
            }
            FlatSegment::Scratch => {
                self.zero(addr)?;
                src.push(self.sgpr_src(saddr, 1)?);
            }
        }
        if sh.data > 0 {
            src.push(SrcOperand::Reg(self.vgpr(flat::DATA.get(w1), sh.data)?));
        } else {
            self.zero(flat::DATA.get(w1))?;
        }
        let mut dst = OperandVec::new();
        if sh.vdst > 0 && (!sh.atomic || glc) {
            dst.push(self.vgpr(flat::VDST.get(w1), sh.vdst)?);
        } else {
            self.zero(flat::VDST.get(w1))?;
        }
        Ok(Inst {
            offset: self.offset,
            dwords: 2,
            encoding: Encoding::Flat,
            op: Opcode::Flat(op),
            dst,
            src,
            mods: Modifiers::Flat(FlatModifiers {
                seg: segment,
                offset,
                glc,
                slc: flat::SLC.flag(w0),
                dlc: flat::DLC.flag(w0),
            }),
            implicit: Implicit::NONE,
            flow: ControlFlow::Next,
        })
    }

    /// MUBUF and MTBUF.
    fn buffer(&self, w0: u32) -> Res<Inst> {
        let w1 = self.word(1)?;
        let typed = self.enc == Encoding::Mtbuf;
        let (raw, lds, format) = if typed {
            (0x100 | mtbuf::OP_LO.get(w0) | (mtbuf::OP_HI.get(w1) << 3), false, Some(mtbuf::FORMAT.get(w0) as u8))
        } else {
            if w0 & mubuf::RESERVED0 != 0 || w1 & mubuf::RESERVED1 != 0 {
                return Err(self.reserved());
            }
            (mubuf::OP_LO.get(w0) | (mubuf::OP_HI.get(w0) << 7), mubuf::LDS.flag(w0), None)
        };
        let op = self.opcode(raw, BufOp::from_raw)?;
        let sh = op.shape();
        let (offen, idxen, glc, tfe) = (mubuf::OFFEN.flag(w0), mubuf::IDXEN.flag(w0), mubuf::GLC.flag(w0), mubuf::TFE.flag(w1));
        let mut src = OperandVec::new();
        let mut dst = OperandVec::new();
        let mut implicit = Implicit::NONE;
        let nvaddr = u8::from(offen) + u8::from(idxen);
        let vaddr = mubuf::VADDR.get(w1);
        let vdata = mubuf::VDATA.get(w1);
        if sh.kind == BUF_NONE {
            // Cache invalidates take no operands: offset, glc, dlc (word 0) and slc (word 1) must be zero too.
            if offen
                || idxen
                || tfe
                || lds
                || mubuf::OFFSET.get(w0) | mubuf::GLC.get(w0) | mubuf::DLC.get(w0) | mubuf::SLC.get(w1) != 0
                || vaddr | vdata | mubuf::SRSRC.get(w1) | mubuf::SOFFSET.get(w1) != 0
            {
                return Err(self.reserved());
            }
        } else {
            if nvaddr > 0 {
                src.push(SrcOperand::Reg(self.vgpr(vaddr, nvaddr)?));
            } else {
                self.zero(vaddr)?;
            }
            src.push(self.sgpr_src(mubuf::SRSRC.get(w1) * 4, 4)?);
            let soffset = mubuf::SOFFSET.get(w1);
            src.push(decode_src(soffset as u16, 1, None).ok_or_else(|| self.bad_operand(soffset))?);
            match sh.kind {
                BUF_LOAD if lds => {
                    if tfe {
                        return Err(self.reserved());
                    }
                    self.zero(vdata)?;
                    implicit = Implicit::READ_M0;
                }
                BUF_LOAD => dst.push(self.vgpr(vdata, sh.vdata + u8::from(tfe))?),
                BUF_STORE | BUF_ATOMIC => {
                    if tfe || lds {
                        return Err(self.reserved());
                    }
                    src.push(SrcOperand::Reg(self.vgpr(vdata, sh.vdata)?));
                    if sh.kind == BUF_ATOMIC && glc {
                        dst.push(self.vgpr(vdata, sh.ret)?);
                    }
                }
                _ => return Err(self.reserved()),
            }
        }
        Ok(Inst {
            offset: self.offset,
            dwords: 2,
            encoding: self.enc,
            op: Opcode::Buf(op),
            dst,
            src,
            mods: Modifiers::Buffer(BufferModifiers {
                offset: mubuf::OFFSET.get(w0) as u16,
                offen,
                idxen,
                glc,
                slc: mubuf::SLC.flag(w1),
                dlc: mubuf::DLC.flag(w0),
                lds,
                tfe,
                format,
            }),
            implicit,
            flow: ControlFlow::Next,
        })
    }

    /// MIMG including NSA addresses.
    fn mimg(&self, w0: u32) -> Res<Inst> {
        let w1 = self.word(1)?;
        if w0 & mimg::RESERVED0 != 0 || w1 & mimg::RESERVED1 != 0 || mimg::DA.flag(w0) {
            return Err(self.reserved());
        }
        let raw = mimg::OP_LO.get(w0) | (mimg::OP_HI.get(w0) << 7);
        let op = self.opcode(raw, ImgOp::from_raw)?;
        let sh = op.shape();
        let nsa = mimg::NSA.get(w0) as u8;
        for k in 0..usize::from(nsa) {
            self.word(2 + k)?;
        }
        let a16 = mimg::A16.flag(w1);
        if sh.kind == IMG_BVH {
            return self.mimg_bvh(w0, w1, op, a16);
        }
        // `a16` packs coordinates and the trailing lod/clamp/mip two per dword (low half first); the leading
        // offset/bias/compare operands and the derivatives keep their dwords (gfx1030 has G16: only `_g16` packs those).
        let packed = |k: u8| if a16 { k.div_ceil(2) } else { k };
        let dim = mimg::DIM.get(w0) as usize;
        if sh.nomsaa && dim >= 6 {
            return Err(self.reserved());
        }
        let n = if sh.coords {
            let grads = match sh.deriv {
                0 => 0,
                1 => 2 * GRADS[dim],
                _ => 2 * GRADS[dim].div_ceil(2),
            };
            sh.pre + grads + packed(COORDS[dim] + sh.post)
        } else {
            packed(1)
        };
        let dmask = mimg::DMASK.get(w0);
        let comps = dmask.count_ones() as u8;
        let ok = match sh.kind {
            IMG_ATOMIC => comps == if sh.cmpswap { 2 } else { 1 },
            _ if sh.gather => comps == 1,
            _ => comps >= 1,
        };
        if !ok {
            return Err(self.reserved());
        }
        let (tfe, lwe, d16) = (mimg::TFE.flag(w0), mimg::LWE.flag(w0), mimg::D16.flag(w1));
        let writes_data = matches!(sh.kind, IMG_STORE | IMG_ATOMIC);
        if (writes_data && (tfe || lwe)) || (sh.kind == IMG_ATOMIC && d16) {
            return Err(self.reserved());
        }
        let data_comps = if sh.gather { 4 } else { comps };
        let mut data_dw = if d16 { data_comps.div_ceil(2) } else { data_comps };
        let mut src = self.mimg_addr(w0, w1, n)?;
        let r128 = mimg::R128.flag(w0);
        src.push(self.sgpr_src(mimg::SRSRC.get(w1) * 4, if r128 { 4 } else { 8 })?);
        if sh.sampler {
            src.push(self.sgpr_src(mimg::SSAMP.get(w1) * 4, 4)?);
        } else {
            self.zero(mimg::SSAMP.get(w1))?;
        }
        let vdata = mimg::VDATA.get(w1);
        let mut dst = OperandVec::new();
        match sh.kind {
            IMG_STORE => src.push(SrcOperand::Reg(self.vgpr(vdata, data_dw)?)),
            IMG_ATOMIC => {
                src.push(SrcOperand::Reg(self.vgpr(vdata, data_dw)?));
                if mimg::GLC.flag(w0) {
                    dst.push(self.vgpr(vdata, if sh.cmpswap { data_dw / 2 } else { data_dw })?);
                }
            }
            _ => {
                if tfe || lwe {
                    data_dw += 1;
                }
                dst.push(self.vgpr(vdata, data_dw)?);
            }
        }
        Ok(Inst {
            offset: self.offset,
            dwords: 2 + nsa,
            encoding: Encoding::Mimg,
            op: Opcode::Img(op),
            dst,
            src,
            mods: Modifiers::Image(ImageModifiers {
                dmask: dmask as u8,
                dim: dim as u8,
                unorm: mimg::UNORM.flag(w0),
                glc: mimg::GLC.flag(w0),
                slc: mimg::SLC.flag(w0),
                dlc: mimg::DLC.flag(w0),
                r128,
                a16,
                d16,
                tfe,
                lwe,
                nsa_dwords: nsa,
            }),
            implicit: Implicit::NONE,
            flow: ControlFlow::Next,
        })
    }
}

/// Coordinate dwords per `SQ_RSRC_IMG_*` dimension: 1D, 2D, 3D, Cube, 1D array, 2D array, 2D MSAA, 2D MSAA array.
const COORDS: [u8; 8] = [1, 2, 3, 3, 2, 3, 3, 4];
/// Gradient axes per dimension (derivative operands come in `dx`/`dy` pairs per axis). Cube derivatives are taken
/// over the two face axes (`dx`/`dy` of s,t), not the three coordinate components.
const GRADS: [u8; 8] = [1, 2, 3, 2, 1, 2, 2, 2];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode_all;
    use crate::inst::BranchCond;

    /// `s_branch 1; s_nop 0; s_cbranch_execz -3; s_endpgm`: encodings per the RDNA2 SOPP layout.
    #[test]
    fn sopp_control_flow() {
        let code = [0xBF82_0001, 0xBF80_0000, 0xBF88_FFFD, 0xBF81_0000];
        let d = Gfx1030 { wave: MaskWidth::Wave64 };
        let insts = decode_all(&d, &code).map_err(|e| e.to_string());
        let flows: Vec<_> = insts.iter().flatten().map(|i| i.flow).collect();
        assert_eq!(
            flows,
            [
                ControlFlow::Jump { target: 8 },
                ControlFlow::Next,
                ControlFlow::CondJump { cond: BranchCond::Execz, target: 0 },
                ControlFlow::End,
            ]
        );
        assert_eq!(d.decode_one(&[0xBF82_0005], 0), Err(DecodeError::BranchOutOfRange { offset: 0, target: 24 }));
        assert_eq!(
            d.decode_one(&[0xCC80_0000, 0], 0),
            Err(DecodeError::ReservedField { offset: 0, encoding: Encoding::Vop3p })
        );
    }
}
