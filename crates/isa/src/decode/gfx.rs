//! Slice 5 formats (spec 15 §2): VINTRP, EXP, VOP3P, the `image_bvh*_intersect_ray` MIMG ops and the shared MIMG
//! address walk. Same discipline as the parent module: every field is decoded or must be zero, anything the text or the
//! hardware contract cannot represent exactly is a [`crate::DecodeError`].

use super::{Ctx, Res};
use crate::bits::{exp, mimg, vintrp, vop3p};
use crate::inst::{ControlFlow, Encoding, ImgOp, Implicit, Inst, Modifiers, Opcode, SrcList};
use crate::operand::{
    ExpModifiers, ExpTarget, ImageModifiers, SrcOperand, VintrpModifiers, VintrpParam, Vop3pModifiers,
};
use crate::operand_vec::OperandVec;
use crate::shape::{o, Opd, Sig, AN, F, Flow, R, W};
use crate::tables::{VintrpOp, Vop3pOp};

/// VOP3P operand signatures: `vdst, src0, src1[, src2]`, every source any 9-bit code (literal allowed).
const VOP3P_2: &[Opd] = &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN)];
const VOP3P_3: &[Opd] = &[o(F::Vdst, 1, W, AN), o(F::Src0, 1, R, AN), o(F::Src1, 1, R, AN), o(F::Src2, 1, R, AN)];
/// `src2` code LLVM writes for a two-source VOP3P op (inline constant 0); accepted like 0.
const ABSENT_SRC2: u32 = 128;

impl Ctx<'_> {
    /// VINTRP: `v_interp_p1/p2_f32 vdst, vsrc, attrN.c` and `v_interp_mov_f32 vdst, p10|p20|p0, attrN.c`.
    pub(super) fn vintrp(&self, w0: u32) -> Res<Inst> {
        let op = self.opcode(vintrp::OP.get(w0), VintrpOp::from_raw)?;
        let attr = vintrp::ATTR.get(w0);
        if attr > 31 {
            return Err(self.reserved());
        }
        let vsrc = vintrp::VSRC.get(w0);
        let mut dst = OperandVec::new();
        dst.push(self.vgpr(vintrp::VDST.get(w0), 1)?);
        let mut src = OperandVec::new();
        let mut implicit = Implicit::READ_M0;
        let param = match op {
            VintrpOp::VInterpMovF32 => Some(match vsrc {
                0 => VintrpParam::P10,
                1 => VintrpParam::P20,
                2 => VintrpParam::P0,
                _ => return Err(self.reserved()),
            }),
            VintrpOp::VInterpP1F32 | VintrpOp::VInterpP2F32 => {
                src.push(SrcOperand::Reg(self.vgpr(vsrc, 1)?));
                if op == VintrpOp::VInterpP2F32 {
                    implicit = implicit.with(Implicit::READS_DST);
                }
                None
            }
        };
        Ok(Inst {
            offset: self.offset,
            dwords: 1,
            encoding: Encoding::Vintrp,
            op: Opcode::Vintrp(op),
            dst,
            src,
            mods: Modifiers::Vintrp(VintrpModifiers { attr: attr as u8, chan: vintrp::CHAN.get(w0) as u8, param }),
            implicit,
            flow: ControlFlow::Next,
        })
    }

    /// EXP: `src` is always the four `VSRC` fields in field order; `en` / `compr` decide what is printed and exported.
    pub(super) fn exp(&self, w0: u32) -> Res<Inst> {
        let w1 = self.word(1)?;
        if w0 & exp::RESERVED0 != 0 {
            return Err(self.reserved());
        }
        let target = ExpTarget::from_raw(exp::TARGET.get(w0) as u8).ok_or_else(|| self.reserved())?;
        let mut src = OperandVec::new();
        for field in exp::VSRC {
            src.push(SrcOperand::Reg(self.vgpr(field.get(w1), 1)?));
        }
        Ok(Inst {
            offset: self.offset,
            dwords: 2,
            encoding: Encoding::Exp,
            op: Opcode::Exp,
            dst: OperandVec::new(),
            src,
            mods: Modifiers::Exp(ExpModifiers {
                target,
                en: exp::EN.get(w0) as u8,
                compr: exp::COMPR.flag(w0),
                done: exp::DONE.flag(w0),
                vm: exp::VM.flag(w0),
            }),
            implicit: Implicit::READ_EXEC,
            flow: ControlFlow::Next,
        })
    }

    /// VOP3P. Modifier bits of an absent source must be zero, except `op_sel_hi`, which encoders set to their default
    /// there and the hardware ignores: it is dropped. An absent `src2` field is 0 or 128 (LLVM encodes inline `0`).
    /// Byte / nibble dot products refuse `op_sel` (as LLVM does); `v_fma_mix*` refuse a literal (LLVM 23 prints it as
    /// `lit(..)` or truncated to 16 bits depending on the slot, so there is no canonical text).
    pub(super) fn vop3p(&self, w0: u32) -> Res<Inst> {
        let w1 = self.word(1)?;
        if w0 & vop3p::RESERVED0 != 0 {
            return Err(self.reserved());
        }
        let op = self.opcode(vop3p::OP.get(w0), Vop3pOp::from_raw)?;
        let present = (1u8 << op.sources()) - 1;
        let op_sel = vop3p::OP_SEL.get(w0) as u8;
        let neg_lo = vop3p::NEG.get(w1) as u8;
        let neg_hi = vop3p::NEG_HI.get(w0) as u8;
        let op_sel_hi = (vop3p::OP_SEL_HI.get(w1) | vop3p::OP_SEL_HI_2.get(w0) << 2) as u8 & present;
        if (op_sel | neg_lo | neg_hi) & !present != 0 || (op.is_dot_byte() && op_sel != 0) {
            return Err(self.reserved());
        }
        let sig = Sig {
            opds: if op.sources() == 3 { VOP3P_3 } else { VOP3P_2 },
            imp: Implicit::NONE,
            imm: false,
            flow: Flow::Next,
        };
        let src2 = match vop3p::SRC2.get(w1) {
            ABSENT_SRC2 if op.sources() == 2 => 0,
            s => s,
        };
        let f = super::Fields {
            vdst: vop3p::VDST.get(w0),
            src0: vop3p::SRC0.get(w1),
            src1: vop3p::SRC1.get(w1),
            src2,
            ..super::Fields::default()
        };
        let literal = u32::from(crate::operand::LITERAL_CODE);
        if op.is_mix() && [f.src0, f.src1, f.src2].contains(&literal) {
            return Err(self.bad_operand(literal));
        }
        let (dst, src, lit) = self.operands(Opcode::Vop3p(op), &sig, &f, 2)?;
        // The 16-bit mixed results replace one half of `vdst` and keep the other.
        let implicit = if matches!(op, Vop3pOp::VFmaMixloF16 | Vop3pOp::VFmaMixhiF16) {
            Implicit::READS_DST
        } else {
            Implicit::NONE
        };
        Ok(Inst {
            offset: self.offset,
            dwords: 2 + lit,
            encoding: Encoding::Vop3p,
            op: Opcode::Vop3p(op),
            dst,
            src,
            mods: Modifiers::Vop3p(Vop3pModifiers { op_sel, op_sel_hi, neg_lo, neg_hi, clamp: vop3p::CLAMP.flag(w0) }),
            implicit,
            flow: ControlFlow::Next,
        })
    }

    /// `image_bvh_intersect_ray` / `image_bvh64_intersect_ray`: 4-dword result, 128-bit resource, no sampler. Address
    /// dwords: node pointer (1 or 2), ray extent 1, origin 3, direction 3, inverse direction 3; under `a16` direction
    /// and inverse direction share 3 dwords. Every other field is fixed (`dmask = 0xf`, `unorm`, `r128`, `dim = 0`).
    pub(super) fn mimg_bvh(&self, w0: u32, w1: u32, op: ImgOp, a16: bool) -> Res<Inst> {
        let fixed = mimg::DMASK.get(w0) == 0xF
            && mimg::DIM.get(w0) == 0
            && mimg::UNORM.flag(w0)
            && mimg::R128.flag(w0)
            && !(mimg::D16.flag(w1)
                || mimg::TFE.flag(w0)
                || mimg::LWE.flag(w0)
                || mimg::GLC.flag(w0)
                || mimg::SLC.flag(w0)
                || mimg::DLC.flag(w0));
        if !fixed {
            return Err(self.reserved());
        }
        self.zero(mimg::SSAMP.get(w1))?;
        let node = if op == ImgOp::ImageBvh64IntersectRay { 2 } else { 1 };
        let n = node + 1 + 3 + if a16 { 3 } else { 6 };
        let mut src = self.mimg_addr(w0, w1, n)?;
        src.push(self.sgpr_src(mimg::SRSRC.get(w1) * 4, 4)?);
        let mut dst = OperandVec::new();
        dst.push(self.vgpr(mimg::VDATA.get(w1), 4)?);
        let nsa = mimg::NSA.get(w0) as u8;
        Ok(Inst {
            offset: self.offset,
            dwords: 2 + nsa,
            encoding: Encoding::Mimg,
            op: Opcode::Img(op),
            dst,
            src,
            mods: Modifiers::Image(ImageModifiers {
                dmask: 0xF,
                dim: 0,
                unorm: true,
                r128: true,
                a16,
                nsa_dwords: nsa,
                ..ImageModifiers::default()
            }),
            implicit: Implicit::NONE,
            flow: ControlFlow::Next,
        })
    }

    /// MIMG address operands: `n` dwords from `VADDR`, or with NSA one VGPR per dword (`VADDR`, then the NSA bytes).
    pub(super) fn mimg_addr(&self, w0: u32, w1: u32, n: u8) -> Res<SrcList> {
        let nsa = mimg::NSA.get(w0) as u8;
        let mut src = OperandVec::new();
        let vaddr = mimg::VADDR.get(w1);
        if nsa == 0 {
            src.push(SrcOperand::Reg(self.vgpr(vaddr, n)?));
            return Ok(src);
        }
        if n < 2 || (n - 1).div_ceil(4) != nsa {
            return Err(self.reserved());
        }
        src.push(SrcOperand::Reg(self.vgpr(vaddr, 1)?));
        for i in 0..usize::from(n - 1) {
            let byte = (self.word(2 + i / 4)? >> (8 * (i % 4))) & 0xFF;
            src.push(SrcOperand::Reg(self.vgpr(byte, 1)?));
        }
        // Unused trailing address bytes must be zero.
        for i in usize::from(n - 1)..4 * usize::from(nsa) {
            self.zero((self.word(2 + i / 4)? >> (8 * (i % 4))) & 0xFF)?;
        }
        Ok(src)
    }
}
