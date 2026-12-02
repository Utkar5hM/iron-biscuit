//! FP16 and packed 16-bit lowering (spec 15 §3).
//!
//! A 16-bit value is one half of a dword. Floats are reached with a `U32 <-> Vec2(F16)` bitcast (component 0 = low
//! half), so only the `Float16` capability is needed; 16-bit integers are extracted into 32-bit arithmetic and
//! repacked, so `Int16` never is. A scalar 16-bit result replaces one half of the destination and preserves the other
//! (gfx10 [B: LLVM `zeroesHigh16BitsOfDest`]); VOP3 `op_sel` bit `i` picks the high half of source `i`, bit 3 the high
//! half of the destination. An inline float constant of a 16-bit operand is its binary16 encoding in the low half
//! [B: LLVM `getLit16Encoding`]. `omod`, SDWA and DPP forms, integer `clamp`, `v_dot*`, `v_fma_mix*` and the
//! transcendental / `ldexp` / `frexp` / `div_fixup` f16 ops stay refused.

use super::{Lowerer, R};
use crate::config::LiftError;
use crate::ir::{FloatCmp, IrOp, Scalar, Ty, Value};
use biscuit_isa::{InlineFloat, Inst, Modifiers, Omod, Reg, RegRange, SrcOperand};

/// binary16 encoding of an inline float constant.
const fn f16_bits(f: InlineFloat) -> u32 {
    match f {
        InlineFloat::Half => 0x3800,
        InlineFloat::NegHalf => 0xB800,
        InlineFloat::One => 0x3C00,
        InlineFloat::NegOne => 0xBC00,
        InlineFloat::Two => 0x4000,
        InlineFloat::NegTwo => 0xC000,
        InlineFloat::Four => 0x4400,
        InlineFloat::NegFour => 0xC400,
        InlineFloat::InvTwoPi => 0x3118,
    }
}

impl Lowerer<'_> {
    pub(super) fn need_f16(&self) -> Result<(), LiftError> {
        if self.cfg.target.float16 { Ok(()) } else { Err(self.missing("shaderFloat16")) }
    }

    /// Dword holding a 16-bit-typed source. On integer 16-bit ops, inline floats are refused until confirmed on HW.
    fn read16(&mut self, s: &SrcOperand, float: bool) -> Result<Value, LiftError> {
        match *s {
            SrcOperand::InlineFloat(f) if float => Ok(self.c32(f16_bits(f))),
            SrcOperand::InlineFloat(_) => Err(self.err("inline float on 16-bit integer op")),
            _ => self.read32(s),
        }
    }

    /// One half of `w` as an F16.
    pub(super) fn half_f(&mut self, w: Value, hi: bool) -> Value {
        let v = self.op(IrOp::Bitcast, &[w], Ty::Vec2(Scalar::F16));
        self.op(IrOp::Extract(u32::from(hi)), &[v], Ty::F16)
    }

    /// One half of `w` zero- or sign-extended to 32 bits.
    pub(super) fn half_i(&mut self, w: Value, hi: bool, signed: bool) -> Value {
        let (o, n) = (self.c32(if hi { 16 } else { 0 }), self.c32(16));
        self.op(if signed { IrOp::BitExtractS } else { IrOp::BitExtractU }, &[w, o, n], Ty::U32)
    }

    /// Dword with `lo` and `hi` as its halves.
    fn pack_f(&mut self, lo: Value, hi: Value) -> Value {
        let v = self.op(IrOp::Construct, &[lo, hi], Ty::Vec2(Scalar::F16));
        self.op(IrOp::Bitcast, &[v], Ty::U32)
    }

    /// One half of `w` converted to F32 (exact).
    pub(super) fn half_to_f32(&mut self, w: Value, hi: bool) -> Value {
        let h = self.half_f(w, hi);
        self.op(IrOp::FConvert, &[h], Ty::F32)
    }

    fn dst_vgpr(&self, inst: &Inst, m: &'static str) -> Result<u8, LiftError> {
        match inst.dst.first() {
            Some(RegRange { reg: Reg::Vgpr(n), .. }) => Ok(*n),
            _ => Err(self.err(m)),
        }
    }

    /// Writes the low 16 bits of `bits` to one half of the destination VGPR, preserving the other half.
    fn write_half(&mut self, n: u8, bits: Value, hi: bool) {
        let old = self.vread(n);
        let (o, w) = (self.c32(if hi { 16 } else { 0 }), self.c32(16));
        let r = self.op(IrOp::BitInsert, &[old, bits, o, w], Ty::U32);
        self.write_v(n, r);
    }

    /// F16 source `i` with `op_sel`, `abs` and `neg` applied.
    fn src16f(&mut self, inst: &Inst, i: usize) -> Result<Value, LiftError> {
        let s = inst.src.get(i).ok_or(self.err("16-bit source"))?;
        let w = self.read16(s, true)?;
        let md = Self::vmods(inst);
        let mut v = self.half_f(w, md.op_sel >> i & 1 == 1);
        if md.abs >> i & 1 == 1 {
            v = self.op(IrOp::FAbs, &[v], Ty::F16);
        }
        if md.neg >> i & 1 == 1 {
            v = self.op(IrOp::FNeg, &[v], Ty::F16);
        }
        Ok(v)
    }

    /// 16-bit integer source `i` (low half; compares take no `op_sel`).
    fn src16i(&mut self, inst: &Inst, i: usize, signed: bool) -> Result<Value, LiftError> {
        let s = inst.src.get(i).ok_or(self.err("16-bit source"))?;
        let w = self.read16(s, false)?;
        Ok(self.half_i(w, false, signed))
    }

    /// Operands of a 16-bit `v_cmp*`: F16 values for `float`, else sign- or zero-extended halves.
    pub(super) fn cmp16(&mut self, inst: &Inst, float: bool, signed: bool) -> Result<(Value, Value), LiftError> {
        if !matches!(inst.mods, Modifiers::None | Modifiers::Vop(_)) {
            return Err(self.err("16-bit compare in an SDWA or DPP form"));
        }
        if float {
            self.need_f16()?;
            Ok((self.src16f(inst, 0)?, self.src16f(inst, 1)?))
        } else {
            Ok((self.src16i(inst, 0, signed)?, self.src16i(inst, 1, signed)?))
        }
    }

    /// `f16(x)` rounded toward zero: the round-to-nearest convert plus whether it must step one ulp toward zero
    /// (`|f32(r)| > |x|`; exact, no `FPRoundingMode` decoration). An overflow to infinity steps to the largest finite.
    fn rtz16(&mut self, x: Value) -> (Value, Value) {
        let r = self.op(IrOp::FConvert, &[x], Ty::F16);
        let back = self.op(IrOp::FConvert, &[r], Ty::F32);
        let (ab, ax) = (self.op(IrOp::FAbs, &[back], Ty::F32), self.op(IrOp::FAbs, &[x], Ty::F32));
        let step = self.op(IrOp::FCmp(FloatCmp::OGt), &[ab, ax], Ty::Bool);
        (r, step)
    }

    /// Scalar FP16 ALU and converts. `None` for every other mnemonic.
    pub(super) fn valu16(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        const OPS: [&str; 20] = [
            "v_cvt_f16_f32",
            "v_cvt_f32_f16",
            "v_cvt_f16_u16",
            "v_cvt_f16_i16",
            "v_cvt_u16_f16",
            "v_cvt_i16_f16",
            "v_cvt_pkrtz_f16_f32",
            "v_add_f16",
            "v_sub_f16",
            "v_subrev_f16",
            "v_mul_f16",
            "v_min_f16",
            "v_max_f16",
            "v_fmac_f16",
            "v_fma_f16",
            "v_floor_f16",
            "v_ceil_f16",
            "v_trunc_f16",
            "v_rndne_f16",
            "v_fract_f16",
        ];
        if !OPS.contains(&m) {
            return None;
        }
        Some((|| -> R {
            let md = Self::vmods(inst);
            if !matches!(inst.mods, Modifiers::None | Modifiers::Vop(_)) || md.omod != Omod::None {
                return Err(self.err(m));
            }
            self.need_f16()?;
            let n = self.dst_vgpr(inst, m)?;
            let hi = md.op_sel & 8 != 0;
            // A full-dword source or destination has no half to select.
            let no_sel = |lw: &Self, mask: u8| if md.op_sel & mask != 0 { Err(lw.err(m)) } else { Ok(()) };
            let r = match m {
                "v_cvt_f32_f16" => {
                    no_sel(self, 8)?;
                    let a = self.src16f(inst, 0)?;
                    let r = self.op(IrOp::FConvert, &[a], Ty::F32);
                    return self.fresult(inst, r);
                }
                "v_cvt_pkrtz_f16_f32" => {
                    no_sel(self, 0xF)?;
                    if md.clamp {
                        return Err(self.err(m));
                    }
                    let (a, b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                    let ((lo, sl), (hi, sh)) = (self.rtz16(a), self.rtz16(b));
                    let w = self.pack_f(lo, hi);
                    let (zero, one, hi_one) = (self.c32(0), self.c32(1), self.c32(0x1_0000));
                    let (dl, dh) = (self.sel(sl, one, zero), self.sel(sh, hi_one, zero));
                    let w = self.bin(IrOp::ISub, w, dl);
                    let w = self.bin(IrOp::ISub, w, dh);
                    self.write_v(n, w);
                    return Ok(());
                }
                "v_cvt_u16_f16" | "v_cvt_i16_f16" => {
                    if md.clamp {
                        return Err(self.err("integer clamp"));
                    }
                    let a = self.src16f(inst, 0)?;
                    let x = self.op(IrOp::FConvert, &[a], Ty::F32);
                    let (lo, top, op) = if m == "v_cvt_u16_f16" {
                        (0.0f32, 65535.0f32, IrOp::ConvFToU)
                    } else {
                        (-32768.0f32, 32767.0f32, IrOp::ConvFToS)
                    };
                    let (l, h) = (
                        self.op(IrOp::Const(u64::from(lo.to_bits())), &[], Ty::F32),
                        self.op(IrOp::Const(u64::from(top.to_bits())), &[], Ty::F32),
                    );
                    let c = self.bin(IrOp::FMax, x, l);
                    let c = self.bin(IrOp::FMin, c, h);
                    let v = self.op(op, &[c], Ty::U32);
                    let nan = self.op(IrOp::FCmp(FloatCmp::Unord), &[x, x], Ty::Bool);
                    let z = self.c32(0);
                    let v = self.sel(nan, z, v);
                    self.write_half(n, v, hi);
                    return Ok(());
                }
                "v_cvt_f16_f32" => {
                    no_sel(self, 1)?;
                    let a = self.fsrc(inst, 0)?;
                    match self.cfg.float.round16 {
                        0 => self.op(IrOp::FConvert, &[a], Ty::F16),
                        3 => {
                            let (r, step) = self.rtz16(a);
                            let w = self.pack_f(r, r);
                            let (zero, one) = (self.c32(0), self.c32(1));
                            let d = self.sel(step, one, zero);
                            let w = self.bin(IrOp::ISub, w, d);
                            self.half_f(w, false)
                        }
                        _ => return Err(self.err("v_cvt_f16_f32 rounding mode")),
                    }
                }
                "v_cvt_f16_u16" | "v_cvt_f16_i16" => {
                    let signed = m == "v_cvt_f16_i16";
                    let w = self.read16(inst.src.first().ok_or(self.err(m))?, false)?;
                    let x = self.half_i(w, md.op_sel & 1 == 1, signed);
                    self.op(if signed { IrOp::ConvSToF } else { IrOp::ConvUToF }, &[x], Ty::F16)
                }
                "v_fmac_f16" | "v_fma_f16" => {
                    let (a, b) = (self.src16f(inst, 0)?, self.src16f(inst, 1)?);
                    let c = if m == "v_fmac_f16" {
                        let old = self.vread(n);
                        self.half_f(old, hi)
                    } else {
                        self.src16f(inst, 2)?
                    };
                    self.op(IrOp::Fma, &[a, b, c], Ty::F16)
                }
                "v_floor_f16" | "v_ceil_f16" | "v_trunc_f16" | "v_rndne_f16" | "v_fract_f16" => {
                    let a = self.src16f(inst, 0)?;
                    let op = match m {
                        "v_floor_f16" => IrOp::Floor,
                        "v_ceil_f16" => IrOp::Ceil,
                        "v_trunc_f16" => IrOp::Trunc,
                        "v_rndne_f16" => IrOp::RoundEven,
                        _ => IrOp::Fract,
                    };
                    self.op(op, &[a], Ty::F16)
                }
                _ => {
                    let (mut a, mut b) = (self.src16f(inst, 0)?, self.src16f(inst, 1)?);
                    if m == "v_subrev_f16" {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let op = match m {
                        "v_add_f16" => IrOp::FAdd,
                        "v_sub_f16" | "v_subrev_f16" => IrOp::FSub,
                        "v_mul_f16" => IrOp::FMul,
                        "v_min_f16" => IrOp::FMin,
                        _ => IrOp::FMax,
                    };
                    self.op(op, &[a, b], Ty::F16)
                }
            };
            let r = if md.clamp { self.op(IrOp::Saturate, &[r], Ty::F16) } else { r };
            let zero = self.op(IrOp::Const(0), &[], Ty::F16);
            let bits = self.pack_f(r, zero);
            self.write_half(n, bits, hi);
            Ok(())
        })())
    }

    /// VOP3P `v_pk_*`: `lo = op(half(src_i, op_sel_i))`, `hi = op(half(src_i, op_sel_hi_i))`. `None` for `v_dot*` and
    /// `v_fma_mix*` (unsupported).
    pub fn vop3p(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        let body = m.strip_prefix("v_pk_")?;
        Some((|| -> R {
            let Modifiers::Vop3p(md) = inst.mods else {
                return Err(self.err(m));
            };
            let n = self.dst_vgpr(inst, m)?;
            let float = body.ends_with("_f16");
            if float {
                self.need_f16()?;
            } else if md.neg_lo | md.neg_hi != 0 || md.clamp {
                return Err(self.err("packed integer neg or clamp"));
            }
            let mut words = Vec::with_capacity(3);
            for s in inst.src.iter() {
                words.push(self.read16(s, float)?);
            }
            if words.len() < 2 {
                return Err(self.err(m));
            }
            let mut out = [None, None];
            for (h, (sel, neg)) in [(md.op_sel, md.neg_lo), (md.op_sel_hi, md.neg_hi)].into_iter().enumerate() {
                let pick = |i: usize| sel >> i & 1 == 1;
                let r = if float {
                    let mut s = Vec::with_capacity(3);
                    for (i, w) in words.iter().enumerate() {
                        let mut v = self.half_f(*w, pick(i));
                        if neg >> i & 1 == 1 {
                            v = self.op(IrOp::FNeg, &[v], Ty::F16);
                        }
                        s.push(v);
                    }
                    let r = match (body, s.get(2)) {
                        ("fma_f16", Some(c)) => self.op(IrOp::Fma, &[s[0], s[1], *c], Ty::F16),
                        ("add_f16", _) => self.op(IrOp::FAdd, &[s[0], s[1]], Ty::F16),
                        ("mul_f16", _) => self.op(IrOp::FMul, &[s[0], s[1]], Ty::F16),
                        ("min_f16", _) => self.op(IrOp::FMin, &[s[0], s[1]], Ty::F16),
                        ("max_f16", _) => self.op(IrOp::FMax, &[s[0], s[1]], Ty::F16),
                        _ => return Err(self.err(m)),
                    };
                    if md.clamp { self.op(IrOp::Saturate, &[r], Ty::F16) } else { r }
                } else {
                    let signed = body.ends_with("_i16");
                    let (a, b) = (self.half_i(words[0], pick(0), signed), self.half_i(words[1], pick(1), signed));
                    match body {
                        "mad_i16" | "mad_u16" => {
                            let w2 = *words.get(2).ok_or(self.err(m))?;
                            let c = self.half_i(w2, pick(2), signed);
                            let p = self.bin(IrOp::IMul, a, b);
                            self.bin(IrOp::IAdd, p, c)
                        }
                        "mul_lo_u16" => self.bin(IrOp::IMul, a, b),
                        "add_i16" | "add_u16" => self.bin(IrOp::IAdd, a, b),
                        "sub_i16" | "sub_u16" => self.bin(IrOp::ISub, a, b),
                        "max_i16" => self.bin(IrOp::SMax, a, b),
                        "min_i16" => self.bin(IrOp::SMin, a, b),
                        "max_u16" => self.bin(IrOp::UMax, a, b),
                        "min_u16" => self.bin(IrOp::UMin, a, b),
                        "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                            let k15 = self.c32(15);
                            let s = self.bin(IrOp::And, a, k15);
                            let op = match body {
                                "lshlrev_b16" => IrOp::Shl,
                                "lshrrev_b16" => IrOp::LShr,
                                _ => IrOp::AShr,
                            };
                            self.bin(op, b, s)
                        }
                        _ => return Err(self.err(m)),
                    }
                };
                out[h] = Some(r);
            }
            let (Some(lo), Some(hi)) = (out[0], out[1]) else {
                return Err(self.err(m));
            };
            let r = if float {
                self.pack_f(lo, hi)
            } else {
                let k16 = self.c32(16);
                self.op(IrOp::BitInsert, &[lo, hi, k16, k16], Ty::U32)
            };
            self.write_v(n, r);
            Ok(())
        })())
    }
}
