//! RDNA2 fp32 division macro ops `v_div_scale_f32`, `v_div_fmas_f32` and `v_div_fixup_f32` [A: RDNA2 ISA guide
//! §12.12 pseudocode], evaluated on IEEE bit patterns so the classification itself never depends on the host's
//! denormal mode (spec 10 amendment 3C). `v_div_fmas_f32` scales by 2^64 / 2^-64 picked from the quotient's exponent:
//! the guide's `2**32` cannot undo `v_div_scale_f32`'s 2^64 pre-scale; the pairing is measured by `oracle diff`.

use super::{Lowerer, R};
use crate::ir::{IntCmp, IrOp, Ty, Value};
use biscuit_isa::{Encoding, Inst, Omod};

const SIGN: u32 = 0x8000_0000;
const MAG: u32 = 0x7FFF_FFFF;
const INF: u32 = 0x7F80_0000;
const QNAN_BIT: u32 = 0x0040_0000;

impl Lowerer<'_> {
    /// Source `i` as raw bits, `abs`/`neg` applied as bit operations.
    fn bsrc(&mut self, inst: &Inst, i: usize) -> Result<Value, crate::config::LiftError> {
        let v = self.isrc(inst, i)?;
        let md = Self::vmods(inst);
        let mut v = self.u(v);
        if md.abs >> i & 1 == 1 {
            let k = self.c32(MAG);
            v = self.bin(IrOp::And, v, k);
        }
        if md.neg >> i & 1 == 1 {
            let k = self.c32(SIGN);
            v = self.bin(IrOp::Xor, v, k);
        }
        Ok(v)
    }

    fn mag(&mut self, x: Value) -> Value {
        let k = self.c32(MAG);
        self.bin(IrOp::And, x, k)
    }

    /// Biased exponent field.
    fn expo(&mut self, x: Value) -> Value {
        let (k23, kff) = (self.c32(23), self.c32(0xFF));
        let e = self.bin(IrOp::LShr, x, k23);
        self.bin(IrOp::And, e, kff)
    }

    fn mag_is(&mut self, x: Value, c: IntCmp, k: u32) -> Value {
        let m = self.mag(x);
        let k = self.c32(k);
        self.cmp(c, m, k)
    }

    fn and2(&mut self, a: Value, b: Value) -> Value {
        self.op(IrOp::LogicalAnd, &[a, b], Ty::Bool)
    }

    /// `x * 2^e` (exact unless the result leaves the normal range).
    fn scale(&mut self, x: Value, e: i32) -> Value {
        let k = self.op(IrOp::Const(u64::from(((127 + e) as u32) << 23)), &[], Ty::F32);
        let f = self.f(x);
        let r = self.bin(IrOp::FMul, f, k);
        self.u(r)
    }

    /// Exponent (biased, as if normalised: denormals go to 0 and below) and the 24-bit significand of a finite
    /// non-zero value.
    fn norm(&mut self, x: Value) -> (Value, Value) {
        let (e, z, k7f, k22, one) = (self.expo(x), self.c32(0), self.c32(0x7F_FFFF), self.c32(22), self.c32(1));
        let mant = self.bin(IrOp::And, x, k7f);
        let msb = self.op(IrOp::FindMsbU, &[mant], Ty::U32);
        let sh = self.bin(IrOp::ISub, k22, msb);
        let sh1 = self.bin(IrOp::IAdd, sh, one);
        let dm = self.bin(IrOp::Shl, mant, sh1);
        let de = self.bin(IrOp::ISub, z, sh);
        let den = self.cmp(IntCmp::Eq, e, z);
        let k800 = self.c32(0x80_0000);
        let nm = self.bin(IrOp::Or, mant, k800);
        (self.sel(den, de, e), self.sel(den, dm, nm))
    }

    /// `|S2 / S1|` is a non-zero denormal (operands finite and non-zero).
    fn quot_denorm(&mut self, s1: Value, s2: Value) -> Value {
        let ((e1, m1), (e2, m2)) = (self.norm(s1), self.norm(s2));
        let d = self.bin(IrOp::ISub, e2, e1);
        let lo = self.c32((-126i32) as u32);
        let below = self.cmp(IntCmp::SLt, d, lo);
        let at = self.cmp(IntCmp::Eq, d, lo);
        let smaller = self.cmp(IntCmp::ULt, m2, m1);
        let at = self.and2(at, smaller);
        self.op(IrOp::LogicalOr, &[below, at], Ty::Bool)
    }

    /// `v_div_scale_f32`, `v_div_fmas_f32`, `v_div_fixup_f32`.
    pub(super) fn fdiv(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        if !matches!(m, "v_div_scale_f32" | "v_div_fmas_f32" | "v_div_fixup_f32") {
            return None;
        }
        Some((|| -> R {
            let md = Self::vmods(inst);
            if md.clamp || md.omod != Omod::None || inst.encoding != Encoding::Vop3 {
                return Err(self.err(m));
            }
            let (s0, s1, s2) = (self.bsrc(inst, 0)?, self.bsrc(inst, 1)?, self.bsrc(inst, 2)?);
            match m {
                "v_div_scale_f32" => self.div_scale(inst, s0, s1, s2),
                "v_div_fmas_f32" => {
                    let (a, b, c) = (self.f(s0), self.f(s1), self.f(s2));
                    let r = self.op(IrOp::Fma, &[a, b, c], Ty::F32);
                    let r = self.u(r);
                    let (up, down) = (self.scale(r, 64), self.scale(r, -64));
                    let e = self.expo(s2);
                    let k127 = self.c32(127);
                    let big = self.cmp(IntCmp::UGt, e, k127);
                    let scaled = self.sel(big, up, down);
                    let vcc = self.regs.vcc(self.func, self.mask);
                    let vcc = self.load(vcc);
                    let bit = self.op(IrOp::LaneActive, &[vcc], Ty::Bool);
                    let r = self.sel(bit, scaled, r);
                    self.write_vdst(inst, r)
                }
                _ => self.div_fixup(inst, s0, s1, s2),
            }
        })())
    }

    fn div_scale(&mut self, inst: &Inst, s0: Value, s1: Value, s2: Value) -> R {
        let (e1, e2) = (self.expo(s1), self.expo(s2));
        let (z1, z2) = (self.mag_is(s1, IntCmp::Eq, 0), self.mag_is(s2, IntCmp::Eq, 0));
        let zero = self.op(IrOp::LogicalOr, &[z1, z2], Ty::Bool);
        let diff = self.bin(IrOp::ISub, e2, e1);
        let k96 = self.c32(96);
        let big = self.cmp(IntCmp::SGe, diff, k96);
        let (k0, k255) = (self.c32(0), self.c32(255));
        let e1z = self.cmp(IntCmp::Eq, e1, k0);
        let nz1 = self.op(IrOp::LogicalNot, &[z1], Ty::Bool);
        let den1 = self.and2(e1z, nz1);
        let r_lo = self.mag_is(s1, IntCmp::UGt, 0x7E80_0000);
        let r_hi = self.mag_is(s1, IntCmp::ULt, INF);
        let rcp_den = self.and2(r_lo, r_hi);
        let (f1, f2) = (self.cmp(IntCmp::ULt, e1, k255), self.cmp(IntCmp::ULt, e2, k255));
        let fin = self.and2(f1, f2);
        let qd = self.quot_denorm(s1, s2);
        let q_den = self.and2(fin, qd);
        let k23 = self.c32(23);
        let tiny = self.cmp(IntCmp::ULe, e2, k23);
        let (up, down) = (self.scale(s0, 64), self.scale(s0, -64));
        let is_den = self.cmp(IntCmp::Eq, s0, s1);
        let is_num = self.cmp(IntCmp::Eq, s0, s2);
        let den_up = self.sel(is_den, up, s0);
        let num_up = self.sel(is_num, up, s0);
        let rd = self.and2(rcp_den, q_den);
        let nan = self.c32(0x7FC0_0000);
        let (t, f) = (self.op(IrOp::Const(1), &[], Ty::Bool), self.op(IrOp::Const(0), &[], Ty::Bool));
        // Lowest priority first; each later select overrides.
        let mut d = s0;
        let mut vcc = f;
        for (c, dv, vv) in [
            (tiny, up, f),
            (q_den, num_up, t),
            (rcp_den, down, f),
            (rd, den_up, t),
            (den1, up, f),
            (big, den_up, t),
            (zero, nan, f),
        ] {
            d = self.sel(c, dv, d);
            vcc = self.sel(c, vv, vcc);
        }
        self.write_vdst(inst, d)?;
        let act = self.active();
        let p = self.and2(vcc, act);
        let mk = self.op(IrOp::Ballot, &[p], self.mask);
        match inst.dst.get(1) {
            Some(d) => {
                let d = *d;
                self.write_mask(&d, mk)
            }
            None => Err(self.err("v_div_scale_f32")),
        }
    }

    fn div_fixup(&mut self, inst: &Inst, s0: Value, s1: Value, s2: Value) -> R {
        let ksign = self.c32(SIGN);
        let x = self.bin(IrOp::Xor, s1, s2);
        let sign = self.bin(IrOp::And, x, ksign);
        let (kinf, kq, kdn) = (self.c32(INF), self.c32(QNAN_BIT), self.c32(0xFFC0_0000));
        let inf_out = self.bin(IrOp::Or, sign, kinf);
        let m0 = self.mag(s0);
        let quot = self.bin(IrOp::Or, sign, m0);
        let (e1, e2) = (self.expo(s1), self.expo(s2));
        let k255 = self.c32(255);
        let ovf = self.cmp(IntCmp::Eq, e1, k255);
        let diff = self.bin(IrOp::ISub, e2, e1);
        let km150 = self.c32((-150i32) as u32);
        let unf = self.cmp(IntCmp::SLt, diff, km150);
        let (z1, z2) = (self.mag_is(s1, IntCmp::Eq, 0), self.mag_is(s2, IntCmp::Eq, 0));
        let (i1, i2) = (self.mag_is(s1, IntCmp::Eq, INF), self.mag_is(s2, IntCmp::Eq, INF));
        let (n1, n2) = (self.mag_is(s1, IntCmp::UGt, INF), self.mag_is(s2, IntCmp::UGt, INF));
        let to_zero = self.op(IrOp::LogicalOr, &[i1, z2], Ty::Bool);
        let to_inf = self.op(IrOp::LogicalOr, &[z1, i2], Ty::Bool);
        let zz = self.and2(z1, z2);
        let ii = self.and2(i1, i2);
        let q1 = self.bin(IrOp::Or, s1, kq);
        let q2 = self.bin(IrOp::Or, s2, kq);
        let mut d = quot;
        for (c, v) in
            [(ovf, inf_out), (unf, sign), (to_zero, sign), (to_inf, inf_out), (ii, kdn), (zz, kdn), (n1, q1), (n2, q2)]
        {
            d = self.sel(c, v, d);
        }
        self.write_vdst(inst, d)
    }
}
