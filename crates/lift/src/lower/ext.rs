//! Lowerings the AMD driver's own gfx1030 code needs beyond the Stage 3B surface (spec 10 amendment 3C):
//! SDWA source/destination selects, DPP16 lane selects, `v_permlane*` `FI`/`BOUND_CTRL`, the GFX10 EXEC-writing scalar
//! ops (`s_andn1/orn1_saveexec`, `s_*_wrexec`), PC-relative constant tables (`s_getpc_b64` + `s_add/addc_u32` +
//! `global_load`/`s_load`), and a few VOP3 ALU ops. DPP and permlane source lanes are guest-level ALU on the lane id; the
//! fetch itself is [`IrOp::Bpermute`] / [`IrOp::Permlane`], lowered per wave strategy by [`crate::wave64`].

use super::{Lowerer, R};
use crate::config::LiftError;
use crate::ir::{Builtin, IntCmp, IrOp, Ty, Value};
use biscuit_isa::{DppModifiers, Encoding, Implicit, Inst, Modifiers, Reg, RegRange, SrcOperand};

/// Symbolic SGPR content after `s_getpc_b64`: the low dword is "code base + byte offset", the high dword its pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcSym {
    /// Low dword: code base plus this byte offset.
    Lo(i64),
    /// High dword of a code address.
    Hi,
}

impl Lowerer<'_> {
    pub(super) fn lane_id(&mut self) -> Value {
        self.op(IrOp::Builtin(Builtin::GuestLaneId), &[], Ty::U32)
    }

    /// Bit `lane` of the current EXEC as a lane Bool.
    fn exec_bit(&mut self, lane: Value) -> Value {
        let e = self.exec();
        let m = self.mask_int(e);
        let (sh, one) = if self.wide() {
            (self.op(IrOp::UConvert, &[lane], Ty::U64), self.c64(1))
        } else {
            (lane, self.c32(1))
        };
        let s = self.bin(IrOp::LShr, m, sh);
        let b = self.bin(IrOp::And, s, one);
        self.nonzero(b)
    }

    fn and_opt(&mut self, a: Option<Value>, b: Value) -> Value {
        match a {
            Some(a) => self.op(IrOp::LogicalAnd, &[a, b], Ty::Bool),
            None => b,
        }
    }

    /// DPP16 source lane of this lane, and whether it is inside the row (`None` = always).
    fn dpp_lane(&mut self, ctrl: u16) -> (Value, Option<Value>) {
        let l = self.lane_id();
        let (k15, n) = (self.c32(15), u32::from(ctrl & 0xF));
        let i = self.bin(IrOp::And, l, k15);
        let nk = self.c32(!15);
        let base = self.bin(IrOp::And, l, nk);
        let kn = self.c32(n);
        let in_row = |lw: &mut Self, j: Value| {
            let j = lw.bin(IrOp::And, j, k15);
            lw.bin(IrOp::Or, base, j)
        };
        match ctrl {
            0x000..=0x0FF => {
                let (k3, one, sel) = (self.c32(3), self.c32(1), self.c32(u32::from(ctrl)));
                let q = self.bin(IrOp::And, l, k3);
                let sh = self.bin(IrOp::Shl, q, one);
                let s = self.bin(IrOp::LShr, sel, sh);
                let s = self.bin(IrOp::And, s, k3);
                let nq = self.c32(!3);
                let b = self.bin(IrOp::And, l, nq);
                (self.bin(IrOp::Or, b, s), None)
            }
            0x101..=0x10F => {
                let j = self.bin(IrOp::IAdd, i, kn);
                let k16 = self.c32(16);
                let ok = self.cmp(IntCmp::ULt, j, k16);
                (in_row(self, j), Some(ok))
            }
            0x111..=0x11F | 0x121..=0x12F => {
                let j = self.bin(IrOp::ISub, i, kn);
                let ok = (ctrl < 0x120).then(|| self.cmp(IntCmp::UGe, i, kn));
                (in_row(self, j), ok)
            }
            0x140 => {
                let j = self.bin(IrOp::Xor, i, k15);
                (in_row(self, j), None)
            }
            0x141 => {
                let k7 = self.c32(7);
                (self.bin(IrOp::Xor, l, k7), None)
            }
            0x150..=0x15F => (self.bin(IrOp::Or, base, kn), None),
            _ => (self.bin(IrOp::Xor, l, kn), None),
        }
    }

    /// Per-instruction setup of the SDWA / DPP16 forms: refuses shapes whose disabled-lane writes are not VGPR
    /// writes, and sets the extra DPP write predicate (invalid source without `BOUND_CTRL`, row/bank masks).
    pub(super) fn ext_begin(&mut self, inst: &Inst) -> R {
        self.write_pred = None;
        let vgpr_dst = matches!(inst.dst.as_slice(), [RegRange { reg: Reg::Vgpr(_), .. }]);
        let masked = inst.implicit.contains(Implicit::WRITE_VCC) || inst.implicit.contains(Implicit::WRITE_EXEC);
        if matches!(inst.mods, Modifiers::Dpp(_) | Modifiers::Dpp8(_)) && (!vgpr_dst || masked) {
            return Err(self.err("DPP with a mask destination"));
        }
        if let Modifiers::Dpp8(d) = inst.mods {
            return self.dpp8_begin(d);
        }
        let Modifiers::Dpp(d) = inst.mods else { return Ok(()) };
        if self.cfg.stage.is_graphics() {
            return self.gfx_dpp16(d.ctrl, d.row_mask, d.bank_mask);
        }
        let mut p = None;
        if !d.bound_ctrl {
            let v = self.dpp_valid(d);
            p = Some(v);
        }
        let rows = if self.wide() { 0xF } else { 0x3 };
        if d.row_mask & rows != rows || d.bank_mask != 0xF {
            let l = self.lane_id();
            let (k4, k2, k3, one) = (self.c32(4), self.c32(2), self.c32(3), self.c32(1));
            let r = self.bin(IrOp::LShr, l, k4);
            let r = self.bin(IrOp::And, r, k3);
            let b = self.bin(IrOp::LShr, l, k2);
            let b = self.bin(IrOp::And, b, k3);
            let (rm, bm) = (self.c32(u32::from(d.row_mask)), self.c32(u32::from(d.bank_mask)));
            let rs = self.bin(IrOp::LShr, rm, r);
            let bs = self.bin(IrOp::LShr, bm, b);
            let ok = self.bin(IrOp::And, rs, bs);
            let ok = self.bin(IrOp::And, ok, one);
            let ok = self.nonzero(ok);
            p = Some(self.and_opt(p, ok));
        }
        self.write_pred = p;
        Ok(())
    }

    /// DPP source lane in range and (with `FI` clear) enabled in EXEC.
    fn dpp_valid(&mut self, d: DppModifiers) -> Value {
        let (src, ok) = self.dpp_lane(d.ctrl);
        if d.fetch_inactive {
            return ok.unwrap_or_else(|| self.op(IrOp::Const(1), &[], Ty::Bool));
        }
        let act = self.exec_bit(src);
        self.and_opt(ok, act)
    }

    /// Applies the SDWA source select or the DPP16 lane fetch to source `i` (raw dword `v`).
    pub(super) fn ext_src(&mut self, inst: &Inst, i: usize, v: Value) -> Value {
        match inst.mods {
            Modifiers::Sdwa(m) if i < 2 => {
                let sel = m.src_sel[i];
                if sel >= 6 {
                    return v;
                }
                let (off, w) = if sel < 4 { (8 * u32::from(sel), 8) } else { (16 * u32::from(sel - 4), 16) };
                let (o, w) = (self.c32(off), self.c32(w));
                let op = if m.sext >> i & 1 == 1 { IrOp::BitExtractS } else { IrOp::BitExtractU };
                self.op(op, &[v, o, w], Ty::U32)
            }
            Modifiers::Dpp(d) if i == 0 && self.cfg.stage.is_graphics() => self.quad_fetch(v, d.ctrl),
            Modifiers::Dpp8(d) if i == 0 => self.dpp8_src(d, v),
            Modifiers::Dpp(d) if i == 0 => {
                let (src, _) = self.dpp_lane(d.ctrl);
                let k4 = self.c32(4);
                let addr = self.bin(IrOp::IMul, src, k4);
                let f = self.op(IrOp::Bpermute, &[addr, v], Ty::U32);
                if !d.bound_ctrl {
                    return f;
                }
                let ok = self.dpp_valid(d);
                let z = self.c32(0);
                self.sel(ok, f, z)
            }
            _ => v,
        }
    }

    /// SDWA destination select (`dst_unused`: zero-pad, sign-extend, preserve) of a VGPR result.
    pub(super) fn ext_dst(&mut self, inst: &Inst, n: u8, v: Value) -> Value {
        let Modifiers::Sdwa(m) = inst.mods else { return v };
        if m.dst_sel >= 6 || inst.encoding != Encoding::Sdwa {
            return v;
        }
        let (off, w) = if m.dst_sel < 4 { (8 * u32::from(m.dst_sel), 8) } else { (16 * u32::from(m.dst_sel - 4), 16) };
        let v = self.u(v);
        let (o, wk, z) = (self.c32(off), self.c32(w), self.c32(0));
        match m.dst_unused {
            0 => self.op(IrOp::BitInsert, &[z, v, o, wk], Ty::U32),
            1 => {
                let f = self.op(IrOp::BitExtractS, &[v, z, wk], Ty::U32);
                self.bin(IrOp::Shl, f, o)
            }
            _ => {
                let old = self.vread(n);
                self.op(IrOp::BitInsert, &[old, v, o, wk], Ty::U32)
            }
        }
    }

    /// `v_permlane16/x16_b32` with `op_sel` = `[FI, BOUND_CTRL]`: a lane whose source lane is disabled (and `FI`
    /// clear) gets 0 with `BOUND_CTRL`, else keeps its old value.
    pub(super) fn permlane(&mut self, inst: &Inst, x16: bool, op_sel: u8) -> R {
        let (a, s1, s2) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?, self.isrc(inst, 2)?);
        let mut r = self.op(IrOp::Permlane { x16 }, &[a, s1, s2], Ty::U32);
        if op_sel & 1 == 0 {
            let l = self.lane_id();
            let (k15, k7, k8, k2, k31) = (self.c32(15), self.c32(7), self.c32(8), self.c32(2), self.c32(!31));
            let i = self.bin(IrOp::And, l, k15);
            let lo = self.cmp(IntCmp::ULt, i, k8);
            let word = self.sel(lo, s1, s2);
            let i7 = self.bin(IrOp::And, i, k7);
            let sh = self.bin(IrOp::Shl, i7, k2);
            let nib = self.bin(IrOp::LShr, word, sh);
            let nib = self.bin(IrOp::And, nib, k15);
            let half = self.bin(IrOp::And, l, k31);
            let k16 = self.c32(16);
            let row = self.bin(IrOp::And, l, k16);
            let row = if x16 { self.bin(IrOp::Xor, row, k16) } else { row };
            let base = self.bin(IrOp::Or, half, row);
            let src = self.bin(IrOp::Or, base, nib);
            let act = self.exec_bit(src);
            let other = if op_sel & 2 != 0 {
                self.c32(0)
            } else {
                let n = match inst.dst.first() {
                    Some(RegRange { reg: Reg::Vgpr(n), .. }) => *n,
                    _ => return Err(self.err("v_permlane")),
                };
                self.vread(n)
            };
            r = self.sel(act, r, other);
        }
        self.write_vdst(inst, r)
    }

    /// `s_andn1/orn1_saveexec` and `s_andn1/andn2_wrexec`: EXEC = f(S0, EXEC), D = old (saveexec) or new (wrexec)
    /// EXEC, SCC = new EXEC != 0.
    pub(super) fn exec_op(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        let b64 = m.ends_with("_b64");
        let wr = m.contains("_wrexec");
        let kind = m.strip_prefix("s_")?.split('_').next()?;
        if !(m.contains("n1_saveexec") || wr) {
            return None;
        }
        Some((|| -> R {
            if b64 != self.wide() {
                return Err(LiftError::MixedWaveWidth { offset: self.offset });
            }
            let d = *inst.dst.first().ok_or(self.err(m))?;
            let s0 = inst.src.first().ok_or(self.err(m))?;
            let src = if b64 { self.read64(s0)? } else { self.read32(s0)? };
            let e = self.exec();
            let old = self.mask_int(e);
            let nold = self.op(IrOp::Not, &[old], self.func.ty(old));
            let nsrc = self.op(IrOp::Not, &[src], self.func.ty(src));
            let new = match kind {
                "andn1" => self.bin(IrOp::And, nsrc, old),
                "orn1" => self.bin(IrOp::Or, nsrc, old),
                "andn2" => self.bin(IrOp::And, src, nold),
                _ => return Err(self.err(m)),
            };
            let saved = if wr { new } else { old };
            if b64 { self.write_s64(&d, saved)? } else { self.write_s32(&d, saved)? };
            let var = self.regs.exec(self.func, self.mask);
            let nm = self.as_mask(new);
            self.store(var, nm);
            let nz = self.nonzero(new);
            self.set_scc(nz);
            Ok(())
        })())
    }

    fn sym(&self, s: &SrcOperand) -> Option<PcSym> {
        match s {
            SrcOperand::Reg(RegRange { reg: Reg::Sgpr(n), .. }) => self.pc_sym.get(n).copied(),
            _ => None,
        }
    }

    fn imm(s: Option<&SrcOperand>) -> Option<i64> {
        match s? {
            SrcOperand::InlineInt(i) => Some(i64::from(*i)),
            SrcOperand::Literal32(x) => Some(i64::from(*x as i32)),
            _ => None,
        }
    }

    /// `s_getpc_b64` and the scalar arithmetic that offsets it. The result never becomes an IR value: it is only
    /// legal as the base of a code-constant load ([`Self::code_base`]); any other read is refused by `read_reg`.
    pub(super) fn pc_idiom(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        let d = match inst.dst.first() {
            Some(RegRange { reg: Reg::Sgpr(n), .. }) => *n,
            _ => return None,
        };
        let (s0, s1) = (inst.src.first(), inst.src.get(1));
        let sym = match m {
            "s_getpc_b64" => {
                self.pc_sym.insert(d, PcSym::Lo(i64::from(inst.offset + 4 * u32::from(inst.dwords))));
                self.code_hi(d.wrapping_add(1));
                return Some(Ok(()));
            }
            "s_mov_b32" => self.sym(s0?)?,
            "s_add_u32" | "s_sub_u32" => match (self.sym(s0?)?, Self::imm(s1)) {
                (PcSym::Lo(k), Some(c)) => PcSym::Lo(if m == "s_add_u32" { k + c } else { k - c }),
                _ => return Some(Err(self.err("s_getpc_b64 arithmetic"))),
            },
            "s_addc_u32" | "s_subb_u32" => match (self.sym(s0?)?, Self::imm(s1)) {
                (PcSym::Hi, Some(0)) => PcSym::Hi,
                _ => return Some(Err(self.err("s_getpc_b64 arithmetic"))),
            },
            _ => return None,
        };
        if m != "s_mov_b32" {
            let u = self.op(IrOp::Undef, &[], Ty::Bool);
            self.set_scc(u);
        }
        match sym {
            PcSym::Hi => self.code_hi(d),
            lo => {
                self.pc_sym.insert(d, lo);
            }
        }
        Some(Ok(()))
    }

    /// SGPR `n` holds the high dword of the code address: tracked symbolically for code-constant loads, and stored as
    /// [`Builtin::CodeHi`] so a later read (another block, or the high half of a PAL 32-bit table pointer, see
    /// [`crate::passes::fold_pairs`]) sees it; any other use is refused at emission.
    fn code_hi(&mut self, n: u8) {
        self.pc_sym.insert(n, PcSym::Hi);
        let v = self.op(IrOp::Builtin(Builtin::CodeHi), &[], Ty::U32);
        let var = self.regs.sgpr(self.func, n);
        self.store(var, v);
    }

    /// Code byte offset addressed by an SGPR pair holding a symbolic PC (`None` if it is not one).
    pub(super) fn code_base(&self, s: &SrcOperand) -> Option<i64> {
        match s {
            SrcOperand::Reg(RegRange { reg: Reg::Sgpr(n), .. }) => {
                match (self.pc_sym.get(n), self.pc_sym.get(&n.wrapping_add(1))) {
                    (Some(PcSym::Lo(k)), Some(PcSym::Hi)) => Some(*k),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// One dword of the program image at `byte` (a U32 value); reads past the image return 0.
    pub(super) fn code_load(&mut self, byte: Value) -> Value {
        self.op(IrOp::CodeLoad, &[byte], Ty::U32)
    }

    /// `v_lshlrev_b64` / `v_lshrrev_b64` / `v_ashrrev_i64`: `D[1:0] = S1[1:0] op S0[5:0]`.
    pub(super) fn valu_shift64(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        let op = match m {
            "v_lshlrev_b64" => IrOp::Shl,
            "v_lshrrev_b64" => IrOp::LShr,
            "v_ashrrev_i64" => IrOp::AShr,
            _ => return None,
        };
        Some((|| -> R {
            let n = match inst.dst.first() {
                Some(RegRange { reg: Reg::Vgpr(n), .. }) if !Self::vmods(inst).clamp => *n,
                _ => return Err(self.err(m)),
            };
            let s = self.isrc(inst, 0)?;
            let v = self.read64(inst.src.get(1).ok_or(self.err(m))?)?;
            let k63 = self.c32(63);
            let s = self.bin(IrOp::And, s, k63);
            let s = self.op(IrOp::UConvert, &[s], Ty::U64);
            let r = self.bin(op, v, s);
            let (lo, hi) = (self.op(IrOp::U64Lo, &[r], Ty::U32), self.op(IrOp::U64Hi, &[r], Ty::U32));
            self.write_v(n, lo);
            self.write_v(n.wrapping_add(1), hi);
            Ok(())
        })())
    }

    /// VOP3 integer ops the AMD compiler emits beyond the 3B table: `v_med3_i32/u32`, `v_xor3_b32`, `v_lshl_or_b32`,
    /// `v_bcnt_u32_b32`, and the carry-in adds `v_add/sub/subrev_co_ci_u32`.
    pub(super) fn valu_more(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        const OPS: [&str; 8] = [
            "v_med3_i32",
            "v_med3_u32",
            "v_xor3_b32",
            "v_lshl_or_b32",
            "v_bcnt_u32_b32",
            "v_add_co_ci_u32",
            "v_sub_co_ci_u32",
            "v_subrev_co_ci_u32",
        ];
        if !OPS.contains(&m) {
            return None;
        }
        if Self::vmods(inst).clamp {
            return Some(Err(self.err("integer clamp")));
        }
        Some((|| -> R {
            match m {
                "v_med3_i32" | "v_med3_u32" | "v_xor3_b32" | "v_lshl_or_b32" | "v_bcnt_u32_b32" => {
                    let a = self.isrc(inst, 0)?;
                    let b = self.isrc(inst, 1)?;
                    let r = match m {
                        "v_bcnt_u32_b32" => {
                            let c = self.op(IrOp::BitCount, &[a], Ty::U32);
                            self.bin(IrOp::IAdd, c, b)
                        }
                        "v_lshl_or_b32" => {
                            let c = self.isrc(inst, 2)?;
                            let k31 = self.c32(31);
                            let s = self.bin(IrOp::And, b, k31);
                            let x = self.bin(IrOp::Shl, a, s);
                            self.bin(IrOp::Or, x, c)
                        }
                        "v_xor3_b32" => {
                            let c = self.isrc(inst, 2)?;
                            let x = self.bin(IrOp::Xor, a, b);
                            self.bin(IrOp::Xor, x, c)
                        }
                        _ => {
                            let c = self.isrc(inst, 2)?;
                            let (mn, mx) =
                                if m == "v_med3_i32" { (IrOp::SMin, IrOp::SMax) } else { (IrOp::UMin, IrOp::UMax) };
                            let lo = self.bin(mn.clone(), a, b);
                            let hi = self.bin(mx.clone(), a, b);
                            let t = self.bin(mn, hi, c);
                            self.bin(mx, lo, t)
                        }
                    };
                    self.write_vdst(inst, r)
                }
                _ => {
                    let (mut a, mut b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                    if m == "v_subrev_co_ci_u32" {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let cin = if inst.encoding == Encoding::Vop3 {
                        let s = inst.src.get(2).ok_or(self.err(m))?;
                        let i = if self.wide() { self.read64(s)? } else { self.read32(s)? };
                        self.as_mask(i)
                    } else {
                        let v = self.regs.vcc(self.func, self.mask);
                        self.load(v)
                    };
                    let c = self.op(IrOp::LaneActive, &[cin], Ty::Bool);
                    let (one, zero) = (self.c64(1), self.c64(0));
                    let c6 = self.sel(c, one, zero);
                    let (a6, b6) = (self.op(IrOp::UConvert, &[a], Ty::U64), self.op(IrOp::UConvert, &[b], Ty::U64));
                    let op = if m == "v_add_co_ci_u32" { IrOp::IAdd } else { IrOp::ISub };
                    let t = self.bin(op.clone(), a6, b6);
                    let w = self.bin(op, t, c6);
                    let r = self.op(IrOp::U64Lo, &[w], Ty::U32);
                    let h = self.op(IrOp::U64Hi, &[w], Ty::U32);
                    let co = self.nonzero(h);
                    self.write_vdst(inst, r)?;
                    let act = self.active();
                    let p = self.op(IrOp::LogicalAnd, &[co, act], Ty::Bool);
                    let mk = self.op(IrOp::Ballot, &[p], self.mask);
                    match inst.dst.get(1) {
                        Some(d) => {
                            let d = *d;
                            self.write_mask(&d, mk)
                        }
                        None => {
                            let v = self.regs.vcc(self.func, self.mask);
                            self.store(v, mk);
                            Ok(())
                        }
                    }
                }
            }
        })())
    }
}
