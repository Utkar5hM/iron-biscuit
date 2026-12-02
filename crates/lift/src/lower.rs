//! Per-instruction lowering to register-form IR, keyed by llvm-mc mnemonic (spec 10 §1 scope).
//!
//! Every family method returns `None` for a mnemonic it does not lower (the caller reports
//! [`LiftError::UnsupportedOp`]) and `Some(Err(..))` for a recognised but refused form (spec 02 fail-closed list).

use crate::config::{LiftConfig, LiftError, Stage};
use crate::frontend::Regs;
use crate::ir::{BlockId, FloatCmp, Function, Inst as IrInst, IntCmp, IrOp, Terminator, Ty, Value};
use biscuit_isa::{
    BranchCond, Encoding, Implicit, Inst, MaskWidth, Modifiers, Omod, Reg, RegRange, SpecialReg, SrcOperand,
};
use std::collections::BTreeMap;

mod ext;
mod fdiv;
mod fp16;
mod gfx;
mod image;
mod mem;

type R = Result<(), LiftError>;

/// Lowering state for one function.
pub struct Lowerer<'a> {
    func: &'a mut Function,
    regs: &'a mut Regs,
    cfg: &'a LiftConfig,
    mask: Ty,
    block: BlockId,
    offset: u32,
    lds_pending: bool,
    /// SGPRs holding a symbolic `s_getpc_b64` value (block-local).
    pc_sym: BTreeMap<u8, ext::PcSym>,
    /// Extra VGPR-write predicate of the current DPP instruction.
    write_pred: Option<Value>,
}

impl<'a> Lowerer<'a> {
    /// New lowerer.
    pub fn new(func: &'a mut Function, regs: &'a mut Regs, cfg: &'a LiftConfig, mask: Ty) -> Self {
        Self { func, regs, cfg, mask, block: Function::ENTRY, offset: 0, lds_pending: false, pc_sym: BTreeMap::new(), write_pred: None }
    }

    /// Starts emitting into `b`.
    pub fn begin(&mut self, b: BlockId) {
        self.block = b;
        self.lds_pending = false;
        self.pc_sym.clear();
    }

    /// Sets the terminator of the current block.
    pub fn end(&mut self, t: Terminator) {
        self.func.block_mut(self.block).term = t;
    }

    /// Starts the instruction at guest byte `offset` (stamped on new IR instructions). The DPP write predicate
    /// belongs to one instruction: it is cleared here so no later VGPR write (a load, a 16-bit op) inherits it.
    pub fn set_offset(&mut self, offset: u32) {
        self.offset = offset;
        self.write_pred = None;
    }

    fn op(&mut self, op: IrOp, args: &[Value], ty: Ty) -> Value {
        let r = self.func.new_value(ty);
        let offset = self.offset;
        self.func.block_mut(self.block).insts.push(IrInst { result: Some(r), op, args: args.to_vec(), offset });
        r
    }

    fn void(&mut self, op: IrOp, args: &[Value]) {
        let offset = self.offset;
        self.func.block_mut(self.block).insts.push(IrInst { result: None, op, args: args.to_vec(), offset });
    }

    fn c32(&mut self, v: u32) -> Value {
        self.op(IrOp::Const(u64::from(v)), &[], Ty::U32)
    }

    fn c64(&mut self, v: u64) -> Value {
        self.op(IrOp::Const(v), &[], Ty::U64)
    }

    fn bin(&mut self, op: IrOp, a: Value, b: Value) -> Value {
        let ty = self.func.ty(a);
        self.op(op, &[a, b], ty)
    }

    fn cmp(&mut self, c: IntCmp, a: Value, b: Value) -> Value {
        self.op(IrOp::ICmp(c), &[a, b], Ty::Bool)
    }

    fn sel(&mut self, c: Value, t: Value, f: Value) -> Value {
        let ty = self.func.ty(t);
        self.op(IrOp::Select, &[c, t, f], ty)
    }

    fn load(&mut self, v: crate::ir::Var) -> Value {
        let ty = self.func.vars[v.index()].ty;
        self.op(IrOp::LoadVar(v), &[], ty)
    }

    fn store(&mut self, v: crate::ir::Var, x: Value) {
        self.void(IrOp::StoreVar(v), &[x]);
    }

    fn f(&mut self, v: Value) -> Value {
        if self.func.ty(v) == Ty::F32 { v } else { self.op(IrOp::Bitcast, &[v], Ty::F32) }
    }

    fn u(&mut self, v: Value) -> Value {
        match self.func.ty(v) {
            Ty::U32 => v,
            Ty::Bool => {
                let (one, zero) = (self.c32(1), self.c32(0));
                self.sel(v, one, zero)
            }
            _ => self.op(IrOp::Bitcast, &[v], Ty::U32),
        }
    }

    fn wide(&self) -> bool {
        self.cfg.wave == MaskWidth::Wave64
    }

    fn exec(&mut self) -> Value {
        let v = self.regs.exec(self.func, self.mask);
        self.load(v)
    }

    fn active(&mut self) -> Value {
        let e = self.exec();
        self.op(IrOp::LaneActive, &[e], Ty::Bool)
    }

    fn set_scc(&mut self, b: Value) {
        let v = self.regs.scc(self.func);
        self.store(v, b);
    }

    fn scc(&mut self) -> Value {
        let v = self.regs.scc(self.func);
        self.load(v)
    }

    fn nonzero(&mut self, v: Value) -> Value {
        let z = self.op(IrOp::Const(0), &[], self.func.ty(v));
        self.cmp(IntCmp::Ne, v, z)
    }

    fn err(&self, op: &'static str) -> LiftError {
        LiftError::UnsupportedOp { offset: self.offset, op }
    }

    /// Mask register as a `U64` (Wave64) or `U32` (Wave32) integer.
    fn mask_int(&mut self, v: Value) -> Value {
        let ty = if self.wide() { Ty::U64 } else { Ty::U32 };
        self.op(IrOp::Bitcast, &[v], ty)
    }

    fn as_mask(&mut self, v: Value) -> Value {
        let m = self.mask;
        self.op(IrOp::Bitcast, &[v], m)
    }

    /// Reads a 32-bit source.
    fn read32(&mut self, s: &SrcOperand) -> Result<Value, LiftError> {
        Ok(match *s {
            SrcOperand::InlineInt(i) => self.c32(i32::from(i) as u32),
            SrcOperand::InlineFloat(f) => self.c32(f.f32_bits()),
            SrcOperand::Literal32(x) => self.c32(x),
            SrcOperand::Reg(r) => self.read_reg(r.reg)?,
        })
    }

    fn read_reg(&mut self, r: Reg) -> Result<Value, LiftError> {
        Ok(match r {
            Reg::Sgpr(n) => {
                // A code-address low dword is only a code-constant base; the high dword reads as `CodeHi`.
                if matches!(self.pc_sym.get(&n), Some(ext::PcSym::Lo(_))) {
                    return Err(self.err("s_getpc_b64 value used outside a code-constant load"));
                }
                let v = self.regs.sgpr(self.func, n);
                self.load(v)
            }
            Reg::Vgpr(n) => {
                let v = self.regs.vgpr(self.func, n);
                self.load(v)
            }
            Reg::Special(sp) => match sp {
                SpecialReg::M0 => {
                    let v = self.regs.m0(self.func);
                    self.load(v)
                }
                SpecialReg::Null => self.c32(0),
                SpecialReg::Scc => {
                    let s = self.scc();
                    self.u(s)
                }
                SpecialReg::VccLo | SpecialReg::ExecLo | SpecialReg::VccHi | SpecialReg::ExecHi => {
                    let exec = matches!(sp, SpecialReg::ExecLo | SpecialReg::ExecHi);
                    let hi = matches!(sp, SpecialReg::VccHi | SpecialReg::ExecHi);
                    if !self.wide() && hi {
                        let v = self.regs.hi_storage(self.func, exec);
                        return Ok(self.load(v));
                    }
                    let var =
                        if exec { self.regs.exec(self.func, self.mask) } else { self.regs.vcc(self.func, self.mask) };
                    let m = self.load(var);
                    let i = self.mask_int(m);
                    match (self.wide(), hi) {
                        (false, _) => i,
                        (true, false) => self.op(IrOp::U64Lo, &[i], Ty::U32),
                        (true, true) => self.op(IrOp::U64Hi, &[i], Ty::U32),
                    }
                }
                SpecialReg::Vccz | SpecialReg::Execz => {
                    let var = if sp == SpecialReg::Execz {
                        self.regs.exec(self.func, self.mask)
                    } else {
                        self.regs.vcc(self.func, self.mask)
                    };
                    let m = self.load(var);
                    let i = self.mask_int(m);
                    let nz = self.nonzero(i);
                    let z = self.op(IrOp::LogicalNot, &[nz], Ty::Bool);
                    self.u(z)
                }
                SpecialReg::Vcc | SpecialReg::Exec => {
                    return Err(LiftError::MixedWaveWidth { offset: self.offset });
                }
            },
        })
    }

    /// Reads a 64-bit source.
    fn read64(&mut self, s: &SrcOperand) -> Result<Value, LiftError> {
        Ok(match *s {
            SrcOperand::InlineInt(i) => self.c64(i64::from(i) as u64),
            SrcOperand::InlineFloat(f) => self.c64(f.f64_bits()),
            SrcOperand::Literal32(x) => self.c64(u64::from(x)),
            SrcOperand::Reg(RegRange { reg: Reg::Special(sp @ (SpecialReg::Vcc | SpecialReg::Exec)), .. }) => {
                if !self.wide() {
                    return Err(LiftError::MixedWaveWidth { offset: self.offset });
                }
                let var = if sp == SpecialReg::Exec {
                    self.regs.exec(self.func, self.mask)
                } else {
                    self.regs.vcc(self.func, self.mask)
                };
                let m = self.load(var);
                self.mask_int(m)
            }
            SrcOperand::Reg(RegRange { reg: Reg::Special(SpecialReg::Null), .. }) => self.c64(0),
            SrcOperand::Reg(RegRange { reg: Reg::Sgpr(n), .. }) => {
                let (a, b) = (self.read_reg(Reg::Sgpr(n))?, self.read_reg(Reg::Sgpr(n.wrapping_add(1)))?);
                self.op(IrOp::MakeU64, &[a, b], Ty::U64)
            }
            SrcOperand::Reg(RegRange { reg: Reg::Vgpr(n), .. }) => {
                let (a, b) = (self.read_reg(Reg::Vgpr(n))?, self.read_reg(Reg::Vgpr(n.wrapping_add(1)))?);
                self.op(IrOp::MakeU64, &[a, b], Ty::U64)
            }
            SrcOperand::Reg(_) => return Err(self.err("64-bit operand")),
        })
    }

    /// Writes a scalar destination dword (`dwords` = 1).
    fn write_s32(&mut self, d: &RegRange, v: Value) -> R {
        let v = self.u(v);
        match d.reg {
            Reg::Sgpr(n) => {
                self.pc_sym.remove(&n);
                let var = self.regs.sgpr(self.func, n);
                self.store(var, v);
            }
            Reg::Vgpr(n) => self.write_v(n, v),
            Reg::Special(sp) => match sp {
                SpecialReg::Null => {}
                SpecialReg::M0 => {
                    let var = self.regs.m0(self.func);
                    self.store(var, v);
                }
                SpecialReg::VccLo | SpecialReg::ExecLo | SpecialReg::VccHi | SpecialReg::ExecHi => {
                    let exec = matches!(sp, SpecialReg::ExecLo | SpecialReg::ExecHi);
                    let hi = matches!(sp, SpecialReg::VccHi | SpecialReg::ExecHi);
                    if !self.wide() {
                        let var = if hi {
                            self.regs.hi_storage(self.func, exec)
                        } else if exec {
                            self.regs.exec(self.func, self.mask)
                        } else {
                            self.regs.vcc(self.func, self.mask)
                        };
                        let val = if hi { v } else { self.as_mask(v) };
                        self.store(var, val);
                        return Ok(());
                    }
                    let var =
                        if exec { self.regs.exec(self.func, self.mask) } else { self.regs.vcc(self.func, self.mask) };
                    let m = self.load(var);
                    let i = self.mask_int(m);
                    let (lo, hi_v) = if hi {
                        (self.op(IrOp::U64Lo, &[i], Ty::U32), v)
                    } else {
                        (v, self.op(IrOp::U64Hi, &[i], Ty::U32))
                    };
                    let n = self.op(IrOp::MakeU64, &[lo, hi_v], Ty::U64);
                    let nm = self.as_mask(n);
                    self.store(var, nm);
                }
                _ => return Err(self.err("scalar destination")),
            },
        }
        Ok(())
    }

    /// Writes a 64-bit scalar destination.
    fn write_s64(&mut self, d: &RegRange, v: Value) -> R {
        match d.reg {
            Reg::Special(sp @ (SpecialReg::Vcc | SpecialReg::Exec)) => {
                if !self.wide() {
                    return Err(LiftError::MixedWaveWidth { offset: self.offset });
                }
                let var = if sp == SpecialReg::Exec {
                    self.regs.exec(self.func, self.mask)
                } else {
                    self.regs.vcc(self.func, self.mask)
                };
                let m = self.as_mask(v);
                self.store(var, m);
                Ok(())
            }
            Reg::Special(SpecialReg::Null) => Ok(()),
            Reg::Sgpr(n) => {
                let lo = self.op(IrOp::U64Lo, &[v], Ty::U32);
                let hi = self.op(IrOp::U64Hi, &[v], Ty::U32);
                self.write_s32(&RegRange { reg: Reg::Sgpr(n), dwords: 1 }, lo)?;
                self.write_s32(&RegRange { reg: Reg::Sgpr(n.wrapping_add(1)), dwords: 1 }, hi)
            }
            _ => Err(self.err("64-bit destination")),
        }
    }

    /// Writes a wave mask to an SGPR destination (VCC, an SGPR or pair, or EXEC).
    fn write_mask(&mut self, d: &RegRange, m: Value) -> R {
        let i = self.mask_int(m);
        if self.wide() { self.write_s64(d, i) } else { self.write_s32(d, i) }
    }

    /// EXEC-predicated VGPR write.
    fn write_v(&mut self, n: u8, v: Value) {
        let v = self.u(v);
        let var = self.regs.vgpr(self.func, n);
        let old = self.load(var);
        let mut act = self.active();
        if let Some(p) = self.write_pred {
            act = self.op(IrOp::LogicalAnd, &[act, p], Ty::Bool);
        }
        let sel = self.sel(act, v, old);
        self.store(var, sel);
    }

    fn write_vdst(&mut self, inst: &Inst, v: Value) -> R {
        match inst.dst.first() {
            Some(RegRange { reg: Reg::Vgpr(n), .. }) => {
                let n = *n;
                let v = self.ext_dst(inst, n, v);
                self.write_v(n, v);
                Ok(())
            }
            Some(d) => {
                let d = *d;
                self.write_s32(&d, v)
            }
            None => Err(self.err("missing destination")),
        }
    }

    fn vread(&mut self, n: u8) -> Value {
        let var = self.regs.vgpr(self.func, n);
        self.load(var)
    }

    /// Branch condition of `s_cbranch_*` (wave-uniform Bool).
    pub fn branch_cond(&mut self, c: BranchCond) -> Value {
        match c {
            BranchCond::Scc0 | BranchCond::Scc1 => {
                let s = self.scc();
                if c == BranchCond::Scc1 { s } else { self.op(IrOp::LogicalNot, &[s], Ty::Bool) }
            }
            BranchCond::Vccz | BranchCond::Vccnz | BranchCond::Execz | BranchCond::Execnz => {
                let exec = matches!(c, BranchCond::Execz | BranchCond::Execnz);
                let var = if exec { self.regs.exec(self.func, self.mask) } else { self.regs.vcc(self.func, self.mask) };
                let m = self.load(var);
                let i = self.mask_int(m);
                let nz = self.nonzero(i);
                if matches!(c, BranchCond::Vccnz | BranchCond::Execnz) {
                    nz
                } else {
                    self.op(IrOp::LogicalNot, &[nz], Ty::Bool)
                }
            }
        }
    }

    /// `s_waitcnt`: a pending LDS write followed by a wait is a lockstep fence (spec 02 inv 11). Graphics stages have
    /// no host subgroup to fence: tessellation-control LDS ordering is checked on SSA instead ([`crate::gfx`]).
    pub fn waitcnt(&mut self) {
        if std::mem::take(&mut self.lds_pending) && !self.cfg.stage.is_graphics() {
            self.void(IrOp::SubgroupBarrier, &[]);
        }
    }

    /// `s_barrier`.
    pub fn barrier(&mut self) {
        self.lds_pending = false;
        self.void(IrOp::Barrier, &[]);
    }

    /// SOPP beyond the control-flow seed rows.
    pub fn sopp_other(&mut self, inst: &Inst) -> Option<R> {
        let simm = match inst.mods {
            Modifiers::Simm16(s) => s,
            _ => 0,
        };
        Some(match inst.op.mnemonic() {
            "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" => {
                self.waitcnt();
                Ok(())
            }
            "s_sleep" | "s_setprio" | "s_inst_prefetch" | "s_clause" | "s_ttracedata" | "s_code_end" | "s_nop"
            | "s_waitcnt_depctr" => Ok(()),
            "s_denorm_mode" => {
                self.void(IrOp::SetFloatMode((simm & 3) as u8), &[]);
                Ok(())
            }
            "s_round_mode" if simm & 3 == 0 => Ok(()),
            // One vertex per invocation: the NGG vertex / primitive count message has no host counterpart.
            "s_sendmsg" if matches!(self.cfg.stage, Stage::Vertex | Stage::TessEval) => Ok(()),
            _ => return None,
        })
    }

    /// SOP1 / SOP2 / SOPC / SOPK.
    pub fn salu(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        if matches!(m, "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64") {
            return Some(Err(LiftError::IndirectBranch { offset: self.offset }));
        }
        if m.starts_with("s_movrel") {
            return Some(Err(self.err(m)));
        }
        if m == "s_version" {
            return Some(Ok(()));
        }
        if m.starts_with("s_wqm_b") {
            return Some(self.wqm(inst, m));
        }
        if let Some(r) = self.pc_idiom(inst, m).or_else(|| self.exec_op(inst, m)) {
            return Some(r);
        }
        if let Some(rest) = m.strip_suffix("_saveexec_b64").or_else(|| m.strip_suffix("_saveexec_b32")) {
            return Some(self.saveexec(inst, &rest[2..], m.ends_with("_b64")));
        }
        if m.starts_with("s_cmp_") || m.starts_with("s_bitcmp") {
            return Some(self.scmp(inst, m));
        }
        if m.starts_with("s_setreg") || m.starts_with("s_getreg") {
            return Some(self.setreg(inst, m));
        }
        if m.starts_with("s_cmpk_") || matches!(m, "s_movk_i32" | "s_cmovk_i32" | "s_addk_i32" | "s_mulk_i32") {
            return Some(self.sopk(inst, m));
        }
        let wide = m.ends_with("_b64") || m.ends_with("_i64");
        let r = (|| -> R {
            let d = *inst.dst.first().ok_or(self.err(m))?;
            if wide && !matches!(m, "s_bcnt1_i32_b64" | "s_ff1_i32_b64") {
                let a = self.read64(inst.src.first().ok_or(self.err(m))?)?;
                let b = match inst.src.get(1) {
                    Some(s) if m.contains("sh") => self.read32(s)?,
                    Some(s) => self.read64(s)?,
                    None => a,
                };
                let r = match m {
                    "s_mov_b64" => a,
                    "s_cmov_b64" => {
                        let s = self.scc();
                        let old = self.read64(&SrcOperand::Reg(d))?;
                        let r = self.sel(s, a, old);
                        return self.write_s64(&d, r);
                    }
                    "s_not_b64" => self.op(IrOp::Not, &[a], Ty::U64),
                    "s_cselect_b64" => {
                        let s = self.scc();
                        let r = self.sel(s, a, b);
                        return self.write_s64(&d, r);
                    }
                    "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                        let k = self.c32(63);
                        let n = self.bin(IrOp::And, b, k);
                        let n = self.op(IrOp::UConvert, &[n], Ty::U64);
                        let op = match m {
                            "s_lshl_b64" => IrOp::Shl,
                            "s_lshr_b64" => IrOp::LShr,
                            _ => IrOp::AShr,
                        };
                        self.bin(op, a, n)
                    }
                    _ => self.bitop(m, a, b).ok_or(self.err(m))?,
                };
                if m != "s_mov_b64" {
                    let nz = self.nonzero(r);
                    self.set_scc(nz);
                }
                return self.write_s64(&d, r);
            }
            let a = match m {
                "s_bcnt1_i32_b64" | "s_ff1_i32_b64" => self.read64(inst.src.first().ok_or(self.err(m))?)?,
                _ => self.read32(inst.src.first().ok_or(self.err(m))?)?,
            };
            let b = match inst.src.get(1) {
                Some(s) => self.read32(s)?,
                None => a,
            };
            let (r, scc) = self.salu32(m, a, b, &d)?;
            if let Some(s) = scc {
                self.set_scc(s);
            }
            self.write_s32(&d, r)
        })();
        Some(r)
    }

    fn bitop(&mut self, m: &str, a: Value, b: Value) -> Option<Value> {
        let base = m.trim_start_matches("s_").trim_start_matches("v_");
        let base = base.split('_').next()?;
        Some(match base {
            "and" => self.bin(IrOp::And, a, b),
            "or" => self.bin(IrOp::Or, a, b),
            "xor" => self.bin(IrOp::Xor, a, b),
            "andn2" => {
                let nb = self.op(IrOp::Not, &[b], self.func.ty(b));
                self.bin(IrOp::And, a, nb)
            }
            "orn2" => {
                let nb = self.op(IrOp::Not, &[b], self.func.ty(b));
                self.bin(IrOp::Or, a, nb)
            }
            "nand" | "nor" | "xnor" => {
                let op = match base {
                    "nand" => IrOp::And,
                    "nor" => IrOp::Or,
                    _ => IrOp::Xor,
                };
                let r = self.bin(op, a, b);
                self.op(IrOp::Not, &[r], self.func.ty(r))
            }
            _ => return None,
        })
    }

    fn salu32(
        &mut self,
        m: &'static str,
        a: Value,
        b: Value,
        d: &RegRange,
    ) -> Result<(Value, Option<Value>), LiftError> {
        let k31 = self.c32(31);
        Ok(match m {
            "s_mov_b32" => (a, None),
            "s_cmov_b32" | "s_cselect_b32" => {
                let s = self.scc();
                let other = if m == "s_cmov_b32" { self.read32(&SrcOperand::Reg(*d))? } else { b };
                (self.sel(s, a, other), None)
            }
            "s_add_u32" | "s_sub_u32" => {
                let r = self.bin(if m == "s_add_u32" { IrOp::IAdd } else { IrOp::ISub }, a, b);
                let c = if m == "s_add_u32" { self.cmp(IntCmp::ULt, r, a) } else { self.cmp(IntCmp::ULt, a, b) };
                (r, Some(c))
            }
            "s_add_i32" | "s_sub_i32" => {
                let add = m == "s_add_i32";
                let r = self.bin(if add { IrOp::IAdd } else { IrOp::ISub }, a, b);
                let x = self.bin(IrOp::Xor, a, r);
                let y = if add { self.bin(IrOp::Xor, b, r) } else { self.bin(IrOp::Xor, a, b) };
                let o = self.bin(IrOp::And, x, y);
                let s = self.bin(IrOp::LShr, o, k31);
                (r, Some(self.nonzero(s)))
            }
            "s_addc_u32" | "s_subb_u32" => {
                let s = self.scc();
                let c = self.u(s);
                let (a6, b6, c6) = (
                    self.op(IrOp::UConvert, &[a], Ty::U64),
                    self.op(IrOp::UConvert, &[b], Ty::U64),
                    self.op(IrOp::UConvert, &[c], Ty::U64),
                );
                let op = if m == "s_addc_u32" { IrOp::IAdd } else { IrOp::ISub };
                let t = self.bin(op.clone(), a6, b6);
                let w = self.bin(op, t, c6);
                let r = self.op(IrOp::U64Lo, &[w], Ty::U32);
                let h = self.op(IrOp::U64Hi, &[w], Ty::U32);
                (r, Some(self.nonzero(h)))
            }
            "s_min_i32" | "s_min_u32" | "s_max_i32" | "s_max_u32" => {
                let (op, c) = match m {
                    "s_min_i32" => (IrOp::SMin, IntCmp::SLt),
                    "s_min_u32" => (IrOp::UMin, IntCmp::ULt),
                    "s_max_i32" => (IrOp::SMax, IntCmp::SGt),
                    _ => (IrOp::UMax, IntCmp::UGt),
                };
                let r = self.bin(op, a, b);
                (r, Some(self.cmp(c, a, b)))
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let n = self.bin(IrOp::And, b, k31);
                let op = match m {
                    "s_lshl_b32" => IrOp::Shl,
                    "s_lshr_b32" => IrOp::LShr,
                    _ => IrOp::AShr,
                };
                let r = self.bin(op, a, n);
                (r, Some(self.nonzero(r)))
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let k = self.c32(u32::from(m.as_bytes()[6] - b'0'));
                let s = self.bin(IrOp::Shl, a, k);
                let r = self.bin(IrOp::IAdd, s, b);
                let c = self.cmp(IntCmp::ULt, r, s);
                (r, Some(c))
            }
            "s_mul_i32" => (self.bin(IrOp::IMul, a, b), None),
            "s_mul_hi_u32" => (self.bin(IrOp::UMulHi, a, b), None),
            "s_mul_hi_i32" => (self.bin(IrOp::SMulHi, a, b), None),
            "s_bfe_u32" | "s_bfe_i32" => {
                let off = self.bin(IrOp::And, b, k31);
                let k16 = self.c32(16);
                let k7f = self.c32(0x7F);
                let wsh = self.bin(IrOp::LShr, b, k16);
                let w = self.bin(IrOp::And, wsh, k7f);
                let k32 = self.c32(32);
                let w = self.op(IrOp::UMin, &[w, k32], Ty::U32);
                let room = self.bin(IrOp::ISub, k32, off);
                let w = self.op(IrOp::UMin, &[w, room], Ty::U32);
                let op = if m == "s_bfe_u32" { IrOp::BitExtractU } else { IrOp::BitExtractS };
                let r = self.op(op, &[a, off, w], Ty::U32);
                (r, Some(self.nonzero(r)))
            }
            "s_bfm_b32" => {
                let (one, n, o) = (self.c32(1), self.bin(IrOp::And, a, k31), self.bin(IrOp::And, b, k31));
                let s = self.bin(IrOp::Shl, one, n);
                let msk = self.bin(IrOp::ISub, s, one);
                (self.bin(IrOp::Shl, msk, o), None)
            }
            "s_not_b32" => {
                let r = self.op(IrOp::Not, &[a], Ty::U32);
                (r, Some(self.nonzero(r)))
            }
            "s_brev_b32" => (self.op(IrOp::BitReverse, &[a], Ty::U32), None),
            "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" => {
                let r = self.op(IrOp::BitCount, &[a], Ty::U32);
                (r, Some(self.nonzero(r)))
            }
            "s_ff1_i32_b32" | "s_ff1_i32_b64" => (self.op(IrOp::FindLsb, &[a], Ty::U32), None),
            "s_flbit_i32_b32" => (self.clz(a), None),
            "s_sext_i32_i8" | "s_sext_i32_i16" => {
                let (z, w) = (self.c32(0), self.c32(if m.ends_with("i8") { 8 } else { 16 }));
                (self.op(IrOp::BitExtractS, &[a, z, w], Ty::U32), None)
            }
            "s_abs_i32" => {
                let z = self.c32(0);
                let n = self.bin(IrOp::ISub, z, a);
                let r = self.bin(IrOp::SMax, a, n);
                (r, Some(self.nonzero(r)))
            }
            _ => {
                let r = self.bitop(m, a, b).ok_or(self.err(m))?;
                (r, Some(self.nonzero(r)))
            }
        })
    }

    fn clz(&mut self, a: Value) -> Value {
        let msb = self.op(IrOp::FindMsbU, &[a], Ty::U32);
        let (k31, z, none) = (self.c32(31), self.c32(0), self.c32(u32::MAX));
        let r = self.bin(IrOp::ISub, k31, msb);
        let isz = self.cmp(IntCmp::Eq, a, z);
        self.sel(isz, none, r)
    }

    fn saveexec(&mut self, inst: &Inst, kind: &str, b64: bool) -> R {
        if b64 != self.wide() {
            return Err(LiftError::MixedWaveWidth { offset: self.offset });
        }
        let d = *inst.dst.first().ok_or(self.err("saveexec"))?;
        let s0 = inst.src.first().ok_or(self.err("saveexec"))?;
        let src = if b64 { self.read64(s0)? } else { self.read32(s0)? };
        let e = self.exec();
        let old = self.mask_int(e);
        let kind = kind.trim_start_matches('_');
        let new = self.bitop(&format!("s_{kind}"), src, old).ok_or(self.err("saveexec"))?;
        if b64 {
            self.write_s64(&d, old)?
        } else {
            self.write_s32(&d, old)?
        };
        let var = self.regs.exec(self.func, self.mask);
        let nm = self.as_mask(new);
        self.store(var, nm);
        let nz = self.nonzero(new);
        self.set_scc(nz);
        Ok(())
    }

    fn scmp(&mut self, inst: &Inst, m: &str) -> R {
        let (s0, s1) = (inst.src.first().ok_or(self.err("s_cmp"))?, inst.src.get(1).ok_or(self.err("s_cmp"))?);
        if m.starts_with("s_bitcmp") {
            let wide = m.ends_with("b64");
            let a = if wide { self.read64(s0)? } else { self.read32(s0)? };
            let b = self.read32(s1)?;
            let k = self.c32(if wide { 63 } else { 31 });
            let mut n = self.bin(IrOp::And, b, k);
            if wide {
                n = self.op(IrOp::UConvert, &[n], Ty::U64);
            }
            let s = self.bin(IrOp::LShr, a, n);
            let one = self.op(IrOp::Const(1), &[], self.func.ty(s));
            let bit = self.bin(IrOp::And, s, one);
            let set = self.nonzero(bit);
            let r = if m.starts_with("s_bitcmp1") { set } else { self.op(IrOp::LogicalNot, &[set], Ty::Bool) };
            self.set_scc(r);
            return Ok(());
        }
        let wide = m.ends_with("u64");
        let (a, b) = if wide { (self.read64(s0)?, self.read64(s1)?) } else { (self.read32(s0)?, self.read32(s1)?) };
        let signed = m.ends_with("i32");
        let cond = m.trim_start_matches("s_cmp_").split('_').next().unwrap_or("");
        let c = Self::int_cond(cond, signed).ok_or(self.err("s_cmp"))?;
        let r = self.cmp(c, a, b);
        self.set_scc(r);
        Ok(())
    }

    fn int_cond(cond: &str, signed: bool) -> Option<IntCmp> {
        Some(match (cond, signed) {
            ("eq", _) => IntCmp::Eq,
            ("lg" | "ne", _) => IntCmp::Ne,
            ("lt", false) => IntCmp::ULt,
            ("le", false) => IntCmp::ULe,
            ("gt", false) => IntCmp::UGt,
            ("ge", false) => IntCmp::UGe,
            ("lt", true) => IntCmp::SLt,
            ("le", true) => IntCmp::SLe,
            ("gt", true) => IntCmp::SGt,
            ("ge", true) => IntCmp::SGe,
            _ => return None,
        })
    }

    fn simm(inst: &Inst) -> u16 {
        match inst.mods {
            Modifiers::Simm16(s) => s,
            _ => 0,
        }
    }

    fn sopk(&mut self, inst: &Inst, m: &str) -> R {
        let d = *inst.dst.first().ok_or(self.err("sopk"))?;
        let simm = Self::simm(inst);
        let signed = m.ends_with("i32");
        let k = if signed { self.c32(i32::from(simm as i16) as u32) } else { self.c32(u32::from(simm)) };
        match m {
            "s_movk_i32" => self.write_s32(&d, k),
            "s_cmovk_i32" => {
                let s = self.scc();
                let old = self.read32(&SrcOperand::Reg(d))?;
                let r = self.sel(s, k, old);
                self.write_s32(&d, r)
            }
            "s_addk_i32" | "s_mulk_i32" => {
                let a = self.read32(&SrcOperand::Reg(d))?;
                if m == "s_mulk_i32" {
                    let r = self.bin(IrOp::IMul, a, k);
                    return self.write_s32(&d, r);
                }
                let (r, scc) = self.salu32("s_add_i32", a, k, &d)?;
                if let Some(s) = scc {
                    self.set_scc(s);
                }
                self.write_s32(&d, r)
            }
            _ => {
                let a = self.read32(&SrcOperand::Reg(d))?;
                let cond = m.trim_start_matches("s_cmpk_").split('_').next().unwrap_or("");
                let c = Self::int_cond(cond, signed).ok_or(self.err("s_cmpk"))?;
                let r = self.cmp(c, a, k);
                self.set_scc(r);
                Ok(())
            }
        }
    }

    /// `s_setreg*` to `HW_REG_MODE`: a write covering the FP32 denorm field (bits 5:4) changes the float mode; a write
    /// that touches only one of those two bits is refused (the other bit is not tracked); anything else is refused.
    fn setreg(&mut self, inst: &Inst, m: &str) -> R {
        let simm = Self::simm(inst);
        let (id, off, size) = (simm & 0x3F, (simm >> 6) & 0x1F, ((simm >> 11) & 0x1F) + 1);
        if m.starts_with("s_getreg") || id != 1 {
            return Err(self.err("s_getreg/s_setreg"));
        }
        let value = match inst.src.first() {
            Some(SrcOperand::Literal32(v)) => *v,
            Some(SrcOperand::InlineInt(v)) => *v as u32,
            _ => {
                return Err(LiftError::FloatMode { reason: "non-constant MODE write" });
            }
        };
        let field = mode_field(value, off, size).ok_or(LiftError::FloatMode { reason: "partial FP32 denorm write" })?;
        if let Some(d32) = field {
            self.void(IrOp::SetFloatMode(d32), &[]);
        }
        Ok(())
    }

    fn vmods(inst: &Inst) -> biscuit_isa::VopModifiers {
        match inst.mods {
            Modifiers::Vop(v) | Modifiers::Sdwa(biscuit_isa::SdwaModifiers { vop: v, .. }) => v,
            Modifiers::Dpp(d) => d.vop,
            _ => Default::default(),
        }
    }

    fn fsrc(&mut self, inst: &Inst, i: usize) -> Result<Value, LiftError> {
        let s = inst.src.get(i).ok_or(self.err("float source"))?;
        let v = self.read32(s)?;
        let v = self.ext_src(inst, i, v);
        let mut v = self.f(v);
        let md = Self::vmods(inst);
        if md.abs >> i & 1 == 1 {
            v = self.op(IrOp::FAbs, &[v], Ty::F32);
        }
        if md.neg >> i & 1 == 1 {
            v = self.op(IrOp::FNeg, &[v], Ty::F32);
        }
        Ok(v)
    }

    fn isrc(&mut self, inst: &Inst, i: usize) -> Result<Value, LiftError> {
        let s = inst.src.get(i).ok_or(self.err("source"))?;
        let v = self.read32(s)?;
        Ok(self.ext_src(inst, i, v))
    }

    fn fresult(&mut self, inst: &Inst, mut v: Value) -> R {
        let md = Self::vmods(inst);
        let flush_out = matches!(self.cfg.float.denorm32, 0 | 1);
        if md.omod != Omod::None && flush_out && !self.cfg.float.ieee {
            let k = match md.omod {
                Omod::Mul2 => 2.0f32,
                Omod::Mul4 => 4.0,
                _ => 0.5,
            };
            let c = self.op(IrOp::Const(u64::from(k.to_bits())), &[], Ty::F32);
            v = self.bin(IrOp::FMul, v, c);
        }
        if md.clamp {
            v = self.op(IrOp::Saturate, &[v], Ty::F32);
        }
        self.write_vdst(inst, v)
    }

    /// VOP1 / VOP2 / VOPC / VOP3.
    pub fn valu(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        if let Some(r) = self.valu16(inst, m) {
            return Some(r);
        }
        let op_sel = Self::vmods(inst).op_sel;
        if op_sel != 0 && !m.starts_with("v_permlane") {
            return Some(Err(self.err(m)));
        }
        if let Err(e) = self.ext_begin(inst) {
            return Some(Err(e));
        }
        if let Some(r) = self.fdiv(inst, m).or_else(|| self.valu_more(inst, m)).or_else(|| self.valu_shift64(inst, m)) {
            return Some(r);
        }
        if let Some(rest) = m.strip_prefix("v_cmpx_").or_else(|| m.strip_prefix("v_cmp_")) {
            return self.vcmp(inst, rest, m.starts_with("v_cmpx_"));
        }
        let fun1 = |m: &str| -> Option<IrOp> {
            Some(match m {
                "v_rcp_f32" => IrOp::Rcp,
                "v_rsq_f32" => IrOp::InvSqrt,
                "v_sqrt_f32" => IrOp::Sqrt,
                "v_exp_f32" => IrOp::Exp2,
                "v_log_f32" => IrOp::Log2,
                "v_floor_f32" => IrOp::Floor,
                "v_ceil_f32" => IrOp::Ceil,
                "v_trunc_f32" => IrOp::Trunc,
                "v_rndne_f32" => IrOp::RoundEven,
                "v_fract_f32" => IrOp::Fract,
                _ => return None,
            })
        };
        let fun2 = |m: &str| -> Option<IrOp> {
            Some(match m {
                "v_add_f32" | "v_sub_f32" | "v_subrev_f32" => {
                    if m == "v_add_f32" {
                        IrOp::FAdd
                    } else {
                        IrOp::FSub
                    }
                }
                "v_mul_f32" => IrOp::FMul,
                "v_mul_legacy_f32" => IrOp::MulLegacy,
                "v_min_f32" => IrOp::FMin,
                "v_max_f32" => IrOp::FMax,
                _ => return None,
            })
        };
        let r = (|| -> R {
            if let Some(op) = fun1(m) {
                let a = self.fsrc(inst, 0)?;
                let r = self.op(op, &[a], Ty::F32);
                return self.fresult(inst, r);
            }
            if let Some(op) = fun2(m) {
                let (mut a, mut b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                if m == "v_subrev_f32" {
                    std::mem::swap(&mut a, &mut b);
                }
                let r = self.op(op, &[a, b], Ty::F32);
                return self.fresult(inst, r);
            }
            match m {
                "v_sin_f32" | "v_cos_f32" => {
                    let a = self.fsrc(inst, 0)?;
                    let tau = self.op(IrOp::Const(u64::from(std::f32::consts::TAU.to_bits())), &[], Ty::F32);
                    let x = self.bin(IrOp::FMul, a, tau);
                    let r = self.op(if m == "v_sin_f32" { IrOp::Sin } else { IrOp::Cos }, &[x], Ty::F32);
                    self.fresult(inst, r)
                }
                "v_fma_f32" | "v_fma_legacy_f32" | "v_fmac_f32" | "v_fmac_legacy_f32" | "v_mad_f32" => {
                    let (a, b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                    let c = if m.starts_with("v_fmac") {
                        let n = match inst.dst.first() {
                            Some(RegRange { reg: Reg::Vgpr(n), .. }) => *n,
                            _ => return Err(self.err(m)),
                        };
                        let v = self.vread(n);
                        self.f(v)
                    } else {
                        self.fsrc(inst, 2)?
                    };
                    let r = match m {
                        "v_fma_legacy_f32" | "v_fmac_legacy_f32" => self.op(IrOp::FmaLegacy, &[a, b, c], Ty::F32),
                        "v_mad_f32" => {
                            let p = self.bin(IrOp::FMul, a, b);
                            self.bin(IrOp::FAdd, p, c)
                        }
                        _ => self.op(IrOp::Fma, &[a, b, c], Ty::F32),
                    };
                    self.fresult(inst, r)
                }
                // Sources in field order `[src0, vsrc1, K]` [A]: fmaak = S0 * S1 + K, fmamk = S0 * K + S1.
                "v_fmaak_f32" | "v_fmamk_f32" => {
                    let (bi, ci) = if m == "v_fmaak_f32" { (1, 2) } else { (2, 1) };
                    let (a, b, c) = (self.fsrc(inst, 0)?, self.fsrc(inst, bi)?, self.fsrc(inst, ci)?);
                    let r = self.op(IrOp::Fma, &[a, b, c], Ty::F32);
                    self.fresult(inst, r)
                }
                "v_ldexp_f32" => {
                    let a = self.fsrc(inst, 0)?;
                    let e = self.isrc(inst, 1)?;
                    let r = self.op(IrOp::Ldexp, &[a, e], Ty::F32);
                    self.fresult(inst, r)
                }
                "v_cvt_f32_u32" | "v_cvt_f32_i32" => {
                    let a = self.isrc(inst, 0)?;
                    let r = self.op(if m == "v_cvt_f32_u32" { IrOp::ConvUToF } else { IrOp::ConvSToF }, &[a], Ty::F32);
                    self.fresult(inst, r)
                }
                "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                    let (x, y, z) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?, self.fsrc(inst, 2)?);
                    let r = self.cube_op(m, x, y, z);
                    self.fresult(inst, r)
                }
                // Byte `n` of the source as an exact float in [0, 255] [A RDNA2 ISA VOP1].
                "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                    let a = self.isrc(inst, 0)?;
                    let n = u32::from(m.as_bytes()[m.len() - 1] - b'0');
                    let sh = self.c32(8 * n);
                    let x = self.bin(IrOp::LShr, a, sh);
                    let ff = self.c32(0xFF);
                    let x = self.bin(IrOp::And, x, ff);
                    let r = self.op(IrOp::ConvUToF, &[x], Ty::F32);
                    self.fresult(inst, r)
                }
                "v_cvt_u32_f32" | "v_cvt_i32_f32" => {
                    let a = self.fsrc(inst, 0)?;
                    let (lo, hi, op) = if m == "v_cvt_u32_f32" {
                        (0.0f32, 4_294_967_040.0f32, IrOp::ConvFToU)
                    } else {
                        (-2_147_483_648.0f32, 2_147_483_520.0f32, IrOp::ConvFToS)
                    };
                    let (l, h) = (
                        self.op(IrOp::Const(u64::from(lo.to_bits())), &[], Ty::F32),
                        self.op(IrOp::Const(u64::from(hi.to_bits())), &[], Ty::F32),
                    );
                    // Spec 01 row 14: saturate in float, NaN -> 0. `NMax(NaN, lo)` would yield `lo`, so NaN is
                    // selected out explicitly after the conversion.
                    let c = self.bin(IrOp::FMax, a, l);
                    let c = self.bin(IrOp::FMin, c, h);
                    let r = self.op(op, &[c], Ty::U32);
                    // `hi` is the largest float below 2^31 (2^32): at or above the bound the result is the integer
                    // maximum, which no float converts to exactly [M: oracle diff isa_cvt_f32_nan].
                    let (bound, max) = if m == "v_cvt_u32_f32" { (4_294_967_296.0f32, u32::MAX) } else { (2_147_483_648.0f32, i32::MAX as u32) };
                    let bound = self.op(IrOp::Const(u64::from(bound.to_bits())), &[], Ty::F32);
                    let big = self.op(IrOp::FCmp(FloatCmp::OGe), &[a, bound], Ty::Bool);
                    let max = self.c32(max);
                    let r = self.sel(big, max, r);
                    let nan = self.op(IrOp::FCmp(FloatCmp::Unord), &[a, a], Ty::Bool);
                    let z = self.c32(0);
                    let r = self.sel(nan, z, r);
                    self.write_vdst(inst, r)
                }
                "v_readfirstlane_b32" => {
                    let a = self.isrc(inst, 0)?;
                    let e = self.exec();
                    let r = self.op(IrOp::Readfirstlane, &[a, e], Ty::U32);
                    let d = *inst.dst.first().ok_or(self.err(m))?;
                    self.write_s32(&d, r)
                }
                "v_readlane_b32" => {
                    let a = self.isrc(inst, 0)?;
                    let l = self.isrc(inst, 1)?;
                    let k = self.c32(self.cfg.wave.lanes() - 1);
                    let l = self.bin(IrOp::And, l, k);
                    let r = self.op(IrOp::Readlane, &[a, l], Ty::U32);
                    let d = *inst.dst.first().ok_or(self.err(m))?;
                    self.write_s32(&d, r)
                }
                "v_writelane_b32" => {
                    let n = match inst.dst.first() {
                        Some(RegRange { reg: Reg::Vgpr(n), .. }) => *n,
                        _ => return Err(self.err(m)),
                    };
                    let (val, l) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                    let k = self.c32(self.cfg.wave.lanes() - 1);
                    let l = self.bin(IrOp::And, l, k);
                    let var = self.regs.vgpr(self.func, n);
                    let old = self.load(var);
                    let r = self.op(IrOp::Writelane, &[old, val, l], Ty::U32);
                    self.store(var, r);
                    Ok(())
                }
                "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                    let (a, b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                    let r = self.op(IrOp::Mbcnt { hi: m.contains("_hi_") }, &[a, b], Ty::U32);
                    self.write_vdst(inst, r)
                }
                "v_permlane16_b32" | "v_permlanex16_b32" => self.permlane(inst, m.contains("x16"), op_sel),
                "v_cndmask_b32" => {
                    let (a, b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                    let mask = if inst.encoding == Encoding::Vop3 {
                        let s = inst.src.get(2).ok_or(self.err(m))?;
                        let i = if self.wide() { self.read64(s)? } else { self.read32(s)? };
                        self.as_mask(i)
                    } else {
                        let v = self.regs.vcc(self.func, self.mask);
                        self.load(v)
                    };
                    let bit = self.op(IrOp::LaneActive, &[mask], Ty::Bool);
                    let r = self.sel(bit, b, a);
                    self.write_vdst(inst, r)
                }
                "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" => {
                    let (mut a, mut b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                    if m == "v_subrev_co_u32" {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let add = m == "v_add_co_u32";
                    let r = self.bin(if add { IrOp::IAdd } else { IrOp::ISub }, a, b);
                    let c = if add { self.cmp(IntCmp::ULt, r, a) } else { self.cmp(IntCmp::ULt, a, b) };
                    self.write_vdst(inst, r)?;
                    let act = self.active();
                    let p = self.op(IrOp::LogicalAnd, &[c, act], Ty::Bool);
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
                _ => self.valu_int(inst, m),
            }
        })();
        Some(r)
    }

    fn valu_int(&mut self, inst: &Inst, m: &'static str) -> R {
        if Self::vmods(inst).clamp {
            return Err(self.err("integer clamp"));
        }
        let n = inst.src.len();
        let a = self.isrc(inst, 0)?;
        let b = if n > 1 { self.isrc(inst, 1)? } else { a };
        let c = if n > 2 { self.isrc(inst, 2)? } else { a };
        let k31 = self.c32(31);
        let r = match m {
            "v_mov_b32" => a,
            "v_not_b32" => self.op(IrOp::Not, &[a], Ty::U32),
            "v_bfrev_b32" => self.op(IrOp::BitReverse, &[a], Ty::U32),
            "v_ffbl_b32" => self.op(IrOp::FindLsb, &[a], Ty::U32),
            "v_ffbh_u32" => self.clz(a),
            "v_add_nc_u32" => self.bin(IrOp::IAdd, a, b),
            "v_sub_nc_u32" => self.bin(IrOp::ISub, a, b),
            "v_subrev_nc_u32" => self.bin(IrOp::ISub, b, a),
            "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_xnor_b32" => self.bitop(m, a, b).ok_or(self.err(m))?,
            "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" => {
                let s = self.bin(IrOp::And, a, k31);
                let op = match m {
                    "v_lshlrev_b32" => IrOp::Shl,
                    "v_lshrrev_b32" => IrOp::LShr,
                    _ => IrOp::AShr,
                };
                self.bin(op, b, s)
            }
            "v_min_u32" => self.bin(IrOp::UMin, a, b),
            "v_max_u32" => self.bin(IrOp::UMax, a, b),
            "v_min_i32" => self.bin(IrOp::SMin, a, b),
            "v_max_i32" => self.bin(IrOp::SMax, a, b),
            "v_mul_u32_u24" | "v_mul_i32_i24" => {
                let (z, w) = (self.c32(0), self.c32(24));
                let op = if m == "v_mul_u32_u24" { IrOp::BitExtractU } else { IrOp::BitExtractS };
                let x = self.op(op.clone(), &[a, z, w], Ty::U32);
                let y = self.op(op, &[b, z, w], Ty::U32);
                self.bin(IrOp::IMul, x, y)
            }
            // `D = S0[23:0] * S1[23:0] + S2` (low 32 bits) [A RDNA2 ISA VOP3]; the NGG preamble's lane index.
            "v_mad_u32_u24" | "v_mad_i32_i24" => {
                let (z, w) = (self.c32(0), self.c32(24));
                let op = if m == "v_mad_u32_u24" { IrOp::BitExtractU } else { IrOp::BitExtractS };
                let x = self.op(op.clone(), &[a, z, w], Ty::U32);
                let y = self.op(op, &[b, z, w], Ty::U32);
                let p = self.bin(IrOp::IMul, x, y);
                self.bin(IrOp::IAdd, p, c)
            }
            "v_mul_lo_u32" => self.bin(IrOp::IMul, a, b),
            "v_mul_hi_u32" => self.bin(IrOp::UMulHi, a, b),
            "v_mul_hi_i32" => self.bin(IrOp::SMulHi, a, b),
            "v_bfe_u32" | "v_bfe_i32" => {
                let o = self.bin(IrOp::And, b, k31);
                let w = self.bin(IrOp::And, c, k31);
                let k32 = self.c32(32);
                let room = self.bin(IrOp::ISub, k32, o);
                let w = self.bin(IrOp::UMin, w, room);
                let op = if m == "v_bfe_u32" { IrOp::BitExtractU } else { IrOp::BitExtractS };
                self.op(op, &[a, o, w], Ty::U32)
            }
            "v_bfi_b32" => {
                let x = self.bin(IrOp::And, a, b);
                let na = self.op(IrOp::Not, &[a], Ty::U32);
                let y = self.bin(IrOp::And, na, c);
                self.bin(IrOp::Or, x, y)
            }
            "v_add3_u32" => {
                let s = self.bin(IrOp::IAdd, a, b);
                self.bin(IrOp::IAdd, s, c)
            }
            "v_lshl_add_u32" => {
                let s = self.bin(IrOp::And, b, k31);
                let x = self.bin(IrOp::Shl, a, s);
                self.bin(IrOp::IAdd, x, c)
            }
            "v_add_lshl_u32" => {
                let x = self.bin(IrOp::IAdd, a, b);
                let s = self.bin(IrOp::And, c, k31);
                self.bin(IrOp::Shl, x, s)
            }
            "v_and_or_b32" => {
                let x = self.bin(IrOp::And, a, b);
                self.bin(IrOp::Or, x, c)
            }
            "v_or3_b32" => {
                let x = self.bin(IrOp::Or, a, b);
                self.bin(IrOp::Or, x, c)
            }
            "v_xad_u32" => {
                let x = self.bin(IrOp::Xor, a, b);
                self.bin(IrOp::IAdd, x, c)
            }
            "v_min3_u32" | "v_max3_u32" | "v_min3_i32" | "v_max3_i32" => {
                let op = match m {
                    "v_min3_u32" => IrOp::UMin,
                    "v_max3_u32" => IrOp::UMax,
                    "v_min3_i32" => IrOp::SMin,
                    _ => IrOp::SMax,
                };
                let x = self.bin(op.clone(), a, b);
                self.bin(op, x, c)
            }
            _ => return Err(self.err(m)),
        };
        self.write_vdst(inst, r)
    }

    fn vcmp(&mut self, inst: &Inst, rest: &str, x: bool) -> Option<R> {
        let (cond, ty) = rest.rsplit_once('_')?;
        let (float, half) = (ty.starts_with('f'), ty.ends_with("16"));
        if !matches!(ty, "f32" | "i32" | "u32" | "f16" | "i16" | "u16") {
            return None;
        }
        let r = (|| -> R {
            let p = match (cond, float) {
                ("f", _) => self.op(IrOp::Const(0), &[], Ty::Bool),
                ("tru" | "t", _) => self.op(IrOp::Const(1), &[], Ty::Bool),
                (_, true) => {
                    let c = match cond {
                        "lt" => FloatCmp::OLt,
                        "eq" => FloatCmp::OEq,
                        "le" => FloatCmp::OLe,
                        "gt" => FloatCmp::OGt,
                        "lg" => FloatCmp::ONe,
                        "ge" => FloatCmp::OGe,
                        "o" => FloatCmp::Ord,
                        "u" => FloatCmp::Unord,
                        "nge" => FloatCmp::ULt,
                        "nlg" => FloatCmp::UEq,
                        "ngt" => FloatCmp::ULe,
                        "nle" => FloatCmp::UGt,
                        "neq" => FloatCmp::UNe,
                        "nlt" => FloatCmp::UGe,
                        _ => return Err(self.err("v_cmp")),
                    };
                    let (a, b) =
                        if half { self.cmp16(inst, true, false)? } else { (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?) };
                    self.op(IrOp::FCmp(c), &[a, b], Ty::Bool)
                }
                (_, false) => {
                    let signed = ty.starts_with('i');
                    let c = Self::int_cond(cond, signed).ok_or(self.err("v_cmp"))?;
                    let (a, b) =
                        if half { self.cmp16(inst, false, signed)? } else { (self.isrc(inst, 0)?, self.isrc(inst, 1)?) };
                    self.cmp(c, a, b)
                }
            };
            let act = self.active();
            let p = self.op(IrOp::LogicalAnd, &[p, act], Ty::Bool);
            let mk = self.op(IrOp::Ballot, &[p], self.mask);
            if x {
                let v = self.regs.exec(self.func, self.mask);
                self.store(v, mk);
                return Ok(());
            }
            let explicit = match inst.encoding {
                Encoding::Vop3 => true,
                Encoding::Sdwa => !inst.implicit.contains(Implicit::WRITE_VCC),
                _ => false,
            };
            match (explicit, inst.dst.first()) {
                (true, Some(d)) => {
                    let d = *d;
                    self.write_mask(&d, mk)
                }
                _ => {
                    let v = self.regs.vcc(self.func, self.mask);
                    self.store(v, mk);
                    Ok(())
                }
            }
        })();
        Some(r)
    }
}

/// FP32 denorm mode carried by an `s_setreg` of `value` into `HW_REG_MODE[off + size - 1 : off]` (`size` in `1..=32`):
/// `Some(None)` when the write leaves bits 5:4 alone, `Some(Some(d32))` when it covers both, `None` when it touches only
/// one of them. Masks are computed in `u64`, so `size == 32` cannot overflow the shift.
fn mode_field(value: u32, off: u16, size: u16) -> Option<Option<u8>> {
    let (off, size) = (u32::from(off), u32::from(size));
    let end = off + size;
    if off >= 6 || end <= 4 {
        return Some(None);
    }
    if off > 4 || end < 6 {
        return None;
    }
    let mask = ((1u64 << size) - 1) << off;
    let field = (u64::from(value) << off) & mask;
    Some(Some(((field >> 4) & 3) as u8))
}

#[cfg(test)]
mod tests {
    use super::mode_field;

    /// P0-4: full-width, single-bit and two-bit `HW_REG_MODE` writes.
    #[test]
    fn setreg_mode_field() {
        // size 32 at offset 0: no shift overflow; bits 5:4 of 0x30 are 3.
        assert_eq!(mode_field(0x30, 0, 32), Some(Some(3)));
        assert_eq!(mode_field(0x00, 0, 32), Some(Some(0)));
        // One bit of the two-bit field: refused rather than dropped or clobbered.
        assert_eq!(mode_field(1, 5, 1), None);
        assert_eq!(mode_field(1, 4, 1), None);
        // Exactly bits 5:4.
        assert_eq!(mode_field(2, 4, 2), Some(Some(2)));
        assert_eq!(mode_field(0x7, 4, 4), Some(Some(3)));
        // Disjoint writes (round mode bits 3:0, bits 31:6) leave the denorm mode alone.
        assert_eq!(mode_field(0xF, 0, 4), Some(None));
        assert_eq!(mode_field(u32::MAX, 6, 26), Some(None));
        assert_eq!(mode_field(u32::MAX, 31, 1), Some(None));
    }
}
