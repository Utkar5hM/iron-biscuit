//! Machine code → register-form IR (spec 10 §3–§4).
//!
//! The decoder runs only on offsets reachable from 0 (worklist), so padding after `s_endpgm` is never touched. Blocks
//! start at 0, at every branch target and after every conditional branch, in ascending offset order; block 0 of the
//! IR is a synthetic entry that materialises the declared [`crate::config::EntryAbi`] state. Registers are variables:
//! SGPRs, SCC, VCC, EXEC and M0 are wave-uniform, VGPRs lane-varying; every VGPR write is EXEC-predicated with
//! [`IrOp::LaneActive`]. Semantics are keyed by the llvm-mc mnemonic of the typed opcode, so the lowering does not
//! depend on table order; an opcode without a lowering is [`LiftError::UnsupportedOp`].

use crate::config::{LiftConfig, LiftError, SgprSource, Stage, VgprSource};
use crate::ir::{Builtin, Function, IrOp, Terminator, Ty, Var, VarKind};
use crate::lower::Lowerer;
use biscuit_isa::{ControlFlow, Decoder, Gfx1030, Inst, MaskWidth, Opcode, SoppOp};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Guest register file as IR variables (created on first use).
#[derive(Debug, Default)]
pub struct Regs {
    sgpr: BTreeMap<u8, Var>,
    vgpr: BTreeMap<u8, Var>,
    scc: Option<Var>,
    vcc: Option<Var>,
    exec: Option<Var>,
    m0: Option<Var>,
    vcc_hi: Option<Var>,
    exec_hi: Option<Var>,
}

impl Regs {
    fn get(slot: &mut Option<Var>, func: &mut Function, ty: Ty, kind: VarKind) -> Var {
        *slot.get_or_insert_with(|| func.new_var(ty, true, kind))
    }

    /// SGPR `n`.
    pub fn sgpr(&mut self, func: &mut Function, n: u8) -> Var {
        *self.sgpr.entry(n).or_insert_with(|| func.new_var(Ty::U32, true, VarKind::Sgpr(n)))
    }

    /// VGPR `n`.
    pub fn vgpr(&mut self, func: &mut Function, n: u8) -> Var {
        *self.vgpr.entry(n).or_insert_with(|| func.new_var(Ty::U32, false, VarKind::Vgpr(n)))
    }

    /// SCC.
    pub fn scc(&mut self, func: &mut Function) -> Var {
        Self::get(&mut self.scc, func, Ty::Bool, VarKind::Scc)
    }

    /// VCC (wave-width mask).
    pub fn vcc(&mut self, func: &mut Function, mask: Ty) -> Var {
        Self::get(&mut self.vcc, func, mask, VarKind::Vcc)
    }

    /// EXEC (wave-width mask).
    pub fn exec(&mut self, func: &mut Function, mask: Ty) -> Var {
        Self::get(&mut self.exec, func, mask, VarKind::Exec)
    }

    /// M0.
    pub fn m0(&mut self, func: &mut Function) -> Var {
        Self::get(&mut self.m0, func, Ty::U32, VarKind::M0)
    }

    /// Wave32 `vcc_hi` / `exec_hi` plain storage.
    pub fn hi_storage(&mut self, func: &mut Function, exec: bool) -> Var {
        let slot = if exec { &mut self.exec_hi } else { &mut self.vcc_hi };
        Self::get(slot, func, Ty::U32, VarKind::Temp)
    }
}

/// Decodes the reachable program and returns instructions by offset plus block leaders.
fn decode_reachable(code: &[u32], wave: MaskWidth) -> Result<(BTreeMap<u32, Inst>, Vec<u32>), LiftError> {
    let dec = Gfx1030 { wave };
    let mut insts = BTreeMap::new();
    let mut leaders = std::collections::BTreeSet::from([0u32]);
    let mut work = vec![0u32];
    while let Some(off) = work.pop() {
        if insts.contains_key(&off) {
            continue;
        }
        let inst = dec.decode_one(code, off)?;
        let next = inst.next_offset();
        match inst.flow {
            ControlFlow::Next => work.push(next),
            ControlFlow::Jump { target } => {
                leaders.insert(target);
                work.push(target);
            }
            ControlFlow::CondJump { target, .. } => {
                leaders.insert(target);
                leaders.insert(next);
                work.push(target);
                work.push(next);
            }
            ControlFlow::End => {}
            ControlFlow::Indirect => return Err(LiftError::IndirectBranch { offset: off }),
        }
        if !matches!(inst.flow, ControlFlow::Next) {
            leaders.insert(next);
        }
        insts.insert(off, inst);
    }
    let leaders = leaders.into_iter().filter(|l| insts.contains_key(l)).collect();
    Ok((insts, leaders))
}

/// Builds the register-form function for `code`.
pub fn lift(code: &[u32], cfg: &LiftConfig) -> Result<Function, LiftError> {
    let (insts, leaders) = decode_reachable(code, cfg.wave)?;
    let mut func = Function::new();
    func.code = Arc::from(code);
    let mut block_of = BTreeMap::new();
    for &l in &leaders {
        block_of.insert(l, func.add_block());
    }
    let mut regs = Regs::default();
    let mask = if cfg.wave == MaskWidth::Wave64 { Ty::Mask64 } else { Ty::Mask32 };
    init_state(&mut func, &mut regs, cfg, mask)?;
    let first = block_of.get(&0).copied().ok_or(LiftError::UnsupportedOp { offset: 0, op: "empty program" })?;
    func.block_mut(Function::ENTRY).term = Terminator::Branch(first);

    let mut lw = Lowerer::new(&mut func, &mut regs, cfg, mask);
    for (i, &start) in leaders.iter().enumerate() {
        let end = leaders.get(i + 1).copied().unwrap_or(u32::MAX);
        let block = block_of[&start];
        lw.begin(block);
        let mut term = None;
        for (_, inst) in insts.range(start..end) {
            lw.set_offset(inst.offset);
            let flow_term = match inst.flow {
                ControlFlow::Next => None,
                ControlFlow::Jump { target } => Some(Terminator::Branch(block_of[&target])),
                ControlFlow::CondJump { cond, target } => {
                    let c = lw.branch_cond(cond);
                    let next = *block_of.get(&inst.next_offset()).ok_or(LiftError::Decode(
                        biscuit_isa::DecodeError::Truncated { offset: inst.offset, need: 1 },
                    ))?;
                    Some(Terminator::CondBranch { cond: c, t: block_of[&target], f: next })
                }
                ControlFlow::End => Some(Terminator::Return),
                ControlFlow::Indirect => {
                    return Err(LiftError::IndirectBranch { offset: inst.offset });
                }
            };
            if flow_term.is_none() {
                lower_inst(&mut lw, inst)?;
            }
            if let Some(t) = flow_term {
                term = Some(t);
                break;
            }
            if let Opcode::Sopp(SoppOp::SEndpgm) = inst.op {
                term = Some(Terminator::Return);
                break;
            }
            let next = inst.next_offset();
            if next >= end {
                let b = block_of
                    .get(&next)
                    .copied()
                    .ok_or(LiftError::Decode(biscuit_isa::DecodeError::Truncated { offset: inst.offset, need: 1 }))?;
                term = Some(Terminator::Branch(b));
            }
        }
        let t = term.unwrap_or(Terminator::Unreachable);
        lw.end(t);
    }
    Ok(func)
}

fn init_state(func: &mut Function, regs: &mut Regs, cfg: &LiftConfig, mask: Ty) -> Result<(), LiftError> {
    let exec = regs.exec(func, mask);
    let mut b = func.at(Function::ENTRY);
    let e = b.op(IrOp::Builtin(Builtin::InitialExec), &[], mask);
    b.store(exec, e);
    for s in &cfg.abi.sgprs {
        let n = s.sgpr;
        match s.source {
            SgprSource::Push { offset } => {
                let v = func.at(Function::ENTRY).op(IrOp::PushLoad(offset), &[], Ty::U32);
                let var = regs.sgpr(func, n);
                func.at(Function::ENTRY).store(var, v);
            }
            SgprSource::BankAddress { bank } => {
                let mut b = func.at(Function::ENTRY);
                let a = b.op(IrOp::BankAddress(bank), &[], Ty::U64);
                let lo = b.op(IrOp::U64Lo, &[a], Ty::U32);
                let hi = b.op(IrOp::U64Hi, &[a], Ty::U32);
                let (vl, vh) = (regs.sgpr(func, n), regs.sgpr(func, n.wrapping_add(1)));
                let mut b = func.at(Function::ENTRY);
                b.store(vl, lo);
                b.store(vh, hi);
            }
            SgprSource::WorkgroupId { axis } => {
                let v = func.at(Function::ENTRY).op(IrOp::Builtin(Builtin::WorkgroupId(axis.min(2))), &[], Ty::U32);
                let var = regs.sgpr(func, n);
                func.at(Function::ENTRY).store(var, v);
            }
            SgprSource::Const(c) => {
                let v = func.at(Function::ENTRY).u32(c);
                let var = regs.sgpr(func, n);
                func.at(Function::ENTRY).store(var, v);
            }
        }
    }
    for (axis, vg) in cfg.abi.local_id_vgprs.iter().enumerate() {
        if let Some(n) = vg {
            let v = func.at(Function::ENTRY).op(IrOp::Builtin(Builtin::GuestLocalId(axis as u8)), &[], Ty::U32);
            let var = regs.vgpr(func, *n);
            func.at(Function::ENTRY).store(var, v);
        }
    }
    for b in &cfg.abi.vgprs {
        let v = entry_vgpr(func, cfg, b.source)?;
        let var = regs.vgpr(func, b.vgpr);
        func.at(Function::ENTRY).store(var, v);
    }
    Ok(())
}

/// Initial value of a declared graphics entry VGPR (spec 15 §3); a source outside its stage is refused.
fn entry_vgpr(func: &mut Function, cfg: &LiftConfig, source: VgprSource) -> Result<crate::ir::Value, LiftError> {
    let bad = LiftError::UnsupportedOp { offset: 0, op: "entry VGPR source outside its stage" };
    let pixel = cfg.stage == Stage::Fragment;
    let mut b = func.at(Function::ENTRY);
    let (builtin, ok) = match source {
        VgprSource::Const(c) => return Ok(b.u32(c)),
        VgprSource::VertexIndex => (Builtin::VertexIndex, cfg.stage == Stage::Vertex),
        VgprSource::InstanceIndex => (Builtin::InstanceIndex, cfg.stage == Stage::Vertex),
        VgprSource::InvocationId => (Builtin::InvocationId, cfg.stage == Stage::TessControl),
        VgprSource::PrimitiveId => (Builtin::PrimitiveId, pixel),
        VgprSource::SampleId => {
            if pixel && !cfg.target.sample_rate_shading {
                return Err(LiftError::MissingCap { offset: 0, cap: "sampleRateShading" });
            }
            (Builtin::SampleId, pixel)
        }
        VgprSource::FrontFace => (Builtin::FrontFace, pixel),
        VgprSource::FragCoord { axis } => (Builtin::FragCoord(axis), pixel && axis < 4),
        VgprSource::Bary { mode, axis } => (Builtin::Bary(mode, axis), pixel && axis < 2),
    };
    if !ok {
        return Err(bad);
    }
    if let Builtin::FragCoord(_) = builtin {
        let f = b.op(IrOp::Builtin(builtin), &[], Ty::F32);
        return Ok(b.op(IrOp::Bitcast, &[f], Ty::U32));
    }
    Ok(b.op(IrOp::Builtin(builtin), &[], Ty::U32))
}

/// Lowers one non-branch instruction.
fn lower_inst(lw: &mut Lowerer<'_>, inst: &Inst) -> Result<(), LiftError> {
    let m = inst.op.mnemonic();
    let unsupported = LiftError::UnsupportedOp { offset: inst.offset, op: m };
    match inst.op {
        Opcode::Sopp(op) => match op {
            SoppOp::SNop | SoppOp::SEndpgm => Ok(()),
            SoppOp::SWaitcnt => {
                lw.waitcnt();
                Ok(())
            }
            SoppOp::SBarrier => {
                lw.barrier();
                Ok(())
            }
            _ => lw.sopp_other(inst).ok_or(unsupported)?,
        },
        Opcode::Sop1(_) | Opcode::Sop2(_) | Opcode::Sopc(_) | Opcode::Sopk(_) => lw.salu(inst, m).ok_or(unsupported)?,
        Opcode::Vop1(_) | Opcode::Vop2(_) | Opcode::Vopc(_) | Opcode::Vop3(_) => lw.valu(inst, m).ok_or(unsupported)?,
        Opcode::Smem(_) => lw.smem(inst, m).ok_or(unsupported)?,
        Opcode::Flat(_) => lw.flat(inst, m).ok_or(unsupported)?,
        Opcode::Buf(_) => lw.buffer(inst, m).ok_or(unsupported)?,
        Opcode::Img(_) => lw.image(inst, m).ok_or(unsupported)?,
        Opcode::Ds(_) => lw.ds(inst, m).ok_or(unsupported)?,
        Opcode::Vop3p(_) => lw.vop3p(inst, m).ok_or(unsupported)?,
        Opcode::Vintrp(_) => lw.vintrp(inst),
        Opcode::Exp => lw.export(inst),
    }
}
