//! Selective FP32 denormal policy (spec 10 §6, spec 01 rows 16/20/21).
//!
//! - A static guest mode is expressed with an execution mode only when the host reports it: d32 = 3 →
//!   `DenormPreserve 32` iff `shaderDenormPreserveFloat32`, d32 = 0 → `DenormFlushToZero 32` iff
//!   `shaderDenormFlushToZeroFloat32`. A host lacking the capability gets no mode and the result is host-divergent
//!   (VUID-RuntimeSpirv-shaderDenorm*: a mode the host does not report is never emitted). A static d32 = 0 on a host
//!   without the FTZ mode falls back to the explicit flushes below (software FTZ), which is not host-divergent.
//! - Mixed modes (d32 = 1 flush out, 2 flush in) and mid-shader changes ([`IrOp::SetFloatMode`]) insert explicit
//!   flushes ([`IrOp::DenormFlushF32`]: zero exponent → signed zero) on the affected inputs and outputs.
//! - Whenever the guest mode flushes inputs (d32 = 0 or 2) every FP32 input is flushed explicitly, even under a host
//!   `DenormFlushToZero` mode: Vulkan does not require that mode to flush comparison operands, and the zero-wins
//!   test of the legacy multiplies must see the flushed value. Input and output flushes are gated per operand on
//!   `F32` independently (`FConvert` F64 → F32 flushes its output, F32 → F64 its input).
//! - `rcp`/`rsq`/`sqrt`/`exp`/`log` flush input and output regardless of mode; legacy multiplies use a zero-wins select.
//! - `SignedZeroInfNanPreserve 32` is declared whenever the host supports it; `NoContraction` is applied by the emitter.
//! - Redundant flushes are removed afterwards (already-flushed values, non-denormal constants) and each remaining
//!   flushed value is flushed once; [`LiftConfig::fast_ftz`] skips the mode-driven flushes entirely.

use crate::cfg;
use crate::config::{FloatModes, LiftConfig, LiftError};
use crate::ir::{FloatCmp, Function, Inst, IrOp, Scalar, Ty, Value};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Flush {
    input: bool,
    output: bool,
}

const fn flush_for(d32: u8) -> Flush {
    Flush { input: d32 == 0 || d32 == 2, output: d32 == 0 || d32 == 1 }
}

fn arith(op: &IrOp) -> Option<(bool, bool)> {
    use IrOp::*;
    // (flush inputs applies, flush output applies)
    match op {
        FAdd | FSub | FMul | FDiv | Fma | FMin | FMax | Floor | Ceil | Trunc | RoundEven | Fract | Sin | Cos
        | Ldexp | Saturate | MulLegacy | FmaLegacy | Sqrt | InvSqrt | Rcp | Exp2 | Log2 | FConvert => Some((true, true)),
        FCmp(_) | ConvFToU | ConvFToS => Some((true, false)),
        _ => None,
    }
}

const fn forced(op: &IrOp) -> bool {
    matches!(op, IrOp::Sqrt | IrOp::InvSqrt | IrOp::Rcp | IrOp::Exp2 | IrOp::Log2)
}

/// Mode (`d32`) at the entry of every block; conflicting modes at a join are refused.
fn block_modes(func: &Function, initial: u8) -> Result<Vec<Option<u8>>, LiftError> {
    let order = cfg::rpo(&func.succs(), 0);
    let preds = func.preds();
    let mut entry: Vec<Option<u8>> = vec![None; func.blocks.len()];
    entry[0] = Some(initial);
    let out_of = |entry: &[Option<u8>], b: usize| {
        func.blocks[b]
            .insts
            .iter()
            .filter_map(|i| if let IrOp::SetFloatMode(m) = i.op { Some(m) } else { None })
            .next_back()
            .or(entry[b])
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut m = None;
            for &p in &preds[b] {
                if let Some(pm) = out_of(&entry, p) {
                    match m {
                        None => m = Some(pm),
                        Some(x) if x != pm => {
                            return Err(LiftError::FloatMode { reason: "denorm mode differs at a join" });
                        }
                        _ => {}
                    }
                }
            }
            if m.is_some() && entry[b] != m {
                entry[b] = m;
                changed = true;
            }
        }
    }
    Ok(entry)
}

struct Emit<'f> {
    func: &'f mut Function,
    out: Vec<Inst>,
    offset: u32,
}

impl Emit<'_> {
    fn op(&mut self, op: IrOp, args: Vec<Value>, ty: Ty) -> Value {
        let r = self.func.new_value(ty);
        self.out.push(Inst { result: Some(r), op, args, offset: self.offset });
        r
    }

    fn flush(&mut self, v: Value) -> Value {
        self.op(IrOp::DenormFlushF32, vec![v], Ty::F32)
    }

    fn zero(&mut self) -> Value {
        self.op(IrOp::Const(0), vec![], Ty::F32)
    }
}

/// Applies the policy in place and returns the float controls the module declares.
pub fn apply(func: &mut Function, cfg: &LiftConfig) -> Result<FloatModes, LiftError> {
    let d32 = cfg.float.denorm32;
    if d32 > 3 {
        return Err(LiftError::FloatMode { reason: "FP_DENORM out of range" });
    }
    let dynamic = func.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i.op, IrOp::SetFloatMode(_))));
    let host = cfg.host;
    if cfg.float.denorm16 > 3 {
        return Err(LiftError::FloatMode { reason: "FP_DENORM out of range" });
    }
    let mut modes =
        FloatModes { signed_zero_inf_nan_preserve: host.signed_zero_inf_nan_preserve_f32, ..Default::default() };
    match (dynamic, d32) {
        (false, 3) => modes.denorm_preserve = host.denorm_preserve_f32,
        (false, 0) => modes.denorm_flush_to_zero = host.denorm_flush_to_zero_f32,
        _ => modes.denorm_preserve = host.denorm_preserve_f32,
    }
    let soft_ftz = !dynamic && d32 == 0 && !host.denorm_flush_to_zero_f32;
    modes.host_divergent = !(modes.denorm_preserve || modes.denorm_flush_to_zero || soft_ftz);
    let software = dynamic || d32 == 1 || d32 == 2 || soft_ftz;
    modes.software_flush = software || flush_for(d32).input;
    // `fast_ftz`: no mode-driven flushes (the op-forced ones stay); the denormal results are then host-divergent.
    let fast = cfg.fast_ftz && modes.software_flush;
    if fast {
        modes.software_flush = false;
        modes.host_divergent = true;
    }
    let entry = if dynamic { block_modes(func, d32)? } else { vec![Some(d32); func.blocks.len()] };

    for b in 0..func.blocks.len() {
        let insts = std::mem::take(&mut func.blocks[b].insts);
        let mut mode = entry[b].unwrap_or(d32);
        let mut e = Emit { func, out: Vec::with_capacity(insts.len()), offset: 0 };
        for mut inst in insts {
            if let IrOp::SetFloatMode(m) = inst.op {
                mode = m;
                continue;
            }
            e.offset = inst.offset;
            let Some((fin, fout)) = arith(&inst.op) else {
                e.out.push(inst);
                continue;
            };
            let f32_in = inst.args.iter().any(|a| e.func.ty(*a) == Ty::F32);
            let f32_out = inst.result.is_some_and(|r| e.func.ty(r) == Ty::F32);
            if !f32_in && !f32_out {
                e.out.push(inst);
                continue;
            }
            // Inputs follow the guest mode always; outputs only when the host mode cannot express it.
            let f = if fast {
                Flush { input: false, output: false }
            } else {
                Flush { input: flush_for(mode).input, output: software && flush_for(mode).output }
            };
            let force = forced(&inst.op);
            if (f.input && fin) || force {
                for a in &mut inst.args {
                    if e.func.ty(*a) == Ty::F32 {
                        *a = e.flush(*a);
                    }
                }
            }
            let out_flush = ((f.output && fout) || force) && f32_out;
            let final_result = inst.result;
            if out_flush {
                inst.result = Some(e.func.new_value(Ty::F32));
            }
            let produced = match inst.op {
                IrOp::MulLegacy | IrOp::FmaLegacy => {
                    let (a, bv) = (inst.args[0], inst.args[1]);
                    let zero = e.zero();
                    let za = e.op(IrOp::FCmp(FloatCmp::OEq), vec![a, zero], Ty::Bool);
                    let zb = e.op(IrOp::FCmp(FloatCmp::OEq), vec![bv, zero], Ty::Bool);
                    let z = e.op(IrOp::LogicalOr, vec![za, zb], Ty::Bool);
                    let (prod, wins) = if inst.op == IrOp::MulLegacy {
                        (e.op(IrOp::FMul, vec![a, bv], Ty::F32), zero)
                    } else {
                        let c = inst.args[2];
                        (e.op(IrOp::Fma, vec![a, bv, c], Ty::F32), e.op(IrOp::FAdd, vec![c, zero], Ty::F32))
                    };
                    e.out.push(Inst {
                        result: inst.result,
                        op: IrOp::Select,
                        args: vec![z, wins, prod],
                        offset: inst.offset,
                    });
                    inst.result
                }
                _ => {
                    let r = inst.result;
                    e.out.push(inst);
                    r
                }
            };
            if let (true, Some(src), Some(dst)) = (out_flush, produced, final_result) {
                e.out.push(Inst { result: Some(dst), op: IrOp::DenormFlushF32, args: vec![src], offset: e.offset });
            }
        }
        let out = e.out;
        func.blocks[b].insts = out;
    }
    dedup(func);
    // FP16 (spec 15 §3): only "no flush" has a host mode (`DenormPreserve 16`), and only with the Float16 float
    // controls; every other 16-bit mode, or a host without them, leaves 16-bit denormals host-divergent.
    let half = |t: Ty| matches!(t, Ty::F16 | Ty::Vec2(Scalar::F16));
    if func.values.iter().any(|t| half(*t)) {
        let controls = cfg.target.float16_controls;
        modes.signed_zero_inf_nan_preserve16 = controls;
        modes.denorm_preserve16 = controls && cfg.float.denorm16 == 3;
        modes.host_divergent |= !modes.denorm_preserve16;
    }
    Ok(modes)
}

/// F32 constant bits that are not a denormal.
const fn normal_f32(bits: u64) -> bool {
    bits & 0x7F80_0000 != 0 || bits & 0x007F_FFFF == 0
}

/// Removes redundant flushes: a value is already denormal-free when it is a flush result, a non-denormal F32
/// constant, or a phi / select / negation / absolute value of such values (greatest fixed point, so loop phis
/// qualify). Flushes of those values are dropped; the remaining flushes of one value share a single flush placed right
/// after its definition.
fn dedup(func: &mut Function) {
    let defs = func.defs();
    let mut clean: Vec<bool> = vec![false; func.values.len()];
    let candidate = |i: &Inst| match &i.op {
        IrOp::DenormFlushF32 | IrOp::Phi(_) | IrOp::Select | IrOp::FNeg | IrOp::FAbs => true,
        IrOp::Const(k) => normal_f32(*k),
        _ => false,
    };
    for i in func.blocks.iter().flat_map(|b| &b.insts) {
        if let Some(r) = i.result.filter(|r| func.ty(*r) == Ty::F32) {
            clean[r.index()] = candidate(i);
        }
    }
    loop {
        let mut changed = false;
        for i in func.blocks.iter().flat_map(|b| &b.insts) {
            let Some(r) = i.result.filter(|r| clean[r.index()]) else { continue };
            let ok = match i.op {
                IrOp::Phi(_) | IrOp::FNeg | IrOp::FAbs => i.args.iter().all(|a| clean[a.index()]),
                IrOp::Select => clean[i.args[1].index()] && clean[i.args[2].index()],
                _ => true,
            };
            if !ok {
                clean[r.index()] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut alias: HashMap<Value, Value> = HashMap::new();
    let mut shared: HashMap<Value, Value> = HashMap::new();
    let mut hoist: Vec<(usize, usize, Inst)> = Vec::new();
    for i in func.blocks.iter().flat_map(|b| &b.insts) {
        let (IrOp::DenormFlushF32, Some(r)) = (&i.op, i.result) else { continue };
        let x = i.args[0];
        if clean[x.index()] {
            alias.insert(r, x);
            continue;
        }
        let Some((b, at)) = defs[x.index()] else { continue };
        let fx = *shared.entry(x).or_insert_with(|| {
            let v = Value((func.values.len() + hoist.len()) as u32);
            let phis = func.blocks[b].insts.iter().take_while(|p| matches!(p.op, IrOp::Phi(_))).count();
            let inst = Inst { result: Some(v), op: IrOp::DenormFlushF32, args: vec![x], offset: i.offset };
            hoist.push((b, (at + 1).max(phis), inst));
            v
        });
        alias.insert(r, fx);
    }
    if alias.is_empty() {
        return;
    }
    func.values.extend(hoist.iter().map(|_| Ty::F32));
    hoist.sort_by_key(|(b, at, _)| (*b, std::cmp::Reverse(*at)));
    for (b, at, inst) in hoist {
        func.blocks[b].insts.insert(at, inst);
    }
    func.map_all_uses(|mut v| {
        while let Some(&n) = alias.get(&v) {
            v = n;
        }
        v
    });
    func.dce();
}
