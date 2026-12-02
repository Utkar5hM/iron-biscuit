//! Graphics-stage resolution on structured SSA (spec 15 §3), around the wave lowering of [`crate::wave64`].
//!
//! [`resolve_pixel`] runs after EXEC scalarization and turns the frontend's symbolic pixel-shader ops into what the
//! emitter prints: a `v_interp_p1_f32` / `v_interp_p2_f32` pair over one entry barycentric pair becomes one
//! interpolated input read ([`IrOp::Attr`]), and `v_sub_f32` over two quad fetches of one value becomes a derivative
//! ([`IrOp::Deriv`]). [`finish`] runs on the lowered function: it drops exports proven dead, refuses a live `exp prim`
//! and any path that exports a target twice or after the `done` of its class, and checks tessellation-control LDS.
//! Whatever does not match exactly is refused; nothing is approximated.

use crate::cfg;
use crate::config::{LiftConfig, LiftError, Stage};
use crate::ir::{AttrMode, Builtin, DerivKind, Function, Inst, IntCmp, IrOp, Terminator, Ty, Value};
use crate::passes::split_const;
use crate::wave64::fold_consts;
use biscuit_isa::ExpTarget;
use std::collections::BTreeSet;

type Defs = [Option<(usize, usize)>];
/// One planned rewrite: block, index, replacement op and arguments, instructions to insert before.
type Patch = (usize, usize, IrOp, Vec<Value>, Vec<Inst>);

fn is_true(func: &Function, defs: &Defs, v: Value) -> bool {
    func.ty(v) == Ty::Bool && func.const_of(defs, v) == Some(1)
}

/// Two lane predicates that are the same bit: one value, two constant-true bits, or two tests of one mask.
fn same_pred(func: &Function, defs: &Defs, a: Value, b: Value) -> bool {
    if a == b || (is_true(func, defs, a) && is_true(func, defs, b)) {
        return true;
    }
    match (func.def_inst(defs, a), func.def_inst(defs, b)) {
        (Some(x), Some(y)) => x.op == IrOp::LaneActive && y.op == IrOp::LaneActive && x.args == y.args,
        _ => false,
    }
}

/// `v` behind bitcasts.
fn raw(func: &Function, defs: &Defs, mut v: Value) -> Value {
    while let Some(d) = func.def_inst(defs, v).filter(|d| d.op == IrOp::Bitcast) {
        v = d.args[0];
    }
    v
}

/// The quad fetch feeding one operand of a subtraction: `(permutation, fetched value, flushed)`. The operand may sit
/// behind bitcasts, a denormal flush and VGPR writes whose predicate is constant-true; the fetch itself must run in
/// whole-quad mode (constant-true predicate), since only then are all four lanes of the quad computing the value.
fn quad_fetch(func: &Function, defs: &Defs, mut v: Value) -> Option<([u8; 4], Value, bool)> {
    let mut flushed = false;
    for _ in 0..16 {
        let d = func.def_inst(defs, v)?;
        match d.op {
            IrOp::Bitcast => v = d.args[0],
            IrOp::DenormFlushF32 => (v, flushed) = (d.args[0], true),
            IrOp::Select if is_true(func, defs, d.args[0]) => v = d.args[1],
            IrOp::QuadFetch(perm) if is_true(func, defs, d.args[1]) => {
                return Some((perm, raw(func, defs, d.args[0]), flushed));
            }
            _ => return None,
        }
    }
    None
}

/// Derivative of `fetch(A) - fetch(B)`, and whether it is negated (spec 15 §3 table).
fn deriv_of(a: [u8; 4], b: [u8; 4]) -> Option<(DerivKind, bool)> {
    const TABLE: [([u8; 4], [u8; 4], DerivKind); 4] = [
        ([1, 1, 3, 3], [0, 0, 2, 2], DerivKind::DxFine),
        ([2, 3, 2, 3], [0, 1, 0, 1], DerivKind::DyFine),
        ([1, 1, 1, 1], [0, 0, 0, 0], DerivKind::DxCoarse),
        ([2, 2, 2, 2], [0, 0, 0, 0], DerivKind::DyCoarse),
    ];
    TABLE.iter().find_map(|(x, y, k)| {
        if (a, b) == (*x, *y) {
            Some((*k, false))
        } else if (a, b) == (*y, *x) {
            Some((*k, true))
        } else {
            None
        }
    })
}

/// Pairs `v_interp_p1/p2_f32` and recognises derivative patterns (pixel stage only; a no-op elsewhere).
pub fn resolve_pixel(func: &mut Function, cfg: &LiftConfig) -> Result<(), LiftError> {
    if cfg.stage != Stage::Fragment {
        return Ok(());
    }
    let defs = func.defs();
    // Instructions reading each value.
    let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); func.values.len()];
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, i) in b.insts.iter().enumerate() {
            for a in &i.args {
                users[a.index()].push((bi, ii));
            }
        }
    }
    let mut plan: Vec<Patch> = Vec::new();
    // (block, index, value): the else-arm of a `p2`'s VGPR write, re-pointed past its `p1`.
    let mut skips: Vec<(usize, usize, Value)> = Vec::new();
    let mut fresh = func.values.len() as u32;
    let mut new_tys = Vec::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, i) in b.insts.iter().enumerate() {
            match i.op {
                IrOp::InterpP2 { attr, chan } => {
                    let refuse = LiftError::UnsupportedOp { offset: i.offset, op: "v_interp_p2_f32" };
                    let (x, j, act) = (i.args[0], i.args[1], i.args[2]);
                    // The `p1` result, directly or through its own EXEC-predicated VGPR write under the same bit.
                    let write = func.def_inst(&defs, x).filter(|d| d.op == IrOp::Select);
                    let p1 = match write {
                        Some(d) if same_pred(func, &defs, d.args[0], act) => func.def_inst(&defs, d.args[1]),
                        _ => func.def_inst(&defs, x),
                    };
                    let Some(p1) = p1.filter(|d| d.op == IrOp::InterpP1 { attr, chan }) else {
                        return Err(refuse);
                    };
                    // The `p1` value feeds only this `p2`: it is read by its own VGPR write, which is read by this
                    // `p2` and by the else-arm of this `p2`'s VGPR write under the same bit. That arm is the value a
                    // lane outside EXEC keeps, i.e. the register before the pair: it is re-pointed there, which
                    // leaves the marker dead.
                    let (Some(p1v), Some(p2v)) = (p1.result, i.result) else { return Err(refuse) };
                    let only = |v: Value, at: (usize, usize)| users[v.index()].iter().all(|u| *u == at);
                    match write {
                        Some(w) if w.args[1] == p1v => {
                            let Some(at) = defs[x.index()] else { return Err(refuse) };
                            if !only(p1v, at) {
                                return Err(refuse);
                            }
                            for &(ub, ui) in users[x.index()].iter().filter(|u| **u != (bi, ii)) {
                                let t = &func.blocks[ub].insts[ui];
                                let keeps = t.op == IrOp::Select
                                    && t.args[1] == p2v
                                    && t.args[2] == x
                                    && same_pred(func, &defs, t.args[0], act);
                                if !keeps {
                                    return Err(refuse);
                                }
                                skips.push((ub, ui, w.args[2]));
                            }
                        }
                        _ if only(p1v, (bi, ii)) => {}
                        _ => return Err(refuse),
                    }
                    let bary = |v: Value| match func.def_inst(&defs, v).map(|d| &d.op) {
                        Some(IrOp::Builtin(Builtin::Bary(mode, axis))) => Some((*mode, *axis)),
                        _ => None,
                    };
                    let mode = match (bary(p1.args[0]), bary(j)) {
                        (Some((m, 0)), Some((n, 1))) if m == n => m,
                        _ => return Err(refuse),
                    };
                    plan.push((bi, ii, IrOp::Attr { attr, chan, mode: AttrMode::Interp(mode) }, Vec::new(), Vec::new()));
                }
                IrOp::FSub => {
                    let (Some((pa, va, fa)), Some((pb, vb, fb))) =
                        (quad_fetch(func, &defs, i.args[0]), quad_fetch(func, &defs, i.args[1]))
                    else {
                        continue;
                    };
                    let Some((kind, neg)) = deriv_of(pa, pb).filter(|_| va == vb) else { continue };
                    let mut value = |ty: Ty| {
                        new_tys.push(ty);
                        fresh += 1;
                        Value(fresh - 1)
                    };
                    let mut pre = Vec::new();
                    let mut push = |op: IrOp, args: Vec<Value>, r: Value| {
                        pre.push(Inst { result: Some(r), op, args, offset: i.offset });
                        r
                    };
                    let mut x = if func.ty(va) == Ty::F32 { va } else { push(IrOp::Bitcast, vec![va], value(Ty::F32)) };
                    if fa || fb {
                        x = push(IrOp::DenormFlushF32, vec![x], value(Ty::F32));
                    }
                    if neg {
                        let d = push(IrOp::Deriv(kind), vec![x], value(Ty::F32));
                        plan.push((bi, ii, IrOp::FNeg, vec![d], pre));
                    } else {
                        plan.push((bi, ii, IrOp::Deriv(kind), vec![x], pre));
                    }
                }
                _ => {}
            }
        }
    }
    func.values.extend(new_tys);
    for (bi, ii, old) in skips {
        func.blocks[bi].insts[ii].args[2] = old;
    }
    for (bi, ii, op, args, pre) in plan.into_iter().rev() {
        let insts = &mut func.blocks[bi].insts;
        insts[ii].op = op;
        insts[ii].args = args;
        insts.splice(ii..ii, pre);
    }
    func.dce();
    keep_written_over_bary(func);
    for i in func.blocks.iter().flat_map(|b| &b.insts) {
        match i.op {
            // A `p1` whose value reaches anything but its `p2`, and a barycentric read as a number.
            IrOp::InterpP1 { .. } => return Err(LiftError::UnsupportedOp { offset: i.offset, op: "v_interp_p1_f32" }),
            IrOp::QuadFetch(_) => {
                return Err(LiftError::UnsupportedGraphicsWaveOp { offset: i.offset, op: "dpp quad_perm" });
            }
            _ => {}
        }
    }
    Ok(())
}

/// Drops the else-arms no lane can take or observe, so the values they name (a resolved quad fetch, a barycentric)
/// go dead:
/// - a VGPR write under a constant-true lane bit (whole-quad mode after `s_wqm`) keeps nothing of the old register;
/// - a VGPR write over an entry barycentric register under the EXEC bit (`v_interp_p1_f32 v0, v0, ..` or any later
///   reuse of `v0` / `v1`) keeps the barycentric only on a lane outside EXEC, which in a pixel shader is a helper lane.
///   No host can read a barycentric as a number, and only a quad derivative could observe a helper lane's register,
///   which the host computes over every lane (spec 15 §3): the helper lane keeps the written value, as the host's own
///   helper invocation does. A barycentric selected by a guest condition (not a lane bit) is left alone and refused.
fn keep_written_over_bary(func: &mut Function) {
    let defs = func.defs();
    let mut fix = Vec::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, i) in b.insts.iter().enumerate() {
            if i.op != IrOp::Select {
                continue;
            }
            // The lane's EXEC bit: a mask test, or the launch bit `!HelperInvocation`.
            let lane = match func.def_inst(&defs, i.args[0]) {
                Some(d) if d.op == IrOp::LaneActive => true,
                Some(d) if d.op == IrOp::LogicalNot => matches!(
                    func.def_inst(&defs, d.args[0]).map(|h| &h.op),
                    Some(IrOp::Builtin(Builtin::HelperInvocation))
                ),
                _ => false,
            };
            let bary = matches!(
                func.def_inst(&defs, raw(func, &defs, i.args[2])).map(|d| &d.op),
                Some(IrOp::Builtin(Builtin::Bary(..)))
            );
            if ((lane && bary) || is_true(func, &defs, i.args[0])) && func.ty(i.args[1]) == func.ty(i.args[2]) {
                fix.push((bi, ii));
            }
        }
    }
    for (bi, ii) in fix {
        let i = &mut func.blocks[bi].insts[ii];
        i.args[2] = i.args[1];
    }
    func.dce();
}

/// Export class sharing one `done` (positions, parameters, pixel outputs, primitives).
const fn class(t: ExpTarget) -> u8 {
    match t {
        ExpTarget::Pos(_) => 0,
        ExpTarget::Param(_) => 1,
        ExpTarget::Mrt(_) | ExpTarget::Mrtz | ExpTarget::Null => 2,
        ExpTarget::Prim => 3,
    }
}

/// Successors of `b` a constant branch condition does not rule out.
fn live_succs(func: &Function, consts: &[Option<u64>], b: usize) -> Vec<usize> {
    match &func.blocks[b].term {
        Terminator::CondBranch { cond, t, f } => match consts[cond.index()] {
            Some(0) => vec![f.index()],
            Some(_) => vec![t.index()],
            None => vec![t.index(), f.index()],
        },
        t => t.succs().iter().map(|s| s.index()).collect(),
    }
}

/// Removes exports that cannot run (unreachable under the folded constants, or a constant-false predicate: the NGG
/// primitive part of a one-vertex wave), refuses a live `exp prim`, then refuses every export whose target may
/// already have been exported on some path, or whose class may already be `done`. A valid-mask export under a
/// constant-false predicate is kept: it is a kill of every lane, and still has to demote.
fn exports(func: &mut Function, cfg: &LiftConfig) -> Result<(), LiftError> {
    if !func.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op, IrOp::Export(_))) {
        return Ok(());
    }
    let consts = fold_consts(func);
    let n = func.blocks.len();
    let succs: Vec<Vec<usize>> = (0..n).map(|b| live_succs(func, &consts, b)).collect();
    let mut live = vec![false; n];
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        if !std::mem::replace(&mut live[b], true) {
            work.extend(&succs[b]);
        }
    }
    for (b, block) in func.blocks.iter_mut().enumerate() {
        let alive = live[b];
        block.insts.retain(|i| {
            let off = i.args.last().is_some_and(|p| consts[p.index()] == Some(0));
            !matches!(i.op, IrOp::Export(e) if !alive || (off && !e.vm))
        });
    }
    let vertex = matches!(cfg.stage, Stage::Vertex | Stage::TessEval);
    let defs = func.defs();
    // Per block: targets exported (bit = raw target), classes done, and `vm` export predicates seen on reaching paths.
    let step = |b: usize, mut seen: u64, mut done: u8, mut vm_preds: Vec<Value>, check: bool| -> Result<(u64, u8, Vec<Value>), LiftError> {
        for i in &func.blocks[b].insts {
            let IrOp::Export(e) = i.op else { continue };
            let (bit, c) = (1u64 << e.target.raw(), 1u8 << class(e.target));
            if check {
                if vertex && e.target == ExpTarget::Prim {
                    return Err(LiftError::UnsupportedOp { offset: i.offset, op: "exp prim" });
                }
                if seen & bit != 0 || done & c != 0 {
                    return Err(LiftError::UnsupportedOp { offset: i.offset, op: "repeated export or export after done" });
                }
            }
            if e.vm {
                if let Some(&pred) = i.args.last() {
                    if check && vm_preds.iter().any(|&prev| !same_pred(func, &defs, prev, pred)) {
                        return Err(LiftError::UnsupportedOp { offset: i.offset, op: "changing vm export mask" });
                    }
                    if !vm_preds.iter().any(|&prev| same_pred(func, &defs, prev, pred)) {
                        vm_preds.push(pred);
                    }
                }
            }
            seen |= bit;
            if e.done {
                done |= c;
            }
        }
        Ok((seen, done, vm_preds))
    };
    let order = cfg::rpo(&succs, 0);
    let mut out: Vec<(u64, u8, Vec<Value>)> = vec![(0u64, 0u8, Vec::new()); n];
    let mut inn: Vec<(u64, u8, Vec<Value>)> = vec![(0u64, 0u8, Vec::new()); n];
    loop {
        let mut changed = false;
        for &b in &order {
            let o = step(b, inn[b].0, inn[b].1, inn[b].2.clone(), false)?;
            if o != out[b] {
                out[b] = o;
                changed = true;
            }
            for &s in &succs[b] {
                let mut merged_preds = inn[s].2.clone();
                for &p in &out[b].2 {
                    if !merged_preds.iter().any(|&prev| same_pred(func, &defs, prev, p)) {
                        merged_preds.push(p);
                    }
                }
                let merged = (inn[s].0 | out[b].0, inn[s].1 | out[b].1, merged_preds);
                if merged != inn[s] {
                    inn[s] = merged;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for &b in &order {
        step(b, inn[b].0, inn[b].1, inn[b].2.clone(), true)?;
    }
    Ok(())
}

/// An LDS address as `(non-constant root, constant byte offset)`.
type Key = (Option<Value>, u64);

/// Tessellation-control LDS (one patch's shared region, a `Patch` output): no atomics; `s_barrier` only at the
/// entry's straight-line top level; on every path an `s_barrier` separates a `ds_read` from each earlier `ds_write`,
/// unless the read is of an address this invocation itself wrote unconditionally since the last barrier. Then every
/// access is guarded to dword-aligned, in-range addresses (others read 0 or are dropped).
fn tcs_lds(func: &mut Function, cfg: &LiftConfig) -> Result<(), LiftError> {
    let lds = |i: &Inst| matches!(i.op, IrOp::LdsLoad | IrOp::LdsStore);
    let all = || func.blocks.iter().flat_map(|b| &b.insts);
    let Some(first) = all().find(|i| lds(i) || i.op == IrOp::Barrier) else { return Ok(()) };
    let bytes = cfg.abi.lds_bytes;
    if all().any(lds) && bytes.div_ceil(16).saturating_mul(4) > cfg.target.max_patch_components {
        let offset = all().find(|i| lds(i)).map_or(first.offset, |i| i.offset);
        return Err(LiftError::MissingCap { offset, cap: "maxTessellationControlPerPatchOutputComponents" });
    }
    let n = func.blocks.len();
    let (succs, preds) = (func.succs(), func.preds());
    let exits: Vec<usize> = (0..n).filter(|&b| succs[b].is_empty()).collect();
    let pdom = cfg::post_dominators(&succs, &preds, &exits);
    let nodes: Vec<usize> = (0..n).collect();
    let cyclic: BTreeSet<usize> = cfg::cyclic_sccs(&succs, &nodes, None).into_iter().flatten().collect();
    for (b, block) in func.blocks.iter().enumerate() {
        if let Some(i) = block.insts.iter().find(|i| i.op == IrOp::Barrier) {
            if !pdom.dominates(b, 0) || cyclic.contains(&b) {
                return Err(LiftError::DivergentBarrier { offset: i.offset });
            }
        }
    }
    let defs = func.defs();
    let key = |mut v: Value| -> Key {
        let mut off = 0u64;
        for _ in 0..16 {
            while let Some(d) = func.def_inst(&defs, v) {
                match d.op {
                    IrOp::Bitcast => v = d.args[0],
                    IrOp::Select if is_true(func, &defs, d.args[0]) => v = d.args[1],
                    _ => break,
                }
            }
            let (root, k) = split_const(func, &defs, v);
            off = off.wrapping_add(k);
            match root {
                None => return (None, off),
                Some(r) if r == v => return (Some(r), off),
                Some(r) => v = r,
            }
        }
        (Some(v), off)
    };
    // True when `r` is a small non-wrapping unsigned expression built from `InvocationId` (`r + off` cannot wrap `u32`,
    // so any constant address `< off` is provably disjoint from `r + off`, and each invocation owns a distinct slot).
    fn non_wrapping(func: &Function, defs: &Defs, mut r: Value, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        loop {
            match func.def_inst(defs, r) {
                Some(i) if i.op == IrOp::Builtin(Builtin::InvocationId) => return true,
                Some(i) if i.op == IrOp::Bitcast => r = i.args[0],
                Some(i) if i.op == IrOp::Select && is_true(func, defs, i.args[0]) => r = i.args[1],
                Some(i) if i.op == IrOp::Shl => {
                    let sh = func.const_of(defs, i.args[1]).or_else(|| {
                        let a = func.def_inst(defs, i.args[1]).filter(|x| x.op == IrOp::And)?;
                        Some(func.const_of(defs, a.args[0])? & func.const_of(defs, a.args[1])?)
                    });
                    return non_wrapping(func, defs, i.args[0], depth - 1) && sh.is_some_and(|s| s <= 4);
                }
                _ => return false,
            }
        }
    }
    let own_unique = |k: Key| -> bool { matches!(k, (Some(r), _) if non_wrapping(func, &defs, r, 8)) };
    // Per block: (a write since the last barrier on some path, invocation-unique addresses written on every path).
    let step = |b: usize, mut dirty: bool, mut own: BTreeSet<Key>, check: bool| {
        for i in &func.blocks[b].insts {
            match i.op {
                IrOp::Barrier => (dirty, own) = (false, BTreeSet::new()),
                IrOp::LdsStore => {
                    dirty = true;
                    let k = key(i.args[0]);
                    if i.args.last().is_some_and(|p| is_true(func, &defs, *p)) && own_unique(k) {
                        own.insert(k);
                    }
                }
                IrOp::LdsLoad if check && dirty && !own.contains(&key(i.args[0])) => {
                    return Err(LiftError::UnsupportedOp { offset: i.offset, op: "ds_read after ds_write without s_barrier" });
                }
                _ => {}
            }
        }
        Ok((dirty, own))
    };
    let order = cfg::rpo(&succs, 0);
    let mut out: Vec<Option<(bool, BTreeSet<Key>)>> = vec![None; n];
    let entry_of = |out: &[Option<(bool, BTreeSet<Key>)>], b: usize| {
        let mut state: Option<(bool, BTreeSet<Key>)> = None;
        for p in preds[b].iter().filter_map(|p| out[*p].as_ref()) {
            state = Some(match state {
                None => p.clone(),
                Some((d, own)) => (d || p.0, own.intersection(&p.1).copied().collect()),
            });
        }
        state.unwrap_or_default()
    };
    loop {
        let mut changed = false;
        for &b in &order {
            let (d, own) = entry_of(&out, b);
            let o = step(b, d, own, false)?;
            if out[b].as_ref() != Some(&o) {
                out[b] = Some(o);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for &b in &order {
        let (d, own) = entry_of(&out, b);
        step(b, d, own, true)?;
    }
    // Backward pass within each barrier phase: a later `ds_write` by another invocation in the same phase can race
    // with an earlier `ds_read` unless every store reachable in the phase writes only this invocation's own address.
    let mut after_in: Vec<BTreeSet<Option<Key>>> = vec![BTreeSet::new(); n];
    let mut after_out: Vec<BTreeSet<Option<Key>>> = vec![BTreeSet::new(); n];
    loop {
        let mut changed = false;
        for &b in order.iter().rev() {
            let mut st = BTreeSet::new();
            for &s in &succs[b] {
                st.extend(after_in[s].iter().copied());
            }
            if st != after_out[b] {
                after_out[b] = st.clone();
                changed = true;
            }
            for i in func.blocks[b].insts.iter().rev() {
                match i.op {
                    IrOp::Barrier => st.clear(),
                    IrOp::LdsStore => {
                        let k = i.args.last().is_some_and(|p| is_true(func, &defs, *p)).then(|| key(i.args[0]));
                        st.insert(k);
                    }
                    _ => {}
                }
            }
            if st != after_in[b] {
                after_in[b] = st;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let may_alias = |a: Key, b: Key| -> bool {
        match (a, b) {
            ((None, oa), (None, ob)) => oa == ob,
            ((None, oa), (Some(rb), ob)) if oa < ob && non_wrapping(func, &defs, rb, 8) => false,
            ((Some(ra), oa), (None, ob)) if ob < oa && non_wrapping(func, &defs, ra, 8) => false,
            _ => true,
        }
    };
    for &b in &order {
        let mut st = after_out[b].clone();
        for i in func.blocks[b].insts.iter().rev() {
            match i.op {
                IrOp::Barrier => st.clear(),
                IrOp::LdsStore => {
                    let k = i.args.last().is_some_and(|p| is_true(func, &defs, *p)).then(|| key(i.args[0]));
                    st.insert(k);
                }
                IrOp::LdsLoad => {
                    let k = key(i.args[0]);
                    if st.iter().any(|s| match s {
                        None => true,
                        Some(sk) => !(own_unique(k) && *sk == k) && may_alias(k, *sk),
                    }) {
                        return Err(LiftError::UnsupportedOp { offset: i.offset, op: "ds_read before ds_write without s_barrier" });
                    }
                }
                _ => {}
            }
        }
    }
    // Guards: `addr % 4 == 0 && addr + 4 <= bytes`.
    for b in 0..n {
        let insts = std::mem::take(&mut func.blocks[b].insts);
        let mut new = Vec::with_capacity(insts.len());
        for mut i in insts {
            if lds(&i) {
                let (addr, last, offset) = (i.args[0], i.args.len() - 1, i.offset);
                let mut op = |func: &mut Function, op: IrOp, args: Vec<Value>, ty: Ty| {
                    let r = func.new_value(ty);
                    new.push(Inst { result: Some(r), op, args, offset });
                    r
                };
                let three = op(func, IrOp::Const(3), Vec::new(), Ty::U32);
                let zero = op(func, IrOp::Const(0), Vec::new(), Ty::U32);
                let top = op(func, IrOp::Const(u64::from(bytes.saturating_sub(4))), Vec::new(), Ty::U32);
                let fits = op(func, IrOp::Const(u64::from(bytes >= 4)), Vec::new(), Ty::Bool);
                let low = op(func, IrOp::And, vec![addr, three], Ty::U32);
                let aligned = op(func, IrOp::ICmp(IntCmp::Eq), vec![low, zero], Ty::Bool);
                let inside = op(func, IrOp::ICmp(IntCmp::ULe), vec![addr, top], Ty::Bool);
                let ok = op(func, IrOp::LogicalAnd, vec![aligned, inside], Ty::Bool);
                let ok = op(func, IrOp::LogicalAnd, vec![ok, fits], Ty::Bool);
                let guarded = op(func, IrOp::LogicalAnd, vec![i.args[last], ok], Ty::Bool);
                i.args[last] = guarded;
            }
            new.push(i);
        }
        func.blocks[b].insts = new;
    }
    Ok(())
}

/// Final graphics checks on the lowered function (see the module comment).
pub fn finish(func: &mut Function, cfg: &LiftConfig) -> Result<(), LiftError> {
    exports(func, cfg)?;
    if cfg.stage == Stage::TessControl {
        tcs_lds(func, cfg)?;
    }
    Ok(())
}
