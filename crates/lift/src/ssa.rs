//! SSA construction (Braun et al., "Simple and Efficient Construction of SSA Form", CC 2013), SSA destruction into
//! register form, wave-uniformity analysis and register liveness (spec 02 inv 6: SSA twice).

use crate::cfg;
use crate::ir::{BlockId, Builtin, Function, Inst, IrOp, Terminator, Ty, Value, Var, VarKind};
use std::collections::HashMap;

struct PhiData {
    block: usize,
    args: Vec<Value>,
    users: Vec<Value>,
    live: bool,
}

struct Braun<'f> {
    func: &'f mut Function,
    preds: Vec<Vec<usize>>,
    sealed: Vec<bool>,
    filled: Vec<bool>,
    defs: HashMap<(Var, usize), Value>,
    incomplete: Vec<Vec<(Var, Value)>>,
    phis: HashMap<Value, PhiData>,
    phi_order: Vec<Value>,
    alias: HashMap<Value, Value>,
    undefs: Vec<(Ty, Value)>,
}

impl Braun<'_> {
    fn resolve(&self, mut v: Value) -> Value {
        while let Some(&n) = self.alias.get(&v) {
            v = n;
        }
        v
    }

    fn undef(&mut self, ty: Ty) -> Value {
        if let Some(&(_, v)) = self.undefs.iter().find(|(t, _)| *t == ty) {
            return v;
        }
        let v = self.func.new_value(ty);
        self.undefs.push((ty, v));
        v
    }

    fn new_phi(&mut self, block: usize, var: Var) -> Value {
        let ty = self.func.vars[var.index()].ty;
        let v = self.func.new_value(ty);
        self.phis.insert(v, PhiData { block, args: Vec::new(), users: Vec::new(), live: true });
        self.phi_order.push(v);
        v
    }

    fn read(&mut self, var: Var, block: usize) -> Value {
        let mut chain = Vec::new();
        let mut cur = block;
        let val = loop {
            if let Some(&v) = self.defs.get(&(var, cur)) {
                break self.resolve(v);
            }
            if self.sealed[cur] && self.preds[cur].len() == 1 {
                chain.push(cur);
                cur = self.preds[cur][0];
                if chain.len() > self.preds.len() {
                    break self.read_multi(var, cur);
                }
                continue;
            }
            break self.read_multi(var, cur);
        };
        for c in chain {
            self.defs.insert((var, c), val);
        }
        val
    }

    fn read_multi(&mut self, var: Var, block: usize) -> Value {
        let val = if !self.sealed[block] {
            let phi = self.new_phi(block, var);
            self.incomplete[block].push((var, phi));
            phi
        } else if self.preds[block].is_empty() {
            let ty = self.func.vars[var.index()].ty;
            self.undef(ty)
        } else if self.preds[block].len() == 1 {
            let p = self.preds[block][0];
            self.read(var, p)
        } else {
            let phi = self.new_phi(block, var);
            self.defs.insert((var, block), phi);
            self.add_operands(var, phi)
        };
        self.defs.insert((var, block), val);
        val
    }

    fn add_operands(&mut self, var: Var, phi: Value) -> Value {
        let block = self.phis[&phi].block;
        for p in self.preds[block].clone() {
            let a = self.read(var, p);
            if let Some(d) = self.phis.get_mut(&a) {
                d.users.push(phi);
            }
            if let Some(d) = self.phis.get_mut(&phi) {
                d.args.push(a);
            }
        }
        self.try_remove_trivial(phi)
    }

    fn try_remove_trivial(&mut self, phi: Value) -> Value {
        let args: Vec<Value> = self.phis[&phi].args.iter().map(|a| self.resolve(*a)).collect();
        let mut same = None;
        for a in args {
            if Some(a) == same || a == phi {
                continue;
            }
            if same.is_some() {
                return phi;
            }
            same = Some(a);
        }
        let same = match same {
            Some(s) => s,
            None => {
                let ty = self.func.ty(phi);
                self.undef(ty)
            }
        };
        self.alias.insert(phi, same);
        let users = match self.phis.get_mut(&phi) {
            Some(d) => {
                d.live = false;
                std::mem::take(&mut d.users)
            }
            None => Vec::new(),
        };
        for u in users {
            if u != phi && self.phis.get(&u).is_some_and(|d| d.live) {
                self.try_remove_trivial(u);
            }
        }
        same
    }

    fn seal(&mut self, block: usize) {
        for (var, phi) in std::mem::take(&mut self.incomplete[block]) {
            self.add_operands(var, phi);
        }
        self.sealed[block] = true;
    }
}

/// Converts register form to SSA form: removes every [`IrOp::LoadVar`] / [`IrOp::StoreVar`] and inserts minimal phis.
/// Reads with no reaching definition become [`IrOp::Undef`]. Unreachable blocks must already be removed
/// ([`Function::normalize`]).
pub fn construct(func: &mut Function) {
    let preds = func.preds();
    let n = func.blocks.len();
    let order = cfg::rpo(&func.succs(), 0);
    let mut st = Braun {
        func,
        sealed: vec![false; n],
        filled: vec![false; n],
        defs: HashMap::new(),
        incomplete: vec![Vec::new(); n],
        phis: HashMap::new(),
        phi_order: Vec::new(),
        alias: HashMap::new(),
        undefs: Vec::new(),
        preds,
    };
    for b in 0..n {
        if st.preds[b].is_empty() {
            st.sealed[b] = true;
        }
    }
    for &b in &order {
        let insts = std::mem::take(&mut st.func.blocks[b].insts);
        let mut kept = Vec::with_capacity(insts.len());
        for inst in insts {
            match inst.op {
                IrOp::LoadVar(var) => {
                    let v = st.read(var, b);
                    if let Some(r) = inst.result {
                        st.alias.insert(r, v);
                    }
                }
                IrOp::StoreVar(var) => {
                    let v = st.resolve(inst.args[0]);
                    st.defs.insert((var, b), v);
                }
                _ => kept.push(inst),
            }
        }
        st.func.blocks[b].insts = kept;
        st.filled[b] = true;
        let succs: Vec<usize> = st.func.blocks[b].term.succs().iter().map(|s| s.index()).collect();
        for s in succs {
            if !st.sealed[s] && st.preds[s].iter().all(|p| st.filled[*p]) {
                st.seal(s);
            }
        }
    }
    for b in 0..n {
        if !st.sealed[b] {
            st.seal(b);
        }
    }
    let mut heads: Vec<Vec<Inst>> = vec![Vec::new(); n];
    for &phi in &st.phi_order {
        let d = &st.phis[&phi];
        if d.live {
            let args = d.args.iter().map(|a| st.resolve(*a)).collect();
            let preds = st.preds[d.block].iter().map(|p| BlockId(*p as u32)).collect();
            heads[d.block].push(Inst { result: Some(phi), op: IrOp::Phi(preds), args, offset: 0 });
        }
    }
    for &(_, v) in &st.undefs {
        heads[0].insert(0, Inst { result: Some(v), op: IrOp::Undef, args: Vec::new(), offset: 0 });
    }
    let alias = std::mem::take(&mut st.alias);
    let resolve = |mut v: Value| {
        while let Some(&n) = alias.get(&v) {
            v = n;
        }
        v
    };
    for (b, head) in heads.into_iter().enumerate() {
        let body = std::mem::take(&mut st.func.blocks[b].insts);
        st.func.blocks[b].insts = head;
        st.func.blocks[b].insts.extend(body);
    }
    st.func.map_all_uses(resolve);
}

/// Converts SSA form back to register form so the CFG can be rewritten freely: each phi becomes a variable written
/// at the end of every predecessor, and every value used outside its defining block goes through a variable
/// (constants and undefs are rematerialised instead).
pub fn destruct(func: &mut Function) {
    let uniform = uniformity(func);
    let defs = func.defs();
    let n = func.blocks.len();
    // Phi variables.
    let mut phi_stores: Vec<Vec<(Var, Value)>> = vec![Vec::new(); n];
    for b in 0..n {
        for i in 0..func.blocks[b].insts.len() {
            let inst = &func.blocks[b].insts[i];
            let (IrOp::Phi(preds), Some(r)) = (&inst.op, inst.result) else {
                continue;
            };
            let (preds, args) = (preds.clone(), inst.args.clone());
            let var = func.new_var(func.ty(r), uniform[r.index()], VarKind::Temp);
            for (p, a) in preds.iter().zip(args) {
                phi_stores[p.index()].push((var, a));
            }
            func.blocks[b].insts[i] = Inst { result: Some(r), op: IrOp::LoadVar(var), args: Vec::new(), offset: 0 };
        }
    }
    for (b, stores) in phi_stores.into_iter().enumerate() {
        for (var, a) in stores {
            func.blocks[b].insts.push(Inst { result: None, op: IrOp::StoreVar(var), args: vec![a], offset: 0 });
        }
    }
    // Cross-block values.
    let def_block: Vec<Option<usize>> = {
        let defs = func.defs();
        defs.iter().map(|d| d.map(|(b, _)| b)).collect()
    };
    let mut demoted: HashMap<Value, Var> = HashMap::new();
    let mut remat: HashMap<Value, IrOp> = HashMap::new();
    let mut needs = Vec::new();
    for (b, block) in func.blocks.iter().enumerate() {
        let uses = block.insts.iter().flat_map(|i| i.args.iter().copied()).chain(block.term.uses());
        for v in uses {
            if def_block[v.index()].is_some_and(|d| d != b) {
                needs.push(v);
            }
        }
    }
    needs.sort();
    needs.dedup();
    for v in needs {
        match func.def_inst(&defs, v).map(|i| &i.op) {
            Some(op @ (IrOp::Const(_) | IrOp::Undef)) => {
                remat.insert(v, op.clone());
            }
            _ => {
                let var = func.new_var(func.ty(v), uniform[v.index()], VarKind::Temp);
                demoted.insert(v, var);
            }
        }
    }
    for b in 0..n {
        let insts = std::mem::take(&mut func.blocks[b].insts);
        let mut out = Vec::with_capacity(insts.len());
        let mut local: HashMap<Value, Value> = HashMap::new();
        let fetch = |func: &mut Function, out: &mut Vec<Inst>, local: &mut HashMap<Value, Value>, v: Value| {
            if def_block[v.index()].is_none_or(|d| d == b) {
                return v;
            }
            if let Some(&l) = local.get(&v) {
                return l;
            }
            let nv = func.new_value(func.ty(v));
            let op = match demoted.get(&v) {
                Some(&var) => IrOp::LoadVar(var),
                None => remat.get(&v).cloned().unwrap_or(IrOp::Undef),
            };
            out.push(Inst { result: Some(nv), op, args: Vec::new(), offset: 0 });
            local.insert(v, nv);
            nv
        };
        for mut inst in insts {
            for a in &mut inst.args {
                *a = fetch(func, &mut out, &mut local, *a);
            }
            let r = inst.result;
            out.push(inst);
            if let Some(r) = r {
                if let Some(&var) = demoted.get(&r) {
                    out.push(Inst { result: None, op: IrOp::StoreVar(var), args: vec![r], offset: 0 });
                }
            }
        }
        let mut term = func.blocks[b].term.clone();
        if let Some(v) = term.uses() {
            let nv = fetch(func, &mut out, &mut local, v);
            term.map_uses(|_| nv);
        }
        func.blocks[b].insts = out;
        func.blocks[b].term = term;
    }
}

/// Wave-uniformity of every value (true = the same for all lanes of a guest wave), to a fixed point over phis.
pub fn uniformity(func: &Function) -> Vec<bool> {
    uniformity_forced(func, &[])
}

/// [`uniformity`] with the values marked in `forced` held lane-varying (sync / temporal divergence a caller found).
pub fn uniformity_forced(func: &Function, forced: &[bool]) -> Vec<bool> {
    let mut uni: Vec<bool> = (0..func.values.len()).map(|v| !forced.get(v).copied().unwrap_or(false)).collect();
    loop {
        let mut changed = false;
        for b in &func.blocks {
            for inst in &b.insts {
                let Some(r) = inst.result else { continue };
                let all_args = inst.args.iter().all(|a| uni[a.index()]);
                let u = match &inst.op {
                    IrOp::LoadVar(v) => func.vars[v.index()].uniform,
                    IrOp::Builtin(b) => matches!(
                        b,
                        Builtin::GuestWaveId | Builtin::InitialExec | Builtin::WorkgroupId(_) | Builtin::SubgroupId
                    ),
                    IrOp::Ballot
                    | IrOp::Readlane
                    | IrOp::Readfirstlane
                    | IrOp::SgBallot
                    | IrOp::SgBroadcast
                    | IrOp::SgBroadcastFirst => true,
                    IrOp::LaneActive
                    | IrOp::Writelane
                    | IrOp::Mbcnt { .. }
                    | IrOp::Permlane { .. }
                    | IrOp::Bpermute
                    | IrOp::SgShuffle
                    | IrOp::Attr { .. }
                    | IrOp::QuadFetch(_)
                    | IrOp::Deriv(_) => false,
                    IrOp::Wqm => true,
                    op if op.is_predicated() => false,
                    _ => all_args,
                };
                if uni[r.index()] && !u {
                    uni[r.index()] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            return uni;
        }
    }
}

/// Peak number of simultaneously live lane-varying variables (register form), the twinned-VGPR shadow budget of
/// `Paired64` (spec 10 §5).
pub fn peak_varying_vars(func: &Function) -> u32 {
    let nv = func.vars.len();
    let n = func.blocks.len();
    let varying: Vec<bool> = func.vars.iter().map(|v| !v.uniform).collect();
    let words = nv.div_ceil(64);
    let mut uses = vec![vec![0u64; words]; n];
    let mut kills = vec![vec![0u64; words]; n];
    let set = |s: &mut [u64], i: usize| s[i / 64] |= 1 << (i % 64);
    let has = |s: &[u64], i: usize| s[i / 64] >> (i % 64) & 1 == 1;
    for (b, block) in func.blocks.iter().enumerate() {
        for inst in &block.insts {
            match inst.op {
                IrOp::LoadVar(v) if varying[v.index()] && !has(&kills[b], v.index()) => set(&mut uses[b], v.index()),
                IrOp::StoreVar(v) if varying[v.index()] => set(&mut kills[b], v.index()),
                _ => {}
            }
        }
    }
    let succs = func.succs();
    let mut live_in = vec![vec![0u64; words]; n];
    let mut live_out = vec![vec![0u64; words]; n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut out = vec![0u64; words];
            for &s in &succs[b] {
                for (o, i) in out.iter_mut().zip(&live_in[s]) {
                    *o |= *i;
                }
            }
            let inn: Vec<u64> = (0..words).map(|w| uses[b][w] | (out[w] & !kills[b][w])).collect();
            if inn != live_in[b] || out != live_out[b] {
                live_in[b] = inn;
                live_out[b] = out;
                changed = true;
            }
        }
    }
    let mut peak = 0;
    for (b, block) in func.blocks.iter().enumerate() {
        let mut live = live_out[b].clone();
        let count = |s: &[u64]| s.iter().map(|w| w.count_ones()).sum::<u32>();
        peak = peak.max(count(&live));
        for inst in block.insts.iter().rev() {
            match inst.op {
                IrOp::StoreVar(v) if varying[v.index()] => live[v.index() / 64] &= !(1 << (v.index() % 64)),
                IrOp::LoadVar(v) if varying[v.index()] => set(&mut live, v.index()),
                _ => {}
            }
            peak = peak.max(count(&live));
        }
    }
    peak
}

/// A branch or switch selector that may be undefined reveals a guest read of undeclared state. Possible-`Undef` taint
/// propagates through every instruction and phi input (all blocks are reachable after normalisation) to a fixed point,
/// so `ICmp(Undef, 0)` feeding a branch is caught. One exception: a direct `Undef` arm of a lane-varying select or phi
/// is the inactive-lane value of a predicated VGPR write (EXEC = 0 lanes keep it), never observed by the uniform
/// ballots that reach a branch; uniform (SGPR) selects and phis propagate every arm. Returns the first block whose
/// terminator reads a tainted value.
pub fn undefined_branch(func: &Function) -> Option<usize> {
    let uni = uniformity(func);
    let defs = func.defs();
    let undef = |v: Value| matches!(func.def_inst(&defs, v).map(|i| &i.op), Some(IrOp::Undef));
    let mut taint = vec![false; func.values.len()];
    loop {
        let mut changed = false;
        for inst in func.blocks.iter().flat_map(|b| &b.insts) {
            let Some(r) = inst.result else { continue };
            let merge_arms = match inst.op {
                IrOp::Select if !uni[r.index()] => 1,
                IrOp::Phi(_) if !uni[r.index()] => 0,
                _ => usize::MAX,
            };
            let t = inst.op == IrOp::Undef
                || inst.args.iter().enumerate().any(|(i, a)| taint[a.index()] && !(i >= merge_arms && undef(*a)));
            if t && !taint[r.index()] {
                taint[r.index()] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    func.blocks.iter().position(|b| {
        matches!(b.term, Terminator::CondBranch { .. } | Terminator::Switch { .. })
            && b.term.uses().is_some_and(|v| taint[v.index()])
    })
}
