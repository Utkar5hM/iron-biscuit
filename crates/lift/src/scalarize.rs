//! Pattern 0: per-lane EXEC / VCC scalarization for graphics Wave64 on hosts without `Native64` (`Mode::Single`,
//! one guest lane per invocation, the other 63 lanes invisible).
//!
//! A wave mask is only observable per lane when every consumer reads this lane's bit. Masks built bit-parallel from
//! `v_cmp` / `v_cmpx` / carry-out ballots (`v_add_co`, `v_sub_co`, `v_add_co_ci`, `v_div_scale`), the launch mask and
//! `s_and/or/xor/not` (including `s_*_saveexec` / `s_*_wrexec` and SGPR-pair round trips) get a per-lane Bool "bit"
//! (`Ballot(p)` is `p`, the launch mask is true, `And` is `LogicalAnd`, phis become Bool phis). Rewrites:
//! - `LaneActive(m)` becomes `bit(m)`; the ballots it read go dead.
//! - A uniform `any(E)` / `none(E)` branch (`s_cbranch_execz` / `_execnz`, `_vccz` / `_vccnz`) becomes a per-lane
//!   branch on `bit(E)` when that is exact: the skip edge targets the branch's immediate post-dominator `S`, the guarded
//!   region `R` only leaves through `S`, every memory op in `R` is predicated by a mask implying `E`, `R` holds no
//!   implicit-derivative sample or unpredicated side effect, and every value `R` hands to `S` equals the skip-edge
//!   value on lanes outside `E` (EXEC-predicated VGPR writes, masks implying `E`). Loops are never scalarized.
//!
//! Anything else (a mask read as a number, `s_bcnt1`, `v_readlane`, `v_mbcnt`, a branch failing the region check)
//! keeps its ballot / launch-mask use and fails closed in wave lowering (`UnsupportedGraphicsWaveOp`).

use crate::cfg;
use crate::ir::{BlockId, Builtin, Function, Inst, IntCmp, IrOp, SampleLod, Terminator, Ty, Value};
use std::collections::{HashMap, HashSet};

/// A mask-domain node: one 64-bit value, or a 64-bit mask held as two SGPR halves `(lo, hi)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Node {
    V(Value),
    P(Value, Value),
}

/// How a node's lane bit is computed.
#[derive(Debug, Clone)]
enum Rule {
    Const(bool),
    /// Same bits as another node (`Bitcast`, `MakeU64(U64Lo x, U64Hi x)`).
    Same(Node),
    /// `Ballot(p)`: the existing per-lane Bool `p`.
    Lane(Value),
    Not(Node),
    And(Node, Node),
    Or(Node, Node),
    Xor(Node, Node),
    Select(Value, Node, Node),
    /// Bool phi in `block` over `preds`.
    Phi(usize, Vec<BlockId>, Vec<Node>),
}

impl Rule {
    fn deps(&self) -> Vec<Node> {
        match self {
            Self::Const(_) | Self::Lane(_) => Vec::new(),
            Self::Same(n) | Self::Not(n) => vec![*n],
            Self::And(a, b) | Self::Or(a, b) | Self::Xor(a, b) | Self::Select(_, a, b) => vec![*a, *b],
            Self::Phi(_, _, a) => a.clone(),
        }
    }
}

/// State of one implication proof ([`Sc::implies`]).
#[derive(Default)]
struct Proof {
    /// Nodes on the active recursion path.
    visiting: HashSet<Node>,
    /// Finished results per `(n, e)`.
    memo: HashMap<(Node, Node), bool>,
}

struct Sc<'a> {
    func: &'a Function,
    defs: Vec<Option<(usize, usize)>>,
    rules: HashMap<Node, Option<Rule>>,
    bad: HashSet<Node>,
    /// Materialized bits.
    bits: HashMap<Node, Value>,
    new_tys: Vec<Ty>,
    /// `(block, insert before original index, phi, inst)`.
    pending: Vec<(usize, usize, bool, Inst)>,
}

impl Sc<'_> {
    fn def(&self, v: Value) -> Option<&Inst> {
        self.func.def_inst(&self.defs, v)
    }

    fn wide(&self, v: Value) -> bool {
        self.func.ty(v).bits() == 64 && matches!(self.func.ty(v), Ty::U64 | Ty::I64 | Ty::Mask64)
    }

    fn rule(&self, n: Node) -> Option<Rule> {
        let const_bit = |k: u64| match k {
            0 => Some(Rule::Const(false)),
            u64::MAX => Some(Rule::Const(true)),
            _ => None,
        };
        match n {
            Node::V(v) => {
                if !self.wide(v) {
                    return None;
                }
                let d = self.def(v)?;
                let a = &d.args;
                match &d.op {
                    IrOp::Ballot => Some(Rule::Lane(a[0])),
                    IrOp::Builtin(Builtin::InitialExec) => Some(Rule::Const(true)),
                    IrOp::Const(k) => const_bit(*k),
                    IrOp::Bitcast if self.wide(a[0]) => Some(Rule::Same(Node::V(a[0]))),
                    IrOp::Not => Some(Rule::Not(Node::V(a[0]))),
                    IrOp::And => Some(Rule::And(Node::V(a[0]), Node::V(a[1]))),
                    IrOp::Or => Some(Rule::Or(Node::V(a[0]), Node::V(a[1]))),
                    IrOp::Xor => Some(Rule::Xor(Node::V(a[0]), Node::V(a[1]))),
                    IrOp::Select => Some(Rule::Select(a[0], Node::V(a[1]), Node::V(a[2]))),
                    IrOp::Phi(preds) => {
                        let (b, _) = self.defs[v.index()]?;
                        Some(Rule::Phi(b, preds.clone(), a.iter().map(|x| Node::V(*x)).collect()))
                    }
                    IrOp::MakeU64 => Some(Rule::Same(Node::P(a[0], a[1]))),
                    _ => None,
                }
            }
            Node::P(lo, hi) => {
                let (dl, dh) = (self.def(lo)?, self.def(hi)?);
                match (&dl.op, &dh.op) {
                    (IrOp::U64Lo, IrOp::U64Hi) if dl.args == dh.args => Some(Rule::Same(Node::V(dl.args[0]))),
                    (IrOp::Const(l), IrOp::Const(h)) => const_bit((l & 0xFFFF_FFFF) | (h << 32)),
                    (IrOp::Phi(pl), IrOp::Phi(ph)) if pl == ph && self.defs[lo.index()]?.0 == self.defs[hi.index()]?.0 => {
                        let (b, _) = self.defs[lo.index()]?;
                        let args = dl.args.iter().zip(&dh.args).map(|(l, h)| Node::P(*l, *h)).collect();
                        Some(Rule::Phi(b, pl.clone(), args))
                    }
                    (IrOp::Select, IrOp::Select)
                        if dl.args[0] == dh.args[0] && self.defs[lo.index()]?.0 == self.defs[hi.index()]?.0 =>
                    {
                        Some(Rule::Select(dl.args[0], Node::P(dl.args[1], dh.args[1]), Node::P(dl.args[2], dh.args[2])))
                    }
                    _ => None,
                }
            }
        }
    }

    /// Discovers every node `n` depends on, then marks the ones that cannot be computed (greatest fixed point).
    fn analyze(&mut self, n: Node) -> bool {
        let mut work = vec![n];
        let mut seen = Vec::new();
        while let Some(x) = work.pop() {
            if self.rules.contains_key(&x) {
                continue;
            }
            let r = self.rule(x);
            if let Some(r) = &r {
                work.extend(r.deps());
            }
            self.rules.insert(x, r);
            seen.push(x);
        }
        loop {
            let mut changed = false;
            for x in &seen {
                if self.bad.contains(x) {
                    continue;
                }
                let broken = match &self.rules[x] {
                    None => true,
                    Some(r) => r.deps().iter().any(|d| self.bad.contains(d)),
                };
                if broken {
                    self.bad.insert(*x);
                    changed = true;
                }
            }
            if !changed {
                return !self.bad.contains(&n);
            }
        }
    }

    fn canon(&self, mut n: Node) -> Node {
        for _ in 0..64 {
            match self.rules.get(&n) {
                Some(Some(Rule::Same(m))) => n = *m,
                _ => break,
            }
        }
        n
    }

    /// `bit(n)` implies `bit(e)` on every lane. A node on the active recursion path (a phi cycle) is not assumed
    /// proven: it answers `false` (conservative). Finished proofs are memoized per `(n, e)`, so a node reached again
    /// along another path (`And(x, x)`) reuses its real result instead of a stale "seen" answer.
    fn implies(&self, n: Node, e: Node, st: &mut Proof) -> bool {
        let (n, e) = (self.canon(n), self.canon(e));
        if n == e {
            return true;
        }
        if let Some(&r) = st.memo.get(&(n, e)) {
            return r;
        }
        if !st.visiting.insert(n) {
            return false;
        }
        let r = match self.rules.get(&n) {
            Some(Some(Rule::Const(false))) => true,
            Some(Some(Rule::Lane(p))) => self.implies_bool(*p, e, st),
            Some(Some(Rule::And(a, b))) => self.implies(*a, e, st) || self.implies(*b, e, st),
            Some(Some(Rule::Or(a, b) | Rule::Xor(a, b) | Rule::Select(_, a, b))) => {
                self.implies(*a, e, st) && self.implies(*b, e, st)
            }
            Some(Some(Rule::Phi(_, _, args))) => args.iter().all(|a| self.implies(*a, e, st)),
            _ => false,
        };
        st.visiting.remove(&n);
        st.memo.insert((n, e), r);
        r
    }

    /// The lane Bool `p` implies `bit(e)`.
    fn implies_bool(&self, p: Value, e: Node, st: &mut Proof) -> bool {
        if self.func.const_of(&self.defs, p) == Some(0) {
            return true;
        }
        let Some(d) = self.def(p) else { return false };
        match d.op {
            IrOp::LaneActive => self.implies(Node::V(d.args[0]), e, st),
            IrOp::LogicalAnd => self.implies_bool(d.args[0], e, st) || self.implies_bool(d.args[1], e, st),
            _ => false,
        }
    }

    fn new_value(&mut self, ty: Ty) -> Value {
        let v = Value((self.func.values.len() + self.new_tys.len()) as u32);
        self.new_tys.push(ty);
        v
    }

    /// Insertion point just after `v`'s definition (after the phis of its block).
    fn after(&self, v: Value) -> (usize, usize) {
        let Some((b, i)) = self.defs[v.index()] else { return (0, 0) };
        let phis = self.func.blocks[b].insts.iter().take_while(|x| matches!(x.op, IrOp::Phi(_))).count();
        (b, (i + 1).max(phis))
    }

    fn push(&mut self, at: (usize, usize), op: IrOp, args: Vec<Value>) -> Value {
        let r = self.new_value(Ty::Bool);
        self.pending.push((at.0, at.1, false, Inst { result: Some(r), op, args, offset: 0 }));
        r
    }

    /// Anchor of a computed node: the later definition among its own values.
    fn anchor(&self, n: Node) -> (usize, usize) {
        match n {
            Node::V(v) => self.after(v),
            Node::P(lo, hi) => self.after(lo).max(self.after(hi)),
        }
    }

    /// Emits (once) the Bool holding `bit(n)`; `n` must be analyzed and not bad.
    fn bit(&mut self, n: Node) -> Value {
        if let Some(&v) = self.bits.get(&n) {
            return v;
        }
        let rule = self.rules.get(&n).cloned().flatten();
        let at = self.anchor(n);
        let v = match rule {
            Some(Rule::Const(c)) => {
                let v = self.new_value(Ty::Bool);
                self.pending.push((0, 0, false, Inst { result: Some(v), op: IrOp::Const(u64::from(c)), args: vec![], offset: 0 }));
                v
            }
            Some(Rule::Lane(p)) => p,
            Some(Rule::Same(m)) => self.bit(m),
            Some(Rule::Not(a)) => {
                let a = self.bit(a);
                self.push(at, IrOp::LogicalNot, vec![a])
            }
            Some(Rule::And(a, b) | Rule::Or(a, b)) => {
                let op = if matches!(self.rules[&n], Some(Rule::And(..))) { IrOp::LogicalAnd } else { IrOp::LogicalOr };
                let (a, b) = (self.bit(a), self.bit(b));
                self.push(at, op, vec![a, b])
            }
            Some(Rule::Xor(a, b)) => {
                let (a, b) = (self.bit(a), self.bit(b));
                let nb = self.push(at, IrOp::LogicalNot, vec![b]);
                self.push(at, IrOp::Select, vec![a, nb, b])
            }
            Some(Rule::Select(c, a, b)) => {
                let (a, b) = (self.bit(a), self.bit(b));
                self.push(at, IrOp::Select, vec![c, a, b])
            }
            Some(Rule::Phi(block, preds, args)) => {
                let r = self.new_value(Ty::Bool);
                self.bits.insert(n, r);
                let args = args.iter().map(|a| self.bit(*a)).collect();
                self.pending.push((block, 0, true, Inst { result: Some(r), op: IrOp::Phi(preds), args, offset: 0 }));
                r
            }
            None => self.new_value(Ty::Bool),
        };
        self.bits.insert(n, v);
        v
    }

    /// `r` equals `s` on lanes outside `e` (the value region `R` hands its merge on the non-skip edge).
    fn keeps(&mut self, r: Value, s: Value, e: Node, region: &HashSet<usize>, seen: &mut HashSet<Value>) -> bool {
        if r == s || !seen.insert(r) {
            return true;
        }
        if self.wide(r) && self.wide(s) {
            let (nr, ns) = (Node::V(r), Node::V(s));
            if self.analyze(nr)
                && self.analyze(ns)
                && self.implies(nr, e, &mut Proof::default())
                && self.implies(ns, e, &mut Proof::default())
            {
                return true;
            }
        }
        let Some((b, _)) = self.defs[r.index()] else { return false };
        let Some(d) = self.def(r).cloned() else { return false };
        match d.op {
            IrOp::Select => {
                self.implies_bool(d.args[0], e, &mut Proof::default()) && self.keeps(d.args[2], s, e, region, seen)
            }
            IrOp::Phi(_) if region.contains(&b) => d.args.iter().all(|a| self.keeps(*a, s, e, region, seen)),
            _ => false,
        }
    }
}

/// `cond` as `(E, any)`: `any(E)` (`E != 0`) or `none(E)`.
fn mask_test(sc: &Sc<'_>, cond: Value) -> Option<(Value, bool)> {
    let d = sc.def(cond)?;
    match d.op {
        IrOp::LogicalNot => mask_test(sc, d.args[0]).map(|(e, any)| (e, !any)),
        IrOp::ICmp(c @ (IntCmp::Ne | IntCmp::Eq)) => {
            let (x, k) = (d.args[0], d.args[1]);
            (sc.func.const_of(&sc.defs, k) == Some(0) && sc.wide(x)).then_some((x, c == IntCmp::Ne))
        }
        _ => None,
    }
}

/// Region guarded by a branch from `a` whose skip edge goes to `s`: blocks reachable from `entry` without passing `s`.
fn region(succs: &[Vec<usize>], entry: usize, s: usize) -> HashSet<usize> {
    let mut r = HashSet::new();
    let mut work = vec![entry];
    while let Some(b) = work.pop() {
        if b == s || !r.insert(b) {
            continue;
        }
        work.extend(&succs[b]);
    }
    r
}

/// Applies Pattern 0 to `func` (graphics Wave64 lifted for a 32-wide host).
pub fn scalarize(func: &mut Function) {
    let succs = func.succs();
    let preds = func.preds();
    let exits: Vec<usize> = (0..func.blocks.len()).filter(|&b| succs[b].is_empty()).collect();
    let pdom = cfg::post_dominators(&succs, &preds, &exits);
    let mut ipdom = vec![None; func.blocks.len() + 1];
    for (p, ch) in pdom.children.iter().enumerate() {
        for &c in ch {
            ipdom[c] = Some(p);
        }
    }
    let defs = func.defs();
    let mut sc = Sc {
        func: &*func,
        defs,
        rules: HashMap::new(),
        bad: HashSet::new(),
        bits: HashMap::new(),
        new_tys: Vec::new(),
        pending: Vec::new(),
    };
    // Lane-local reads.
    let mut alias: HashMap<Value, Value> = HashMap::new();
    let mut actives = Vec::new();
    for b in &func.blocks {
        for i in &b.insts {
            if let (IrOp::LaneActive, Some(r)) = (&i.op, i.result) {
                actives.push((r, i.args[0]));
            }
        }
    }
    for (r, m) in actives {
        if sc.analyze(Node::V(m)) {
            let v = sc.bit(Node::V(m));
            alias.insert(r, v);
        }
    }
    // Exact per-lane branches (decided on the original IR).
    let mut conds: Vec<(usize, Value, bool)> = Vec::new();
    for (a, blk) in func.blocks.iter().enumerate() {
        let Terminator::CondBranch { cond, t, f } = blk.term else { continue };
        let Some((e, any)) = mask_test(&sc, cond) else { continue };
        let (enter, mut skip) = if any { (t.index(), f.index()) } else { (f.index(), t.index()) };
        // The skip edge may pass through empty single-predecessor blocks (critical-edge splits).
        let mut skip_pred = a;
        while let (true, Terminator::Branch(next), [_]) =
            (func.blocks[skip].insts.is_empty(), &func.blocks[skip].term, &preds[skip][..])
        {
            (skip_pred, skip) = (skip, next.index());
        }
        if enter == skip || ipdom[a] != Some(skip) || !sc.analyze(Node::V(e)) {
            continue;
        }
        let r = region(&succs, enter, skip);
        if r.contains(&a) || !r.iter().all(|&b| !succs[b].is_empty() && succs[b].iter().all(|s| *s == skip || r.contains(s))) {
            continue;
        }
        let en = Node::V(e);
        let ok_insts = r.iter().flat_map(|&b| &func.blocks[b].insts).all(|i| {
            let implicit = matches!(i.op, IrOp::ImageSampleOp(_, s) if matches!(s.lod, SampleLod::Implicit | SampleLod::Bias));
            if implicit {
                return false;
            }
            if i.op.is_predicated() {
                return i.args.last().is_some_and(|p| sc.implies_bool(*p, en, &mut Proof::default()));
            }
            !i.op.has_side_effects()
        });
        if !ok_insts {
            continue;
        }
        let ok_phis = func.blocks[skip].insts.iter().take_while(|i| matches!(i.op, IrOp::Phi(_))).all(|i| {
            let IrOp::Phi(ps) = &i.op else { return false };
            let Some(sv) = ps.iter().position(|p| p.index() == skip_pred).map(|k| i.args[k]) else { return false };
            ps.iter().zip(&i.args).filter(|(p, _)| r.contains(&p.index())).all(|(_, rv)| {
                let mut seen = HashSet::new();
                sc.keeps(*rv, sv, en, &r, &mut seen)
            })
        });
        if ok_phis {
            conds.push((a, e, any));
        }
    }
    let mut new_conds = Vec::new();
    for (a, e, any) in conds {
        let bit = sc.bit(Node::V(e));
        let c = if any {
            bit
        } else {
            let at = (a, func.blocks[a].insts.len());
            sc.push(at, IrOp::LogicalNot, vec![bit])
        };
        new_conds.push((a, c));
    }
    let (new_tys, pending) = (std::mem::take(&mut sc.new_tys), std::mem::take(&mut sc.pending));
    func.values.extend(new_tys);
    let mut per_block: HashMap<usize, Vec<(usize, bool, Inst)>> = HashMap::new();
    for (b, at, phi, inst) in pending {
        per_block.entry(b).or_default().push((at, phi, inst));
    }
    for (b, mut adds) in per_block {
        // Dependencies were emitted first; a stable sort by position keeps that order at equal positions.
        adds.sort_by_key(|(at, phi, _)| (!*phi, *at));
        let old = std::mem::take(&mut func.blocks[b].insts);
        let mut out = Vec::with_capacity(old.len() + adds.len());
        let mut it = adds.into_iter().peekable();
        while let Some((_, true, _)) = it.peek() {
            if let Some((_, _, i)) = it.next() {
                out.push(i);
            }
        }
        for (idx, inst) in old.into_iter().enumerate() {
            while it.peek().is_some_and(|(at, _, _)| *at <= idx) {
                if let Some((_, _, i)) = it.next() {
                    out.push(i);
                }
            }
            out.push(inst);
        }
        out.extend(it.map(|(_, _, i)| i));
        func.blocks[b].insts = out;
    }
    for (a, c) in new_conds {
        if let Terminator::CondBranch { cond, .. } = &mut func.blocks[a].term {
            *cond = c;
        }
    }
    func.map_all_uses(|mut v| {
        while let Some(&n) = alias.get(&v) {
            v = n;
        }
        v
    });
    func.dce();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::BlockId;

    fn sc(func: &Function) -> Sc<'_> {
        Sc {
            func,
            defs: func.defs(),
            rules: HashMap::new(),
            bad: HashSet::new(),
            bits: HashMap::new(),
            new_tys: Vec::new(),
            pending: Vec::new(),
        }
    }

    /// Finding 6: a node reached twice (`And(x, x)`) or around a phi cycle is not taken as proven: `And(m1, m1)` does
    /// not imply `m2`, nor does a loop phi `x = phi(m1, And(x, x))`; `And(m2, m1)` still does.
    #[test]
    fn implication_revisit_is_not_proof() {
        let mut f = Function::new();
        let body = f.add_block();
        let mut b = f.at(Function::ENTRY);
        let (k, five) = (b.op(IrOp::PushLoad(0), &[], Ty::U32), b.u32(5));
        let p1 = b.icmp(IntCmp::ULt, k, five);
        let p2 = b.icmp(IntCmp::Eq, k, five);
        let m1 = b.op(IrOp::Ballot, &[p1], Ty::Mask64);
        let m2 = b.op(IrOp::Ballot, &[p2], Ty::Mask64);
        let twice = b.bin(IrOp::And, m1, m1);
        let both = b.bin(IrOp::And, m2, m1);
        b.term(Terminator::Branch(body));
        let phi = f.new_value(Ty::Mask64);
        let mut b = f.at(body);
        let next = b.bin(IrOp::And, phi, phi);
        b.term(Terminator::CondBranch { cond: p1, t: body, f: body });
        let phi_inst = Inst { result: Some(phi), op: IrOp::Phi(vec![BlockId(0), body]), args: vec![m1, next], offset: 0 };
        f.blocks[body.index()].insts.insert(0, phi_inst);
        let mut s = sc(&f);
        let e = Node::V(m2);
        for n in [twice, both, phi] {
            assert!(s.analyze(Node::V(n)), "{n:?} analyzable");
        }
        assert!(!s.implies(Node::V(twice), e, &mut Proof::default()), "And(m1, m1) must not imply m2");
        assert!(s.implies(Node::V(both), e, &mut Proof::default()), "And(m2, m1) implies m2");
        assert!(!s.implies(Node::V(phi), e, &mut Proof::default()), "phi(m1, And(phi, phi)) must not imply m2");
    }
}
