//! Pattern 0: per-lane EXEC / VCC scalarization for graphics stages (`Mode::Single`: one guest lane per invocation
//! at both wave widths, the other lanes invisible; spec 15 §3).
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
//!
//! Pixel stage (spec 15 §3): the launch bit is `!HelperInvocation`, and `s_wqm d, m` has the bit `true`. The hardware
//! bit is "some lane of my quad is in `m`", so the two differ only on quads with no lane in `m`. That is exact when
//! those lanes can never be observed again: every store, atomic and valid-mask export reachable after the `s_wqm` must
//! run under a mask that provably implies `m` (a launch mask narrowed by kills stays narrowed; one narrowed by control
//! flow is widened again, fails the proof and is refused), and an export without a valid mask needs `m` to be the
//! launch mask itself.

use crate::cfg;
use crate::config::{LiftConfig, LiftError, Stage};
use crate::ir::{BlockId, Builtin, Function, Inst, IntCmp, IrOp, Terminator, Ty, Value};
use biscuit_isa::ExpTarget;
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
    /// The pixel-stage launch mask: `!HelperInvocation`.
    Launch,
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
            Self::Const(_) | Self::Launch | Self::Lane(_) => Vec::new(),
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
    /// Guest mask width (32 or 64).
    width: u32,
    /// Pixel stage: the launch bit is `!HelperInvocation`.
    pixel: bool,
    /// The materialized launch bit.
    launch: Option<Value>,
    /// Materialized bits that are constants.
    known: HashMap<Value, bool>,
    /// The two constant bits, once materialized.
    consts: [Option<Value>; 2],
}

impl Sc<'_> {
    fn def(&self, v: Value) -> Option<&Inst> {
        self.func.def_inst(&self.defs, v)
    }

    /// True for an integer of the guest mask width (the only values that can be wave masks).
    fn wide(&self, v: Value) -> bool {
        match self.func.ty(v) {
            Ty::U64 | Ty::I64 | Ty::Mask64 => self.width == 64,
            Ty::U32 | Ty::I32 | Ty::Mask32 => self.width == 32,
            _ => false,
        }
    }

    fn rule(&self, n: Node) -> Option<Rule> {
        let ones = if self.width == 64 { u64::MAX } else { u64::from(u32::MAX) };
        let const_bit = |k: u64| match k {
            0 => Some(Rule::Const(false)),
            k if k == ones => Some(Rule::Const(true)),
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
                    IrOp::Builtin(Builtin::InitialExec) if self.pixel => Some(Rule::Launch),
                    IrOp::Builtin(Builtin::InitialExec) | IrOp::Wqm => Some(Rule::Const(true)),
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

    /// The constant bit `c` (one instruction per value, at the top of the entry block).
    fn konst(&mut self, c: bool) -> Value {
        if let Some(v) = self.consts[usize::from(c)] {
            return v;
        }
        let v = self.new_value(Ty::Bool);
        self.pending.push((0, 0, false, Inst { result: Some(v), op: IrOp::Const(u64::from(c)), args: vec![], offset: 0 }));
        self.known.insert(v, c);
        self.consts[usize::from(c)] = Some(v);
        v
    }

    /// The pixel-stage launch bit `!HelperInvocation`, read once at the top of the entry block.
    fn launch_bit(&mut self) -> Value {
        if let Some(v) = self.launch {
            return v;
        }
        let h = self.new_value(Ty::Bool);
        let load = Inst { result: Some(h), op: IrOp::Builtin(Builtin::HelperInvocation), args: vec![], offset: 0 };
        self.pending.push((0, 0, false, load));
        let v = self.push((0, 0), IrOp::LogicalNot, vec![h]);
        self.launch = Some(v);
        v
    }

    /// Emits (once) the Bool holding `bit(n)`; `n` must be analyzed and not bad. Constant bits fold, so a mask that
    /// is all lanes by construction (`s_wqm`, a non-pixel launch mask) yields the constant `true`.
    fn bit(&mut self, n: Node) -> Value {
        if let Some(&v) = self.bits.get(&n) {
            return v;
        }
        let rule = self.rules.get(&n).cloned().flatten();
        let at = self.anchor(n);
        let v = match rule {
            Some(Rule::Const(c)) => self.konst(c),
            Some(Rule::Launch) => self.launch_bit(),
            Some(Rule::Lane(p)) => p,
            Some(Rule::Same(m)) => self.bit(m),
            Some(Rule::Not(a)) => {
                let a = self.bit(a);
                match self.known.get(&a).copied() {
                    Some(k) => self.konst(!k),
                    None => self.push(at, IrOp::LogicalNot, vec![a]),
                }
            }
            Some(Rule::And(a, b) | Rule::Or(a, b)) => {
                let and = matches!(self.rules[&n], Some(Rule::And(..)));
                let (a, b) = (self.bit(a), self.bit(b));
                match (self.known.get(&a).copied(), self.known.get(&b).copied()) {
                    // The absorbing constant wins, the neutral one drops out.
                    (Some(k), _) | (_, Some(k)) if k != and => self.konst(k),
                    (Some(_), _) => b,
                    (_, Some(_)) => a,
                    _ => self.push(at, if and { IrOp::LogicalAnd } else { IrOp::LogicalOr }, vec![a, b]),
                }
            }
            Some(Rule::Xor(a, b)) => {
                let (a, b) = (self.bit(a), self.bit(b));
                match (self.known.get(&a).copied(), self.known.get(&b).copied()) {
                    (Some(x), Some(y)) => self.konst(x != y),
                    (Some(false), _) => b,
                    (_, Some(false)) => a,
                    _ => {
                        let nb = self.push(at, IrOp::LogicalNot, vec![b]);
                        self.push(at, IrOp::Select, vec![a, nb, b])
                    }
                }
            }
            Some(Rule::Select(c, a, b)) => {
                let (a, b) = (self.bit(a), self.bit(b));
                if a == b { a } else { self.push(at, IrOp::Select, vec![c, a, b]) }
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

/// Refuses every `s_wqm` whose `true` lane bit could be observed to differ from the hardware's (module comment).
fn check_wqm(sc: &mut Sc<'_>, succs: &[Vec<usize>]) -> Result<(), LiftError> {
    let func = sc.func;
    let launch = func
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.op == IrOp::Builtin(Builtin::InitialExec))
        .and_then(|i| i.result);
    for (bi, blk) in func.blocks.iter().enumerate() {
        for (ii, w) in blk.insts.iter().enumerate().filter(|(_, i)| i.op == IrOp::Wqm) {
            let refuse = LiftError::UnsupportedGraphicsWaveOp { offset: w.offset, op: "s_wqm" };
            let m = Node::V(w.args[0]);
            if !sc.analyze(m) {
                return Err(refuse);
            }
            // Blocks reachable from the `s_wqm` over at least one edge (its own block again only around a loop).
            let mut after = vec![false; func.blocks.len()];
            let mut work = succs[bi].clone();
            while let Some(b) = work.pop() {
                if !std::mem::replace(&mut after[b], true) {
                    work.extend(&succs[b]);
                }
            }
            for (b, x) in func.blocks.iter().enumerate() {
                for (i, e) in x.insts.iter().enumerate() {
                    if !(after[b] || (b == bi && i > ii)) || !(e.op.has_side_effects() && e.op.is_predicated()) {
                        continue;
                    }
                    let Some(&pred) = e.args.last() else { continue };
                    let masked = sc.implies_bool(pred, m, &mut Proof::default());
                    let ok = match e.op {
                        IrOp::Export(x) if x.vm => masked,
                        IrOp::Export(x) if x.target == ExpTarget::Null => true,
                        // No valid mask: every launched lane exports, so none of them may be widened wrongly.
                        IrOp::Export(_) => launch.is_some_and(|l| {
                            let l = Node::V(l);
                            sc.analyze(l) && sc.implies(l, m, &mut Proof::default())
                        }),
                        _ => masked,
                    };
                    if !ok {
                        return Err(refuse);
                    }
                }
            }
        }
    }
    Ok(())
}

/// True when every side effect of `blocks` is invisible on lanes outside `e`: predicated by a lane bit implying `e`
/// (an export with a valid mask included), or a non-`vm` null export. An unpredicated side effect, or an export without
/// a valid mask (it writes for every launched lane), fails.
fn quiet_outside(sc: &Sc<'_>, blocks: &[bool], e: Node) -> bool {
    sc.func.blocks.iter().enumerate().filter(|(b, _)| blocks[*b]).flat_map(|(_, x)| &x.insts).all(|i| {
        if !i.op.has_side_effects() {
            return true;
        }
        let masked = i.op.is_predicated()
            && i.args.last().is_some_and(|p| sc.implies_bool(*p, e, &mut Proof::default()));
        match i.op {
            IrOp::Export(x) if x.target == ExpTarget::Null && !x.vm => true,
            IrOp::Export(x) => x.vm && masked,
            _ => masked,
        }
    })
}

/// True when every path from `start` to an exit block executes a `vm` export whose predicate implies `e` (so folding
/// past a dead-wave branch that had a `vm` export still demotes every lane outside `e`, cancelling depth/stencil).
fn must_demote_outside(sc: &Sc<'_>, succs: &[Vec<usize>], start: usize, e: Node) -> bool {
    let n = sc.func.blocks.len();
    let demotes_block = |b: usize| {
        sc.func.blocks[b].insts.iter().any(|i| {
            matches!(i.op, IrOp::Export(x) if x.vm)
                && i.args.last().is_some_and(|p| sc.implies_bool(*p, e, &mut Proof::default()))
        })
    };
    let mut bad = vec![false; n];
    let mut work = Vec::new();
    for b in 0..n {
        if succs[b].is_empty() && !demotes_block(b) {
            bad[b] = true;
            work.push(b);
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, ss) in succs.iter().enumerate() {
        for &v in ss {
            preds[v].push(u);
        }
    }
    while let Some(b) = work.pop() {
        for &p in &preds[b] {
            if !bad[p] && !demotes_block(p) {
                bad[p] = true;
                work.push(p);
            }
        }
    }
    !bad[start]
}

/// Dead-wave exits (the AMD pixel-shader early-out after kills): a uniform `any(E)` / `none(E)` branch whose `none`
/// side `D` never rejoins and does nothing when no lane has `E` (every side effect of `D` needs `E`: `exec = 0;
/// exp mrt0 off .. done vm; s_endpgm`). Taking the other side `M` on every lane is then exact when every side effect
/// reachable from `M` also needs `E`, and when `D` had any `vm` export (including `exp null vm`), every path from `M`
/// also demotes lanes outside `E`. Returns `(branch block, any)`: the branch condition becomes the constant `any`.
fn dead_wave_exits(sc: &mut Sc<'_>, succs: &[Vec<usize>], taken: &[(usize, Value, bool)]) -> Vec<(usize, bool)> {
    let func = sc.func;
    let reach = |from: usize| {
        let mut seen = vec![false; func.blocks.len()];
        let mut work = vec![from];
        while let Some(b) = work.pop() {
            if !std::mem::replace(&mut seen[b], true) {
                work.extend(&succs[b]);
            }
        }
        seen
    };
    let mut out = Vec::new();
    for (a, blk) in func.blocks.iter().enumerate() {
        let Terminator::CondBranch { cond, t, f } = blk.term else { continue };
        if taken.iter().any(|c| c.0 == a) {
            continue;
        }
        let Some((e, any)) = mask_test(sc, cond) else { continue };
        let (enter, dead) = if any { (t.index(), f.index()) } else { (f.index(), t.index()) };
        if enter == dead || !sc.analyze(Node::V(e)) {
            continue;
        }
        let (rd, re) = (reach(dead), reach(enter));
        if rd[a] || rd[enter] || re[a] || re[dead] {
            continue;
        }
        let en = Node::V(e);
        let has_vm = |mask: &[bool]| {
            func.blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| mask[*b])
                .flat_map(|(_, x)| &x.insts)
                .any(|i| matches!(i.op, IrOp::Export(x) if x.vm))
        };
        let (dead_has_vm, enter_has_vm) = (has_vm(&rd), has_vm(&re));
        let demote_match = if dead_has_vm {
            must_demote_outside(sc, succs, enter, en)
        } else {
            !enter_has_vm
        };
        if quiet_outside(sc, &rd, en) && quiet_outside(sc, &re, en) && demote_match {
            out.push((a, any));
        }
    }
    out
}

/// The lane Bools whose conjunction is `p` (a `LogicalAnd` tree).
fn conjuncts(sc: &Sc<'_>, p: Value, out: &mut Vec<Value>) {
    match sc.def(p) {
        Some(d) if d.op == IrOp::LogicalAnd && out.len() < 16 => {
            conjuncts(sc, d.args[0], out);
            conjuncts(sc, d.args[1], out);
        }
        _ => out.push(p),
    }
}

/// Proven waterfall loops: `(branch block, constant condition)` and `(Readfirstlane result, x)` pairs.
type Waterfalls = (Vec<(usize, bool)>, Vec<(Value, Value)>);

/// Waterfall loops (the AMD non-uniform descriptor idiom: `v_readfirstlane s, x; v_cmpx_eq s, x; <body>;
/// s_andn2_wrexec P, P; s_cbranch_execnz`). The guest wave runs the body once per distinct `x` with EXEC `Q` = the
/// remaining lanes holding the first one's `x`, then drops `Q` from the remaining set `P`. One guest lane per
/// invocation (where `Readfirstlane(x)` is the lane's own `x`), the first trip has `bit(Q) = bit(M)` (the remaining
/// mask, `rfl(x) == x` being true) and leaves `bit(P) && !bit(Q) = false`, so the loop runs once. That single trip
/// equals the lane's own guest iteration when, over the loop blocks `L` (header `H`, one exit edge from block `a`):
/// - `canon(E) = And(P, Not(Q))` with `P` a header phi whose entry value implies the entry value of every
///   `LaneActive(M)` conjunct of `Q`, and every other conjunct is `Readfirstlane(x) == x`;
/// - every `Readfirstlane` in `L` reads one of those `x`, and no op in `L` is quad-dependent (an implicit-derivative
///   sample would read neighbour registers an earlier trip already overwrote);
/// - every side effect in `L` is predicated by a mask implying `Q`;
/// - every non-mask header phi keeps its value on lanes outside `Q` (a lane's registers change only on its own trip,
///   so a remaining lane still holds its entry values), and values leaving `L` are those back-edge values or masks.
///
/// Returns `(branch block, constant)` per loop (the branch always leaves it) and the `Readfirstlane(x)` results to
/// replace with `x`.
fn waterfall_exits(
    sc: &mut Sc<'_>,
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
    taken: &[(usize, Value, bool)],
) -> Waterfalls {
    let func = sc.func;
    let (mut out, mut own) = (Vec::new(), Vec::new());
    for (a, blk) in func.blocks.iter().enumerate() {
        let Terminator::CondBranch { cond, t, f } = blk.term else { continue };
        if taken.iter().any(|c| c.0 == a) {
            continue;
        }
        let Some((e, any)) = mask_test(sc, cond) else { continue };
        let (cont, exit) = if any { (t.index(), f.index()) } else { (f.index(), t.index()) };
        if cont == exit || !sc.analyze(Node::V(e)) {
            continue;
        }
        let l = region(succs, cont, exit);
        let closed = l.iter().all(|&b| succs[b].iter().all(|&s| l.contains(&s) || (s == exit && b == a)));
        let heads: Vec<usize> = l.iter().copied().filter(|&b| preds[b].iter().any(|p| !l.contains(p))).collect();
        let [h] = heads[..] else { continue };
        let outside: Vec<usize> = preds[h].iter().copied().filter(|p| !l.contains(p)).collect();
        if !l.contains(&a) || !closed || outside.len() != 1 {
            continue;
        }
        if let Some(rfl) = waterfall_proof(sc, &l, h, outside[0], Node::V(e)) {
            out.push((a, !any));
            own.extend(rfl);
        }
    }
    (out, own)
}

/// The [`waterfall_exits`] conditions for loop blocks `l` with header `h` entered from `entry`: the loop's
/// `(Readfirstlane result, x)` pairs when they hold.
fn waterfall_proof(
    sc: &mut Sc<'_>,
    l: &HashSet<usize>,
    h: usize,
    entry: usize,
    e: Node,
) -> Option<Vec<(Value, Value)>> {
    let func = sc.func;
    let entry_of = |sc: &Sc<'_>, n: Node| match sc.rules.get(&sc.canon(n)) {
        Some(Some(Rule::Phi(b, ps, args))) if *b == h => ps.iter().position(|p| p.index() == entry).map(|k| args[k]),
        _ => None,
    };
    let Some(Some(Rule::And(x, y))) = sc.rules.get(&sc.canon(e)).cloned() else { return None };
    let not_q = |n: Node| match sc.rules.get(&sc.canon(n)) {
        Some(Some(Rule::Not(q))) => Some(*q),
        _ => None,
    };
    let (p, q) = match (not_q(x), not_q(y)) {
        (None, Some(q)) => (x, q),
        (Some(q), None) => (y, q),
        _ => return None,
    };
    let p0 = entry_of(sc, p)?;
    let Some(Some(Rule::Lane(qb))) = sc.rules.get(&sc.canon(q)).cloned() else { return None };
    let mut terms = Vec::new();
    conjuncts(sc, qb, &mut terms);
    let mut xs = Vec::new();
    for t in terms {
        let d = sc.def(t)?;
        match d.op {
            IrOp::LaneActive => {
                let m0 = entry_of(sc, Node::V(d.args[0]))?;
                if !sc.implies(p0, m0, &mut Proof::default()) {
                    return None;
                }
            }
            IrOp::ICmp(IntCmp::Eq) => {
                let rfl = |v: Value| sc.def(v).filter(|r| r.op == IrOp::Readfirstlane).map(|r| r.args[0]);
                let (u, v) = (d.args[0], d.args[1]);
                match (rfl(u), rfl(v)) {
                    (Some(s), _) if s == v => xs.push(v),
                    (_, Some(s)) if s == u => xs.push(u),
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    let insts = || l.iter().flat_map(|&b| &func.blocks[b].insts);
    let body_ok = insts().all(|i| {
        if i.op.needs_quad_uniform() || matches!(i.op, IrOp::QuadFetch(_)) {
            return false;
        }
        if i.op == IrOp::Readfirstlane && !xs.contains(&i.args[0]) {
            return false;
        }
        if i.op.is_predicated() {
            return i.args.last().is_some_and(|p| sc.implies_bool(*p, q, &mut Proof::default()));
        }
        !i.op.has_side_effects()
    });
    if !body_ok {
        return None;
    }
    let mut carried = HashSet::new();
    for i in func.blocks[h].insts.iter().take_while(|i| matches!(i.op, IrOp::Phi(_))) {
        let (IrOp::Phi(ps), Some(r)) = (&i.op, i.result) else { return None };
        if sc.wide(r) && sc.analyze(Node::V(r)) {
            continue;
        }
        for (pb, &v) in ps.iter().zip(&i.args) {
            if l.contains(&pb.index()) {
                if !sc.keeps(v, r, q, l, &mut HashSet::new()) {
                    return None;
                }
                carried.insert(v);
            }
        }
    }
    let defined: HashSet<Value> = insts().filter_map(|i| i.result).collect();
    let leaks = func.blocks.iter().enumerate().filter(|(b, _)| !l.contains(b)).any(|(_, b)| {
        let cond = match b.term {
            Terminator::CondBranch { cond, .. } => Some(cond),
            Terminator::Switch { sel, .. } => Some(sel),
            _ => None,
        };
        b.insts.iter().flat_map(|i| &i.args).chain(cond.iter()).any(|v| {
            defined.contains(v) && !carried.contains(v) && !(sc.wide(*v) && sc.analyze(Node::V(*v)))
        })
    });
    let rfl = insts().filter(|i| i.op == IrOp::Readfirstlane).filter_map(|i| Some((i.result?, i.args[0])));
    (!leaks).then(|| rfl.collect())
}

/// Applies Pattern 0 to `func` (a graphics stage lifted one guest lane per invocation).
pub fn scalarize(func: &mut Function, cfg: &LiftConfig) -> Result<(), LiftError> {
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
        width: cfg.wave.lanes(),
        pixel: cfg.stage == Stage::Fragment,
        launch: None,
        known: HashMap::new(),
        consts: [None, None],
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
    for (_, m) in &actives {
        sc.analyze(Node::V(*m));
    }
    check_wqm(&mut sc, &succs)?;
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
            // Quad-dependent ops need every invocation of the quad on the same path.
            if i.op.needs_quad_uniform() || matches!(i.op, IrOp::QuadFetch(_)) {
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
    let mut fixed = dead_wave_exits(&mut sc, &succs, &conds);
    let (loops, own) = waterfall_exits(&mut sc, &succs, &preds, &conds);
    fixed.extend(loops);
    alias.extend(own);
    let mut new_conds = Vec::new();
    for (a, any) in fixed {
        let k = sc.konst(any);
        new_conds.push((a, k));
    }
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
    Ok(())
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
            width: 64,
            pixel: false,
            launch: None,
            known: HashMap::new(),
            consts: [None, None],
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
