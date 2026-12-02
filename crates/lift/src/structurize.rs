//! Checked CFG structurizer (spec 10 §4) on register-form IR.
//!
//! 1. Pre-checks: every block must reach `s_endpgm` ([`LiftError::UnboundedLoop`], post-dominators with a virtual exit).
//! 2. Irreducible flow: each multi-entry SCC (innermost first, recursive Tarjan) becomes one loop whose header holds an
//!    `OpSwitch` on a uniform `u32 next`; entries in ascending offset order are the case ordinals (entry 0 = default)
//!    and every edge into an entry stores its ordinal and branches to the dispatcher. No node splitting. Budget: ≤ 32
//!    entries per SCC, total blocks ≤ 2 × input, no `s_barrier` in a dispatched SCC under `Paired64`. Barriers may sit
//!    in workgroup-uniform ifs and loops in every wave strategy ([`check_barriers`]).
//! 3. Reducible recovery from the dominator tree in reverse postorder (Ramsey, "Beyond Relooper", ICFP 2022): loop
//!    headers become loops, nodes with several forward in-edges become join points after their immediate dominator's
//!    code (the if/else merge), other nodes are inlined at their single forward edge.
//! 4. Every remaining non-local exit (multi-exit loops, early exits, breaks across loops) becomes a write of the uniform
//!    `u32` exit selector `brk` (Erosa–Hendren goto elimination): `continue`/`break` when the innermost loop is the
//!    target, else `brk = label` + `break`, then `if brk == label` tests after each loop and `if brk == 0` guards.
//! 5. Rebuild: fresh empty loop headers (`OpLoopMerge`), single continue blocks, fresh merge blocks per selection.
//!    The output is then checked by [`crate::check::check`] (R1–R7), never skipped.

use crate::cfg::{self, DomTree};
use crate::config::LiftError;
use crate::ssa;
use crate::ir::{BlockId, Builtin, Function, IntCmp, IrOp, Merge, Terminator, Ty, Value, Var, VarKind};
use std::collections::{BTreeSet, HashMap};

/// Maximum entries of one dispatched SCC.
pub const MAX_SCC_ENTRIES: usize = 32;

/// Structurizes `func` in place. `paired` enables the `Paired64` barrier restrictions.
pub fn structurize(func: &mut Function, paired: bool) -> Result<(), LiftError> {
    func.normalize();
    isolate_entry(func);
    check_exits(func)?;
    let input = func.blocks.len();
    make_reducible(func, paired, input)?;
    check_barriers(func, paired)?;
    let tree = Ramsey::new(func)?.tree();
    let mut tr = Translate { frames: Vec::new(), ids: HashMap::new(), used: false };
    let (stmts, _) = tr.seq(tree)?;
    rebuild(func, stmts, tr.used);
    crate::check::check(func)
}

/// Gives the entry block no predecessors (a loop at offset 0 gets a fresh entry).
fn isolate_entry(func: &mut Function) {
    if func.preds()[0].is_empty() {
        return;
    }
    let b = func.add_block();
    func.block_mut(b).term = Terminator::Branch(BlockId(0));
    let mut order = vec![b.index()];
    order.extend(0..b.index());
    func.reorder(&order);
}

fn exits(func: &Function) -> Vec<usize> {
    (0..func.blocks.len()).filter(|&b| func.blocks[b].term == Terminator::Return).collect()
}

fn check_exits(func: &Function) -> Result<(), LiftError> {
    let pdom = cfg::post_dominators(&func.succs(), &func.preds(), &exits(func));
    match (0..func.blocks.len()).find(|&b| !pdom.reachable(b)) {
        Some(b) => Err(LiftError::UnboundedLoop { block: b as u32 }),
        None => Ok(()),
    }
}

fn barrier_at(func: &Function, b: usize) -> Option<u32> {
    func.blocks[b].insts.iter().find(|i| i.op == IrOp::Barrier).map(|i| i.offset)
}

/// Implicit-derivative samples (`image_sample`, `_b` and their `_c` forms) need quad-uniform control flow: Vulkan
/// leaves screen-space derivatives undefined when a quad's invocations diverge at the sample. The EXEC predicate is
/// already hoisted off such a sample (spirv/image.rs); this refuses ([`LiftError::UnsupportedOp`]) any that still sits
/// in a block a lane-varying branch controls (final SSA IR, after wave lowering). Divergence propagates to a fixed point:
/// phis at the join of a divergent region and, for a region that loops back to its branch (temporal divergence), every
/// value defined in it become lane-varying, and branches on them split further regions.
pub fn check_derivatives(func: &Function) -> Result<(), LiftError> {
    let sample = |b: usize| func.blocks[b].insts.iter().find(|i| i.op.needs_quad_uniform());
    let n = func.blocks.len();
    if !(0..n).any(|b| sample(b).is_some()) {
        return Ok(());
    }
    let (succs, preds) = (func.succs(), func.preds());
    let pdom = cfg::post_dominators(&succs, &preds, &exits(func));
    let mut forced = vec![false; func.values.len()];
    let mut divergent = vec![false; n];
    let mut split = vec![false; n];
    loop {
        let uni = ssa::uniformity_forced(func, &forced);
        let mut changed = false;
        for x in 0..n {
            if split[x] || func.blocks[x].term.uses().is_none_or(|c| uni[c.index()]) {
                continue;
            }
            (split[x], changed) = (true, true);
            let mut region = vec![false; n];
            mark_region(&succs, &pdom, x, &mut region);
            for y in 0..n {
                let join = !region[y] && preds[y].iter().any(|&p| p == x || region[p]);
                for i in &func.blocks[y].insts {
                    if (region[y] && region[x]) || (join && matches!(i.op, IrOp::Phi(_))) {
                        if let Some(r) = i.result {
                            forced[r.index()] = true;
                        }
                    }
                }
                divergent[y] |= region[y];
            }
        }
        if !changed {
            break;
        }
    }
    match (0..n).filter(|&b| divergent[b]).find_map(sample) {
        Some(i) if matches!(i.op, IrOp::Deriv(_)) => {
            Err(LiftError::UnsupportedGraphicsWaveOp { offset: i.offset, op: "derivative under divergent control flow" })
        }
        Some(i) => Err(LiftError::UnsupportedOp { offset: i.offset, op: "implicit-LOD sample under divergent control flow" }),
        None => Ok(()),
    }
}

/// Workgroup-uniform values of register-form IR: derived only from constants, push and bank data and the workgroup id,
/// never from a lane, the wave index, EXEC or a cross-lane result (to a fixed point over variables).
///
/// Wave-uniform branches (`s_cbranch_vccz`, `_execz`, `scc` from `v_readfirstlane`) may still split the waves of one
/// workgroup, so a variable is also non-uniform when it is stored inside the region a non-uniform branch controls
/// (between the branch and its immediate post-dominator, around back edges): a flag set on one side of such a branch
/// or a loop counter bumped under it or in a loop it exits differs per wave even when every stored value is uniform.
fn workgroup_uniform(func: &Function) -> Vec<bool> {
    let (succs, preds) = (func.succs(), func.preds());
    let pdom = cfg::post_dominators(&succs, &preds, &exits(func));
    let mut val = vec![true; func.values.len()];
    let mut var: Vec<bool> = func.vars.iter().map(|v| v.uniform).collect();
    let mut divergent = vec![false; func.blocks.len()];
    let mut split = vec![false; func.blocks.len()];
    loop {
        let mut changed = false;
        for (x, block) in func.blocks.iter().enumerate() {
            let cond = block.term.uses().is_some_and(|c| !val[c.index()]);
            if cond && !split[x] {
                split[x] = true;
                mark_region(&succs, &pdom, x, &mut divergent);
            }
        }
        for (b, block) in func.blocks.iter().enumerate() {
            for inst in &block.insts {
                let args = inst.args.iter().all(|a| val[a.index()]);
                let u = match &inst.op {
                    IrOp::StoreVar(v) => {
                        if (!args || divergent[b]) && var[v.index()] {
                            var[v.index()] = false;
                            changed = true;
                        }
                        continue;
                    }
                    IrOp::LoadVar(v) => var[v.index()],
                    IrOp::Builtin(b) => matches!(b, Builtin::WorkgroupId(_)),
                    // A join merges whichever side each wave took (register form has none; refuse to guess).
                    IrOp::Phi(_)
                    | IrOp::Undef
                    | IrOp::LaneActive
                    | IrOp::SgBallot
                    | IrOp::SgBroadcast
                    | IrOp::SgBroadcastFirst
                    | IrOp::SgShuffle => false,
                    op if op.is_cross_lane() || op.is_predicated() => false,
                    _ => args,
                };
                if let Some(r) = inst.result.filter(|r| val[r.index()] && !u) {
                    val[r.index()] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            return val;
        }
    }
}

/// Marks every block a branch at `x` controls: reachable from `x` before its immediate post-dominator (the first
/// strict post-dominator on every path), including `x` itself when a back edge leads to it again.
fn mark_region(succs: &[Vec<usize>], pdom: &DomTree, x: usize, divergent: &mut [bool]) {
    let mut seen = vec![false; succs.len()];
    let mut work: Vec<usize> = succs[x].clone();
    while let Some(y) = work.pop() {
        if seen[y] || (y != x && pdom.dominates(y, x)) {
            continue;
        }
        seen[y] = true;
        divergent[y] = true;
        work.extend(succs[y].iter().copied());
    }
}

/// Every wave of a workgroup must reach each `s_barrier` equally often (`Native32` / `Native64` and `Paired64`, whose
/// twinned halves share one host invocation). A barrier may sit under a branch only if the branch is on a
/// workgroup-uniform condition: every branch that reaches the barrier along forward edges and is not post-dominated by
/// it must be uniform. Inside a loop the same holds within the loop body, and every exit decision without
/// reconvergence inside the loop must be uniform, recursively for nested loops. `Paired64` failures are
/// [`LiftError::PairedBarrier`] (it also keeps barriers out of dispatched irreducible regions).
fn check_barriers(func: &Function, paired: bool) -> Result<(), LiftError> {
    let n = func.blocks.len();
    let (succs, preds) = (func.succs(), func.preds());
    let all: Vec<usize> = (0..n).collect();
    let pdom = cfg::post_dominators(&succs, &preds, &exits(func));
    let dom = cfg::dominators(&succs, &preds);
    let wgu = workgroup_uniform(func);
    for b in 0..n {
        let Some(offset) = barrier_at(func, b) else { continue };
        let reach = uniform_reach(func, &succs, &dom, &wgu, &all, None, b, |x| pdom.dominates(b, x));
        if !reach || !uniform_trips(func, &succs, &dom, &wgu, &all, None, b) {
            return Err(if paired { LiftError::PairedBarrier { offset } } else { LiftError::DivergentBarrier { offset } });
        }
    }
    Ok(())
}

/// True when every branch in `nodes` that reaches `b` along forward edges (not into `cut`, not to a dominator) is
/// post-dominated by `b` (`pd`) or decided by a workgroup-uniform condition.
#[allow(clippy::too_many_arguments)]
fn uniform_reach(
    func: &Function,
    succs: &[Vec<usize>],
    dom: &DomTree,
    wgu: &[bool],
    nodes: &[usize],
    cut: Option<usize>,
    b: usize,
    pd: impl Fn(usize) -> bool,
) -> bool {
    let inside: BTreeSet<usize> = nodes.iter().copied().collect();
    let mut rpred: HashMap<usize, Vec<usize>> = HashMap::new();
    for &x in nodes {
        for &s in &succs[x] {
            if inside.contains(&s) && Some(s) != cut && !dom.dominates(s, x) {
                rpred.entry(s).or_default().push(x);
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut work = vec![b];
    while let Some(y) = work.pop() {
        for &x in rpred.get(&y).map_or(&[][..], |v| &v[..]) {
            if seen.insert(x) {
                work.push(x);
            }
        }
    }
    seen.into_iter().filter(|&x| x != b).all(|x| {
        let mut targets = succs[x].clone();
        targets.sort_unstable();
        targets.dedup();
        targets.len() < 2 || pd(x) || func.blocks[x].term.uses().is_some_and(|c| wgu[c.index()])
    })
}

/// True when every cyclic SCC of `nodes` (edges into `cut` ignored) containing `b` runs `b` a workgroup-uniform number
/// of times per iteration and iterates a workgroup-uniform number of times.
fn uniform_trips(
    func: &Function,
    succs: &[Vec<usize>],
    dom: &DomTree,
    wgu: &[bool],
    nodes: &[usize],
    cut: Option<usize>,
    b: usize,
) -> bool {
    let n = succs.len();
    let preds = func.preds();
    for scc in cfg::cyclic_sccs(succs, nodes, cut).into_iter().filter(|s| s.contains(&b)) {
        let inside: BTreeSet<usize> = scc.iter().copied().collect();
        let entries: Vec<usize> =
            scc.iter().copied().filter(|&v| preds[v].iter().any(|p| !inside.contains(p))).collect();
        let [h] = entries[..] else { return false };
        // Loop graph: back edges and exits both go to the sink `n`.
        let sink = n;
        let mut ls: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for &x in &scc {
            ls[x] = succs[x].iter().map(|&s| if s == h || !inside.contains(&s) { sink } else { s }).collect();
        }
        let mut lp: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (x, ss) in ls.iter().enumerate() {
            for &s in ss {
                lp[s].push(x);
            }
        }
        let lpdom = cfg::post_dominators(&ls, &lp, &[sink]);
        if !uniform_reach(func, &ls, dom, wgu, &scc, Some(h), b, |x| lpdom.dominates(b, x)) {
            return false;
        }
        for &x in &scc {
            let mut targets = succs[x].clone();
            targets.sort_unstable();
            targets.dedup();
            let reconverges = scc.iter().any(|&y| y != x && lpdom.dominates(y, x));
            if targets.len() > 1 && !reconverges && !func.blocks[x].term.uses().is_some_and(|c| wgu[c.index()]) {
                return false;
            }
        }
        if !uniform_trips(func, succs, dom, wgu, &scc, Some(h), b) {
            return false;
        }
    }
    true
}

fn find_multi_entry(
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
    nodes: &[usize],
    cut: Option<usize>,
) -> Option<(Vec<usize>, Vec<usize>)> {
    for scc in cfg::cyclic_sccs(succs, nodes, cut) {
        let inside: BTreeSet<usize> = scc.iter().copied().collect();
        let mut entries: Vec<usize> =
            scc.iter().copied().filter(|&v| v == 0 || preds[v].iter().any(|p| !inside.contains(p))).collect();
        // Spec 10 §4: dispatcher case ordinals ascend by block index, whatever order Tarjan emitted the SCC in.
        entries.sort_unstable();
        if entries.len() > 1 {
            return Some((scc, entries));
        }
        if let Some(found) = find_multi_entry(succs, preds, &scc, entries.first().copied()) {
            return Some(found);
        }
    }
    None
}

fn make_reducible(func: &mut Function, paired: bool, input: usize) -> Result<(), LiftError> {
    loop {
        let (succs, preds) = (func.succs(), func.preds());
        let all: Vec<usize> = (0..func.blocks.len()).collect();
        let Some((scc, entries)) = find_multi_entry(&succs, &preds, &all, None) else {
            return Ok(());
        };
        let over = |func: &Function| LiftError::IrreducibleCfg {
            entries: entries.len() as u32,
            blocks: func.blocks.len() as u32,
        };
        if entries.len() > MAX_SCC_ENTRIES || (paired && scc.iter().any(|&b| barrier_at(func, b).is_some())) {
            return Err(over(func));
        }
        dispatch(func, &entries);
        if func.blocks.len() > 2 * input {
            return Err(over(func));
        }
    }
}

/// Routes every edge into `entries` through one dispatcher block switching on a fresh uniform selector.
fn dispatch(func: &mut Function, entries: &[usize]) {
    let next = func.new_var(Ty::U32, true, VarKind::Temp);
    let ordinal = |b: BlockId| entries.iter().position(|&e| e == b.index()).map(|i| i as u32);
    let n = func.blocks.len();
    let d = func.add_block();
    for p in 0..n {
        let term = func.blocks[p].term.clone();
        match term {
            Terminator::Branch(t) => {
                if let Some(k) = ordinal(t) {
                    let mut b = func.at(BlockId(p as u32));
                    let c = b.u32(k);
                    b.store(next, c);
                    b.term(Terminator::Branch(d));
                }
            }
            Terminator::CondBranch { cond, t, f } => {
                let (kt, kf) = (ordinal(t), ordinal(f));
                let mut b = func.at(BlockId(p as u32));
                let v = match (kt, kf) {
                    (Some(x), Some(y)) => {
                        let (cx, cy) = (b.u32(x), b.u32(y));
                        b.select(cond, cx, cy)
                    }
                    (Some(x), None) | (None, Some(x)) => b.u32(x),
                    (None, None) => continue,
                };
                b.store(next, v);
                let t = if kt.is_some() { d } else { t };
                let f = if kf.is_some() { d } else { f };
                b.term(if t == f { Terminator::Branch(t) } else { Terminator::CondBranch { cond, t, f } });
            }
            Terminator::Switch { sel, default, cases } => {
                let edge = |func: &mut Function, target: BlockId| match ordinal(target) {
                    Some(k) => {
                        let e = func.add_block();
                        let mut b = func.at(e);
                        let c = b.u32(k);
                        b.store(next, c);
                        b.term(Terminator::Branch(d));
                        e
                    }
                    None => target,
                };
                let default = edge(func, default);
                let cases = cases.into_iter().map(|(k, t)| (k, edge(func, t))).collect();
                func.blocks[p].term = Terminator::Switch { sel, default, cases };
            }
            Terminator::Return | Terminator::Unreachable => {}
        }
    }
    let mut b = func.at(d);
    let sel = b.load(next);
    let cases = entries[1..].iter().enumerate().map(|(i, &e)| (i as u32 + 1, BlockId(e as u32))).collect();
    b.term(Terminator::Switch { sel, default: BlockId(entries[0] as u32), cases });
}

/// Wasm-like structured tree produced from the dominator tree.
#[derive(Debug)]
enum W {
    Code(usize),
    If(Value, Vec<W>, Vec<W>),
    Switch(Value, Vec<(u32, Vec<W>)>, Vec<W>),
    /// Forward-exit scope: `Br(label)` jumps to just after it.
    Block(usize, Vec<W>),
    /// Loop scope: `Br(label)` restarts it; falling off the end leaves it.
    Loop(usize, Vec<W>),
    Br(usize),
    Return,
    Unreachable,
}

struct Ramsey<'f> {
    func: &'f Function,
    index: Vec<usize>,
    dom: DomTree,
    merge: Vec<bool>,
    header: Vec<bool>,
}

impl<'f> Ramsey<'f> {
    fn new(func: &'f Function) -> Result<Self, LiftError> {
        let (succs, preds) = (func.succs(), func.preds());
        let order = cfg::rpo(&succs, 0);
        let mut index = vec![usize::MAX; succs.len()];
        for (i, b) in order.iter().enumerate() {
            index[*b] = i;
        }
        let dom = DomTree::new(cfg::idoms(&preds, &order), 0);
        let (mut merge, mut header) = (vec![false; succs.len()], vec![false; succs.len()]);
        for &b in &order {
            let forward = preds[b].iter().filter(|&&p| index[p] < index[b]).count();
            merge[b] = forward >= 2;
            for &p in &preds[b] {
                if index[p] >= index[b] {
                    if !dom.dominates(b, p) {
                        return Err(LiftError::StructureCheck { rule: 7, block: b as u32 });
                    }
                    header[b] = true;
                }
            }
        }
        Ok(Self { func, index, dom, merge, header })
    }

    fn tree(&self) -> Vec<W> {
        simplify(self.do_tree(0))
    }

    fn do_tree(&self, x: usize) -> Vec<W> {
        let mut ys: Vec<usize> = self.dom.children[x].iter().copied().filter(|&c| self.merge[c]).collect();
        ys.sort_by_key(|&y| self.index[y]);
        let inner = self.node_within(x, &ys);
        if self.header[x] { vec![W::Loop(x, inner)] } else { inner }
    }

    fn node_within(&self, x: usize, ys: &[usize]) -> Vec<W> {
        match ys.split_last() {
            None => {
                let mut out = vec![W::Code(x)];
                out.extend(self.term(x));
                out
            }
            Some((&y, rest)) => {
                let mut out = vec![W::Block(y, self.node_within(x, rest))];
                out.extend(self.do_tree(y));
                out
            }
        }
    }

    fn term(&self, x: usize) -> Vec<W> {
        match &self.func.blocks[x].term {
            Terminator::Branch(t) => self.branch(x, t.index()),
            Terminator::CondBranch { cond, t, f } => {
                vec![W::If(*cond, self.branch(x, t.index()), self.branch(x, f.index()))]
            }
            Terminator::Switch { sel, default, cases } => {
                let cases = cases.iter().map(|(k, t)| (*k, self.branch(x, t.index()))).collect();
                vec![W::Switch(*sel, cases, self.branch(x, default.index()))]
            }
            Terminator::Return => vec![W::Return],
            Terminator::Unreachable => vec![W::Unreachable],
        }
    }

    fn branch(&self, x: usize, y: usize) -> Vec<W> {
        if self.index[y] <= self.index[x] || self.merge[y] { vec![W::Br(y)] } else { self.do_tree(y) }
    }
}

fn contains_br(ws: &[W], l: usize) -> bool {
    ws.iter().any(|w| match w {
        W::Br(x) => *x == l,
        W::If(_, a, b) => contains_br(a, l) || contains_br(b, l),
        W::Switch(_, cases, d) => cases.iter().any(|c| contains_br(&c.1, l)) || contains_br(d, l),
        W::Block(_, b) | W::Loop(_, b) => contains_br(b, l),
        _ => false,
    })
}

/// Drops branches to `l` that sit in tail position of `l`'s body (they fall through anyway).
fn remove_tail_br(body: &mut Vec<W>, l: usize) {
    match body.last_mut() {
        Some(W::Br(x)) if *x == l => {
            body.pop();
        }
        Some(W::If(_, a, b)) => {
            remove_tail_br(a, l);
            remove_tail_br(b, l);
        }
        Some(W::Switch(_, cases, d)) => {
            for c in cases {
                remove_tail_br(&mut c.1, l);
            }
            remove_tail_br(d, l);
        }
        Some(W::Block(_, b)) | Some(W::Loop(_, b)) => remove_tail_br(b, l),
        _ => {}
    }
}

fn simplify(ws: Vec<W>) -> Vec<W> {
    let mut out = Vec::with_capacity(ws.len());
    for w in ws {
        match w {
            W::If(c, a, b) => out.push(W::If(c, simplify(a), simplify(b))),
            W::Switch(s, cases, d) => {
                out.push(W::Switch(s, cases.into_iter().map(|(k, b)| (k, simplify(b))).collect(), simplify(d)))
            }
            W::Loop(l, b) => out.push(W::Loop(l, simplify(b))),
            W::Block(l, b) => {
                let mut b = simplify(b);
                remove_tail_br(&mut b, l);
                if contains_br(&b, l) {
                    out.push(W::Block(l, b));
                } else {
                    out.extend(b);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Structured statement tree with SPIR-V semantics.
#[derive(Debug)]
enum S {
    Code(usize),
    If(Cond, Vec<S>, Vec<S>),
    Switch(Value, Vec<(u32, Vec<S>)>, Vec<S>),
    Loop(Vec<S>),
    Break,
    Continue,
    Return,
    Unreachable,
    SetBrk(u32),
}

#[derive(Debug, Clone, Copy)]
enum Cond {
    Val(Value),
    BrkEq(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Frame {
    Block(usize),
    Loop(usize),
    Switch,
}

struct Translate {
    frames: Vec<Frame>,
    ids: HashMap<usize, u32>,
    used: bool,
}

type Pending = BTreeSet<usize>;

impl Translate {
    fn id(&mut self, l: usize) -> u32 {
        let next = self.ids.len() as u32 + 1;
        self.used = true;
        *self.ids.entry(l).or_insert(next)
    }

    fn frame_of(&self, l: usize) -> Option<usize> {
        self.frames.iter().rposition(|f| matches!(f, Frame::Block(x) | Frame::Loop(x) if *x == l))
    }

    fn innermost_loop(&self) -> Option<usize> {
        self.frames.iter().rposition(|f| matches!(f, Frame::Loop(_)))
    }

    /// True when a `break` here would leave the innermost loop (no switch in between).
    fn can_break(&self) -> bool {
        matches!(self.frames.iter().rev().find(|f| !matches!(f, Frame::Block(_))), Some(Frame::Loop(_)))
    }

    fn seq(&mut self, ws: Vec<W>) -> Result<(Vec<S>, Pending), LiftError> {
        let mut out = Vec::new();
        let mut pending = Pending::new();
        let mut ws = ws.into_iter();
        while let Some(w) = ws.next() {
            let (stmts, p) = self.stmt(w)?;
            out.extend(stmts);
            let rest = self.handle(p, &mut out);
            pending.extend(rest.iter().copied());
            if !rest.is_empty() {
                let tail: Vec<W> = ws.by_ref().collect();
                if !tail.is_empty() {
                    let (stmts, p) = self.seq(tail)?;
                    out.push(S::If(Cond::BrkEq(0), stmts, Vec::new()));
                    pending.extend(p);
                }
                break;
            }
        }
        Ok((out, pending))
    }

    /// Resolves pending exits after a statement: `continue` the innermost loop, `break` out of it, or leave them
    /// pending for the caller to guard.
    fn handle(&mut self, mut p: Pending, out: &mut Vec<S>) -> Pending {
        if p.is_empty() {
            return p;
        }
        if let Some(li) = self.innermost_loop() {
            if let Frame::Loop(l) = self.frames[li] {
                if p.remove(&l) {
                    let k = self.id(l);
                    out.push(S::If(Cond::BrkEq(k), vec![S::SetBrk(0), S::Continue], Vec::new()));
                }
            }
            if self.can_break() {
                // A crossing exit stays pending: every enclosing scope up to its `Block(l)` must still guard the
                // statements that follow with `brk == 0`, and only that `Block(l)` clears it.
                let crossing: Vec<usize> =
                    p.iter().copied().filter(|&l| self.frame_of(l).is_some_and(|f| f < li)).collect();
                for l in crossing {
                    let k = self.id(l);
                    out.push(S::If(Cond::BrkEq(k), vec![S::Break], Vec::new()));
                }
            }
        }
        p
    }

    fn stmt(&mut self, w: W) -> Result<(Vec<S>, Pending), LiftError> {
        Ok(match w {
            W::Code(b) => (vec![S::Code(b)], Pending::new()),
            W::Return => (vec![S::Return], Pending::new()),
            W::Unreachable => (vec![S::Unreachable], Pending::new()),
            W::If(c, a, b) => {
                let (a, mut pa) = self.seq(a)?;
                let (b, pb) = self.seq(b)?;
                pa.extend(pb);
                (vec![S::If(Cond::Val(c), a, b)], pa)
            }
            W::Switch(sel, cases, d) => {
                self.frames.push(Frame::Switch);
                let mut pending = Pending::new();
                let mut arms = Vec::new();
                for (k, body) in cases {
                    let (s, p) = self.seq(body)?;
                    pending.extend(p);
                    arms.push((k, s));
                }
                let (d, p) = self.seq(d)?;
                pending.extend(p);
                self.frames.pop();
                (vec![S::Switch(sel, arms, d)], pending)
            }
            W::Block(l, body) => {
                self.frames.push(Frame::Block(l));
                let (mut s, mut p) = self.seq(body)?;
                self.frames.pop();
                if p.remove(&l) {
                    let k = self.id(l);
                    s.push(S::If(Cond::BrkEq(k), vec![S::SetBrk(0)], Vec::new()));
                }
                (s, p)
            }
            W::Loop(l, body) => {
                self.frames.push(Frame::Loop(l));
                let (s, mut p) = self.seq(body)?;
                self.frames.pop();
                p.remove(&l);
                (vec![S::Loop(s)], p)
            }
            W::Br(l) => {
                let fi = self.frame_of(l).ok_or(LiftError::StructureCheck { rule: 5, block: l as u32 })?;
                let loops_between = self.frames[fi + 1..].iter().any(|f| matches!(f, Frame::Loop(_)));
                match self.frames[fi] {
                    Frame::Loop(_) if !loops_between => (vec![S::Continue], Pending::new()),
                    _ => {
                        let k = self.id(l);
                        let mut s = vec![S::SetBrk(k)];
                        if loops_between && self.can_break() {
                            s.push(S::Break);
                        }
                        (s, Pending::from([l]))
                    }
                }
            }
        })
    }
}

struct Rebuild {
    old: Vec<crate::ir::Block>,
    order: Vec<usize>,
    loops: Vec<(BlockId, BlockId, bool)>,
    cur: BlockId,
    brk: Option<Var>,
}

impl Rebuild {
    fn new_block(&mut self, func: &mut Function) -> BlockId {
        func.add_block()
    }

    fn place(&mut self, b: BlockId) {
        self.order.push(b.index());
        self.cur = b;
    }

    fn cond(&mut self, func: &mut Function, c: Cond) -> Value {
        match (c, self.brk) {
            (Cond::Val(v), _) => v,
            (Cond::BrkEq(k), Some(var)) => {
                let mut b = func.at(self.cur);
                let v = b.load(var);
                let k = b.u32(k);
                b.icmp(IntCmp::Eq, v, k)
            }
            (Cond::BrkEq(_), None) => func.at(self.cur).bool(false),
        }
    }

    fn term(&mut self, func: &mut Function, t: Terminator) {
        func.block_mut(self.cur).term = t;
    }

    fn seq(&mut self, func: &mut Function, stmts: Vec<S>) -> bool {
        for s in stmts {
            match s {
                S::Code(b) => {
                    let insts = std::mem::take(&mut self.old[b].insts);
                    func.block_mut(self.cur).insts.extend(insts);
                }
                S::SetBrk(k) => {
                    if let Some(var) = self.brk {
                        let mut b = func.at(self.cur);
                        let c = b.u32(k);
                        b.store(var, c);
                    }
                }
                S::If(c, a, e) => {
                    let c = self.cond(func, c);
                    let m = self.new_block(func);
                    let t = self.new_block(func);
                    let f = if e.is_empty() { m } else { self.new_block(func) };
                    func.block_mut(self.cur).merge = Some(Merge::Selection(m));
                    self.term(func, Terminator::CondBranch { cond: c, t, f });
                    self.place(t);
                    let ft = self.seq(func, a);
                    if ft {
                        self.term(func, Terminator::Branch(m));
                    }
                    let fe = if e.is_empty() {
                        true
                    } else {
                        self.place(f);
                        let fe = self.seq(func, e);
                        if fe {
                            self.term(func, Terminator::Branch(m));
                        }
                        fe
                    };
                    self.place(m);
                    if !(ft || fe) {
                        self.term(func, Terminator::Unreachable);
                        return false;
                    }
                }
                S::Switch(sel, arms, d) => {
                    let m = self.new_block(func);
                    let header = self.cur;
                    let mut reach = false;
                    let mut targets = Vec::new();
                    let mut bodies = Vec::new();
                    for (k, body) in arms {
                        let t = if body.is_empty() { m } else { self.new_block(func) };
                        targets.push((k, t));
                        bodies.push((t, body));
                    }
                    let dt = if d.is_empty() { m } else { self.new_block(func) };
                    bodies.push((dt, d));
                    func.block_mut(header).merge = Some(Merge::Selection(m));
                    func.block_mut(header).term = Terminator::Switch { sel, default: dt, cases: targets };
                    for (t, body) in bodies {
                        if t == m {
                            reach = true;
                            continue;
                        }
                        self.place(t);
                        if self.seq(func, body) {
                            self.term(func, Terminator::Branch(m));
                            reach = true;
                        }
                    }
                    self.place(m);
                    if !reach {
                        self.term(func, Terminator::Unreachable);
                        return false;
                    }
                }
                S::Loop(body) => {
                    let h = self.new_block(func);
                    let bb = self.new_block(func);
                    let c = self.new_block(func);
                    let m = self.new_block(func);
                    self.term(func, Terminator::Branch(h));
                    self.place(h);
                    func.block_mut(h).merge = Some(Merge::Loop { merge: m, cont: c });
                    func.block_mut(h).term = Terminator::Branch(bb);
                    self.place(bb);
                    self.loops.push((m, c, false));
                    if self.seq(func, body) {
                        self.term(func, Terminator::Branch(m));
                        if let Some(l) = self.loops.last_mut() {
                            l.2 = true;
                        }
                    }
                    let reached = self.loops.pop().is_some_and(|l| l.2);
                    self.place(c);
                    func.block_mut(c).term = Terminator::Branch(h);
                    self.place(m);
                    if !reached {
                        self.term(func, Terminator::Unreachable);
                        return false;
                    }
                }
                S::Break => {
                    if let Some(l) = self.loops.last_mut() {
                        l.2 = true;
                        let m = l.0;
                        self.term(func, Terminator::Branch(m));
                    }
                    return false;
                }
                S::Continue => {
                    if let Some(&(_, c, _)) = self.loops.last() {
                        self.term(func, Terminator::Branch(c));
                    }
                    return false;
                }
                S::Return => {
                    self.term(func, Terminator::Return);
                    return false;
                }
                S::Unreachable => {
                    self.term(func, Terminator::Unreachable);
                    return false;
                }
            }
        }
        true
    }
}

fn rebuild(func: &mut Function, stmts: Vec<S>, used_brk: bool) {
    let old = std::mem::take(&mut func.blocks);
    let brk = used_brk.then(|| func.new_var(Ty::U32, true, VarKind::Temp));
    let entry = func.add_block();
    let mut rb = Rebuild { old, order: Vec::new(), loops: Vec::new(), cur: entry, brk };
    rb.place(entry);
    if let Some(var) = brk {
        let mut b = func.at(entry);
        let z = b.u32(0);
        b.store(var, z);
    }
    if rb.seq(func, stmts) {
        rb.term(func, Terminator::Unreachable);
    }
    let order = rb.order;
    func.reorder(&order);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs uniform register-form IR; `PushLoad(k)` reads bit `k` of `input`. Returns the `SetFloatMode` markers in
    /// execution order (one per original block), or `None` on `Unreachable` or a runaway loop.
    fn run(f: &Function, input: u32) -> Option<Vec<u8>> {
        let (mut vals, mut vars, mut trace, mut b) = (vec![0u64; f.values.len()], vec![0u64; f.vars.len()], vec![], 0);
        for _ in 0..1000 {
            for i in &f.blocks[b].insts {
                let a = |k: usize| vals[i.args[k].index()];
                let r = match &i.op {
                    IrOp::Const(c) => *c,
                    IrOp::PushLoad(o) => u64::from(input >> o & 1),
                    IrOp::LoadVar(v) => vars[v.index()],
                    IrOp::IAdd => a(0) + a(1),
                    IrOp::ICmp(IntCmp::Eq) => u64::from(a(0) == a(1)),
                    IrOp::ICmp(IntCmp::ULt) => u64::from(a(0) < a(1)),
                    IrOp::Select => [a(2), a(1)][usize::from(a(0) != 0)],
                    IrOp::StoreVar(v) => {
                        vars[v.index()] = a(0);
                        continue;
                    }
                    IrOp::SetFloatMode(m) => {
                        trace.push(*m);
                        continue;
                    }
                    _ => return None,
                };
                if let Some(res) = i.result {
                    vals[res.index()] = r;
                }
            }
            b = match &f.blocks[b].term {
                Terminator::Branch(t) => t.index(),
                Terminator::CondBranch { cond, t, f } => [f, t][usize::from(vals[cond.index()] != 0)].index(),
                Terminator::Switch { sel, default, cases } => {
                    cases.iter().find(|c| u64::from(c.0) == vals[sel.index()]).map_or(*default, |c| c.1).index()
                }
                Terminator::Return => return Some(trace),
                Terminator::Unreachable => return None,
            };
        }
        None
    }

    /// Audit CFG `0->1/3, 1->2/4, 2->1/5, 3->4/5, 4->5` and its variant with `3->4`: the loop exit `2->5` crosses
    /// the join `4`, so 4 must stay guarded by `brk == 0` after the loop.
    fn crossing_cfg(three_exits: bool) -> Function {
        let mut f = Function::new();
        let c = f.new_var(Ty::U32, true, VarKind::Temp);
        while f.blocks.len() < 6 {
            f.add_block();
        }
        let edges = [(1, 3), (2, 4), (1, 5), (4, 5)];
        for blk in 0..6u8 {
            let mut b = f.at(BlockId(u32::from(blk)));
            b.void(IrOp::SetFloatMode(blk), &[]);
            let (one, k) = (b.u32(1), b.op(IrOp::PushLoad(u32::from(blk)), &[], Ty::U32));
            let cond = match blk {
                0 => {
                    let z = b.u32(0);
                    b.store(c, z);
                    b.icmp(IntCmp::Eq, k, one)
                }
                // Each visit of 2 counts one iteration; 1 and 2 re-enter at most twice.
                1 | 2 => {
                    let mut cv = b.load(c);
                    if blk == 2 {
                        cv = b.bin(IrOp::IAdd, cv, one);
                        b.store(c, cv);
                    }
                    let lim = b.bin(IrOp::IAdd, k, one);
                    b.icmp(IntCmp::ULt, cv, lim)
                }
                _ => b.icmp(IntCmp::Eq, k, one),
            };
            b.term(match (blk, edges.get(usize::from(blk))) {
                (3, _) if !three_exits => Terminator::Branch(BlockId(4)),
                (4, _) => Terminator::Branch(BlockId(5)),
                (_, Some(&(t, e))) => Terminator::CondBranch { cond, t: BlockId(t), f: BlockId(e) },
                _ => Terminator::Return,
            });
        }
        f
    }

    #[test]
    fn crossing_exit_skips_join() {
        for three_exits in [true, false] {
            let f = crossing_cfg(three_exits);
            let mut s = f.clone();
            assert_eq!(structurize(&mut s, false), Ok(()));
            for input in 0..16 {
                assert_eq!(run(&s, input), run(&f, input), "input {input:04b}, 3->5 edge: {three_exits}");
            }
            // 0 -> 1 -> 2 -> 5: block 4 skipped.
            assert_eq!(run(&s, 0b0011), Some(vec![0, 1, 2, 5]));
        }
    }
}
