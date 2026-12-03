//! SSA passes before structurisation: 64-bit pair folding, ReadLaneElimination (spec 02 inv 9) and resource
//! discovery against the Slice 2 push layout (spec 10 §3). Discovery fails closed: every descriptor, bank load and
//! device address must trace to declared entry state, else [`LiftError::ResourceUnresolved`]. After wave lowering,
//! [`value_number`] folds and shares the per-instruction lane predicates and address arithmetic (Spec 24 C2).

use crate::config::{
    BankBinding, BdaRange, BufferBinding, ConstantPath, DescSource, DescTable, ImageBinding, ImageDim, ImageKind,
    LiftConfig, LiftError, PushField, SamplerBinding, WINDOW_RECORD_BYTES,
};
use crate::ir::{Block, BlockId, Builtin, Function, ImgRes, Inst, IntCmp, IrOp, Merge, Res, Terminator, Ty, Value};
use crate::{cfg, ssa};
use std::collections::HashMap;

/// Pure integer, bitwise, boolean, selection, float and conversion operations and invocation-constant reads: equal
/// operation, operands and type give an equal result anywhere the first one dominates. Float results depend on the
/// operands only, because the float mode is module-wide once [`crate::denorm`] has removed every
/// [`IrOp::SetFloatMode`] and the emitter decorates by operation. Memory reads, derivatives and `HelperInvocation`
/// (it changes on demote) are left alone.
fn numberable(op: &IrOp) -> bool {
    use IrOp::*;
    match op {
        Builtin(b) => *b != crate::ir::Builtin::HelperInvocation,
        Const(_) | IAdd | ISub | IMul | UMulHi | SMulHi | UDiv | UMod | And | Or | Xor | Not | Shl | LShr | AShr
        | BitExtractU | BitExtractS | BitInsert | BitReverse | BitCount | FindLsb | FindMsbU | FindMsbS | UMin | UMax
        | SMin | SMax | ICmp(_) | LogicalAnd | LogicalOr | LogicalNot | Select | UConvert | SConvert | Bitcast
        | Construct | Extract(_) | MakeU64 | U64Lo | U64Hi | PushLoad(_) | DenormFlushF32 => true,
        FCmp(_) | FAdd | FSub | FMul | FDiv | Fma | FMin | FMax | FAbs | FNeg | Floor | Ceil | Trunc | RoundEven
        | Fract | Sqrt | InvSqrt | Rcp | Exp2 | Log2 | Sin | Cos | Ldexp | Saturate | MulLegacy | FmaLegacy
        | ConvFToU | ConvFToS | ConvUToF | ConvSToF | FConvert => true,
        _ => false,
    }
}

fn commutative(op: &IrOp) -> bool {
    use IrOp::*;
    matches!(
        op,
        IAdd | IMul | UMulHi | SMulHi | And | Or | Xor | UMin | UMax | SMin | SMax | LogicalAnd | LogicalOr
            | ICmp(IntCmp::Eq | IntCmp::Ne)
    )
}

/// Definitions [`identity`] looks through: bitcast sources, flush results and every constant's bits (floats too).
#[derive(Default)]
struct Seen {
    cast: HashMap<Value, Value>,
    flushed: std::collections::HashSet<Value>,
    bits: HashMap<Value, u64>,
}

/// The operand a [`numberable`] instruction reduces to by an identity: a select on a known or redundant condition,
/// a neutral constant operand, a bitcast to the operand's own type or back through another bitcast, a flush of a
/// flushed value or of a constant that is not an FP32 denormal.
fn identity(
    op: &IrOp,
    a: &[Value],
    ty: Ty,
    k: impl Fn(Value) -> Option<u64>,
    ty_of: impl Fn(Value) -> Ty,
    seen: &Seen,
) -> Option<Value> {
    let ones = if ty == Ty::Bool { 1 } else { ty.ones() };
    match (op, a) {
        (IrOp::Select, &[c, t, f]) => match k(c) {
            Some(c) => Some(if c != 0 { t } else { f }),
            None => (t == f).then_some(t),
        },
        (IrOp::IAdd | IrOp::Or | IrOp::Xor | IrOp::LogicalOr, &[x, y]) | (IrOp::And | IrOp::LogicalAnd, &[x, y]) => {
            let neutral = if matches!(op, IrOp::And | IrOp::LogicalAnd) { ones } else { 0 };
            if k(y) == Some(neutral) { Some(x) } else { (k(x) == Some(neutral)).then_some(y) }
        }
        (IrOp::ISub | IrOp::Shl | IrOp::LShr | IrOp::AShr, &[x, y]) => (k(y) == Some(0)).then_some(x),
        (IrOp::Bitcast, &[x]) if ty_of(x) == ty => Some(x),
        (IrOp::Bitcast, &[x]) => seen.cast.get(&x).copied().filter(|&src| ty_of(src) == ty),
        (IrOp::DenormFlushF32, &[x]) => {
            let normal = seen.bits.get(&x).is_some_and(|b| b & 0x7F80_0000 != 0 || b & 0x007F_FFFF == 0);
            (normal || seen.flushed.contains(&x)).then_some(x)
        }
        _ => None,
    }
}

/// Post-lowering cleanup on structured SSA: every [`numberable`] integer result that
/// [`fold_consts`](crate::wave64::fold_consts) proves constant becomes a `Const`, every one that reduces to an operand
/// by an [`identity`] (or a phi of one value) becomes that operand, then each numberable instruction equal to one in a
/// dominating position (same block earlier, or a dominating block) is replaced by it. Selections on a now-constant
/// condition are folded by [`fold_branches`] and numbering reruns until none is left; straight chains are joined
/// ([`join_chains`]) and liveness DCE drops the copies. The guest lifts one predicate and one address computation per
/// instruction; this is where they are shared.
pub fn value_number(func: &mut Function) {
    number(func);
    func.dce();
    while fold_branches(func) {
        number(func);
        func.dce();
    }
    join_chains(func);
}

/// Blocks named by a merge instruction (selection merges, loop merges and continue targets).
fn merge_named(func: &Function) -> Vec<bool> {
    let mut named = vec![false; func.blocks.len()];
    for m in func.blocks.iter().filter_map(|b| b.merge) {
        let (a, b) = match m {
            Merge::Selection(x) => (x, x),
            Merge::Loop { merge, cont } => (merge, cont),
        };
        named[a.index()] = true;
        named[b.index()] = true;
    }
    named
}

/// Appends to a block without a merge instruction the successor it branches to when that successor has no other
/// predecessor, no phis and no merge-instruction mention: the structurizer's straight chains become one host block.
fn join_chains(func: &mut Function) {
    let (named, preds) = (merge_named(func), func.preds());
    let mut gone = vec![false; func.blocks.len()];
    for b in 0..func.blocks.len() {
        while let (Terminator::Branch(s), None) = (&func.blocks[b].term, func.blocks[b].merge) {
            let s = s.index();
            let phis = func.blocks[s].insts.iter().any(|i| matches!(i.op, IrOp::Phi(_)));
            if gone[b] || s == b || s == 0 || named[s] || preds[s].len() != 1 || phis {
                break;
            }
            let empty = Block { insts: Vec::new(), term: Terminator::Return, merge: None };
            let next = std::mem::replace(&mut func.blocks[s], empty);
            gone[s] = true;
            for t in next.term.succs() {
                for inst in &mut func.blocks[t.index()].insts {
                    if let IrOp::Phi(ps) = &mut inst.op {
                        ps.iter_mut().filter(|p| p.index() == s).for_each(|p| *p = BlockId(b as u32));
                    }
                }
            }
            let block = &mut func.blocks[b];
            block.insts.extend(next.insts);
            (block.term, block.merge) = (next.term, next.merge);
        }
    }
    let order: Vec<usize> = (0..func.blocks.len()).filter(|&b| !gone[b]).collect();
    func.reorder(&order);
}

/// Selections on a constant condition whose untaken side is the merge block or an empty arm that only branches to
/// it: the header branches straight to the taken side, the empty arm goes, and merge phis drop the dead edge. Folds
/// are undone together if a block a remaining merge instruction names would become unreachable (the taken side may
/// never reach the merge). Returns whether anything changed.
fn fold_branches(func: &mut Function) -> bool {
    let defs = func.defs();
    let preds = func.preds();
    let mut cuts = Vec::new();
    for h in 0..func.blocks.len() {
        let block = &func.blocks[h];
        let (Terminator::CondBranch { cond, t, f }, Some(Merge::Selection(m))) = (&block.term, block.merge) else {
            continue;
        };
        let Some(c) = func.const_of(&defs, *cond) else { continue };
        let (taken, dead) = if c != 0 { (*t, *f) } else { (*f, *t) };
        let arm = &func.blocks[dead.index()];
        let empty = dead != m && arm.insts.is_empty() && arm.merge.is_none() && arm.term == Terminator::Branch(m);
        if taken == dead || !(dead == m || empty && preds[dead.index()] == [h]) {
            continue;
        }
        cuts.push((h, taken, if dead == m { h } else { dead.index() }, m));
    }
    if cuts.is_empty() {
        return false;
    }
    let saved = func.blocks.clone();
    for &(h, taken, from, m) in &cuts {
        func.blocks[h].term = Terminator::Branch(taken);
        func.blocks[h].merge = None;
        for inst in &mut func.blocks[m.index()].insts {
            let IrOp::Phi(ps) = &mut inst.op else { continue };
            if let Some(i) = ps.iter().position(|p| p.index() == from) {
                ps.remove(i);
                inst.args.remove(i);
            }
        }
    }
    let mut live = vec![false; func.blocks.len()];
    for b in cfg::rpo(&func.succs(), 0) {
        live[b] = true;
    }
    if merge_named(func).iter().zip(&live).any(|(&n, &l)| n && !l) {
        func.blocks = saved;
        return false;
    }
    let order: Vec<usize> = (0..func.blocks.len()).filter(|&b| live[b]).collect();
    func.reorder(&order);
    true
}

/// Value-numbering key: operation, operands (sorted when commutative) and result type.
type Key = (IrOp, Vec<Value>, Ty);

fn number(func: &mut Function) {
    let consts = crate::wave64::fold_consts(func);
    let (succs, preds) = (func.succs(), func.preds());
    let dom = cfg::dominators(&succs, &preds);
    let mut table: HashMap<Key, Vec<(usize, Value)>> = HashMap::new();
    let mut repl: Vec<Value> = (0..func.values.len() as u32).map(Value).collect();
    let mut seen = Seen::default();
    let values = &func.values;
    for b in cfg::rpo(&succs, 0) {
        for inst in &mut func.blocks[b].insts {
            for a in &mut inst.args {
                *a = repl[a.index()];
            }
            if let (IrOp::Phi(_), Some(r), Some(&x)) = (&inst.op, inst.result, inst.args.first()) {
                if inst.args.iter().all(|&a| a == x) {
                    repl[r.index()] = x;
                }
                continue;
            }
            let Some(r) = inst.result.filter(|_| numberable(&inst.op)) else { continue };
            let ty = values[r.index()];
            if let Some(k) = consts[r.index()].filter(|_| ty == Ty::Bool || matches!(ty.bits(), 32 | 64)) {
                inst.op = IrOp::Const(k);
                inst.args.clear();
            }
            // A bitcast of a constant is the constant's bits in the new type (an `f32` constant is its bits).
            let same_width = |x: Value| values[x.index()].components() == 1 && values[x.index()].bits() == ty.bits();
            if let (IrOp::Bitcast, &[x]) = (&inst.op, &inst.args[..]) {
                if let Some(&b) = seen.bits.get(&x).filter(|_| ty.components() == 1 && same_width(x)) {
                    inst.op = IrOp::Const(b);
                    inst.args.clear();
                }
            }
            let scalar = |v: Value| Some(values[v.index()]).filter(|t| !t.is_float() && t.components() == 1);
            let k = |v: Value| scalar(v).and(consts[v.index()]);
            if let Some(v) = identity(&inst.op, &inst.args, ty, k, |v| values[v.index()], &seen) {
                repl[r.index()] = v;
                continue;
            }
            match inst.op {
                IrOp::Bitcast => _ = seen.cast.insert(r, inst.args[0]),
                IrOp::DenormFlushF32 => _ = seen.flushed.insert(r),
                IrOp::Const(b) => _ = seen.bits.insert(r, b),
                _ => {}
            }
            let mut args = inst.args.clone();
            if commutative(&inst.op) {
                args.sort_unstable();
            }
            let list = table.entry((inst.op.clone(), args, ty)).or_default();
            match list.iter().find(|(d, _)| dom.dominates(*d, b)) {
                Some(&(_, v)) => repl[r.index()] = v,
                None => list.push((b, r)),
            }
        }
    }
    func.map_all_uses(|v| repl[v.index()]);
}

/// Resources the shader touches; IR [`Res`] values index `buffers`, `images` and `samplers`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resources {
    /// Push fields, ascending.
    pub push: Vec<PushField>,
    /// Constant banks, ascending.
    pub banks: Vec<BankBinding>,
    /// Storage buffers.
    pub buffers: Vec<BufferBinding>,
    /// Images.
    pub images: Vec<ImageBinding>,
    /// Samplers.
    pub samplers: Vec<SamplerBinding>,
    /// Device-address roots.
    pub bda: Vec<BdaRange>,
}

fn apply_alias(func: &mut Function, alias: &HashMap<Value, Value>) {
    if alias.is_empty() {
        return;
    }
    func.map_all_uses(|mut v| {
        while let Some(&n) = alias.get(&v) {
            v = n;
        }
        v
    });
    func.dce();
}

/// Folds `MakeU64(U64Lo x, U64Hi x) = x`, `U64Lo(MakeU64 a b) = a` and `U64Hi(MakeU64 a b) = b`.
pub fn fold_pairs(func: &mut Function) {
    let defs = func.defs();
    let mut alias = HashMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            let Some(r) = inst.result else { continue };
            let def = |v: Value| func.def_inst(&defs, v);
            match inst.op {
                IrOp::MakeU64 => {
                    if let (Some(lo), Some(hi)) = (def(inst.args[0]), def(inst.args[1])) {
                        if lo.op == IrOp::U64Lo && hi.op == IrOp::U64Hi && lo.args == hi.args {
                            alias.insert(r, lo.args[0]);
                        }
                        // A PAL 32-bit table pointer: the low dword of a declared bank address with the code
                        // address's high dword (`s_getpc_b64`; the caller declares that bank as that table) [B LLVM
                        // `AMDGPUUsage` PAL user data; M].
                        let bank = lo.op == IrOp::U64Lo
                            && matches!(def(lo.args[0]).map(|b| &b.op), Some(IrOp::BankAddress(_)));
                        if bank && hi.op == IrOp::Builtin(Builtin::CodeHi) {
                            alias.insert(r, lo.args[0]);
                        }
                    }
                }
                IrOp::U64Lo | IrOp::U64Hi => {
                    if let Some(p) = def(inst.args[0]).filter(|p| p.op == IrOp::MakeU64) {
                        alias.insert(r, p.args[usize::from(inst.op == IrOp::U64Hi)]);
                    }
                }
                _ => {}
            }
        }
    }
    apply_alias(func, &alias);
}

/// Folds `v_writelane` → `v_readlane` spill chains with constant lanes and readlanes of uniform values. Lane indices
/// compare modulo the wave size (RDNA2 wraps them, `lanes` = 32 or 64). A readlane whose lane index is lane-varying is
/// [`LiftError::NonConstantReadlane`].
pub fn read_lane_elimination(func: &mut Function, lanes: u32) -> Result<(), LiftError> {
    let mask = u64::from(lanes - 1);
    let uni = ssa::uniformity(func);
    let defs = func.defs();
    let mut alias = HashMap::new();
    let mut rewrites = Vec::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            let Some(r) = inst.result else { continue };
            match inst.op {
                IrOp::Readlane | IrOp::Writelane => {
                    let lane = inst.args[if inst.op == IrOp::Readlane { 1 } else { 2 }];
                    if !uni[lane.index()] {
                        return Err(LiftError::NonConstantReadlane { offset: inst.offset });
                    }
                    if inst.op == IrOp::Writelane {
                        continue;
                    }
                    let want = func.const_of(&defs, lane).map(|k| k & mask);
                    let mut cur = inst.args[0];
                    let mut depth = 0;
                    loop {
                        if uni[cur.index()] {
                            alias.insert(r, cur);
                            break;
                        }
                        let Some(d) = func.def_inst(&defs, cur).filter(|d| d.op == IrOp::Writelane) else {
                            break;
                        };
                        match (func.const_of(&defs, d.args[2]).map(|k| k & mask), want) {
                            (Some(a), Some(b)) if a == b => {
                                alias.insert(r, d.args[1]);
                                break;
                            }
                            (Some(_), Some(_)) if depth < 256 => {
                                cur = d.args[0];
                                depth += 1;
                            }
                            _ => break,
                        }
                    }
                    if !alias.contains_key(&r) && cur != inst.args[0] {
                        rewrites.push((bi, ii, cur));
                    }
                }
                IrOp::Readfirstlane if uni[inst.args[0].index()] => {
                    alias.insert(r, inst.args[0]);
                }
                _ => {}
            }
        }
    }
    for (b, i, v) in rewrites {
        func.blocks[b].insts[i].args[0] = v;
    }
    apply_alias(func, &alias);
    Ok(())
}

/// How the program uses one image slot (guest offsets of the first access of each kind).
#[derive(Debug, Clone, Copy, Default)]
struct Uses {
    sampled: Option<u32>,
    stored: Option<u32>,
    atomic: Option<u32>,
    queried: Option<u32>,
    /// `image_load_mip`.
    mip: Option<u32>,
    /// Element of a bindless table: its kind was fixed when the slot was made.
    table: bool,
}

/// One image access kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Use {
    Sample,
    Load { mip: bool },
    Store,
    Atomic,
    Query,
}

struct Discover<'a> {
    cfg: &'a LiftConfig,
    res: Resources,
    /// Per image slot.
    uses: Vec<Uses>,
    /// Push offset of the window record once an unrooted access needs it.
    window: Option<u32>,
}

impl Discover<'_> {
    fn push_field(&mut self, offset: u32, bytes: u32) -> Result<(), LiftError> {
        if offset % bytes.min(8) != 0 || offset + bytes > self.cfg.push.max_bytes {
            return Err(LiftError::ResourceUnresolved { offset: 0 });
        }
        let f = PushField { offset, bytes };
        if !self.res.push.contains(&f) {
            self.res.push.push(f);
        }
        Ok(())
    }

    /// Push offset of the window record an unrooted guest address is rebased through (declared on first use);
    /// unrooted accesses without one are unresolved.
    fn window(&mut self, at: u32) -> Result<u32, LiftError> {
        let unresolved = LiftError::ResourceUnresolved { offset: at };
        let w = self.cfg.push.window_offset.ok_or(unresolved)?;
        if w.checked_add(WINDOW_RECORD_BYTES).is_none_or(|end| end > self.cfg.push.max_bytes) {
            return Err(unresolved);
        }
        for k in (0..WINDOW_RECORD_BYTES).step_by(8) {
            self.push_field(w + k, 8)?;
        }
        self.window = Some(w);
        Ok(w)
    }

    fn bank(&mut self, bank: u32, at: u32) -> Result<(), LiftError> {
        if self.res.banks.iter().any(|b| b.bank == bank) {
            return Ok(());
        }
        let push_offset = self.cfg.push.bank_push_offset(bank).ok_or(LiftError::ResourceUnresolved { offset: at })?;
        if let Some(o) = push_offset {
            let bytes = if self.cfg.push.path == ConstantPath::Bda { 8 } else { 4 };
            self.push_field(o, bytes)?;
        }
        let binding = (self.cfg.push.path != ConstantPath::Bda).then_some(bank);
        self.res.banks.push(BankBinding { bank, binding, push_offset });
        Ok(())
    }
}

fn trace_desc(func: &Function, defs: &[Option<(usize, usize)>], v: Value) -> Option<DescSource> {
    let d = func.def_inst(defs, v)?;
    match d.op {
        IrOp::UboLoad(bank) => {
            let offset = u32::try_from(func.const_of(defs, d.args[0])?).ok()?;
            Some(DescSource::Bank { bank, offset })
        }
        IrOp::ScalarLoad => {
            let (bank, k) = scalar_base(func, defs, d.args[0])?;
            // The SMEM byte offset is `imm + 4 i` per dword; a fully constant chain is a static slot.
            let (None, off) = split_const(func, defs, d.args[1]) else { return None };
            let offset = u32::try_from(k.checked_add(off)?).ok()?;
            Some(DescSource::Bank { bank, offset })
        }
        IrOp::PushLoad(offset) => Some(DescSource::Push { offset }),
        IrOp::Bitcast | IrOp::UConvert => trace_desc(func, defs, d.args[0]),
        _ => None,
    }
}

/// Provenance of a traced value: `None` while unknown (a loop phi still being resolved, or only undef arms), else its
/// roots; an empty list is an offset (no root).
type Prov = Option<Vec<DescSource>>;

fn merge_roots(into: &mut Vec<DescSource>, from: Vec<DescSource>) {
    for s in from {
        if !into.contains(&s) {
            into.push(s);
        }
    }
}

/// Fail-closed device-address provenance (I3). In address mode it collects the 64-bit roots of a pointer; in `words`
/// mode the 32-bit push dwords of one half of a split address. Every non-undef select / phi arm must agree on being
/// rooted or an offset; loop phis iterate to a fixed point; the walk is bounded (depth 64, 256 nodes per pass).
/// An EXEC-predicated register write `Select(LaneActive(e), new, old)` under the same `e` as the access predicate
/// contributes only `new`: the lanes that keep `old` do not perform the access.
struct Trace<'a> {
    func: &'a Function,
    defs: &'a [Option<(usize, usize)>],
    at: u32,
    words: bool,
    exec: Option<Value>,
    phis: HashMap<Value, Prov>,
    stack: Vec<Value>,
    done: Vec<Value>,
    steps: usize,
}

impl<'a> Trace<'a> {
    /// Roots of `v` (empty when `v` is not derived from any root).
    fn run(
        func: &'a Function,
        defs: &'a [Option<(usize, usize)>],
        v: Value,
        at: u32,
        words: bool,
        exec: Option<Value>,
    ) -> Result<Vec<DescSource>, LiftError> {
        let mut t =
            Self { func, defs, at, words, exec, phis: HashMap::new(), stack: Vec::new(), done: Vec::new(), steps: 0 };
        for _ in 0..16 {
            let before = t.phis.clone();
            (t.steps, t.done) = (0, Vec::new());
            let r = t.walk(v, 0)?;
            if t.phis == before {
                return Ok(r.unwrap_or_default());
            }
        }
        Err(t.err())
    }

    /// The EXEC operand of a `LaneActive` test.
    fn lane_active(&self, v: Value) -> Option<Value> {
        let d = self.func.def_inst(self.defs, v)?;
        (d.op == IrOp::LaneActive).then(|| d.args[0])
    }

    fn err(&self) -> LiftError {
        LiftError::ResourceUnresolved { offset: self.at }
    }

    fn walk(&mut self, v: Value, depth: u32) -> Result<Prov, LiftError> {
        self.steps += 1;
        if depth > 64 || self.steps > 256 {
            return Err(self.err());
        }
        let Some(d) = self.func.def_inst(self.defs, v) else { return Ok(Some(Vec::new())) };
        let wide = self.func.ty(v).bits() == 64;
        match d.op {
            IrOp::Phi(_) => {
                if self.stack.contains(&v) || self.done.contains(&v) {
                    return Ok(self.phis.get(&v).cloned().flatten());
                }
                self.stack.push(v);
                let r = self.arms(&d.args, depth);
                self.stack.pop();
                let r = r?;
                self.phis.insert(v, r.clone());
                self.done.push(v);
                Ok(r)
            }
            IrOp::Select if self.lane_active(d.args[0]).is_some_and(|e| Some(e) == self.exec) => {
                self.arms(&d.args[1..2], depth)
            }
            IrOp::Select => self.arms(&d.args[1..], depth),
            IrOp::IAdd => {
                let (mut roots, mut unknown) = (Vec::new(), false);
                for &a in &d.args {
                    match self.walk(a, depth + 1)? {
                        Some(r) => merge_roots(&mut roots, r),
                        None => unknown = true,
                    }
                }
                Ok(if roots.is_empty() && unknown { None } else { Some(roots) })
            }
            IrOp::Bitcast | IrOp::UConvert => self.walk(d.args[0], depth + 1),
            IrOp::U64Lo if self.words => self.walk(d.args[0], depth + 1),
            IrOp::PushLoad(offset) if self.words != wide => Ok(Some(vec![DescSource::Push { offset }])),
            IrOp::BankAddress(bank) if !self.words => Ok(Some(vec![DescSource::BankBase { bank }])),
            IrOp::MakeU64 if !self.words => self.pair(d.args[0], d.args[1]).map(Some),
            _ => Ok(Some(Vec::new())),
        }
    }

    /// Select / phi arms: undef arms contribute nothing, the others must all be rooted or all be offsets.
    fn arms(&mut self, args: &[Value], depth: u32) -> Result<Prov, LiftError> {
        let mut out: Prov = None;
        for &a in args {
            if matches!(self.func.def_inst(self.defs, a).map(|d| &d.op), Some(IrOp::Undef)) {
                continue;
            }
            let Some(r) = self.walk(a, depth + 1)? else { continue };
            match &mut out {
                None => out = Some(r),
                Some(o) if o.is_empty() != r.is_empty() => return Err(self.err()),
                Some(o) => merge_roots(o, r),
            }
        }
        Ok(out)
    }

    /// A 64-bit address from two dwords: a pointer read from a constant bank or push data as two halves (`o`, `o + 4`),
    /// or push dwords plus offsets (`v_add_co_u32` + `v_add_co_ci_u32` on a pushed pointer) where the high half reaches
    /// exactly the `o + 4` partner of every dword `o` the low half reaches. Anything else with a rooted half fails.
    fn pair(&mut self, lo: Value, hi: Value) -> Result<Vec<DescSource>, LiftError> {
        if let Some(s) = trace_desc(self.func, self.defs, lo) {
            let next = match s {
                DescSource::Bank { bank, offset } => DescSource::Bank { bank, offset: offset + 4 },
                DescSource::Push { offset } => DescSource::Push { offset: offset + 4 },
                _ => return Err(self.err()),
            };
            return if trace_desc(self.func, self.defs, hi) == Some(next) { Ok(vec![s]) } else { Err(self.err()) };
        }
        let l = Self::run(self.func, self.defs, lo, self.at, true, self.exec)?;
        let h = Self::run(self.func, self.defs, hi, self.at, true, self.exec)?;
        let up: Vec<DescSource> = l
            .iter()
            .filter_map(|s| match *s {
                DescSource::Push { offset } => Some(DescSource::Push { offset: offset + 4 }),
                _ => None,
            })
            .collect();
        if l.is_empty() && h.is_empty() {
            return Ok(Vec::new());
        }
        if up.len() != l.len() || up.len() != h.len() || !up.iter().all(|x| h.contains(x)) {
            return Err(self.err());
        }
        Ok(l)
    }
}

fn scalar_base(func: &Function, defs: &[Option<(usize, usize)>], v: Value) -> Option<(u32, u64)> {
    let d = func.def_inst(defs, v)?;
    match d.op {
        IrOp::BankAddress(bank) => Some((bank, 0)),
        IrOp::IAdd => {
            let (a, b) = (d.args[0], d.args[1]);
            let (base, k) = match (func.const_of(defs, a), func.const_of(defs, b)) {
                (_, Some(k)) => (a, k),
                (Some(k), _) => (b, k),
                _ => return None,
            };
            let (bank, k0) = scalar_base(func, defs, base)?;
            Some((bank, k0.wrapping_add(k)))
        }
        _ => None,
    }
}

fn slot<T: PartialEq>(list: &mut Vec<T>, item: T, same: impl Fn(&T) -> bool) -> u32 {
    if let Some(i) = list.iter().position(same) {
        return i as u32;
    }
    list.push(item);
    list.len() as u32 - 1
}

/// Dword `i` of a descriptor whose dword 0 sits at `s` (`None` for roots that are not byte-addressed tables).
fn advance(s: DescSource, i: u32) -> Option<DescSource> {
    match s {
        DescSource::Bank { bank, offset } => Some(DescSource::Bank { bank, offset: offset.checked_add(4 * i)? }),
        DescSource::Push { offset } => Some(DescSource::Push { offset: offset.checked_add(4 * i)? }),
        _ => None,
    }
}

/// `v` split into a non-constant root (`None` when `v` is constant) plus a constant folded through `IAdd`s.
pub(crate) fn split_const(func: &Function, defs: &[Option<(usize, usize)>], v: Value) -> (Option<Value>, u64) {
    let (mut cur, mut k) = (v, 0u64);
    for _ in 0..16 {
        let Some(d) = func.def_inst(defs, cur).filter(|d| d.op == IrOp::IAdd) else { break };
        match (func.const_of(defs, d.args[0]), func.const_of(defs, d.args[1])) {
            (_, Some(c)) => (cur, k) = (d.args[0], k.wrapping_add(c)),
            (Some(c), _) => (cur, k) = (d.args[1], k.wrapping_add(c)),
            _ => break,
        }
    }
    match func.const_of(defs, cur) {
        Some(c) => (None, k.wrapping_add(c)),
        None => (Some(cur), k),
    }
}

/// A dword read from constant bank `bank` at a dynamic byte offset `root + k`. SMEM offsets are SGPRs, so the offset
/// is wave-uniform by construction.
fn dyn_desc(func: &Function, defs: &[Option<(usize, usize)>], v: Value) -> Option<(u32, Value, u64)> {
    let d = func.def_inst(defs, v)?;
    match d.op {
        IrOp::ScalarLoad => {
            let (bank, k0) = scalar_base(func, defs, d.args[0])?;
            let (root, k) = split_const(func, defs, d.args[1]);
            Some((bank, root?, k0.wrapping_add(k)))
        }
        IrOp::UboLoad(bank) => {
            let (root, k) = split_const(func, defs, d.args[0]);
            Some((bank, root?, k))
        }
        IrOp::Bitcast | IrOp::UConvert => dyn_desc(func, defs, d.args[0]),
        _ => None,
    }
}

/// Source of the descriptor whose dwords are `words` (multi-dword provenance): dword `i` must be the dword at byte
/// `4 i` of one bank / push entry, or every dword must come from one bank at the same dynamic offset plus `4 i`
/// ([`DescSource::DynamicBank`]). Mixed or partially rewritten descriptors fail.
fn desc_source(func: &Function, defs: &[Option<(usize, usize)>], words: &[Value]) -> Option<DescSource> {
    let first = *words.first()?;
    if let Some(s) = trace_desc(func, defs, first) {
        let same = words
            .iter()
            .zip(0u32..)
            .all(|(&w, i)| advance(s, i).is_some_and(|x| trace_desc(func, defs, w) == Some(x)));
        return same.then_some(s);
    }
    let (bank, root, k0) = dyn_desc(func, defs, first)?;
    let same =
        words.iter().zip(0u64..).all(|(&w, i)| dyn_desc(func, defs, w) == Some((bank, root, k0.wrapping_add(4 * i))));
    same.then_some(DescSource::DynamicBank { bank })
}

fn is_static(s: &DescSource) -> bool {
    matches!(s, DescSource::Bank { .. } | DescSource::Push { .. })
}

/// A bindless descriptor: the non-constant root and constant part of its bank byte offset, and its table.
type TableRef = (Value, u64, DescTable);

/// One rewrite decided by the analysis phase of [`discover`].
enum Rewrite {
    /// SMEM load to `UboLoad(bank)` at `offset + k`.
    Ubo(u32, u32),
    /// Resolved descriptor op; the leading descriptor dwords (count) are dropped.
    Resolved(IrOp, usize),
    /// Buffer op on a V# without a static binding: a device-address access through the V# dwords, rebased through the
    /// window record at the push offset.
    VsharpBda(u32),
    /// Device-address access on an unrooted guest address, rebased through the window record at the push offset.
    Window(u32),
    /// Resolved image op with bindless descriptors: the leading descriptor dwords (count) are replaced by one guarded
    /// element index per `(offset root, constant, table)`, image first, then sampler.
    Indexed(IrOp, usize, Vec<TableRef>),
}

impl Discover<'_> {
    fn bda_root(&mut self, source: DescSource, writable: bool, atomic: bool, at: u32) -> Result<(), LiftError> {
        let item = BdaRange { source, writable, atomic };
        let s = slot(&mut self.res.bda, item, |b| b.source == source) as usize;
        self.res.bda[s].writable |= writable;
        self.res.bda[s].atomic |= atomic;
        match source {
            DescSource::BankBase { bank } | DescSource::DynamicBank { bank } => self.bank(bank, at),
            _ => Ok(()),
        }
    }

    /// Image slot of the single descriptor at `source`. Its kind is settled by [`Self::settle_images`] once every
    /// access is known: a location the program only loads, samples or queries is a sampled image (loads become
    /// `OpImageFetch`, so formats without `STORAGE_IMAGE` work); any store or atomic makes it a storage image.
    fn image(&mut self, source: DescSource, dim: ImageDim, u: Use, at: u32) -> u32 {
        let item = ImageBinding { binding: 0, source, dim, kind: ImageKind::Sampled, count: 1, stride: 0 };
        let s = slot(&mut self.res.images, item, |b| b.source == source && b.dim == dim && b.stride == 0) as usize;
        if s == self.uses.len() {
            self.uses.push(Uses::default());
        }
        let x = &mut self.uses[s];
        let first = |o: &mut Option<u32>| *o = o.or(Some(at));
        match u {
            Use::Sample => first(&mut x.sampled),
            Use::Load { mip: true } => first(&mut x.mip),
            Use::Load { mip: false } => {}
            Use::Store => first(&mut x.stored),
            Use::Atomic => first(&mut x.atomic),
            Use::Query => first(&mut x.queried),
        }
        s as u32
    }

    /// Fixes the kind of every single-descriptor image slot and refuses the combinations SPIR-V cannot express: a
    /// storage image has no sampler access, no level count or per-LOD size (`OpImageQuerySize` only) and no mip
    /// operand on `OpImageRead`.
    fn settle_images(&mut self) -> Result<(), LiftError> {
        for (img, u) in self.res.images.iter_mut().zip(&self.uses) {
            if u.table {
                continue;
            }
            img.kind = match (u.atomic, u.stored) {
                (Some(_), _) => ImageKind::StorageAtomic,
                (None, Some(_)) => ImageKind::Storage,
                (None, None) => ImageKind::Sampled,
            };
            if img.kind == ImageKind::Sampled {
                continue;
            }
            if let Some(offset) = u.sampled {
                return Err(LiftError::ResourceUnresolved { offset });
            }
            if let Some(offset) = u.queried {
                return Err(LiftError::UnsupportedOp { offset, op: "image_get_resinfo on a storage image" });
            }
            if let Some(offset) = u.mip {
                return Err(LiftError::UnsupportedOp { offset, op: "image_load_mip on a storage image" });
            }
        }
        Ok(())
    }

    /// The declared table a descriptor of `words` dwords loaded at run-time bank byte `root + k0` indexes: the one
    /// whose range holds the constant part, else the bank's only table. Anything else is unresolved.
    fn table(&self, bank: u32, k0: u64, words: usize, at: u32) -> Result<DescTable, LiftError> {
        let fits = |t: &&DescTable| {
            let end = u64::from(t.offset) + u64::from(t.stride) * u64::from(t.len);
            t.bank == bank && t.len != 0 && u64::from(t.stride) >= 4 * words as u64 && end <= u64::from(u32::MAX)
        };
        let inside = |t: &&DescTable| {
            let o = u64::from(t.offset);
            (o..o + u64::from(t.stride) * u64::from(t.len)).contains(&k0)
        };
        let mut all = self.cfg.tables.iter().filter(fits);
        if let Some(t) = all.clone().find(inside) {
            return Ok(*t);
        }
        match (all.next(), all.next()) {
            (Some(t), None) => Ok(*t),
            _ => Err(LiftError::ResourceUnresolved { offset: at }),
        }
    }

    /// Array binding `T[len]` of table `t` for one `(dim, kind)`.
    fn table_image(&mut self, t: DescTable, dim: ImageDim, u: Use) -> u32 {
        let kind = match u {
            Use::Store => ImageKind::Storage,
            Use::Atomic => ImageKind::StorageAtomic,
            Use::Sample | Use::Load { .. } | Use::Query => ImageKind::Sampled,
        };
        let source = DescSource::Bank { bank: t.bank, offset: t.offset };
        let item = ImageBinding { binding: 0, source, dim, kind, count: t.len, stride: t.stride };
        let same = |b: &ImageBinding| *b == item;
        let s = slot(&mut self.res.images, item, same) as usize;
        if s == self.uses.len() {
            self.uses.push(Uses { table: true, ..Uses::default() });
        }
        s as u32
    }

    /// Slot and bindless table (if any) of the sampler whose S# dwords are `words`.
    fn sampler(
        &mut self,
        func: &Function,
        defs: &[Option<(usize, usize)>],
        words: &[Value],
        at: u32,
    ) -> Result<(u32, Option<TableRef>), LiftError> {
        let unresolved = LiftError::ResourceUnresolved { offset: at };
        match desc_source(func, defs, words).ok_or(unresolved)? {
            source if is_static(&source) => {
                let item = SamplerBinding { binding: 0, source, count: 1, stride: 0 };
                Ok((slot(&mut self.res.samplers, item, |b| b.source == source && b.stride == 0), None))
            }
            DescSource::DynamicBank { bank } => {
                let (_, root, k0) = dyn_desc(func, defs, words[0]).ok_or(unresolved)?;
                let t = self.table(bank, k0, words.len(), at)?;
                let source = DescSource::Bank { bank: t.bank, offset: t.offset };
                let item = SamplerBinding { binding: 0, source, count: t.len, stride: t.stride };
                Ok((slot(&mut self.res.samplers, item, |b| *b == item), Some((root, k0, t))))
            }
            _ => Err(unresolved),
        }
    }

    /// Analysis phase: validates `inst` and records the bindings it needs.
    fn inspect(
        &mut self,
        func: &Function,
        defs: &[Option<(usize, usize)>],
        inst: &Inst,
    ) -> Result<Option<Rewrite>, LiftError> {
        let at = inst.offset;
        let unresolved = LiftError::ResourceUnresolved { offset: at };
        let writable =
            matches!(inst.op, IrOp::BufferStore(_) | IrOp::BufferAtomic(..) | IrOp::BdaStore | IrOp::BdaAtomic(_));
        let atomic = matches!(inst.op, IrOp::BufferAtomic(..) | IrOp::BdaAtomic(_));
        match inst.op.clone() {
            IrOp::ScalarLoad => {
                let (bank, k) = scalar_base(func, defs, inst.args[0]).ok_or(unresolved)?;
                let k = u32::try_from(k).map_err(|_| unresolved)?;
                self.bank(bank, at)?;
                Ok(Some(Rewrite::Ubo(bank, k)))
            }
            IrOp::UboLoad(bank) | IrOp::BankAddress(bank) => self.bank(bank, at).map(|()| None),
            IrOp::PushLoad(offset) => {
                let bytes = if inst.result.is_some_and(|r| func.ty(r).bits() == 64) { 8 } else { 4 };
                self.push_field(offset, bytes).map(|()| None)
            }
            op @ (IrOp::BufferLoad(r) | IrOp::BufferStore(r) | IrOp::BufferAtomic(r, _)) => {
                let Some(n) = r.pending_words() else { return Ok(None) };
                let words = inst.args.get(..n).ok_or(unresolved)?;
                let source = match desc_source(func, defs, words) {
                    Some(s) if is_static(&s) => s,
                    Some(s @ DescSource::DynamicBank { .. }) if n == 4 && self.cfg.allow_unrooted_bda => {
                        let w = self.window(at)?;
                        return self.bda_root(s, writable, atomic, at).map(|()| Some(Rewrite::VsharpBda(w)));
                    }
                    None if n == 4 && self.cfg.allow_unrooted_bda => {
                        let w = self.window(at)?;
                        let s = DescSource::WindowRelative;
                        return self.bda_root(s, writable, atomic, at).map(|()| Some(Rewrite::VsharpBda(w)));
                    }
                    _ => return Err(unresolved),
                };
                let item = BufferBinding { binding: 0, source, writable, atomic };
                let s = slot(&mut self.res.buffers, item, |b| b.source == source);
                let b = &mut self.res.buffers[s as usize];
                b.writable |= writable;
                b.atomic |= atomic;
                let op = match op {
                    IrOp::BufferLoad(_) => IrOp::BufferLoad(Res(s)),
                    IrOp::BufferStore(_) => IrOp::BufferStore(Res(s)),
                    IrOp::BufferAtomic(_, a) => IrOp::BufferAtomic(Res(s), a),
                    other => other,
                };
                Ok(Some(Rewrite::Resolved(op, n)))
            }
            op @ (IrOp::ImageLoad(ir)
            | IrOp::ImageStore(ir)
            | IrOp::ImageSample(ir)
            | IrOp::ImageSampleOp(ir, _)
            | IrOp::ImageQuery(ir)
            | IrOp::ImageAtomic(ir, _)) => {
                let Some(n) = ir.image.pending_words() else { return Ok(None) };
                let sampled = matches!(op, IrOp::ImageSample(_) | IrOp::ImageSampleOp(..));
                let ns = if sampled { ir.sampler.pending_words().ok_or(unresolved)? } else { 0 };
                let words = inst.args.get(..n + ns).ok_or(unresolved)?;
                let u = match op {
                    IrOp::ImageSample(_) | IrOp::ImageSampleOp(..) => Use::Sample,
                    IrOp::ImageAtomic(..) => Use::Atomic,
                    IrOp::ImageQuery(_) => Use::Query,
                    IrOp::ImageStore(_) => Use::Store,
                    // `[desc.., coord, (lod), pred]`.
                    _ => Use::Load { mip: inst.args.len() == n + 3 },
                };
                // `OpImageFetch` / `OpImageRead` cannot address a cube: texel access goes through a 2D-array binding.
                if ir.dim.is_cube() && u != Use::Sample {
                    return Err(LiftError::UnsupportedOp { offset: at, op: "texel access to a cube binding" });
                }
                let mut dynamic = Vec::new();
                let mut r = ImgRes { indexed: 0, ..ir };
                match desc_source(func, defs, &words[..n]).ok_or(unresolved)? {
                    source if is_static(&source) => r.image = Res(self.image(source, ir.dim, u, at)),
                    DescSource::DynamicBank { bank } => {
                        let (_, root, k0) = dyn_desc(func, defs, words[0]).ok_or(unresolved)?;
                        let t = self.table(bank, k0, n, at)?;
                        r.image = Res(self.table_image(t, ir.dim, u));
                        r.indexed |= 1;
                        dynamic.push((root, k0, t));
                    }
                    _ => return Err(unresolved),
                }
                if sampled {
                    let (s, table) = self.sampler(func, defs, &words[n..], at)?;
                    r.sampler = Res(s);
                    if let Some(t) = table {
                        r.indexed |= 2;
                        dynamic.push(t);
                    }
                }
                if !dynamic.is_empty() && !self.cfg.target.nonuniform_indexing {
                    return Err(LiftError::MissingCap { offset: at, cap: "shaderSampledImageArrayNonUniformIndexing" });
                }
                let op = match op {
                    IrOp::ImageLoad(_) => IrOp::ImageLoad(r),
                    IrOp::ImageStore(_) => IrOp::ImageStore(r),
                    IrOp::ImageSample(_) => IrOp::ImageSample(r),
                    IrOp::ImageSampleOp(_, s) => IrOp::ImageSampleOp(r, s),
                    IrOp::ImageQuery(_) => IrOp::ImageQuery(r),
                    IrOp::ImageAtomic(_, a) => IrOp::ImageAtomic(r, a),
                    other => other,
                };
                Ok(Some(if dynamic.is_empty() {
                    Rewrite::Resolved(op, n + ns)
                } else {
                    Rewrite::Indexed(op, n + ns, dynamic)
                }))
            }
            IrOp::BdaLoad | IrOp::BdaStore | IrOp::BdaAtomic(_) => {
                let pred = inst.args.last().and_then(|&p| func.def_inst(defs, p));
                let exec = pred.filter(|d| d.op == IrOp::LaneActive).map(|d| d.args[0]);
                // `allow_unrooted_bda`: an address with no declared root is a raw guest address inside the mapped
                // window ([`DescSource::WindowRelative`]), rebased and range-checked through the window record,
                // instead of a resolution failure. It is never dereferenced as a host address.
                match Trace::run(func, defs, inst.args[0], at, false, exec) {
                    Ok(roots) if !roots.is_empty() => {
                        for source in roots {
                            self.bda_root(source, writable, atomic, at)?;
                        }
                        Ok(None)
                    }
                    _ if self.cfg.allow_unrooted_bda => {
                        let w = self.window(at)?;
                        self.bda_root(DescSource::WindowRelative, writable, atomic, at)?;
                        Ok(Some(Rewrite::Window(w)))
                    }
                    Ok(_) => Err(unresolved),
                    Err(e) => Err(e),
                }
            }
            IrOp::LdsLoad | IrOp::LdsStore | IrOp::LdsAtomic(_) if self.cfg.abi.lds_bytes == 0 => Err(unresolved),
            _ => Ok(None),
        }
    }
}

/// Instructions inserted ahead of one rewritten instruction.
struct Pre {
    at: u32,
    insts: Vec<Inst>,
}

impl Pre {
    fn op(&mut self, func: &mut Function, op: IrOp, args: Vec<Value>, ty: Ty) -> Value {
        let r = func.new_value(ty);
        self.insts.push(Inst { result: Some(r), op, args, offset: self.at });
        r
    }

    fn k(&mut self, func: &mut Function, k: u32) -> Value {
        self.op(func, IrOp::Const(u64::from(k)), vec![], Ty::U32)
    }

    /// `(x & mask) == k` on the dword `x`.
    fn field_is(&mut self, func: &mut Function, x: Value, mask: u32, k: u32) -> Value {
        let m = self.k(func, mask);
        let f = self.op(func, IrOp::And, vec![x, m], Ty::U32);
        let k = self.k(func, k);
        self.op(func, IrOp::ICmp(IntCmp::Eq), vec![f, k], Ty::Bool)
    }

    /// Rebases the guest address `g` of a 4-byte access through the window record at push byte `w` (RFC §5:
    /// `host = host_base + (g - guest_base)`). Returns the host address and whether the access is valid: the whole
    /// access inside the window (`g >= guest_base && g - guest_base + 4 <= bytes`; the subtraction wraps, so `g` below
    /// the base fails too) and 4-byte aligned. The caller predicates the access on the second value.
    fn rebase(&mut self, func: &mut Function, w: u32, g: Value) -> (Value, Value) {
        let guest = self.op(func, IrOp::PushLoad(w), vec![], Ty::U64);
        let host = self.op(func, IrOp::PushLoad(w + 8), vec![], Ty::U64);
        let bytes = self.op(func, IrOp::PushLoad(w + 16), vec![], Ty::U64);
        let rel = self.op(func, IrOp::ISub, vec![g, guest], Ty::U64);
        let four = self.op(func, IrOp::Const(4), vec![], Ty::U64);
        let room = self.op(func, IrOp::ICmp(IntCmp::ULe), vec![four, bytes], Ty::Bool);
        let last = self.op(func, IrOp::ISub, vec![bytes, four], Ty::U64);
        let inside = self.op(func, IrOp::ICmp(IntCmp::ULe), vec![rel, last], Ty::Bool);
        let lo = self.op(func, IrOp::U64Lo, vec![g], Ty::U32);
        let aligned = self.field_is(func, lo, 3, 0);
        let ok = self.op(func, IrOp::LogicalAnd, vec![room, inside], Ty::Bool);
        let ok = self.op(func, IrOp::LogicalAnd, vec![ok, aligned], Ty::Bool);
        let addr = self.op(func, IrOp::IAdd, vec![host, rel], Ty::U64);
        (addr, ok)
    }
}

/// Rewrite phase: applies one decision to `func.blocks[bi].insts[ii]`.
fn apply(func: &mut Function, bi: usize, ii: usize, rw: Rewrite) {
    let i = &mut func.blocks[bi].insts[ii];
    let (offset, old, args) = (i.offset, i.op.clone(), std::mem::take(&mut i.args));
    let mut pre = Pre { at: offset, insts: Vec::new() };
    let (op, args) = match rw {
        Rewrite::Ubo(bank, k) => {
            let mut off = args[1];
            if k != 0 {
                let c = pre.k(func, k);
                off = pre.op(func, IrOp::IAdd, vec![off, c], Ty::U32);
            }
            (IrOp::UboLoad(bank), vec![off])
        }
        Rewrite::Resolved(op, n) => (op, args[n..].to_vec()),
        Rewrite::Indexed(op, n, tables) => {
            // Element `k = (o - offset) / stride` is valid iff `(o - offset) % stride == 0 && k < len` (the
            // subtraction wraps, so an offset below the table fails the range test). An invalid element indexes 0
            // and clears the predicate: loads read 0, stores and atomics are dropped.
            let mut rest = args[n..].to_vec();
            let last = rest.len() - 1;
            let mut lead = Vec::with_capacity(tables.len() + rest.len());
            for (root, k0, t) in tables {
                let k = pre.k(func, k0 as u32);
                let o = pre.op(func, IrOp::IAdd, vec![root, k], Ty::U32);
                let (base, stride, len, zero) = (pre.k(func, t.offset), pre.k(func, t.stride), pre.k(func, t.len), pre.k(func, 0));
                let rel = pre.op(func, IrOp::ISub, vec![o, base], Ty::U32);
                let q = pre.op(func, IrOp::UDiv, vec![rel, stride], Ty::U32);
                let m = pre.op(func, IrOp::UMod, vec![rel, stride], Ty::U32);
                let aligned = pre.op(func, IrOp::ICmp(IntCmp::Eq), vec![m, zero], Ty::Bool);
                let inside = pre.op(func, IrOp::ICmp(IntCmp::ULt), vec![q, len], Ty::Bool);
                let ok = pre.op(func, IrOp::LogicalAnd, vec![aligned, inside], Ty::Bool);
                lead.push(pre.op(func, IrOp::Select, vec![ok, q, zero], Ty::U32));
                rest[last] = pre.op(func, IrOp::LogicalAnd, vec![rest[last], ok], Ty::Bool);
            }
            lead.extend(rest);
            (op, lead)
        }
        Rewrite::Window(w) => {
            let mut a = args;
            let last = a.len() - 1;
            let (addr, ok) = pre.rebase(func, w, a[0]);
            a[0] = addr;
            a[last] = pre.op(func, IrOp::LogicalAnd, vec![a[last], ok], Ty::Bool);
            (old, a)
        }
        Rewrite::VsharpBda(w) => {
            // V# [A: RDNA2 ISA buffer resource]: base = dword0 | dword1[15:0] << 32, stride = dword1[29:16],
            // swizzle_enable = dword1[31], num_records = dword2, add_tid_enable = dword3[23], oob_select =
            // dword3[29:28], type = dword3[31:30]. Only raw buffers are in bounds ([`DescSource::DynamicBank`]): stride,
            // swizzle, add_tid and type 0, and oob_select 3 (`offset + 4 <= num_records`) or 2 (`num_records != 0`).
            // Structured modes and other encodings are treated as fully out of range (loads 0, stores dropped)
            // rather than guessed. DST_SEL / FORMAT do not apply to the untyped dword accesses lifted here.
            let (d, rest) = args.split_at(4);
            let (off, pred) = (rest[0], rest[rest.len() - 1]);
            let lo16 = pre.k(func, 0xFFFF);
            let hi = pre.op(func, IrOp::And, vec![d[1], lo16], Ty::U32);
            let base = pre.op(func, IrOp::MakeU64, vec![d[0], hi], Ty::U64);
            let off64 = pre.op(func, IrOp::UConvert, vec![off], Ty::U64);
            let addr = pre.op(func, IrOp::IAdd, vec![base, off64], Ty::U64);
            let inside = pre.op(func, IrOp::ICmp(IntCmp::ULt), vec![off, d[2]], Ty::Bool);
            let room = pre.op(func, IrOp::ISub, vec![d[2], off], Ty::U32);
            let four = pre.k(func, 4);
            let fits = pre.op(func, IrOp::ICmp(IntCmp::ULe), vec![four, room], Ty::Bool);
            let ranged = pre.op(func, IrOp::LogicalAnd, vec![inside, fits], Ty::Bool);
            let zero = pre.k(func, 0);
            let nonempty = pre.op(func, IrOp::ICmp(IntCmp::Ne), vec![d[2], zero], Ty::Bool);
            let raw = pre.field_is(func, d[1], 0xBFFF_0000, 0);
            let mode3 = pre.field_is(func, d[3], 0xF080_0000, 0x3000_0000);
            let mode2 = pre.field_is(func, d[3], 0xF080_0000, 0x2000_0000);
            let ok3 = pre.op(func, IrOp::LogicalAnd, vec![mode3, ranged], Ty::Bool);
            let ok2 = pre.op(func, IrOp::LogicalAnd, vec![mode2, nonempty], Ty::Bool);
            let ok = pre.op(func, IrOp::LogicalOr, vec![ok3, ok2], Ty::Bool);
            let ok = pre.op(func, IrOp::LogicalAnd, vec![ok, raw], Ty::Bool);
            let (addr, in_window) = pre.rebase(func, w, addr);
            let ok = pre.op(func, IrOp::LogicalAnd, vec![ok, in_window], Ty::Bool);
            let p = pre.op(func, IrOp::LogicalAnd, vec![pred, ok], Ty::Bool);
            let mut a = vec![addr];
            a.extend(&rest[1..rest.len() - 1]);
            a.push(p);
            let op = match old {
                IrOp::BufferStore(_) => IrOp::BdaStore,
                IrOp::BufferAtomic(_, k) => IrOp::BdaAtomic(k),
                _ => IrOp::BdaLoad,
            };
            (op, a)
        }
    };
    let b = &mut func.blocks[bi].insts;
    b[ii].op = op;
    b[ii].args = args;
    b.splice(ii..ii, pre.insts);
}

/// Resolves every descriptor-backed op to a binding slot (or, for a V# without one, a device-address access), every
/// SMEM load to a constant-bank load and every device address to a declared root. Bindings: banks at
/// `binding = bank`, then buffers, images and samplers. An analysis phase reads the function immutably; the rewrite
/// phase then applies its decisions back to front so earlier indices stay valid.
pub fn discover(func: &mut Function, cfg: &LiftConfig) -> Result<Resources, LiftError> {
    fold_pairs(func);
    let defs = func.defs();
    let mut st = Discover { cfg, res: Resources::default(), uses: Vec::new(), window: None };
    let mut plan = Vec::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(rw) = st.inspect(func, &defs, inst)? {
                plan.push((bi, ii, rw));
            }
        }
    }
    st.settle_images()?;
    // The window record must not alias another push field (a bank address or guest push data).
    if let Some(w) = st.window {
        let end = w + WINDOW_RECORD_BYTES;
        let own = |f: &PushField| f.offset >= w && f.offset + f.bytes <= end && f.bytes == 8 && (f.offset - w) % 8 == 0;
        if st.res.push.iter().any(|f| !own(f) && f.offset < end && w < f.offset + f.bytes) {
            return Err(LiftError::ResourceUnresolved { offset: 0 });
        }
    }
    for (bi, ii, rw) in plan.into_iter().rev() {
        apply(func, bi, ii, rw);
    }
    func.dce();
    prune_banks(func, &mut st.res);
    st.res.push.sort();
    st.res.banks.sort_by_key(|b| b.bank);
    let mut next = st.res.banks.iter().filter_map(|b| b.binding).max().map_or(0, |m| m + 1);
    for b in &mut st.res.buffers {
        b.binding = next;
        next += 1;
    }
    for b in &mut st.res.images {
        b.binding = next;
        next += 1;
    }
    for b in &mut st.res.samplers {
        b.binding = next;
        next += 1;
    }
    Ok(st.res)
}

/// Drops the banks whose every use was resolved away (a descriptor table read only to fetch T#/S#/V# words that
/// became binding slots), with the push field that carried their address unless guest code still reads it.
fn prune_banks(func: &Function, res: &mut Resources) {
    let insts = || func.blocks.iter().flat_map(|b| &b.insts);
    let used = |bank: u32| insts().any(|i| matches!(i.op, IrOp::UboLoad(b) | IrOp::BankAddress(b) if b == bank));
    let read = |o: u32| insts().any(|i| i.op == IrOp::PushLoad(o));
    let (keep, dead): (Vec<_>, Vec<_>) = res.banks.drain(..).partition(|b| used(b.bank));
    res.banks = keep;
    for o in dead.iter().filter_map(|b| b.push_offset) {
        if !read(o) {
            res.push.retain(|f| f.offset != o);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PushLayout;
    use std::collections::HashMap;

    /// Window record: guest base, host base, size.
    const GUEST: u64 = 0x1_0000_0000;
    const HOST: u64 = 0x7000_0000_0000;
    const BYTES: u64 = 0x1000;
    const WINDOW: u32 = 200;

    fn loose(window: Option<u32>) -> LiftConfig {
        let push = PushLayout { window_offset: window, ..PushLayout::default() };
        LiftConfig { allow_unrooted_bda: true, push, ..LiftConfig::default() }
    }

    /// One always-active store through an unrooted address (`vsharp = None`) or a constant V# at `addr` (the offset).
    fn store(vsharp: Option<[u32; 4]>, addr: u64) -> Function {
        let mut f = Function::new();
        let mut b = f.at(Function::ENTRY);
        let (data, pred) = (b.u32(7), b.bool(true));
        match vsharp {
            None => {
                let a = b.cnst(Ty::U64, addr);
                b.void(IrOp::BdaStore, &[a, data, pred]);
            }
            Some(w) => {
                let mut args: Vec<Value> = w.iter().map(|&x| b.u32(x)).collect();
                let off = b.u32(addr as u32);
                args.extend([off, data, pred]);
                b.void(IrOp::BufferStore(Res::unresolved(4)), &args);
            }
        }
        f
    }

    /// Runs discovery, then evaluates the straight-line entry block: the rewritten store's `(address, predicate)`.
    fn lowered(f: &mut Function, cfg: &LiftConfig) -> Result<(u64, bool), LiftError> {
        discover(f, cfg)?;
        let mut v: HashMap<Value, u64> = HashMap::new();
        for i in &f.blocks[0].insts {
            let a: Vec<u64> = i.args.iter().map(|x| v.get(x).copied().unwrap_or(0)).collect();
            if i.op == IrOp::BdaStore {
                return Ok((a[0], a[a.len() - 1] != 0));
            }
            let Some(r) = i.result else { continue };
            let bits = f.ty(r).bits();
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            let x = match &i.op {
                IrOp::Const(k) => *k,
                IrOp::PushLoad(o) => [GUEST, HOST, BYTES][((*o - WINDOW) / 8) as usize],
                IrOp::And | IrOp::LogicalAnd => a[0] & a[1],
                IrOp::Or | IrOp::LogicalOr => a[0] | a[1],
                IrOp::IAdd => a[0].wrapping_add(a[1]),
                IrOp::ISub => a[0].wrapping_sub(a[1]),
                IrOp::MakeU64 => a[0] | a[1] << 32,
                IrOp::UConvert | IrOp::U64Lo => a[0],
                IrOp::ICmp(c) => u64::from(match c {
                    IntCmp::Eq => a[0] == a[1],
                    IntCmp::Ne => a[0] != a[1],
                    IntCmp::ULt => a[0] < a[1],
                    IntCmp::ULe => a[0] <= a[1],
                    _ => return Err(LiftError::UnsupportedOp { offset: 0, op: "eval" }),
                }),
                _ => return Err(LiftError::UnsupportedOp { offset: 0, op: i.op.name() }),
            };
            v.insert(r, x & mask);
        }
        Err(LiftError::UnsupportedOp { offset: 0, op: "no BdaStore" })
    }

    /// Finding 1: an unrooted guest address is never dereferenced raw. Without a window record it is refused; with one
    /// it is rebased (`host + (g - guest)`) and only a 4-byte aligned access wholly inside the window is enabled.
    #[test]
    fn unrooted_address_rebased_and_checked() {
        for cfg in [LiftConfig::default(), loose(None), loose(Some(WINDOW - 4)), loose(Some(240))] {
            let e = lowered(&mut store(None, GUEST), &cfg);
            assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{e:?}");
        }
        let cases = [
            (GUEST, true),
            (GUEST + 0x10, true),
            (GUEST + BYTES - 4, true),
            (GUEST + BYTES - 3, false),
            (GUEST + 0x12, false),
            (GUEST + BYTES, false),
            (GUEST - 4, false),
            (0xDEAD_BEEF_0000, false),
            (u64::MAX - 3, false),
        ];
        for (g, ok) in cases {
            let r = lowered(&mut store(None, g), &loose(Some(WINDOW)));
            assert_eq!(r.map(|(_, p)| p), Ok(ok), "guest {g:#x}");
            if ok {
                assert_eq!(r.map(|(a, _)| a), Ok(HOST + (g - GUEST)), "guest {g:#x}");
            }
        }
    }

    /// V# at guest `GUEST + 0x100` with `dword1` high bits `w1`, `num_records` and `dword3`.
    fn vsharp(w1: u32, records: u32, w3: u32) -> [u32; 4] {
        let base = GUEST + 0x100;
        [base as u32, (base >> 32) as u32 | w1, records, w3]
    }

    /// Finding 8: a dynamic V# honours word 3: `OOB_SELECT` 3 checks `offset + 4 <= num_records`, 2 only
    /// `num_records != 0`; structured modes, `ADD_TID_ENABLE`, a non-buffer `TYPE`, a stride or swizzle are out of
    /// range; the base is still rebased and window-checked.
    #[test]
    fn dynamic_vsharp_oob_select() {
        let (raw, m2) = (3 << 28, 2 << 28);
        let cases = [
            (vsharp(0, 64, raw), 60, true),
            (vsharp(0, 64, raw), 61, false),
            (vsharp(0, 64, raw), 64, false),
            (vsharp(0, 0, raw), 0, false),
            (vsharp(0, 1, m2), 400, true),
            (vsharp(0, 0, m2), 0, false),
            (vsharp(0, 1, m2), 0x1000, false),
            (vsharp(0, 64, 0), 0, false),
            (vsharp(0, 64, 1 << 28), 0, false),
            (vsharp(0, 64, raw | 1 << 23), 0, false),
            (vsharp(0, 64, raw | 1 << 30), 0, false),
            (vsharp(16 << 16, 64, raw), 0, false),
            (vsharp(1 << 31, 64, raw), 0, false),
            (vsharp(0, 64, raw | 0xFFF | 0x7F << 12), 8, true),
        ];
        for (w, off, ok) in cases {
            let r = lowered(&mut store(Some(w), off), &loose(Some(WINDOW)));
            assert_eq!(r.map(|(_, p)| p), Ok(ok), "{w:x?} + {off}");
            if ok {
                assert_eq!(r.map(|(a, _)| a), Ok(HOST + 0x100 + off), "{w:x?} + {off}");
            }
        }
        let e = lowered(&mut store(Some(vsharp(0, 64, raw)), 0), &loose(None));
        assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{e:?}");
    }

    /// A constant inner selection whose taken arm returns leaves its merge (which only branches on to the live
    /// outer merge) unreachable: the outer merge phi drops that edge instead of naming a removed block.
    #[test]
    fn fold_drops_phi_edge_from_dead_merge() {
        let mut f = Function::new();
        let [b1, b2, b3, b4, b5] = [(); 5].map(|_| f.add_block());
        let mut b = f.at(Function::ENTRY);
        let x = b.op(IrOp::PushLoad(0), &[], Ty::U32);
        let (zero, k, u, v) = (b.u32(0), b.bool(true), b.u32(1), b.u32(2));
        let c = b.icmp(IntCmp::Eq, x, zero);
        b.term(Terminator::CondBranch { cond: c, t: b1, f: b4 });
        for (at, t) in [(b1, Terminator::CondBranch { cond: k, t: b2, f: b3 }), (b3, Terminator::Branch(b5))] {
            b.switch_to(at);
            b.term(t);
        }
        b.switch_to(b4);
        b.term(Terminator::Branch(b5));
        b.switch_to(b5);
        b.op(IrOp::Phi(vec![b3, b4]), &[u, v], Ty::U32);
        f.block_mut(Function::ENTRY).merge = Some(Merge::Selection(b5));
        f.block_mut(b1).merge = Some(Merge::Selection(b3));
        assert!(fold_branches(&mut f));
        let n = f.blocks.len();
        let phi = f.blocks.iter().flat_map(|b| &b.insts).find(|i| matches!(i.op, IrOp::Phi(_)));
        let (ps, args) = match phi {
            Some(Inst { op: IrOp::Phi(ps), args, .. }) => (ps.as_slice(), args.as_slice()),
            _ => (&[][..], &[][..]),
        };
        assert_eq!((ps.len(), args), (1, &[v][..]));
        assert!(ps.iter().all(|p| p.index() < n) && n == 5);
    }
}
