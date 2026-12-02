//! SSA passes before structurisation: 64-bit pair folding, ReadLaneElimination (spec 02 inv 9) and resource
//! discovery against the Slice 2 push layout (spec 10 §3). Discovery fails closed: every descriptor, bank load and
//! device address must trace to declared entry state, else [`LiftError::ResourceUnresolved`].

use crate::config::{
    BankBinding, BdaRange, BufferBinding, ConstantPath, DescSource, ImageBinding, ImageDim, ImageKind, LiftConfig,
    LiftError, PushField, SamplerBinding, WINDOW_RECORD_BYTES,
};
use crate::ir::{Function, ImgRes, Inst, IntCmp, IrOp, Res, Ty, Value};
use crate::ssa;
use std::collections::HashMap;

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

struct Discover<'a> {
    cfg: &'a LiftConfig,
    res: Resources,
    /// Per image slot: only size queries so far (its kind is still open).
    query_only: Vec<bool>,
    /// Per image slot: guest offset of its first size query.
    queried: Vec<Option<u32>>,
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
            let offset = u32::try_from(k.checked_add(func.const_of(defs, d.args[1])?)?).ok()?;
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
fn split_const(func: &Function, defs: &[Option<(usize, usize)>], v: Value) -> (Option<Value>, u64) {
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

    /// Image slot for `source`; `kind = None` (a size query) adopts whatever kind the other accesses need.
    fn image(&mut self, source: DescSource, dim: ImageDim, kind: Option<ImageKind>, at: u32) -> Result<u32, LiftError> {
        let item = ImageBinding { binding: 0, source, dim, kind: kind.unwrap_or(ImageKind::Sampled) };
        let s = slot(&mut self.res.images, item, |b| b.source == source && b.dim == dim) as usize;
        if s == self.query_only.len() {
            self.query_only.push(kind.is_none());
            self.queried.push(kind.is_none().then_some(at));
            return Ok(s as u32);
        }
        if kind.is_none() && self.queried[s].is_none() {
            self.queried[s] = Some(at);
        }
        let Some(k) = kind else { return Ok(s as u32) };
        let open = std::mem::replace(&mut self.query_only[s], false);
        let img = &mut self.res.images[s];
        img.kind = match (open, img.kind, k) {
            (true, _, k) => k,
            (_, a, b) if a == b => a,
            (_, ImageKind::Sampled, _) | (_, _, ImageKind::Sampled) => {
                return Err(LiftError::ResourceUnresolved { offset: at });
            }
            _ => ImageKind::StorageAtomic,
        };
        Ok(s as u32)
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
                let source = desc_source(func, defs, &words[..n]).filter(is_static).ok_or(unresolved)?;
                let kind = match op {
                    IrOp::ImageSample(_) | IrOp::ImageSampleOp(..) => Some(ImageKind::Sampled),
                    IrOp::ImageAtomic(..) => Some(ImageKind::StorageAtomic),
                    IrOp::ImageQuery(_) => None,
                    _ => Some(ImageKind::Storage),
                };
                let mut r = ImgRes { image: Res(self.image(source, ir.dim, kind, at)?), ..ir };
                if sampled {
                    let ssrc = desc_source(func, defs, &words[n..]).filter(is_static).ok_or(unresolved)?;
                    let item = SamplerBinding { binding: 0, source: ssrc };
                    r.sampler = Res(slot(&mut self.res.samplers, item, |b| b.source == ssrc));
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
                Ok(Some(Rewrite::Resolved(op, n + ns)))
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
    let mut st = Discover { cfg, res: Resources::default(), query_only: Vec::new(), queried: Vec::new(), window: None };
    let mut plan = Vec::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(rw) = st.inspect(func, &defs, inst)? {
                plan.push((bi, ii, rw));
            }
        }
    }
    // `image_get_resinfo` reads the LOD's size and the level count, which a storage image cannot query in SPIR-V
    // (`OpImageQuerySize` only): refused rather than reporting one level.
    for (img, q) in st.res.images.iter().zip(&st.queried) {
        if let (Some(offset), true) = (q, img.kind != ImageKind::Sampled) {
            return Err(LiftError::UnsupportedOp { offset: *offset, op: "image_get_resinfo on a storage image" });
        }
    }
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
    func.dce();
    Ok(st.res)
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
}
