//! SSA passes before structurisation: 64-bit pair folding, ReadLaneElimination (spec 02 inv 9) and resource
//! discovery against the Slice 2 push layout (spec 10 §3). Discovery fails closed: every descriptor, bank load and
//! device address must trace to declared entry state, else [`LiftError::ResourceUnresolved`].

use crate::config::{
    BankBinding, BdaRange, BufferBinding, ConstantPath, DescSource, ImageBinding, ImageKind, LiftConfig, LiftError,
    PushField, SamplerBinding,
};
use crate::ir::{Function, ImgRes, Inst, IrOp, Res, Ty, Value};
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
                DescSource::BankBase { .. } => return Err(self.err()),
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

/// Resolves every descriptor-backed op to a binding slot, every SMEM load to a constant-bank load and every device
/// address to a declared root. Bindings: banks at `binding = bank`, then buffers, images and samplers.
pub fn discover(func: &mut Function, cfg: &LiftConfig) -> Result<Resources, LiftError> {
    fold_pairs(func);
    let defs = func.defs();
    // Tracing reads a snapshot: the walk below takes each block's instructions out while rewriting them.
    let snap = func.clone();
    let mut st = Discover { cfg, res: Resources::default() };
    for bi in 0..func.blocks.len() {
        let insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut out = Vec::with_capacity(insts.len());
        for mut inst in insts {
            let at = inst.offset;
            let unresolved = LiftError::ResourceUnresolved { offset: at };
            match inst.op.clone() {
                IrOp::ScalarLoad => {
                    let (bank, k) = scalar_base(&snap, &defs, inst.args[0]).ok_or(unresolved)?;
                    let k = u32::try_from(k).map_err(|_| unresolved)?;
                    st.bank(bank, at)?;
                    let mut off = inst.args[1];
                    if k != 0 {
                        let c = func.new_value(Ty::U32);
                        let sum = func.new_value(Ty::U32);
                        out.push(Inst { result: Some(c), op: IrOp::Const(u64::from(k)), args: vec![], offset: at });
                        out.push(Inst { result: Some(sum), op: IrOp::IAdd, args: vec![off, c], offset: at });
                        off = sum;
                    }
                    inst.op = IrOp::UboLoad(bank);
                    inst.args = vec![off];
                }
                IrOp::UboLoad(bank) => st.bank(bank, at)?,
                IrOp::BankAddress(bank) => st.bank(bank, at)?,
                IrOp::PushLoad(offset) => {
                    let bytes = if inst.result.is_some_and(|r| func.ty(r).bits() == 64) { 8 } else { 4 };
                    st.push_field(offset, bytes)?;
                }
                IrOp::BufferLoad(r) | IrOp::BufferStore(r) | IrOp::BufferAtomic(r, _) if r == Res::UNRESOLVED => {
                    let source = trace_desc(&snap, &defs, inst.args[0]).ok_or(unresolved)?;
                    let writable = !matches!(inst.op, IrOp::BufferLoad(_));
                    let atomic = matches!(inst.op, IrOp::BufferAtomic(..));
                    let item = BufferBinding { binding: 0, source, writable, atomic };
                    let s = slot(&mut st.res.buffers, item, |b| b.source == source);
                    let b = &mut st.res.buffers[s as usize];
                    b.writable |= writable;
                    b.atomic |= atomic;
                    inst.op = match inst.op {
                        IrOp::BufferLoad(_) => IrOp::BufferLoad(Res(s)),
                        IrOp::BufferStore(_) => IrOp::BufferStore(Res(s)),
                        IrOp::BufferAtomic(_, a) => IrOp::BufferAtomic(Res(s), a),
                        other => other,
                    };
                    inst.args.remove(0);
                }
                IrOp::ImageLoad(ir) | IrOp::ImageStore(ir) | IrOp::ImageSample(ir) | IrOp::ImageAtomic(ir, _)
                    if ir.image == Res::UNRESOLVED =>
                {
                    let source = trace_desc(&snap, &defs, inst.args[0]).ok_or(unresolved)?;
                    let kind = match inst.op {
                        IrOp::ImageSample(_) => ImageKind::Sampled,
                        IrOp::ImageAtomic(..) => ImageKind::StorageAtomic,
                        _ => ImageKind::Storage,
                    };
                    let item = ImageBinding { binding: 0, source, dim: ir.dim, kind };
                    let s = slot(&mut st.res.images, item, |b| b.source == source && b.dim == ir.dim);
                    let img = &mut st.res.images[s as usize];
                    img.kind = match (img.kind, kind) {
                        (a, b) if a == b => a,
                        (ImageKind::Sampled, _) | (_, ImageKind::Sampled) => {
                            return Err(unresolved);
                        }
                        _ => ImageKind::StorageAtomic,
                    };
                    let mut r = ImgRes { image: Res(s), ..ir };
                    inst.args.remove(0);
                    if let IrOp::ImageSample(_) = inst.op {
                        let ssrc = trace_desc(&snap, &defs, inst.args[0]).ok_or(unresolved)?;
                        let item = SamplerBinding { binding: 0, source: ssrc };
                        r.sampler = Res(slot(&mut st.res.samplers, item, |b| b.source == ssrc));
                        inst.args.remove(0);
                    }
                    inst.op = match inst.op {
                        IrOp::ImageLoad(_) => IrOp::ImageLoad(r),
                        IrOp::ImageStore(_) => IrOp::ImageStore(r),
                        IrOp::ImageSample(_) => IrOp::ImageSample(r),
                        IrOp::ImageAtomic(_, a) => IrOp::ImageAtomic(r, a),
                        other => other,
                    };
                }
                IrOp::BdaLoad | IrOp::BdaStore | IrOp::BdaAtomic(_) => {
                    let exec = inst.args.last().and_then(|&p| snap.def_inst(&defs, p)).filter(|d| d.op == IrOp::LaneActive);
                    let roots = Trace::run(&snap, &defs, inst.args[0], at, false, exec.map(|d| d.args[0]))?;
                    if roots.is_empty() {
                        return Err(unresolved);
                    }
                    let writable = !matches!(inst.op, IrOp::BdaLoad);
                    let atomic = matches!(inst.op, IrOp::BdaAtomic(_));
                    for source in roots {
                        let item = BdaRange { source, writable, atomic };
                        let s = slot(&mut st.res.bda, item, |b| b.source == source) as usize;
                        st.res.bda[s].writable |= writable;
                        st.res.bda[s].atomic |= atomic;
                        if let DescSource::BankBase { bank } = source {
                            st.bank(bank, at)?;
                        }
                    }
                }
                IrOp::LdsLoad | IrOp::LdsStore | IrOp::LdsAtomic(_) if cfg.abi.lds_bytes == 0 => {
                    return Err(unresolved);
                }
                _ => {}
            }
            out.push(inst);
        }
        func.blocks[bi].insts = out;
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
