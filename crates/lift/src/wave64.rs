//! Guest-wave lowering onto host subgroups (spec 10 §5): `Native32`, `Native64` and `Paired64` (twinned VGPRs).
//!
//! Runs on structured SSA. Guest-level builtins and cross-lane ops ([`IrOp::Ballot`], readlane, mbcnt, permlane,
//! bpermute, …) become host subgroup ops and ALU. Under `Paired64` every lane-varying value is twinned: half 0 is
//! guest lane `s`, half 1 is guest lane `32 + s` of guest wave `SubgroupId`; uniform values (SGPRs, EXEC, VCC, SCC)
//! stay single. Each half of a VALU op is predicated by its own EXEC bit because the frontend already expressed the
//! predicate with [`IrOp::LaneActive`]. Host control flow is uniform, so every subgroup op is in uniform flow.
//!
//! Graphics stages (spec 15 §3) lower one guest lane per invocation at both wave widths, whatever the strategy: host
//! subgroups are not guest waves there. A vertex or tessellation-evaluation invocation is lane 0 of a one-vertex wave,
//! so its masks are exact numbers (bit 0 is the lane) and every wave op has a closed form; the other graphics stages
//! do not know their lane index and go through [`crate::scalarize`].

use crate::config::{LiftConfig, LiftError, Stage, WaveStrategy};
use crate::ir::{Builtin, Function, Inst, IntCmp, IrOp, Scalar, Ty, Value};
use crate::ssa;
use biscuit_isa::MaskWidth;
use std::collections::{HashMap, HashSet};

/// Host launch parameters of the lifted shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Launch {
    /// Host workgroup size.
    pub local_size: [u32; 3],
    /// Required subgroup size.
    pub subgroup: Option<u32>,
    /// Full subgroups required (compute).
    pub full: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Guest lane = host subgroup invocation; `lanes` guest lanes per host subgroup.
    Native(u32),
    /// Twinned halves of a 64-lane guest wave in a 32-lane host subgroup.
    Paired,
    /// Graphics stage: one guest lane per invocation, cross-lane ops refused.
    Single,
}

fn mode(cfg: &LiftConfig) -> Result<Mode, LiftError> {
    let bad = Err(LiftError::UnsupportedOp { offset: 0, op: "wave strategy" });
    if cfg.stage.is_graphics() {
        return Ok(Mode::Single);
    }
    match (cfg.wave, cfg.strategy) {
        (MaskWidth::Wave32, WaveStrategy::Native32) => Ok(Mode::Native(32)),
        (MaskWidth::Wave32, _) => bad,
        (MaskWidth::Wave64, WaveStrategy::Native64) => Ok(Mode::Native(64)),
        (MaskWidth::Wave64, WaveStrategy::Paired64) => Ok(Mode::Paired),
        (MaskWidth::Wave64, WaveStrategy::Native32) => bad,
    }
}

/// True when an invocation of the stage is lane 0 of a one-lane guest wave (spec 15 §3).
const fn lane0(cfg: &LiftConfig) -> bool {
    matches!(cfg.stage, Stage::Vertex | Stage::TessEval)
}

fn guest_items(cfg: &LiftConfig) -> Result<u32, LiftError> {
    let [x, y, z] = cfg.local_size;
    x.checked_mul(y)
        .and_then(|v| v.checked_mul(z))
        .filter(|n| *n > 0 && *n <= 1024)
        .ok_or(LiftError::UnsupportedOp { offset: 0, op: "workgroup size" })
}

/// Host workgroup size and subgroup requirements for `cfg`.
pub fn launch(cfg: &LiftConfig) -> Result<Launch, LiftError> {
    let m = mode(cfg)?;
    if cfg.stage.is_graphics() {
        let subgroup = match m {
            Mode::Native(l) => Some(l),
            _ => None,
        };
        return Ok(Launch { local_size: [1, 1, 1], subgroup, full: false });
    }
    let n = guest_items(cfg)?;
    let lanes = cfg.wave.lanes();
    let waves = n.div_ceil(lanes);
    let (width, sub) = match m {
        Mode::Paired => (32 * waves, 32),
        _ => (lanes * waves, lanes),
    };
    Ok(Launch { local_size: [width, 1, 1], subgroup: Some(sub), full: true })
}

struct Lower<'a> {
    func: Function,
    cfg: &'a LiftConfig,
    mode: Mode,
    uni: Vec<bool>,
    map: Vec<[Value; 2]>,
    alias: HashMap<Value, Value>,
    out: Vec<Inst>,
    offset: u32,
    /// Compile-time constants (folded through integer ALU).
    consts: Vec<Option<u64>>,
    /// Results of the guest launch-mask builtin.
    initial: HashSet<Value>,
    /// A launch mask is read other than as this lane's predicate (graphics `Single` refuses it).
    exec_observable: bool,
    /// The invocation is lane 0 of a one-lane wave ([`lane0`]).
    lane0: bool,
}

impl Lower<'_> {
    fn emit(&mut self, op: IrOp, args: Vec<Value>, ty: Ty) -> Value {
        let r = self.func.new_value(ty);
        self.out.push(Inst { result: Some(r), op, args, offset: self.offset });
        r
    }

    fn c32(&mut self, v: u32) -> Value {
        self.emit(IrOp::Const(u64::from(v)), vec![], Ty::U32)
    }

    fn bin(&mut self, op: IrOp, a: Value, b: Value) -> Value {
        let ty = self.func.ty(a);
        self.emit(op, vec![a, b], ty)
    }

    fn arg(&self, v: Value, h: usize) -> Value {
        self.map[v.index()][if self.uni[v.index()] { 0 } else { h }]
    }

    fn bind(&mut self, v: Value, h: usize, produced: Value) {
        let target = self.map[v.index()][h];
        if target != produced {
            self.alias.insert(target, produced);
        }
    }

    fn refuse(&self, op: &IrOp) -> LiftError {
        if self.cfg.stage.is_graphics() {
            LiftError::UnsupportedGraphicsWaveOp { offset: self.offset, op: op.name() }
        } else {
            LiftError::UnsupportedOp { offset: self.offset, op: op.name() }
        }
    }

    fn sub_id(&mut self) -> Value {
        self.emit(IrOp::Builtin(Builtin::SubgroupInvocationId), vec![], Ty::U32)
    }

    /// Guest lane index of half `h`.
    fn lane(&mut self, h: usize) -> Result<Value, LiftError> {
        match self.mode {
            Mode::Single => Err(self.refuse(&IrOp::Builtin(Builtin::GuestLaneId))),
            Mode::Native(_) => Ok(self.sub_id()),
            Mode::Paired => {
                let s = self.sub_id();
                if h == 0 {
                    return Ok(s);
                }
                let k = self.c32(32);
                Ok(self.bin(IrOp::IAdd, s, k))
            }
        }
    }

    /// True when every lane of the mask is set; a non-pixel graphics launch mask counts (the invocation itself is
    /// live; a pixel shader's launch bit is `!HelperInvocation`, resolved by the scalarizer).
    fn is_all_ones(&self, v: Value) -> bool {
        (self.cfg.stage.is_graphics() && self.cfg.stage != Stage::Fragment && self.initial.contains(&v))
            || self.consts.get(v.index()).copied().flatten() == Some(self.func.ty(v).ones())
    }

    /// Closed forms of the wave ops for lane 0 of a one-lane wave: a mask is an integer whose bit 0 is this lane.
    /// `Ok(None)` leaves the op to the generic path.
    fn lane0_op(&mut self, inst: &Inst) -> Result<Option<Value>, LiftError> {
        let a = |lw: &Self, i: usize| lw.arg(inst.args[i], 0);
        let ty = inst.result.map_or(Ty::U32, |r| self.func.ty(r));
        Ok(Some(match &inst.op {
            IrOp::Builtin(Builtin::InitialExec) => self.emit(IrOp::Const(1), vec![], ty),
            IrOp::Builtin(Builtin::GuestLaneId) => self.c32(0),
            IrOp::LaneActive => {
                let m = a(self, 0);
                let mty = self.func.ty(m);
                let one = self.emit(IrOp::Const(1), vec![], mty);
                let bit = self.emit(IrOp::And, vec![m, one], mty);
                let zero = self.emit(IrOp::Const(0), vec![], mty);
                self.emit(IrOp::ICmp(IntCmp::Ne), vec![bit, zero], Ty::Bool)
            }
            IrOp::Ballot => {
                let (one, zero) = (self.emit(IrOp::Const(1), vec![], ty), self.emit(IrOp::Const(0), vec![], ty));
                self.emit(IrOp::Select, vec![a(self, 0), one, zero], ty)
            }
            IrOp::Readfirstlane => a(self, 0),
            IrOp::Mbcnt { .. } => a(self, 1),
            IrOp::Readlane | IrOp::Writelane => {
                let li = if inst.op == IrOp::Readlane { 1 } else { 2 };
                let lanes = u64::from(self.cfg.wave.lanes() - 1);
                match (self.consts[inst.args[li].index()].map(|k| k & lanes), &inst.op) {
                    (Some(0), IrOp::Readlane) => a(self, 0),
                    (Some(0), _) => a(self, 1),
                    (Some(_), IrOp::Writelane) => a(self, 0),
                    // No other lane exists to read; a run-time lane index is not folded.
                    _ => return Err(self.refuse(&inst.op)),
                }
            }
            op if op.is_cross_lane() => return Err(self.refuse(op)),
            _ => return Ok(None),
        }))
    }

    fn lane_active(&mut self, mask: Value, h: usize, ones: bool) -> Result<Value, LiftError> {
        if ones {
            return Ok(self.emit(IrOp::Const(1), vec![], Ty::Bool));
        }
        if self.mode == Mode::Single {
            return Err(self.refuse(&IrOp::LaneActive));
        }
        let mty = self.func.ty(mask);
        let mut lane = self.lane(h)?;
        if mty.bits() == 64 {
            lane = self.emit(IrOp::UConvert, vec![lane], Ty::U64);
        }
        let sh = self.emit(IrOp::LShr, vec![mask, lane], mty);
        let one = self.emit(IrOp::Const(1), vec![], mty);
        let bit = self.emit(IrOp::And, vec![sh, one], mty);
        let zero = self.emit(IrOp::Const(0), vec![], mty);
        Ok(self.emit(IrOp::ICmp(IntCmp::Ne), vec![bit, zero], Ty::Bool))
    }

    fn ballot_x(&mut self, p: Value, comp: u32) -> Value {
        let b = self.emit(IrOp::SgBallot, vec![p], Ty::Vec4(Scalar::U32));
        self.emit(IrOp::Extract(comp), vec![b], Ty::U32)
    }

    /// `lane & (lanes - 1)`: RDNA2 wraps readlane / writelane lane indices to the guest wave size.
    fn wrap_lane(&mut self, lane: Value) -> Value {
        let k = self.c32(self.cfg.wave.lanes() - 1);
        self.bin(IrOp::And, lane, k)
    }

    /// Value of guest lane `lane` (wave-uniform). A known lane `k` folds to `k & (lanes - 1)`: the half is chosen at
    /// compile time and the broadcast id is a literal constant. A dynamic id needs `subgroupBroadcastDynamicId`
    /// (VUID-RuntimeSpirv-None-06277); without it the read is a shuffle, which takes any dynamically uniform id.
    fn readlane(&mut self, v: Value, lane: Value, known: Option<u64>, ty: Ty) -> Value {
        let lanes = self.cfg.wave.lanes();
        if let Some(k) = known {
            let k = (k as u32) & (lanes - 1);
            let (src, id) = if self.mode == Mode::Paired { (self.arg(v, usize::from(k >= 32)), k & 31) } else { (self.arg(v, 0), k) };
            let id = self.c32(id);
            return self.emit(IrOp::SgBroadcast, vec![src, id], ty);
        }
        let read = if self.cfg.host.subgroup_broadcast_dynamic_id { IrOp::SgBroadcast } else { IrOp::SgShuffle };
        let lane = self.wrap_lane(lane);
        if self.mode == Mode::Paired {
            let k32 = self.c32(32);
            let hi = self.emit(IrOp::ICmp(IntCmp::UGe), vec![lane, k32], Ty::Bool);
            let src = self.emit(IrOp::Select, vec![hi, self.arg(v, 1), self.arg(v, 0)], ty);
            let k31 = self.c32(31);
            let l = self.bin(IrOp::And, lane, k31);
            return self.emit(read, vec![src, l], ty);
        }
        let src = self.arg(v, 0);
        self.emit(read, vec![src, lane], ty)
    }

    fn local_id(&mut self, axis: u8, h: usize) -> Result<Value, LiftError> {
        let [x, y, _] = self.cfg.local_size;
        let lanes = self.cfg.wave.lanes();
        let w = self.emit(IrOp::Builtin(Builtin::SubgroupId), vec![], Ty::U32);
        let l = self.c32(lanes);
        let base = self.bin(IrOp::IMul, w, l);
        let lane = self.lane(h)?;
        let g = self.bin(IrOp::IAdd, base, lane);
        let (kx, kxy) = (self.c32(x), self.c32(x * y));
        Ok(match axis {
            0 => self.bin(IrOp::UMod, g, kx),
            1 => {
                let q = self.bin(IrOp::UDiv, g, kx);
                let ky = self.c32(y);
                self.bin(IrOp::UMod, q, ky)
            }
            _ => self.bin(IrOp::UDiv, g, kxy),
        })
    }

    fn initial_exec(&mut self, ty: Ty) -> Result<Value, LiftError> {
        if self.cfg.stage.is_graphics() {
            // Partial graphics subgroups: the launch mask is the set of invocations actually running.
            let t = self.emit(IrOp::Const(1), vec![], Ty::Bool);
            return match self.mode {
                Mode::Native(32) => Ok(self.ballot_x(t, 0)),
                Mode::Native(_) => {
                    let b = self.emit(IrOp::SgBallot, vec![t], Ty::Vec4(Scalar::U32));
                    let x = self.emit(IrOp::Extract(0), vec![b], Ty::U32);
                    let y = self.emit(IrOp::Extract(1), vec![b], Ty::U32);
                    Ok(self.emit(IrOp::MakeU64, vec![x, y], ty))
                }
                _ if self.exec_observable => {
                    Err(LiftError::UnsupportedGraphicsWaveOp { offset: self.offset, op: "exec mask" })
                }
                _ => Ok(self.emit(IrOp::Const(ty.ones()), vec![], ty)),
            };
        }
        let n = guest_items(self.cfg)?;
        let lanes = self.cfg.wave.lanes();
        let ones = self.emit(IrOp::Const(ty.ones()), vec![], ty);
        if n % lanes == 0 {
            return Ok(ones);
        }
        let w = self.emit(IrOp::Builtin(Builtin::SubgroupId), vec![], Ty::U32);
        let kl = self.c32(lanes);
        let base = self.bin(IrOp::IMul, w, kl);
        let kn = self.c32(n);
        let rem = self.bin(IrOp::ISub, kn, base);
        let full = self.emit(IrOp::ICmp(IntCmp::UGe), vec![rem, kl], Ty::Bool);
        let km = self.c32(lanes - 1);
        let mut amt = self.bin(IrOp::And, rem, km);
        if ty.bits() == 64 {
            amt = self.emit(IrOp::UConvert, vec![amt], Ty::U64);
        }
        let one = self.emit(IrOp::Const(1), vec![], ty);
        let sh = self.emit(IrOp::Shl, vec![one, amt], ty);
        let part = self.emit(IrOp::ISub, vec![sh, one], ty);
        Ok(self.emit(IrOp::Select, vec![full, ones, part], ty))
    }

    /// Host lane index (within the 32- or 64-wide subgroup) for a permlane source in the same 32-lane half.
    fn permlane(&mut self, inst: &Inst, x16: bool, h: usize) -> Result<Value, LiftError> {
        let (v, lo, hi) = (self.arg(inst.args[0], h), self.arg(inst.args[1], h), self.arg(inst.args[2], h));
        let id = self.sub_id();
        let k31 = self.c32(31);
        let s = if self.mode == Mode::Native(64) { self.bin(IrOp::And, id, k31) } else { id };
        let (k15, k7, k2, k4, k8) = (self.c32(15), self.c32(7), self.c32(2), self.c32(4), self.c32(8));
        let i = self.bin(IrOp::And, s, k15);
        let row = self.bin(IrOp::LShr, s, k4);
        let i7 = self.bin(IrOp::And, i, k7);
        let shift = self.bin(IrOp::Shl, i7, k2);
        let lo_s = self.bin(IrOp::LShr, lo, shift);
        let hi_s = self.bin(IrOp::LShr, hi, shift);
        let first = self.emit(IrOp::ICmp(IntCmp::ULt), vec![i, k8], Ty::Bool);
        let pick = self.emit(IrOp::Select, vec![first, lo_s, hi_s], Ty::U32);
        let sel = self.bin(IrOp::And, pick, k15);
        let src_row = if x16 {
            let one = self.c32(1);
            self.bin(IrOp::Xor, row, one)
        } else {
            row
        };
        let rs = self.bin(IrOp::Shl, src_row, k4);
        let mut src = self.bin(IrOp::Or, rs, sel);
        if self.mode == Mode::Native(64) {
            let k32 = self.c32(32);
            let half = self.bin(IrOp::And, id, k32);
            src = self.bin(IrOp::Or, src, half);
        }
        let ty = self.func.ty(v);
        Ok(self.emit(IrOp::SgShuffle, vec![v, src], ty))
    }

    /// gfx1030 `ds_bpermute_b32` (and DPP16, whose rows never leave a 32-lane half): the source lane is
    /// `(addr >> 2) & 31` inside the reader's own 32-lane half, `(lane & 32) | ((addr >> 2) & 31)` on `Native64` and
    /// the same half of the twinned pair under `Paired64`.
    fn bpermute(&mut self, inst: &Inst, h: usize) -> Value {
        let ty = self.func.ty(inst.args[1]);
        let addr = self.arg(inst.args[0], h);
        let (k2, k31) = (self.c32(2), self.c32(31));
        let idx = self.bin(IrOp::LShr, addr, k2);
        let mut l = self.bin(IrOp::And, idx, k31);
        if self.mode == Mode::Native(64) {
            let (id, k32) = (self.sub_id(), self.c32(32));
            let half = self.bin(IrOp::And, id, k32);
            l = self.bin(IrOp::Or, l, half);
        }
        let d = self.arg(inst.args[1], h);
        self.emit(IrOp::SgShuffle, vec![d, l], ty)
    }

    fn mbcnt(&mut self, inst: &Inst, hi: bool, h: usize) -> Result<Value, LiftError> {
        let (m, acc) = (self.arg(inst.args[0], h), self.arg(inst.args[1], h));
        let lane = self.lane(h)?;
        let (k32, k31, one, zero, all) = (self.c32(32), self.c32(31), self.c32(1), self.c32(0), self.c32(u32::MAX));
        let ge = self.emit(IrOp::ICmp(IntCmp::UGe), vec![lane, k32], Ty::Bool);
        let l31 = self.bin(IrOp::And, lane, k31);
        let sh = self.bin(IrOp::Shl, one, l31);
        let below = self.bin(IrOp::ISub, sh, one);
        let tm = if hi {
            self.emit(IrOp::Select, vec![ge, below, zero], Ty::U32)
        } else {
            self.emit(IrOp::Select, vec![ge, all, below], Ty::U32)
        };
        let masked = self.bin(IrOp::And, m, tm);
        let cnt = self.emit(IrOp::BitCount, vec![masked], Ty::U32);
        Ok(self.bin(IrOp::IAdd, cnt, acc))
    }

    fn lower_inst(&mut self, inst: Inst, phis: &mut Vec<(Value, usize, Vec<Value>)>) -> Result<(), LiftError> {
        self.offset = inst.offset;
        let paired = self.mode == Mode::Paired;
        let varying_res = inst.result.is_some_and(|r| !self.uni[r.index()]);
        let varying_arg = inst.args.iter().any(|a| !self.uni[a.index()]);
        let halves = if paired && (varying_res || varying_arg) { 2 } else { 1 };
        let rty = inst.result.map(|r| self.func.ty(r));
        let single = self.mode == Mode::Single;
        if self.lane0 {
            if let Some(v) = self.lane0_op(&inst)? {
                if let Some(r) = inst.result {
                    self.bind(r, 0, v);
                }
                return Ok(());
            }
        }
        if single && inst.op.is_cross_lane() {
            return Err(self.refuse(&inst.op));
        }
        match (&inst.op, inst.result, rty) {
            (IrOp::Ballot, Some(r), Some(ty)) => {
                let v = match self.mode {
                    Mode::Native(32) => self.ballot_x(self.arg(inst.args[0], 0), 0),
                    Mode::Native(_) => {
                        let b = self.emit(IrOp::SgBallot, vec![self.arg(inst.args[0], 0)], Ty::Vec4(Scalar::U32));
                        let x = self.emit(IrOp::Extract(0), vec![b], Ty::U32);
                        let y = self.emit(IrOp::Extract(1), vec![b], Ty::U32);
                        self.emit(IrOp::MakeU64, vec![x, y], ty)
                    }
                    _ => {
                        let x = self.ballot_x(self.arg(inst.args[0], 0), 0);
                        let y = self.ballot_x(self.arg(inst.args[0], 1), 0);
                        self.emit(IrOp::MakeU64, vec![x, y], ty)
                    }
                };
                self.bind(r, 0, v);
            }
            (IrOp::Readlane, Some(r), Some(ty)) => {
                let lane = self.arg(inst.args[1], 0);
                let known = self.consts[inst.args[1].index()];
                let v = self.readlane(inst.args[0], lane, known, ty);
                self.bind(r, 0, v);
            }
            (IrOp::Readfirstlane, Some(r), Some(ty)) => {
                // EXEC = 0 reads lane 0 [A]*; a known EXEC folds to its lowest set lane.
                let known = self.consts[inst.args[1].index()].map(|m| u64::from(if m == 0 { 0 } else { m.trailing_zeros() }));
                let exec = self.arg(inst.args[1], 0);
                let ety = self.func.ty(exec);
                let lane = if known.is_some() {
                    exec
                } else {
                    let z = self.emit(IrOp::Const(0), vec![], ety);
                    let none = self.emit(IrOp::ICmp(IntCmp::Eq), vec![exec, z], Ty::Bool);
                    let first = self.emit(IrOp::FindLsb, vec![exec], Ty::U32);
                    let zero = self.c32(0);
                    self.emit(IrOp::Select, vec![none, zero, first], Ty::U32)
                };
                let v = self.readlane(inst.args[0], lane, known, ty);
                self.bind(r, 0, v);
            }
            (IrOp::Phi(preds), Some(r), Some(ty)) => {
                for h in 0..halves {
                    let target = self.map[r.index()][h];
                    self.out.push(Inst { result: Some(target), op: IrOp::Phi(preds.clone()), args: vec![], offset: 0 });
                    phis.push((target, h, inst.args.clone()));
                    let _ = ty;
                }
            }
            (IrOp::Barrier | IrOp::SubgroupBarrier, _, _) => self.out.push(inst.clone()),
            _ => {
                for h in 0..halves {
                    let produced = match (&inst.op, rty) {
                        (IrOp::Builtin(Builtin::GuestLaneId), _) => Some(self.lane(h)?),
                        (IrOp::Builtin(Builtin::GuestWaveId), _) if !self.cfg.stage.is_graphics() => {
                            Some(self.emit(IrOp::Builtin(Builtin::SubgroupId), vec![], Ty::U32))
                        }
                        (IrOp::Builtin(Builtin::GuestLocalId(a)), _) if !self.cfg.stage.is_graphics() => {
                            Some(self.local_id(*a, h)?)
                        }
                        (IrOp::Builtin(Builtin::InitialExec), Some(ty)) => Some(self.initial_exec(ty)?),
                        (IrOp::Builtin(Builtin::GuestWaveId | Builtin::GuestLocalId(_)), _) => {
                            return Err(self.refuse(&inst.op));
                        }
                        (IrOp::LaneActive, _) => {
                            let ones = self.is_all_ones(inst.args[0]);
                            Some(self.lane_active(self.arg(inst.args[0], h), h, ones)?)
                        }
                        (IrOp::Writelane, Some(ty)) => {
                            let lane = self.lane(h)?;
                            let want = match self.consts[inst.args[2].index()] {
                                Some(k) => self.c32(k as u32 & (self.cfg.wave.lanes() - 1)),
                                None => self.wrap_lane(self.arg(inst.args[2], h)),
                            };
                            let eq = self.emit(IrOp::ICmp(IntCmp::Eq), vec![lane, want], Ty::Bool);
                            let (val, old) = (self.arg(inst.args[1], h), self.arg(inst.args[0], h));
                            Some(self.emit(IrOp::Select, vec![eq, val, old], ty))
                        }
                        (IrOp::Mbcnt { hi }, _) => Some(self.mbcnt(&inst, *hi, h)?),
                        (IrOp::Permlane { x16 }, _) => Some(self.permlane(&inst, *x16, h)?),
                        (IrOp::Bpermute, _) => Some(self.bpermute(&inst, h)),
                        _ => {
                            let args = inst.args.iter().map(|a| self.arg(*a, h)).collect();
                            let result = inst.result.map(|r| self.map[r.index()][h]);
                            self.out.push(Inst { result, op: inst.op.clone(), args, offset: inst.offset });
                            None
                        }
                    };
                    if let (Some(p), Some(r)) = (produced, inst.result) {
                        self.bind(r, h, p);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Constant value of every result, folded through integer and boolean ALU to a fixed point (lane indices such as
/// `v_readlane s, 5` arrive as `And(5, lanes - 1)`; a one-vertex wave's masks fold from the declared wave-info
/// constants, which is what proves an NGG primitive export dead). Integers only; a `Bool` is 0 or 1.
pub(crate) fn fold_consts(func: &Function) -> Vec<Option<u64>> {
    fold_consts_from(func, vec![None; func.values.len()])
}

/// [`fold_consts`] from known values `c` (one entry per value).
fn fold_consts_from(func: &Function, mut c: Vec<Option<u64>>) -> Vec<Option<u64>> {
    loop {
        let mut changed = false;
        for i in func.blocks.iter().flat_map(|b| &b.insts) {
            let Some(r) = i.result.filter(|r| c[r.index()].is_none()) else { continue };
            let ty = func.ty(r);
            if ty.is_float() || ty.components() != 1 || i.args.iter().any(|a| func.ty(*a).is_float()) {
                continue;
            }
            let a: Vec<Option<u64>> = i.args.iter().map(|v| c[v.index()]).collect();
            let bits = u64::from(ty.bits());
            let wide = |k: usize| u64::from(func.ty(i.args[k]).bits());
            let v = match (&i.op, &a[..]) {
                (IrOp::Const(k), _) => Some(*k),
                // An absorbing operand decides the result alone.
                (IrOp::And | IrOp::LogicalAnd | IrOp::IMul, [Some(0), _] | [_, Some(0)]) => Some(0),
                (IrOp::LogicalOr, [Some(1), _] | [_, Some(1)]) => Some(1),
                (IrOp::Select, &[Some(k), t, f]) => if k != 0 { t } else { f },
                (IrOp::And | IrOp::LogicalAnd, &[Some(x), Some(y)]) => Some(x & y),
                (IrOp::Or | IrOp::LogicalOr, &[Some(x), Some(y)]) => Some(x | y),
                (IrOp::Xor, &[Some(x), Some(y)]) => Some(x ^ y),
                (IrOp::Not, &[Some(x)]) => Some(if ty == Ty::Bool { u64::from(x == 0) } else { !x }),
                (IrOp::LogicalNot, &[Some(x)]) => Some(u64::from(x == 0)),
                (IrOp::IAdd, &[Some(x), Some(y)]) => Some(x.wrapping_add(y)),
                (IrOp::ISub, &[Some(x), Some(y)]) => Some(x.wrapping_sub(y)),
                (IrOp::IMul, &[Some(x), Some(y)]) => Some(x.wrapping_mul(y)),
                (IrOp::UMin, &[Some(x), Some(y)]) => Some(x.min(y)),
                (IrOp::UMax, &[Some(x), Some(y)]) => Some(x.max(y)),
                (IrOp::Shl, &[Some(x), Some(y)]) if y < bits => Some(x << y),
                (IrOp::LShr, &[Some(x), Some(y)]) if y < bits => Some(x >> y),
                (IrOp::BitExtractU, &[Some(x), Some(o), Some(n)]) if o + n <= 32 => Some((x >> o) & ((1u64 << n) - 1)),
                (IrOp::BitCount, &[Some(x)]) => Some(u64::from(x.count_ones())),
                (IrOp::MakeU64, &[Some(lo), Some(hi)]) => Some((lo & 0xFFFF_FFFF) | hi << 32),
                (IrOp::U64Lo, &[Some(x)]) => Some(x & 0xFFFF_FFFF),
                (IrOp::U64Hi, &[Some(x)]) => Some(x >> 32),
                (IrOp::ICmp(k), &[Some(x), Some(y)]) => match k {
                    IntCmp::Eq => Some(u64::from(x == y)),
                    IntCmp::Ne => Some(u64::from(x != y)),
                    IntCmp::ULt => Some(u64::from(x < y)),
                    IntCmp::ULe => Some(u64::from(x <= y)),
                    IntCmp::UGt => Some(u64::from(x > y)),
                    IntCmp::UGe => Some(u64::from(x >= y)),
                    _ => None,
                },
                (IrOp::Bitcast, &[Some(x)]) if wide(0) == bits => Some(x),
                (IrOp::UConvert, &[Some(x)]) => Some(x),
                _ => None,
            };
            if let Some(v) = v {
                c[r.index()] = Some(v & ty.ones());
                changed = true;
            }
        }
        if !changed {
            return c;
        }
    }
}

/// Lowers guest wave semantics for `cfg` in place.
pub fn lower(func: &mut Function, cfg: &LiftConfig) -> Result<(), LiftError> {
    let m = mode(cfg)?;
    if !cfg.stage.is_graphics() {
        let n = guest_items(cfg)?;
        let cross = func.blocks.iter().flat_map(|b| &b.insts).find(|i| i.op.is_cross_lane());
        if let (Mode::Paired, Some(i)) = (m, cross) {
            if (1..=31).contains(&(n % 64)) {
                return Err(LiftError::UnsupportedOp { offset: i.offset, op: i.op.name() });
            }
        }
    }
    // LDS is `Workgroup` storage: compute, mesh and task stages only. Tessellation control maps its patch-shared LDS
    // to a `Patch` output and keeps `s_barrier` (a patch-wide barrier); it has no LDS atomics (spec 15 §3).
    let tcs = cfg.stage == Stage::TessControl;
    let bad = func.blocks.iter().flat_map(|b| &b.insts).find(|i| match i.op {
        IrOp::LdsLoad | IrOp::LdsStore => !(cfg.stage.allows_lds() || tcs),
        IrOp::LdsAtomic(_) => !cfg.stage.allows_lds(),
        IrOp::Barrier => !cfg.stage.allows_barrier(),
        _ => false,
    });
    if let Some(i) = bad {
        return Err(LiftError::UnsupportedOp { offset: i.offset, op: i.op.name() });
    }
    if m == Mode::Single && !lane0(cfg) {
        crate::scalarize::scalarize(func, cfg)?;
    }
    crate::gfx::resolve_pixel(func, cfg)?;
    let uni = ssa::uniformity(func);
    let initial: HashSet<Value> = func
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.op == IrOp::Builtin(Builtin::InitialExec))
        .filter_map(|i| i.result)
        .collect();
    // A compute launch of whole guest waves starts with every lane set (`initial_exec`), so the launch mask is the
    // all-ones constant it lowers to and the lane predicates it feeds fold away.
    let mut seed = vec![None; func.values.len()];
    if !cfg.stage.is_graphics() && guest_items(cfg)? % cfg.wave.lanes() == 0 {
        for &v in &initial {
            seed[v.index()] = Some(func.ty(v).ones());
        }
    }
    let consts = fold_consts_from(func, seed);
    let exec_observable = func.blocks.iter().any(|b| {
        b.term.uses().is_some_and(|v| initial.contains(&v))
            || b.insts.iter().any(|i| i.op != IrOp::LaneActive && i.args.iter().any(|a| initial.contains(a)))
    });
    let mut work = std::mem::take(func);
    let nv = work.values.len();
    let mut map: Vec<[Value; 2]> = (0..nv as u32).map(|i| [Value(i), Value(i)]).collect();
    if m == Mode::Paired {
        for (i, m2) in map.iter_mut().enumerate() {
            if !uni[i] {
                m2[1] = work.new_value(work.values[i]);
            }
        }
    }
    let blocks = std::mem::take(&mut work.blocks);
    let mut lw = Lower {
        func: work,
        cfg,
        mode: m,
        uni,
        map,
        alias: HashMap::new(),
        out: Vec::new(),
        offset: 0,
        consts,
        initial,
        exec_observable,
        lane0: m == Mode::Single && lane0(cfg),
    };
    let mut new_blocks = Vec::with_capacity(blocks.len());
    let mut phis = Vec::new();
    for (bi, mut block) in blocks.into_iter().enumerate() {
        let insts = std::mem::take(&mut block.insts);
        let mut block_phis = Vec::new();
        for inst in insts {
            lw.lower_inst(inst, &mut block_phis)?;
        }
        block.insts = std::mem::take(&mut lw.out);
        let term_uses = block.term.uses();
        if let Some(v) = term_uses {
            let mapped = lw.arg(v, 0);
            block.term.map_uses(|_| mapped);
        }
        phis.extend(block_phis.into_iter().map(|(t, h, a)| (bi, t, h, a)));
        new_blocks.push(block);
    }
    for (bi, target, h, args) in phis {
        let mapped: Vec<Value> = args.iter().map(|a| lw.arg(*a, h)).collect();
        if let Some(inst) = new_blocks[bi].insts.iter_mut().find(|i| i.result == Some(target)) {
            inst.args = mapped;
        }
    }
    let alias = std::mem::take(&mut lw.alias);
    let mut out = lw.func;
    out.blocks = new_blocks;
    out.map_all_uses(|mut v| {
        while let Some(&n) = alias.get(&v) {
            v = n;
        }
        v
    });
    out.dce();
    *func = out;
    if func.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        i.op.is_cross_lane()
            || matches!(
                i.op,
                IrOp::LaneActive
                    | IrOp::Builtin(
                        Builtin::GuestLaneId | Builtin::GuestWaveId | Builtin::GuestLocalId(_) | Builtin::InitialExec
                    )
            )
    }) {
        return Err(LiftError::UnsupportedOp { offset: 0, op: "unlowered wave op" });
    }
    crate::gfx::finish(func, cfg)
}
