//! Graphics stage I/O emission (spec 15 §3): entry builtins, `exp` targets, interpolated and flat pixel inputs,
//! derivatives, and the tessellation-control `Patch` output that holds one patch's LDS.
//!
//! Output variables are created on first use and pixel inputs up front (their decorations depend on every read of
//! the location); the entry-point interface is sorted when the module is finished, so the order never leaks.
//! Values cross the interface as raw dwords: floats are bitcast, flat links are `uvec4`.

use super::module::{bi, cap, class, deco, inst, mode, op};
use super::{Emitter, unsupported};
use crate::config::{BaryMode, ImageSampledType, LiftError, PosSlot, Stage};
use crate::ir::{AttrMode, Builtin, DerivKind, ExportOp, Inst, IrOp, Ty};
use biscuit_isa::ExpTarget;
use std::collections::BTreeMap;

/// An output variable of the entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Out {
    Position,
    PointSize,
    Clip,
    Cull,
    Param(u8),
    Mrt(u8),
    Depth,
    SampleMask,
    Stencil,
}

/// Stage interface variables.
#[derive(Debug, Default)]
pub(super) struct StageVars {
    /// Output variable and its pointee type.
    outputs: BTreeMap<Out, (u32, u32)>,
    /// Pixel input by `Location`: variable and flatness.
    inputs: BTreeMap<u8, (u32, bool)>,
}

/// Constant attribute `d` of [`crate::config::StageIo::defaults`], component `c`, as float bits.
const fn default_attr(d: u8, c: u8) -> u32 {
    let one = 0x3F80_0000;
    match (d, c) {
        (1, 3) | (2, 0..=2) | (3, _) => one,
        _ => 0,
    }
}

impl Emitter<'_> {
    fn fvec4(&mut self) -> u32 {
        let f = self.m.float(32);
        self.m.vec(f, 4)
    }

    fn uvec4(&mut self) -> u32 {
        let u = self.m.uint(32);
        self.m.vec(u, 4)
    }

    /// `u32` dword as an `f32`: the float the dword was bitcast from, a float constant, or a bitcast.
    fn as_f32(&mut self, v: u32) -> u32 {
        if let Some(&x) = self.f32_src.get(&v) {
            return x;
        }
        if let Some(&bits) = self.u32_bits.get(&v) {
            return self.cnst(Ty::F32, bits);
        }
        let f = self.m.float(32);
        self.emit(op::BITCAST, f, &[v])
    }

    /// Declares the pixel inputs every [`IrOp::Attr`] reads. One interpolation mode per location: `Persp*` is the
    /// default, `Linear*` is `NoPerspective`, `*Centroid` is `Centroid`, `*Sample` is `Sample`; a flat link is a
    /// `Flat uvec4` whatever pair reads it (P10 = P20 = 0).
    pub(super) fn setup_io(&mut self) -> Result<(), LiftError> {
        let mut modes: BTreeMap<u8, (bool, Option<BaryMode>)> = BTreeMap::new();
        for i in self.func.blocks.iter().flat_map(|b| &b.insts) {
            let IrOp::Attr { attr, mode, .. } = i.op else { continue };
            let Some(link) = self.cfg.io.link(attr) else { continue };
            let slot = modes.entry(link.slot).or_insert((link.flat, None));
            if link.flat {
                slot.0 = true;
                continue;
            }
            let AttrMode::Interp(m) = mode else {
                return Err(LiftError::UnsupportedOp { offset: i.offset, op: "v_interp_mov_f32 p0 on a smooth link" });
            };
            if slot.0 || slot.1.is_some_and(|x| x != m) {
                return Err(LiftError::UnsupportedOp { offset: i.offset, op: "two interpolation modes on one input" });
            }
            if m.sample() && !self.cfg.target.sample_rate_shading {
                return Err(LiftError::MissingCap { offset: i.offset, cap: "sampleRateShading" });
            }
            slot.1 = Some(m);
        }
        for (slot, (flat, m)) in modes {
            let ty = if flat { self.uvec4() } else { self.fvec4() };
            let var = self.m.global(ty, class::INPUT);
            self.m.decorate(var, deco::LOCATION, &[u32::from(slot)]);
            match m {
                _ if flat => self.m.decorate(var, deco::FLAT, &[]),
                Some(m) => {
                    if m.linear() {
                        self.m.decorate(var, deco::NO_PERSPECTIVE, &[]);
                    }
                    if m.centroid() {
                        self.m.decorate(var, deco::CENTROID, &[]);
                    }
                    if m.sample() {
                        self.m.caps.insert(cap::SAMPLE_RATE_SHADING);
                        self.m.decorate(var, deco::SAMPLE, &[]);
                    }
                }
                None => {}
            }
            self.g.io.inputs.insert(slot, (var, flat));
        }
        Ok(())
    }

    /// Raw dword of pixel input `attr.chan`: the linked `Location`'s component, or a declared default constant.
    pub(super) fn attr(&mut self, i: &Inst, attr: u8, chan: u8) -> Result<u32, LiftError> {
        let u = self.m.uint(32);
        let Some(link) = self.cfg.io.link(attr).copied() else {
            let d = self.cfg.io.defaults.iter().find(|d| d.0 == attr).map(|d| d.1);
            let d = d.filter(|d| *d < 4).ok_or(LiftError::ResourceUnresolved { offset: i.offset })?;
            return Ok(self.m.const_u32(default_attr(d, chan)));
        };
        let (var, flat) = *self.g.io.inputs.get(&link.slot).ok_or_else(|| unsupported(i))?;
        let elem = if flat { u } else { self.m.float(32) };
        let pt = self.m.ptr(class::INPUT, elem);
        let k = self.m.const_u32(u32::from(chan));
        let p = self.emit(op::ACCESS_CHAIN, pt, &[var, k]);
        let v = self.emit(op::LOAD, elem, &[p]);
        Ok(if flat { v } else { self.emit(op::BITCAST, u, &[v]) })
    }

    /// Graphics entry builtins (spec 15 §3).
    pub(super) fn entry_builtin(&mut self, i: &Inst, b: Builtin, rty: u32) -> Result<u32, LiftError> {
        let u = self.m.uint(32);
        Ok(match b {
            Builtin::VertexIndex => self.builtin(bi::VERTEX_INDEX, Ty::U32),
            Builtin::InstanceIndex => self.builtin(bi::INSTANCE_INDEX, Ty::U32),
            Builtin::InvocationId => self.builtin(bi::INVOCATION_ID, Ty::U32),
            Builtin::PrimitiveId => {
                // In a fragment shader `PrimitiveId` is enabled by the `Geometry` capability [A: SPIR-V BuiltIn].
                if self.cfg.stage == Stage::Fragment && !self.cfg.target.geometry_shader {
                    return Err(LiftError::MissingCap { offset: i.offset, cap: "geometryShader" });
                }
                self.m.caps.insert(cap::GEOMETRY);
                self.builtin(bi::PRIMITIVE_ID, Ty::U32)
            }
            Builtin::SampleId => {
                self.m.caps.insert(cap::SAMPLE_RATE_SHADING);
                self.builtin(bi::SAMPLE_ID, Ty::U32)
            }
            Builtin::FrontFace => {
                let f = self.builtin(bi::FRONT_FACING, Ty::Bool);
                let (ones, zero) = (self.m.const_u32(u32::MAX), self.m.const_u32(0));
                self.emit(op::SELECT, u, &[f, ones, zero])
            }
            Builtin::FragCoord(axis) => {
                let v = self.builtin(bi::FRAG_COORD, Ty::Vec4(crate::ir::Scalar::F32));
                self.emit(op::COMPOSITE_EXTRACT, rty, &[v, u32::from(axis)])
            }
            Builtin::HelperInvocation => {
                // Read once at launch. The module demotes invocations, so the load is `Volatile` [A: SPIR-V 1.6
                // `HelperInvocation`].
                let (var, ty) = self.builtin_var(bi::HELPER_INVOCATION, Ty::Bool);
                self.emit(op::LOAD, ty, &[var, 0x1])
            }
            _ => return Err(unsupported(i)),
        })
    }

    /// `OpDPd*` of an F32.
    pub(super) fn deriv(&mut self, k: DerivKind, rty: u32, x: u32) -> u32 {
        self.m.caps.insert(cap::DERIVATIVE_CONTROL);
        let o = match k {
            DerivKind::DxFine => op::DPDX_FINE,
            DerivKind::DyFine => op::DPDY_FINE,
            DerivKind::DxCoarse => op::DPDX_COARSE,
            DerivKind::DyCoarse => op::DPDY_COARSE,
        };
        self.emit(o, rty, &[x])
    }

    /// Output variable `o` and its pointee type, created on first use.
    fn out(&mut self, o: Out) -> (u32, u32) {
        if let Some(&v) = self.g.io.outputs.get(&o) {
            return v;
        }
        let (f, u) = (self.m.float(32), self.m.uint(32));
        let io = &self.cfg.io;
        let (clip, cull) = (io.clip_mask.count_ones(), (io.cull_mask & !io.clip_mask).count_ones());
        let (ty, builtin) = match o {
            Out::Position => (self.fvec4(), Some(bi::POSITION)),
            Out::PointSize => (f, Some(bi::POINT_SIZE)),
            Out::Clip | Out::Cull => {
                let (n, b, c) = if o == Out::Clip {
                    (clip, bi::CLIP_DISTANCE, cap::CLIP_DISTANCE)
                } else {
                    (cull, bi::CULL_DISTANCE, cap::CULL_DISTANCE)
                };
                self.m.caps.insert(c);
                let len = self.m.const_u32(n.max(1));
                (self.m.ty(op::TYPE_ARRAY, &[f, len]), Some(b))
            }
            Out::Param(n) => (if io.flat_slot(n) { self.uvec4() } else { self.fvec4() }, None),
            Out::Mrt(n) => {
                let elem = match io.mrt[usize::from(n & 7)] {
                    Some(ImageSampledType::Uint) => u,
                    Some(ImageSampledType::Sint) => self.m.sint32(),
                    _ => f,
                };
                (self.m.vec(elem, 4), None)
            }
            Out::Depth => {
                self.m.modes.push(vec![mode::DEPTH_REPLACING]);
                (f, Some(bi::FRAG_DEPTH))
            }
            Out::SampleMask => {
                let one = self.m.const_u32(1);
                (self.m.ty(op::TYPE_ARRAY, &[u, one]), Some(bi::SAMPLE_MASK))
            }
            Out::Stencil => {
                self.m.caps.insert(cap::STENCIL_EXPORT_EXT);
                self.m.exts.insert("SPV_EXT_shader_stencil_export");
                self.m.modes.push(vec![mode::STENCIL_REF_REPLACING_EXT]);
                (self.m.sint32(), Some(bi::FRAG_STENCIL_REF_EXT))
            }
        };
        let var = self.m.global(ty, class::OUTPUT);
        match (builtin, o) {
            (Some(b), _) => self.m.decorate(var, deco::BUILTIN, &[b]),
            (None, Out::Param(n) | Out::Mrt(n)) => self.m.decorate(var, deco::LOCATION, &[u32::from(n)]),
            _ => {}
        }
        self.g.io.outputs.insert(o, (var, ty));
        (var, ty)
    }

    fn store_out(&mut self, o: Out, value: u32) {
        let (var, _) = self.out(o);
        inst(&mut self.body, op::STORE, &[var, value]);
    }

    /// `vec4` of `elem`-typed components built from four dwords.
    fn vec4_of(&mut self, a: &[u32], t: ImageSampledType) -> u32 {
        match t {
            ImageSampledType::Float => {
                let parts: Vec<u32> = a.iter().map(|v| self.as_f32(*v)).collect();
                let ty = self.fvec4();
                self.emit(op::COMPOSITE_CONSTRUCT, ty, &parts)
            }
            ImageSampledType::Uint | ImageSampledType::Sint => {
                let ty = self.uvec4();
                let v = self.emit(op::COMPOSITE_CONSTRUCT, ty, a);
                if t == ImageSampledType::Uint {
                    return v;
                }
                let s = self.m.sint32();
                let sty = self.m.vec(s, 4);
                self.emit(op::BITCAST, sty, &[v])
            }
        }
    }

    /// The four components of a `compr` colour export: component `c` is half `c % 2` of source `c / 2`, widened
    /// with `OpFConvert` (float targets), zero-extended (uint) or sign-extended (sint); disabled components are 0.
    fn compr_dwords(&mut self, a: &[u32], en: u8, t: ImageSampledType) -> Vec<u32> {
        let (u, zero) = (self.m.uint(32), self.m.const_u32(0));
        let k16 = self.m.const_u32(16);
        let mut out = Vec::with_capacity(4);
        for c in 0..4u32 {
            if en >> c & 1 == 0 {
                out.push(zero);
                continue;
            }
            let (src, hi) = (a[(c / 2) as usize], c % 2);
            let v = match t {
                ImageSampledType::Float => {
                    let (h, f) = (self.m.float(16), self.m.float(32));
                    let v2 = self.m.vec(h, 2);
                    let halves = self.emit(op::BITCAST, v2, &[src]);
                    let x = self.emit(op::COMPOSITE_EXTRACT, h, &[halves, hi]);
                    let w = self.emit(op::F_CONVERT, f, &[x]);
                    self.emit(op::BITCAST, u, &[w])
                }
                ImageSampledType::Uint | ImageSampledType::Sint => {
                    let o = if t == ImageSampledType::Uint { op::BIT_FIELD_U_EXTRACT } else { op::BIT_FIELD_S_EXTRACT };
                    let off = if hi == 1 { k16 } else { zero };
                    self.emit(o, u, &[src, off, k16])
                }
            };
            out.push(v);
        }
        out
    }

    /// `exp`: a valid-mask export first demotes a lane outside EXEC to a helper invocation (never `OpKill`, so the
    /// lane keeps feeding derivatives), then the target's outputs are stored. `a` = four source dwords and the lane
    /// predicate.
    pub(super) fn export(&mut self, i: &Inst, e: ExportOp, a: &[u32]) -> Result<(), LiftError> {
        let pred = *i.args.last().ok_or_else(|| unsupported(i))?;
        if e.vm && !self.is_true(pred) {
            if self.cfg.stage != Stage::Fragment {
                return Err(unsupported(i));
            }
            self.m.caps.insert(cap::DEMOTE_TO_HELPER_INVOCATION);
            let b = self.m.bool();
            let dead = self.emit(op::LOGICAL_NOT, b, &[a[4]]);
            self.branch_on(dead, None, |e| {
                inst(&mut e.body, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
                Ok(None)
            })?;
        }
        let s = &a[..4];
        if e.target == ExpTarget::Null {
            return Ok(());
        }
        let target = e.target;
        let en = e.en;
        let compr = e.compr;
        let off = i.offset;
        self.predicated(pred, None, |this| {
            let io = &this.cfg.io;
            let bad = || LiftError::UnsupportedOp { offset: off, op: "exp" };
            match target {
                ExpTarget::Null => {}
                ExpTarget::Pos(k) => match io.pos.get(usize::from(k)).copied().unwrap_or_default() {
                    PosSlot::Unused => return Err(bad()),
                    PosSlot::Position => {
                        let v = this.vec4_of(s, ImageSampledType::Float);
                        this.store_out(Out::Position, v);
                    }
                    PosSlot::PointSize => {
                        if en & 1 != 0 {
                            let v = this.as_f32(s[0]);
                            this.store_out(Out::PointSize, v);
                        }
                    }
                    PosSlot::ClipCull { first } => {
                        let (clip, cull) = (io.clip_mask, io.cull_mask & !io.clip_mask);
                        for c in 0..4u8 {
                            let d = first.saturating_add(c);
                            if d > 7 {
                                break;
                            }
                            let (o, mask) = if clip >> d & 1 == 1 {
                                (Out::Clip, clip)
                            } else if cull >> d & 1 == 1 {
                                (Out::Cull, cull)
                            } else {
                                continue;
                            };
                            let rank = (mask & ((1u8 << d) - 1)).count_ones();
                            let (var, _) = this.out(o);
                            let f = this.m.float(32);
                            let pt = this.m.ptr(class::OUTPUT, f);
                            let k = this.m.const_u32(rank);
                            let p = this.emit(op::ACCESS_CHAIN, pt, &[var, k]);
                            let v = this.as_f32(s[usize::from(c)]);
                            inst(&mut this.body, op::STORE, &[p, v]);
                        }
                    }
                },
                ExpTarget::Param(n) => {
                    let t = if io.flat_slot(n) { ImageSampledType::Uint } else { ImageSampledType::Float };
                    let v = this.vec4_of(s, t);
                    this.store_out(Out::Param(n), v);
                }
                ExpTarget::Mrt(n) => {
                    let t = io.mrt.get(usize::from(n)).copied().flatten().ok_or_else(bad)?;
                    let v = if compr {
                        let parts = this.compr_dwords(s, en, t);
                        this.vec4_of(&parts, t)
                    } else {
                        this.vec4_of(s, t)
                    };
                    this.store_out(Out::Mrt(n), v);
                }
                ExpTarget::Mrtz => {
                    if en & 1 != 0 {
                        let v = this.as_f32(s[0]);
                        this.store_out(Out::Depth, v);
                    }
                    if en & 2 != 0 {
                        let st = this.m.sint32();
                        let v = this.emit(op::BITCAST, st, &[s[1]]);
                        this.store_out(Out::Stencil, v);
                    }
                    if en & 4 != 0 {
                        let (var, _) = this.out(Out::SampleMask);
                        let u = this.m.uint(32);
                        let pt = this.m.ptr(class::OUTPUT, u);
                        let zero = this.m.const_u32(0);
                        let p = this.emit(op::ACCESS_CHAIN, pt, &[var, zero]);
                        inst(&mut this.body, op::STORE, &[p, s[2]]);
                    }
                }
                ExpTarget::Prim => return Err(bad()),
            }
            Ok(None)
        })?;
        Ok(())
    }

    /// Declares one patch's LDS as `Patch Output uvec4 lds[ceil(bytes / 16)]` (tessellation control).
    pub(super) fn patch_lds_var(&mut self) -> u32 {
        let v4 = self.uvec4();
        let len = self.m.const_u32(self.cfg.abi.lds_bytes.div_ceil(16).max(1));
        let arr = self.m.ty(op::TYPE_ARRAY, &[v4, len]);
        let var = self.m.global(arr, class::OUTPUT);
        self.m.decorate(var, deco::PATCH, &[]);
        self.m.decorate(var, deco::LOCATION, &[0]);
        var
    }

    /// Pointer to the LDS dword at byte address `addr` of the patch output. The access is already guarded to
    /// aligned, in-range addresses ([`crate::gfx`]); the vector index is clamped all the same.
    pub(super) fn patch_lds_ptr(&mut self, var: u32, addr: u32) -> u32 {
        let u = self.m.uint(32);
        let (four, two, three) = (self.m.const_u32(4), self.m.const_u32(2), self.m.const_u32(3));
        let last = self.m.const_u32(self.cfg.abi.lds_bytes.div_ceil(16).max(1) - 1);
        let vec = self.emit(op::SHIFT_RIGHT_LOGICAL, u, &[addr, four]);
        let vec = self.ext(u, super::module::glsl::U_MIN, &[vec, last]);
        let dw = self.emit(op::SHIFT_RIGHT_LOGICAL, u, &[addr, two]);
        let comp = self.emit(op::BITWISE_AND, u, &[dw, three]);
        let pt = self.m.ptr(class::OUTPUT, u);
        self.emit(op::ACCESS_CHAIN, pt, &[var, vec, comp])
    }
}
