//! Image emission: storage reads / writes / atomics, explicit- and implicit-LOD samples, depth compares, gathers and
//! size queries. Each binding is declared with one sampled type ([`ImageSampledType`]); IR texels are raw dwords, so
//! accesses bitcast between the declared `vec4` and the IR type. Multisampled coordinates carry the sample index as
//! their last component, split off into the `Sample` image operand.

use super::module::{cap, class, deco, inst, op, scope};
use super::{Emitter, unsupported};
use crate::config::{ImageBinding, ImageDim, ImageKind, ImageSampledType, LiftConfig, LiftError, Stage};
use crate::ir::{Function, ImgRes, Inst, IrOp, SampleLod, Ty};

/// Image operand masks [A: SPIR-V Image Operands].
const BIAS: u32 = 0x1;
const LOD: u32 = 0x2;
const GRAD: u32 = 0x4;
const SAMPLE: u32 = 0x40;

/// Declared sampled type of image slot `slot`: `R32ui` for atomics, else the caller's hint for the descriptor, else
/// uint when hand-built IR accesses it with integer texels, else float.
pub(super) fn sampled_type(func: &Function, cfg: &LiftConfig, b: &ImageBinding, slot: u32) -> ImageSampledType {
    if b.kind == ImageKind::StorageAtomic {
        return ImageSampledType::Uint;
    }
    if let Some((_, t)) = cfg.image_types.iter().find(|(s, _)| *s == b.source) {
        return *t;
    }
    let int_texels = func.blocks.iter().flat_map(|bl| &bl.insts).any(|i| match &i.op {
        IrOp::ImageLoad(r) if r.image.0 == slot => i.result.is_some_and(|v| func.ty(v).elem() != Ty::F32),
        IrOp::ImageStore(r) if r.image.0 == slot => func.ty(i.args[r.index_args() + 1]).elem() != Ty::F32,
        _ => false,
    });
    if int_texels { ImageSampledType::Uint } else { ImageSampledType::Float }
}

impl Emitter<'_> {
    pub(super) fn image_elem(&mut self, t: ImageSampledType) -> u32 {
        match t {
            ImageSampledType::Float => self.m.float(32),
            ImageSampledType::Uint => self.m.uint(32),
            ImageSampledType::Sint => self.m.sint32(),
        }
    }

    /// `v` of type `from` as type `to` (a bitcast when they differ).
    fn cast(&mut self, v: u32, from: u32, to: u32) -> u32 {
        if from == to { v } else { self.emit(op::BITCAST, to, &[v]) }
    }

    /// Global for a descriptor binding: one descriptor, or the array `T[count]` of a bindless table (spec 15 §3:
    /// a sized array indexed with `NonUniform`, never a runtime array).
    pub(super) fn table_var(&mut self, ty: u32, table: bool, count: u32, storage: bool) -> u32 {
        if !table {
            return self.m.global(ty, class::UNIFORM_CONSTANT);
        }
        let (dynamic, nonuniform) = if storage {
            (cap::STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING, cap::STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING)
        } else {
            (cap::SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING, cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING)
        };
        for c in [cap::SHADER_NON_UNIFORM, dynamic, nonuniform] {
            self.m.caps.insert(c);
        }
        let len = self.m.const_u32(count.max(1));
        let arr = self.m.ty(op::TYPE_ARRAY, &[ty, len]);
        self.m.global(arr, class::UNIFORM_CONSTANT)
    }

    /// Pointer to element `idx` of a bindless array binding; the index and the access chain carry `NonUniform`.
    fn element(&mut self, var: u32, ty: u32, idx: u32) -> u32 {
        let u = self.m.uint(32);
        let k = self.emit(op::COPY_OBJECT, u, &[idx]);
        self.m.decorate(k, deco::NON_UNIFORM, &[]);
        let pt = self.m.ptr(class::UNIFORM_CONSTANT, ty);
        let p = self.emit(op::ACCESS_CHAIN, pt, &[var, k]);
        self.m.decorate(p, deco::NON_UNIFORM, &[]);
        p
    }

    /// A multisampled coordinate split into `(coordinate, sample index)`; other coordinates pass through.
    fn ms_coord(&mut self, dim: ImageDim, c: u32) -> (u32, Option<u32>) {
        if !dim.is_ms() {
            return (c, None);
        }
        let n = dim.coords() as u32 - 1;
        let u = self.m.uint(32);
        let vt = self.m.vec(u, n);
        let mut ops = vec![c, c];
        ops.extend(0..n);
        let coord = self.emit(op::VECTOR_SHUFFLE, vt, &ops);
        let sample = self.emit(op::COMPOSITE_EXTRACT, u, &[c, n]);
        (coord, Some(sample))
    }

    pub(super) fn image(&mut self, i: &Inst, ir: ImgRes, a: &[u32], rty: u32) -> Result<Option<u32>, LiftError> {
        let unresolved = LiftError::ResourceUnresolved { offset: i.offset };
        let slot = ir.image.0 as usize;
        let (var, ity, _) = *self.g.images.get(slot).ok_or(unresolved)?;
        // Bindless element indices lead the arguments (image, then sampler).
        let (idx, a) = a.split_at(ir.index_args().min(a.len()));
        let image_idx = (ir.indexed & 1 != 0).then(|| idx.first().copied()).flatten();
        let sampler_idx = (ir.indexed & 2 != 0).then(|| idx.last().copied()).flatten();
        let st = *self.image_types.get(slot).ok_or(unresolved)?;
        let kind = self.res.images.get(slot).ok_or(unresolved)?.kind;
        let pred = *i.args.last().ok_or_else(|| unsupported(i))?;
        let op_kind = i.op.clone();
        // Implicit derivatives exist only in fragment shaders (spec 02 fail-closed list).
        let derivative = op_kind.is_implicit_sample();
        if derivative && self.cfg.stage != Stage::Fragment {
            return Err(unsupported(i));
        }
        // `OpImageGather` / `OpImageDrefGather` require a 2D, Cube or Rect image.
        if matches!(&op_kind, IrOp::ImageSampleOp(_, s) if s.gather.is_some())
            && !matches!(ir.dim, ImageDim::D2 | ImageDim::D2Array | ImageDim::Cube | ImageDim::CubeArray)
        {
            return Err(unsupported(i));
        }
        // `OpImageRead` takes no mip level: a storage image has only the fetch-less `image_load`.
        let lod = match (&op_kind, a.len()) {
            (IrOp::ImageLoad(_), 3) if kind == ImageKind::Sampled => Some(a[1]),
            (IrOp::ImageLoad(_), 3) => return Err(unsupported(i)),
            _ => None,
        };
        // Storage images have no level count or per-LOD size in SPIR-V; discovery refuses `image_get_resinfo` on them.
        if matches!(op_kind, IrOp::ImageQuery(_)) && kind != ImageKind::Sampled {
            return Err(unsupported(i));
        }
        let sampler = if matches!(i.op, IrOp::ImageSample(_) | IrOp::ImageSampleOp(..)) {
            Some(*self.g.samplers.get(ir.sampler.0 as usize).ok_or(unresolved)?)
        } else {
            None
        };
        let data_ty = match i.op {
            IrOp::ImageStore(r) => Some(self.vty(i.args[r.index_args() + 1])),
            _ => None,
        };
        let body = |e: &mut Self| -> Result<Option<u32>, LiftError> {
            let elem = e.image_elem(st);
            let v4 = e.m.vec(elem, 4);
            let var = match image_idx {
                Some(k) => e.element(var, ity, k),
                None => var,
            };
            let img = e.emit(op::LOAD, ity, &[var]);
            if image_idx.is_some() {
                e.m.decorate(img, deco::NON_UNIFORM, &[]);
            }
            let sampled = |e: &mut Self| -> Result<u32, LiftError> {
                let (svar, sty, _) = sampler.ok_or(unresolved)?;
                let svar = match sampler_idx {
                    Some(k) => e.element(svar, sty, k),
                    None => svar,
                };
                let smp = e.emit(op::LOAD, sty, &[svar]);
                let sit = e.m.ty(op::TYPE_SAMPLED_IMAGE, &[ity]);
                let si = e.emit(op::SAMPLED_IMAGE, sit, &[img, smp]);
                if sampler_idx.is_some() {
                    e.m.decorate(smp, deco::NON_UNIFORM, &[]);
                }
                if image_idx.is_some() || sampler_idx.is_some() {
                    e.m.decorate(si, deco::NON_UNIFORM, &[]);
                }
                Ok(si)
            };
            Ok(match op_kind {
                // A location the program never writes is a sampled image: texel fetch, which every format supports.
                IrOp::ImageLoad(_) if kind == ImageKind::Sampled => {
                    let (coord, sample) = e.ms_coord(ir.dim, a[0]);
                    let mut ops = vec![img, coord];
                    ops.extend(sample.map(|s| [SAMPLE, s]).into_iter().flatten());
                    ops.extend(lod.map(|l| [LOD, l]).into_iter().flatten());
                    let r = e.emit(op::IMAGE_FETCH, v4, &ops);
                    Some(e.cast(r, v4, rty))
                }
                IrOp::ImageLoad(_) => {
                    let (coord, sample) = e.ms_coord(ir.dim, a[0]);
                    let mut ops = vec![img, coord];
                    ops.extend(sample.map(|s| [SAMPLE, s]).into_iter().flatten());
                    let r = e.emit(op::IMAGE_READ, v4, &ops);
                    Some(e.cast(r, v4, rty))
                }
                IrOp::ImageStore(_) => {
                    let (coord, sample) = e.ms_coord(ir.dim, a[0]);
                    let data = e.cast(a[1], data_ty.ok_or(unresolved)?, v4);
                    let mut ops = vec![img, coord, data];
                    ops.extend(sample.map(|s| [SAMPLE, s]).into_iter().flatten());
                    inst(&mut e.body, op::IMAGE_WRITE, &ops);
                    None
                }
                IrOp::ImageSample(_) => {
                    let si = sampled(e)?;
                    let r = e.emit(op::IMAGE_SAMPLE_EXPLICIT_LOD, v4, &[si, a[0], LOD, a[1]]);
                    Some(e.cast(r, v4, rty))
                }
                IrOp::ImageSampleOp(_, s) => {
                    let si = sampled(e)?;
                    let (coord, mut k) = (a[0], 1);
                    let dref = if s.dref {
                        k += 1;
                        Some(a[1])
                    } else {
                        None
                    };
                    let r = if let Some(c) = s.gather {
                        let o = match dref {
                            Some(d) => e.emit(op::IMAGE_DREF_GATHER, v4, &[si, coord, d]),
                            None => {
                                let comp = e.m.const_u32(u32::from(c));
                                e.emit(op::IMAGE_GATHER, v4, &[si, coord, comp])
                            }
                        };
                        e.cast(o, v4, rty)
                    } else {
                        let operands: Vec<u32> = match s.lod {
                            SampleLod::Implicit => vec![],
                            SampleLod::Bias => vec![BIAS, a[k]],
                            SampleLod::Lod => vec![LOD, a[k]],
                            SampleLod::Grad => vec![GRAD, a[k], a[k + 1]],
                        };
                        let implicit = matches!(s.lod, SampleLod::Implicit | SampleLod::Bias);
                        let (o, ty) = match (dref, implicit) {
                            (Some(_), true) => (op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD, elem),
                            (Some(_), false) => (op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, elem),
                            (None, true) => (op::IMAGE_SAMPLE_IMPLICIT_LOD, v4),
                            (None, false) => (op::IMAGE_SAMPLE_EXPLICIT_LOD, v4),
                        };
                        let mut ops = vec![si, coord];
                        ops.extend(dref);
                        ops.extend(operands);
                        let r = e.emit(o, ty, &ops);
                        e.cast(r, ty, rty)
                    };
                    Some(r)
                }
                IrOp::ImageQuery(_) => Some(e.image_query(ir.dim, img, a[0])),
                IrOp::ImageAtomic(_, k) => {
                    let u = e.m.uint(32);
                    let pt = e.m.ptr(class::IMAGE, u);
                    let (coord, sample) = e.ms_coord(ir.dim, a[0]);
                    let sample = sample.unwrap_or_else(|| e.m.const_u32(0));
                    let p = e.emit(op::IMAGE_TEXEL_POINTER, pt, &[var, coord, sample]);
                    if image_idx.is_some() {
                        e.m.decorate(p, deco::NON_UNIFORM, &[]);
                    }
                    Some(e.atomic(k, p, scope::QUEUE_FAMILY, &a[1..a.len() - 1]))
                }
                _ => None,
            })
        };
        // Sampling has no side effects and implicit derivatives need quad-uniform control flow: such a sample runs in
        // every lane, outside the EXEC predicate, and inactive lanes then read 0 as a predicated op's result does.
        if derivative && !self.is_true(pred) {
            let r = body(self)?;
            return Ok(match (r, i.result) {
                (Some(r), Some(_)) => {
                    let (p, null) = (self.id(pred), self.m.null(rty));
                    Some(self.emit(op::SELECT, rty, &[p, r, null]))
                }
                (r, _) => r,
            });
        }
        self.predicated(pred, i.result.map(|_| rty), body)
    }

    /// `image_get_resinfo` [A: RDNA2 ISA]: `(width, height, depth or layers, mip levels)`, unused size components 0.
    /// Sampled-image bindings only (the size of `lod` and the level count).
    fn image_query(&mut self, dim: ImageDim, img: u32, lod: u32) -> u32 {
        self.m.caps.insert(cap::IMAGE_QUERY);
        let u = self.m.uint(32);
        let n: u32 = match dim {
            ImageDim::D1 => 1,
            ImageDim::D2 | ImageDim::Cube | ImageDim::D1Array | ImageDim::D2Ms => 2,
            ImageDim::D3 | ImageDim::D2Array | ImageDim::D2MsArray | ImageDim::CubeArray => 3,
        };
        let sty = if n == 1 { u } else { self.m.vec(u, n) };
        let size = self.emit(op::IMAGE_QUERY_SIZE_LOD, sty, &[img, lod]);
        let levels = self.emit(op::IMAGE_QUERY_LEVELS, u, &[img]);
        let zero = self.m.const_u32(0);
        let mut parts: Vec<u32> = if n == 1 {
            vec![size]
        } else {
            (0..n).map(|c| self.emit(op::COMPOSITE_EXTRACT, u, &[size, c])).collect()
        };
        parts.resize(3, zero);
        parts.push(levels);
        let v4 = self.m.vec(u, 4);
        self.emit(op::COMPOSITE_CONSTRUCT, v4, &parts)
    }
}
