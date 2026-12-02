//! MIMG lowering: `image_load[_mip]` / `image_store` / atomics, `image_get_resinfo`, and the sample / gather family.
//!
//! Address VGPRs follow the RDNA2 ISA guide [A] "image address" order: `{offset} {bias} {z-compare} {derivatives}
//! {coordinates} {lod | clamp}`, derivatives as `dx` of every gradient axis then `dy` of every axis. Coordinates
//! include the array slice, cube face or MSAA fragment index. Offsets (`_o`), LOD clamps (`_cl`), 16-bit gradients
//! (`_g16`), implicit-LOD gathers and gathers on 1D / 1D-array / 3D images (SPIR-V `OpImageGather` forbids them) are
//! refused rather than approximated, and so are `image_bvh*_intersect_ray` (Slice 9).
//! Implicit-derivative samples (`image_sample`, `_b`) are fragment-only (spec 02 fail-closed list). Texel values are
//! typed F32 in the IR (raw dwords, bitcast); the emitter declares each binding's sampled type (float by default,
//! uint for atomics or a [`crate::config::LiftConfig::image_types`] hint) and bitcasts at the access.
//!
//! Slice 5 (spec 15 §2-§3):
//! - `a16`: coordinates and the trailing lod / mip pack two per dword, low half first (16-bit unsigned texel
//!   coordinates, binary16 sample coordinates and lod, converted exactly to F32); a bias is a binary16 in the low half
//!   of its own dword; the compare value and the derivatives keep their dwords.
//! - Cube sampling: the guest's face-relative `(s, t, f)` becomes the direction vector Vulkan samples with (the
//!   inverse of the Vulkan cube face table [A]); texel access to a cube goes through a `D2Array` binding of the T#.

use super::{Lowerer, R};
use crate::config::{ImageDim, LiftError, Stage};
use crate::ir::{AtomicOp, FloatCmp, ImgRes, IntCmp, IrOp, Res, SampleLod, SampleOp, Scalar, Ty, Value};
use biscuit_isa::{ImgOp, Inst, Modifiers, Opcode, Reg, RegRange, SrcOperand};

/// Address dwords of one sample / gather, split by role.
struct SampleAddr {
    bias: Option<Value>,
    dref: Option<Value>,
    grad: Option<(Vec<Value>, Vec<Value>)>,
    coord: Vec<Value>,
    lod: Option<Value>,
}

impl Lowerer<'_> {
    /// The `n` dwords of a descriptor in SGPRs starting at `first`.
    pub(super) fn desc_words(&mut self, first: u8, n: u8) -> Result<Vec<Value>, LiftError> {
        (0..n).map(|i| self.read_reg(Reg::Sgpr(first.wrapping_add(i)))).collect()
    }

    /// `n` (1..=4) values as a scalar or vector of `s` (floats bitcast from the raw address dwords).
    fn vector(&mut self, vals: &[Value], s: Scalar) -> Value {
        let vals: Vec<Value> = if s == Scalar::F32 { vals.iter().map(|v| self.f(*v)).collect() } else { vals.to_vec() };
        match vals[..] {
            [one] => one,
            _ => self.op(IrOp::Construct, &vals, Ty::vec(s, vals.len() as u32)),
        }
    }

    /// The first `n` integer address operands: dwords, or under `a16` the zero-extended halves of `ceil(n / 2)` dwords.
    fn texel_addr(&mut self, addr: &[Value], n: usize, a16: bool) -> Option<Vec<Value>> {
        if !a16 {
            return addr.get(..n).map(<[Value]>::to_vec);
        }
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let w = *addr.get(k / 2)?;
            out.push(self.half_i(w, k % 2 == 1, false));
        }
        Some(out)
    }

    /// MIMG loads, stores, atomics, `image_get_resinfo` and samples / gathers.
    pub fn image(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        let body = m.strip_prefix("image_")?;
        Some((|| -> R {
            if matches!(inst.op, Opcode::Img(ImgOp::ImageBvhIntersectRay | ImgOp::ImageBvh64IntersectRay)) {
                return Err(self.err(m));
            }
            let Modifiers::Image(im) = inst.mods else {
                return Err(self.err(m));
            };
            if im.d16 || im.tfe || im.lwe {
                return Err(self.err(m));
            }
            let dim = ImageDim::from_mimg(im.dim).ok_or(self.err(m))?;
            let rsrc = inst
                .src
                .iter()
                .position(|s| matches!(s, SrcOperand::Reg(RegRange { reg: Reg::Sgpr(_), .. })))
                .ok_or(self.err(m))?;
            let SrcOperand::Reg(RegRange { reg: Reg::Sgpr(rn), dwords: rw }) = inst.src[rsrc] else {
                return Err(self.err(m));
            };
            let mut args = self.desc_words(rn, rw)?;
            let mut addr = Vec::new();
            for s in &inst.src[..rsrc] {
                match *s {
                    SrcOperand::Reg(RegRange { reg: Reg::Vgpr(n), dwords }) => {
                        for i in 0..dwords {
                            addr.push(self.vread(n.wrapping_add(i)));
                        }
                    }
                    _ => return Err(self.err(m)),
                }
            }
            let pred = self.active();
            // Texel access to a cube addresses `(x, y, face)` of a 2D-array view (`OpImageFetch` forbids `Dim Cube`).
            let tdim = if dim == ImageDim::Cube { ImageDim::D2Array } else { dim };
            let ir = ImgRes::pending(u32::from(rw), tdim);
            let comps: Vec<u32> = (0..4).filter(|c| im.dmask >> c & 1 == 1).collect();
            let n = tdim.coords();
            match body {
                "load" | "load_mip" => {
                    let mip = body == "load_mip";
                    if mip && tdim.is_ms() {
                        return Err(self.err(m));
                    }
                    let a = self.texel_addr(&addr, n + usize::from(mip), im.a16).ok_or(self.err(m))?;
                    args.push(self.vector(&a[..n], Scalar::U32));
                    args.extend(a.get(n).copied());
                    args.push(pred);
                    let r = self.op(IrOp::ImageLoad(ir), &args, Ty::Vec4(Scalar::F32));
                    let vals: Vec<Value> = comps.iter().map(|k| self.op(IrOp::Extract(*k), &[r], Ty::F32)).collect();
                    self.write_vrange(inst, &vals)
                }
                "store" => {
                    let data = self.data_regs(inst.src.last().ok_or(self.err(m))?)?;
                    let a = self.texel_addr(&addr, n, im.a16).ok_or(self.err(m))?;
                    args.push(self.vector(&a, Scalar::U32));
                    let zero = self.c32(0);
                    let mut it = data.into_iter();
                    let parts: Vec<Value> =
                        (0..4).map(|k| if im.dmask >> k & 1 == 1 { it.next().unwrap_or(zero) } else { zero }).collect();
                    let parts: Vec<Value> = parts.into_iter().map(|p| self.f(p)).collect();
                    let v = self.op(IrOp::Construct, &parts, Ty::Vec4(Scalar::F32));
                    args.extend([v, pred]);
                    self.void(IrOp::ImageStore(ir), &args);
                    Ok(())
                }
                "get_resinfo" => {
                    if tdim.is_ms() {
                        return Err(self.err(m));
                    }
                    let a = self.texel_addr(&addr, 1, im.a16).ok_or(self.err(m))?;
                    args.extend([a[0], pred]);
                    let r = self.op(IrOp::ImageQuery(ir), &args, Ty::Vec4(Scalar::U32));
                    let vals: Vec<Value> = comps.iter().map(|k| self.op(IrOp::Extract(*k), &[r], Ty::U32)).collect();
                    self.write_vrange(inst, &vals)
                }
                _ if body.starts_with("atomic_") => {
                    let a = super::mem::atomic_of(&body["atomic_".len()..]).ok_or(self.err(m))?;
                    if a == AtomicOp::CmpExchange {
                        return Err(self.err(m));
                    }
                    let data = self.data_regs(inst.src.last().ok_or(self.err(m))?)?;
                    let c = self.texel_addr(&addr, n, im.a16).ok_or(self.err(m))?;
                    args.push(self.vector(&c, Scalar::U32));
                    args.extend([data[0], pred]);
                    let r = self.op(IrOp::ImageAtomic(ir, a), &args, Ty::U32);
                    if im.glc { self.write_vrange(inst, &[r]) } else { Ok(()) }
                }
                _ => {
                    let ir = ImgRes { dim, ..ir };
                    self.sample(inst, m, body, ir, args, &addr, &comps, pred, im.a16)
                }
            }
        })())
    }

    /// `image_sample*` / `image_gather4*`; `args` holds the image descriptor dwords.
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &mut self,
        inst: &Inst,
        m: &'static str,
        body: &str,
        mut ir: ImgRes,
        mut args: Vec<Value>,
        addr: &[Value],
        comps: &[u32],
        pred: Value,
        a16: bool,
    ) -> R {
        let (gather, rest) = match (body.strip_prefix("gather4"), body.strip_prefix("sample")) {
            (Some(r), _) => (true, r),
            (_, Some(r)) => (false, r),
            _ => return Err(self.err(m)),
        };
        let (mut dref, mut lod) = (false, None);
        for t in rest.split('_').filter(|t| !t.is_empty()) {
            match (t, lod) {
                ("c", _) if !dref => dref = true,
                ("b" | "l" | "lz" | "d", None) => lod = Some(t),
                _ => return Err(self.err(m)),
            }
        }
        let dim = ir.dim;
        if dim.is_ms() {
            return Err(self.err(m));
        }
        let implicit = matches!(lod, None | Some("b"));
        if (implicit && self.cfg.stage != Stage::Fragment) || (gather && lod != Some("lz")) {
            return Err(self.err(m));
        }
        // `OpImageGather` / `OpImageDrefGather` take only 2D, Cube or Rect images [A: SPIR-V] (1D, 1D-array and 3D
        // refused).
        if gather && !matches!(dim, ImageDim::D2 | ImageDim::D2Array | ImageDim::Cube) {
            return Err(self.err(m));
        }
        let ssamp = inst.src.iter().rposition(|s| matches!(s, SrcOperand::Reg(RegRange { reg: Reg::Sgpr(_), dwords: 4 })));
        let Some(SrcOperand::Reg(RegRange { reg: Reg::Sgpr(sn), .. })) = ssamp.map(|i| inst.src[i]) else {
            return Err(self.err(m));
        };
        args.extend(self.desc_words(sn, 4)?);
        ir.sampler = Res::unresolved(4);
        let vals = if a16 { self.unpack_a16(addr, dim, dref, lod)?.ok_or(self.err(m))? } else { addr.to_vec() };
        let a = self.sample_addr(&vals, dim, dref, lod).ok_or(self.err(m))?;
        let (coord, grad) = if dim == ImageDim::Cube {
            let c: Vec<Value> = a.coord.iter().map(|v| self.f(*v)).collect();
            let (face, layer) = self.cube_face(c[2]);
            let [x, y, z] = self.cube_map(face, c[0], c[1], true);
            let coord = if self.cfg.target.cube_array {
                ir.dim = ImageDim::CubeArray;
                self.op(IrOp::Construct, &[x, y, z, layer], Ty::Vec4(Scalar::F32))
            } else {
                self.op(IrOp::Construct, &[x, y, z], Ty::Vec3(Scalar::F32))
            };
            let grad = match &a.grad {
                Some((dx, dy)) => {
                    let (dx, dy): (Vec<Value>, Vec<Value>) =
                        (dx.iter().map(|v| self.f(*v)).collect(), dy.iter().map(|v| self.f(*v)).collect());
                    let gx = self.cube_map(face, dx[0], dx[1], false);
                    let gy = self.cube_map(face, dy[0], dy[1], false);
                    let ty = Ty::Vec3(Scalar::F32);
                    Some((self.op(IrOp::Construct, &gx, ty), self.op(IrOp::Construct, &gy, ty)))
                }
                None => None,
            };
            (coord, grad)
        } else {
            let grad = a.grad.as_ref().map(|(dx, dy)| (self.vector(dx, Scalar::F32), self.vector(dy, Scalar::F32)));
            (self.vector(&a.coord, Scalar::F32), grad)
        };
        args.push(coord);
        if lod == Some("lz") {
            let z = self.op(IrOp::Const(0), &[], Ty::F32);
            if !gather && !dref {
                args.extend([z, pred]);
                let r = self.op(IrOp::ImageSample(ir), &args, Ty::Vec4(Scalar::F32));
                return self.sample_result(inst, r, comps);
            }
            args.extend(a.dref.map(|d| self.f(d)));
            if !gather {
                args.push(z);
            }
        } else if lod == Some("l") && !dref {
            let l = a.lod.map(|v| self.f(v)).ok_or(self.err(m))?;
            args.extend([l, pred]);
            let r = self.op(IrOp::ImageSample(ir), &args, Ty::Vec4(Scalar::F32));
            return self.sample_result(inst, r, comps);
        } else {
            args.extend(a.dref.map(|d| self.f(d)));
            args.extend(a.bias.or(a.lod).map(|v| self.f(v)));
            if let Some((x, y)) = grad {
                args.extend([x, y]);
            }
        }
        args.push(pred);
        let op = SampleOp {
            lod: match lod {
                None => SampleLod::Implicit,
                Some("b") => SampleLod::Bias,
                Some("d") => SampleLod::Grad,
                _ => SampleLod::Lod,
            },
            dref,
            gather: gather.then(|| im_component(comps)).flatten(),
        };
        if gather && op.gather.is_none() {
            return Err(self.err(m));
        }
        if dref && !gather {
            if comps != [0] {
                return Err(self.err(m));
            }
            let r = self.op(IrOp::ImageSampleOp(ir, op), &args, Ty::F32);
            return self.write_vrange(inst, &[r]);
        }
        let r = self.op(IrOp::ImageSampleOp(ir, op), &args, Ty::Vec4(Scalar::F32));
        if gather {
            let vals: Vec<Value> = (0..4).map(|k| self.op(IrOp::Extract(k), &[r], Ty::F32)).collect();
            return self.write_vrange(inst, &vals);
        }
        self.sample_result(inst, r, comps)
    }

    fn sample_result(&mut self, inst: &Inst, r: Value, comps: &[u32]) -> R {
        let vals: Vec<Value> = comps.iter().map(|k| self.op(IrOp::Extract(*k), &[r], Ty::F32)).collect();
        self.write_vrange(inst, &vals)
    }

    /// Expands an `a16` sample address into one value per logical operand (the non-`a16` layout): the bias (first
    /// dword, when present) and every packed coordinate / lod become F32 values converted from their binary16 half;
    /// the compare value and the derivatives pass through. `Ok(None)` when too few dwords were supplied.
    fn unpack_a16(
        &mut self,
        addr: &[Value],
        dim: ImageDim,
        dref: bool,
        lod: Option<&str>,
    ) -> Result<Option<Vec<Value>>, LiftError> {
        self.need_f16()?;
        let bias = lod == Some("b");
        let whole = usize::from(bias) + usize::from(dref) + if lod == Some("d") { 2 * dim.grad_axes() } else { 0 };
        let packed = dim.coords() + usize::from(lod == Some("l"));
        let (Some(head), Some(tail)) = (addr.get(..whole), addr.get(whole..)) else {
            return Ok(None);
        };
        let mut out = head.to_vec();
        if bias {
            out[0] = self.half_to_f32(head[0], false);
        }
        for k in 0..packed {
            let Some(w) = tail.get(k / 2).copied() else {
                return Ok(None);
            };
            out.push(self.half_to_f32(w, k % 2 == 1));
        }
        Ok(Some(out))
    }

    /// Splits the address dwords of a sample by role; `None` when too few were supplied.
    fn sample_addr(&self, addr: &[Value], dim: ImageDim, dref: bool, lod: Option<&str>) -> Option<SampleAddr> {
        let mut it = addr.iter().copied();
        let bias = if lod == Some("b") { Some(it.next()?) } else { None };
        let dref = if dref { Some(it.next()?) } else { None };
        let grad = if lod == Some("d") {
            let g = dim.grad_axes();
            let dx: Vec<Value> = it.by_ref().take(g).collect();
            let dy: Vec<Value> = it.by_ref().take(g).collect();
            if dx.len() != g || dy.len() != g {
                return None;
            }
            Some((dx, dy))
        } else {
            None
        };
        let coord: Vec<Value> = it.by_ref().take(dim.coords()).collect();
        if coord.len() != dim.coords() {
            return None;
        }
        let lod = if lod == Some("l") { Some(it.next()?) } else { None };
        Some(SampleAddr { bias, dref, grad, coord, lod })
    }

    fn fconst(&mut self, v: f32) -> Value {
        self.op(IrOp::Const(u64::from(v.to_bits())), &[], Ty::F32)
    }

    /// `v_cube{id,sc,tc,ma}_f32` of direction `(x, y, z)`: the major axis is z when `|z| >= |x|, |y|`, else y when
    /// `|y| >= |x|`, else x. Per major axis (id, sc, tc, ma): z `(z<0 ? 5 : 4, z<0 ? -x : x, -y, 2z)`, y
    /// `(y<0 ? 3 : 2, x, y<0 ? -z : z, 2y)`, x `(x<0 ? 1 : 0, x<0 ? z : -z, -y, 2x)` [A RDNA2 ISA VOP3; B LLVM
    /// `ConstantFolding` amdgcn_cube*].
    pub(super) fn cube_op(&mut self, m: &str, x: Value, y: Value, z: Value) -> Value {
        let (ax, ay, az) = (self.op(IrOp::FAbs, &[x], Ty::F32), self.op(IrOp::FAbs, &[y], Ty::F32), self.op(IrOp::FAbs, &[z], Ty::F32));
        let ge = |l: &mut Self, a, b| l.op(IrOp::FCmp(FloatCmp::OGe), &[a, b], Ty::Bool);
        let (zx, zy) = (ge(self, az, ax), ge(self, az, ay));
        let zmaj = self.op(IrOp::LogicalAnd, &[zx, zy], Ty::Bool);
        let ymaj = ge(self, ay, ax);
        let zero = self.fconst(0.0);
        let neg = |l: &mut Self, v| l.op(IrOp::FCmp(FloatCmp::OLt), &[v, zero], Ty::Bool);
        let (xn, yn, zn) = (neg(self, x), neg(self, y), neg(self, z));
        let pick = |l: &mut Self, vz, vy, vx| {
            let r = l.sel(ymaj, vy, vx);
            l.sel(zmaj, vz, r)
        };
        let fneg = |l: &mut Self, v| l.op(IrOp::FNeg, &[v], Ty::F32);
        match m {
            "v_cubeid_f32" => {
                let f: Vec<Value> = (0..6u8).map(|k| self.fconst(f32::from(k))).collect();
                let (vz, vy, vx) = (self.sel(zn, f[5], f[4]), self.sel(yn, f[3], f[2]), self.sel(xn, f[1], f[0]));
                pick(self, vz, vy, vx)
            }
            "v_cubesc_f32" => {
                let (nx, nz) = (fneg(self, x), fneg(self, z));
                let (vz, vx) = (self.sel(zn, nx, x), self.sel(xn, z, nz));
                pick(self, vz, x, vx)
            }
            "v_cubetc_f32" => {
                let (ny, nz) = (fneg(self, y), fneg(self, z));
                let vy = self.sel(yn, nz, z);
                pick(self, ny, vy, ny)
            }
            _ => {
                let two = self.fconst(2.0);
                let (vz, vy, vx) = (self.bin(IrOp::FMul, z, two), self.bin(IrOp::FMul, y, two), self.bin(IrOp::FMul, x, two));
                pick(self, vz, vy, vx)
            }
        }
    }

    /// `(face, layer)` of the guest's cube slice coordinate `f`: `face = RNE(f) mod 6` (U32) and
    /// `layer = RNE(f) / 6` (F32, the array layer of a cube-array view). NaN and negatives read slice 0.
    fn cube_face(&mut self, f: Value) -> (Value, Value) {
        let r = self.op(IrOp::RoundEven, &[f], Ty::F32);
        let (lo, hi) = (self.fconst(0.0), self.fconst(16_777_216.0));
        let r = self.bin(IrOp::FMax, r, lo);
        let r = self.bin(IrOp::FMin, r, hi);
        let u = self.op(IrOp::ConvFToU, &[r], Ty::U32);
        let six = self.c32(6);
        let (face, layer) = (self.bin(IrOp::UMod, u, six), self.bin(IrOp::UDiv, u, six));
        (face, self.op(IrOp::ConvUToF, &[layer], Ty::F32))
    }

    /// Direction for face-relative `(s, t)` (`unit`: `(a, b) = (2s - 3, 2t - 3)`, major component 1), or the same
    /// linear map applied to a gradient (`(a, b) = (2 ds, 2 dt)`, major component 0). The hardware face coordinates
    /// span [1, 2]: `s = sc / |cubema| + 1.5` with `cubema = 2 major` [B LLVM AMDGPU cube lowering; M iGPU
    /// `oracle gfx-diff` cube_sample]. Faces 0..=5 are `(1,-b,-a), (-1,-b,a), (a,1,b), (a,-1,-b), (a,-b,1),
    /// (-a,-b,-1)`.
    fn cube_map(&mut self, face: Value, s: Value, t: Value, unit: bool) -> [Value; 3] {
        let two = self.fconst(2.0);
        let (mut a, mut b) = (self.bin(IrOp::FMul, s, two), self.bin(IrOp::FMul, t, two));
        let (pm, nm) = if unit {
            let three = self.fconst(3.0);
            a = self.bin(IrOp::FSub, a, three);
            b = self.bin(IrOp::FSub, b, three);
            (self.fconst(1.0), self.fconst(-1.0))
        } else {
            let z = self.fconst(0.0);
            (z, z)
        };
        let (na, nb) = (self.op(IrOp::FNeg, &[a], Ty::F32), self.op(IrOp::FNeg, &[b], Ty::F32));
        let mut is = Vec::with_capacity(6);
        for k in 0..6 {
            let c = self.c32(k);
            is.push(self.cmp(IntCmp::Eq, face, c));
        }
        let x = self.sel(is[5], na, a);
        let x = self.sel(is[1], nm, x);
        let x = self.sel(is[0], pm, x);
        let y = self.sel(is[3], nm, nb);
        let y = self.sel(is[2], pm, y);
        let z = self.sel(is[4], pm, nm);
        let z = self.sel(is[3], nb, z);
        let z = self.sel(is[2], b, z);
        let z = self.sel(is[1], a, z);
        let z = self.sel(is[0], na, z);
        [x, y, z]
    }
}

/// Gather component selected by a single-bit `dmask`.
fn im_component(comps: &[u32]) -> Option<u8> {
    match comps {
        [c] => Some(*c as u8),
        _ => None,
    }
}
