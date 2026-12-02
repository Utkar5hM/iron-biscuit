//! MIMG lowering: `image_load` / `image_store` / atomics, `image_get_resinfo`, and the sample / gather family.
//!
//! Address VGPRs follow the RDNA2 ISA guide [A] "image address" order: `{offset} {bias} {z-compare} {derivatives}
//! {coordinates} {lod | clamp}`, derivatives as `dx` of every gradient axis then `dy` of every axis. Coordinates
//! include the array slice, cube face or MSAA fragment index. Offsets (`_o`), LOD clamps (`_cl`), 16-bit gradients
//! (`_g16`), implicit-LOD gathers, gathers on 1D / 1D-array / 3D images (SPIR-V `OpImageGather` forbids them) and cube
//! sampling (face-relative coordinates) are refused rather than approximated.
//! Implicit-derivative samples (`image_sample`, `_b`) are fragment-only (spec 02 fail-closed list). Texel values are
//! typed F32 in the IR (raw dwords, bitcast); the emitter declares each binding's sampled type (float by default,
//! uint for atomics or a [`crate::config::LiftConfig::image_types`] hint) and bitcasts at the access.

use super::{Lowerer, R};
use crate::config::{ImageDim, LiftError, Stage};
use crate::ir::{AtomicOp, ImgRes, IrOp, Res, SampleLod, SampleOp, Scalar, Ty, Value};
use biscuit_isa::{Inst, Modifiers, Reg, RegRange, SrcOperand};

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

    /// MIMG loads, stores, atomics, `image_get_resinfo` and samples / gathers.
    pub fn image(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        let body = m.strip_prefix("image_")?;
        Some((|| -> R {
            let Modifiers::Image(im) = inst.mods else {
                return Err(self.err(m));
            };
            if im.a16 || im.d16 || im.tfe || im.lwe {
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
            let ir = ImgRes { image: Res::unresolved(u32::from(rw)), sampler: Res::UNRESOLVED, dim };
            let comps: Vec<u32> = (0..4).filter(|c| im.dmask >> c & 1 == 1).collect();
            let n = dim.coords();
            let icoord = |lw: &mut Self, vals: &[Value]| -> Result<Value, LiftError> {
                let c = vals.get(..n).ok_or(lw.err(m))?;
                Ok(lw.vector(c, Scalar::U32))
            };
            match body {
                "load" => {
                    args.push(icoord(self, &addr)?);
                    args.push(pred);
                    let r = self.op(IrOp::ImageLoad(ir), &args, Ty::Vec4(Scalar::F32));
                    let vals: Vec<Value> = comps.iter().map(|k| self.op(IrOp::Extract(*k), &[r], Ty::F32)).collect();
                    self.write_vrange(inst, &vals)
                }
                "store" => {
                    let data = self.data_regs(inst.src.last().ok_or(self.err(m))?)?;
                    args.push(icoord(self, &addr)?);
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
                    if matches!(dim, ImageDim::Cube) || dim.is_ms() {
                        return Err(self.err(m));
                    }
                    args.push(*addr.first().ok_or(self.err(m))?);
                    args.push(pred);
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
                    args.push(icoord(self, &addr)?);
                    args.extend([data[0], pred]);
                    let r = self.op(IrOp::ImageAtomic(ir, a), &args, Ty::U32);
                    if im.glc { self.write_vrange(inst, &[r]) } else { Ok(()) }
                }
                _ => self.sample(inst, m, body, ir, args, &addr, &comps, pred),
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
        if dim.is_ms() || dim == ImageDim::Cube {
            return Err(self.err(m));
        }
        let implicit = matches!(lod, None | Some("b"));
        if (implicit && self.cfg.stage != Stage::Fragment) || (gather && lod != Some("lz")) {
            return Err(self.err(m));
        }
        // `OpImageGather` / `OpImageDrefGather` take only 2D, Cube or Rect images [A: SPIR-V]; cube sampling is
        // refused above, so gathers are 2D and 2D-array only (1D, 1D-array and 3D refused).
        if gather && !matches!(dim, ImageDim::D2 | ImageDim::D2Array) {
            return Err(self.err(m));
        }
        let ssamp = inst.src.iter().rposition(|s| matches!(s, SrcOperand::Reg(RegRange { reg: Reg::Sgpr(_), dwords: 4 })));
        let Some(SrcOperand::Reg(RegRange { reg: Reg::Sgpr(sn), .. })) = ssamp.map(|i| inst.src[i]) else {
            return Err(self.err(m));
        };
        args.extend(self.desc_words(sn, 4)?);
        ir.sampler = Res::unresolved(4);
        let a = self.sample_addr(addr, dim, dref, lod).ok_or(self.err(m))?;
        let coord = self.vector(&a.coord, Scalar::F32);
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
            if let Some((dx, dy)) = &a.grad {
                let (x, y) = (self.vector(dx, Scalar::F32), self.vector(dy, Scalar::F32));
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
}

/// Gather component selected by a single-bit `dmask`.
fn im_component(comps: &[u32]) -> Option<u8> {
    match comps {
        [c] => Some(*c as u8),
        _ => None,
    }
}
