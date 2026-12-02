//! Memory-instruction lowering: SMEM, GLOBAL, MUBUF, MIMG and DS (spec 10 §1 scope).

use super::{Lowerer, R};
use crate::config::{ImageDim, LiftError};
use crate::ir::{AtomicOp, ImgRes, IrOp, Res, Scalar, Ty, Value};
use biscuit_isa::{FlatSegment, Inst, Modifiers, Reg, RegRange, SrcOperand};

fn atomic_of(name: &str) -> Option<AtomicOp> {
    Some(match name {
        "add" => AtomicOp::Add,
        "sub" => AtomicOp::Sub,
        "smin" | "min_i32" => AtomicOp::SMin,
        "umin" | "min_u32" => AtomicOp::UMin,
        "smax" | "max_i32" => AtomicOp::SMax,
        "umax" | "max_u32" => AtomicOp::UMax,
        "and" | "and_b32" => AtomicOp::And,
        "or" | "or_b32" => AtomicOp::Or,
        "xor" | "xor_b32" => AtomicOp::Xor,
        "swap" | "wrxchg_rtn_b32" => AtomicOp::Exchange,
        "cmpswap" => AtomicOp::CmpExchange,
        "add_u32" => AtomicOp::Add,
        "sub_u32" => AtomicOp::Sub,
        _ => return None,
    })
}

impl Lowerer<'_> {
    /// SMEM `s_load_*` / `s_buffer_load_*`.
    pub fn smem(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        if m == "s_dcache_inv" {
            return Some(Ok(()));
        }
        let buffer = m.starts_with("s_buffer_load_dword");
        if !(m.starts_with("s_load_dword") || buffer) {
            return None;
        }
        let r = (|| -> R {
            let d = *inst.dst.first().ok_or(self.err(m))?;
            let Reg::Sgpr(first) = d.reg else {
                return Err(self.err(m));
            };
            let sbase = inst.src.first().ok_or(self.err(m))?;
            let Modifiers::Smem(sm) = inst.mods else {
                return Err(self.err(m));
            };
            if let Some(k) = self.code_base(sbase).filter(|_| !buffer) {
                let mut off = self.c32((k + i64::from(sm.offset.imm)) as u32);
                if let Some(s) = sm.offset.sgpr {
                    let sv = self.read_reg(Reg::Sgpr(s))?;
                    off = self.bin(IrOp::IAdd, off, sv);
                }
                for i in 0..d.dwords {
                    let k = self.c32(4 * u32::from(i));
                    let o = self.bin(IrOp::IAdd, off, k);
                    let v = self.code_load(o);
                    self.write_s32(&RegRange { reg: Reg::Sgpr(first.wrapping_add(i)), dwords: 1 }, v)?;
                }
                return Ok(());
            }
            let base = if buffer {
                let SrcOperand::Reg(RegRange { reg: Reg::Sgpr(n), .. }) = sbase else {
                    return Err(self.err(m));
                };
                let (d0, d1) = (self.read_reg(Reg::Sgpr(*n))?, self.read_reg(Reg::Sgpr(n.wrapping_add(1)))?);
                let k = self.c32(0xFFFF);
                let hi = self.bin(IrOp::And, d1, k);
                self.op(IrOp::MakeU64, &[d0, hi], Ty::U64)
            } else {
                self.read64(sbase)?
            };
            let mut off = self.c32(sm.offset.imm as u32);
            if let Some(s) = sm.offset.sgpr {
                let sv = self.read_reg(Reg::Sgpr(s))?;
                off = self.bin(IrOp::IAdd, off, sv);
            }
            for i in 0..d.dwords {
                let k = self.c32(4 * u32::from(i));
                let o = self.bin(IrOp::IAdd, off, k);
                let v = self.op(IrOp::ScalarLoad, &[base, o], Ty::U32);
                self.write_s32(&RegRange { reg: Reg::Sgpr(first.wrapping_add(i)), dwords: 1 }, v)?;
            }
            Ok(())
        })();
        Some(r)
    }

    fn data_regs(&mut self, s: &SrcOperand) -> Result<Vec<Value>, LiftError> {
        match *s {
            SrcOperand::Reg(RegRange { reg: Reg::Vgpr(n), dwords }) => {
                Ok((0..dwords).map(|i| self.vread(n.wrapping_add(i))).collect())
            }
            _ => Err(self.err("vector data")),
        }
    }

    fn write_vrange(&mut self, inst: &Inst, vals: &[Value]) -> R {
        match inst.dst.first() {
            Some(RegRange { reg: Reg::Vgpr(n), .. }) => {
                let n = *n;
                for (i, v) in vals.iter().enumerate() {
                    self.write_v(n.wrapping_add(i as u8), *v);
                }
                Ok(())
            }
            _ => Err(self.err("vector destination")),
        }
    }

    /// GLOBAL loads, stores and atomics (FLAT/SCRATCH refused).
    pub fn flat(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        let body = m.strip_prefix("global_")?;
        let r = (|| -> R {
            let Modifiers::Flat(fm) = inst.mods else {
                return Err(self.err(m));
            };
            if fm.seg != FlatSegment::Global {
                return Err(self.err(m));
            }
            let vaddr = inst.src.first().ok_or(self.err(m))?;
            let saddr = inst.src.get(1).filter(|s| matches!(s, SrcOperand::Reg(RegRange { reg: Reg::Sgpr(_), .. })));
            if let Some(k) = saddr.and_then(|s| self.code_base(s)) {
                let n = match body {
                    "load_dword" => 1,
                    "load_dwordx2" => 2,
                    "load_dwordx3" => 3,
                    "load_dwordx4" => 4,
                    _ => return Err(self.err("store or atomic to code memory")),
                };
                let v = self.read32(vaddr)?;
                let mut vals = Vec::new();
                for i in 0..n {
                    let c = self.c32((k + i64::from(fm.offset) + 4 * i) as u32);
                    let b = self.bin(IrOp::IAdd, v, c);
                    vals.push(self.code_load(b));
                }
                return self.write_vrange(inst, &vals);
            }
            let mut addr = match saddr {
                Some(s) => {
                    let base = self.read64(s)?;
                    let v = self.read32(vaddr)?;
                    let v = self.op(IrOp::UConvert, &[v], Ty::U64);
                    self.bin(IrOp::IAdd, base, v)
                }
                None => self.read64(vaddr)?,
            };
            let k = self.c64(i64::from(fm.offset) as u64);
            addr = self.bin(IrOp::IAdd, addr, k);
            let pred = self.active();
            let dwords = |s: &str| match s.rsplit('x').next().and_then(|d| d.parse::<u8>().ok()) {
                Some(n) if s.contains("dwordx") => n,
                _ => 1,
            };
            if let Some(kind) = body.strip_prefix("load_") {
                let mut vals = Vec::new();
                for i in 0..dwords(kind) {
                    let k = self.c64(4 * u64::from(i));
                    let a = self.bin(IrOp::IAdd, addr, k);
                    vals.push(self.op(IrOp::BdaLoad, &[a, pred], Ty::U32));
                }
                return self.write_vrange(inst, &vals);
            }
            let data = inst.src.last().ok_or(self.err(m))?;
            let data = self.data_regs(data)?;
            if body.starts_with("store_") {
                for (i, v) in data.iter().enumerate() {
                    let k = self.c64(4 * i as u64);
                    let a = self.bin(IrOp::IAdd, addr, k);
                    self.void(IrOp::BdaStore, &[a, *v, pred]);
                }
                return Ok(());
            }
            let name = body.strip_prefix("atomic_").ok_or(self.err(m))?;
            let a = atomic_of(name).ok_or(self.err(m))?;
            let mut args = vec![addr, data[0]];
            if a == AtomicOp::CmpExchange {
                args.push(*data.get(1).ok_or(self.err(m))?);
            }
            args.push(pred);
            let r = self.op(IrOp::BdaAtomic(a), &args, Ty::U32);
            if fm.glc { self.write_vrange(inst, &[r]) } else { Ok(()) }
        })();
        Some(r)
    }

    /// MUBUF `buffer_*` (offen only; MTBUF, `idxen`, `lds`, `tfe` refused).
    pub fn buffer(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        if matches!(m, "buffer_gl0_inv" | "buffer_gl1_inv") {
            return Some(Ok(()));
        }
        let body = m.strip_prefix("buffer_")?;
        let r = (|| -> R {
            let Modifiers::Buffer(bm) = inst.mods else {
                return Err(self.err(m));
            };
            if bm.idxen || bm.lds || bm.tfe || bm.format.is_some() {
                return Err(self.err(m));
            }
            let rsrc = inst
                .src
                .iter()
                .position(|s| matches!(s, SrcOperand::Reg(RegRange { reg: Reg::Sgpr(_), dwords: 4 })))
                .ok_or(self.err(m))?;
            let SrcOperand::Reg(RegRange { reg: Reg::Sgpr(rn), .. }) = inst.src[rsrc] else {
                return Err(self.err(m));
            };
            let desc = self.read_reg(Reg::Sgpr(rn))?;
            let mut off = self.c32(u32::from(bm.offset));
            if let Some(so) = inst.src.get(rsrc + 1) {
                let v = self.read32(so)?;
                off = self.bin(IrOp::IAdd, off, v);
            }
            if bm.offen {
                let va = self.read32(inst.src.first().ok_or(self.err(m))?)?;
                off = self.bin(IrOp::IAdd, off, va);
            }
            let pred = self.active();
            let dwords = match body.rsplit('x').next().and_then(|d| d.parse::<u8>().ok()) {
                Some(n) if body.contains("dwordx") => n,
                _ => 1,
            };
            if body.starts_with("load_dword") {
                let mut vals = Vec::new();
                for i in 0..dwords {
                    let k = self.c32(4 * u32::from(i));
                    let o = self.bin(IrOp::IAdd, off, k);
                    vals.push(self.op(IrOp::BufferLoad(Res::UNRESOLVED), &[desc, o, pred], Ty::U32));
                }
                return self.write_vrange(inst, &vals);
            }
            let data = inst.src.get(rsrc + 2).ok_or(self.err(m))?;
            let data = self.data_regs(data)?;
            if body.starts_with("store_dword") {
                for (i, v) in data.iter().enumerate() {
                    let k = self.c32(4 * i as u32);
                    let o = self.bin(IrOp::IAdd, off, k);
                    self.void(IrOp::BufferStore(Res::UNRESOLVED), &[desc, o, *v, pred]);
                }
                return Ok(());
            }
            let a = atomic_of(body.strip_prefix("atomic_").ok_or(self.err(m))?).ok_or(self.err(m))?;
            let mut args = vec![desc, off, data[0]];
            if a == AtomicOp::CmpExchange {
                args.push(*data.get(1).ok_or(self.err(m))?);
            }
            args.push(pred);
            let r = self.op(IrOp::BufferAtomic(Res::UNRESOLVED, a), &args, Ty::U32);
            if bm.glc { self.write_vrange(inst, &[r]) } else { Ok(()) }
        })();
        Some(r)
    }

    /// MIMG load / store / explicit-LOD sample / atomics.
    pub fn image(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        let body = m.strip_prefix("image_")?;
        let r = (|| -> R {
            let Modifiers::Image(im) = inst.mods else {
                return Err(self.err(m));
            };
            if im.a16 || im.d16 || im.tfe || im.lwe {
                return Err(self.err(m));
            }
            let (dim, ncoord) = match im.dim {
                0 => (ImageDim::D1, 1),
                1 => (ImageDim::D2, 2),
                2 => (ImageDim::D3, 3),
                5 => (ImageDim::D2Array, 3),
                _ => return Err(self.err(m)),
            };
            let rsrc = inst
                .src
                .iter()
                .position(|s| matches!(s, SrcOperand::Reg(RegRange { reg: Reg::Sgpr(_), .. })))
                .ok_or(self.err(m))?;
            let SrcOperand::Reg(RegRange { reg: Reg::Sgpr(rn), .. }) = inst.src[rsrc] else {
                return Err(self.err(m));
            };
            let desc = self.read_reg(Reg::Sgpr(rn))?;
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
            let ir = ImgRes { image: Res::UNRESOLVED, sampler: Res::UNRESOLVED, dim };
            let comps: Vec<u32> = (0..4).filter(|c| im.dmask >> c & 1 == 1).collect();
            let coord = |lw: &mut Self, vals: &[Value], float: bool| -> Result<Value, LiftError> {
                let vals: Vec<Value> = vals.get(..ncoord).ok_or(lw.err(m))?.to_vec();
                let vals: Vec<Value> = if float { vals.iter().map(|v| lw.f(*v)).collect() } else { vals };
                let s = if float { Scalar::F32 } else { Scalar::U32 };
                Ok(if ncoord == 1 { vals[0] } else { lw.op(IrOp::Construct, &vals, Ty::vec(s, ncoord as u32)) })
            };
            match body {
                "load" | "sample_l" => {
                    let (op, ty, c) = if body == "load" {
                        (IrOp::ImageLoad(ir), Ty::Vec4(Scalar::U32), coord(self, &addr, false)?)
                    } else {
                        let ssamp = inst.src.get(rsrc + 1).ok_or(self.err(m))?;
                        let SrcOperand::Reg(RegRange { reg: Reg::Sgpr(sn), .. }) = *ssamp else {
                            return Err(self.err(m));
                        };
                        let sdesc = self.read_reg(Reg::Sgpr(sn))?;
                        let c = coord(self, &addr, true)?;
                        let lod = *addr.get(ncoord).ok_or(self.err(m))?;
                        let lod = self.f(lod);
                        let r = self.op(IrOp::ImageSample(ir), &[desc, sdesc, c, lod, pred], Ty::Vec4(Scalar::F32));
                        let vals: Vec<Value> =
                            comps.iter().map(|k| self.op(IrOp::Extract(*k), &[r], Ty::F32)).collect();
                        return self.write_vrange(inst, &vals);
                    };
                    let r = self.op(op, &[desc, c, pred], ty);
                    let vals: Vec<Value> = comps.iter().map(|k| self.op(IrOp::Extract(*k), &[r], Ty::U32)).collect();
                    self.write_vrange(inst, &vals)
                }
                "store" => {
                    let data = self.data_regs(inst.src.last().ok_or(self.err(m))?)?;
                    let c = coord(self, &addr, false)?;
                    let zero = self.c32(0);
                    let mut it = data.into_iter();
                    let parts: Vec<Value> =
                        (0..4).map(|k| if im.dmask >> k & 1 == 1 { it.next().unwrap_or(zero) } else { zero }).collect();
                    let v = self.op(IrOp::Construct, &parts, Ty::Vec4(Scalar::U32));
                    self.void(IrOp::ImageStore(ir), &[desc, c, v, pred]);
                    Ok(())
                }
                _ => {
                    let a = atomic_of(body.strip_prefix("atomic_").ok_or(self.err(m))?).ok_or(self.err(m))?;
                    if a == AtomicOp::CmpExchange {
                        return Err(self.err(m));
                    }
                    let data = self.data_regs(inst.src.last().ok_or(self.err(m))?)?;
                    let c = coord(self, &addr, false)?;
                    let r = self.op(IrOp::ImageAtomic(ir, a), &[desc, c, data[0], pred], Ty::U32);
                    if im.glc { self.write_vrange(inst, &[r]) } else { Ok(()) }
                }
            }
        })();
        Some(r)
    }

    /// DS (LDS) reads, writes, atomics and `ds_bpermute_b32`.
    pub fn ds(&mut self, inst: &Inst, m: &'static str) -> Option<R> {
        let body = m.strip_prefix("ds_")?;
        let r = (|| -> R {
            let Modifiers::Ds(dm) = inst.mods else {
                return Err(self.err(m));
            };
            if dm.gds {
                return Err(self.err(m));
            }
            let a = self.isrc(inst, 0)?;
            let k = self.c32(u32::from(dm.offset0) | (u32::from(dm.offset1) << 8));
            let addr = self.bin(IrOp::IAdd, a, k);
            if body == "bpermute_b32" {
                let d = self.isrc(inst, 1)?;
                let r = self.op(IrOp::Bpermute, &[addr, d], Ty::U32);
                return self.write_vdst(inst, r);
            }
            let pred = self.active();
            let n = if body.ends_with("_b64") { 2 } else { 1 };
            match body {
                "read_b32" | "read_b64" => {
                    let mut vals = Vec::new();
                    for i in 0..n {
                        let k = self.c32(4 * i);
                        let ai = self.bin(IrOp::IAdd, addr, k);
                        vals.push(self.op(IrOp::LdsLoad, &[ai, pred], Ty::U32));
                    }
                    self.write_vrange(inst, &vals)
                }
                "write_b32" | "write_b64" => {
                    let data = self.data_regs(inst.src.get(1).ok_or(self.err(m))?)?;
                    for (i, v) in data.iter().enumerate() {
                        let k = self.c32(4 * i as u32);
                        let ai = self.bin(IrOp::IAdd, addr, k);
                        self.void(IrOp::LdsStore, &[ai, *v, pred]);
                    }
                    self.lds_pending = true;
                    Ok(())
                }
                _ => {
                    let rtn = body.contains("_rtn_");
                    let name = body.replace("_rtn", "");
                    let a = atomic_of(&name).ok_or(self.err(m))?;
                    if a == AtomicOp::CmpExchange {
                        return Err(self.err(m));
                    }
                    let d = self.isrc(inst, 1)?;
                    let r = self.op(IrOp::LdsAtomic(a), &[addr, d, pred], Ty::U32);
                    self.lds_pending = true;
                    if rtn { self.write_vrange(inst, &[r]) } else { Ok(()) }
                }
            }
        })();
        Some(r)
    }
}
