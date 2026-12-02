//! Memory-instruction lowering: SMEM, GLOBAL, MUBUF, MIMG and DS (spec 10 §1 scope).

use super::{Lowerer, R};
use crate::config::LiftError;
use crate::ir::{AtomicOp, IrOp, Res, Ty, Value};
use biscuit_isa::{FlatSegment, Inst, Modifiers, Reg, RegRange, SrcOperand};

pub(super) fn atomic_of(name: &str) -> Option<AtomicOp> {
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

/// Dwords of a whole-dword access suffix (`dword`, `dwordx2`, `dwordx3`, `dwordx4`); `None` for any other width.
fn dword_count(kind: &str) -> Option<u8> {
    Some(match kind {
        "dword" => 1,
        "dwordx2" => 2,
        "dwordx3" => 3,
        "dwordx4" => 4,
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

    pub(super) fn data_regs(&mut self, s: &SrcOperand) -> Result<Vec<Value>, LiftError> {
        match *s {
            SrcOperand::Reg(RegRange { reg: Reg::Vgpr(n), dwords }) => {
                Ok((0..dwords).map(|i| self.vread(n.wrapping_add(i))).collect())
            }
            _ => Err(self.err("vector data")),
        }
    }

    pub(super) fn write_vrange(&mut self, inst: &Inst, vals: &[Value]) -> R {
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
            // Only whole-dword forms: sub-dword (`ubyte`, `sbyte`, `ushort`, `sshort`, `byte`, `short`, `_d16*`) and
            // `_addtid` accesses are refused, never widened to a dword (a widened store would clobber its neighbours).
            if let Some(kind) = body.strip_prefix("load_") {
                let n = dword_count(kind).ok_or(self.err(m))?;
                let mut vals = Vec::new();
                for i in 0..n {
                    let k = self.c64(4 * u64::from(i));
                    let a = self.bin(IrOp::IAdd, addr, k);
                    vals.push(self.op(IrOp::BdaLoad, &[a, pred], Ty::U32));
                }
                return self.write_vrange(inst, &vals);
            }
            if let Some(kind) = body.strip_prefix("store_") {
                dword_count(kind).ok_or(self.err(m))?;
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
            let desc = self.desc_words(rn, 4)?;
            let res = Res::unresolved(4);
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
                    let args: Vec<Value> = desc.iter().copied().chain([o, pred]).collect();
                    vals.push(self.op(IrOp::BufferLoad(res), &args, Ty::U32));
                }
                return self.write_vrange(inst, &vals);
            }
            let data = inst.src.get(rsrc + 2).ok_or(self.err(m))?;
            let data = self.data_regs(data)?;
            if body.starts_with("store_dword") {
                for (i, v) in data.iter().enumerate() {
                    let k = self.c32(4 * i as u32);
                    let o = self.bin(IrOp::IAdd, off, k);
                    let args: Vec<Value> = desc.iter().copied().chain([o, *v, pred]).collect();
                    self.void(IrOp::BufferStore(res), &args);
                }
                return Ok(());
            }
            let a = atomic_of(body.strip_prefix("atomic_").ok_or(self.err(m))?).ok_or(self.err(m))?;
            let mut args = desc.clone();
            args.extend([off, data[0]]);
            if a == AtomicOp::CmpExchange {
                args.push(*data.get(1).ok_or(self.err(m))?);
            }
            args.push(pred);
            let r = self.op(IrOp::BufferAtomic(res, a), &args, Ty::U32);
            if bm.glc { self.write_vrange(inst, &[r]) } else { Ok(()) }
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
            let offset = u32::from(dm.offset0) | (u32::from(dm.offset1) << 8);
            if body == "swizzle_b32" {
                return self.swizzle(inst, a, offset);
            }
            let k = self.c32(offset);
            let addr = self.bin(IrOp::IAdd, a, k);
            if body == "bpermute_b32" {
                let d = self.isrc(inst, 1)?;
                let r = self.op(IrOp::Bpermute, &[addr, d], Ty::U32);
                return self.write_vdst(inst, r);
            }
            let pred = self.active();
            let n = if body.ends_with("_b64") { 2 } else { 1 };
            // `ds_read2/write2[st64]_b32` [A]: two dwords at `addr + offset0 * s` and `addr + offset1 * s`, with the
            // stride `s` = 4 bytes, or 256 (64 dwords) for the `st64` forms.
            let pair = |lw: &mut Self, st64: bool| -> [Value; 2] {
                let s = if st64 { 256 } else { 4 };
                let (k0, k1) = (lw.c32(u32::from(dm.offset0) * s), lw.c32(u32::from(dm.offset1) * s));
                [lw.bin(IrOp::IAdd, a, k0), lw.bin(IrOp::IAdd, a, k1)]
            };
            match body {
                "read2_b32" | "read2st64_b32" => {
                    let addrs = pair(self, body.contains("st64"));
                    let vals: Vec<Value> = addrs.iter().map(|ai| self.op(IrOp::LdsLoad, &[*ai, pred], Ty::U32)).collect();
                    self.write_vrange(inst, &vals)
                }
                "write2_b32" | "write2st64_b32" => {
                    let (d0, d1) = (self.isrc(inst, 1)?, self.isrc(inst, 2)?);
                    let addrs = pair(self, body.contains("st64"));
                    self.void(IrOp::LdsStore, &[addrs[0], d0, pred]);
                    self.void(IrOp::LdsStore, &[addrs[1], d1, pred]);
                    self.lds_pending = true;
                    Ok(())
                }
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

    /// `ds_swizzle_b32` [A: RDNA2 ISA DS_SWIZZLE_B32]: `offset[15] = 1` is quad-permute mode (lane `i` of each quad
    /// reads lane `offset[2i+1:2i]`); `offset[15] = 0` is bit-mask mode inside 32-lane groups (source lane
    /// `((lane & and) | or) ^ xor`, masks at offset bits 4:0, 9:5, 14:10). Quad mode with any of bits 14:8 set is
    /// refused (not a documented quad-permute pattern). The fetch is the same in-half [`IrOp::Bpermute`] as
    /// `ds_bpermute_b32`, on the data with EXEC-inactive lanes zeroed first: a swizzle reading an inactive source lane
    /// returns 0 on RDNA2, never that lane's stale VGPR.
    fn swizzle(&mut self, inst: &Inst, data: Value, offset: u32) -> R {
        let active = self.active();
        let zero = self.c32(0);
        let data = self.op(IrOp::Select, &[active, data, zero], Ty::U32);
        let l = self.lane_id();
        let src = if offset & 0x8000 != 0 {
            if offset & 0x7F00 != 0 {
                return Err(self.err("ds_swizzle_b32"));
            }
            let (k3, nk3, one, sel) = (self.c32(3), self.c32(!3), self.c32(1), self.c32(offset & 0xFF));
            let q = self.bin(IrOp::And, l, k3);
            let sh = self.bin(IrOp::Shl, q, one);
            let s = self.bin(IrOp::LShr, sel, sh);
            let s = self.bin(IrOp::And, s, k3);
            let base = self.bin(IrOp::And, l, nk3);
            self.bin(IrOp::Or, base, s)
        } else {
            let (and, or, xor) = (self.c32(offset & 0x1F), self.c32((offset >> 5) & 0x1F), self.c32((offset >> 10) & 0x1F));
            let s = self.bin(IrOp::And, l, and);
            let s = self.bin(IrOp::Or, s, or);
            self.bin(IrOp::Xor, s, xor)
        };
        let k4 = self.c32(4);
        let addr = self.bin(IrOp::IMul, src, k4);
        let r = self.op(IrOp::Bpermute, &[addr, data], Ty::U32);
        self.write_vdst(inst, r)
    }
}
