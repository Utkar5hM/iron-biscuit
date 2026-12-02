//! Graphics-stage lowering (spec 15 §3): `exp`, VINTRP, `s_wqm`, and the quad-permute DPP16 / DPP8 fetches a pixel
//! shader builds derivatives from.
//!
//! Everything here stays symbolic in the IR: an export is one predicated [`IrOp::Export`], a `p1` / `p2` pair two
//! marker ops, a quad fetch an [`IrOp::QuadFetch`]. [`crate::gfx`] pairs, validates and rewrites them on SSA; whatever
//! it cannot prove exact is refused there, never approximated.

use super::{Lowerer, R};
use crate::config::{ImageSampledType, LiftError, PosSlot, Stage};
use crate::ir::{AttrMode, ExportOp, IrOp, Ty, Value};
use biscuit_isa::{
    Dpp8Modifiers, ExpTarget, Inst, Modifiers, Opcode, Reg, RegRange, SrcOperand, VintrpOp, VintrpParam,
};

impl Lowerer<'_> {
    fn gfx_err(&self, op: &'static str) -> LiftError {
        LiftError::UnsupportedGraphicsWaveOp { offset: self.offset, op }
    }

    pub(super) fn missing(&self, cap: &'static str) -> LiftError {
        LiftError::MissingCap { offset: self.offset, cap }
    }

    fn vgpr_of(&self, s: Option<&SrcOperand>, op: &'static str) -> Result<u8, LiftError> {
        match s {
            Some(SrcOperand::Reg(RegRange { reg: Reg::Vgpr(n), .. })) => Ok(*n),
            _ => Err(self.err(op)),
        }
    }

    /// `exp`: validates the target against the stage and the declared [`crate::config::StageIo`], then emits one
    /// predicated [`IrOp::Export`]. Disabled components are passed as 0 and their VGPRs are not read.
    pub fn export(&mut self, inst: &Inst) -> R {
        let Modifiers::Exp(e) = inst.mods else {
            return Err(self.err("exp"));
        };
        let stage = self.cfg.stage;
        let pixel = stage == Stage::Fragment;
        let in_stage = match e.target {
            ExpTarget::Pos(_) | ExpTarget::Param(_) | ExpTarget::Prim => matches!(stage, Stage::Vertex | Stage::TessEval),
            ExpTarget::Mrt(_) | ExpTarget::Mrtz | ExpTarget::Null => pixel,
        };
        if !in_stage {
            return Err(self.err("exp target outside its stage"));
        }
        if e.vm && !pixel {
            return Err(self.err("exp vm outside the pixel stage"));
        }
        if e.compr && !matches!(e.target, ExpTarget::Mrt(_) | ExpTarget::Null | ExpTarget::Prim) {
            return Err(self.err("exp compr on a position, parameter or depth target"));
        }
        let io = &self.cfg.io;
        match e.target {
            ExpTarget::Pos(k) => match io.pos.get(usize::from(k)).copied().unwrap_or_default() {
                PosSlot::Unused => return Err(self.err("exp to an undeclared position slot")),
                PosSlot::Position => {}
                PosSlot::PointSize if e.en & !1 != 0 => return Err(self.err("exp point-size slot component")),
                PosSlot::PointSize => {}
                PosSlot::ClipCull { first } => {
                    if first != 0 && first != 4 {
                        return Err(self.err("exp clip/cull slot"));
                    }
                    let used = (io.clip_mask | io.cull_mask) >> first & e.en & 0xF;
                    if used != 0 && !self.cfg.target.clip_cull_distance {
                        return Err(self.missing("shaderClipDistance"));
                    }
                }
            },
            ExpTarget::Mrt(n) => match io.mrt.get(usize::from(n)).copied().flatten() {
                None => return Err(self.err("exp to an undeclared colour target")),
                Some(ImageSampledType::Float) if e.compr && !self.cfg.target.float16 => {
                    return Err(self.missing("shaderFloat16"));
                }
                Some(_) => {}
            },
            ExpTarget::Mrtz => {
                if e.en & 8 != 0 {
                    return Err(self.err("exp mrtz component 3"));
                }
                if e.en & 2 != 0 && !self.cfg.target.stencil_export {
                    return Err(self.missing("VK_EXT_shader_stencil_export"));
                }
            }
            ExpTarget::Param(_) | ExpTarget::Prim | ExpTarget::Null => {}
        }
        let mut args = Vec::with_capacity(5);
        for i in 0..4u8 {
            // Under `compr` component `c` reads field `c / 2`, so fields 0 and 1 carry everything.
            let used = if e.compr { i < 2 && e.en >> (2 * i) & 3 != 0 } else { e.en >> i & 1 == 1 };
            let v = if used {
                let n = self.vgpr_of(inst.src.get(usize::from(i)), "exp")?;
                self.vread(n)
            } else {
                self.c32(0)
            };
            args.push(v);
        }
        args.push(self.active());
        self.void(IrOp::Export(ExportOp { target: e.target, en: e.en, compr: e.compr, done: e.done, vm: e.vm }), &args);
        Ok(())
    }

    /// VINTRP (pixel stage only): `p1` and `p2` become marker ops paired on SSA; `mov p0` reads the flat input;
    /// `mov p10 / p20` need per-vertex inputs and are refused.
    pub fn vintrp(&mut self, inst: &Inst) -> R {
        let m = inst.op.mnemonic();
        let (Opcode::Vintrp(op), Modifiers::Vintrp(md)) = (inst.op, inst.mods) else {
            return Err(self.err(m));
        };
        if self.cfg.stage != Stage::Fragment {
            return Err(self.err(m));
        }
        let Some(RegRange { reg: Reg::Vgpr(d), .. }) = inst.dst.first().copied() else {
            return Err(self.err(m));
        };
        let (attr, chan) = (md.attr, md.chan);
        let r = match op {
            VintrpOp::VInterpP1F32 => {
                let n = self.vgpr_of(inst.src.first(), m)?;
                let i = self.vread(n);
                self.op(IrOp::InterpP1 { attr, chan }, &[i], Ty::U32)
            }
            VintrpOp::VInterpP2F32 => {
                let n = self.vgpr_of(inst.src.first(), m)?;
                let (p1, j, act) = (self.vread(d), self.vread(n), self.active());
                self.op(IrOp::InterpP2 { attr, chan }, &[p1, j, act], Ty::U32)
            }
            VintrpOp::VInterpMovF32 => match md.param {
                Some(VintrpParam::P0) => self.op(IrOp::Attr { attr, chan, mode: AttrMode::Flat }, &[], Ty::U32),
                _ => return Err(self.err("v_interp_mov_f32 p10/p20")),
            },
        };
        self.write_v(d, r);
        Ok(())
    }

    /// `s_wqm_b32/b64 d, m` (pixel stage): `d` = [`IrOp::Wqm`] of `m`, SCC = `d != 0`. Whether the mask qualifies
    /// (the launch mask narrowed by kills only) is decided on SSA by [`crate::scalarize`].
    pub(super) fn wqm(&mut self, inst: &Inst, m: &'static str) -> R {
        if self.cfg.stage != Stage::Fragment {
            return Err(if self.cfg.stage.is_graphics() { self.gfx_err(m) } else { self.err(m) });
        }
        let b64 = m.ends_with("_b64");
        if b64 != self.wide() {
            return Err(LiftError::MixedWaveWidth { offset: self.offset });
        }
        let d = *inst.dst.first().ok_or(self.err(m))?;
        let s0 = inst.src.first().ok_or(self.err(m))?;
        let src = if b64 { self.read64(s0)? } else { self.read32(s0)? };
        let mask = self.as_mask(src);
        let ty = self.mask;
        let w = self.op(IrOp::Wqm, &[mask], ty);
        let wi = self.mask_int(w);
        let nz = self.nonzero(wi);
        self.set_scc(nz);
        if b64 { self.write_s64(&d, wi) } else { self.write_s32(&d, wi) }
    }

    /// Quad permutation of a DPP16 `quad_perm` control word.
    fn ctrl_perm(ctrl: u16) -> [u8; 4] {
        [0, 2, 4, 6].map(|s| (ctrl >> s & 3) as u8)
    }

    /// Quad permutation equal to a DPP8 lane select (both quads of the 8-lane group use the same pattern).
    fn dpp8_perm(d: Dpp8Modifiers) -> Option<[u8; 4]> {
        let s = d.lane_sel;
        let quads = (0..4).all(|i| s[i] < 4 && s[i + 4] == s[i] + 4);
        quads.then(|| [s[0], s[1], s[2], s[3]])
    }

    /// DPP16 in a graphics stage: only a pixel shader's whole-row `quad_perm` is lifted (the fetch a derivative is
    /// built from); the source lane is one of the quad's four invocations, which all run.
    pub(super) fn gfx_dpp16(&self, ctrl: u16, row_mask: u8, bank_mask: u8) -> R {
        let rows = if self.wide() { 0xF } else { 0x3 };
        let whole = row_mask & rows == rows && bank_mask == 0xF;
        if self.cfg.stage != Stage::Fragment || ctrl > 0xFF || !whole {
            return Err(self.gfx_err("dpp"));
        }
        Ok(())
    }

    /// DPP8: a quad permutation in a pixel shader; in a workgroup stage a plain in-group fetch, lifted only with
    /// `fi` set (the source lane is then read whether or not EXEC enables it, so no validity rule is needed).
    pub(super) fn dpp8_begin(&self, d: Dpp8Modifiers) -> R {
        if self.cfg.stage.is_graphics() {
            return match (self.cfg.stage == Stage::Fragment, Self::dpp8_perm(d)) {
                (true, Some(_)) => Ok(()),
                _ => Err(self.gfx_err("dpp8")),
            };
        }
        if d.fetch_inactive { Ok(()) } else { Err(self.err("dpp8 without fi")) }
    }

    /// The value of this lane's quad neighbour `perm[lane & 3]`.
    pub(super) fn quad_fetch(&mut self, v: Value, ctrl: u16) -> Value {
        let act = self.active();
        self.op(IrOp::QuadFetch(Self::ctrl_perm(ctrl)), &[v, act], Ty::U32)
    }

    /// DPP8 source fetch of `v` (see [`Self::dpp8_begin`]).
    pub(super) fn dpp8_src(&mut self, d: Dpp8Modifiers, v: Value) -> Value {
        if self.cfg.stage.is_graphics() {
            let perm = Self::dpp8_perm(d).unwrap_or([0, 1, 2, 3]);
            let act = self.active();
            return self.op(IrOp::QuadFetch(perm), &[v, act], Ty::U32);
        }
        // Source lane `(lane & !7) | lane_sel[lane & 7]`, the selects packed three bits each.
        let packed = d.lane_sel.iter().rev().fold(0u32, |acc, s| acc << 3 | u32::from(*s & 7));
        let l = self.lane_id();
        let (k7, nk7, k3, sel) = (self.c32(7), self.c32(!7), self.c32(3), self.c32(packed));
        let i = self.bin(IrOp::And, l, k7);
        let sh = self.bin(IrOp::IMul, i, k3);
        let s = self.bin(IrOp::LShr, sel, sh);
        let s = self.bin(IrOp::And, s, k7);
        let base = self.bin(IrOp::And, l, nk7);
        let src = self.bin(IrOp::Or, base, s);
        let k4 = self.c32(4);
        let addr = self.bin(IrOp::IMul, src, k4);
        self.op(IrOp::Bpermute, &[addr, v], Ty::U32)
    }
}
