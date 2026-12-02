//! Canonical LLVM-style RDNA2 assembly text for decoded instructions (`tools/oracle` diffs it against AMD's disassembly).
//!
//! Operand syntax follows `llvm-mc -mcpu=gfx1030`: `s[4:7]`, `v[0:1]`, `vcc_lo`, `0x1f` literals, `-|v1|` input modifiers,
//! `_e32`/`_e64` suffixes on VOP1/2/C ops. Decoded instructions do not carry the wave width, so rendering that names an
//! implicit `vcc`/`exec` needs it: use [`Inst::display`]; [`fmt::Display`] on [`Inst`] assumes Wave32.
//! The Slice 5 forms follow LLVM 23 (`llvm-objdump --mcpu=gfx1030`): `v_interp_*_e32`, `exp <target>, ...` with a comma
//! after the target, and VOP3P suffixes in the order `op_sel op_sel_hi neg_lo neg_hi clamp` (spec 15 §2).

use crate::inst::{BufOp, ControlFlow, Encoding, FlatOp, ImgOp, Implicit, Inst, Modifiers, Opcode, SoppOp, SopkOp, Vop2Op};
use crate::operand::{
    ExpModifiers, ExpTarget, FlatSegment, InlineFloat, MaskWidth, Omod, Reg, RegRange, SpecialReg, SrcOperand,
    VintrpModifiers, VintrpParam, Vop3pModifiers,
};
use crate::tables::Vop3pOp;
use std::fmt::{self, Write as _};

impl fmt::Display for SpecialReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::VccLo => "vcc_lo",
            Self::VccHi => "vcc_hi",
            Self::Vcc => "vcc",
            Self::M0 => "m0",
            Self::Null => "null",
            Self::ExecLo => "exec_lo",
            Self::ExecHi => "exec_hi",
            Self::Exec => "exec",
            Self::Vccz => "vccz",
            Self::Execz => "execz",
            Self::Scc => "scc",
        })
    }
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sgpr(n) => write!(f, "s{n}"),
            Self::Vgpr(n) => write!(f, "v{n}"),
            Self::Special(s) => s.fmt(f),
        }
    }
}

impl fmt::Display for RegRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.reg, self.dwords) {
            (Reg::Special(s), _) => s.fmt(f),
            (r, 0 | 1) => r.fmt(f),
            (Reg::Sgpr(n), d) => write!(f, "s[{n}:{}]", u16::from(n) + u16::from(d) - 1),
            (Reg::Vgpr(n), d) => write!(f, "v[{n}:{}]", u16::from(n) + u16::from(d) - 1),
        }
    }
}

impl fmt::Display for InlineFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Half => "0.5",
            Self::NegHalf => "-0.5",
            Self::One => "1.0",
            Self::NegOne => "-1.0",
            Self::Two => "2.0",
            Self::NegTwo => "-2.0",
            Self::Four => "4.0",
            Self::NegFour => "-4.0",
            Self::InvTwoPi => "0.15915494",
        })
    }
}

impl fmt::Display for SrcOperand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reg(r) => r.fmt(f),
            Self::InlineInt(n) => write!(f, "{n}"),
            Self::InlineFloat(x) => x.fmt(f),
            Self::Literal32(v) => write!(f, "{v:#x}"),
        }
    }
}

/// Renderer returned by [`Inst::display`].
#[derive(Debug, Clone, Copy)]
pub struct InstDisplay<'a> {
    inst: &'a Inst,
    wave: MaskWidth,
}

impl Inst {
    /// Assembly text with implicit `vcc`/`exec` operands named for `wave`.
    pub fn display(&self, wave: MaskWidth) -> InstDisplay<'_> {
        InstDisplay { inst: self, wave }
    }
}

/// Wave32 rendering; see [`Inst::display`] for Wave64.
impl fmt::Display for Inst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.display(MaskWidth::Wave32).fmt(f)
    }
}

impl fmt::Display for InstDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, ops, mods) = render(self.inst, self.wave);
        f.write_str(&name)?;
        if !ops.is_empty() {
            f.write_str(" ")?;
            f.write_str(&ops.join(", "))?;
        }
        f.write_str(&mods)
    }
}

const DIMS: [&str; 8] = [
    "SQ_RSRC_IMG_1D",
    "SQ_RSRC_IMG_2D",
    "SQ_RSRC_IMG_3D",
    "SQ_RSRC_IMG_CUBE",
    "SQ_RSRC_IMG_1D_ARRAY",
    "SQ_RSRC_IMG_2D_ARRAY",
    "SQ_RSRC_IMG_2D_MSAA",
    "SQ_RSRC_IMG_2D_MSAA_ARRAY",
];

fn mask_reg(wave: MaskWidth, wide: SpecialReg, narrow: SpecialReg) -> String {
    match wave {
        MaskWidth::Wave32 => narrow.to_string(),
        MaskWidth::Wave64 => wide.to_string(),
    }
}

fn hwreg(simm: u16) -> String {
    format!("hwreg({}, {}, {})", simm & 0x3F, (simm >> 6) & 0x1F, ((simm >> 11) & 0x1F) + 1)
}

fn waitcnt(simm: u16) -> String {
    let (exp, lgkm, vm) = (simm & 7, (simm >> 8) & 0x3F, (simm & 0xF) | ((simm >> 10) & 0x30));
    let mut parts = Vec::new();
    if vm != 0x3F {
        parts.push(format!("vmcnt({vm})"));
    }
    if exp != 7 {
        parts.push(format!("expcnt({exp})"));
    }
    if lgkm != 0x3F {
        parts.push(format!("lgkmcnt({lgkm})"));
    }
    if parts.is_empty() { format!("{simm:#x}") } else { parts.join(" ") }
}

/// SDWA selects / DPP controls in LLVM syntax.
fn ext_mods(inst: &Inst, mods: &mut String) {
    const SEL: [&str; 7] = ["BYTE_0", "BYTE_1", "BYTE_2", "BYTE_3", "WORD_0", "WORD_1", "DWORD"];
    const UNUSED: [&str; 3] = ["UNUSED_PAD", "UNUSED_SEXT", "UNUSED_PRESERVE"];
    let sel = |s: u8| SEL.get(usize::from(s)).copied().unwrap_or("?");
    match inst.mods {
        Modifiers::Sdwa(m) => {
            if m.vop.clamp {
                mods.push_str(" clamp");
            }
            match m.vop.omod {
                Omod::None => {}
                Omod::Mul2 => mods.push_str(" mul:2"),
                Omod::Mul4 => mods.push_str(" mul:4"),
                Omod::Div2 => mods.push_str(" div:2"),
            }
            if inst.encoding == Encoding::Sdwa && !matches!(inst.op, Opcode::Vopc(_)) {
                let unused = UNUSED.get(usize::from(m.dst_unused)).copied().unwrap_or("?");
                let _ = write!(mods, " dst_sel:{} dst_unused:{unused}", sel(m.dst_sel));
            }
            let _ = write!(mods, " src0_sel:{}", sel(m.src_sel[0]));
            if inst.src.len() > 1 {
                let _ = write!(mods, " src1_sel:{}", sel(m.src_sel[1]));
            }
        }
        Modifiers::Dpp(m) => {
            let c = m.ctrl;
            let n = c & 0xF;
            let _ = match c {
                0x000..=0x0FF => write!(mods, " quad_perm:[{},{},{},{}]", c & 3, c >> 2 & 3, c >> 4 & 3, c >> 6 & 3),
                0x101..=0x10F => write!(mods, " row_shl:{n}"),
                0x111..=0x11F => write!(mods, " row_shr:{n}"),
                0x121..=0x12F => write!(mods, " row_ror:{n}"),
                0x140 => write!(mods, " row_mirror"),
                0x141 => write!(mods, " row_half_mirror"),
                0x150..=0x15F => write!(mods, " row_share:{n}"),
                _ => write!(mods, " row_xmask:{n}"),
            };
            let _ = write!(mods, " row_mask:{:#x} bank_mask:{:#x}", m.row_mask, m.bank_mask);
            if m.bound_ctrl {
                mods.push_str(" bound_ctrl:1");
            }
            if m.fetch_inactive {
                mods.push_str(" fi:1");
            }
        }
        Modifiers::Dpp8(m) => {
            let sel: Vec<String> = m.lane_sel.iter().map(ToString::to_string).collect();
            let _ = write!(mods, " dpp8:[{}]", sel.join(","));
            if m.fetch_inactive {
                mods.push_str(" fi:1");
            }
        }
        _ => {}
    }
}

/// `name:[b0,b1,..]` over the first `n` bits of `bits`.
fn bit_list(mods: &mut String, name: &str, bits: u8, n: u8) {
    let list: Vec<&str> = (0..n).map(|i| if bits >> i & 1 != 0 { "1" } else { "0" }).collect();
    let _ = write!(mods, " {name}:[{}]", list.join(","));
}

/// VOP3P operands and suffixes. `v_fma_mix*` print `neg` / `neg_hi` as `-` / `|..|` source modifiers; the byte and
/// nibble dot products have no `op_sel_hi` text.
fn vop3p(op: Vop3pOp, m: &Vop3pModifiers, src: &mut [String], mods: &mut String) {
    let n = op.sources();
    if op.is_mix() {
        for (i, s) in src.iter_mut().enumerate() {
            if m.neg_hi >> i & 1 != 0 {
                *s = format!("|{s}|");
            }
            if m.neg_lo >> i & 1 != 0 {
                *s = format!("-{s}");
            }
        }
    }
    if m.op_sel != 0 {
        bit_list(mods, "op_sel", m.op_sel, n);
    }
    if !op.is_dot_byte() && m.op_sel_hi != op.op_sel_hi_default() {
        bit_list(mods, "op_sel_hi", m.op_sel_hi, n);
    }
    if !op.is_mix() {
        if m.neg_lo != 0 {
            bit_list(mods, "neg_lo", m.neg_lo, n);
        }
        if m.neg_hi != 0 {
            bit_list(mods, "neg_hi", m.neg_hi, n);
        }
    }
    if m.clamp {
        mods.push_str(" clamp");
    }
}

/// `attrN.c`.
fn interp_attr(m: &VintrpModifiers) -> String {
    format!("attr{}.{}", m.attr, ["x", "y", "z", "w"][usize::from(m.chan & 3)])
}

fn exp_target(t: ExpTarget) -> String {
    match t {
        ExpTarget::Mrt(n) => format!("mrt{n}"),
        ExpTarget::Mrtz => "mrtz".into(),
        ExpTarget::Null => "null".into(),
        ExpTarget::Pos(n) => format!("pos{n}"),
        ExpTarget::Prim => "prim".into(),
        ExpTarget::Param(n) => format!("param{n}"),
    }
}

/// `exp <target>, s0, s1, s2, s3 [done] [compr] [vm]`: operand `i` is `off` when `en` bit `i` is clear and reads
/// field `i / 2` under `compr`.
fn exp(m: &ExpModifiers, src: &[String], ops: &mut Vec<String>, mods: &mut String) {
    ops.push(exp_target(m.target));
    for i in 0..4 {
        let field = if m.compr { i / 2 } else { i };
        ops.push(match src.get(field) {
            Some(s) if m.en >> i & 1 != 0 => s.clone(),
            _ => "off".into(),
        });
    }
    for (on, s) in [(m.done, " done"), (m.compr, " compr"), (m.vm, " vm")] {
        if on {
            mods.push_str(s);
        }
    }
}

/// `(mnemonic with suffix, operand texts, trailing modifier text)`.
fn render(inst: &Inst, wave: MaskWidth) -> (String, Vec<String>, String) {
    let mut name = inst.op.mnemonic().to_string();
    let mut mods = String::new();
    let dst: Vec<String> = inst.dst.iter().map(ToString::to_string).collect();
    let mut src: Vec<String> = inst.src.iter().map(ToString::to_string).collect();
    let mut ops: Vec<String> = Vec::new();
    match (inst.encoding, &inst.mods) {
        (Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc, _) => {
            ops.extend(dst);
            ops.extend(src);
        }
        (Encoding::Sopk, Modifiers::Simm16(s)) => {
            let imm = match inst.op {
                Opcode::Sopk(SopkOp::SGetregB32 | SopkOp::SSetregB32 | SopkOp::SSetregImm32B32) => hwreg(*s),
                Opcode::Sopk(SopkOp::SCallB64 | SopkOp::SSubvectorLoopBegin | SopkOp::SSubvectorLoopEnd) => {
                    format!("{}", *s as i16)
                }
                _ => format!("{s:#x}"),
            };
            ops.extend(dst);
            if matches!(inst.op, Opcode::Sopk(SopkOp::SSetregB32 | SopkOp::SSetregImm32B32)) {
                ops.push(imm);
                ops.extend(src);
            } else {
                ops.extend(src);
                ops.push(imm);
            }
        }
        (Encoding::Sopp, Modifiers::Simm16(s)) => {
            if let Opcode::Sopp(op) = inst.op {
                if op.sig().imm || (op == SoppOp::SEndpgm && *s != 0) {
                    ops.push(match op {
                        SoppOp::SWaitcnt => waitcnt(*s),
                        SoppOp::SWaitcntDepctr | SoppOp::SSendmsg | SoppOp::SSendmsghalt | SoppOp::SClause => {
                            format!("{s:#x}")
                        }
                        _ if matches!(inst.flow, ControlFlow::Jump { .. } | ControlFlow::CondJump { .. }) => {
                            format!("{}", *s as i16)
                        }
                        _ => format!("{s}"),
                    });
                }
            }
        }
        (Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc, _) => {
            name.push_str("_e32");
            let vcc = mask_reg(wave, SpecialReg::Vcc, SpecialReg::VccLo);
            let mut dst = dst.into_iter();
            if let Some(d) = dst.next() {
                ops.push(d);
            }
            if inst.implicit.contains(Implicit::WRITE_VCC) {
                ops.push(vcc.clone());
            }
            ops.extend(dst);
            if matches!(inst.op, Opcode::Vop2(Vop2Op::VFmamkF32 | Vop2Op::VFmamkF16)) {
                // `src` is in field order [src0, vsrc1, K]; assembly writes K before vsrc1.
                src.swap(1, 2);
            }
            ops.extend(src);
            if inst.implicit.contains(Implicit::READ_VCC) {
                ops.push(vcc);
            }
        }
        (Encoding::Sdwa | Encoding::Dpp16 | Encoding::Dpp8, Modifiers::Sdwa(_) | Modifiers::Dpp(_) | Modifiers::Dpp8(_)) => {
            let vop = match inst.mods {
                Modifiers::Sdwa(m) => m.vop,
                Modifiers::Dpp(m) => m.vop,
                _ => Default::default(),
            };
            name.push_str(if inst.encoding == Encoding::Sdwa { "_sdwa" } else { "_dpp" });
            for (i, s) in src.iter_mut().enumerate() {
                if vop.abs >> i & 1 != 0 {
                    *s = format!("|{s}|");
                }
                if vop.neg >> i & 1 != 0 {
                    *s = format!("-{s}");
                }
            }
            let vcc = mask_reg(wave, SpecialReg::Vcc, SpecialReg::VccLo);
            let mut dst = dst.into_iter();
            if let Some(d) = dst.next() {
                ops.push(d);
            }
            if inst.implicit.contains(Implicit::WRITE_VCC) {
                ops.push(vcc.clone());
            }
            ops.extend(dst);
            ops.extend(src);
            if inst.implicit.contains(Implicit::READ_VCC) {
                ops.push(vcc);
            }
            ext_mods(inst, &mut mods);
        }
        (Encoding::Vop3, Modifiers::Vop(m)) => {
            if !matches!(inst.op, Opcode::Vop3(_)) {
                name.push_str("_e64");
            }
            for (i, s) in src.iter_mut().enumerate() {
                if m.abs >> i & 1 != 0 {
                    *s = format!("|{s}|");
                }
                if m.neg >> i & 1 != 0 {
                    *s = format!("-{s}");
                }
            }
            ops.extend(dst);
            ops.extend(src);
            if m.op_sel != 0 {
                let b = |i: u8| m.op_sel >> i & 1;
                let _ = write!(mods, " op_sel:[{},{},{},{}]", b(0), b(1), b(2), b(3));
            }
            if m.clamp {
                mods.push_str(" clamp");
            }
            match m.omod {
                Omod::None => {}
                Omod::Mul2 => mods.push_str(" mul:2"),
                Omod::Mul4 => mods.push_str(" mul:4"),
                Omod::Div2 => mods.push_str(" div:2"),
            }
        }
        (Encoding::Vop3p, Modifiers::Vop3p(m)) => {
            if let Opcode::Vop3p(op) = inst.op {
                vop3p(op, m, &mut src, &mut mods);
            }
            ops.extend(dst);
            ops.extend(src);
        }
        (Encoding::Vintrp, Modifiers::Vintrp(m)) => {
            name.push_str("_e32");
            ops.extend(dst);
            match m.param {
                Some(VintrpParam::P10) => ops.push("p10".into()),
                Some(VintrpParam::P20) => ops.push("p20".into()),
                Some(VintrpParam::P0) => ops.push("p0".into()),
                None => ops.extend(src),
            }
            ops.push(interp_attr(m));
        }
        (Encoding::Exp, Modifiers::Exp(m)) => exp(m, &src, &mut ops, &mut mods),
        (Encoding::Smem, Modifiers::Smem(m)) => {
            ops.extend(dst);
            let mut it = src.into_iter();
            if let Some(base) = it.next() {
                ops.push(base);
                match it.next() {
                    Some(off) => {
                        ops.push(off);
                        if m.offset.imm != 0 {
                            let _ = write!(mods, " offset:{:#x}", m.offset.imm);
                        }
                    }
                    None => ops.push(format!("{:#x}", m.offset.imm)),
                }
            }
            for (on, s) in [(m.glc, " glc"), (m.dlc, " dlc")] {
                if on {
                    mods.push_str(s);
                }
            }
        }
        (Encoding::Ds, Modifiers::Ds(m)) => {
            ops.extend(dst);
            ops.extend(src);
            let m2 = ["read2", "write2", "wrxchg2"].iter().any(|k| name.contains(k));
            if m2 {
                if m.offset0 != 0 {
                    let _ = write!(mods, " offset0:{}", m.offset0);
                }
                if m.offset1 != 0 {
                    let _ = write!(mods, " offset1:{}", m.offset1);
                }
            } else if m.offset0 != 0 || m.offset1 != 0 {
                let _ = write!(mods, " offset:{}", u16::from(m.offset0) | (u16::from(m.offset1) << 8));
            }
            if m.gds {
                mods.push_str(" gds");
            }
        }
        (Encoding::Flat, Modifiers::Flat(m)) => {
            let Opcode::Flat(op) = inst.op else { return (name, ops, mods) };
            ops.extend(dst);
            let is_vgpr = |s: &SrcOperand| matches!(s, SrcOperand::Reg(RegRange { reg: Reg::Vgpr(_), .. }));
            let mut it = src.into_iter().zip(inst.src.iter()).peekable();
            let vaddr = it.next_if(|(_, s)| is_vgpr(s)).map(|(t, _)| t);
            let saddr = it.next_if(|(_, s)| !is_vgpr(s)).map(|(t, _)| t);
            let data = it.next().map(|(t, _)| t);
            let has_addr = flat_has_addr(op);
            if has_addr || m.seg == FlatSegment::Scratch {
                ops.push(vaddr.unwrap_or_else(|| "off".into()));
            }
            ops.extend(data);
            match (saddr, m.seg) {
                (Some(s), _) => ops.push(s),
                (None, FlatSegment::Flat) => {}
                (None, _) => ops.push("off".into()),
            }
            if m.offset != 0 {
                let _ = write!(mods, " offset:{}", m.offset);
            }
            for (on, s) in [(m.glc, " glc"), (m.slc, " slc"), (m.dlc, " dlc")] {
                if on {
                    mods.push_str(s);
                }
            }
        }
        (Encoding::Mubuf | Encoding::Mtbuf, Modifiers::Buffer(m)) => {
            let Opcode::Buf(op) = inst.op else { return (name, ops, mods) };
            let store_like = buf_data_in_src(op);
            let has_vaddr = m.offen || m.idxen;
            let n = src.len();
            let data = if store_like { src.pop() } else { dst.into_iter().next() };
            ops.extend(data);
            if n > 0 {
                ops.push(if has_vaddr { src.remove(0) } else { "off".into() });
                ops.extend(src);
            }
            if let Some(fmt_) = m.format {
                let _ = write!(mods, " format:{fmt_}");
            }
            for (on, s) in [(m.offen, " offen"), (m.idxen, " idxen")] {
                if on {
                    mods.push_str(s);
                }
            }
            if m.offset != 0 {
                let _ = write!(mods, " offset:{}", m.offset);
            }
            for (on, s) in [(m.glc, " glc"), (m.slc, " slc"), (m.dlc, " dlc"), (m.lds, " lds"), (m.tfe, " tfe")] {
                if on {
                    mods.push_str(s);
                }
            }
        }
        (Encoding::Mimg, Modifiers::Image(m)) => {
            let Opcode::Img(op) = inst.op else { return (name, ops, mods) };
            let sh = op.shape();
            let data_in_src = matches!(sh.kind, crate::shape::IMG_STORE | crate::shape::IMG_ATOMIC);
            let data = if data_in_src { src.pop() } else { dst.into_iter().next() };
            ops.extend(data);
            let tail = 1 + usize::from(sh.sampler);
            let split = src.len().saturating_sub(tail);
            let rest = src.split_off(split);
            if m.nsa_dwords > 0 {
                ops.push(format!("[{}]", src.join(", ")));
            } else {
                ops.extend(src);
            }
            ops.extend(rest);
            // The BVH ops' fixed dmask / dim / unorm / r128 are not part of their text.
            let bvh = matches!(op, ImgOp::ImageBvhIntersectRay | ImgOp::ImageBvh64IntersectRay);
            if !bvh {
                let _ = write!(mods, " dmask:{:#x} dim:{}", m.dmask, DIMS[usize::from(m.dim & 7)]);
            }
            for (on, s) in [
                (m.unorm && !bvh, " unorm"),
                (m.glc, " glc"),
                (m.slc, " slc"),
                (m.dlc, " dlc"),
                (m.r128 && !bvh, " r128"),
                (m.a16, " a16"),
                (m.d16, " d16"),
                (m.tfe, " tfe"),
                (m.lwe, " lwe"),
            ] {
                if on {
                    mods.push_str(s);
                }
            }
        }
        _ => {
            ops.extend(dst);
            ops.extend(src);
        }
    }
    (name, ops, mods)
}

fn flat_has_addr(op: FlatOp) -> bool {
    op.shape().addr
}

/// True when the buffer op's `vdata` is a source (store/atomic) and so is the last entry of `src`.
fn buf_data_in_src(op: BufOp) -> bool {
    matches!(op.shape().kind, crate::shape::BUF_STORE | crate::shape::BUF_ATOMIC)
}
