//! Minimal gfx1030 encoder for the Slice 5 fixtures. Words are hand-encoded from the RDNA2 ISA guide's microcode
//! formats and the field tables of spec 15 §2 [A]; opcodes come from `biscuit-isa`'s tables.

use biscuit_isa::{
    DsOp, FlatOp, ImgOp, SmemOp, Sop1Op, Sop2Op, SopcOp, SoppOp, VintrpOp, Vop1Op, Vop2Op, Vop3Op, Vop3pOp, VopcOp,
};

/// `vcc_lo` / `vcc` operand code.
pub const VCC: u32 = 106;
/// `exec_lo` / `exec` operand code.
pub const EXEC: u32 = 126;
/// Inline float 1.0.
pub const ONE: u32 = 242;
/// Inline float 0.5.
pub const HALF: u32 = 240;
/// A 32-bit literal follows.
pub const LIT: u32 = 255;

/// Inline integer `i` (0..=64).
pub const fn ic(i: u32) -> u32 {
    128 + i
}

/// VGPR `n` as a 9-bit source code.
pub const fn v(n: u32) -> u32 {
    256 + n
}

/// DPP16 `quad_perm` control word.
pub const fn quad(p: [u32; 4]) -> u32 {
    p[0] | p[1] << 2 | p[2] << 4 | p[3] << 6
}

/// VOP3P modifiers.
#[derive(Default, Clone, Copy)]
pub struct Pk {
    pub op_sel: u32,
    pub op_sel_hi: u32,
    pub neg_lo: u32,
    pub neg_hi: u32,
    pub clamp: bool,
}

/// MIMG fields beyond the operands.
#[derive(Clone, Copy)]
pub struct Img {
    pub dmask: u32,
    pub dim: u32,
    pub a16: bool,
    pub sampler: bool,
    /// 128-bit T# (bvh).
    pub r128: bool,
    pub unorm: bool,
}

impl Default for Img {
    fn default() -> Self {
        Self { dmask: 0xF, dim: 1, a16: false, sampler: false, r128: false, unorm: false }
    }
}

/// Encoder; branch labels are resolved by [`Asm::done`], which appends `s_endpgm`.
#[derive(Default)]
pub struct Asm {
    w: Vec<u32>,
    labels: Vec<(&'static str, usize)>,
    fix: Vec<(usize, &'static str)>,
}

impl Asm {
    pub fn sop1(&mut self, op: Sop1Op, d: u32, s0: u32) -> &mut Self {
        self.w.push(0xBE80_0000 | d << 16 | u32::from(op.raw()) << 8 | s0);
        self
    }
    pub fn sop2(&mut self, op: Sop2Op, d: u32, s0: u32, s1: u32) -> &mut Self {
        self.w.push(0x8000_0000 | u32::from(op.raw()) << 23 | d << 16 | s1 << 8 | s0);
        self
    }
    pub fn sopc(&mut self, op: SopcOp, s0: u32, s1: u32) -> &mut Self {
        self.w.push(0xBF00_0000 | u32::from(op.raw()) << 16 | s1 << 8 | s0);
        self
    }
    pub fn sopp(&mut self, op: SoppOp) -> &mut Self {
        self.w.push(0xBF80_0000 | u32::from(op.raw()) << 16);
        self
    }
    pub fn br(&mut self, op: SoppOp, to: &'static str) -> &mut Self {
        self.fix.push((self.w.len(), to));
        self.sopp(op)
    }
    pub fn label(&mut self, name: &'static str) -> &mut Self {
        self.labels.push((name, self.w.len()));
        self
    }
    pub fn lit(&mut self, x: u32) -> &mut Self {
        self.w.push(x);
        self
    }
    pub fn vop1(&mut self, op: Vop1Op, d: u32, s0: u32) -> &mut Self {
        self.w.push(0x7E00_0000 | d << 17 | u32::from(op.raw()) << 9 | s0);
        self
    }
    /// `D = op(S0, S1)` with `s0` a 9-bit code and `vs1` a VGPR number.
    pub fn vop2(&mut self, op: Vop2Op, d: u32, s0: u32, vs1: u32) -> &mut Self {
        self.w.push(u32::from(op.raw()) << 25 | d << 17 | vs1 << 9 | s0);
        self
    }
    pub fn vopc(&mut self, op: VopcOp, s0: u32, vs1: u32) -> &mut Self {
        self.w.push(0x7C00_0000 | u32::from(op.raw()) << 17 | vs1 << 9 | s0);
        self
    }
    /// VOP3A with a raw 10-bit opcode (VOPC `raw`, VOP2 `0x100 + raw`, VOP1 `0x180 + raw`, VOP3-only `raw`),
    /// `op_sel` (4 bits) and `clamp`.
    pub fn vop3(&mut self, opcode: u32, d: u32, s: [u32; 3], op_sel: u32, clamp: bool) -> &mut Self {
        self.w.extend([
            0xD400_0000 | opcode << 16 | u32::from(clamp) << 15 | op_sel << 11 | d,
            s[2] << 18 | s[1] << 9 | s[0],
        ]);
        self
    }
    pub fn vop3_only(&mut self, op: Vop3Op, d: u32, s: [u32; 3], op_sel: u32) -> &mut Self {
        self.vop3(u32::from(op.raw()), d, s, op_sel, false)
    }
    pub fn vop3p(&mut self, op: Vop3pOp, d: u32, s: [u32; 3], m: Pk) -> &mut Self {
        self.w.extend([
            0xCC00_0000
                | u32::from(op.raw()) << 16
                | u32::from(m.clamp) << 15
                | (m.op_sel_hi >> 2 & 1) << 14
                | m.op_sel << 11
                | m.neg_hi << 8
                | d,
            m.neg_lo << 29 | (m.op_sel_hi & 3) << 27 | s[2] << 18 | s[1] << 9 | s[0],
        ]);
        self
    }
    /// Second dword of a DPP16 form: whole rows and banks, `ctrl` on `vsrc0`.
    fn dpp16(&mut self, ctrl: u32, vsrc0: u32) -> &mut Self {
        self.w.push(0xFF00_0000 | ctrl << 8 | vsrc0);
        self
    }
    /// `v_<op>_dpp d, vsrc0 <ctrl>` (VOP1).
    pub fn vop1_dpp(&mut self, op: Vop1Op, d: u32, vsrc0: u32, ctrl: u32) -> &mut Self {
        self.vop1(op, d, 250).dpp16(ctrl, vsrc0)
    }
    /// `v_<op>_dpp d, vsrc0, vs1 <ctrl>` (VOP2; the fetch is on `vsrc0`).
    pub fn vop2_dpp(&mut self, op: Vop2Op, d: u32, vsrc0: u32, vs1: u32, ctrl: u32) -> &mut Self {
        self.vop2(op, d, 250, vs1).dpp16(ctrl, vsrc0)
    }
    /// `v_<op>_dpp d, vsrc0 dpp8:[sel] fi:<fi>` (VOP1).
    pub fn vop1_dpp8(&mut self, op: Vop1Op, d: u32, vsrc0: u32, sel: [u32; 8], fi: bool) -> &mut Self {
        self.vop1(op, d, if fi { 234 } else { 233 });
        let packed = sel.iter().enumerate().fold(0, |acc, (i, s)| acc | s << (8 + 3 * i));
        self.w.push(packed | vsrc0);
        self
    }
    /// `v_interp_p1/p2_f32 d, v<src>, attr<attr>.<chan>` (`src` is the parameter code for `mov`: 2 = `p0`).
    pub fn vintrp(&mut self, op: VintrpOp, d: u32, src: u32, attr: u32, chan: u32) -> &mut Self {
        self.w.push(0xC800_0000 | d << 18 | u32::from(op.raw()) << 16 | attr << 10 | chan << 8 | src);
        self
    }
    /// `exp <target> v.. [done] [compr] [vm]`; `flags` = bit 0 `done`, bit 1 `compr`, bit 2 `vm`.
    pub fn exp(&mut self, target: u32, en: u32, s: [u32; 4], flags: u32) -> &mut Self {
        let (done, compr, vm) = (flags & 1, flags >> 1 & 1, flags >> 2 & 1);
        self.w.extend([
            0xF800_0000 | vm << 12 | done << 11 | compr << 10 | target << 4 | en,
            s[3] << 24 | s[2] << 16 | s[1] << 8 | s[0],
        ]);
        self
    }
    /// MIMG, non-NSA: address VGPRs from `vaddr`, T# at SGPR quad `srsrc` (`s[4 * srsrc ..]`), S# at `s[16:19]`.
    pub fn mimg(&mut self, op: ImgOp, vdata: u32, vaddr: u32, srsrc: u32, m: Img) -> &mut Self {
        let raw = u32::from(op.raw());
        let ssamp = if m.sampler { 4 } else { 0 };
        self.w.extend([
            0xF000_0000
                | (raw & 0x7F) << 18
                | u32::from(m.r128) << 15
                | u32::from(m.unorm) << 12
                | m.dmask << 8
                | m.dim << 3
                | raw >> 7,
            u32::from(m.a16) << 30 | ssamp << 21 | srsrc << 16 | vdata << 8 | vaddr,
        ]);
        self
    }
    /// SMEM `s_load_dword* s<sdata>, s[sbase:sbase+1], <offset> [+ s<soffset>]`.
    pub fn smem(&mut self, op: SmemOp, sdata: u32, sbase: u32, offset: u32, soffset: Option<u32>) -> &mut Self {
        self.w.extend([
            0xF400_0000 | u32::from(op.raw()) << 18 | sdata << 6 | (sbase / 2),
            soffset.unwrap_or(125) << 25 | (offset & 0x1F_FFFF),
        ]);
        self
    }
    pub fn ds(&mut self, op: DsOp, vdst: u32, addr: u32, data: [u32; 2], offset: [u32; 2]) -> &mut Self {
        self.w.extend([
            0xD800_0000 | u32::from(op.raw()) << 18 | offset[1] << 8 | offset[0],
            vdst << 24 | data[1] << 16 | data[0] << 8 | addr,
        ]);
        self
    }
    /// GLOBAL with a 32-bit VGPR offset on an SGPR-pair base.
    pub fn global(&mut self, op: FlatOp, vdst: u32, addr: u32, data: u32, saddr: u32) -> &mut Self {
        self.w.extend([
            0xDC00_0000 | (u32::from(op.raw()) & 0x7F) << 18 | 2 << 14,
            vdst << 24 | saddr << 16 | data << 8 | addr,
        ]);
        self
    }
    /// `v9 = 0; v1 = in[v9]` from the pointer in `s[0:1]`.
    pub fn load_input(&mut self) -> &mut Self {
        self.vop1(Vop1Op::VMovB32, 9, ic(0)).global(FlatOp::GlobalLoadDword, 1, 9, 0, 0).sopp(SoppOp::SWaitcnt)
    }
    /// `out[v9] = v{n}` through the pointer in `s[2:3]`.
    pub fn store(&mut self, n: u32) -> &mut Self {
        self.global(FlatOp::GlobalStoreDword, 0, 9, n, 2)
    }
    pub fn done(&mut self) -> Result<Vec<u32>, String> {
        self.sopp(SoppOp::SEndpgm);
        let mut w = std::mem::take(&mut self.w);
        for (at, to) in &self.fix {
            let t = self.labels.iter().find(|l| l.0 == *to).map(|l| l.1).ok_or(format!("label {to}"))?;
            w[*at] |= u32::from((t as i32 - *at as i32 - 1) as i16 as u16);
        }
        Ok(w)
    }
}
