//! Hand-encoded RDNA2 (gfx1030) machine-code kernels for `oracle diff`: Wave64 edge cases the AMD compiler rarely
//! emits, lifted for the iGPU (`Native64`) and the RTX (`Paired64`) and checked against closed-form goldens derived
//! from the RDNA2 ISA guide [A]. Opcode numbers come from `biscuit-isa`'s tables (AMD ISA XML [A]); field layouts are
//! the guide's §13 microcode formats. There is no native run: Vulkan cannot load raw ISA.
//!
//! ABI (all kernels): push dwords `0..8` in `s0..s7` (`s[0:1]` input address, `s[2:3]` output address), workgroup id x
//! in `s8`, local id x in `v0`, 64 lanes per workgroup.

use crate::corpus::{IN_WORDS, push_block};
use crate::diff::Case;
use biscuit_isa::{
    DsOp, FlatOp, MaskWidth, Sop1Op, Sop2Op, SopcOp, SoppOp, Vop1Op, Vop2Op, Vop3Op, VopcOp,
};
use biscuit_lift::{EntryAbi, FloatMode, HostFloatCaps, LiftConfig, PushLayout, SgprSource, Stage, UserSgprBinding, WaveStrategy};

const VCC: u32 = 106;
const EXEC: u32 = 126;
const LIT: u32 = 255;
const ONE_F: u32 = 242;
const HALF_F: u32 = 240;

const fn ic(i: u32) -> u32 {
    128 + i
}

const fn v(n: u32) -> u32 {
    256 + n
}

/// Minimal encoder: one call per instruction, labels resolved by [`Asm::finish`].
#[derive(Default)]
struct Asm {
    w: Vec<u32>,
    labels: Vec<(&'static str, usize)>,
    fixups: Vec<(usize, &'static str)>,
}

impl Asm {
    fn sop1(&mut self, op: Sop1Op, d: u32, s0: u32) {
        self.w.push(0xBE80_0000 | d << 16 | u32::from(op.raw()) << 8 | s0);
    }
    fn sop2(&mut self, op: Sop2Op, d: u32, s0: u32, s1: u32) {
        self.w.push(0x8000_0000 | u32::from(op.raw()) << 23 | d << 16 | s1 << 8 | s0);
    }
    fn sopc(&mut self, op: SopcOp, s0: u32, s1: u32) {
        self.w.push(0xBF00_0000 | u32::from(op.raw()) << 16 | s1 << 8 | s0);
    }
    fn sopp(&mut self, op: SoppOp, simm: u16) {
        self.w.push(0xBF80_0000 | u32::from(op.raw()) << 16 | u32::from(simm));
    }
    fn br(&mut self, op: SoppOp, to: &'static str) {
        self.fixups.push((self.w.len(), to));
        self.sopp(op, 0);
    }
    fn label(&mut self, name: &'static str) {
        self.labels.push((name, self.w.len()));
    }
    fn lit(&mut self, x: u32) {
        self.w.push(x);
    }
    fn vop1(&mut self, op: Vop1Op, d: u32, s0: u32) {
        self.w.push(0x7E00_0000 | d << 17 | u32::from(op.raw()) << 9 | s0);
    }
    fn vop2(&mut self, op: Vop2Op, d: u32, s0: u32, vs1: u32) {
        self.w.push(u32::from(op.raw()) << 25 | d << 17 | vs1 << 9 | s0);
    }
    fn vopc(&mut self, op: VopcOp, s0: u32, vs1: u32) {
        self.w.push(0x7C00_0000 | u32::from(op.raw()) << 17 | vs1 << 9 | s0);
    }
    fn vop3(&mut self, op: Vop3Op, d: u32, s0: u32, s1: u32) {
        self.w.extend([0xD400_0000 | u32::from(op.raw()) << 16 | d, s1 << 9 | s0]);
    }
    fn ds(&mut self, op: DsOp, vdst: u32, addr: u32, data0: u32) {
        self.w.extend([0xD800_0000 | u32::from(op.raw()) << 18, vdst << 24 | data0 << 8 | addr]);
    }
    fn global(&mut self, op: FlatOp, vdst: u32, addr: u32, data: u32, saddr: u32, offset: u32) {
        self.w.extend([0xDC00_0000 | (u32::from(op.raw()) & 0x7F) << 18 | 2 << 14 | offset, vdst << 24 | saddr << 16 | data << 8 | addr]);
    }
    fn finish(mut self) -> Result<Vec<u32>, String> {
        self.sopp(SoppOp::SEndpgm, 0);
        for (at, to) in &self.fixups {
            let target = self.labels.iter().find(|l| l.0 == *to).map(|l| l.1).ok_or(format!("label {to}"))?;
            self.w[*at] |= u32::from((target as i32 - *at as i32 - 1) as i16 as u16);
        }
        Ok(self.w)
    }
}

fn config(float_mode: u8) -> LiftConfig {
    let mut sgprs: Vec<_> = (0..8u8).map(|s| UserSgprBinding { sgpr: s, source: SgprSource::Push { offset: 4 * u32::from(s) } }).collect();
    sgprs.push(UserSgprBinding { sgpr: 8, source: SgprSource::WorkgroupId { axis: 0 } });
    LiftConfig {
        stage: Stage::Compute,
        wave: MaskWidth::Wave64,
        strategy: WaveStrategy::Native64,
        float: FloatMode::from_rsrc1(float_mode, false, true),
        host: HostFloatCaps::default(),
        push: PushLayout::default(),
        abi: EntryAbi { sgprs, local_id_vgprs: [Some(0), None, None], lds_bytes: 0 },
        local_size: [64, 1, 1],
    }
}

fn case(name: &str, code: Result<Vec<u32>, String>, float_mode: u8, input: Vec<u32>, groups: u32, golden: Vec<u32>) -> Case {
    let (code, error) = match code {
        Ok(c) => (c, None),
        Err(e) => (Vec::new(), Some(e)),
    };
    Case {
        name: name.into(),
        wave: 64,
        code,
        base: config(float_mode),
        input,
        out_words: 1024,
        push: push_block([0, 0, 0]),
        groups,
        golden,
        native_ns: None,
        targets: [None, None],
        error,
    }
}

/// Stores `vdata` to `out + 4 * lane + offset` (`v9` = 4 * lane).
fn store(a: &mut Asm, base: u32, vdata: u32, offset: u32) {
    a.global(FlatOp::GlobalStoreDword, 0, base, vdata, 2, offset);
}

/// Cross-half Wave64: `v_cmp` ballot, `s_bcnt1/s_ff1_i32_b64`, `v_readlane` from both halves, `v_readfirstlane` with only
/// the upper half active, `v_writelane` into both halves, `v_mbcnt_lo/hi` (all true 64-lane cross-half operations),
/// `ds_bpermute` at address `4 * (63 - l)`, which gfx1030 resolves inside the reader's own 32-lane half to lane
/// `(l & 32) | (31 - (l & 31))` [A], and an EXEC-predicated divergent branch (`s_and_saveexec_b64` + `s_cbranch_execz`).
pub fn cross_half() -> Result<Vec<u32>, String> {
    let mut a = Asm::default();
    a.vop2(Vop2Op::VLshlrevB32, 9, ic(2), 0);
    a.vop2(Vop2Op::VXorB32, 2, LIT, 0);
    a.lit(0x55);
    a.vopc(VopcOp::VCmpGtU32, ic(40), 0);
    a.sop1(Sop1Op::SMovB64, 26, VCC);
    a.sop1(Sop1Op::SBcnt1I32B64, 10, VCC);
    a.sop2(Sop2Op::SAndn2B64, 12, EXEC, VCC);
    a.sop1(Sop1Op::SFf1I32B64, 11, 12);
    a.vop3(Vop3Op::VReadlaneB32, 14, v(2), ic(5));
    a.vop3(Vop3Op::VReadlaneB32, 15, v(2), ic(40));
    a.vop3(Vop3Op::VReadlaneB32, 16, v(2), ic(63));
    a.sop1(Sop1Op::SMovB64, 18, EXEC);
    a.sop1(Sop1Op::SMovB32, EXEC, ic(0));
    a.vop1(Vop1Op::VReadfirstlaneB32, 17, v(2));
    a.sop1(Sop1Op::SMovB64, EXEC, 18);
    a.vop1(Vop1Op::VMovB32, 3, ic(0));
    a.vop3(Vop3Op::VWritelaneB32, 3, 14, ic(33));
    a.vop3(Vop3Op::VWritelaneB32, 3, 16, ic(2));
    a.sop1(Sop1Op::SMovB32, 20, LIT);
    a.lit(0xAAAA_AAAA);
    a.sop1(Sop1Op::SMovB32, 21, LIT);
    a.lit(0x0F0F_0F0F);
    a.vop3(Vop3Op::VMbcntLoU32B32, 4, 20, ic(0));
    a.vop3(Vop3Op::VMbcntHiU32B32, 4, 21, v(4));
    a.vop2(Vop2Op::VSubNcU32, 5, ic(63), 0);
    a.vop2(Vop2Op::VLshlrevB32, 5, ic(2), 5);
    a.ds(DsOp::DsBpermuteB32, 6, 5, 2);
    a.sopp(SoppOp::SWaitcnt, 0xC07F);
    a.vop1(Vop1Op::VMovB32, 7, ic(5));
    a.vop2(Vop2Op::VAndB32, 8, ic(1), 0);
    a.vopc(VopcOp::VCmpNeU32, ic(0), 8);
    a.sop1(Sop1Op::SAndSaveexecB64, 22, VCC);
    a.br(SoppOp::SCbranchExecz, "skip");
    a.vop2(Vop2Op::VAddNcU32, 7, LIT, 0);
    a.lit(1000);
    a.vop1(Vop1Op::VReadfirstlaneB32, 24, v(0));
    a.label("skip");
    a.sop1(Sop1Op::SMovB64, EXEC, 22);
    for (i, s) in [26, 27, 10, 11, 14, 15, 16, 17, 24].into_iter().enumerate() {
        a.vop1(Vop1Op::VMovB32, 12 + i as u32, s);
    }
    for i in 0..8 {
        store(&mut a, 9, 12 + i, 256 * i);
    }
    a.vop2(Vop2Op::VAddNcU32, 11, LIT, 9);
    a.lit(2048);
    for (i, d) in [3u32, 4, 6, 7, 20].into_iter().enumerate() {
        store(&mut a, 11, d, 256 * i as u32);
    }
    a.finish()
}

fn cross_half_golden() -> Vec<u32> {
    let mut g = vec![0u32; 1024];
    let mask = 0x0F0F_0F0F_AAAA_AAAAu64;
    for l in 0..64u32 {
        let slots = [
            u32::MAX,
            0xFF,
            40,
            40,
            5 ^ 0x55,
            40 ^ 0x55,
            63 ^ 0x55,
            32 ^ 0x55,
            1,
            match l {
                33 => 5 ^ 0x55,
                2 => 63 ^ 0x55,
                _ => 0,
            },
            (mask & ((1u64 << l) - 1)).count_ones(),
            ((l & 32) | (31 - (l & 31))) ^ 0x55,
            if l & 1 == 1 { 1000 + l } else { 5 },
        ];
        let order = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 8];
        for (slot, &k) in order.iter().enumerate() {
            g[64 * slot + l as usize] = slots[k];
        }
    }
    g
}

/// A loop with two entries (irreducible): workgroup 0 enters at `b`, workgroup 1 at `a`; `a` also has an
/// EXEC-masked add on the lower half.
pub fn irreducible() -> Result<Vec<u32>, String> {
    let mut a = Asm::default();
    a.vop2(Vop2Op::VLshlrevB32, 9, ic(2), 0);
    a.sop2(Sop2Op::SLshlB32, 10, 8, ic(8));
    a.vop2(Vop2Op::VAddNcU32, 9, 10, 9);
    a.sop1(Sop1Op::SMovB32, 9, ic(0));
    a.vop1(Vop1Op::VMovB32, 1, v(0));
    a.sopc(SopcOp::SCmpEqU32, 8, ic(0));
    a.br(SoppOp::SCbranchScc1, "b");
    a.label("a");
    a.vop2(Vop2Op::VAddNcU32, 1, ic(3), 1);
    a.vopc(VopcOp::VCmpGtU32, ic(32), 0);
    a.sop1(Sop1Op::SAndSaveexecB64, 12, VCC);
    a.vop2(Vop2Op::VAddNcU32, 1, ic(7), 1);
    a.sop1(Sop1Op::SMovB64, EXEC, 12);
    a.sop2(Sop2Op::SAddU32, 9, 9, ic(1));
    a.label("b");
    a.vop2(Vop2Op::VLshlrevB32, 1, ic(1), 1);
    a.sopc(SopcOp::SCmpLgU32, 9, ic(5));
    a.br(SoppOp::SCbranchScc1, "a");
    store(&mut a, 9, 1, 0);
    a.finish()
}

fn irreducible_golden() -> Vec<u32> {
    let mut g = vec![0u32; 1024];
    for wg in 0..2u32 {
        for l in 0..64u32 {
            let (mut x, mut n, mut at_b) = (l, 0u32, wg == 0);
            loop {
                if !at_b {
                    x = x.wrapping_add(3 + if l < 32 { 7 } else { 0 });
                    n += 1;
                }
                x <<= 1;
                at_b = false;
                if n == 5 {
                    break;
                }
            }
            g[(64 * wg + l) as usize] = x;
        }
    }
    g
}

/// FP32 patterns of the legacy/denormal kernel (lane `l` reads `PATTERNS[l % 16]`).
const PATTERNS: [u32; 16] = [
    0x0000_0000, 0x0000_0001, 0x007F_FFFF, 0x0040_0000, 0x0080_0000, 0x3F80_0000, 0x4080_0000, 0x4180_0000,
    0x3E80_0000, 0x3D80_0000, 0x4280_0000, 0x7F80_0000, 0x7FC0_0000, 0x8000_0000, 0x8000_0001, 0xBF80_0000,
];

/// `FLOAT_MODE` d32 = 0 (flush): `v_mul_legacy_f32` 0 × {Inf, NaN, ...} = 0 and |x| × 0.5, op-forced FTZ of
/// `v_rcp/sqrt/rsq_f32`, and mode FTZ of `v_mul_f32` / `v_add_f32` (software FTZ on hosts without the FTZ mode).
pub fn fp32_legacy_ftz() -> Result<Vec<u32>, String> {
    let mut a = Asm::default();
    a.vop2(Vop2Op::VLshlrevB32, 9, ic(2), 0);
    a.vop2(Vop2Op::VAndB32, 10, ic(15), 0);
    a.vop2(Vop2Op::VLshlrevB32, 10, ic(2), 10);
    a.global(FlatOp::GlobalLoadDword, 1, 10, 0, 0, 0);
    a.sopp(SoppOp::SWaitcnt, 0x3F70);
    a.vop2(Vop2Op::VAndB32, 8, LIT, 1);
    a.lit(0x7FFF_FFFF);
    a.vop2(Vop2Op::VMulLegacyF32, 2, ic(0), 8);
    a.vop2(Vop2Op::VMulLegacyF32, 3, HALF_F, 8);
    a.vop1(Vop1Op::VRcpF32, 4, v(1));
    a.vop1(Vop1Op::VSqrtF32, 5, v(1));
    a.vop1(Vop1Op::VRsqF32, 6, v(1));
    a.vop2(Vop2Op::VMulF32, 7, ONE_F, 1);
    a.vop2(Vop2Op::VAddF32, 11, v(1), 1);
    for (i, d) in [2u32, 3, 4, 5, 6, 7, 11].into_iter().enumerate() {
        store(&mut a, 9, d, 256 * i as u32);
    }
    a.finish()
}

fn fp32_legacy_golden() -> Vec<u32> {
    let flush = |x: f32| if x.is_subnormal() { f32::from_bits(x.to_bits() & 0x8000_0000) } else { x };
    let mut g = vec![0u32; 1024];
    for l in 0..64usize {
        let x = flush(f32::from_bits(PATTERNS[l % 16]));
        // A NaN operand propagates quieted; an invalid operation yields the default NaN 0xFFC00000 [M: AMD iGPU].
        let bits = |r: f32| match (r.is_nan(), x.is_nan()) {
            (true, true) => x.to_bits() | 0x0040_0000,
            (true, false) => 0xFFC0_0000,
            _ => flush(r).to_bits(),
        };
        let ax = x.abs();
        let legacy_half = if ax == 0.0 { 0.0 } else { ax * 0.5 };
        let slots = [bits(0.0), bits(legacy_half), bits(1.0 / x), bits(x.sqrt()), bits(1.0 / x.sqrt()), bits(x * 1.0), bits(x + x)];
        for (s, w) in slots.into_iter().enumerate() {
            g[64 * s + l] = w;
        }
    }
    g
}

/// Every hand-encoded case.
pub fn cases() -> Vec<Case> {
    let input: Vec<u32> = (0..IN_WORDS).map(|i| PATTERNS[i % 16]).collect();
    vec![
        case("isa_w64_cross_half", cross_half(), 0xF0, input.clone(), 1, cross_half_golden()),
        case("isa_irreducible_cfg", irreducible(), 0xF0, input.clone(), 2, irreducible_golden()),
        case("isa_fp32_legacy_ftz", fp32_legacy_ftz(), 0xC0, input, 1, fp32_legacy_golden()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use biscuit_lift::{LiftError, lift_program};

    #[test]
    fn kernels_decode() {
        let d = biscuit_isa::Gfx1030 { wave: MaskWidth::Wave64 };
        for c in cases() {
            assert!(c.error.is_none(), "{}: {:?}", c.name, c.error);
            let r = biscuit_isa::decode_all(&d, &c.code);
            assert!(r.is_ok(), "{}: {:?}", c.name, r.err());
        }
    }

    /// Spec 10 §5: a graphics stage cannot pair cross-lane Wave64 ops; the lift fails closed on real machine code.
    #[test]
    fn graphics_wave64_fails_closed() {
        let mut cfg = config(0xF0);
        cfg.stage = Stage::Fragment;
        cfg.strategy = WaveStrategy::Paired64;
        let code = cross_half();
        assert!(code.is_ok(), "{code:?}");
        let e = lift_program(&code.unwrap_or_default(), &cfg);
        assert!(matches!(e, Err(LiftError::UnsupportedGraphicsWaveOp { .. })), "{e:?}");
    }
}
