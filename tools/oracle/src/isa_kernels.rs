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
        self.ds2(op, vdst, addr, [data0, 0], [0, 0]);
    }
    /// DS with both data VGPRs and both 8-bit offsets (`offset1:offset0` is `ds_swizzle_b32`'s 16-bit pattern).
    fn ds2(&mut self, op: DsOp, vdst: u32, addr: u32, data: [u32; 2], offset: [u32; 2]) {
        self.w.extend([0xD800_0000 | u32::from(op.raw()) << 18 | offset[1] << 8 | offset[0], vdst << 24 | data[1] << 16 | data[0] << 8 | addr]);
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
        abi: EntryAbi { sgprs, vgprs: Vec::new(), local_id_vgprs: [Some(0), None, None], lds_bytes: 0 },
        local_size: [64, 1, 1],
        ..LiftConfig::default()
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

/// `v_cvt_i32_f32` / `v_cvt_u32_f32` on `x`, `-x` (sign flipped: -NaN, -Inf, negatives) and `x * 1e10`
/// (out of range): NaN converts to 0 and out-of-range values clamp [A: RDNA2 ISA VOP1 conversions].
pub fn cvt_f32_nan() -> Result<Vec<u32>, String> {
    let mut a = Asm::default();
    a.vop2(Vop2Op::VLshlrevB32, 9, ic(2), 0);
    a.vop2(Vop2Op::VAndB32, 10, ic(15), 0);
    a.vop2(Vop2Op::VLshlrevB32, 10, ic(2), 10);
    a.global(FlatOp::GlobalLoadDword, 1, 10, 0, 0, 0);
    a.sopp(SoppOp::SWaitcnt, 0x3F70);
    a.vop2(Vop2Op::VXorB32, 4, LIT, 1);
    a.lit(0x8000_0000);
    a.vop2(Vop2Op::VMulF32, 11, LIT, 1);
    a.lit(1e10f32.to_bits());
    for (d, src, signed) in [(2, 1, true), (3, 1, false), (5, 4, true), (6, 4, false), (7, 11, true), (8, 11, false)] {
        a.vop1(if signed { Vop1Op::VCvtI32F32 } else { Vop1Op::VCvtU32F32 }, d, v(src));
    }
    for (i, d) in [2u32, 3, 5, 6, 7, 8].into_iter().enumerate() {
        store(&mut a, 9, d, 256 * i as u32);
    }
    a.finish()
}

fn cvt_f32_nan_golden() -> Vec<u32> {
    let mut g = vec![0u32; 1024];
    for l in 0..64usize {
        let bits = PATTERNS[l % 16];
        let (x, neg) = (f32::from_bits(bits), f32::from_bits(bits ^ 0x8000_0000));
        let big = x * 1e10;
        // Rust float-to-int casts saturate and map NaN to 0, which is the RDNA2 rule.
        let slots = [x as i32 as u32, x as u32, neg as i32 as u32, neg as u32, big as i32 as u32, big as u32];
        for (s, w) in slots.into_iter().enumerate() {
            g[64 * s + l] = w;
        }
    }
    g
}

/// `v_fmaak_f32` (`l * l + 0.5`) and `v_fmamk_f32` (`l * 0.25 + l`) with trailing literals; exact in FP32.
pub fn fmaak_fmamk() -> Result<Vec<u32>, String> {
    let mut a = Asm::default();
    a.vop2(Vop2Op::VLshlrevB32, 9, ic(2), 0);
    a.vop1(Vop1Op::VCvtF32U32, 1, v(0));
    a.vop2(Vop2Op::VFmaakF32, 2, v(1), 1);
    a.lit(0.5f32.to_bits());
    a.vop2(Vop2Op::VFmamkF32, 3, v(1), 1);
    a.lit(0.25f32.to_bits());
    store(&mut a, 9, 2, 0);
    store(&mut a, 9, 3, 256);
    a.finish()
}

fn fmaak_fmamk_golden() -> Vec<u32> {
    let mut g = vec![0u32; 1024];
    for l in 0..64usize {
        let x = l as f32;
        g[l] = x.mul_add(x, 0.5).to_bits();
        g[64 + l] = x.mul_add(0.25, x).to_bits();
    }
    g
}

/// `s_barrier` inside a loop with a workgroup-uniform trip count (4), lifted under `Paired64` on the RTX.
pub fn barrier_loop() -> Result<Vec<u32>, String> {
    let mut a = Asm::default();
    a.vop2(Vop2Op::VLshlrevB32, 9, ic(2), 0);
    a.vop1(Vop1Op::VMovB32, 1, ic(0));
    a.sop1(Sop1Op::SMovB32, 9, ic(0));
    a.label("loop");
    a.sopp(SoppOp::SBarrier, 0);
    a.vop2(Vop2Op::VAddNcU32, 1, v(0), 1);
    a.sop2(Sop2Op::SAddU32, 9, 9, ic(1));
    a.sopc(SopcOp::SCmpLgU32, 9, ic(4));
    a.br(SoppOp::SCbranchScc1, "loop");
    store(&mut a, 9, 1, 0);
    a.finish()
}

fn barrier_loop_golden() -> Vec<u32> {
    let mut g = vec![0u32; 1024];
    for (l, w) in g.iter_mut().take(64).enumerate() {
        *w = 4 * l as u32;
    }
    g
}

/// LDS `ds_write2_b32` / `ds_read2_b32` (dword offsets 0 and 1) and `ds_swizzle_b32` (source in the ADDR field) in
/// both modes [A]. Lane `l` writes `(l + 100, l ^ 0xABCD0000)` at byte `8 * l`, then (after `s_waitcnt` + `s_barrier`,
/// so `Paired64` halves see each other's writes) reads the pair of lane `(l + 1) & 63`. Swizzles of `l + 100`:
/// bit-mask `0x041F` (and 0x1F, or 0, xor 1: lane `l ^ 1` within its 32-lane group) and quad-permute `0x801B` (lane
/// `(l & !3) | (3 - (l & 3))`). Both swizzles run again under a partial EXEC ([`SWIZZLE_EXEC`], half the lanes):
/// an active lane reading an EXEC-inactive source lane gets 0 [A], and inactive lanes keep their prior value
/// ([`SWIZZLE_KEEP`]).
pub fn ds_read2_swizzle() -> Result<Vec<u32>, String> {
    let mut a = Asm::default();
    a.vop2(Vop2Op::VLshlrevB32, 9, ic(2), 0);
    a.vop2(Vop2Op::VAddNcU32, 1, LIT, 0);
    a.lit(100);
    a.vop2(Vop2Op::VXorB32, 2, LIT, 0);
    a.lit(0xABCD_0000);
    a.vop2(Vop2Op::VLshlrevB32, 3, ic(3), 0);
    a.ds2(DsOp::DsWrite2B32, 0, 3, [1, 2], [0, 1]);
    a.sopp(SoppOp::SWaitcnt, 0);
    a.sopp(SoppOp::SBarrier, 0);
    a.vop2(Vop2Op::VAddNcU32, 4, ic(1), 0);
    a.vop2(Vop2Op::VAndB32, 4, ic(63), 4);
    a.vop2(Vop2Op::VLshlrevB32, 4, ic(3), 4);
    a.ds2(DsOp::DsRead2B32, 5, 4, [0, 0], [0, 1]);
    a.ds2(DsOp::DsSwizzleB32, 7, 1, [0, 0], [0x1F, 0x04]);
    a.ds2(DsOp::DsSwizzleB32, 8, 1, [0, 0], [0x1B, 0x80]);
    a.sopp(SoppOp::SWaitcnt, 0);
    for d in [10, 11] {
        a.vop1(Vop1Op::VMovB32, d, LIT);
        a.lit(SWIZZLE_KEEP);
    }
    for s in [20, 21] {
        a.sop1(Sop1Op::SMovB32, s, LIT);
        a.lit(SWIZZLE_EXEC as u32);
    }
    a.sop1(Sop1Op::SAndSaveexecB64, 22, 20);
    a.ds2(DsOp::DsSwizzleB32, 10, 1, [0, 0], [0x1F, 0x04]);
    a.ds2(DsOp::DsSwizzleB32, 11, 1, [0, 0], [0x1B, 0x80]);
    a.sopp(SoppOp::SWaitcnt, 0);
    a.sop1(Sop1Op::SMovB64, EXEC, 22);
    store(&mut a, 9, 5, 0);
    store(&mut a, 9, 6, 256);
    store(&mut a, 9, 7, 512);
    store(&mut a, 9, 8, 768);
    store(&mut a, 9, 10, 1024);
    store(&mut a, 9, 11, 1280);
    a.finish()
}

/// Partial EXEC of the second swizzle pass: lanes `l % 8` in {0, 1, 2, 5}, so some source lanes of both patterns are
/// active and some are not.
const SWIZZLE_EXEC: u64 = 0x2727_2727_2727_2727;

/// Value an EXEC-inactive lane keeps in the second swizzle pass.
const SWIZZLE_KEEP: u32 = 0x5EED_5EED;

fn ds_read2_swizzle_golden() -> Vec<u32> {
    let mut g = vec![0u32; 1024];
    for l in 0..64u32 {
        let n = (l + 1) & 63;
        let i = l as usize;
        g[i] = n + 100;
        g[64 + i] = n ^ 0xABCD_0000;
        g[128 + i] = (l ^ 1) + 100;
        g[192 + i] = ((l & !3) | (3 - (l & 3))) + 100;
        let active = |k: u32| (SWIZZLE_EXEC >> k) & 1 == 1;
        let read = |src: u32| if active(src) { src + 100 } else { 0 };
        let (x, q) = if active(l) { (read(l ^ 1), read((l & !3) | (3 - (l & 3)))) } else { (SWIZZLE_KEEP, SWIZZLE_KEEP) };
        g[256 + i] = x;
        g[320 + i] = q;
    }
    g
}

/// LDS bytes the `ds_read2_swizzle` kernel addresses (64 lanes, two dwords each).
const DS_LDS_BYTES: u32 = 512;

/// Every hand-encoded case.
pub fn cases() -> Vec<Case> {
    let input: Vec<u32> = (0..IN_WORDS).map(|i| PATTERNS[i % 16]).collect();
    vec![
        case("isa_w64_cross_half", cross_half(), 0xF0, input.clone(), 1, cross_half_golden()),
        case("isa_irreducible_cfg", irreducible(), 0xF0, input.clone(), 2, irreducible_golden()),
        case("isa_fp32_legacy_ftz", fp32_legacy_ftz(), 0xC0, input.clone(), 1, fp32_legacy_golden()),
        case("isa_cvt_f32_nan", cvt_f32_nan(), 0xF0, input.clone(), 1, cvt_f32_nan_golden()),
        case("isa_fmaak_fmamk", fmaak_fmamk(), 0xF0, input.clone(), 1, fmaak_fmamk_golden()),
        case("isa_paired_barrier_loop", barrier_loop(), 0xF0, input.clone(), 1, barrier_loop_golden()),
        with_lds(case("isa_ds_read2_swizzle", ds_read2_swizzle(), 0xF0, input, 1, ds_read2_swizzle_golden()), DS_LDS_BYTES),
    ]
}

fn with_lds(mut c: Case, bytes: u32) -> Case {
    c.base.abi.lds_bytes = bytes;
    c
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

    /// The Slice 4.5 kernels lift for both oracle targets (`Native64` iGPU, `Paired64` RTX).
    #[test]
    fn audit_kernels_lift() {
        for (code, lds) in [(cvt_f32_nan(), 0), (fmaak_fmamk(), 0), (barrier_loop(), 0), (ds_read2_swizzle(), DS_LDS_BYTES)] {
            let code = code.unwrap_or_default();
            for strategy in [WaveStrategy::Native64, WaveStrategy::Paired64] {
                let mut cfg = config(0xF0);
                cfg.strategy = strategy;
                cfg.abi.lds_bytes = lds;
                let r = lift_program(&code, &cfg);
                assert!(r.is_ok(), "{strategy:?}: {:?}", r.err());
            }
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
