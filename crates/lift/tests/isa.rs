//! Slice 4.5 audit regressions on decoded gfx1030 machine code: sub-dword global refusal, `v_cvt_*_f32` NaN,
//! `v_fmaak/fmamk`, LDS `read2/write2/swizzle`, Wave64 graphics EXEC/VCC scalarization, workgroup-uniform barriers and
//! the MIMG sample / gather / size-query family.
//! Words are hand-encoded from the RDNA2 ISA guide's §13 microcode formats [A]; opcodes come from `biscuit-isa`'s
//! tables. Every module that lifts is checked by `spirv-val`.

mod common;

use biscuit_isa::{DsOp, FlatOp, ImgOp, MaskWidth, Sop1Op, Sop2Op, SopcOp, SoppOp, Vop1Op, Vop2Op, Vop3Op, VopcOp};
use biscuit_lift::{
    EntryAbi, LiftConfig, LiftError, LiftOutput, SgprSource, Stage, UserSgprBinding, WaveStrategy, lift_program,
};
use common::{R, count, ops, validate};

const VCC: u32 = 106;
const EXEC: u32 = 126;
const LIT: u32 = 255;
const OP_IS_NAN: u16 = 156;
const OP_BALLOT: u16 = 339;

const fn ic(i: u32) -> u32 {
    128 + i
}

const fn v(n: u32) -> u32 {
    256 + n
}

/// Minimal encoder; branch labels are resolved by [`Asm::done`], which appends `s_endpgm`.
#[derive(Default)]
struct Asm {
    w: Vec<u32>,
    labels: Vec<(&'static str, usize)>,
    fix: Vec<(usize, &'static str)>,
}

impl Asm {
    fn sop1(&mut self, op: Sop1Op, d: u32, s0: u32) -> &mut Self {
        self.w.push(0xBE80_0000 | d << 16 | u32::from(op.raw()) << 8 | s0);
        self
    }
    fn sop2(&mut self, op: Sop2Op, d: u32, s0: u32, s1: u32) -> &mut Self {
        self.w.push(0x8000_0000 | u32::from(op.raw()) << 23 | d << 16 | s1 << 8 | s0);
        self
    }
    fn sopc(&mut self, op: SopcOp, s0: u32, s1: u32) -> &mut Self {
        self.w.push(0xBF00_0000 | u32::from(op.raw()) << 16 | s1 << 8 | s0);
        self
    }
    fn sopp(&mut self, op: SoppOp) -> &mut Self {
        self.w.push(0xBF80_0000 | u32::from(op.raw()) << 16);
        self
    }
    fn br(&mut self, op: SoppOp, to: &'static str) -> &mut Self {
        self.fix.push((self.w.len(), to));
        self.sopp(op)
    }
    fn label(&mut self, name: &'static str) -> &mut Self {
        self.labels.push((name, self.w.len()));
        self
    }
    fn lit(&mut self, x: u32) -> &mut Self {
        self.w.push(x);
        self
    }
    fn vop1(&mut self, op: Vop1Op, d: u32, s0: u32) -> &mut Self {
        self.w.push(0x7E00_0000 | d << 17 | u32::from(op.raw()) << 9 | s0);
        self
    }
    fn vop2(&mut self, op: Vop2Op, d: u32, s0: u32, vs1: u32) -> &mut Self {
        self.w.push(u32::from(op.raw()) << 25 | d << 17 | vs1 << 9 | s0);
        self
    }
    fn vopc(&mut self, op: VopcOp, s0: u32, vs1: u32) -> &mut Self {
        self.w.push(0x7C00_0000 | u32::from(op.raw()) << 17 | vs1 << 9 | s0);
        self
    }
    /// VOP3; `sdst` is the scalar destination of the VOP3b forms (carry / VCC).
    fn vop3(&mut self, op: Vop3Op, d: u32, sdst: u32, s: [u32; 3]) -> &mut Self {
        self.w.extend([0xD400_0000 | u32::from(op.raw()) << 16 | sdst << 8 | d, s[2] << 18 | s[1] << 9 | s[0]]);
        self
    }
    fn ds(&mut self, op: DsOp, vdst: u32, addr: u32, data: [u32; 2], offset: [u32; 2]) -> &mut Self {
        self.w.extend([
            0xD800_0000 | u32::from(op.raw()) << 18 | offset[1] << 8 | offset[0],
            vdst << 24 | data[1] << 16 | data[0] << 8 | addr,
        ]);
        self
    }
    /// MIMG, 2D (`dim` 1), non-NSA: address VGPRs from `vaddr`, T# at `s[8:15]` (quad 2), S# at `s[16:19]` (quad 4,
    /// samplers only).
    fn mimg(&mut self, op: ImgOp, dmask: u32, vdata: u32, vaddr: u32, sampler: bool) -> &mut Self {
        self.mimg_dim(op, dmask, vdata, vaddr, sampler, 1)
    }
    /// [`Asm::mimg`] with the `DIM` field (`SQ_RSRC_IMG_*`: 0 1D, 1 2D, 2 3D, 3 cube, 4 1D array, 5 2D array).
    fn mimg_dim(&mut self, op: ImgOp, dmask: u32, vdata: u32, vaddr: u32, sampler: bool, dim: u32) -> &mut Self {
        let raw = u32::from(op.raw());
        let ssamp = if sampler { 4 } else { 0 };
        self.w.extend([0xF000_0000 | (raw & 0x7F) << 18 | dmask << 8 | dim << 3 | raw >> 7, ssamp << 21 | 2 << 16 | vdata << 8 | vaddr]);
        self
    }
    /// GLOBAL with a 32-bit VGPR offset on an SGPR-pair base.
    fn global(&mut self, op: FlatOp, vdst: u32, addr: u32, data: u32, saddr: u32) -> &mut Self {
        self.w.extend([0xDC00_0000 | (u32::from(op.raw()) & 0x7F) << 18 | 2 << 14, vdst << 24 | saddr << 16 | data << 8 | addr]);
        self
    }
    /// `v9 = 0; v1 = in[v9]` from the pointer in `s[0:1]`.
    fn load_input(&mut self) -> &mut Self {
        self.vop1(Vop1Op::VMovB32, 9, ic(0)).global(FlatOp::GlobalLoadDword, 1, 9, 0, 0).sopp(SoppOp::SWaitcnt)
    }
    /// `out[v9] = v{n}` through the pointer in `s[2:3]`.
    fn store(&mut self, n: u32) -> &mut Self {
        self.global(FlatOp::GlobalStoreDword, 0, 9, n, 2)
    }
    fn done(&mut self) -> Result<Vec<u32>, String> {
        self.sopp(SoppOp::SEndpgm);
        let mut w = std::mem::take(&mut self.w);
        for (at, to) in &self.fix {
            let t = self.labels.iter().find(|l| l.0 == *to).map(|l| l.1).ok_or(format!("label {to}"))?;
            w[*at] |= u32::from((t as i32 - *at as i32 - 1) as i16 as u16);
        }
        Ok(w)
    }
}

/// `s0..s4` = push dwords `0..5` (`s[0:1]` input pointer, `s[2:3]` output pointer, `s4` a uniform value); `s8..s19`
/// = push dwords `8..20` (an image T# and a sampler S#).
fn config(stage: Stage, wave: MaskWidth, strategy: WaveStrategy) -> LiftConfig {
    let sgprs = (0..5u8).chain(8..20).map(|s| UserSgprBinding { sgpr: s, source: SgprSource::Push { offset: 4 * u32::from(s) } });
    LiftConfig {
        stage,
        wave,
        strategy,
        abi: EntryAbi { sgprs: sgprs.collect(), lds_bytes: 256, ..EntryAbi::default() },
        local_size: [wave.lanes(), 1, 1],
        ..LiftConfig::default()
    }
}

fn compute32() -> LiftConfig {
    config(Stage::Compute, MaskWidth::Wave32, WaveStrategy::Native32)
}

fn lift_ok(name: &str, code: &[u32], c: &LiftConfig) -> R<LiftOutput> {
    let o = lift_program(code, c)?;
    validate(name, &o.spirv)?;
    Ok(o)
}

/// P0-2: sub-dword GLOBAL accesses are refused, never widened to a dword.
#[test]
fn sub_dword_global_refused() -> R {
    for op in [FlatOp::GlobalLoadUbyte, FlatOp::GlobalStoreByte, FlatOp::GlobalStoreShort] {
        let load = op == FlatOp::GlobalLoadUbyte;
        let code = Asm::default().load_input().global(op, if load { 2 } else { 0 }, 9, if load { 0 } else { 1 }, if load { 0 } else { 2 }).done()?;
        let e = lift_program(&code, &compute32());
        assert!(matches!(e, Err(LiftError::UnsupportedOp { .. })), "{op:?}: {e:?}");
    }
    lift_ok("global_dword", &Asm::default().load_input().store(1).done()?, &compute32())?;
    Ok(())
}

/// P0-3: `v_cvt_i32_f32` / `v_cvt_u32_f32` select 0 for NaN (`OpIsNan`), on top of the saturating conversion.
#[test]
fn cvt_f32_nan_is_zero() -> R {
    let code = Asm::default()
        .load_input()
        .vop1(Vop1Op::VCvtI32F32, 2, v(1))
        .vop1(Vop1Op::VCvtU32F32, 3, v(1))
        .vop2(Vop2Op::VAddNcU32, 2, v(3), 2)
        .store(2)
        .done()?;
    let o = lift_ok("cvt_nan", &code, &compute32())?;
    assert!(count(&o.spirv, OP_IS_NAN) >= 2, "NaN select missing");
    Ok(())
}

/// P1-5: `v_fmaak_f32` (S0 * S1 + K) and `v_fmamk_f32` (S0 * K + S1) with their trailing literal.
#[test]
fn fmaak_fmamk() -> R {
    let code = Asm::default()
        .load_input()
        .vop2(Vop2Op::VFmaakF32, 2, v(1), 1)
        .lit(0.5f32.to_bits())
        .vop2(Vop2Op::VFmamkF32, 3, v(2), 1)
        .lit(0.25f32.to_bits())
        .store(3)
        .done()?;
    lift_ok("fmaak_fmamk", &code, &compute32())?;
    Ok(())
}

/// P1-5: `ds_write2_b32` / `ds_read2_b32` (dword offsets) and `ds_swizzle_b32` in bit-mask and quad-permute modes.
#[test]
fn lds_read2_write2_swizzle() -> R {
    let code = Asm::default()
        .load_input()
        .ds(DsOp::DsWrite2B32, 0, 9, [1, 1], [1, 3])
        .sopp(SoppOp::SWaitcnt)
        .ds(DsOp::DsRead2B32, 4, 9, [0, 0], [1, 3])
        .sopp(SoppOp::SWaitcnt)
        .ds(DsOp::DsSwizzleB32, 6, 1, [0, 0], [0x1F, 0x04])
        .ds(DsOp::DsSwizzleB32, 7, 1, [0, 0], [0x1B, 0x80])
        .sopp(SoppOp::SWaitcnt)
        .vop2(Vop2Op::VAddNcU32, 4, v(5), 4)
        .vop2(Vop2Op::VAddNcU32, 4, v(6), 4)
        .vop2(Vop2Op::VAddNcU32, 4, v(7), 4)
        .store(4)
        .done()?;
    // A partial wave (24 items), so EXEC is not the all-ones launch constant the predicates fold away under.
    let o = lift_ok("lds_read2_swizzle", &code, &LiftConfig { local_size: [24, 1, 1], ..compute32() })?;
    // Fix 9: an EXEC-inactive source lane contributes 0, so each shuffle reads an `OpSelect(active, v, 0)`.
    const OP_SELECT: u16 = 169;
    const OP_SHUFFLE: u16 = 345;
    let all = ops(&o.spirv);
    let selects: Vec<u32> = all.iter().filter(|(op, _)| *op == OP_SELECT).map(|(_, a)| a[1]).collect();
    let shuffled: Vec<u32> = all.iter().filter(|(op, _)| *op == OP_SHUFFLE).map(|(_, a)| a[3]).collect();
    assert_eq!(shuffled.len(), 2);
    assert!(shuffled.iter().all(|v| selects.contains(v)), "swizzle source not masked by EXEC");
    let bad = Asm::default().load_input().ds(DsOp::DsSwizzleB32, 6, 1, [0, 0], [0x1B, 0x81]).store(6).done()?;
    assert!(matches!(lift_program(&bad, &compute32()), Err(LiftError::UnsupportedOp { .. })));
    Ok(())
}

/// Wave64 graphics programs whose EXEC / VCC masks are only consumed per lane.
fn wave64_lane_local() -> Result<Vec<(&'static str, Vec<u32>)>, String> {
    let cmp_cndmask = Asm::default()
        .load_input()
        .vopc(VopcOp::VCmpGtU32, ic(40), 1)
        .vop2(Vop2Op::VCndmaskB32, 2, v(1), 9)
        .store(2)
        .done()?;
    let add_co = Asm::default()
        .load_input()
        .vop3(Vop3Op::VAddCoU32, 3, VCC, [v(1), v(1), 0])
        .vop2(Vop2Op::VAddCoCiU32, 4, v(1), 9)
        .vop2(Vop2Op::VAddNcU32, 4, v(3), 4)
        .store(4)
        .done()?;
    let div_scale = Asm::default()
        .load_input()
        .vop3(Vop3Op::VDivScaleF32, 5, VCC, [v(1), v(1), v(1)])
        .vop3(Vop3Op::VDivFmasF32, 6, 0, [v(5), v(5), v(5)])
        .store(6)
        .done()?;
    // if (v1 > 40) v1 += 1000; else v1 += 7;
    let if_else = Asm::default()
        .load_input()
        .vopc(VopcOp::VCmpLtU32, ic(40), 1)
        .sop1(Sop1Op::SAndSaveexecB64, 22, VCC)
        .sop2(Sop2Op::SXorB64, 22, EXEC, 22)
        .br(SoppOp::SCbranchExecz, "else")
        .vop2(Vop2Op::VAddNcU32, 1, LIT, 1)
        .lit(1000)
        .label("else")
        .sop1(Sop1Op::SOrSaveexecB64, 22, 22)
        .sop2(Sop2Op::SXorB64, EXEC, EXEC, 22)
        .br(SoppOp::SCbranchExecz, "end")
        .vop2(Vop2Op::VAddNcU32, 1, ic(7), 1)
        .label("end")
        .sop2(Sop2Op::SOrB64, EXEC, EXEC, 22)
        .store(1)
        .done()?;
    Ok(vec![("cmp_cndmask", cmp_cndmask), ("add_co", add_co), ("div_scale", div_scale), ("if_else", if_else)])
}

/// P1-1: Wave64 Fragment / Vertex on a 32-wide host (`Mode::Single`): per-lane masks lift without any ballot.
#[test]
fn wave64_graphics_scalarized() -> R {
    for stage in [Stage::Fragment, Stage::Vertex] {
        let c = config(stage, MaskWidth::Wave64, WaveStrategy::Paired64);
        let c = LiftConfig { abi: EntryAbi { lds_bytes: 0, ..c.abi.clone() }, ..c };
        for (name, code) in wave64_lane_local()? {
            let o = lift_ok(&format!("w64_{stage:?}_{name}"), &code, &c)?;
            assert_eq!(count(&o.spirv, OP_BALLOT), 0, "{name}: ballot left");
        }
    }
    Ok(())
}

/// P1-1: true cross-half Wave64 operations stay refused on a 32-wide graphics host.
#[test]
fn wave64_graphics_cross_half_refused() -> R {
    let mut c = config(Stage::Fragment, MaskWidth::Wave64, WaveStrategy::Paired64);
    c.abi.lds_bytes = 0;
    let bcnt = Asm::default()
        .load_input()
        .vopc(VopcOp::VCmpGtU32, ic(40), 1)
        .sop1(Sop1Op::SBcnt1I32B64, 10, VCC)
        .vop1(Vop1Op::VMovB32, 2, 10)
        .store(2)
        .done()?;
    let readlane = Asm::default().load_input().vop3(Vop3Op::VReadlaneB32, 10, 0, [v(1), ic(40), 0]).vop1(Vop1Op::VMovB32, 2, 10).store(2).done()?;
    let mbcnt = Asm::default().load_input().vop3(Vop3Op::VMbcntLoU32B32, 2, 0, [v(1), ic(0), 0]).store(2).done()?;
    for (name, code) in [("bcnt1", bcnt), ("readlane", readlane), ("mbcnt", mbcnt)] {
        let e = lift_program(&code, &c);
        assert!(matches!(e, Err(LiftError::UnsupportedGraphicsWaveOp { .. })), "{name}: {e:?}");
    }
    Ok(())
}

/// P1-2: `s_barrier` under a workgroup-uniform `if` and in a uniform loop lifts for every compute strategy; under an
/// EXEC-divergent `if` it stays refused (`PairedBarrier` under `Paired64`).
#[test]
fn uniform_barriers() -> R {
    let uniform_if =
        Asm::default().load_input().sopc(SopcOp::SCmpEqU32, 4, ic(0)).br(SoppOp::SCbranchScc1, "skip").sopp(SoppOp::SBarrier).label("skip").store(1).done()?;
    let uniform_loop = Asm::default()
        .load_input()
        .sop1(Sop1Op::SMovB32, 5, ic(0))
        .label("loop")
        .sopp(SoppOp::SBarrier)
        .vop2(Vop2Op::VAddNcU32, 1, ic(1), 1)
        .sop2(Sop2Op::SAddU32, 5, 5, ic(1))
        .sopc(SopcOp::SCmpLgU32, 5, 4)
        .br(SoppOp::SCbranchScc1, "loop")
        .store(1)
        .done()?;
    let divergent = Asm::default()
        .load_input()
        .vopc(VopcOp::VCmpGtU32, ic(40), 1)
        .sop1(Sop1Op::SAndSaveexecB64, 22, VCC)
        .br(SoppOp::SCbranchExecz, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .sop1(Sop1Op::SMovB64, EXEC, 22)
        .store(1)
        .done()?;
    for (wave, strategy) in [
        (MaskWidth::Wave32, WaveStrategy::Native32),
        (MaskWidth::Wave64, WaveStrategy::Native64),
        (MaskWidth::Wave64, WaveStrategy::Paired64),
    ] {
        let c = config(Stage::Compute, wave, strategy);
        lift_ok(&format!("barrier_if_{strategy:?}"), &uniform_if, &c)?;
        lift_ok(&format!("barrier_loop_{strategy:?}"), &uniform_loop, &c)?;
        if wave == MaskWidth::Wave64 {
            let e = lift_program(&divergent, &c);
            let ok = match strategy {
                WaveStrategy::Paired64 => matches!(e, Err(LiftError::PairedBarrier { .. })),
                _ => matches!(e, Err(LiftError::DivergentBarrier { .. })),
            };
            assert!(ok, "{strategy:?}: {e:?}");
        }
    }
    Ok(())
}

/// `s_barrier` needs workgroup-uniform control flow, not just wave-uniform: a scalar branch on VCC, on a
/// `v_readfirstlane` result, on a local-id derived SGPR, on an SGPR whose value depends on which side of a VCC branch
/// the wave took, or a loop whose counter or `break` depends on VCC, is refused in every compute strategy; conditions
/// on the workgroup id, a user SGPR or a constant still lift.
#[test]
fn wave_only_uniform_barriers_refused() -> R {
    // `vcc = v1 > 40` per lane: wave-uniform as a mask, different per wave.
    let vcc_if = Asm::default()
        .load_input()
        .vopc(VopcOp::VCmpGtU32, ic(40), 1)
        .br(SoppOp::SCbranchVccz, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .store(1)
        .done()?;
    let readfirstlane = Asm::default()
        .load_input()
        .vop1(Vop1Op::VReadfirstlaneB32, 10, v(1))
        .sopc(SopcOp::SCmpEqU32, 10, ic(0))
        .br(SoppOp::SCbranchScc1, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .store(1)
        .done()?;
    // `v0` is LocalInvocationId.x: its first lane differs per wave.
    let local_id = Asm::default()
        .load_input()
        .vop1(Vop1Op::VReadfirstlaneB32, 10, v(0))
        .sopc(SopcOp::SCmpLtU32, 10, ic(32))
        .br(SoppOp::SCbranchScc1, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .store(1)
        .done()?;
    // `s10` holds only constants, but which one depends on a VCC branch: control dependence, not data.
    let flag_under_vcc = Asm::default()
        .load_input()
        .sop1(Sop1Op::SMovB32, 10, ic(0))
        .vopc(VopcOp::VCmpGtU32, ic(40), 1)
        .br(SoppOp::SCbranchVccz, "join")
        .sop1(Sop1Op::SMovB32, 10, ic(1))
        .label("join")
        .sopc(SopcOp::SCmpEqU32, 10, ic(1))
        .br(SoppOp::SCbranchScc0, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .store(1)
        .done()?;
    // A barrier loop whose counter is bumped only when VCC is set: the trip count differs per wave.
    let counter_under_vcc = Asm::default()
        .load_input()
        .sop1(Sop1Op::SMovB32, 5, ic(0))
        .label("loop")
        .sopp(SoppOp::SBarrier)
        .vopc(VopcOp::VCmpGtU32, ic(40), 1)
        .br(SoppOp::SCbranchVccz, "latch")
        .sop2(Sop2Op::SAddU32, 5, 5, ic(1))
        .label("latch")
        .vop2(Vop2Op::VAddNcU32, 1, ic(1), 1)
        .sopc(SopcOp::SCmpLtU32, 5, ic(4))
        .br(SoppOp::SCbranchScc1, "loop")
        .store(1)
        .done()?;
    // A uniform-trip barrier loop with an early `break` on VCC.
    let vcc_break = Asm::default()
        .load_input()
        .sop1(Sop1Op::SMovB32, 5, ic(0))
        .label("loop")
        .sopp(SoppOp::SBarrier)
        .vop2(Vop2Op::VAddNcU32, 1, ic(1), 1)
        .vopc(VopcOp::VCmpGtU32, ic(40), 1)
        .br(SoppOp::SCbranchVccnz, "out")
        .sop2(Sop2Op::SAddU32, 5, 5, ic(1))
        .sopc(SopcOp::SCmpLgU32, 5, 4)
        .br(SoppOp::SCbranchScc1, "loop")
        .label("out")
        .store(1)
        .done()?;
    // A workgroup-uniform inner `if` around the barrier inside a VCC-divergent outer `if`.
    let nested = Asm::default()
        .load_input()
        .vopc(VopcOp::VCmpGtU32, ic(40), 1)
        .br(SoppOp::SCbranchVccz, "skip")
        .sopc(SopcOp::SCmpEqU32, 4, ic(0))
        .br(SoppOp::SCbranchScc1, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .store(1)
        .done()?;
    // Workgroup-uniform: the workgroup id (s20), a user SGPR (s4) selecting a constant, and a constant.
    let wg_id = Asm::default()
        .load_input()
        .sopc(SopcOp::SCmpEqU32, 20, ic(0))
        .br(SoppOp::SCbranchScc1, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .store(1)
        .done()?;
    let flag_under_user = Asm::default()
        .load_input()
        .sop1(Sop1Op::SMovB32, 10, ic(0))
        .sopc(SopcOp::SCmpEqU32, 4, ic(0))
        .br(SoppOp::SCbranchScc1, "join")
        .sop1(Sop1Op::SMovB32, 10, ic(1))
        .label("join")
        .sopc(SopcOp::SCmpEqU32, 10, ic(1))
        .br(SoppOp::SCbranchScc0, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .store(1)
        .done()?;
    let constant = Asm::default()
        .load_input()
        .sop1(Sop1Op::SMovB32, 10, ic(3))
        .sopc(SopcOp::SCmpEqU32, 10, ic(3))
        .br(SoppOp::SCbranchScc0, "skip")
        .sopp(SoppOp::SBarrier)
        .label("skip")
        .store(1)
        .done()?;
    for (wave, strategy) in [
        (MaskWidth::Wave32, WaveStrategy::Native32),
        (MaskWidth::Wave64, WaveStrategy::Native64),
        (MaskWidth::Wave64, WaveStrategy::Paired64),
    ] {
        let mut c = config(Stage::Compute, wave, strategy);
        c.abi.local_id_vgprs[0] = Some(0);
        c.abi.sgprs.push(UserSgprBinding { sgpr: 20, source: SgprSource::WorkgroupId { axis: 0 } });
        c.local_size = [2 * wave.lanes(), 1, 1];
        for (name, code) in [
            ("vcc_if", &vcc_if),
            ("readfirstlane", &readfirstlane),
            ("local_id", &local_id),
            ("flag_under_vcc", &flag_under_vcc),
            ("counter_under_vcc", &counter_under_vcc),
            ("vcc_break", &vcc_break),
            ("nested", &nested),
        ] {
            let e = lift_program(code, &c);
            let ok = match strategy {
                WaveStrategy::Paired64 => matches!(e, Err(LiftError::PairedBarrier { .. })),
                _ => matches!(e, Err(LiftError::DivergentBarrier { .. })),
            };
            assert!(ok, "{name} {strategy:?}: {e:?}");
        }
        lift_ok(&format!("barrier_wg_id_{strategy:?}"), &wg_id, &c)?;
        lift_ok(&format!("barrier_flag_user_{strategy:?}"), &flag_under_user, &c)?;
        lift_ok(&format!("barrier_const_{strategy:?}"), &constant, &c)?;
    }
    Ok(())
}

/// P1-5 and spec 15 §3: tessellation control allows `s_barrier` (patch barrier) and maps its patch-shared LDS to a
/// `Patch` output; every other graphics stage still has no LDS.
#[test]
fn tess_control_barrier() -> R {
    let mut c = config(Stage::TessControl, MaskWidth::Wave32, WaveStrategy::Native32);
    lift_ok("tcs_barrier", &Asm::default().load_input().sopp(SoppOp::SBarrier).store(1).done()?, &c)?;
    c.abi.lds_bytes = 256;
    let lds = Asm::default().load_input().ds(DsOp::DsWrite2B32, 0, 9, [1, 1], [0, 1]).store(1).done()?;
    lift_ok("tcs_lds_write", &lds, &c)?;
    c.stage = Stage::Fragment;
    assert!(matches!(lift_program(&lds, &c), Err(LiftError::UnsupportedOp { .. })));
    Ok(())
}

/// Fix 7: every MIMG sample shape lifted from machine code validates: implicit LOD, `_lz`, `_l`, `_b`, depth compare
/// `_c`, gradients `_d`, `image_gather4_lz` and `image_get_resinfo` (fragment stage, 2D, address VGPRs `v1..v6`).
#[test]
fn mimg_sample_family() -> R {
    let mut c = config(Stage::Fragment, MaskWidth::Wave32, WaveStrategy::Native32);
    c.abi.lds_bytes = 0;
    let cases = [
        ("image_sample", ImgOp::ImageSample, 0xF, true),
        ("image_sample_lz", ImgOp::ImageSampleLz, 0xF, true),
        ("image_sample_l", ImgOp::ImageSampleL, 0xF, true),
        ("image_sample_b", ImgOp::ImageSampleB, 0xF, true),
        ("image_sample_c", ImgOp::ImageSampleC, 0x1, true),
        ("image_sample_d", ImgOp::ImageSampleD, 0xF, true),
        ("image_gather4_lz", ImgOp::ImageGather4Lz, 0x1, true),
        ("image_get_resinfo", ImgOp::ImageGetResinfo, 0xF, false),
    ];
    for (name, op, dmask, sampler) in cases {
        let mut a = Asm::default();
        a.load_input();
        for n in 2..7 {
            a.vop1(Vop1Op::VMovB32, n, v(1));
        }
        let code = a.mimg(op, dmask, 10, 1, sampler).sopp(SoppOp::SWaitcnt).store(10).done()?;
        let o = lift_ok(name, &code, &c)?;
        assert_eq!((o.binding.images.len(), o.binding.samplers.len()), (1, usize::from(sampler)), "{name}");
    }
    Ok(())
}

/// Fix 10: `image_gather4*` lowers only on 2D and 2D-array images (`OpImageGather` takes 2D, Cube or Rect, and cube
/// sampling is not lifted); 1D, 1D-array and 3D gathers are refused.
#[test]
fn gather_dims() -> R {
    let mut c = config(Stage::Fragment, MaskWidth::Wave32, WaveStrategy::Native32);
    c.abi.lds_bytes = 0;
    for (dim, ok) in [(0, false), (1, true), (2, false), (4, false), (5, true)] {
        let mut a = Asm::default();
        a.load_input();
        for n in 2..7 {
            a.vop1(Vop1Op::VMovB32, n, v(1));
        }
        let code = a.mimg_dim(ImgOp::ImageGather4Lz, 0x1, 10, 1, true, dim).sopp(SoppOp::SWaitcnt).store(10).done()?;
        if ok {
            lift_ok(&format!("gather4_lz_dim{dim}"), &code, &c)?;
        } else {
            let e = lift_program(&code, &c);
            assert!(matches!(e, Err(LiftError::UnsupportedOp { .. })), "dim {dim}: {e:?}");
        }
    }
    Ok(())
}
