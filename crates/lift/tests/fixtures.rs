//! Wave-strategy, fail-closed, float-mode, graphics-stage, resource and determinism fixtures. Every module that lifts
//! is checked by `spirv-val`; rejections must be the exact typed error.

mod common;

use biscuit_lift::ir::{AtomicOp, Builtin, Function, ImgRes, IntCmp, IrOp, Res, Scalar, Terminator, Ty, Value};
use biscuit_lift::{
    ConstantPath, DescSource, HostFloatCaps, ImageDim, LiftConfig, LiftError, Module, Stage, WaveStrategy, compile_ir, lift_program,
};
use common::{Fx, R, cfg, count, has_mode, lift_ok, ops, validate};

const OP_CONSTANT: u16 = 43;
const OP_SELECT: u16 = 169;
const OP_BROADCAST: u16 = 337;
const OP_FORD_EQUAL: u16 = 180;
const OP_DECORATE: u16 = 71;
const DENORM_PRESERVE: u32 = 4459;
const DENORM_FTZ: u32 = 4460;
const SZ_INF_NAN: u32 = 4461;

/// `idx` = `None` reads the store index from push data (graphics Wave64 without `Native64` has no lane id).
fn straight_line(wave64: bool, idx: Option<Builtin>, float: IrOp) -> Function {
    let mut x = Fx::new(wave64);
    let lid = match idx {
        Some(b) => x.builtin(0, b),
        None => x.f.at(Function::ENTRY).op(IrOp::PushLoad(72), &[], Ty::U32),
    };
    let mut b = x.f.at(Function::ENTRY);
    let f = b.op(IrOp::ConvUToF, &[lid], Ty::F32);
    let k = b.f32(1.5e-39);
    let g = if float == IrOp::Rcp { b.op(float, &[f], Ty::F32) } else { b.op(float, &[f, k], Ty::F32) };
    let h = b.op(IrOp::Fma, &[g, g, f], Ty::F32);
    let i = b.op(IrOp::Bitcast, &[h], Ty::U32);
    let (s, m) = (b.u32(3), b.u32(0xFF));
    let j = b.bin(IrOp::Shl, lid, s);
    let j = b.bin(IrOp::Xor, j, i);
    let j = b.bin(IrOp::And, j, m);
    let j = b.op(IrOp::BitCount, &[j], Ty::U32);
    let j = b.bin(IrOp::IAdd, j, i);
    x.store_out(0, lid, j);
    x.f
}

#[test]
fn straight_line_alu() -> R {
    lift_ok(
        "alu32",
        straight_line(false, Some(Builtin::GuestLocalId(0)), IrOp::FMul),
        &cfg(false, WaveStrategy::Native32, 32),
    )?;
    Ok(())
}

/// Ballot, readlane, readfirstlane, mbcnt, permlane, bpermute and LDS store / atomic / load across barriers.
fn wave_ops(wave64: bool) -> Function {
    let mut x = Fx::new(wave64);
    let lid = x.builtin(0, Builtin::GuestLaneId);
    let gid = x.builtin(0, Builtin::GuestLocalId(0));
    let act = x.active(0);
    let (exec, mask, mint) = (x.exec, x.mask, x.mint);
    let mut b = x.f.at(Function::ENTRY);
    let (one, three, seven, four) = (b.u32(1), b.u32(3), b.u32(7), b.u32(4));
    let odd = b.bin(IrOp::And, lid, one);
    let z = b.u32(0);
    let even = b.icmp(IntCmp::Eq, odd, z);
    let p = b.op(IrOp::LogicalAnd, &[even, act], Ty::Bool);
    let bal = b.op(IrOp::Ballot, &[p], mask);
    let bi = b.op(IrOp::Bitcast, &[bal], mint);
    let (lo, hi) =
        if wave64 { (b.op(IrOp::U64Lo, &[bi], Ty::U32), b.op(IrOp::U64Hi, &[bi], Ty::U32)) } else { (bi, z) };
    let x3 = b.bin(IrOp::IMul, lid, three);
    let lane5 = b.u32(5);
    let rl = b.op(IrOp::Readlane, &[x3, lane5], Ty::U32);
    let x7 = b.bin(IrOp::IAdd, lid, seven);
    let e = b.load(exec);
    let rf = b.op(IrOp::Readfirstlane, &[x7, e], Ty::U32);
    let mut mb = b.op(IrOp::Mbcnt { hi: false }, &[lo, z], Ty::U32);
    if wave64 {
        mb = b.op(IrOp::Mbcnt { hi: true }, &[hi, mb], Ty::U32);
    }
    let (s0, s1) = (b.u32(0x7654_3210), b.u32(0xFEDC_BA98));
    let pl = b.op(IrOp::Permlane { x16: false }, &[lid, s0, s1], Ty::U32);
    let plx = b.op(IrOp::Permlane { x16: true }, &[lid, s0, s1], Ty::U32);
    let nxt = b.bin(IrOp::IAdd, lid, one);
    let addr = b.bin(IrOp::IMul, nxt, four);
    let ten = b.u32(10);
    let data = b.bin(IrOp::IMul, lid, ten);
    let bp = b.op(IrOp::Bpermute, &[addr, data], Ty::U32);
    let slot = b.u32(if wave64 { 63 } else { 31 });
    let mine = b.bin(IrOp::And, gid, slot);
    let la = b.bin(IrOp::IMul, mine, four);
    b.void(IrOp::LdsStore, &[la, bp, act]);
    b.void(IrOp::Barrier, &[]);
    let counter = b.u32(252);
    let old = b.op(IrOp::LdsAtomic(AtomicOp::Add), &[counter, one, act], Ty::U32);
    b.void(IrOp::Barrier, &[]);
    let other = b.bin(IrOp::IAdd, mine, one);
    let other = b.bin(IrOp::And, other, slot);
    let oa = b.bin(IrOp::IMul, other, four);
    let ld = b.op(IrOp::LdsLoad, &[oa, act], Ty::U32);
    let mut sum = rl;
    for v in [rf, mb, pl, plx, ld, old, lo, hi] {
        sum = b.bin(IrOp::IAdd, sum, v);
    }
    x.store_out(0, gid, sum);
    x.f
}

#[test]
fn wave_strategies() -> R {
    // Subgroup ops after EXEC-predicated memory splits: the module declares subgroup-uniform control flow, or the
    // lift fails closed when the host lacks `shaderSubgroupUniformControlFlow`. The last guest wave is partial (96 and
    // 48 items), so its launch mask is not the all-ones constant and the predicates stay.
    const SUBGROUP_UNIFORM_CF: u32 = 4421;
    let mut no_ucf = cfg(true, WaveStrategy::Native64, 96);
    no_ucf.host.subgroup_uniform_control_flow = false;
    let e = compile_ir(&Module { func: wave_ops(true) }, &no_ucf);
    assert_eq!(e, Err(LiftError::UnsupportedOp { offset: 0, op: "subgroup uniform control flow" }));
    let n32 = lift_ok("wave_native32", wave_ops(false), &cfg(false, WaveStrategy::Native32, 48))?;
    assert!(has_mode(&n32.spirv, SUBGROUP_UNIFORM_CF));
    // Barriers carry UniformMemory | WorkgroupMemory | AcquireRelease (0x148).
    let barrier_sem: Vec<u32> = ops(&n32.spirv).iter().filter(|(o, _)| *o == 224).map(|(_, a)| a[2]).collect();
    let consts = ops(&n32.spirv);
    for id in barrier_sem {
        assert!(consts.iter().any(|(o, a)| *o == OP_CONSTANT && a[1] == id && a[2] == 0x148), "barrier semantics");
    }
    assert_eq!((n32.binding.required_subgroup_size, n32.binding.local_size), (Some(32), [64, 1, 1]));
    let n64 = lift_ok("wave_native64", wave_ops(true), &cfg(true, WaveStrategy::Native64, 128))?;
    assert_eq!((n64.binding.required_subgroup_size, n64.binding.local_size), (Some(64), [128, 1, 1]));
    let p = lift_ok("wave_paired64", wave_ops(true), &cfg(true, WaveStrategy::Paired64, 128))?;
    assert_eq!(
        (p.binding.required_subgroup_size, p.binding.local_size, p.binding.full_subgroups),
        (Some(32), [64, 1, 1], true)
    );
    // N % 64 == 32: the second guest wave runs one live half; lanes past N start with EXEC = 0.
    let p96 = lift_ok("wave_paired64_n96", wave_ops(true), &cfg(true, WaveStrategy::Paired64, 96))?;
    assert_eq!(p96.binding.local_size, [64, 1, 1]);
    Ok(())
}

/// `v_readlane(lid * 3, 64)`: RDNA2 wraps the lane to `64 & 63 = 0`, so the read is lane 0 of half 0.
#[test]
fn readlane_lane_wraps() -> R {
    for (name, strategy, sub) in [("paired64", WaveStrategy::Paired64, 32), ("native64", WaveStrategy::Native64, 64)] {
        let mut x = Fx::new(true);
        let lid = x.builtin(0, Builtin::GuestLaneId);
        let gid = x.builtin(0, Builtin::GuestLocalId(0));
        let mut b = x.f.at(Function::ENTRY);
        let (three, k64) = (b.u32(3), b.u32(64));
        let v = b.bin(IrOp::IMul, lid, three);
        let r = b.op(IrOp::Readlane, &[v, k64], Ty::U32);
        x.store_out(0, gid, r);
        let o = lift_ok(&format!("readlane_wrap_{name}"), x.f, &cfg(true, strategy, 128))?;
        let words = ops(&o.spirv);
        let consts: Vec<(u32, u32)> =
            words.iter().filter(|(op, a)| *op == OP_CONSTANT && a.len() == 3).map(|(_, a)| (a[1], a[2])).collect();
        let bcast: Vec<u32> = words.iter().filter(|(op, _)| *op == OP_BROADCAST).map(|(_, a)| a[4]).collect();
        assert!(!bcast.is_empty(), "{name}: no OpGroupNonUniformBroadcast");
        // Lane 64 folds to the literal id 0 (`OpConstant`, no `subgroupBroadcastDynamicId` needed).
        for lane in bcast {
            let k = consts.iter().find(|(id, _)| *id == lane).map(|c| c.1);
            assert_eq!(k, Some(0), "{name}: broadcast id is not the literal 0 (< {sub})");
        }
    }
    Ok(())
}

/// A dynamically uniform readlane id without `subgroupBroadcastDynamicId` lowers to `OpGroupNonUniformShuffle`, so
/// VUID-RuntimeSpirv-None-06277 cannot fire; with the feature it stays a broadcast.
#[test]
fn readlane_dynamic_id_without_feature() -> R {
    const OP_SHUFFLE: u16 = 345;
    for (strategy, dynamic) in [(WaveStrategy::Paired64, false), (WaveStrategy::Native64, false), (WaveStrategy::Native64, true)] {
        let mut x = Fx::new(true);
        let lid = x.builtin(0, Builtin::GuestLaneId);
        let gid = x.builtin(0, Builtin::GuestLocalId(0));
        let mut b = x.f.at(Function::ENTRY);
        let lane = b.op(IrOp::PushLoad(72), &[], Ty::U32);
        let r = b.op(IrOp::Readlane, &[lid, lane], Ty::U32);
        x.store_out(0, gid, r);
        let mut c = cfg(true, strategy, 128);
        c.host.subgroup_broadcast_dynamic_id = dynamic;
        let o = lift_ok(&format!("readlane_dyn_{strategy:?}_{dynamic}"), x.f, &c)?;
        assert_eq!(count(&o.spirv, OP_BROADCAST) > 0, dynamic, "{strategy:?}");
        assert_eq!(count(&o.spirv, OP_SHUFFLE) > 0, !dynamic, "{strategy:?}");
    }
    Ok(())
}

/// Graphics launch mask (spec 15 §3): a pixel shader is one lane of an unknown wave whatever the strategy, so
/// `s_bcnt1_b64 exec` is refused instead of answering 64; a vertex shader is lane 0 of a one-vertex wave, so its mask
/// is the number 1 and the count is exact. No graphics stage uses host subgroups.
#[test]
fn graphics_exec_mask() -> R {
    for (stage, strategy, ok) in [
        (Stage::Vertex, WaveStrategy::Native64, true),
        (Stage::Fragment, WaveStrategy::Native64, false),
        (Stage::Fragment, WaveStrategy::Paired64, false),
    ] {
        let mut c = cfg(true, strategy, 64);
        c.stage = stage;
        c.abi.lds_bytes = 0;
        let mut x = Fx::new(true);
        let exec = x.exec;
        let mut b = x.f.at(Function::ENTRY);
        let idx = b.op(IrOp::PushLoad(72), &[], Ty::U32);
        let e = b.load(exec);
        let e = b.op(IrOp::Bitcast, &[e], Ty::U64);
        let n = b.op(IrOp::BitCount, &[e], Ty::U32);
        x.store_out(0, idx, n);
        if ok {
            let o = lift_ok("graphics_exec_vertex", x.f, &c)?;
            assert_eq!(count(&o.spirv, 339), 0, "OpGroupNonUniformBallot in a graphics stage");
            assert_eq!(o.binding.required_subgroup_size, None);
        } else {
            let e = compile_ir(&Module { func: x.f }, &c);
            assert!(matches!(e, Err(LiftError::UnsupportedGraphicsWaveOp { op: "exec mask", .. })), "{e:?}");
        }
    }
    Ok(())
}

#[test]
fn paired_partial_wave_cross_lane_rejected() {
    let e = compile_ir(&Module { func: wave_ops(true) }, &cfg(true, WaveStrategy::Paired64, 70));
    assert!(e.is_err(), "N % 64 = 6 with cross-lane ops must be refused: {e:?}");
    let ok = compile_ir(
        &Module { func: straight_line(true, Some(Builtin::GuestLocalId(0)), IrOp::FMul) },
        &cfg(true, WaveStrategy::Paired64, 70),
    );
    assert!(ok.is_ok(), "{ok:?}");
}

/// A barrier loop under `Paired64`: a workgroup-uniform trip count lifts (P1-2), a wave-dependent one is refused.
#[test]
fn paired_barrier_loop() -> R {
    for wave_dependent in [false, true] {
        let mut x = Fx::new(true);
        let i = x.sgpr(0);
        let [h, out] = [x.f.add_block(), x.f.add_block()];
        let mut b = x.f.at(Function::ENTRY);
        let z = b.u32(0);
        b.store(i, z);
        b.term(Terminator::Branch(h));
        let lim = if wave_dependent { x.builtin(h.index(), Builtin::GuestWaveId) } else { x.f.at(h).u32(4) };
        let mut b = x.f.at(h);
        b.void(IrOp::Barrier, &[]);
        let (v, one) = (b.load(i), b.u32(1));
        let s = b.bin(IrOp::IAdd, v, one);
        b.store(i, s);
        let c = b.icmp(IntCmp::ULt, s, lim);
        b.term(Terminator::CondBranch { cond: c, t: h, f: out });
        if wave_dependent {
            let e = compile_ir(&Module { func: x.f }, &cfg(true, WaveStrategy::Paired64, 128));
            assert!(matches!(e, Err(LiftError::PairedBarrier { .. })), "{e:?}");
        } else {
            lift_ok("barrier_loop_paired64", x.f.clone(), &cfg(true, WaveStrategy::Paired64, 64))?;
            lift_ok("barrier_loop_native64", x.f, &cfg(true, WaveStrategy::Native64, 64))?;
        }
    }
    Ok(())
}

#[test]
fn graphics_wave64_cross_lane_rejected() {
    let mut c = cfg(true, WaveStrategy::Paired64, 64);
    c.stage = Stage::Fragment;
    c.abi.lds_bytes = 0;
    let mut x = Fx::new(true);
    let lid = x.builtin(0, Builtin::GuestLaneId);
    let act = x.active(0);
    let mask = x.mask;
    let bal = x.f.at(Function::ENTRY).op(IrOp::Ballot, &[act], mask);
    let bi = x.f.at(Function::ENTRY).op(IrOp::Bitcast, &[bal], Ty::U64);
    let lo = x.f.at(Function::ENTRY).op(IrOp::U64Lo, &[bi], Ty::U32);
    x.store_out(0, lid, lo);
    let e = compile_ir(&Module { func: x.f }, &c);
    assert!(matches!(e, Err(LiftError::UnsupportedGraphicsWaveOp { .. })), "{e:?}");
}

#[test]
fn paired_shadow_budget_rejected() {
    let mut x = Fx::new(true);
    let lid = x.builtin(0, Builtin::GuestLocalId(0));
    let next = x.f.add_block();
    x.f.at(Function::ENTRY).term(Terminator::Branch(next));
    let vars: Vec<_> = (0..130u8).map(|n| x.vgpr(n)).collect();
    for (k, v) in vars.iter().enumerate() {
        let mut b = x.f.at(Function::ENTRY);
        let c = b.u32(k as u32);
        let s = b.bin(IrOp::IAdd, lid, c);
        b.store(*v, s);
    }
    let mut b = x.f.at(next);
    let mut sum = b.u32(0);
    for v in &vars {
        let l = b.load(*v);
        sum = b.bin(IrOp::Xor, sum, l);
    }
    x.store_out(next.index(), lid, sum);
    let e = compile_ir(&Module { func: x.f.clone() }, &cfg(true, WaveStrategy::Paired64, 64));
    assert!(matches!(e, Err(LiftError::ShadowBudget { live }) if live > 128), "{e:?}");
    assert!(compile_ir(&Module { func: x.f }, &cfg(true, WaveStrategy::Native64, 64)).is_ok());
}

/// Measured caps [M] of the two dev-machine GPUs.
const RDNA2: HostFloatCaps = HostFloatCaps {
    denorm_preserve_f32: true,
    denorm_flush_to_zero_f32: true,
    signed_zero_inf_nan_preserve_f32: true,
    subgroup_uniform_control_flow: true,
    subgroup_broadcast_dynamic_id: true,
    shader_fma_f32: false,
};
const RTX5070: HostFloatCaps = HostFloatCaps {
    denorm_preserve_f32: false,
    denorm_flush_to_zero_f32: false,
    signed_zero_inf_nan_preserve_f32: true,
    subgroup_uniform_control_flow: true,
    subgroup_broadcast_dynamic_id: true,
    shader_fma_f32: true,
};

fn fcfg(host: HostFloatCaps, denorm32: u8) -> LiftConfig {
    let mut c = cfg(false, WaveStrategy::Native32, 32);
    c.host = host;
    c.float.denorm32 = denorm32;
    c
}

#[test]
fn denorm_static_modes() -> R {
    let f = || straight_line(false, Some(Builtin::GuestLocalId(0)), IrOp::FMul);
    let p = lift_ok("denorm_rdna2_preserve", f(), &fcfg(RDNA2, 3))?;
    assert!(has_mode(&p.spirv, DENORM_PRESERVE) && !has_mode(&p.spirv, DENORM_FTZ) && has_mode(&p.spirv, SZ_INF_NAN));
    assert!(!p.binding.float.host_divergent && !p.binding.float.software_flush);
    assert!(count(&p.spirv, OP_DECORATE) > 0, "NoContraction decorations expected");
    let z = lift_ok("denorm_rdna2_ftz", f(), &fcfg(RDNA2, 0))?;
    assert!(has_mode(&z.spirv, DENORM_FTZ) && !has_mode(&z.spirv, DENORM_PRESERVE));
    for d in [0, 3] {
        let r = lift_ok("denorm_rtx5070", f(), &fcfg(RTX5070, d))?;
        assert!(!has_mode(&r.spirv, DENORM_PRESERVE) && !has_mode(&r.spirv, DENORM_FTZ), "no denorm mode on RTX 5070");
        // d32 = 0 falls back to software FTZ (explicit flushes, exact); d32 = 3 stays host-divergent.
        assert_eq!(r.binding.float.host_divergent, d == 3);
        assert_eq!(r.binding.float.software_flush, d == 0);
        assert_eq!(count(&r.spirv, OP_SELECT) > 0, d == 0);
    }
    Ok(())
}

#[test]
fn denorm_software_flush() -> R {
    let f = || straight_line(false, Some(Builtin::GuestLocalId(0)), IrOp::FMul);
    let mixed = lift_ok("denorm_mixed_flush_out", f(), &fcfg(RDNA2, 1))?;
    assert!(mixed.binding.float.software_flush && count(&mixed.spirv, OP_SELECT) > 0);
    // Mid-shader mode change.
    let mut g = f();
    g.blocks[0]
        .insts
        .insert(3, biscuit_lift::ir::Inst { result: None, op: IrOp::SetFloatMode(0), args: vec![], offset: 4 });
    let dynm = lift_ok("denorm_mid_shader", g, &fcfg(RTX5070, 3))?;
    assert!(dynm.binding.float.software_flush && count(&dynm.spirv, OP_SELECT) > 0);
    // Transcendentals flush in and out regardless of the mode.
    let t =
        lift_ok("denorm_forced_rcp", straight_line(false, Some(Builtin::GuestLocalId(0)), IrOp::Rcp), &fcfg(RDNA2, 3))?;
    assert!(!t.binding.float.software_flush && count(&t.spirv, OP_SELECT) >= 2);
    // Legacy multiply: zero wins.
    let l = lift_ok(
        "denorm_mul_legacy",
        straight_line(false, Some(Builtin::GuestLocalId(0)), IrOp::MulLegacy),
        &fcfg(RDNA2, 3),
    )?;
    assert!(count(&l.spirv, OP_FORD_EQUAL) >= 2 && count(&l.spirv, OP_SELECT) >= 1);
    Ok(())
}

/// Result ids of every `OpSelect` (the shape of an explicit flush).
fn selects(words: &[u32]) -> Vec<u32> {
    ops(words).iter().filter(|(o, _)| *o == OP_SELECT).map(|(_, a)| a[1]).collect()
}

/// d32 = 0 flushes inputs explicitly even under the host FTZ mode: both operands of the legacy multiply's zero test
/// are flushed values, so `subnormal * inf` is `+0`, not NaN.
#[test]
fn denorm_input_flush_under_host_ftz() -> R {
    let mut x = Fx::new(false);
    let lid = x.builtin(0, Builtin::GuestLocalId(0));
    let mut b = x.f.at(Function::ENTRY);
    let (sub, inf) = (b.cnst(Ty::F32, 1), b.f32(f32::INFINITY));
    let f = b.op(IrOp::ConvUToF, &[lid], Ty::F32);
    let a = b.bin(IrOp::FMul, sub, f);
    let m = b.op(IrOp::MulLegacy, &[a, inf], Ty::F32);
    let m = b.op(IrOp::Bitcast, &[m], Ty::U32);
    x.store_out(0, lid, m);
    let o = lift_ok("denorm_legacy_input_ftz", x.f, &fcfg(RDNA2, 0))?;
    assert!(has_mode(&o.spirv, DENORM_FTZ) && o.binding.float.software_flush);
    let sel = selects(&o.spirv);
    let cmps: Vec<(u32, u32)> =
        ops(&o.spirv).iter().filter(|(op, _)| *op == OP_FORD_EQUAL).map(|(_, a)| (a[2], a[3])).collect();
    assert_eq!(cmps.len(), 2, "zero-wins test operands");
    // `a` (a product) must be flushed; the constant infinity flushes to itself.
    assert!(cmps.iter().any(|(l, _)| sel.contains(l)), "unflushed zero-wins operand: {cmps:?}");
    Ok(())
}

/// `FConvert` F64 -> F32 flushes its output when the guest flushes outputs; F32 -> F64 flushes its input.
#[test]
fn denorm_fconvert_flush() -> R {
    const OP_FCONVERT: u16 = 115;
    for (to_f32, d32) in [(true, 1), (false, 2)] {
        let mut x = Fx::new(false);
        let lid = x.builtin(0, Builtin::GuestLocalId(0));
        let mut b = x.f.at(Function::ENTRY);
        let (src_ty, dst_ty) = if to_f32 { (Ty::F64, Ty::F32) } else { (Ty::F32, Ty::F64) };
        let f = b.op(IrOp::ConvUToF, &[lid], src_ty);
        let c = b.op(IrOp::FConvert, &[f], dst_ty);
        let c = if to_f32 { b.op(IrOp::Bitcast, &[c], Ty::U32) } else { b.op(IrOp::ConvFToU, &[c], Ty::U32) };
        x.store_out(0, lid, c);
        let o = lift_ok(&format!("denorm_fconvert_{to_f32}"), x.f, &fcfg(RDNA2, d32))?;
        let conv = ops(&o.spirv).iter().find(|(op, _)| *op == OP_FCONVERT).map(|(_, a)| (a[1], a[2]));
        let (res, arg) = conv.ok_or("no OpFConvert")?;
        let sel_args: Vec<u32> = ops(&o.spirv).iter().filter(|(op, _)| *op == OP_SELECT).map(|(_, a)| a[4]).collect();
        if to_f32 {
            assert!(sel_args.contains(&res), "F64 -> F32 result not flushed");
        } else {
            assert!(selects(&o.spirv).contains(&arg), "F32 -> F64 input not flushed");
        }
    }
    Ok(())
}

#[test]
fn graphics_stages() -> R {
    for stage in [Stage::Vertex, Stage::Fragment, Stage::Geometry, Stage::TessControl, Stage::TessEval, Stage::Mesh] {
        for (wave64, strategy) in
            [(false, WaveStrategy::Native32), (true, WaveStrategy::Native64), (true, WaveStrategy::Paired64)]
        {
            let mut c = cfg(wave64, strategy, 32);
            c.stage = stage;
            c.abi.lds_bytes = 0;
            // One guest lane per invocation: only lane 0 of a one-vertex wave knows its lane index (spec 15 §3).
            let lane0 = matches!(stage, Stage::Vertex | Stage::TessEval);
            let mesh_lane = stage == Stage::Mesh && strategy != WaveStrategy::Paired64;
            let idx = (lane0 || mesh_lane).then_some(Builtin::GuestLaneId);
            let o = lift_ok(&format!("{stage:?}_{strategy:?}"), straight_line(wave64, idx, IrOp::FMul), &c)?;
            if stage.is_graphics() {
                assert_eq!(o.binding.required_subgroup_size, None, "{stage:?} {strategy:?}");
                let e = compile_ir(&Module { func: straight_line(wave64, Some(Builtin::GuestLaneId), IrOp::FMul) }, &c);
                assert_eq!(e.is_ok(), lane0, "{stage:?} {strategy:?}: {e:?}");
            }
        }
    }
    Ok(())
}

/// Constant bank (SMEM), storage buffer, storage image and sampled image through every constant path.
fn resources() -> Function {
    let mut x = Fx::new(false);
    let lid = x.builtin(0, Builtin::GuestLocalId(0));
    let act = x.active(0);
    let mut b = x.f.at(Function::ENTRY);
    let base = b.op(IrOp::BankAddress(0), &[], Ty::U64);
    let (k32, k0, four) = (b.u32(32), b.u32(0), b.u32(4));
    let desc = b.op(IrOp::ScalarLoad, &[base, k32], Ty::U32);
    let scale = b.op(IrOp::ScalarLoad, &[base, k0], Ty::U32);
    let off = b.bin(IrOp::IMul, lid, four);
    let v = b.op(IrOp::BufferLoad(Res::UNRESOLVED), &[desc, off, act], Ty::U32);
    let v = b.bin(IrOp::IMul, v, scale);
    b.void(IrOp::BufferStore(Res::UNRESOLVED), &[desc, off, v, act]);
    let img = b.op(IrOp::PushLoad(0), &[], Ty::U32);
    let smp = b.op(IrOp::PushLoad(4), &[], Ty::U32);
    let coord = b.op(IrOp::Construct, &[lid, k0], Ty::Vec2(Scalar::U32));
    let ir = ImgRes::pending(1, ImageDim::D2);
    let t = b.op(IrOp::ImageLoad(ir), &[img, coord, act], Ty::Vec4(Scalar::U32));
    let t0 = b.op(IrOp::Extract(0), &[t], Ty::U32);
    let data = b.op(IrOp::Construct, &[t0, v, v, v], Ty::Vec4(Scalar::U32));
    b.void(IrOp::ImageStore(ir), &[img, coord, data, act]);
    let tex = b.op(IrOp::PushLoad(8), &[], Ty::U32);
    let fx = b.op(IrOp::ConvUToF, &[lid], Ty::F32);
    let fc = b.op(IrOp::Construct, &[fx, fx], Ty::Vec2(Scalar::F32));
    let lod = b.f32(0.0);
    let s = b.op(IrOp::ImageSample(ir), &[tex, smp, fc, lod, act], Ty::Vec4(Scalar::F32));
    let s0 = b.op(IrOp::Extract(0), &[s], Ty::F32);
    let s0 = b.op(IrOp::Bitcast, &[s0], Ty::U32);
    x.store_out(0, lid, s0);
    x.f
}

#[test]
fn resource_paths() -> R {
    for path in [ConstantPath::HeapPushAddress, ConstantPath::PushUbo, ConstantPath::Bda] {
        let mut c = cfg(false, WaveStrategy::Native32, 32);
        c.push.path = path;
        let o = lift_ok(&format!("resources_{path:?}"), resources(), &c)?;
        assert_eq!((o.binding.buffers.len(), o.binding.images.len(), o.binding.samplers.len()), (1, 2, 1));
        assert_eq!(o.binding.banks.len(), 1);
    }
    Ok(())
}

/// A BDA access through `Select(cond, a, b)`: both arms are declared roots (I3); an undef arm contributes nothing.
fn bda_select(undef_a: bool) -> Function {
    let mut x = Fx::new(false);
    let lid = x.builtin(0, Builtin::GuestLocalId(0));
    let act = x.active(0);
    let mut b = x.f.at(Function::ENTRY);
    let pa = if undef_a { b.op(IrOp::Undef, &[], Ty::U64) } else { b.op(IrOp::PushLoad(80), &[], Ty::U64) };
    let pb = b.op(IrOp::PushLoad(88), &[], Ty::U64);
    let (one, z, four) = (b.u32(1), b.u32(0), b.u32(4));
    let odd = b.bin(IrOp::And, lid, one);
    let even = b.icmp(IntCmp::Eq, odd, z);
    let sel = b.op(IrOp::Select, &[even, pa, pb], Ty::U64);
    let off = b.bin(IrOp::IMul, lid, four);
    let off = b.op(IrOp::UConvert, &[off], Ty::U64);
    let addr = b.bin(IrOp::IAdd, sel, off);
    let v = b.op(IrOp::BdaLoad, &[addr, act], Ty::U32);
    b.void(IrOp::BdaStore, &[addr, v, act]);
    x.store_out(0, lid, v);
    x.f
}

#[test]
fn bda_select_roots() -> R {
    let c = cfg(false, WaveStrategy::Native32, 32);
    let o = lift_ok("bda_select", bda_select(false), &c)?;
    let has = |o: &biscuit_lift::LiftOutput, offset| {
        o.binding.bda.iter().any(|r| r.source == DescSource::Push { offset } && r.writable)
    };
    assert!(has(&o, 80) && has(&o, 88) && has(&o, 64), "{:?}", o.binding.bda);
    assert_eq!(o.binding.bda.len(), 3);
    let o = lift_ok("bda_select_undef", bda_select(true), &c)?;
    assert!(has(&o, 88) && has(&o, 64), "{:?}", o.binding.bda);
    assert_eq!(o.binding.bda.len(), 2);
    // Device-address loads and stores are `Aligned 4 | NonPrivatePointer` (Vulkan memory model).
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    let mem: Vec<u32> = ops(&o.spirv)
        .iter()
        .filter_map(|(op, a)| match *op {
            OP_LOAD if a.len() == 5 => Some(a[3]),
            OP_STORE if a.len() == 4 => Some(a[2]),
            _ => None,
        })
        .collect();
    assert!(mem.len() >= 3 && mem.iter().all(|m| *m == 0x22), "{mem:x?}");
    Ok(())
}

/// `VK_KHR_shader_fma` hosts get `OpFmaKHR`; others `GLSL.std.450 Fma` marked `NoContraction`.
#[test]
fn fma_paths() -> R {
    const OP_FMA_KHR: u16 = 4427;
    const CAP_FMA_KHR: u32 = 6030;
    let f = || straight_line(false, Some(Builtin::GuestLocalId(0)), IrOp::FMul);
    let rtx = lift_ok("fma_khr", f(), &fcfg(RTX5070, 3))?;
    assert!(count(&rtx.spirv, OP_FMA_KHR) == 1);
    assert!(ops(&rtx.spirv).iter().any(|(o, a)| *o == 17 && a[0] == CAP_FMA_KHR));
    let amd = lift_ok("fma_glsl", f(), &fcfg(RDNA2, 3))?;
    assert_eq!(count(&amd.spirv, OP_FMA_KHR), 0);
    let fma: Vec<u32> =
        ops(&amd.spirv).iter().filter(|(o, a)| *o == 12 && a.get(3) == Some(&50)).map(|(_, a)| a[1]).collect();
    assert_eq!(fma.len(), 1);
    assert!(ops(&amd.spirv).iter().any(|(o, a)| *o == OP_DECORATE && a[0] == fma[0] && a[1] == 42), "NoContraction");
    Ok(())
}

/// The PC-relative code table is one `OpConstantComposite`: 65 532 words fit its 16-bit word count, one more fails.
#[test]
fn code_table_word_limit() -> R {
    for (words, ok) in [(65_532usize, true), (65_533, false)] {
        let mut x = Fx::new(false);
        let lid = x.builtin(0, Builtin::GuestLocalId(0));
        let mut b = x.f.at(Function::ENTRY);
        let four = b.u32(4);
        let off = b.bin(IrOp::IMul, lid, four);
        let v = b.op(IrOp::CodeLoad, &[off], Ty::U32);
        x.store_out(0, lid, v);
        x.f.code = vec![0x5A5A_0000; words].into();
        if ok {
            lift_ok("code_table_max", x.f, &cfg(false, WaveStrategy::Native32, 32))?;
        } else {
            let e = compile_ir(&Module { func: x.f }, &cfg(false, WaveStrategy::Native32, 32));
            assert_eq!(e, Err(LiftError::UnsupportedOp { offset: 0, op: "code table exceeds SPIR-V word limit" }));
        }
    }
    Ok(())
}

/// Fail-closed address discovery: a select with one rooted and one lane-computed arm, a 64-bit pointer whose high
/// dword is not the partner of its low dword, and an address chain past the traversal budget.
#[test]
fn bda_unresolved_fails_closed() -> R {
    let shapes: [fn(&mut biscuit_lift::ir::Builder<'_>, Value) -> Value; 3] = [
        |b, lid| {
            let (root, one, z) = (b.op(IrOp::PushLoad(80), &[], Ty::U64), b.u32(1), b.u32(0));
            let odd = b.bin(IrOp::And, lid, one);
            let even = b.icmp(IntCmp::Eq, odd, z);
            let wild = b.op(IrOp::UConvert, &[lid], Ty::U64);
            b.op(IrOp::Select, &[even, root, wild], Ty::U64)
        },
        |b, _| {
            let (lo, hi) = (b.op(IrOp::PushLoad(80), &[], Ty::U32), b.op(IrOp::PushLoad(96), &[], Ty::U32));
            b.op(IrOp::MakeU64, &[lo, hi], Ty::U64)
        },
        |b, _| {
            let mut a = b.op(IrOp::PushLoad(80), &[], Ty::U64);
            let four = b.cnst(Ty::U64, 4);
            for _ in 0..70 {
                a = b.bin(IrOp::IAdd, a, four);
            }
            a
        },
    ];
    for (i, shape) in shapes.into_iter().enumerate() {
        let mut x = Fx::new(false);
        let lid = x.builtin(0, Builtin::GuestLocalId(0));
        let act = x.active(0);
        let mut b = x.f.at(Function::ENTRY);
        let addr = shape(&mut b, lid);
        let v = b.op(IrOp::BdaLoad, &[addr, act], Ty::U32);
        x.store_out(0, lid, v);
        let e = compile_ir(&Module { func: x.f }, &cfg(false, WaveStrategy::Native32, 32));
        assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "shape {i}: {e:?}");
    }
    // An EXEC-predicated write under the access's own EXEC: the kept (unrooted) value is never dereferenced.
    let mut x = Fx::new(false);
    let lid = x.builtin(0, Builtin::GuestLocalId(0));
    let act = x.active(0);
    let mut b = x.f.at(Function::ENTRY);
    let (root, wild) = (b.op(IrOp::PushLoad(80), &[], Ty::U64), b.op(IrOp::UConvert, &[lid], Ty::U64));
    let addr = b.op(IrOp::Select, &[act, root, wild], Ty::U64);
    let v = b.op(IrOp::BdaLoad, &[addr, act], Ty::U32);
    x.store_out(0, lid, v);
    let o = compile_ir(&Module { func: x.f }, &cfg(false, WaveStrategy::Native32, 32))?;
    validate("bda_predicated_select", &o.spirv)
}

/// `v_writelane` lane 0, then lane 64 (= 0 on Wave64), then `v_readlane` lane 0: the second write wins.
#[test]
fn read_lane_elimination_wraps_lanes() -> R {
    let mut x = Fx::new(true);
    let lid = x.builtin(0, Builtin::GuestLaneId);
    let gid = x.builtin(0, Builtin::GuestLocalId(0));
    let mut b = x.f.at(Function::ENTRY);
    let (k0, k64, first, second) = (b.u32(0), b.u32(64), b.u32(0x1111), b.u32(0x2222));
    let w = b.op(IrOp::Writelane, &[lid, first, k0], Ty::U32);
    let w = b.op(IrOp::Writelane, &[w, second, k64], Ty::U32);
    let r = b.op(IrOp::Readlane, &[w, k0], Ty::U32);
    x.store_out(0, gid, r);
    let o = lift_ok("readlane_elim_wrap", x.f, &cfg(true, WaveStrategy::Native64, 64))?;
    let consts: Vec<u32> = ops(&o.spirv).iter().filter(|(op, a)| *op == OP_CONSTANT && a.len() == 3).map(|(_, a)| a[2]).collect();
    assert!(consts.contains(&0x2222) && !consts.contains(&0x1111), "{consts:x?}");
    assert_eq!(count(&o.spirv, OP_BROADCAST), 0);
    Ok(())
}

/// A branch on `Undef == 0` (an undeclared SGPR compared before the branch) is refused, not taken either way.
#[test]
fn undef_branch_taint_rejected() {
    let mut x = Fx::new(false);
    let lid = x.builtin(0, Builtin::GuestLocalId(0));
    let s = x.sgpr(5);
    let [t, join] = [x.f.add_block(), x.f.add_block()];
    let mut b = x.f.at(Function::ENTRY);
    let (u, z) = (b.load(s), b.u32(0));
    let c = b.icmp(IntCmp::Eq, u, z);
    b.term(Terminator::CondBranch { cond: c, t, f: join });
    x.f.at(t).term(Terminator::Branch(join));
    x.store_out(join.index(), lid, lid);
    let e = compile_ir(&Module { func: x.f }, &cfg(false, WaveStrategy::Native32, 32));
    assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{e:?}");
}

#[test]
fn deterministic_bytes() -> R {
    for c in [cfg(true, WaveStrategy::Paired64, 128), cfg(false, WaveStrategy::Native32, 64)] {
        let wave64 = c.strategy == WaveStrategy::Paired64;
        let a = compile_ir(&Module { func: wave_ops(wave64) }, &c)?;
        for _ in 0..3 {
            assert_eq!(a, compile_ir(&Module { func: wave_ops(wave64) }, &c)?);
        }
    }
    Ok(())
}

/// Machine code through the decoder: `s_waitcnt 0; s_barrier; s_nop 0; s_endpgm` lifts; behind
/// `s_cbranch_execz +2` the barrier no longer post-dominates the entry and is refused in every mode.
#[test]
fn lift_program_sopp() -> R {
    let code = [0xBF8C_0000, 0xBF8A_0000, 0xBF80_0000, 0xBF81_0000];
    let o = lift_program(&code, &cfg(false, WaveStrategy::Native32, 32))?;
    validate("sopp_program", &o.spirv)?;
    assert_eq!(o, lift_program(&code, &cfg(false, WaveStrategy::Native32, 32))?);
    let skip = [0xBF88_0002, 0xBF8C_0000, 0xBF8A_0000, 0xBF80_0000, 0xBF81_0000];
    for (wave64, strategy) in [(false, WaveStrategy::Native32), (true, WaveStrategy::Native64)] {
        let e = lift_program(&skip, &cfg(wave64, strategy, 64));
        assert!(matches!(e, Err(LiftError::DivergentBarrier { offset: 8 })), "{strategy:?}: {e:?}");
    }
    let e = lift_program(&skip, &cfg(true, WaveStrategy::Paired64, 64));
    assert!(matches!(e, Err(LiftError::PairedBarrier { .. })), "{e:?}");
    Ok(())
}

/// A barrier loop is accepted only while its trip count is workgroup-uniform (a wave-id-dependent exit is refused).
#[test]
fn native_barrier_loop_uniformity() -> R {
    for wave_dependent in [false, true] {
        let mut x = Fx::new(true);
        let i = x.sgpr(0);
        let [h, out] = [x.f.add_block(), x.f.add_block()];
        let mut b = x.f.at(Function::ENTRY);
        let z = b.u32(0);
        b.store(i, z);
        b.term(Terminator::Branch(h));
        let lim = if wave_dependent { x.builtin(h.index(), Builtin::GuestWaveId) } else { x.f.at(h).u32(4) };
        let mut b = x.f.at(h);
        b.void(IrOp::Barrier, &[]);
        let (v, one) = (b.load(i), b.u32(1));
        let s = b.bin(IrOp::IAdd, v, one);
        b.store(i, s);
        let c = b.icmp(IntCmp::ULt, s, lim);
        b.term(Terminator::CondBranch { cond: c, t: h, f: out });
        let e = compile_ir(&Module { func: x.f }, &cfg(true, WaveStrategy::Native64, 128));
        assert_eq!(matches!(e, Err(LiftError::DivergentBarrier { .. })), wave_dependent, "{e:?}");
    }
    Ok(())
}
