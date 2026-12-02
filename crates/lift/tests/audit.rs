//! Slice 4.5 audit regressions on hand-built IR: image sampled types, dims, sample / gather / query emission, BDA
//! provenance (`allow_unrooted_bda`, dynamic constant-bank V#s, multi-dword descriptors), software-FTZ flush dedup and
//! mesh / task stages. Every module that lifts is checked by `spirv-val`.

mod common;

use biscuit_lift::ir::{
    BlockId, Builtin, Function, ImgRes, IntCmp, IrOp, Res, SampleLod, SampleOp, Scalar, Terminator, Ty, Value,
};
use biscuit_lift::{
    DescSource, HostFloatCaps, ImageDim, ImageKind, ImageSampledType, LiftConfig, LiftError, MeshOutput, MeshTopology, Module,
    PushField, Stage, WINDOW_RECORD_BYTES, WaveStrategy, compile_ir,
};
use common::{Fx, R, cfg, count, has_mode, lift_ok, ops};

/// Push offset of the window record unrooted device addresses are rebased through.
const WINDOW: u32 = 200;

const OP_SELECT: u16 = 169;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_IMAGE: u16 = 25;
const OP_EMIT_MESH_TASKS: u16 = 5294;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_READ: u16 = 98;

fn fragment() -> LiftConfig {
    let mut c = cfg(false, WaveStrategy::Native32, 32);
    c.stage = Stage::Fragment;
    c.abi.lds_bytes = 0;
    c.target.geometry_shader = true;
    c
}

/// Storage images (float, uint-hinted 1D array, MSAA, cube), size queries and every sample / gather shape.
fn images() -> Function {
    images_under(false)
}

/// [`images`], every image op predicated on this lane's EXEC bit, or with `partial` on a non-constant predicate
/// (`push[72] != 1`) the emitter cannot fold to true.
fn images_under(partial: bool) -> Function {
    let mut x = Fx::new(false);
    let act = x.active(0);
    let mut b = x.f.at(Function::ENTRY);
    let idx = b.op(IrOp::PushLoad(72), &[], Ty::U32);
    let (k0, k1) = (b.u32(0), b.u32(1));
    let act = if partial { b.icmp(IntCmp::Ne, idx, k1) } else { act };
    let d = |b: &mut biscuit_lift::ir::Builder<'_>, off: u32| b.op(IrOp::PushLoad(off), &[], Ty::U32);
    let ir = |dim| ImgRes::pending(1, dim);
    let c2 = b.op(IrOp::Construct, &[idx, k0], Ty::Vec2(Scalar::U32));
    let c3 = b.op(IrOp::Construct, &[idx, k0, k1], Ty::Vec3(Scalar::U32));
    let mut acc: Vec<Value> = Vec::new();
    for (off, dim, coord) in [(0, ImageDim::D2, c2), (4, ImageDim::D1Array, c2), (8, ImageDim::D2Ms, c3), (12, ImageDim::D2Array, c3)] {
        let desc = d(&mut b, off);
        let t = b.op(IrOp::ImageLoad(ir(dim)), &[desc, coord, act], Ty::Vec4(Scalar::F32));
        acc.push(b.op(IrOp::Extract(0), &[t], Ty::F32));
        if dim == ImageDim::D2 {
            let data = b.op(IrOp::Construct, &[acc[0], acc[0], acc[0], acc[0]], Ty::Vec4(Scalar::F32));
            b.void(IrOp::ImageStore(ir(dim)), &[desc, coord, data, act]);
        }
    }
    let (tex, smp) = (d(&mut b, 16), d(&mut b, 24));
    let fx = b.op(IrOp::ConvUToF, &[idx], Ty::F32);
    let fc = b.op(IrOp::Construct, &[fx, fx], Ty::Vec2(Scalar::F32));
    let (half, zero) = (b.f32(0.5), b.f32(0.0));
    let q = b.op(IrOp::ImageQuery(ir(ImageDim::D2)), &[tex, k1, act], Ty::Vec4(Scalar::U32));
    let q = b.op(IrOp::Extract(0), &[q], Ty::U32);
    acc.push(b.op(IrOp::Bitcast, &[q], Ty::F32));
    let shapes: [(SampleLod, bool, Option<u8>, Vec<Value>); 6] = [
        (SampleLod::Implicit, false, None, vec![]),
        (SampleLod::Bias, false, None, vec![half]),
        (SampleLod::Grad, false, None, vec![fc, fc]),
        (SampleLod::Lod, true, None, vec![half, zero]),
        (SampleLod::Lod, false, Some(1), vec![]),
        (SampleLod::Lod, true, Some(0), vec![half]),
    ];
    for (lod, dref, gather, extra) in shapes {
        let mut args = vec![tex, smp, fc];
        args.extend(extra);
        args.push(act);
        let op = IrOp::ImageSampleOp(ir(ImageDim::D2), SampleOp { lod, dref, gather });
        let scalar = dref && gather.is_none();
        let s = b.op(op, &args, if scalar { Ty::F32 } else { Ty::Vec4(Scalar::F32) });
        acc.push(if scalar { s } else { b.op(IrOp::Extract(0), &[s], Ty::F32) });
    }
    let mut sum = acc[0];
    for v in &acc[1..] {
        sum = b.bin(IrOp::FAdd, sum, *v);
    }
    let out = b.op(IrOp::Bitcast, &[sum], Ty::U32);
    x.store_out(0, idx, out);
    x.f
}

/// Result id of the type the `OpTypeImage` with `(dim, arrayed, ms)` is declared over.
fn image_sampled_type(words: &[u32], dim: u32, arrayed: u32, ms: u32) -> Option<u16> {
    let all = ops(words);
    let ty = all.iter().find(|(o, a)| *o == OP_TYPE_IMAGE && a[2] == dim && a[4] == arrayed && a[5] == ms)?.1[1];
    all.iter().find(|(o, a)| matches!(*o, OP_TYPE_INT | OP_TYPE_FLOAT) && a[0] == ty).map(|(o, _)| *o)
}

/// P1-5: images default to a float sampled type, take a `uint` hint per descriptor, and every new dim / sample shape
/// / size query validates.
#[test]
fn image_types_and_shapes() -> R {
    let mut c = fragment();
    c.image_types = vec![(DescSource::Push { offset: 4 }, ImageSampledType::Uint)];
    let o = lift_ok("images_fragment", images(), &c)?;
    assert_eq!(image_sampled_type(&o.spirv, 1, 0, 0), Some(OP_TYPE_FLOAT), "2D image must be %float");
    assert_eq!(image_sampled_type(&o.spirv, 0, 1, 0), Some(OP_TYPE_INT), "hinted 1D array must be %uint");
    assert_eq!(image_sampled_type(&o.spirv, 1, 0, 1), Some(OP_TYPE_FLOAT));
    assert_eq!(o.binding.images.len(), 5);
    // A location the program only loads is a sampled image read with `OpImageFetch`; the stored one stays storage.
    let kinds: Vec<ImageKind> = o.binding.images.iter().map(|i| i.kind).collect();
    assert_eq!(kinds.iter().filter(|k| **k == ImageKind::Storage).count(), 1, "{kinds:?}");
    assert_eq!(count(&o.spirv, OP_IMAGE_FETCH), 3, "three load-only images");
    assert_eq!(count(&o.spirv, OP_IMAGE_READ), 1, "the stored image is read as storage");
    // Implicit-derivative samples are fragment-only.
    let mut v = c.clone();
    v.stage = Stage::Vertex;
    let e = compile_ir(&Module { func: images() }, &v);
    assert!(e.is_err(), "{e:?}");
    // Texel access to a cube binding is refused (`OpImageFetch` forbids `Dim Cube`): the frontend maps it to a
    // 2D-array binding of the T#.
    let mut x = Fx::new(false);
    let act = x.active(0);
    let mut b = x.f.at(Function::ENTRY);
    let (desc, k) = (b.op(IrOp::PushLoad(0), &[], Ty::U32), b.u32(0));
    let c3 = b.op(IrOp::Construct, &[k, k, k], Ty::Vec3(Scalar::U32));
    b.op(IrOp::ImageLoad(ImgRes::pending(1, ImageDim::Cube)), &[desc, c3, act], Ty::Vec4(Scalar::F32));
    let e = compile_ir(&Module { func: x.f }, &c);
    assert!(matches!(e, Err(LiftError::UnsupportedOp { op: "texel access to a cube binding", .. })), "{e:?}");
    Ok(())
}

/// Fix 7: implicit-derivative samples (`OpImageSampleImplicitLod` / `OpImageSampleDrefImplicitLod`) under an EXEC
/// predicate run outside every `OpSelectionMerge` region (derivatives need quad-uniform control flow) and are masked
/// by `OpSelect` after; explicit-LOD and gather forms stay predicated.
#[test]
fn implicit_samples_outside_predicate() -> R {
    const OP_LABEL: u16 = 248;
    const OP_SELECTION_MERGE: u16 = 247;
    const IMPLICIT: [u16; 2] = [87, 89];
    let o = lift_ok("images_implicit_uniform", images_under(true), &fragment())?;
    let (mut open, mut implicit) = (Vec::new(), 0);
    for (op, a) in ops(&o.spirv) {
        match op {
            OP_SELECTION_MERGE => open.push(a[0]),
            OP_LABEL => open.retain(|&m| m != a[0]),
            _ if IMPLICIT.contains(&op) => {
                implicit += 1;
                assert!(open.is_empty(), "implicit-LOD sample (op {op}) inside a predicated selection");
            }
            _ => {}
        }
    }
    assert_eq!(implicit, 2, "image_sample and image_sample_b");
    assert!(count(&o.spirv, OP_SELECT) >= 2, "inactive lanes masked after the sample");
    assert!(count(&o.spirv, OP_SELECTION_MERGE) > 0, "other image ops stay predicated");
    Ok(())
}

/// An implicit-LOD sample of the texture at push bytes 16 / 24 in a block entered when `cond(primitive id, push[72])`.
fn sample_under(cond: impl FnOnce(&mut biscuit_lift::ir::Builder<'_>, Value, Value) -> Value) -> Function {
    let mut x = Fx::new(false);
    // A lane-varying value a pixel shader can read: graphics stages do not know their lane index (spec 15 §3).
    let lid = x.builtin(0, Builtin::PrimitiveId);
    let then = x.f.add_block();
    let join = x.f.add_block();
    let out = x.vgpr(5);
    let mut b = x.f.at(Function::ENTRY);
    let zero = b.u32(0);
    b.store(out, zero);
    let k = b.op(IrOp::PushLoad(72), &[], Ty::U32);
    let c = cond(&mut b, lid, k);
    b.term(Terminator::CondBranch { cond: c, t: then, f: join });
    let act = x.active(then.index());
    let mut b = x.f.at(then);
    let (tex, smp) = (b.op(IrOp::PushLoad(16), &[], Ty::U32), b.op(IrOp::PushLoad(24), &[], Ty::U32));
    let fx = b.op(IrOp::ConvUToF, &[lid], Ty::F32);
    let fc = b.op(IrOp::Construct, &[fx, fx], Ty::Vec2(Scalar::F32));
    let ir = ImgRes::pending(1, ImageDim::D2);
    let op = IrOp::ImageSampleOp(ir, SampleOp { lod: SampleLod::Implicit, dref: false, gather: None });
    let s = b.op(op, &[tex, smp, fc, act], Ty::Vec4(Scalar::F32));
    let s = b.op(IrOp::Extract(0), &[s], Ty::F32);
    let s = b.op(IrOp::Bitcast, &[s], Ty::U32);
    b.store(out, s);
    b.term(Terminator::Branch(join));
    let v = x.f.at(join).load(out);
    x.store_out(join.index(), lid, v);
    x.f
}

/// Fix 7: an implicit-derivative sample inside a branch on a lane-varying condition is refused (Vulkan derivatives
/// are undefined in non-uniform control flow); the same sample under a uniform (push-constant) branch lifts.
#[test]
fn implicit_sample_divergent_branch_refused() -> R {
    let uniform = sample_under(|b, _, k| {
        let one = b.u32(1);
        b.icmp(IntCmp::Ne, k, one)
    });
    lift_ok("implicit_sample_uniform_branch", uniform, &fragment())?;
    let divergent = sample_under(|b, lid, _| {
        let five = b.u32(5);
        b.icmp(IntCmp::ULt, lid, five)
    });
    let e = compile_ir(&Module { func: divergent }, &fragment());
    let want = "implicit-LOD sample under divergent control flow";
    assert!(matches!(e, Err(LiftError::UnsupportedOp { op, .. }) if op == want), "{e:?}");
    Ok(())
}

/// Fix 11: `image_get_resinfo` on a descriptor that is also a storage image (here a store) is refused in either
/// order: a storage binding has no level count or per-LOD size, so the query would report one level.
#[test]
fn resinfo_on_storage_image_refused() -> R {
    let shape = |query_first: bool, store: bool| {
        let mut x = Fx::new(false);
        let lid = x.builtin(0, Builtin::GuestLocalId(0));
        let act = x.active(0);
        let mut b = x.f.at(Function::ENTRY);
        let (desc, k0) = (b.op(IrOp::PushLoad(0), &[], Ty::U32), b.u32(0));
        let lod = b.op(IrOp::PushLoad(72), &[], Ty::U32);
        let coord = b.op(IrOp::Construct, &[lid, k0], Ty::Vec2(Scalar::U32));
        let ir = ImgRes::pending(1, ImageDim::D2);
        let mut levels = k0;
        for first in [true, false] {
            if store && !first {
                let f = b.op(IrOp::Bitcast, &[lid], Ty::F32);
                let data = b.op(IrOp::Construct, &[f, f, f, f], Ty::Vec4(Scalar::F32));
                b.void(IrOp::ImageStore(ir), &[desc, coord, data, act]);
            }
            if first == query_first {
                let q = b.op(IrOp::ImageQuery(ir), &[desc, lod, act], Ty::Vec4(Scalar::U32));
                levels = b.op(IrOp::Extract(3), &[q], Ty::U32);
            }
        }
        x.store_out(0, lid, levels);
        x.f
    };
    let c = cfg(false, WaveStrategy::Native32, 32);
    let want = "image_get_resinfo on a storage image";
    for query_first in [true, false] {
        let e = compile_ir(&Module { func: shape(query_first, true) }, &c);
        assert!(matches!(e, Err(LiftError::UnsupportedOp { op, .. }) if op == want), "{e:?}");
    }
    let o = lift_ok("resinfo_sampled_only", shape(true, false), &c)?;
    assert_eq!(o.binding.images.len(), 1);
    Ok(())
}

/// A BDA load through `addr`.
fn bda_load(shape: impl FnOnce(&mut biscuit_lift::ir::Builder<'_>, Value) -> Value) -> Function {
    let mut x = Fx::new(false);
    let lid = x.builtin(0, Builtin::GuestLocalId(0));
    let act = x.active(0);
    let mut b = x.f.at(Function::ENTRY);
    let addr = shape(&mut b, lid);
    let v = b.op(IrOp::BdaLoad, &[addr, act], Ty::U32);
    x.store_out(0, lid, v);
    x.f
}

/// A V# whose four dwords come from `words(i)`, read by a buffer load.
fn vsharp_load(words: impl Fn(&mut biscuit_lift::ir::Builder<'_>, u32, Value) -> Value) -> Function {
    let mut x = Fx::new(false);
    let lid = x.builtin(0, Builtin::GuestLocalId(0));
    let act = x.active(0);
    let mut b = x.f.at(Function::ENTRY);
    let dyn_off = b.op(IrOp::PushLoad(16), &[], Ty::U32);
    let mut args: Vec<Value> = (0..4).map(|i| words(&mut b, i, dyn_off)).collect();
    let four = b.u32(4);
    let off = b.bin(IrOp::IMul, lid, four);
    args.extend([off, act]);
    let v = b.op(IrOp::BufferLoad(Res::unresolved(4)), &args, Ty::U32);
    x.store_out(0, lid, v);
    x.f
}

/// P1-4: unrooted device addresses and dynamically indexed V#s fail closed by default and become
/// `WindowRelative` / `DynamicBank` roots under `allow_unrooted_bda`; a V# must be four consecutive dwords.
#[test]
fn bda_provenance() -> R {
    let wild = || bda_load(|b, lid| b.op(IrOp::UConvert, &[lid], Ty::U64));
    let dynamic = || {
        vsharp_load(|b, i, dyn_off| {
            let (base, k) = (b.op(IrOp::BankAddress(1), &[], Ty::U64), b.u32(32 + 4 * i));
            let o = b.bin(IrOp::IAdd, dyn_off, k);
            b.op(IrOp::ScalarLoad, &[base, o], Ty::U32)
        })
    };
    let strict = cfg(false, WaveStrategy::Native32, 32);
    let mut no_window = strict.clone();
    no_window.allow_unrooted_bda = true;
    let mut loose = no_window.clone();
    loose.push.window_offset = Some(WINDOW);
    // Bank 1's address sits at push bytes 24..32: a window record there would alias it.
    let mut aliased = no_window.clone();
    aliased.push.window_offset = Some(16);
    for (name, f) in [("wild", wild()), ("dynamic", dynamic())] {
        let e = compile_ir(&Module { func: f.clone() }, &strict);
        assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{name}: {e:?}");
        // Fix 1: no window record to rebase through, so the guest value is never dereferenced as a host pointer.
        let e = compile_ir(&Module { func: f.clone() }, &no_window);
        assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{name} without window: {e:?}");
        let o = lift_ok(&format!("bda_{name}"), f.clone(), &loose)?;
        let want = if name == "wild" { DescSource::WindowRelative } else { DescSource::DynamicBank { bank: 1 } };
        assert!(o.binding.bda.iter().any(|r| r.source == want), "{name}: {:?}", o.binding.bda);
        let record: Vec<(u32, u32)> = (0..WINDOW_RECORD_BYTES).step_by(8).map(|k| (WINDOW + k, 8)).collect();
        assert!(record.iter().all(|&(offset, bytes)| o.binding.push.contains(&PushField { offset, bytes })), "{name}");
        if name == "dynamic" {
            let e = compile_ir(&Module { func: f }, &aliased);
            assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{name} aliased window: {e:?}");
        }
    }
    let pushed = |offs: [u32; 4]| vsharp_load(move |b, i, _| b.op(IrOp::PushLoad(offs[i as usize]), &[], Ty::U32));
    let o = lift_ok("vsharp_push", pushed([0, 4, 8, 12]), &strict)?;
    assert_eq!(o.binding.buffers.first().map(|b| b.source), Some(DescSource::Push { offset: 0 }));
    let e = compile_ir(&Module { func: pushed([0, 4, 12, 12]) }, &strict);
    assert!(matches!(e, Err(LiftError::ResourceUnresolved { .. })), "{e:?}");
    Ok(())
}

/// P1-3: chained FMAs under software FTZ flush each value once (no re-flush of already-flushed operands);
/// `fast_ftz` drops the mode-driven flushes and reports the result host-divergent.
#[test]
fn ftz_flush_dedup() -> R {
    const N: usize = 16;
    let chain = || {
        let mut x = Fx::new(false);
        let lid = x.builtin(0, Builtin::GuestLocalId(0));
        let mut b = x.f.at(Function::ENTRY);
        let f = b.op(IrOp::ConvUToF, &[lid], Ty::F32);
        let mut y = f;
        for _ in 0..N {
            y = b.op(IrOp::Fma, &[y, y, f], Ty::F32);
        }
        let out = b.op(IrOp::Bitcast, &[y], Ty::U32);
        x.store_out(0, lid, out);
        x.f
    };
    let mut c = cfg(false, WaveStrategy::Native32, 32);
    c.host = HostFloatCaps::default();
    c.float.denorm32 = 0;
    let soft = lift_ok("ftz_chain", chain(), &c)?;
    let flushes = count(&soft.spirv, OP_SELECT);
    assert!(soft.binding.float.software_flush && flushes >= N, "{flushes}");
    // One flush per FMA result plus the shared input flush; without dedup every operand is re-flushed (4 per FMA).
    assert!(flushes <= N + 2, "{flushes} flushes for {N} chained FMAs");
    c.fast_ftz = true;
    let fast = lift_ok("ftz_chain_fast", chain(), &c)?;
    assert_eq!(count(&fast.spirv, OP_SELECT), 0);
    assert!(fast.binding.float.host_divergent && !fast.binding.float.software_flush);
    Ok(())
}

/// P1-5: mesh execution modes come from `LiftConfig::mesh`; a task (amplification) shader ends in
/// `OpEmitMeshTasksEXT`.
#[test]
fn mesh_and_task_stages() -> R {
    let body = || {
        let mut x = Fx::new(false);
        let lid = x.builtin(0, Builtin::GuestLocalId(0));
        x.store_out(BlockId(0).index(), lid, lid);
        x.f
    };
    let mut c = cfg(false, WaveStrategy::Native32, 32);
    c.abi.lds_bytes = 0;
    c.stage = Stage::Mesh;
    c.mesh = MeshOutput { max_vertices: 64, max_primitives: 126, topology: MeshTopology::Triangles };
    let m = lift_ok("mesh_triangles", body(), &c)?;
    assert!(has_mode(&m.spirv, 5298), "OutputTrianglesEXT");
    assert!(ops(&m.spirv).iter().any(|(o, a)| *o == 16 && a[1..] == [26, 64]), "OutputVertices 64");
    assert!(ops(&m.spirv).iter().any(|(o, a)| *o == 16 && a[1..] == [5270, 126]), "OutputPrimitivesEXT 126");
    c.stage = Stage::Amplification;
    let t = lift_ok("task_shader", body(), &c)?;
    assert_eq!(count(&t.spirv, OP_EMIT_MESH_TASKS), 1);
    Ok(())
}
