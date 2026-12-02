//! The lifted instgen kernel (spec 12 §9 P1): `instgen.comp` compiled by glslc, compiled to gfx1030 machine code by
//! the AMD driver through the oracle's code-object path (`VK_AMD_shader_info` ELF `.text` + PAL `.note`, spec 11 §5;
//! `tools/oracle/src/{gpu,elf,pal}.rs` shared by `#[path]`), then lifted by `biscuit-lift` for the target device
//! (wave32 → `Native32`) and checked with `spirv-val` 1.3 + 1.4.

use crate::stats::{self, Series};
use crate::{Res, abi, elf, oracle_gpu, pal, shaders};
use biscuit_gpu::Device;
use biscuit_isa::MaskWidth;
use biscuit_lift::{EntryAbi, FloatMode, HostFloatCaps, LiftConfig, PushLayout, SgprSource, Stage, UserSgprBinding, WaveStrategy, lift_program};
use std::time::Instant;

/// Guest wave width the AMD compile is pinned to (`requiredSubgroupSize`, full subgroups; 64 = 2 waves per group).
const WAVE: u32 = 32;
/// Push dwords of the instgen block (user-data entries `1..=8`, spec 11 §5 [M]).
const PUSH_WORDS: u32 = abi::INSTGEN_PUSH_BYTES as u32 / 4;
/// Lift repetitions for the latency figures.
const LIFT_REPS: u32 = 200;

/// The AMD code object of instgen.
pub struct CodeObject {
    /// `.text` words (`code[0]` is the entry).
    pub code: Vec<u32>,
    /// PAL compute metadata.
    pub meta: pal::CsMeta,
}

/// A lifted kernel ready for a classic compute pipeline.
pub struct Lifted {
    pub spirv: Vec<u32>,
    pub subgroup: Option<u32>,
    pub full: bool,
    /// Push-constant range: the fields the kernel reads, at least the 32 B block.
    pub push_bytes: u32,
    /// Lift latency (µs per `lift_program`).
    pub lift_us: Series,
}

/// Compiles instgen on the AMD device `uuid` (its own instance, `VK_AMD_shader_info`) and extracts the code object.
pub fn code_object(uuid: [u8; 16]) -> Res<CodeObject> {
    let spv = shaders::glslc("instgen", "comp", abi::INSTGEN_COMP, &[])?;
    let ctx = oracle_gpu::open(uuid)?;
    // One run with an empty live table (live_count = 0): only the compiled binary is used, the output is discarded
    // (all three outputs alias one buffer).
    let input = vec![0u32; 8];
    let push = [oracle_gpu::Push::InAddr, oracle_gpu::Push::OutAddr, oracle_gpu::Push::OutAddr, oracle_gpu::Push::OutAddr];
    let spec = oracle_gpu::Spec { spv: &spv, input: &input, out_words: 2048, push: &push, push_bytes: None, groups_x: 4, req_subgroup: Some(WAVE), full: true, reps: 1 };
    let run = ctx.run(&spec)?;
    let isa = run.isa.ok_or("no VK_AMD_shader_info binary (instgen must be compiled on the AMD device)")?;
    let secs = elf::sections(&isa.binary).ok_or("shader binary is not ELF64")?;
    let find = |n: &str| secs.iter().find(|(s, _)| s == n).map(|(_, d)| *d);
    let text = find(".text").ok_or("no .text")?;
    let code = text.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let meta = pal::compute_meta(find(".note").ok_or("no .note")?).ok_or("no PAL compute metadata")?;
    if meta.wave != WAVE {
        return Err(format!("driver compiled wave{} for a required wave{WAVE}", meta.wave).into());
    }
    println!("instgen: AMD code object {} words on {}, wave{}, {} user SGPRs, local size {:?}", text.len() / 4, ctx.name, meta.wave, meta.user_sgprs, meta.local_size);
    Ok(CodeObject { code, meta })
}

/// Entry ABI from PAL metadata (as the oracle's `entry_abi`): user SGPR mapped to user-data entry `1 + k` holds push
/// dword `k`; workgroup ids follow the user SGPRs; local ids in v0..v2.
fn entry_abi(m: &pal::CsMeta) -> Res<EntryAbi> {
    let mut sgprs = Vec::new();
    for (s, &e) in m.reg_map.iter().enumerate().take(m.user_sgprs as usize) {
        match e {
            u32::MAX => {}
            1..=PUSH_WORDS => sgprs.push(UserSgprBinding { sgpr: u8::try_from(s)?, source: SgprSource::Push { offset: 4 * (e - 1) } }),
            _ => return Err(format!("user SGPR s{s} holds user-data entry {e}, which is not a push dword").into()),
        }
    }
    let mut next = u8::try_from(m.user_sgprs)?;
    for axis in 0..3u8 {
        if m.tgid[usize::from(axis)] {
            sgprs.push(UserSgprBinding { sgpr: next, source: SgprSource::WorkgroupId { axis } });
            next += 1;
        }
    }
    let lid = |a: u32| (m.tid_comps >= a).then_some(a as u8);
    Ok(EntryAbi { sgprs, vgprs: Vec::new(), local_id_vgprs: [lid(0), lid(1), lid(2)], lds_bytes: m.lds_bytes })
}

/// Lifts `obj` for `dev` (`Native32`), validates with spirv-val 1.3 + 1.4 and times the lift.
pub fn lift(obj: &CodeObject, dev: &Device) -> Res<Lifted> {
    let s = &dev.shader;
    let cfg = LiftConfig {
        stage: Stage::Compute,
        wave: MaskWidth::Wave32,
        strategy: WaveStrategy::Native32,
        float: FloatMode::from_rsrc1(obj.meta.float_mode, obj.meta.ieee, true),
        host: HostFloatCaps {
            denorm_preserve_f32: s.denorm_preserve_f32,
            denorm_flush_to_zero_f32: s.denorm_flush_f32,
            signed_zero_inf_nan_preserve_f32: s.signed_zero_inf_nan_preserve_f32,
            subgroup_uniform_control_flow: s.subgroup_uniform_control_flow,
            subgroup_broadcast_dynamic_id: s.subgroup_broadcast_dynamic_id,
            shader_fma_f32: s.shader_fma_f32,
        },
        push: PushLayout::default(),
        abi: entry_abi(&obj.meta)?,
        local_size: obj.meta.local_size,
        ..LiftConfig::default()
    };
    let mut lift_us = Series::default();
    let mut out = None;
    for _ in 0..LIFT_REPS {
        let t = Instant::now();
        let o = lift_program(&obj.code, &cfg).map_err(|e| format!("lift: {e}"))?;
        lift_us.push(stats::us(t.elapsed()));
        out = Some(o);
    }
    let out = out.ok_or("no lift")?;
    shaders::spirv_val("instgen_lifted", &out.spirv, &["vulkan1.3", "vulkan1.4"])?;
    let b = &out.binding;
    let push_bytes = b.push.iter().map(|f| f.offset + f.bytes).max().unwrap_or(0).max(abi::INSTGEN_PUSH_BYTES as u32);
    println!(
        "instgen: lifted Native32 for {}: {} SPIR-V words, spirv-val 1.3+1.4 ok, subgroup {:?} full {}, lift {}",
        dev.name,
        out.spirv.len(),
        b.required_subgroup_size,
        b.full_subgroups,
        lift_us.summary("us")
    );
    Ok(Lifted { spirv: out.spirv, subgroup: b.required_subgroup_size, full: b.full_subgroups, push_bytes, lift_us })
}
