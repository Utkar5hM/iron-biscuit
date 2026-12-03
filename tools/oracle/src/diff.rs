//! `oracle diff [--wave 32|64|both] [--validate] [--bench] [--spirv-opt] [--dump-dir <dir>] [--only <name>]`:
//! end-to-end differential oracle of the lifter (spec 10 §7 items 3, 4 and 6).
//!
//! 1. **AMD RDNA2 iGPU** (one device open at a time, never both): every corpus kernel is compiled from GLSL and run
//!    natively with the required subgroup size; the driver's `.text` and PAL metadata (`VK_AMD_shader_info`) give the
//!    machine code and its entry ABI ([`entry_abi`]). The output is the golden. The code is lifted for the iGPU
//!    (`Native32`/`Native64`, the iGPU's float controls), checked with `spirv-val` (vulkan1.3 and vulkan1.4) and run.
//! 2. **NVIDIA RTX 5070**: the same machine code is lifted for the RTX (`Native32`/`Paired64`, its float controls),
//!    validated and run with the same push block and workgroup count.
//!
//! Every output must be bit-equal to the native golden. A mismatch on a module the lifter marked `host_divergent`
//! (spec 10 §6: the host cannot express the guest denormal mode) is reported as `divergent`, not as a pass; one whose
//! differing words are all NaN on both sides is `nan-payload` (Vulkan leaves NaN payloads open, spec 11 §4). The
//! hand-encoded kernels of [`crate::isa_kernels`] have no native run; their golden is the closed-form expectation (an
//! LDS kernel such as `isa_ds_read2_swizzle` carries its `lds_bytes` in the case's base config, kept by [`lift`]).
//! `--validate` reruns the whole command under `VK_LAYER_KHRONOS_validation` + synchronization validation (implicit
//! layers disabled) and fails on any VUID or `SYNC-HAZARD` line. `--spirv-opt` adds the Spec 24 C1 size and latency
//! summary per target (see [`crate::gfx_diff::c1_summary`]).

use crate::corpus::{self, AMD_IGPU, GROUPS, IN_WORDS, OUT_WORDS, REPS};
use crate::gfx_diff::{OptRow, c1_summary, opt_words};
use crate::gpu::{self, Caps, Ctx, Push, Spec};
use crate::{Res, capture, elf, isa_kernels, opt, pal, tool};
use biscuit_isa::MaskWidth;
use biscuit_lift::{
    EntryAbi, FloatMode, HostFloatCaps, LiftConfig, LiftOutput, PushLayout, SgprSource, Stage, UserSgprBinding,
    WaveStrategy, lift_program,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The RTX 5070 of the development machine.
pub(crate) const RTX: &str = "cab05e3803d3f2ee3d8ecb0d8d8a3adf";
/// Push words of the corpus block (user-data entries `1..=8` hold push dwords `0..8` [M]).
const PUSH_WORDS: u32 = 8;

/// One differential case: machine code plus how to run it and what it must produce.
pub struct Case {
    /// Kernel name.
    pub name: String,
    /// Guest wave width.
    pub wave: u32,
    /// Machine code (`code[0]` is the entry).
    pub code: Vec<u32>,
    /// Lift configuration minus strategy and host caps.
    pub base: LiftConfig,
    /// Input buffer.
    pub input: Vec<u32>,
    /// Output words.
    pub out_words: usize,
    /// Push block.
    pub push: Vec<Push>,
    /// Workgroups in x.
    pub groups: u32,
    /// Golden output (native run or closed form).
    pub golden: Vec<u32>,
    /// Native GPU time (corpus only).
    pub native_ns: Option<f64>,
    /// Results per target: AMD lifted, RTX lifted.
    pub targets: [Option<Target>; 2],
    /// A setup error (native run, ELF or metadata) that stopped the case.
    pub error: Option<String>,
}

/// Output words and GPU time of a lifted run, or its error.
type RunOut = Result<(Vec<u32>, Option<f64>), String>;

/// Lift-and-run result on one device.
pub struct Target {
    /// Wave strategy used.
    strategy: WaveStrategy,
    /// Lift result or error.
    lifted: Result<LiftOutput, String>,
    /// Lift latency p50 / p99 in µs.
    lat: (f64, f64),
    /// `spirv-val` failures (vulkan1.3, vulkan1.4).
    val: Vec<String>,
    /// Words after `spirv-opt -O` (`--spirv-opt` only).
    opt: Option<Result<usize, String>>,
    /// Output and GPU time.
    run: Option<RunOut>,
}

pub(crate) fn host_caps(c: &Caps) -> HostFloatCaps {
    HostFloatCaps {
        denorm_preserve_f32: c.denorm_preserve,
        denorm_flush_to_zero_f32: c.denorm_ftz,
        signed_zero_inf_nan_preserve_f32: c.sz_inf_nan,
        subgroup_uniform_control_flow: c.ucf,
        subgroup_broadcast_dynamic_id: c.broadcast_dyn,
        shader_fma_f32: c.fma_f32,
    }
}

/// Entry ABI of an AMD-compiled compute shader from its PAL metadata [M]: user SGPR `s` mapped to user-data entry
/// `1 + k` holds push dword `k`; workgroup ids follow the user SGPRs (enabled axes only); local ids are in v0..v2.
pub fn entry_abi(m: &pal::CsMeta) -> Result<EntryAbi, String> {
    let mut sgprs = Vec::new();
    for (s, &e) in m.reg_map.iter().enumerate().take(m.user_sgprs as usize) {
        match e {
            u32::MAX => {}
            1..=PUSH_WORDS => sgprs.push(UserSgprBinding { sgpr: s as u8, source: SgprSource::Push { offset: 4 * (e - 1) } }),
            _ => return Err(format!("user SGPR s{s} holds user-data entry {e}, which is not a push dword")),
        }
    }
    let mut next = m.user_sgprs as u8;
    for axis in 0..3u8 {
        if m.tgid[usize::from(axis)] {
            sgprs.push(UserSgprBinding { sgpr: next, source: SgprSource::WorkgroupId { axis } });
            next += 1;
        }
    }
    let lid = |a: u32| (m.tid_comps >= a).then_some(a as u8);
    Ok(EntryAbi { sgprs, vgprs: Vec::new(), local_id_vgprs: [lid(0), lid(1), lid(2)], lds_bytes: m.lds_bytes })
}

fn base_config(m: &pal::CsMeta) -> Result<LiftConfig, String> {
    let wave = match m.wave {
        32 => MaskWidth::Wave32,
        64 => MaskWidth::Wave64,
        w => return Err(format!("wavefront size {w}")),
    };
    Ok(LiftConfig {
        stage: Stage::Compute,
        wave,
        strategy: WaveStrategy::Native32,
        float: FloatMode::from_rsrc1(m.float_mode, m.ieee, true),
        host: HostFloatCaps::default(),
        push: PushLayout::default(),
        abi: entry_abi(m)?,
        local_size: m.local_size,
        ..LiftConfig::default()
    })
}

/// Lifts `case` for a device; `reps` repetitions time the lift.
fn lift(case: &Case, caps: &Caps, native64: bool, reps: u32, measure: bool, dir: &Path, tag: &str) -> Target {
    let strategy = match (case.base.wave, native64) {
        (MaskWidth::Wave32, _) => WaveStrategy::Native32,
        (MaskWidth::Wave64, true) => WaveStrategy::Native64,
        (MaskWidth::Wave64, false) => WaveStrategy::Paired64,
    };
    let cfg = LiftConfig { strategy, host: host_caps(caps), ..case.base.clone() };
    let mut times = Vec::new();
    let mut lifted = Err(String::new());
    for _ in 0..reps.max(1) {
        let t = Instant::now();
        lifted = lift_program(&case.code, &cfg).map_err(|e| e.to_string());
        times.push(t.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    let pct = |p: f64| times.get(((times.len() - 1) as f64 * p).round() as usize).copied().unwrap_or(0.0);
    let (mut val, mut opt) = (Vec::new(), None);
    if let Ok(out) = &lifted {
        let path = dir.join(format!("{}.w{}.{tag}.spv", case.name, case.wave));
        let file = path.to_string_lossy().into_owned();
        let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        match std::fs::write(&path, bytes) {
            Ok(()) => {
                for env in ["vulkan1.3", "vulkan1.4"] {
                    match capture(&tool("SPIRV_VAL", "spirv-val"), &["--target-env", env, &file]) {
                        Ok((true, _)) => {}
                        Ok((false, log)) => val.push(format!("{env}: {}", log.trim())),
                        Err(e) => val.push(format!("{env}: {e}")),
                    }
                }
            }
            Err(e) => val.push(e.to_string()),
        }
        opt = (measure && val.is_empty()).then(|| opt_words(&path));
    }
    Target { strategy, lifted, lat: (pct(0.5), pct(0.99)), val, opt, run: None }
}

fn run_lifted(ctx: &Ctx, case: &Case, t: &mut Target) {
    let Ok(out) = &t.lifted else { return };
    if !t.val.is_empty() {
        return;
    }
    let b = &out.binding;
    let spec = Spec {
        spv: &out.spirv,
        input: &case.input,
        out_words: case.out_words,
        push: &case.push,
        push_bytes: None,
        groups_x: case.groups,
        req_subgroup: b.required_subgroup_size,
        full: b.full_subgroups,
        reps: REPS,
    };
    t.run = Some(ctx.run(&spec).map_err(|e| e.to_string()).and_then(|r| {
        if r.stable { Ok((r.out, r.gpu_ns)) } else { Err("output differs between repetitions".into()) }
    }));
}

/// Native run of one corpus kernel on the iGPU; returns the case with its golden, code and base config.
fn native_case(ctx: &Ctx, k: &corpus::Kernel, wave: u32, dir: &Path) -> Case {
    let mut case = Case {
        name: k.name.to_owned(),
        wave,
        code: Vec::new(),
        base: LiftConfig::default(),
        input: corpus::input(),
        out_words: OUT_WORDS,
        push: corpus::push_block(k.abc),
        groups: GROUPS,
        golden: Vec::new(),
        native_ns: None,
        targets: [None, None],
        error: None,
    };
    let r = (|| -> Res<()> {
        let spv = corpus::compile(dir, k.name, &format!("{}{}{}", corpus::COMMON, k.prelude, k.body), k.capability)?;
        let spec = Spec { spv: &spv, input: &case.input, out_words: OUT_WORDS, push: &case.push, push_bytes: None, groups_x: GROUPS, req_subgroup: Some(wave), full: true, reps: REPS };
        let run = ctx.run(&spec)?;
        if !run.stable {
            return Err("native output differs between repetitions".into());
        }
        let isa = run.isa.ok_or("no VK_AMD_shader_info binary")?;
        std::fs::write(dir.join(format!("{}.w{wave}.amd.s", k.name)), &isa.disasm)?;
        let secs = elf::sections(&isa.binary).ok_or("shader binary is not ELF64")?;
        let find = |n: &str| secs.iter().find(|(s, _)| s == n).map(|(_, d)| *d);
        case.code = corpus::words(find(".text").ok_or("no .text")?);
        let meta = pal::compute_meta(find(".note").ok_or("no .note")?).ok_or("no PAL compute metadata")?;
        if meta.wave != wave {
            return Err(format!("driver compiled wave{} for a required wave{wave}", meta.wave).into());
        }
        case.base = base_config(&meta)?;
        case.golden = run.out;
        case.native_ns = run.gpu_ns;
        Ok(())
    })();
    if let Err(e) = r {
        case.error = Some(e.to_string());
    }
    case
}

fn us(ns: Option<f64>) -> String {
    ns.map_or("n/a".into(), |n| format!("{:.1}", n / 1e3))
}

/// Compares one target's output with the golden; returns (verdict, ok-for-gate).
fn verdict(case: &Case, t: &Target) -> (String, Outcome) {
    let out = match (&t.lifted, &t.run) {
        (Err(e), _) => return (format!("LIFT-ERROR({e})"), Outcome::Fail),
        (Ok(_), _) if !t.val.is_empty() => return (format!("SPIRV-VAL({})", t.val.join("; ")), Outcome::Fail),
        (Ok(_), None) => return ("not-run".into(), Outcome::Fail),
        (Ok(_), Some(Err(e))) => return (format!("RUN-ERROR({e})"), Outcome::Fail),
        (Ok(o), Some(Ok((out, _)))) => (o, out),
    };
    let diffs: Vec<usize> = (0..case.golden.len().max(out.1.len())).filter(|&i| case.golden.get(i) != out.1.get(i)).collect();
    if diffs.is_empty() {
        return ("bit-exact".into(), Outcome::Exact);
    }
    // Vulkan leaves NaN payloads implementation-defined: a word that is NaN on both sides is a payload difference.
    let nan = |w: Option<&u32>| w.is_some_and(|w| w & 0x7FFF_FFFF > 0x7F80_0000);
    if diffs.iter().all(|&i| nan(case.golden.get(i)) && nan(out.1.get(i))) {
        let first = diffs.first().map_or(String::new(), |&i| format!(", [{i}] want {:#010x} got {:#010x}", case.golden[i], out.1[i]));
        return (format!("nan-payload ({} NaN words differ in payload only{first})", diffs.len()), Outcome::NanPayload);
    }
    let show: Vec<String> = diffs
        .iter()
        .take(std::env::var("BISCUIT_ORACLE_DIFFS").ok().and_then(|s| s.parse().ok()).unwrap_or(4))
        .map(|&i| format!("[{i}] want {:#010x} got {:#010x}", case.golden.get(i).copied().unwrap_or(0), out.1.get(i).copied().unwrap_or(0)))
        .collect();
    let tag = if out.0.binding.float.host_divergent { "divergent (host_divergent)" } else { "MISMATCH" };
    let o = if out.0.binding.float.host_divergent { Outcome::Divergent } else { Outcome::Fail };
    (format!("{tag}: {} words differ, {}", diffs.len(), show.join(", ")), o)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Exact,
    NanPayload,
    Divergent,
    Fail,
}

/// `oracle diff`.
pub fn diff(args: &[String]) -> Res<bool> {
    if args.iter().any(|a| a == "--validate") && std::env::var_os("BISCUIT_ORACLE_VALIDATING").is_none() {
        return validated(args, 2);
    }
    let waves: Vec<u32> = match opt(args, "--wave").unwrap_or("both") {
        "32" => vec![32],
        "64" => vec![64],
        "both" => vec![32, 64],
        w => return Err(format!("--wave must be 32, 64 or both, got `{w}`").into()),
    };
    let reps = if args.iter().any(|a| a == "--bench") { 200 } else { 5 };
    let measure = args.iter().any(|a| a == "--spirv-opt");
    let only = opt(args, "--only");
    let dir = match opt(args, "--dump-dir") {
        Some(d) => PathBuf::from(d),
        None => corpus::scratch()?,
    };
    std::fs::create_dir_all(&dir)?;
    let mut cases = Vec::new();
    {
        let amd = gpu::open(corpus::parse_uuid(AMD_IGPU)?)?;
        println!("phase 1: {} (subgroup {}..{}, denorm_preserve={} denorm_ftz={} sz_inf_nan={} ucf={} fma_f32={})", amd.name, amd.caps.sg_range.0, amd.caps.sg_range.1, amd.caps.denorm_preserve, amd.caps.denorm_ftz, amd.caps.sz_inf_nan, amd.caps.ucf, amd.caps.fma_f32);
        for &wave in &waves {
            for k in corpus::KERNELS.iter().filter(|k| only.is_none_or(|o| k.name.contains(o))) {
                cases.push(native_case(&amd, k, wave, &dir));
            }
        }
        if waves.contains(&64) {
            cases.extend(isa_kernels::cases().into_iter().filter(|c| only.is_none_or(|o| c.name.contains(o))));
        }
        for c in cases.iter_mut().filter(|c| c.error.is_none()) {
            let mut t = lift(c, &amd.caps, true, reps, measure, &dir, "amd");
            run_lifted(&amd, c, &mut t);
            c.targets[0] = Some(t);
        }
    }
    {
        let nv = gpu::open(corpus::parse_uuid(RTX)?)?;
        println!("phase 2: {} (subgroup {}..{}, denorm_preserve={} denorm_ftz={} sz_inf_nan={} ucf={} fma_f32={})", nv.name, nv.caps.sg_range.0, nv.caps.sg_range.1, nv.caps.denorm_preserve, nv.caps.denorm_ftz, nv.caps.sz_inf_nan, nv.caps.ucf, nv.caps.fma_f32);
        for c in cases.iter_mut().filter(|c| c.error.is_none()) {
            let native64 = nv.caps.sg_range.1 >= 64 && nv.caps.sg_range.0 <= 64;
            let mut t = lift(c, &nv.caps, native64, reps, measure, &dir, "nv");
            run_lifted(&nv, c, &mut t);
            c.targets[1] = Some(t);
        }
    }
    println!("kernel                 wave dwords | target  strategy  lift_p50/p99_us spv_words gpu_us | result");
    let mut counts = [[0u32; 4]; 2];
    let (mut c1, mut c1_lat): ([Vec<OptRow>; 2], [Vec<f64>; 2]) = Default::default();
    let mut failed = 0;
    for c in &cases {
        if let Some(e) = &c.error {
            println!("{:<22} w{:<3} ERROR {e}", c.name, c.wave);
            failed += 1;
            continue;
        }
        let native = if c.native_ns.is_some() { format!("native gpu_us={}", us(c.native_ns)) } else { "closed-form golden".into() };
        println!("{:<22} w{:<3} {:>6} | {native} fnv1a64={:#018x}", c.name, c.wave, c.code.len(), corpus::fnv1a64(&c.golden));
        for (i, t) in c.targets.iter().enumerate() {
            let Some(t) = t else { continue };
            let (v, o) = verdict(c, t);
            counts[i][o as usize] += 1;
            failed += usize::from(o == Outcome::Fail);
            let words = t.lifted.as_ref().map_or(0, |l| l.spirv.len());
            let name = format!("{}.w{}", c.name, c.wave);
            match &t.opt {
                Some(Ok(w)) => c1[i].push((name, words, *w)),
                Some(Err(e)) => println!("{:<34} | spirv-opt {name}: {e}", ""),
                None => {}
            }
            if t.lifted.is_ok() {
                c1_lat[i].push(t.lat.0);
            }
            let gpu = t.run.as_ref().and_then(|r| r.as_ref().ok()).and_then(|r| r.1);
            println!(
                "{:<34} | {:<7} {:<9} {:>7.1}/{:<7.1} {:>9} {:>6} | {v}",
                "",
                ["amd", "rtx5070"][i],
                format!("{:?}", t.strategy),
                t.lat.0,
                t.lat.1,
                words,
                us(gpu)
            );
        }
    }
    if measure {
        for (i, t) in ["amd", "rtx5070"].iter().enumerate() {
            c1_summary(t, &c1[i], std::mem::take(&mut c1_lat[i]));
        }
    }
    for (i, n) in ["amd-igpu lifted", "rtx5070 lifted"].iter().enumerate() {
        println!(
            "summary {n}: bit-exact={} nan-payload={} divergent={} failed={}",
            counts[i][0], counts[i][1], counts[i][2], counts[i][3]
        );
    }
    println!("summary: cases={} failed={failed} (input {IN_WORDS} words)", cases.len());
    Ok(failed == 0)
}

/// Reruns the command under the Khronos validation layer with synchronization validation and counts its reports;
/// `instances` is the number of Vulkan instances the command creates (one per device it opens).
pub(crate) fn validated(args: &[String], instances: usize) -> Res<bool> {
    let exe = std::env::current_exe()?;
    let out = std::process::Command::new(exe)
        .args(args)
        .env("BISCUIT_ORACLE_VALIDATING", "1")
        .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_KHRONOS_VALIDATION_VALIDATE_SYNC", "true")
        .env("VK_KHRONOS_VALIDATION_REPORT_FLAGS", "error,warn")
        .env("VK_KHRONOS_VALIDATION_DEBUG_ACTION", "VK_DBG_LAYER_ACTION_LOG_MSG")
        .env("VK_LOADER_DEBUG", "layer")
        .output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let mut loaded = 0;
    let (mut vuid, mut hazard, mut other) = (0, 0, 0);
    for line in text.lines() {
        if line.contains("Insert instance layer") && line.contains("VK_LAYER_KHRONOS_validation") {
            loaded += 1;
            continue;
        }
        if line.contains("[Vulkan Loader]") || line.starts_with("LAYER:") || line.starts_with("INFO:") || line.starts_with("DEBUG:") {
            continue;
        }
        if line.contains("SYNC-HAZARD") {
            hazard += 1;
        } else if line.contains("VUID-") {
            vuid += 1;
        } else if line.contains("Validation Error") || line.contains("Validation Warning") {
            other += 1;
        }
        println!("{line}");
    }
    println!("validation: layer instances={loaded} VUID={vuid} SYNC-HAZARD={hazard} other={other}");
    Ok(out.status.success() && loaded >= instances && vuid == 0 && hazard == 0 && other == 0)
}
