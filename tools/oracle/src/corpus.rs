//! `run-corpus` and `run-spv`: real-silicon runs of compute shaders through [`crate::gpu`].
//!
//! The corpus is clean-room GLSL under `tools/oracle/corpus/` (`common.glsl` is the shared ABI header: descriptor-free,
//! a 32-byte push block with the input and output buffer device addresses). Each kernel is compiled to SPIR-V 1.6 with
//! `glslangValidator` and checked with `spirv-val`. Findings printed per kernel are golden-output hashes and timing;
//! on AMD, `--dump-dir` also receives the driver's ELF, its `.text` section and its disassembly.

use crate::gpu::{self, Push, Run, Spec};
use crate::{Res, capture, elf, opt, tool};
use std::path::{Path, PathBuf};

/// The default device: the AMD RDNA2 iGPU on the development machine.
pub(crate) const AMD_IGPU: &str = "00000000130000000000000000000000";
/// Input words, output words and workgroups of every corpus kernel (local size 64, 4 output words per invocation).
pub(crate) const IN_WORDS: usize = 256;
pub(crate) const OUT_WORDS: usize = 1024;
pub(crate) const GROUPS: u32 = 4;
pub(crate) const REPS: u32 = 3;

pub(crate) const COMMON: &str = include_str!("../corpus/common.glsl");
const DENORM: &str = include_str!("../corpus/denorm.comp");
// SPIR-V execution modes DenormPreserve (4459) / DenormFlushToZero (4460), width 32. GLSL can set the mode but not the
// matching capability, so `compile` adds it between `spirv-dis` and `spirv-as`.
const PRESERVE: &str = "spirv_execution_mode(4459, 32);\n";
const FTZ: &str = "spirv_execution_mode(4460, 32);\n";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Need {
    Nothing,
    Bda,
    Subgroup,
    DenormPreserve,
    DenormFtz,
}

/// One corpus kernel: GLSL after the common header, and the `a`, `b`, `c` push parameters.
pub(crate) struct Kernel {
    pub(crate) name: &'static str,
    pub(crate) prelude: &'static str,
    pub(crate) capability: &'static str,
    pub(crate) body: &'static str,
    pub(crate) abc: [u32; 3],
    pub(crate) need: Need,
}

macro_rules! k {
    ($name:literal, $abc:expr, $need:expr) => {
        Kernel { name: $name, prelude: "", capability: "", body: include_str!(concat!("../corpus/", $name, ".comp")), abc: $abc, need: $need }
    };
}

pub(crate) const KERNELS: [Kernel; 9] = [
    k!("alu_int", [0, 0, 0], Need::Nothing),
    k!("alu_fp32", [0x3f00_0000, 0, 0], Need::Nothing),
    k!("cfg_branch", [0, 7, 0], Need::Nothing),
    k!("cfg_loop", [0, 0, 0x5a], Need::Nothing),
    k!("mem_ssbo_push", [5, 3, 0x1000], Need::Bda),
    k!("mem_lds_atomic", [0, 0, 0], Need::Nothing),
    k!("wave_ballot_shuffle", [0, 0, 0], Need::Subgroup),
    Kernel { name: "fp32_denorm_preserve", prelude: PRESERVE, capability: "DenormPreserve", body: DENORM, abc: [0x3f80_0000, 0x3f00_0000, 0], need: Need::DenormPreserve },
    Kernel { name: "fp32_denorm_ftz", prelude: FTZ, capability: "DenormFlushToZero", body: DENORM, abc: [0x3f80_0000, 0x3f00_0000, 0], need: Need::DenormFtz },
];

/// The 32-byte push block of every corpus kernel: input and output addresses, `n`, `a`, `b`, `c`.
pub(crate) fn push_block([a, b, c]: [u32; 3]) -> Vec<Push> {
    vec![Push::InAddr, Push::OutAddr, Push::Word(IN_WORDS as u32), Push::Word(a), Push::Word(b), Push::Word(c)]
}

/// Deterministic xorshift32 input.
pub(crate) fn input() -> Vec<u32> {
    let mut x = 0x1234_5678u32;
    (0..IN_WORDS)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        })
        .collect()
}

pub(crate) fn fnv1a64(words: &[u32]) -> u64 {
    words.iter().flat_map(|w| w.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

pub(crate) fn parse_uuid(hex: &str) -> Res<[u8; 16]> {
    let ok = hex.len() == 32 && hex.is_ascii();
    let bytes: Option<Vec<u8>> = (0..16).map(|i| hex.get(i * 2..i * 2 + 2).and_then(|p| u8::from_str_radix(p, 16).ok())).collect();
    match (ok, bytes.and_then(|b| <[u8; 16]>::try_from(b).ok())) {
        (true, Some(u)) => Ok(u),
        _ => Err(format!("--uuid needs 32 hex digits, got `{hex}`").into()),
    }
}

fn parse_wave(s: Option<&str>) -> Res<Option<u32>> {
    match s {
        None => Ok(None),
        Some("32") => Ok(Some(32)),
        Some("64") => Ok(Some(64)),
        Some(other) => Err(format!("wave size must be 32 or 64, got `{other}`").into()),
    }
}

pub(crate) fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c.get(1).copied().unwrap_or(0), c.get(2).copied().unwrap_or(0), c.get(3).copied().unwrap_or(0)])).collect()
}

/// Compiles GLSL to SPIR-V 1.6 in `dir` (adding `OpCapability <capability>` when non-empty) and runs `spirv-val` over it.
pub(crate) fn compile(dir: &Path, name: &str, glsl: &str, capability: &str) -> Res<Vec<u32>> {
    compile_stage(dir, name, glsl, capability, "comp")
}

/// [`compile`] for any `glslangValidator -S` stage (`comp`, `vert`, `frag`).
pub(crate) fn compile_stage(dir: &Path, name: &str, glsl: &str, capability: &str, stage: &str) -> Res<Vec<u32>> {
    let (src, spv) = (dir.join(format!("{name}.{stage}")), dir.join(format!("{name}.{stage}.spv")));
    std::fs::write(&src, glsl)?;
    let (src, spv) = (src.to_string_lossy().into_owned(), spv.to_string_lossy().into_owned());
    let (ok, log) = capture(&tool("GLSLANG_VALIDATOR", "glslangValidator"), &["-V", "--target-env", "vulkan1.3", "-S", stage, "-o", &spv, &src])?;
    if !ok {
        return Err(format!("glslangValidator failed for {name}:\n{log}").into());
    }
    if !capability.is_empty() {
        let (ok, asm) = capture(&tool("SPIRV_DIS", "spirv-dis"), &["--raw-id", &spv])?;
        let (mut patched, mut inserted_cap) = (String::new(), false);
        for line in asm.lines() {
            patched.push_str(line);
            patched.push('\n');
            if line.trim() == "OpCapability Shader" {
                patched.push_str(&format!("OpCapability {capability}\n"));
                inserted_cap = true;
            }
        }
        if !ok || !inserted_cap {
            return Err(format!("spirv-dis output for {name} could not be patched").into());
        }
        let asm_path = dir.join(format!("{name}.spvasm")).to_string_lossy().into_owned();
        std::fs::write(&asm_path, patched)?;
        let (ok, log) = capture(&tool("SPIRV_AS", "spirv-as"), &["--target-env", "spv1.6", &asm_path, "-o", &spv])?;
        if !ok {
            return Err(format!("spirv-as failed for {name}:\n{log}").into());
        }
    }
    validate(&spv)?;
    Ok(words(&std::fs::read(&spv)?))
}

pub(crate) fn validate(spv: &str) -> Res<()> {
    let (ok, log) = capture(&tool("SPIRV_VAL", "spirv-val"), &["--target-env", "vulkan1.3", spv])?;
    if ok { Ok(()) } else { Err(format!("spirv-val rejected {spv}:\n{log}").into()) }
}

pub(crate) fn scratch() -> Res<PathBuf> {
    let dir = std::env::temp_dir().join(format!("biscuit-oracle-gpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Prints the per-kernel summary and writes the dumps; returns whether the run is clean.
fn report(label: &str, wave: u32, run: &Run, dump: Option<&Path>) -> Res<bool> {
    let sections = run.isa.as_ref().and_then(|i| elf::sections(&i.binary));
    let text = sections.as_ref().and_then(|s| s.iter().find(|(n, _)| n == ".text").map(|(_, d)| *d));
    let dwords = match (&run.isa, text) {
        (None, _) => "n/a".to_owned(),
        (Some(i), None) => format!("raw{}", i.binary.len() / 4),
        (Some(_), Some(t)) => (t.len() / 4).to_string(),
    };
    let ms = run.gpu_ns.map_or("n/a".to_owned(), |ns| format!("{:.6}", ns / 1e6));
    println!("kernel={label} wave={wave} text_dwords={dwords} fnv1a64={:#018x} gpu_ms={ms} reps={REPS} stable={}", fnv1a64(&run.out), run.stable);
    if let Some(s) = &sections {
        println!("  elf sections: {}", s.iter().map(|(n, d)| format!("{n}={}B", d.len())).collect::<Vec<_>>().join(" "));
    }
    if let Some(dir) = dump {
        let stem = dir.join(format!("{label}.w{wave}"));
        let put = |ext: &str, bytes: &[u8]| std::fs::write(format!("{}.{ext}", stem.display()), bytes);
        put("out.bin", &run.out.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())?;
        if let Some(isa) = &run.isa {
            put("elf", &isa.binary)?;
            put("disasm.txt", isa.disasm.as_bytes())?;
            if let Some(t) = text {
                put("text.bin", t)?;
            }
        }
    }
    Ok(run.stable)
}

/// `oracle run-corpus [--uuid <hex>] [--wave 32|64] [--dump-dir <dir>] [--validate]`.
///
/// Every module is checked with `spirv-val` whether or not `--validate` is given (the flag is accepted for symmetry
/// with `run-spv`, where it is what turns validation on).
pub fn run_corpus(args: &[String]) -> Res<bool> {
    let ctx = gpu::open(parse_uuid(opt(args, "--uuid").unwrap_or(AMD_IGPU))?)?;
    let wave = parse_wave(opt(args, "--wave"))?;
    let dump = opt(args, "--dump-dir").map(PathBuf::from);
    if let Some(d) = &dump {
        std::fs::create_dir_all(d)?;
    }
    let effective = wave.unwrap_or(ctx.caps.subgroup_size);
    println!(
        "device={} subgroup_default={} subgroup_range={}..{} require_sg={} amd_shader_info={} bda={} broadcast_dynamic_id={} denorm_preserve_f32={} denorm_ftz_f32={}",
        ctx.name, ctx.caps.subgroup_size, ctx.caps.sg_range.0, ctx.caps.sg_range.1, ctx.caps.can_require_sg, ctx.caps.amd_info, ctx.caps.bda, ctx.caps.broadcast_dyn, ctx.caps.denorm_preserve, ctx.caps.denorm_ftz
    );
    let dir = scratch()?;
    let (mut passed, mut skipped, mut failed) = (0, 0, 0);
    for k in &KERNELS {
        let supported = ctx.caps.bda && match k.need {
            Need::Nothing => true,
            Need::Bda => ctx.caps.bda,
            Need::Subgroup => ctx.caps.sg_ops,
            Need::DenormPreserve => ctx.caps.denorm_preserve,
            Need::DenormFtz => ctx.caps.denorm_ftz,
        };
        if !supported {
            println!("kernel={} wave={effective} status=skipped (unsupported by device)", k.name);
            skipped += 1;
            continue;
        }
        let result = compile(&dir, k.name, &format!("{COMMON}{}{}", k.prelude, k.body), k.capability).and_then(|spv| {
            let push = push_block(k.abc);
            let spec = Spec { spv: &spv, input: &input(), out_words: OUT_WORDS, push: &push, push_bytes: None, groups_x: GROUPS, req_subgroup: wave, full: true, reps: REPS };
            let run = ctx.run(&spec)?;
            report(k.name, effective, &run, dump.as_deref())
        });
        match result {
            Ok(true) => passed += 1,
            Ok(false) => {
                println!("kernel={} wave={effective} status=FAILED (output differs between repetitions)", k.name);
                failed += 1;
            }
            Err(e) => {
                println!("kernel={} wave={effective} status=FAILED ({e})", k.name);
                failed += 1;
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    println!("summary: device={} wave={effective} passed={passed} skipped={skipped} failed={failed}", ctx.name);
    Ok(failed == 0)
}

/// Parses `--push-hex`: comma-separated 32-bit hex words, `@in` / `@out` for buffer device addresses.
fn parse_push(s: &str) -> Res<Vec<Push>> {
    s.split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| match t.trim() {
            "@in" => Ok(Push::InAddr),
            "@out" => Ok(Push::OutAddr),
            h => u32::from_str_radix(h.trim_start_matches("0x"), 16).map(Push::Word).map_err(|e| format!("bad push word `{h}`: {e}").into()),
        })
        .collect()
}

/// `oracle run-spv <file.spv> --inputs <in.bin> --out <out.bin> [--uuid <hex>] [--local-x N] [--groups-x G]
/// [--req-subgroup 32|64] [--push-hex w,w,@in,@out] [--push-bytes N] [--out-bytes N] [--dump-dir <dir>] [--validate]`.
///
/// Runs any compute SPIR-V (entry `main`, binding 0 = input SSBO, binding 1 = output SSBO) on the chosen device.
/// `--local-x` is the shader's `local_size_x` (default 64): it sets the default group count (`ceil(input words /
/// local-x)`) and decides whether full subgroups can be requested. The output buffer is as large as the input unless
/// `--out-bytes` says otherwise. The push-constant range is as large as `--push-hex` unless `--push-bytes N` zero-pads it
/// to `N` bytes (an error when `--push-hex` is longer or `N` exceeds the device's `maxPushConstantsSize`).
/// `spirv-val` always runs before the module reaches the driver (`--validate` is accepted and redundant).
pub fn run_spv(args: &[String]) -> Res<bool> {
    let file = args.get(1).ok_or("usage: oracle run-spv <file.spv> --inputs <in.bin> --out <out.bin> [options]")?;
    validate(file)?;
    let spv = words(&std::fs::read(file)?);
    let input = words(&std::fs::read(opt(args, "--inputs").ok_or("--inputs <in.bin> is required")?)?);
    let out_path = opt(args, "--out").ok_or("--out <out.bin> is required")?;
    let num = |name: &str, default: u32| -> Res<u32> { opt(args, name).map_or(Ok(default), |v| v.parse::<u32>().map_err(|e| format!("{name}: {e}").into())) };
    let local_x = num("--local-x", 64)?.max(1);
    let groups = num("--groups-x", (input.len() as u32).div_ceil(local_x).max(1))?;
    let out_words = (num("--out-bytes", (input.len() * 4) as u32)? as usize).div_ceil(4);
    let wave = parse_wave(opt(args, "--req-subgroup"))?;
    let push = opt(args, "--push-hex").map_or(Ok(Vec::new()), parse_push)?;
    let push_bytes = opt(args, "--push-bytes").map(|v| v.parse::<u32>().map_err(|e| format!("--push-bytes: {e}"))).transpose()?;
    let ctx = gpu::open(parse_uuid(opt(args, "--uuid").unwrap_or(AMD_IGPU))?)?;
    let spec = Spec { spv: &spv, input: &input, out_words, push: &push, push_bytes, groups_x: groups, req_subgroup: wave, full: wave.is_some_and(|w| local_x % w == 0), reps: REPS };
    let run = ctx.run(&spec)?;
    std::fs::write(out_path, run.out.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())?;
    println!("device={}", ctx.name);
    let dump = opt(args, "--dump-dir").map(PathBuf::from);
    if let Some(d) = &dump {
        std::fs::create_dir_all(d)?;
    }
    let stem = Path::new(file).file_stem().map_or("shader".into(), |s| s.to_string_lossy().into_owned());
    report(&stem, wave.unwrap_or(ctx.caps.subgroup_size), &run, dump.as_deref())
}
