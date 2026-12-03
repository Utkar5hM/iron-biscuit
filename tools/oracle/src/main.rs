//! `oracle`: thin runner over external, independently maintained tools, used as test oracles.
//!
//! - `oracle asm <file.s> [--mcpu gfx1030]`: assemble with `llvm-mc` and print encodings.
//! - `oracle disasm <bytes.txt> [--mcpu gfx1030]`: disassemble `[0x..,0x..]` byte lists with `llvm-mc`.
//! - `oracle objdump <code-object> [--mcpu gfx1030]`: disassemble an AMDGPU ELF with `llvm-objdump`.
//! - `oracle roundtrip <file.s> [--mcpu gfx1030]`: assemble, disassemble the bytes, compare instruction text.
//!   Later, our decoder's output is compared against the same disassembly (`docs/decisions/D7-verification.md`).
//! - `oracle spirv-val <file.spv> [--target-env vulkan1.3]`: structural SPIR-V validation.
//!
//! - `oracle run-corpus [--uuid <hex>] [--wave 32|64] [--dump-dir <dir>] [--validate]`: compile the built-in GLSL corpus
//!   (`corpus/`), run it on a real GPU selected by Vulkan UUID (default: the AMD RDNA2 iGPU) and print golden-output hashes,
//!   GPU timestamps and, with `VK_AMD_shader_info`, the driver's ELF `.text` and disassembly (see `corpus.rs`).
//! - `oracle run-spv <file.spv> --inputs <in.bin> --out <out.bin> [--uuid <hex>] [--local-x N] [--groups-x G]
//!   [--req-subgroup 32|64] [--push-hex ...] [--push-bytes N]`: run any compute SPIR-V (always `spirv-val`-checked first) on either GPU with the same ABI.
//!
//! - `oracle diff [--wave 32|64|both] [--validate] [--bench] [--spirv-opt] [--dump-dir <dir>] [--only <name>]`: decode
//!   and lift the AMD driver's own RDNA2 code for every corpus kernel plus the hand-encoded ISA kernels, then run the
//!   lifted SPIR-V on the RDNA2 iGPU and on the RTX 5070 (one device at a time) and compare bit-for-bit with the
//!   native output (see `diff.rs`). `--spirv-opt` adds the Spec 24 C1 size and lift-latency summary.
//! - `oracle gfx-diff [--device amd|rtx|both] [--validate] [--bench] [--spirv-opt] [--plant-swapped-export]
//!   [--only <name>] [--dump-dir <dir>]`: the same for paired VS + PS pipelines drawn into an `R8G8B8A8_UNORM` target, the AMD
//!   iGPU's native draw being the golden (see `gfx_diff.rs`).
//! - `oracle l1 --check [--update] [--dump-dir <dir>]`: lift the VS + PS and ISA-kernel corpus in two processes,
//!   compare the bytes and check each SPIR-V hash against the committed `l1-hashes.txt` (see `l1.rs`).
//!
//! Tools are found on `PATH` or through `LLVM_MC`, `LLVM_OBJDUMP`, `SPIRV_VAL`, `GLSLANG_VALIDATOR`. Use `--mcpu gfx1013` for the
//! GFX10.1-family target as well as `gfx1030`.

mod corpus;
mod diff;
mod elf;
mod gfx_diff;
mod gfxrun;
mod gpu;
mod isa_kernels;
mod l1;
mod pal;

use std::process::{Command, ExitCode};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("oracle: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Res<bool> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run-corpus") => return corpus::run_corpus(&args),
        Some("run-spv") => return corpus::run_spv(&args),
        Some("diff") => return diff::diff(&args),
        Some("gfx-diff") => return gfx_diff::gfx_diff(&args),
        Some("l1") => return l1::l1(&args),
        _ => {}
    }
    let mcpu = opt(&args, "--mcpu").unwrap_or("gfx1030").to_owned();
    let cpu = format!("-mcpu={mcpu}");
    let file = args.get(1).ok_or("missing input file; see the module docs for usage")?;
    let mc = tool("LLVM_MC", "llvm-mc");
    match args.first().map(String::as_str) {
        Some("asm") => passthrough(&mc, &["-triple=amdgcn", &cpu, "--show-encoding", file]),
        Some("disasm") => passthrough(&mc, &["-triple=amdgcn", &cpu, "--disassemble", file]),
        Some("objdump") => passthrough(&tool("LLVM_OBJDUMP", "llvm-objdump"), &["-d", &cpu, file]),
        Some("spirv-val") => {
            let env = format!("--target-env={}", opt(&args, "--target-env").unwrap_or("vulkan1.3"));
            passthrough(&tool("SPIRV_VAL", "spirv-val"), &[&env, file])
        }
        Some("roundtrip") => roundtrip(&mc, &cpu, file),
        _ => Err("usage: oracle <asm|disasm|objdump|roundtrip|spirv-val|run-corpus|run-spv|diff|gfx-diff|l1> <file> [--mcpu gfx1030]".into()),
    }
}

/// Value following `name` in `args`.
pub(crate) fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

pub(crate) fn tool(env: &str, default: &str) -> String {
    std::env::var(env).unwrap_or_else(|_| default.to_owned())
}

pub(crate) fn capture(program: &str, args: &[&str]) -> Res<(bool, String)> {
    let out = Command::new(program).args(args).output().map_err(|e| format!("cannot run `{program}`: {e}"))?;
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    Ok((out.status.success(), text))
}

fn passthrough(program: &str, args: &[&str]) -> Res<bool> {
    let (ok, text) = capture(program, args)?;
    print!("{text}");
    Ok(ok)
}

/// Assembles `file`, feeds the encodings back to the disassembler and compares the instruction text.
fn roundtrip(mc: &str, cpu: &str, file: &str) -> Res<bool> {
    let (ok, asm) = capture(mc, &["-triple=amdgcn", cpu, "--show-encoding", file])?;
    if !ok {
        print!("{asm}");
        return Ok(false);
    }
    let mut expected = Vec::new();
    let mut bytes = String::new();
    for line in asm.lines() {
        if let Some((inst, enc)) = line.split_once("; encoding:") {
            expected.push(normalise(inst));
            bytes.push_str(enc.trim().trim_start_matches('[').trim_end_matches(']'));
            bytes.push(',');
        }
    }
    let dir = std::env::temp_dir().join(format!("biscuit-oracle-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let bytes_path = dir.join("bytes.txt");
    std::fs::write(&bytes_path, bytes.trim_end_matches(','))?;
    let path = bytes_path.to_string_lossy().into_owned();
    let (ok, dis) = capture(mc, &["-triple=amdgcn", cpu, "--disassemble", &path])?;
    std::fs::remove_dir_all(&dir)?;
    if !ok {
        print!("{dis}");
        return Ok(false);
    }
    let actual: Vec<String> =
        dis.lines().map(normalise).filter(|l| !l.is_empty() && !l.starts_with('.')).collect();
    let mut mismatches = 0;
    for (i, want) in expected.iter().enumerate() {
        let got = actual.get(i).map(String::as_str).unwrap_or("<missing>");
        if got != want {
            mismatches += 1;
            println!("#{i}: assembled `{want}`, disassembled `{got}`");
        }
    }
    println!("roundtrip {cpu}: {} instructions, {mismatches} mismatches", expected.len());
    Ok(mismatches == 0 && actual.len() == expected.len())
}

fn normalise(line: &str) -> String {
    line.split(';').next().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ")
}

