//! `oracle l1 --check [--update] [--dump-dir <dir>]`: the L1 determinism gate (spec 15 §4, §7 check 9).
//!
//! The corpus is every `gfx-diff` case's VS and PS (the AMD iGPU draws each case once and leaves the driver's pipeline
//! ELFs in the dump directory) plus the hand-encoded ISA kernels (`Native32`, or `Native64` and `Paired64` for wave64),
//! each lifted with one fixed reference configuration. A child `oracle l1 --child <dir>` rebuilds the same entries
//! from those files without a GPU and lifts them; both processes' SPIR-V must be byte-equal. Each entry's SPIR-V
//! FNV-1a must then match the committed `(isa schema, lift schema, entry, code FNV, SPIR-V FNV)` list
//! (`tools/oracle/l1-hashes.txt`): a changed hash under the same schema pair fails the gate, and a schema bump or a new
//! driver build fails until `--update` rewrites the list.

use crate::corpus::{self, AMD_IGPU};
use crate::diff::Case;
use crate::gfx_diff::{self, CASES};
use crate::{Res, gpu, isa_kernels};
use biscuit_isa::MaskWidth;
use biscuit_lift::{HostFloatCaps, LiftConfig, TargetCaps, WaveStrategy, lift_program};
use std::path::{Path, PathBuf};
use std::process::Command;

const LIST: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/l1-hashes.txt");

/// One corpus entry: name, guest code and reference configuration.
type Entry = (String, Vec<u32>, LiftConfig);

/// The reference configuration: default host float caps and every target capability (both GPUs have them [M]).
fn reference(cfg: &LiftConfig) -> LiftConfig {
    let target =
        TargetCaps { float16: true, float16_controls: true, nonuniform_indexing: true, cube_array: true, ..TargetCaps::default() };
    LiftConfig { host: HostFloatCaps::default(), target, ..cfg.clone() }
}

/// Every entry, rebuilt from the dumped ELFs in `dir` and the built-in ISA kernels.
fn entries(dir: &Path) -> Result<Vec<Entry>, String> {
    let mut out = Vec::new();
    for case in &CASES {
        let read = |st: &str| {
            let p = gfx_diff::elf_path(dir, case.name, st);
            std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
        };
        let (vs, ps) = (read("vs")?, read("ps")?);
        let stages = gfx_diff::stages_from_elfs(case, [&vs, &ps]).map_err(|e| format!("{}: {e}", case.name))?;
        for (s, st) in stages.into_iter().zip(["vs", "ps"]) {
            out.push((format!("{}.{st}", case.name), s.code, reference(&s.cfg)));
        }
    }
    for Case { name, code, base, error, .. } in isa_kernels::cases() {
        if let Some(e) = error {
            return Err(format!("{name}: {e}"));
        }
        let strategies: &[WaveStrategy] = match base.wave {
            MaskWidth::Wave32 => &[WaveStrategy::Native32],
            MaskWidth::Wave64 => &[WaveStrategy::Native64, WaveStrategy::Paired64],
        };
        for &strategy in strategies {
            out.push((format!("{name}.{strategy:?}"), code.clone(), reference(&LiftConfig { strategy, ..base.clone() })));
        }
    }
    Ok(out)
}

/// The lift of one entry as bytes: SPIR-V words then the binding description's debug text, or the error.
fn lift_bytes(code: &[u32], cfg: &LiftConfig) -> Result<(Vec<u32>, Vec<u8>), String> {
    let out = lift_program(code, cfg).map_err(|e| e.to_string())?;
    let mut bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend_from_slice(format!("{:?}", out.binding).as_bytes());
    Ok((out.spirv, bytes))
}

fn child_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.l1child"))
}

/// `oracle l1 --child <dir>`: lifts every entry and writes its bytes (or `ERR <message>`) next to the ELFs.
fn child(dir: &Path) -> Res<bool> {
    for (name, code, cfg) in entries(dir)? {
        let bytes = match lift_bytes(&code, &cfg) {
            Ok((_, b)) => b,
            Err(e) => format!("ERR {e}").into_bytes(),
        };
        std::fs::write(child_path(dir, &name), bytes)?;
    }
    Ok(true)
}

/// One list line: `(isa schema, lift schema, code FNV, SPIR-V FNV)`.
type Listed = (u16, u16, u64, u64);

/// The committed list, per entry name.
fn read_list() -> Res<Vec<(String, Listed)>> {
    let text = match std::fs::read_to_string(LIST) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };
    let mut out = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16);
        let [isa, lift, name, code, spv] = f[..] else { return Err(format!("bad l1 list line `{line}`").into()) };
        out.push((name.to_owned(), (isa.parse()?, lift.parse()?, hex(code)?, hex(spv)?)));
    }
    Ok(out)
}

/// `oracle l1`.
pub fn l1(args: &[String]) -> Res<bool> {
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    if let Some(dir) = opt("--child") {
        return child(Path::new(dir));
    }
    if !args.iter().any(|a| a == "--check") {
        return Err("usage: oracle l1 --check [--update] [--dump-dir <dir>]".into());
    }
    let update = args.iter().any(|a| a == "--update");
    let dir = match opt("--dump-dir") {
        Some(d) => PathBuf::from(d),
        None => corpus::scratch()?.join("l1"),
    };
    std::fs::create_dir_all(&dir)?;
    {
        let amd = gpu::open(corpus::parse_uuid(AMD_IGPU)?)?;
        gfx_diff::dump_for_l1(&amd, &dir)?;
    }
    let entries = entries(&dir)?;
    let mine: Vec<_> = entries.iter().map(|(_, code, cfg)| lift_bytes(code, cfg)).collect();
    let status = Command::new(std::env::current_exe()?).arg("l1").arg("--child").arg(&dir).status()?;
    if !status.success() {
        return Err(format!("child oracle l1 failed: {status}").into());
    }
    let schema = (biscuit_isa::SCHEMA_VERSION, biscuit_lift::SCHEMA_VERSION);
    let list = read_list()?;
    let mut failed = 0;
    let mut rows = Vec::new();
    println!("l1: isa schema {} lift schema {}, {} entries, list {LIST}", schema.0, schema.1, entries.len());
    for ((name, code, _), got) in entries.iter().zip(&mine) {
        let theirs = std::fs::read(child_path(&dir, name))?;
        let (spirv, bytes) = match got {
            Ok((s, b)) => (s, b),
            Err(e) => {
                println!("{name:<40} LIFT-ERROR {e}");
                failed += 1;
                continue;
            }
        };
        let (cf, sf) = (corpus::fnv1a64(code), corpus::fnv1a64(spirv));
        rows.push(format!("{} {} {name} {cf:#018x} {sf:#018x}", schema.0, schema.1));
        let same = *bytes == theirs;
        let listed = list.iter().find(|(n, _)| n == name).map(|(_, v)| *v);
        let verdict = match listed {
            _ if !same => "MISMATCH between processes",
            None => "not in the list (run --update)",
            Some((i, l, _, _)) if (i, l) != schema => "schema bumped (run --update)",
            Some((_, _, c, _)) if c != cf => "guest code changed: new driver build? (run --update)",
            Some((_, _, _, s)) if s != sf => "SPIR-V changed without a schema bump",
            Some(_) => "ok",
        };
        let ok = verdict == "ok" || (update && same);
        failed += usize::from(!ok);
        let verdict = if ok && verdict != "ok" { "updated" } else { verdict };
        println!("{name:<40} code {cf:#018x} spirv {sf:#018x} {:>6} words | {verdict}", spirv.len());
    }
    let stale = list.iter().filter(|(n, _)| !entries.iter().any(|(e, _, _)| e == n)).count();
    if stale > 0 && !update {
        println!("{stale} list entries are not in the corpus (run --update)");
        failed += 1;
    }
    if update && failed == 0 {
        let head = "# oracle l1 --check: isa schema, lift schema, entry, guest code FNV-1a, SPIR-V FNV-1a (reference config).\n";
        std::fs::write(LIST, format!("{head}{}\n", rows.join("\n")))?;
        println!("l1: wrote {} entries to {LIST}", rows.len());
    }
    println!("summary: l1 entries={} failed={failed}", entries.len());
    Ok(failed == 0)
}
