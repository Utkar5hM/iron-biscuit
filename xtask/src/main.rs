//! Repository guardrails, run as `cargo xtask check`.
//!
//! Checks every tracked or untracked-but-not-ignored file:
//! - no binary content (NUL byte in the first 8 KiB) and no file over 1 MiB;
//! - no prohibited extensions (executables, objects, archives, shader binaries, console containers);
//! - no file whose name matches the quarantine list in `QUARANTINED_NAMES`;
//! - line caps: source files 1,500 lines (decision D8), spec notes 200 lines (warning above 150, `CLAUDE.md`).

use std::path::Path;
use std::process::{Command, ExitCode};

const MAX_BYTES: u64 = 1024 * 1024;
const SOURCE_EXTS: &[&str] = &["rs", "c", "cc", "cpp", "h", "hpp", "glsl", "hlsl", "comp", "py", "toml"];
const SOURCE_CAP: usize = 1500;
const SPEC_CAP: usize = 200;
const SPEC_SOFT_CAP: usize = 150;
const BANNED_EXTS: &[&str] = &[
    "exe", "dll", "so", "dylib", "lib", "a", "o", "obj", "pdb", "bin", "dxil", "dxbc", "cso", "spv", "elf", "zip",
    "7z", "rar", "tar", "gz", "xz", "zst", "iso", "xvd", "xvc", "msixvc", "rpf", "ttpf", "pak", "bk2", "awc",
];
const QUARANTINED_NAMES: &[&str] = &["bcpack-tables", "bcpack_tables", "crash-addresses"];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("check") => run_check(),
        Some(other) => {
            eprintln!("unknown command `{other}`; usage: cargo xtask check");
            ExitCode::FAILURE
        }
    }
}

fn run_check() -> ExitCode {
    let files = match listed_files() {
        Ok(files) => files,
        Err(err) => {
            eprintln!("xtask: cannot list files with git: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    for file in &files {
        check_file(Path::new(file), &mut errors, &mut warnings);
    }
    for warning in &warnings {
        println!("warning: {warning}");
    }
    for error in &errors {
        println!("error: {error}");
    }
    println!("xtask check: {} files, {} errors, {} warnings", files.len(), errors.len(), warnings.len());
    if errors.is_empty() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

/// Tracked files plus untracked files that are not ignored, so a new blob is caught before it is committed.
fn listed_files() -> Result<Vec<String>, String> {
    let output = Command::new("git")
        .args(["ls-files", "-z", "--cached", "--others", "--exclude-standard"])
        .output()
        .map_err(|err| err.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    let mut files: Vec<String> = output
        .stdout
        .split(|byte| *byte == 0)
        .filter(|name| !name.is_empty())
        .map(|name| String::from_utf8_lossy(name).into_owned())
        .collect();
    files.sort();
    files.dedup();
    Ok(files)
}

fn check_file(path: &Path, errors: &mut Vec<String>, warnings: &mut Vec<String>) {
    let shown = path.display();
    let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();

    if QUARANTINED_NAMES.iter().any(|q| name.contains(q)) {
        errors.push(format!("{shown}: name matches the quarantine list"));
    }
    if BANNED_EXTS.contains(&ext.as_str()) {
        errors.push(format!("{shown}: prohibited file type `.{ext}`"));
    }
    let Ok(meta) = std::fs::metadata(path) else {
        return; // deleted in the working tree but still in the index
    };
    if meta.len() > MAX_BYTES {
        errors.push(format!("{shown}: {} bytes exceeds the {MAX_BYTES}-byte limit", meta.len()));
        return;
    }
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) => {
            errors.push(format!("{shown}: unreadable: {err}"));
            return;
        }
    };
    if bytes.iter().take(8192).any(|byte| *byte == 0) {
        errors.push(format!("{shown}: binary content is not allowed"));
        return;
    }
    let lines = bytes.iter().filter(|byte| **byte == b'\n').count();
    let in_specs = path.starts_with("docs/specs");
    if SOURCE_EXTS.contains(&ext.as_str()) && lines > SOURCE_CAP {
        errors.push(format!("{shown}: {lines} lines exceeds the {SOURCE_CAP}-line source cap; split it"));
    } else if in_specs && ext == "md" && lines > SPEC_CAP {
        errors.push(format!("{shown}: {lines} lines exceeds the {SPEC_CAP}-line spec cap"));
    } else if in_specs && ext == "md" && lines > SPEC_SOFT_CAP {
        warnings.push(format!("{shown}: {lines} lines is over the {SPEC_SOFT_CAP}-line spec-note target"));
    }
}
