//! Repository guardrails, run as `cargo xtask check`, and the internal shader build, `cargo xtask shaders`.
//!
//! `check` covers every tracked or untracked-but-not-ignored file:
//! - no binary content (NUL byte in the first 8 KiB) and no file over 1 MiB;
//! - no prohibited extensions (executables, objects, archives, shader binaries, console containers);
//! - no file whose name matches the quarantine list in `QUARANTINED_NAMES`;
//! - line caps: source files 1,500 lines (decision D8), spec notes 200 lines (warning above 150, `CLAUDE.md`);
//! - the downward-only crate dependency DAG of `crates/*` (`dag`).
//!
//! The only binaries allowed are the internal pipelines' SPIR-V in `SHADERS` (spec 12 §1): `shaders` compiles each
//! source with the Vulkan SDK's `glslc` and validates it with `spirv-val` (vulkan1.3 and vulkan1.4); `check` rebuilds
//! them the same way and fails unless the committed words match byte for byte.

mod dag;

use std::path::{Path, PathBuf};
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
/// Internal shaders: (GLSL source, committed SPIR-V), relative to the workspace root.
const SHADERS: &[(&str, &str)] = &[
    ("crates/gpu/shaders/detile.comp", "crates/gpu/shaders/detile.comp.spv"),
    ("crates/gpu/shaders/entropy.comp", "crates/gpu/shaders/entropy.comp.spv"),
];
/// `glslc` arguments; the output depends only on the source and the SDK version (no debug info, so no paths).
const GLSLC_ARGS: &[&str] = &["--target-env=vulkan1.3", "-O"];
/// Environments every internal shader must validate under.
const SPIRV_ENVS: &[&str] = &["vulkan1.3", "vulkan1.4"];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("check") => run_check(),
        Some("shaders") => run_shaders(),
        Some(other) => {
            eprintln!("unknown command `{other}`; usage: cargo xtask [check|shaders]");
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
    dag::check(&root(), &mut errors);
    check_shaders(&mut errors);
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
    // Internal SPIR-V is exempt from the blob rules only because `check_shaders` rebuilds it from source.
    let generated = SHADERS.iter().any(|(_, spv)| Path::new(spv) == path);
    if generated {
        return;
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

/// Workspace root (the parent of this crate).
fn root() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest.parent().unwrap_or(manifest).to_path_buf()
}

/// A Vulkan SDK tool: `$VULKAN_SDK/Bin` (Windows) or `$VULKAN_SDK/bin` when present, else from `PATH`.
fn sdk_tool(name: &str) -> PathBuf {
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        for dir in ["Bin", "bin"] {
            let exe = Path::new(&sdk).join(dir).join(if cfg!(windows) { format!("{name}.exe") } else { name.to_owned() });
            if exe.is_file() {
                return exe;
            }
        }
    }
    PathBuf::from(name)
}

/// Runs `tool` with `args`; the error carries its output.
fn run_tool(tool: &Path, args: &[&std::ffi::OsStr]) -> Result<(), String> {
    let out = Command::new(tool).args(args).output().map_err(|e| format!("cannot run {}: {e}", tool.display()))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!("{} failed:
{}{}", tool.display(), String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
    }
}

/// Compiles `src` with `glslc` and validates the result in every `SPIRV_ENVS`; returns the SPIR-V bytes.
fn build_shader(src: &Path, scratch: &Path) -> Result<Vec<u8>, String> {
    let out = scratch.join(src.file_name().map_or_else(|| "shader".into(), |n| n.to_string_lossy().into_owned()) + ".spv");
    let mut args: Vec<&std::ffi::OsStr> = GLSLC_ARGS.iter().map(std::ffi::OsStr::new).collect();
    args.extend([src.as_os_str(), "-o".as_ref(), out.as_os_str()]);
    run_tool(&sdk_tool("glslc"), &args)?;
    for env in SPIRV_ENVS {
        run_tool(&sdk_tool("spirv-val"), &["--target-env".as_ref(), env.as_ref(), out.as_os_str()])?;
    }
    std::fs::read(&out).map_err(|e| format!("{}: {e}", out.display()))
}

/// Builds every shader in a fresh scratch directory; `each` gets (committed path, rebuilt bytes).
fn with_built_shaders(mut each: impl FnMut(&str, Result<Vec<u8>, String>)) {
    let scratch = std::env::temp_dir().join(format!("xtask-shaders-{}", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(&scratch) {
        each("", Err(format!("cannot create {}: {e}", scratch.display())));
        return;
    }
    let root = root();
    for (src, spv) in SHADERS {
        each(spv, build_shader(&root.join(src), &scratch).map_err(|e| format!("{src}: {e}")));
    }
    let _ = std::fs::remove_dir_all(&scratch);
}

/// Rebuilds every internal shader and compares it with the committed SPIR-V.
fn check_shaders(errors: &mut Vec<String>) {
    let root = root();
    with_built_shaders(|spv, built| match built {
        Err(e) => errors.push(format!("shader rebuild: {e}")),
        Ok(words) => match std::fs::read(root.join(spv)) {
            Ok(committed) if committed == words => {}
            Ok(_) => errors.push(format!("{spv}: differs from its rebuilt source; run `cargo xtask shaders`")),
            Err(e) => errors.push(format!("{spv}: unreadable ({e}); run `cargo xtask shaders`")),
        },
    });
}

/// `cargo xtask shaders`: compiles, validates and writes every internal shader's committed SPIR-V.
fn run_shaders() -> ExitCode {
    let (root, mut failed) = (root(), false);
    with_built_shaders(|spv, built| {
        let result = built.and_then(|words| std::fs::write(root.join(spv), &words).map(|()| words.len()).map_err(|e| format!("{spv}: {e}")));
        match result {
            Ok(bytes) => println!("{spv}: {bytes} bytes, spirv-val {} ok", SPIRV_ENVS.join(" + ")),
            Err(e) => {
                eprintln!("error: {e}");
                failed = true;
            }
        }
    });
    if failed { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}
