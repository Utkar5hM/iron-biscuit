//! Builds the guest executables (`bins/`, a nested workspace with `panic = "abort"`) into this package's
//! `OUT_DIR` and hands their paths to the library as `BISCUIT_GUEST{1,2,3}_EXE` and `BISCUIT_GUEST1_TRAP_EXE`. The nested
//! build has its own target directory, so it never waits on the lock of the outer build.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Set for the nested build: there the library is only the guests' fixture ABI and builds nothing.
const NESTED: &str = "BISCUIT_GUESTS_NESTED";

fn emit(guest1: &str, trap: &str, guest2: &str, guest3: &str) {
    println!("cargo:rustc-env=BISCUIT_GUEST3_EXE={guest3}");
    println!("cargo:rustc-env=BISCUIT_GUEST2_EXE={guest2}");
    println!("cargo:rustc-env=BISCUIT_GUEST1_EXE={guest1}");
    println!("cargo:rustc-env=BISCUIT_GUEST1_TRAP_EXE={trap}");
}

/// Every file under `dir` (sources and manifests of the guests), for `rerun-if-changed`.
fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n != "target") {
                files(&p, out);
            }
        } else {
            out.push(p);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed={NESTED}");
    let windows_msvc = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    if std::env::var_os(NESTED).is_some() || !windows_msvc {
        emit("", "", "", "");
        return;
    }
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let bins = manifest.join("bins");
    let mut watched = vec![manifest.join("build.rs"), manifest.join("src").join("lib.rs")];
    files(&bins, &mut watched);
    for f in &watched {
        println!("cargo:rerun-if-changed={}", f.display());
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap_or_default()).join("guest-target");
    let release = std::env::var("PROFILE").as_deref() == Ok("release");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut cmd = Command::new(cargo);
    cmd.arg("build").arg("--offline").arg("--manifest-path").arg(bins.join("Cargo.toml")).arg("--target-dir").arg(&out);
    if release {
        cmd.arg("--release");
    }
    // A plain build of the guests: no wrapper, flags or target directory of the outer command (clippy, coverage) leak in.
    for var in ["RUSTC_WORKSPACE_WRAPPER", "RUSTC_WRAPPER", "CARGO_ENCODED_RUSTFLAGS", "RUSTFLAGS", "CARGO_TARGET_DIR", "CARGO_BUILD_TARGET", "CLIPPY_ARGS"] {
        cmd.env_remove(var);
    }
    // Its stdout would be read as build-script directives: only its diagnostics (stderr) are kept.
    cmd.env(NESTED, "1").stdout(std::process::Stdio::null());
    let status = cmd.status();
    if !status.as_ref().is_ok_and(|s| s.success()) {
        println!("cargo:warning=building the guest executables failed: {status:?}");
        std::process::exit(1);
    }
    let dir = out.join(if release { "release" } else { "debug" });
    let exe = |name: &str| dir.join(name).display().to_string();
    emit(&exe("guest1.exe"), &exe("guest1-trap.exe"), &exe("guest2.exe"), &exe("guest3.exe"));
}
