//! Compiles AMD AddrLib from an external Mesa checkout plus our shim, when `BISCUIT_ADDRLIB_DIR` is set.
//!
//! `BISCUIT_ADDRLIB_DIR` points at `mesa/src/amd/addrlib` (MIT, AMD). The sources are never copied into this repository.
//! Defines follow Mesa's `src/amd/addrlib/meson.build` (docs/specs/04 §B.2). Without the variable the crate still
//! builds, and the oracle reports that AddrLib is unavailable.

use std::path::{Path, PathBuf};

fn main() {
    println!("cargo::rustc-check-cfg=cfg(biscuit_addrlib)");
    println!("cargo::rerun-if-env-changed=BISCUIT_ADDRLIB_DIR");
    println!("cargo::rerun-if-changed=shim/biscuit_addr_shim.cpp");
    let Ok(dir) = std::env::var("BISCUIT_ADDRLIB_DIR") else {
        println!("cargo::warning=BISCUIT_ADDRLIB_DIR not set: building addrlib-oracle without AddrLib");
        return;
    };
    let root = PathBuf::from(dir);
    let mut sources = Vec::new();
    collect_cpp(&root.join("src"), &mut sources);
    if sources.is_empty() {
        println!("cargo::warning=no .cpp files under {}/src; is BISCUIT_ADDRLIB_DIR the addrlib directory?", root.display());
        return;
    }
    let mut build = cc::Build::new();
    build.cpp(true).std("c++17").warnings(false).files(&sources).file("shim/biscuit_addr_shim.cpp");
    for inc in ["inc", "src", "src/core", "src/chip/gfx9", "src/chip/r800", "src/chip/gfx10", "src/chip/gfx11", "src/chip/gfx12"] {
        build.include(root.join(inc));
    }
    build.define("ADDR_FASTCALL", Some("")).define("LITTLEENDIAN_CPU", None).define("DEBUG", Some("0"));
    build.compile("biscuit_addrlib");
    println!("cargo::rustc-cfg=biscuit_addrlib");
}

fn collect_cpp(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_cpp(&path, out);
        } else if path.extension().is_some_and(|e| e == "cpp") {
            out.push(path);
        }
    }
}
