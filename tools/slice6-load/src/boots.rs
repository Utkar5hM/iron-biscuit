//! `--boots N`: N deterministic boots of `guest1`, each in a fresh process (spec 17 §8), and the child side of one.
//! A boot loads the image, runs its services mode and its three aliasing phases through the engine's boundary (no GPU),
//! and retires everything; the child prints one `boot-once` line. The parent checks that every line says the same.

use crate::Res;
use crate::boot;
use biscuit_os::BasePolicy;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// The guest to boot: `--guest`, else `guest1.exe` next to this executable (Cargo puts both in `target/<profile>`).
pub fn guest_path(arg: Option<&Path>) -> Res<PathBuf> {
    if let Some(p) = arg {
        return Ok(p.to_path_buf());
    }
    let exe = std::env::current_exe()?;
    let dir = exe.parent().ok_or("this executable has no directory")?;
    let found = [dir.to_path_buf(), dir.join("..").join("release"), dir.join("..").join("debug")]
        .into_iter()
        .map(|d| d.join("guest1.exe"))
        .find(|p| p.is_file());
    found.ok_or_else(|| "guest1.exe not found next to slice6-load.exe: run `cargo build -p biscuit-guests` or pass --guest".into())
}

/// One boot in this process: prints `boot-once ...` and returns whether it passed.
pub fn boot_once(guest: &Path) -> Res<bool> {
    let bytes = std::fs::read(guest)?;
    let work = std::env::temp_dir().join(format!("biscuit-slice6-boot-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    let process = boot::install(&work.join("scratch"), None, &boot::svc_config(&work.join("saves")))?;
    let boot = boot::boot_once(process, &bytes, BasePolicy::ForceRelocate);
    let _ = std::fs::remove_dir_all(&work);
    let boot = boot?;
    println!(
        "boot-once digest={:016x} ok={} traps={} probes={} load_us={} tls_us={} relocs={} imports={} trampolines={} failures={:?} leaks={:?}",
        boot.digest,
        boot.ok(),
        boot.traps,
        boot.probes,
        boot.stats.load_time().as_micros(),
        boot.stats.tls.as_micros(),
        boot.stats.relocs,
        boot.stats.imports,
        boot.stats.trampolines,
        boot.failures,
        boot.leaks
    );
    Ok(boot.ok() && boot.traps == 0)
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split_whitespace().find_map(|w| w.strip_prefix(key)?.strip_prefix('='))
}

/// Runs `n` child boots and compares them.
pub fn run(guest: &Path, n: u32) -> Res<bool> {
    let exe = std::env::current_exe()?;
    let (mut digests, mut load, mut tls) = (Vec::new(), Vec::new(), Vec::new());
    let mut bad = 0u32;
    for i in 0..n {
        let out = Command::new(&exe).arg("--boot-once").arg("--guest").arg(guest).output()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let line = text.lines().find(|l| l.starts_with("boot-once "));
        let ok = out.status.success()
            && line.is_some_and(|l| field(l, "ok") == Some("true") && field(l, "traps") == Some("0") && field(l, "probes") == Some("1") && field(l, "trampolines") == Some("0"));
        let Some(line) = line.filter(|_| ok) else {
            bad += 1;
            println!("boot {i}: FAILED (exit {:?}): {}{}", out.status.code(), text.trim(), String::from_utf8_lossy(&out.stderr).trim());
            continue;
        };
        digests.push(field(line, "digest").unwrap_or_default().to_owned());
        let micros = |k: &str| Duration::from_micros(field(line, k).and_then(|v| v.parse().ok()).unwrap_or(u64::MAX));
        load.push(micros("load_us"));
        tls.push(micros("tls_us"));
    }
    let identical = digests.windows(2).all(|w| w[0] == w[1]);
    let (l50, l99) = (boot::percentile(&mut load, 50), boot::percentile(&mut load, 99));
    let (t50, t99) = (boot::percentile(&mut tls, 50), boot::percentile(&mut tls, 99));
    let fast = l99 < Duration::from_millis(10);
    let pass = bad == 0 && !digests.is_empty() && identical && fast;
    println!(
        "boots: {n} requested, {} passed, {bad} failed; results identical: {identical} (digest {}); traps 0, probes 1 each (the planted dynamic miss)",
        digests.len(),
        digests.first().map_or("-", String::as_str)
    );
    println!("load (validate + map + relocate + bind + protect + unwind) p50 {l50:?} p99 {l99:?} (budget < 10 ms: {}); TLS donor p50 {t50:?} p99 {t99:?}", if fast { "met" } else { "MISSED" });
    println!("boots: {}", if pass { "PASS" } else { "FAIL" });
    Ok(pass)
}
