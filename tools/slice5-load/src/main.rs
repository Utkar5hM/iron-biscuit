//! Slice 5 gate harness (Stage 5C, spec 15 §4-§7): the windowed swapchain, the 256-pipeline storm, the warm lookup
//! microbenchmark and the L1 + L2 cache fault checks, on one device at a time.
//!
//! - `--mode present` (default): a visible Win32 window, 8 scripted resizes and 2 minimize / restore cycles (check 9);
//!   `--frames N` rendered frames (default 2000). `--plant-wsi-semaphore` omits the acquire wait (check 13).
//! - `--mode storm`: 256 distinct pipelines compiled by workers while the submit thread runs frames (check 8).
//! - `--mode warm-lookup`: p50 / p99 of L1 memory hit + known-desc request + poll, n = 200 (check 7).
//! - `--mode cache-faults`: L1 and L2 corruption faults, each rejected with its exact reason (check 10).
//! - `--mode all`: cache-faults, warm-lookup, storm, then present.
//!
//! Every mode prints the L1 and compiler statistics (`cache[...]` lines). With `--cache-dir` the L1 and L2 files persist:
//! a second run against the same directory shows 0 lifts, the L2 file accepted and a lower total compile time (check 11).
//! `--validate` re-runs the command under the Khronos validation layer with synchronization validation (implicit layers
//! off) and counts `VUID-` / `SYNC-HAZARD` reports.

mod cli;
mod faults;
mod gfx;
#[cfg(windows)]
mod present;
mod render;
mod shaders;
mod stats;
mod storm;
mod warm;
#[cfg(windows)]
mod window;

use biscuit_gpu::{Candidate, Choice, Device};
use cli::{Args, Cli, DeviceSel, Mode};
use std::path::PathBuf;
use std::process::ExitCode;

/// Harness result type.
pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Set in the validated child process.
const VALIDATING: &str = "BISCUIT_SLICE5_VALIDATING";

#[cfg(not(windows))]
mod present {
    pub fn run_windowed(_: &crate::cli::Args, _: &biscuit_gpu::Candidate, _: &std::path::Path) -> crate::Res<bool> {
        Err("the present mode needs a Win32 window: Windows only".into())
    }
}

fn hex_uuid(s: &str) -> Option<[u8; 16]> {
    let mut out = [0u8; 16];
    if s.len() != 32 {
        return None;
    }
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

fn is_amd(c: &Candidate) -> bool {
    let n = c.name.to_ascii_lowercase();
    n.contains("amd") || n.contains("radeon")
}

fn is_nvidia(c: &Candidate) -> bool {
    let n = c.name.to_ascii_lowercase();
    n.contains("nvidia") || n.contains("rtx") || n.contains("geforce")
}

/// The devices `sel` names, in enumeration order.
fn select(sel: &DeviceSel, all: &[Candidate]) -> Res<Vec<Candidate>> {
    let pick: Vec<Candidate> = match sel {
        DeviceSel::Auto => all.to_vec(),
        DeviceSel::Index(i) => all.get(*i).cloned().into_iter().collect(),
        DeviceSel::Uuid(u) => {
            let want = hex_uuid(u).ok_or("bad UUID")?;
            all.iter().filter(|c| c.uuid == want).cloned().collect()
        }
        DeviceSel::Nvidia => all.iter().filter(|c| is_nvidia(c)).cloned().collect(),
        DeviceSel::Amd => all.iter().filter(|c| is_amd(c)).cloned().collect(),
    };
    if pick.is_empty() {
        return Err(format!("no device matches {sel:?}").into());
    }
    Ok(pick)
}

/// The cache directory of one device run: `--cache-dir` (kept), else a temporary one (removed afterwards).
fn cache_dir(a: &Args, c: &Candidate) -> (PathBuf, bool) {
    match &a.cache_dir {
        Some(p) => (p.clone(), false),
        None => {
            let tag: String = c.uuid.iter().take(4).map(|b| format!("{b:02x}")).collect();
            (std::env::temp_dir().join(format!("biscuit-slice5-load-{}-{tag}", std::process::id())), true)
        }
    }
}

fn describe(dev: &Device) {
    println!(
        "device: {} ({}), constant path {:?}, image backend {}, identity {:04x}:{:04x} driver {:#x}",
        dev.name,
        dev.driver,
        dev.binding.path,
        if dev.binding.heap.is_some() { "descriptor heap" } else { "push descriptors" },
        dev.identity.vendor_id,
        dev.identity.device_id,
        dev.identity.driver_version
    );
}

fn run_device(a: &Args, c: &Candidate) -> Res<bool> {
    let (dir, temp) = cache_dir(a, c);
    println!("cache dir: {} ({})", dir.display(), if temp { "temporary" } else { "persisted: a second run verifies the warm caches" });
    let mut ok = true;
    if matches!(a.mode, Mode::Storm | Mode::CacheFaults | Mode::WarmLookup | Mode::All) {
        let dev = Device::new(Choice::Uuid(c.uuid))?;
        describe(&dev);
        if matches!(a.mode, Mode::CacheFaults | Mode::All) {
            ok &= faults::run(&dev, &dir)?;
        }
        if matches!(a.mode, Mode::WarmLookup | Mode::All) {
            ok &= warm::run(&dev, &dir)?;
        }
        if matches!(a.mode, Mode::Storm | Mode::All) {
            ok &= storm::run(&dev, &dir)?;
        }
    }
    if matches!(a.mode, Mode::Present | Mode::All) {
        ok &= present::run_windowed(a, c, &dir)?;
    }
    if temp {
        let _ = std::fs::remove_dir_all(&dir);
    }
    println!("device done: {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

fn run(a: &Args) -> Res<bool> {
    if a.validate && std::env::var_os(VALIDATING).is_none() {
        return validated(a);
    }
    let all = biscuit_gpu::list()?;
    let mut ok = true;
    for c in select(&a.device, &all)? {
        println!("== {} ==", c.name);
        match run_device(a, &c) {
            Ok(pass) => ok &= pass,
            Err(e) => {
                println!("device error: {e}");
                ok = false;
            }
        }
    }
    Ok(ok)
}

/// Re-runs this command under the Khronos validation layer with synchronization validation and counts its reports. Without
/// `--plant-wsi-semaphore` the run passes only with 0 `VUID-` and 0 `SYNC-HAZARD` reports; with it, only when the layer
/// reports at least one (check 13).
fn validated(a: &Args) -> Res<bool> {
    let exe = std::env::current_exe()?;
    let out = std::process::Command::new(exe)
        .args(std::env::args().skip(1))
        .env(VALIDATING, "1")
        .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_KHRONOS_VALIDATION_VALIDATE_SYNC", "true")
        .env("VK_KHRONOS_VALIDATION_REPORT_FLAGS", "error,warn")
        .env("VK_KHRONOS_VALIDATION_DEBUG_ACTION", "VK_DBG_LAYER_ACTION_LOG_MSG")
        .env("VK_KHRONOS_VALIDATION_ENABLE_MESSAGE_LIMIT", "false")
        .env("VK_LOADER_DEBUG", "layer")
        .output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let (mut loaded, mut vuid, mut hazard, mut other) = (0, 0, 0, 0);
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
    let pass = if a.plant_wsi_semaphore {
        let detected = vuid + hazard > 0;
        println!("plant-wsi-semaphore: {} ({vuid} VUID, {hazard} SYNC-HAZARD reported) -> {}", if detected { "reported by the validation layer" } else { "nothing reported" }, if detected { "DETECTED" } else { "NOT DETECTED" });
        detected
    } else {
        vuid == 0 && hazard == 0 && other == 0
    };
    Ok(out.status.success() && loaded >= 1 && pass)
}

fn main() -> ExitCode {
    match cli::parse(std::env::args().skip(1)) {
        Ok(Cli::Run(args)) => match run(&args) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Cli::Help) => {
            println!("{}", cli::USAGE);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}\n{}", cli::USAGE);
            ExitCode::from(2)
        }
    }
}
