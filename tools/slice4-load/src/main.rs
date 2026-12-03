//! Slice 4 gate harness (spec 12 §9–§12): GPU detile parity (T1), end-to-end streamed frames against a reference
//! path, the three planted faults and the Stage 4D benchmarks, on one device at a time.
//!
//! - `--mode parity`: T1 sweep (`parity.rs`), heap + classic detile mix on descriptor-heap devices.
//! - `--mode render`: the P0–P5 frame loop (`render.rs`): lifted instgen, streamed sparse textures, detile → copy →
//!   sample, RT_A == RT_B every frame; `--async-queue` moves detile + colour copies to the async queue.
//! - `--mode bench`: detile GB/s (GPU, CPU) and the frame-loop statistics without validation (`bench.rs`).
//! - `--mode alloc`: >4,096 slab-suballocated images, 2D / 3D / cube / MSAA specs and root push layouts under
//!   validation (`alloc.rs`); not part of `all`.
//!
//! `--validate` re-runs the command under the Khronos validation layer with synchronization validation (implicit
//! layers off) and counts `VUID-` / `SYNC-HAZARD` reports. Devices run strictly one after another.

mod abi;
mod alloc;
mod bench;
mod cli;
mod ctx;
mod isa;
mod parity;
mod parity8;
#[path = "gen.rs"]
mod payload;
mod render;
mod schedule;
mod shaders;
mod stats;
mod tex;
mod verify;
#[allow(dead_code)]
#[path = "../../oracle/src/elf.rs"]
mod elf;
// Shared with the oracle; this harness uses only its code-object path, not every result field it reports.
#[allow(dead_code)]
#[path = "../../oracle/src/gpu.rs"]
mod oracle_gpu;
#[allow(dead_code)]
#[path = "../../oracle/src/pal.rs"]
mod pal;

use biscuit_gpu::{Candidate, Choice, Device};
use cli::{Args, Cli, DeviceSel, Mode};
use std::process::ExitCode;

/// Harness result type (shared with the oracle modules included by path).
pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Set in the validated child process.
const VALIDATING: &str = "BISCUIT_SLICE4_VALIDATING";
/// W window size (guest bytes).
const WINDOW: u64 = 1 << 30;
/// Line the child prints for each frame carrying a planted transfer hazard.
pub const PLANT_MARK: &str = "PLANTED-TRANSFER-HAZARD frame";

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

fn is_rtx(c: &Candidate) -> bool {
    let n = c.name.to_ascii_lowercase();
    n.contains("nvidia") || n.contains("rtx")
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
        DeviceSel::Rtx => all.iter().filter(|c| is_rtx(c)).cloned().collect(),
        DeviceSel::Amd => all.iter().filter(|c| is_amd(c)).cloned().collect(),
    };
    if pick.is_empty() {
        return Err(format!("no device matches {sel:?}").into());
    }
    Ok(pick)
}

fn run_device(a: &Args, c: &Candidate, amd: Option<&Candidate>) -> Res<bool> {
    let wants_render = matches!(a.mode, Mode::Render | Mode::Bench | Mode::All);
    // The lifted kernel needs the AMD driver's code object; compile it before opening the harness device.
    let obj = match (wants_render, amd) {
        (true, Some(amd)) => Some(isa::code_object(amd.uuid)?),
        (true, None) => return Err("render/bench need the AMD device for the instgen code object".into()),
        _ => None,
    };
    let dev = Device::new(Choice::Uuid(c.uuid))?;
    println!(
        "device: {} ({}), constant path {:?}, image backend {}, unified layouts {}, async queue {}",
        dev.name,
        dev.driver,
        dev.binding.path,
        if dev.binding.heap.is_some() { "descriptor heap" } else { "push descriptors" },
        dev.binding.unified_layouts,
        dev.async_queue.is_some()
    );
    let mut ctx = ctx::Ctx::new(&dev, WINDOW)?;
    let mut ok = true;
    if matches!(a.mode, Mode::Parity | Mode::All) {
        let r = parity::run(&mut ctx, a.plant_bad_swizzle)?;
        println!(
            "parity (T1): {} surfaces, {} dispatches ({} classic, {} heap), {:.1} MiB, mismatches {}, planted {} detected {} -> {}",
            r.surfaces,
            r.dispatches,
            r.classic,
            r.heap,
            r.bytes as f64 / f64::from(1 << 20),
            r.mismatches,
            r.planted,
            r.planted_detected,
            if r.pass() { "PASS" } else { "FAIL" }
        );
        ok &= r.pass() && (!a.plant_bad_swizzle || r.planted > 0);
    }
    if a.mode == Mode::Parity8 {
        let planting = a.plant_bad_swizzle || a.plant_sample_swap;
        let r = parity8::run(&mut ctx, a.plant_bad_swizzle, a.plant_sample_swap)?;
        println!(
            "parity8 (T1, spec 21 rows): {} surfaces, {} dispatches ({} ext, {} 1 B / 2 B), {:.1} MiB, mismatches {}, MSAA sample tags {} ok {} wrong, planted {} detected {} -> {}",
            r.surfaces,
            r.dispatches,
            r.ext_dispatches,
            r.subdword_dispatches,
            r.bytes as f64 / f64::from(1 << 20),
            r.mismatches,
            r.msaa_tags,
            r.msaa_tag_errors,
            r.planted,
            r.planted_detected,
            if r.pass(planting) { "PASS" } else { "FAIL" }
        );
        ok &= r.pass(planting) && (!planting || r.planted > 0);
    }
    if a.mode == Mode::Alloc {
        ok &= alloc::run(&mut ctx)?;
    }
    if let (Some(obj), true) = (&obj, matches!(a.mode, Mode::Render | Mode::All)) {
        ok &= render::run(&mut ctx, a, obj, None)?;
    }
    if let (Some(obj), true) = (&obj, matches!(a.mode, Mode::Bench | Mode::All)) {
        ok &= bench::run(&mut ctx, a, obj)?;
    }
    ctx.destroy(&[])?;
    drop(dev);
    println!("device done: {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

fn run(a: &Args) -> Res<bool> {
    if a.validate && std::env::var_os(VALIDATING).is_none() {
        return validated(a);
    }
    let all = biscuit_gpu::list()?;
    let amd = all.iter().find(|c| is_amd(c));
    let mut ok = true;
    for c in select(&a.device, &all)? {
        println!("== {} ==", c.name);
        ok &= run_device(a, &c, amd)?;
    }
    Ok(ok)
}

/// Re-runs this command under the Khronos validation layer with synchronization validation and counts its reports.
/// With `--plant-transfer-hazard` the run passes only when every planted frame's mark is followed by a
/// `SYNC-HAZARD-READ-AFTER-WRITE` (and no other hazard or VUID is reported).
fn validated(a: &Args) -> Res<bool> {
    let exe = std::env::current_exe()?;
    let out = std::process::Command::new(exe)
        .args(std::env::args().skip(1))
        .env(VALIDATING, "1")
        .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_KHRONOS_VALIDATION_VALIDATE_SYNC", "true")
        // Draw-time descriptor accesses (the sampled textures) are only checked with the SPIR-V heuristic on.
        .env("VK_KHRONOS_VALIDATION_SYNCVAL_SHADER_ACCESSES_HEURISTIC", "true")
        .env("VK_KHRONOS_VALIDATION_REPORT_FLAGS", "error,warn")
        .env("VK_KHRONOS_VALIDATION_DEBUG_ACTION", "VK_DBG_LAYER_ACTION_LOG_MSG")
        .env("VK_KHRONOS_VALIDATION_ENABLE_MESSAGE_LIMIT", "false")
        .env("VK_LOADER_DEBUG", "layer")
        .output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let (mut loaded, mut vuid, mut hazard, mut raw, mut other, mut planted, mut detected) = (0, 0, 0, 0, 0, 0, 0);
    // The child prints each planted frame's mark before recording its draws, so that frame's reports follow it.
    let mut open = false;
    for line in text.lines() {
        if line.contains("Insert instance layer") && line.contains("VK_LAYER_KHRONOS_validation") {
            loaded += 1;
            continue;
        }
        if line.contains("[Vulkan Loader]") || line.starts_with("LAYER:") || line.starts_with("INFO:") || line.starts_with("DEBUG:") {
            continue;
        }
        if line.starts_with(PLANT_MARK) {
            planted += 1;
            open = true;
        } else if line.contains("SYNC-HAZARD") {
            hazard += 1;
            if line.contains("SYNC-HAZARD-READ-AFTER-WRITE") {
                raw += 1;
                detected += usize::from(std::mem::take(&mut open));
            }
        } else if line.contains("VUID-") {
            vuid += 1;
        } else if line.contains("Validation Error") || line.contains("Validation Warning") {
            other += 1;
        }
        if !line.starts_with(PLANT_MARK) {
            println!("{line}");
        }
    }
    println!("validation: layer instances={loaded} VUID={vuid} SYNC-HAZARD={hazard} (READ-AFTER-WRITE {raw}) other={other} planted-frames={planted}");
    let clean = vuid == 0 && other == 0;
    let sync_ok = if a.plant_transfer_hazard { planted > 0 && detected == planted && raw == hazard } else { hazard == 0 };
    if a.plant_transfer_hazard {
        if planted == 0 {
            println!("plant-transfer-hazard: no SyncVal-checkable planted frame (SyncVal tracks neither sparse-resident images nor descriptor-heap sampling) -> NOT DETECTED");
        } else {
            println!("plant-transfer-hazard: {detected}/{planted} checkable planted frames reported READ-AFTER-WRITE ({raw} reports) -> {}", if sync_ok { "DETECTED" } else { "NOT DETECTED" });
        }
    }
    Ok(out.status.success() && loaded >= 1 && clean && sync_ok)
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
