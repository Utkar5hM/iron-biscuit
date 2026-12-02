//! Slice 6 gate harness (Stage 6C, spec 17 §7 and §8): the source-built guest booted through the loader, the aliasing
//! engine driven through documented Win32 placeholder calls, and its published pages carried across the visibility
//! boundary into a live Vulkan device.
//!
//! - default: reserves the `Xmem` window below the GPU ceiling BEFORE `vkCreateDevice` (spec 17 §5.1), boots `guest1` in
//!   aliasing mode, drives every bind batch through `Remap` and a `SparseBinder` on a sparse window buffer, uploads each
//!   published page through the staging ring, and reads the window back through BOTH aliases byte-exact. Then the Slice 5
//!   frame path draws and copies eight window pages into an offscreen target (and presents it through `VK_KHR_swapchain`
//!   unless `--no-swapchain`), and every tile is compared with the bytes the guest wrote.
//! - `--boots N`: N one-process boots of the guest (no GPU): identical results, 0 traps, load time p50 / p99.
//! - `--plant-drop-publish`, `--plant-drop-epoch`: the two planted faults; the readback must detect them (exit 1, `PLANT
//!   DETECTED`); a planted run that is not detected exits 3.
//! - `--validate`: re-runs the command under the Khronos validation layer with synchronization validation.

mod boot;
mod boots;
mod cli;
mod gpu;
mod pass;

#[allow(dead_code)]
#[path = "../../slice5-load/src/shaders.rs"]
mod shaders;
#[allow(dead_code)]
#[path = "../../slice5-load/src/gfx.rs"]
mod gfx;
#[allow(dead_code)]
#[path = "../../slice5-load/src/window.rs"]
mod window;

use biscuit_gpu::{Candidate, Choice, Device, Window};
use biscuit_guests::*;
use biscuit_os::{BasePolicy, Process};
use cli::{Args, Cli, DeviceSel};
use std::collections::BTreeSet;
use std::process::ExitCode;

/// Harness result type.
pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Set in the validated child process.
const VALIDATING: &str = "BISCUIT_SLICE6_VALIDATING";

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

fn select(sel: &DeviceSel, all: &[Candidate]) -> Res<Vec<Candidate>> {
    let has = |c: &Candidate, words: &[&str]| words.iter().any(|w| c.name.to_ascii_lowercase().contains(w));
    let pick: Vec<Candidate> = match sel {
        DeviceSel::Auto => all.to_vec(),
        DeviceSel::Index(i) => all.get(*i).cloned().into_iter().collect(),
        DeviceSel::Uuid(u) => {
            let want = hex_uuid(u).ok_or("bad UUID")?;
            all.iter().filter(|c| c.uuid == want).cloned().collect()
        }
        DeviceSel::Nvidia => all.iter().filter(|c| has(c, &["nvidia", "rtx", "geforce"])).cloned().collect(),
        DeviceSel::Amd => all.iter().filter(|c| has(c, &["amd", "radeon"])).cloned().collect(),
        DeviceSel::Name(n) => all.iter().filter(|c| c.name.to_ascii_lowercase().contains(n.as_str())).cloned().collect(),
    };
    if pick.is_empty() {
        return Err(format!("no device matches {sel:?}").into());
    }
    Ok(pick)
}

/// The `(is the small view, page index)` pairs a list of `publish` ranges names.
fn visible(views: &boot::Views, ranges: &[(u64, u64)]) -> BTreeSet<(bool, u32)> {
    let mut out = BTreeSet::new();
    for &(addr, bytes) in ranges {
        for k in 0..bytes / PAGE {
            if let Some(loc) = views.locate(((addr >> 16) + k) as u32) {
                out.insert(loc);
            }
        }
    }
    out
}

/// What one device run found.
#[derive(Default)]
struct Verdict {
    /// Faults the run was meant to expose, seen by the readbacks (planted runs) or problems (clean runs).
    problems: Vec<String>,
    /// A plant was seen.
    detected: bool,
}

fn run_device(a: &Args, c: &Candidate, process: &'static Process, guest: &[u8]) -> Res<(bool, Verdict)> {
    let planted = a.plant_drop_publish || a.plant_drop_epoch;
    let mut v = Verdict::default();
    // Spec 17 §5.1: the guest window is reserved before the Vulkan device exists, so the driver cannot take the address space.
    // The guard uninstalls it on every return, so an early `?` never leaves the next device `AlreadyInstalled`.
    let xmem = boot::new_xmem()?;
    println!("guest window reserved before vkCreateDevice: {:#x} + {} MiB (below 2^40)", xmem.base(), xmem.bytes() >> 20);
    let win = if a.no_swapchain { None } else { Some(window::AppWindow::new(640, 360)?) };
    let dev = match &win {
        // SAFETY: `win` is a live window of this thread and outlives `dev` (`dev` is dropped before `win` below).
        Some(w) => unsafe { Device::new_presenting(Choice::Uuid(c.uuid), Window::Win32 { hinstance: w.hinstance(), hwnd: w.hwnd() }) }?,
        None => Device::new(Choice::Uuid(c.uuid))?,
    };
    println!(
        "device: {} ({}), aliasing {}, unbound reads zero {}, separate bind queue {}, direct {}",
        dev.name, dev.driver, dev.caps.sparse_aliased, dev.caps.non_resident_zero, dev.separate_bind_queue, dev.caps.direct
    );
    boot::set_drop_publish(a.plant_drop_publish);
    let image = boot::load(process, guest, BasePolicy::ForceRelocate)?;
    println!("guest1 loaded: {:?}", image.stats());
    let setup = boot::call(&image, MODE_ALIAS, PHASE_SETUP, 0);
    let views = boot::Views::from_run(&setup).filter(|_| setup.code == 0).ok_or_else(|| format!("guest1 alias setup failed: check id {}", setup.code))?;
    let mut asked = boot::published();
    println!("guest1 aliases: A {:#x} B {:#x} (4 MiB), a {:#x} b {:#x} (64 KiB); publish calls {}", views.a, views.b, views.sa, views.sb, asked.len());
    let mut gpu = gpu::Gpu::new(&dev, &xmem, gpu::Plan { drop_epoch: a.plant_drop_epoch })?;

    // Boundary 1: every bind batch of the setup, the published pages, and a readback through both aliases.
    let s1 = gpu.boundary(&xmem)?;
    let read1 = gpu.read_windows(&views)?;
    gpu.wait(read1)?;
    let seen1 = visible(&views, &asked);
    let (wrong1, parity1) = gpu.compare_windows(&seen1, false);
    println!("boundary 1: {} bind batches, {} uploads / {} pages; readback after setup: {wrong1} wrong pages, {parity1} alias A/B differences", s1.batches, s1.uploads, s1.pages);

    // Boundary 2: pages rewritten through alias B, some published through it, one never.
    let mutate = boot::call(&image, MODE_ALIAS, PHASE_MUTATE, 0);
    if mutate.code != 0 {
        v.problems.push(format!("guest1 mutate phase failed: check id {}", mutate.code));
    }
    asked.extend(boot::published());
    let seen2 = visible(&views, &asked);
    let s2 = gpu.boundary(&xmem)?;
    let read2 = gpu.read_windows(&views)?;
    gpu.wait(read2)?;
    let (wrong2, parity2) = gpu.compare_windows(&seen2, true);
    println!("boundary 2: {} uploads / {} pages; readback after mutate: {wrong2} wrong pages, {parity2} alias A/B differences (page {} was written and never published)", s2.uploads, s2.pages, UNPUBLISHED_PAGE);

    // The Slice 5 frame path on the aliased pages.
    let cache = std::env::temp_dir().join(format!("biscuit-slice6-cache-{}", std::process::id()));
    let frames = if planted { a.frames.min(8) } else { a.frames };
    let report = pass::run(&mut gpu, &dev, win.as_ref(), &views, frames, &cache);
    let _ = std::fs::remove_dir_all(&cache);
    let report = report?;
    println!("frame path: {} frames, {} presented, {}/{} tiles wrong (alias A row and alias B row)", report.frames, report.presented, report.tiles_wrong, report.tiles_checked);

    // I3: a bind held back behind a gate, an upload and a readback of its page (after the presents, see `Gpu::i3_probe`).
    let (overtook, probe_ok) = gpu.i3_probe()?;
    println!("I3 probe: the readback submission finished while the bind was held: {overtook}; the pattern read back: {probe_ok}");

    // Teardown: the guest unmaps everything, the boundary carries the unbinds, everything must return.
    let teardown = boot::call(&image, MODE_ALIAS, PHASE_TEARDOWN, 0);
    if teardown.code != 0 {
        v.problems.push(format!("guest1 teardown failed: check id {}", teardown.code));
    }
    gpu.boundary(&xmem)?;
    gpu.refresh()?;
    let (free, total) = (gpu.pool_pages().0, gpu.pool_pages().1);
    let clean_books = gpu.bookkeeping_clean();
    // SAFETY: every submission was waited and the frame path destroyed its swapchain and target.
    unsafe { gpu.destroy()? };
    drop(dev);
    drop(win);
    boot::retire(image)?;
    let engine = boot::drop_xmem(xmem);
    let leaks = boot::leaks(Some(engine));
    println!("teardown: pool {free}/{total} pages free, bookkeeping clean: {clean_books}, leaks: {leaks:?}, traps {}, probes {}", process.traps(), process.probes());

    let wrong_somewhere = wrong1 + parity1 + wrong2 + parity2 > 0 || report.tiles_wrong > 0;
    if planted {
        // The plant is detected only when both signs agree: the readback ran while the bind was held (`overtook`) AND
        // it missed the pattern. Timing alone (a slow bind, a fast copy) never counts.
        v.detected = if a.plant_drop_epoch { overtook && !probe_ok } else { wrong_somewhere };
        println!("{}: {}", if a.plant_drop_epoch { "plant-drop-epoch" } else { "plant-drop-publish" }, if v.detected { "PLANT DETECTED" } else { "PLANT NOT DETECTED" });
        return Ok((v.detected, v));
    }
    if wrong_somewhere {
        v.problems.push("a readback differs from the bytes the guest wrote".into());
    }
    if overtook || !probe_ok {
        v.problems.push("the epoch wait did not hold the submission behind the pending bind, or the page read back wrong".into());
    }
    if report.presented != if win_was_used(a) { frames } else { 0 } {
        v.problems.push(format!("presented {} of {frames} frames", report.presented));
    }
    if !clean_books || leaks != boot::Leaks::default() || process.traps() != 0 || process.probes() != 0 {
        v.problems.push("leaks, a trap or a probe at exit".into());
    }
    for p in &v.problems {
        println!("problem: {p}");
    }
    Ok((v.problems.is_empty(), v))
}

fn win_was_used(a: &Args) -> bool {
    !a.no_swapchain
}

/// Re-runs this command under the Khronos validation layer with synchronization validation and counts its reports. A clean
/// run passes only with 0 `VUID-` and 0 `SYNC-HAZARD` reports; a planted run passes only when the child exited 1 and
/// printed `PLANT DETECTED`.
fn validated(a: &Args) -> Res<bool> {
    let out = std::process::Command::new(std::env::current_exe()?)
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
    let (mut loaded, mut vuid, mut hazard, mut other, mut detected) = (0, 0, 0, 0, false);
    for line in text.lines() {
        if line.contains("Insert instance layer") && line.contains("VK_LAYER_KHRONOS_validation") {
            loaded += 1;
            continue;
        }
        if line.contains("[Vulkan Loader]") || line.starts_with("LAYER:") || line.starts_with("INFO:") || line.starts_with("DEBUG:") {
            continue;
        }
        if line.contains("PLANT DETECTED") {
            detected = true;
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
    if a.plant_drop_publish || a.plant_drop_epoch {
        // Only the child's own verdict counts: exit 1 together with its `PLANT DETECTED` line. Exit 3 (not detected),
        // an error exit or validation reports unrelated to the plant never pass a planted run.
        let seen = out.status.code() == Some(1) && detected;
        println!("plant: {} (exit {:?}, readback {detected}, validation layer reports {})", if seen { "DETECTED" } else { "NOT DETECTED" }, out.status.code(), vuid + hazard);
        return Ok(seen);
    }
    Ok(out.status.success() && loaded >= 1 && vuid == 0 && hazard == 0 && other == 0)
}

fn run(a: &Args) -> Res<bool> {
    let guest_path = boots::guest_path(a.guest.as_deref())?;
    if a.boot_once {
        return boots::boot_once(&guest_path);
    }
    if let Some(n) = a.boots {
        return boots::run(&guest_path, n);
    }
    if a.validate && std::env::var_os(VALIDATING).is_none() {
        return validated(a);
    }
    let guest = std::fs::read(&guest_path)?;
    let work = std::env::temp_dir().join(format!("biscuit-slice6-load-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    let process = boot::install(&work.join("scratch"), Some(&work.join("trap.log")), &boot::svc_config(&work.join("saves")))?;
    let planted = a.plant_drop_publish || a.plant_drop_epoch;
    let all = biscuit_gpu::list()?;
    let mut ok = true;
    for c in select(&a.device, &all)? {
        println!("== {} ==", c.name);
        match run_device(a, &c, process, &guest) {
            Ok((pass, _)) => {
                println!("device done: {}", if planted { if pass { "PLANT DETECTED" } else { "PLANT NOT DETECTED" } } else if pass { "PASS" } else { "FAIL" });
                ok &= pass;
            }
            Err(e) => {
                println!("device error: {e}");
                ok = false;
            }
        }
    }
    let _ = std::fs::remove_dir_all(&work);
    Ok(ok)
}

fn main() -> ExitCode {
    match cli::parse(std::env::args().skip(1)) {
        Ok(Cli::Run(args)) => {
            let planted = args.plant_drop_publish || args.plant_drop_epoch;
            match run(&args) {
                // A clean run exits 0 on pass; a planted run exits 1 when the plant was detected and 3 when it was not.
                Ok(true) => ExitCode::from(u8::from(planted)),
                Ok(false) => ExitCode::from(if planted { 3 } else { 1 }),
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Ok(Cli::List) => match biscuit_gpu::list() {
            Ok(all) => {
                for (i, c) in all.iter().enumerate() {
                    let hex: String = c.uuid.iter().map(|b| format!("{b:02x}")).collect();
                    println!("{i}  {hex}  {}{}", c.name, if c.discrete { " (discrete)" } else { "" });
                }
                ExitCode::SUCCESS
            }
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
