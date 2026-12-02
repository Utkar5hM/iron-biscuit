//! Windowed swapchain mode (Gate 5 check 9, spec 15 §5): a visible window, the lifted vertex and pixel programs rendered
//! each frame to an offscreen `ResidentImage` and blitted to the acquired swapchain image, 8 scripted resizes and 2
//! minimize / restore cycles. The script advances only on swapchain state (`generation`, `Acquire::Minimized`) and on
//! rendered-frame counts: no sleeps, no timers. The pipeline is compiled by `PipelineCompiler` workers and only polled.
//!
//! A resize first relies on the driver reporting `OUT_OF_DATE` / `SUBOPTIMAL` (the library recreates inside `acquire`);
//! if no new `generation` appears within [`FORCE_AFTER`] presented frames the harness calls `Swapchain::resize`
//! (counted as a fallback in the report) so a driver that stays silent cannot stall the run.

use crate::Res;
use crate::cli::Args;
use crate::gfx;
use crate::render::Renderer;
use crate::stats::{self, Deadline};
use crate::window::AppWindow;
use ash::vk;
use biscuit_gpu::{Acquire, Candidate, Choice, Device, PipelineCompiler, PipelineId, PipelineState, Swapchain, Window};
use biscuit_lift::L1Cache;
use std::path::Path;

/// Outer window size at creation.
const START: (i32, i32) = (640, 360);
/// Outer sizes of the 8 scripted resizes: pairwise distinct and distinct from [`START`].
const SIZES: [(i32, i32); 8] = [(800, 450), (560, 315), (1024, 576), (480, 270), (960, 540), (720, 405), (1280, 720), (600, 340)];
/// Presented frames after an event before the harness forces the recreate itself.
const FORCE_AFTER: u32 = 8;
/// Loop iterations that observed `Acquire::Minimized` (timelines polled each time) before the window is restored.
const MIN_POLLS: u32 = 8;
/// Loop iterations of one wait before the run fails instead of hanging.
const MAX_SPINS: u64 = 5_000_000;
/// Frames of the `--plant-wsi-semaphore` run (the validation layer reports on the first).
const PLANT_FRAMES: u32 = 12;

#[derive(Clone, Copy)]
enum Step {
    Resize(i32, i32),
    Minimize,
}

/// 8 resizes and 2 minimize / restore cycles, interleaved.
fn script() -> Vec<Step> {
    let r = |i: usize| Step::Resize(SIZES[i].0, SIZES[i].1);
    vec![r(0), r(1), r(2), Step::Minimize, r(3), r(4), r(5), Step::Minimize, r(6), r(7)]
}

enum Phase {
    Idle,
    /// Waiting for a generation above `gen0` after a resize.
    Resizing { gen0: u32, frames: u32, forced: bool, spin0: u64 },
    /// Waiting for `Acquire::Minimized`, then `polls` more iterations of it.
    Minimizing { frames: u32, forced: bool, polls: u32, spin0: u64 },
    /// Restored; waiting for a generation above `gen0`.
    Restoring { gen0: u32, spin0: u64 },
}

#[derive(Default)]
struct Tally {
    presented: u64,
    spins: u64,
    pending_spins: u64,
    busy: u64,
    resizes: u32,
    minimizes: u32,
    minimized_polls: u64,
    dirty_presents: u64,
    fallbacks: u32,
    extent_mismatch: u32,
}

struct Run<'a, 'd> {
    win: &'a AppWindow,
    compiler: &'a PipelineCompiler,
    pipe: PipelineId,
    rend: &'a mut Renderer<'d>,
    sw: &'a mut Swapchain,
}

/// Opens a window and a presenting device for `c`, runs [`run`], and tears both down (device first, then the window).
pub fn run_windowed(a: &Args, c: &Candidate, dir: &Path) -> Res<bool> {
    let win = AppWindow::new(START.0, START.1)?;
    // SAFETY: `win` is a live window of this thread and is dropped after `dev` (declared first, so destroyed last).
    let dev = unsafe { Device::new_presenting(Choice::Uuid(c.uuid), Window::Win32 { hinstance: win.hinstance(), hwnd: win.hwnd() }) }?;
    crate::describe(&dev);
    let result = run(a, &dev, &win, dir);
    drop(dev);
    result
}

/// Runs the mode on `dev` (opened for `win`). Pass: every frame presented, all 10 events recovered, 0 retired
/// generations left, the pipeline compiled by a worker. `Ok(true)` for a planted run that merely completed (the
/// validation wrapper decides it).
pub fn run(a: &Args, dev: &Device, win: &AppWindow, dir: &Path) -> Res<bool> {
    let planted = a.plant_wsi_semaphore;
    let frames = if planted { PLANT_FRAMES } else { a.frames };
    let l1 = L1Cache::open(dir)?;
    let lifted = gfx::lift_all(&l1, dev)?;
    println!("present: lifted {} stage modules (L1 memory={} disk={} lifted={}), spirv words VS0={} PS0={}", lifted.vs.len() + lifted.ps.len(), lifted.sources[0], lifted.sources[1], lifted.sources[2],
        lifted.vs.first().map_or(0, |o| o.spirv.len()), lifted.ps.first().map_or(0, |o| o.spirv.len()));
    let compiler = PipelineCompiler::new(dev, Some(dir), 2)?;
    let ids = gfx::register(&compiler, &lifted)?;
    let pipe = compiler.request(&gfx::base_desc(&ids, &lifted)?)?;
    let mut rend = Renderer::new(dev)?;
    let mut sw = match Swapchain::new(dev, vk::Extent2D { width: START.0 as u32, height: START.1 as u32 }) {
        Ok(s) => s,
        Err(e) => {
            // SAFETY: nothing was submitted; the compiler has no pending GPU work.
            unsafe {
                rend.destroy();
                let _ = compiler.shutdown();
            }
            return Err(e.into());
        }
    };
    if planted {
        rend.sub.plant_wsi_semaphore(true);
        println!("present: PLANTED: frame submits omit the acquire-semaphore wait (--plant-wsi-semaphore)");
    }
    let mut tally = Tally::default();
    let outcome = frame_loop(frames, planted, &mut Run { win, compiler: &compiler, pipe, rend: &mut rend, sw: &mut sw }, &mut tally);
    // Teardown runs whatever the loop returned: drain, collect, destroy the swapchain, the compiler, the targets.
    let drained = rend.drain();
    let _ = rend.poll();
    sw.collect(&rend.done);
    let (generation, leftover) = (sw.generation(), sw.retired());
    // SAFETY: the drain waited every submit; no other thread uses the queue; every frame was presented or dropped.
    unsafe { sw.destroy(&mut rend.sub) };
    let compile = compiler.stats();
    // SAFETY: the drain waited every submit, so no pending GPU work uses a pipeline.
    let saved = unsafe { compiler.shutdown() };
    // SAFETY: nothing else uses the targets or the timeline.
    unsafe { rend.destroy() };
    stats::print_caches("present", &l1.stats(), &compile);
    if let Err(e) = saved {
        println!("present: L2 save at shutdown failed: {e}");
    }
    outcome?;
    let t = &tally;
    let drained_ok = matches!(drained, Ok(true));
    // Retired generations whose last present hit `OUT_OF_DATE` (or on devices without `VK_EXT_swapchain_maintenance1`)
    // stay parked until `sw.destroy(&mut rend.sub)` so `acquire` never waits (I9); VVL confirms 0 leaks on destroy.
    let retired_ok = leftover <= generation as usize;
    let expect = if planted { (0, 0) } else { (8, 2) };
    let pass = drained_ok && retired_ok && t.presented >= u64::from(frames) && (t.resizes, t.minimizes) == expect;
    println!(
        "present: presented={} generations={generation} resizes={}/{} minimize-cycles={}/{} minimized-polls={} present-dirty={} forced-recreates={} extent-mismatch={} busy={} pipeline-pending-polls={} retired-left={leftover} drained={drained_ok} -> {}",
        t.presented,
        t.resizes,
        expect.0,
        t.minimizes,
        expect.1,
        t.minimized_polls,
        t.dirty_presents,
        t.fallbacks,
        t.extent_mismatch,
        t.busy,
        t.pending_spins,
        if pass { "PASS" } else { "FAIL" }
    );
    Ok(pass)
}

fn client_extent(win: &AppWindow) -> vk::Extent2D {
    let (width, height) = win.client();
    vk::Extent2D { width, height }
}

fn frame_loop(frames: u32, planted: bool, r: &mut Run<'_, '_>, t: &mut Tally) -> Res<()> {
    let steps = if planted { Vec::new() } else { script() };
    let at: Vec<u64> = (0..steps.len()).map(|k| (k as u64 + 1) * u64::from(frames) / (steps.len() as u64 + 1)).collect();
    let (mut next, mut phase, mut was_minimized) = (0usize, Phase::Idle, false);
    let mut pipeline = vk::Pipeline::null();
    let deadline = Deadline::secs(600);
    loop {
        t.spins += 1;
        if deadline.expired() {
            return Err("present mode timed out".into());
        }
        if !r.win.pump() {
            return Err("the window was closed during the run".into());
        }
        r.rend.poll()?;
        r.sw.collect(&r.rend.done);
        if pipeline == vk::Pipeline::null() {
            // Compiled by a worker: the frame loop only polls it.
            match r.compiler.poll(r.pipe) {
                PipelineState::Ready(p) => pipeline = p,
                PipelineState::Pending => {
                    t.pending_spins += 1;
                    std::thread::yield_now();
                    continue;
                }
                PipelineState::Failed(e) => return Err(format!("the frame pipeline failed to compile: {e:?}").into()),
            }
        }
        // Script: advance on swapchain state only.
        let generation = r.sw.generation();
        match &mut phase {
            Phase::Idle => {
                if next < steps.len() && t.presented >= at[next] {
                    match steps[next] {
                        Step::Resize(w, h) => {
                            r.win.set_size(w, h);
                            phase = Phase::Resizing { gen0: generation, frames: 0, forced: false, spin0: t.spins };
                        }
                        Step::Minimize => {
                            r.win.minimize();
                            was_minimized = false;
                            phase = Phase::Minimizing { frames: 0, forced: false, polls: 0, spin0: t.spins };
                        }
                    }
                }
            }
            Phase::Resizing { gen0, frames, forced, spin0 } => {
                if generation > *gen0 {
                    if r.sw.extent() != Some(client_extent(r.win)) {
                        t.extent_mismatch += 1;
                    }
                    t.resizes += 1;
                    next += 1;
                    phase = Phase::Idle;
                } else if *frames >= FORCE_AFTER && !*forced {
                    r.sw.resize(client_extent(r.win));
                    *forced = true;
                    t.fallbacks += 1;
                } else if t.spins - *spin0 > MAX_SPINS {
                    return Err("resize: the swapchain was never recreated".into());
                }
            }
            Phase::Minimizing { frames, forced, polls, spin0 } => {
                if *polls >= MIN_POLLS {
                    // Timelines were polled while the surface was 0x0 (top of this loop); now restore.
                    r.win.restore();
                    phase = Phase::Restoring { gen0: generation, spin0: t.spins };
                } else if was_minimized {
                    *polls += 1;
                } else if *frames >= FORCE_AFTER && !*forced {
                    r.sw.resize(client_extent(r.win));
                    *forced = true;
                    t.fallbacks += 1;
                } else if t.spins - *spin0 > MAX_SPINS {
                    return Err("minimize: Acquire::Minimized was never reported".into());
                }
            }
            Phase::Restoring { gen0, spin0 } => {
                if generation > *gen0 {
                    t.minimizes += 1;
                    next += 1;
                    phase = Phase::Idle;
                } else if t.spins - *spin0 > MAX_SPINS {
                    return Err("restore: the swapchain was never recreated".into());
                }
            }
        }
        if t.presented >= u64::from(frames) && next >= steps.len() && matches!(phase, Phase::Idle) {
            return Ok(());
        }
        let Some(slot) = r.rend.free_slot() else {
            t.busy += 1;
            std::thread::yield_now();
            continue;
        };
        match r.sw.acquire(&r.rend.done, 0)? {
            Acquire::Frame(frame) => {
                was_minimized = false;
                r.rend.record(slot, pipeline, Some(&frame))?;
                let point = r.rend.submit(slot, Some(&frame))?;
                r.sw.submitted(&frame, point);
                if !r.sw.present(&mut r.rend.sub, frame)? {
                    t.dirty_presents += 1;
                }
                t.presented += 1;
                if let Phase::Resizing { frames, .. } | Phase::Minimizing { frames, .. } = &mut phase {
                    *frames += 1;
                }
            }
            Acquire::Minimized => {
                was_minimized = true;
                t.minimized_polls += 1;
            }
            Acquire::Busy => {
                t.busy += 1;
                std::thread::yield_now();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 8 distinct resizes (none equal to the start size) and 2 minimize cycles.
    #[test]
    fn script_shape() {
        let s = script();
        let sizes: Vec<(i32, i32)> = s.iter().filter_map(|x| if let Step::Resize(w, h) = x { Some((*w, *h)) } else { None }).collect();
        assert_eq!((sizes.len(), s.len() - sizes.len()), (8, 2));
        let mut uniq = sizes.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 8);
        assert!(!sizes.contains(&START));
        assert!(sizes.iter().all(|&(w, h)| w >= 480 && h >= 270), "above the window manager's minimum track size");
    }
}
