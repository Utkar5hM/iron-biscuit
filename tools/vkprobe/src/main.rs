//! `vkprobe`: standalone Vulkan capability probe for checks E1-E8.
//!
//! Commands:
//! - `vkprobe report [--device N]`: live query of every E1-E8 feature, limit, property, memory type and extension, plus the
//!   Slice 5 section (FP16/INT16, demote, descriptor indexing, graphics subgroups, swapchain and surface capabilities).
//! - `vkprobe parse <vulkaninfo.txt>`: pick the E1-E8 fields out of a saved `vulkaninfo` dump (UTF-8 or UTF-16).
//! - `vkprobe e1 [--device N]`: sparse buffer + device address + mapped device-local host-visible memory test.
//! - `vkprobe e4 [--device N] [--mib M] [--count K]`: where the driver maps host-visible allocations.
//! - `vkprobe e9 [--device N] [--mib M]`: import two aliased section views (Windows) and check coherency.
//! - `vkprobe e10 [--device N] [--mib M]`: shader/copy/CPU bandwidth for every memory kind, plus imported views.
//! - `vkprobe rand [--device N] [--mib M]`: random-read and atomic throughput per memory kind (atomics verified).
//! - `vkprobe binds [--device N]`: time batched sparse binds and unbinds (target under 1 ms per batch).
//! - `vkprobe ring [--device N] [--chunk-mib C] [--frames F]`: size and exercise a device-local host-visible ring.
//! - `vkprobe cbv-bench [--device N] [--draws D] [--iters I] [--invalid]`: per-draw 16-byte constant binding cost of the
//!   heap `PUSH_ADDRESS`, push-descriptor UBO/SSBO and BDA paths, with readback of every draw (spec 08 section 4).
//!
//! Devices are chosen by capability (first discrete GPU) unless `--device` is given.
//!
//! This is an experiment runner, not runtime code: it lives outside `crates/` and may wait on fences.

mod cbv;
mod ctx;
#[cfg(windows)]
mod hostmem;
mod parse;
mod probes;
mod report;
mod shared;
mod slice5;
mod sparse;
mod vk;
#[cfg(windows)]
mod wsi;

use std::process::ExitCode;

/// Boxed error used by every command.
pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "usage: vkprobe report [--device N]
       vkprobe parse <vulkaninfo.txt>
       vkprobe e1 [--device N]
       vkprobe e4 [--device N] [--mib M] [--count K]
       vkprobe e9 [--device N] [--mib M]
       vkprobe e10 [--device N] [--mib M]
       vkprobe rand [--device N] [--mib M]
       vkprobe binds [--device N]
       vkprobe ring [--device N] [--chunk-mib C] [--frames F]
       vkprobe cbv-bench [--device N] [--draws D] [--iters I] [--invalid]";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("vkprobe: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let device = flag(&args, "--device")?;
    match args.first().map(String::as_str) {
        Some("report") | None => {
            let vk = vk::Vk::new()?;
            report::run(&vk, vk.pick(device)?)
        }
        Some("parse") => {
            let path = args.get(1).ok_or(USAGE)?;
            parse::run(path)
        }
        Some("e1") => {
            let vk = vk::Vk::new()?;
            sparse::e1(&vk, vk.pick(device)?)
        }
        Some("e4") => {
            let vk = vk::Vk::new()?;
            let mib = flag(&args, "--mib")?.unwrap_or(256);
            let count = flag(&args, "--count")?.unwrap_or(4);
            sparse::e4(&vk, vk.pick(device)?, mib as u64, count)
        }
        #[cfg(windows)]
        Some("e9") => {
            let vk = vk::Vk::new()?;
            shared::e9(&vk, vk.pick(device)?, flag(&args, "--mib")?.unwrap_or(64) as u64)
        }
        Some("e10") => {
            let vk = vk::Vk::new()?;
            shared::e10(&vk, vk.pick(device)?, flag(&args, "--mib")?.unwrap_or(256) as u64)
        }
        Some("rand") => {
            let vk = vk::Vk::new()?;
            probes::rand(&vk, vk.pick(device)?, flag(&args, "--mib")?.unwrap_or(256) as u64)
        }
        Some("binds") => {
            let vk = vk::Vk::new()?;
            probes::binds(&vk, vk.pick(device)?)
        }
        Some("ring") => {
            let vk = vk::Vk::new()?;
            let chunk = flag(&args, "--chunk-mib")?.unwrap_or(16) as u64;
            let frames = flag(&args, "--frames")?.unwrap_or(240) as u64;
            shared::ring(&vk, vk.pick(device)?, chunk, frames)
        }
        Some("cbv-bench") => {
            let vk = vk::Vk::new()?;
            let draws = flag(&args, "--draws")?.unwrap_or(10_000);
            let iters = flag(&args, "--iters")?.unwrap_or(20);
            let draws = u32::try_from(draws).map_err(|_| "--draws is too large")?;
            cbv::run(&vk, vk.pick(device)?, draws, iters, args.iter().any(|a| a == "--invalid"))
        }
        Some(_) => Err(USAGE.into()),
    }
}

/// Reads `--name <number>`; `None` when the flag is absent.
fn flag(args: &[String], name: &str) -> Res<Option<usize>> {
    match args.iter().position(|arg| arg == name) {
        None => Ok(None),
        Some(i) => {
            let value = args.get(i + 1).ok_or_else(|| format!("{name} needs a value"))?;
            Ok(Some(value.parse().map_err(|_| format!("{name}: `{value}` is not a number"))?))
        }
    }
}
