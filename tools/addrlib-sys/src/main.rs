//! `addrlib-oracle`: AddrLib surface layouts, element offsets, equation tables and the Slice 4 parity sweep.
//!
//! Modes:
//! - default: print one layout, e.g. `addrlib-oracle --swizzle 9 --format 0x37 --width 1024 --height 1024 --mips 11`
//!   (BCn `--format` takes pixel dims; else `--bpp` with element dims). Add `--x 3 --y 5 --mip 0` for one element.
//! - `--emit-equations`: probe the GFX10.3 equation and mip-tail tables (spec 12 §3 E1/E4) and print them as Rust.
//! - `--sweep-slice4`: run the spec 12 §4 sweep against the pure-equation model in `model.rs`.
//! - `--sweep-slice8`: run the spec 21 §6 W2 sweep against `biscuit_stream::tile` (`sweep8.rs`). `--quick` sweeps a
//!   small subset; `--plant-swizzle-eq` applies the slice8-load swizzle-eq flip to `tile` and passes (exit 0, `PLANT
//!   DETECTED`) only when the sweep reports mismatches.
//!
//! Options: `--swizzle --format --bpp --width --height --mips --slices --pbx --x --y --mip --slice --gb-addr-config
//! --revision --threads`.

mod model;
mod sha256;
mod sweep;
mod sweep8;

use std::process::ExitCode;
use biscuit_addrlib_sys::{AddrLib, Chip, Coord, SurfaceIn};

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("addrlib-oracle: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<bool, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| -> Result<Option<u32>, String> {
        let Some(i) = args.iter().position(|a| a == name) else { return Ok(None) };
        let raw = args.get(i + 1).ok_or(format!("{name} needs a value"))?;
        let parsed = match raw.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16),
            None => raw.parse(),
        };
        parsed.map(Some).map_err(|_| format!("{name}: `{raw}` is not a number"))
    };
    let flag = |name: &str| args.iter().any(|a| a == name);
    let mut chip = Chip::NAVI21;
    chip.gb_addr_config = get("--gb-addr-config")?.unwrap_or(chip.gb_addr_config);
    chip.revision = get("--revision")?.unwrap_or(chip.revision);
    if flag("--emit-equations") {
        let lib = AddrLib::new(chip)?;
        print!("{}", model::emit_rust(&lib)?);
        return Ok(true);
    }
    let threads = get("--threads")?.map_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()), |t| t as usize).max(1);
    if flag("--sweep-slice4") {
        return sweep::run(chip, threads);
    }
    if flag("--sweep-slice8") {
        return sweep8::run(chip, threads, flag("--quick"), flag("--plant-swizzle-eq"));
    }
    let lib = AddrLib::new(chip)?;
    let surface = SurfaceIn {
        swizzle_mode: get("--swizzle")?.ok_or("--swizzle is required (e.g. 9 = 64KB_S)")?,
        resource_type: 1,
        format: get("--format")?.unwrap_or(0),
        bpp: get("--bpp")?.unwrap_or(0),
        width: get("--width")?.ok_or("--width is required")?,
        height: get("--height")?.ok_or("--height is required")?,
        num_slices: get("--slices")?.unwrap_or(1),
        num_mips: get("--mips")?.unwrap_or(1),
        num_samples: 1,
        pipe_bank_xor: get("--pbx")?.unwrap_or(0),
    };
    let (out, mips) = lib.surface_info(&surface)?;
    println!("{chip:?} addrlib {}\n{surface:?}\n{out:?}", biscuit_addrlib_sys::ADDRLIB_COMMIT);
    for (i, mip) in mips.iter().enumerate() {
        println!("mip {i}: {mip:?}");
    }
    if let (Some(x), Some(y)) = (get("--x")?, get("--y")?) {
        let coord = Coord { x, y, slice: get("--slice")?.unwrap_or(0), mip: get("--mip")?.unwrap_or(0), sample: get("--sample")?.unwrap_or(0) };
        println!("{coord:?}: byte {}", lib.addr_from_coord(&surface, coord)?);
    }
    Ok(true)
}
