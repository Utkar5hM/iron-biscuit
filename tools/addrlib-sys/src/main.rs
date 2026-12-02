//! `addrlib-oracle`: print an AddrLib surface layout, mip offsets and optionally one element's byte offset.
//!
//! Example (a 1024x1024 BC7 texture, its first 9 mips, 64KB_S): `addrlib-oracle --swizzle 9 --bpp 128 --width 256
//! --height 256 --mips 9` (BC7 dimensions are in 4x4 blocks). Add `--x 3 --y 5 --mip 0` for one element.
//! Options: `--swizzle --bpp --width --height --mips --slices --x --y --mip --slice --gb-addr-config --revision`.

use std::process::ExitCode;
use biscuit_addrlib_sys::{Chip, SurfaceIn, addr_from_coord, surface_info};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("addrlib-oracle: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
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
    let mut chip = Chip::default();
    chip.gb_addr_config = get("--gb-addr-config")?.unwrap_or(chip.gb_addr_config);
    chip.revision = get("--revision")?.unwrap_or(chip.revision);
    let surface = SurfaceIn {
        swizzle_mode: get("--swizzle")?.ok_or("--swizzle is required (e.g. 9 = 64KB_S)")?,
        resource_type: 1,
        bpp: get("--bpp")?.ok_or("--bpp is required")?,
        width: get("--width")?.ok_or("--width is required")?,
        height: get("--height")?.ok_or("--height is required")?,
        num_slices: get("--slices")?.unwrap_or(1),
        num_mips: get("--mips")?.unwrap_or(1),
        num_samples: 1,
        pipe_bank_xor: 0,
    };
    let (out, mips) = surface_info(&chip, &surface)?;
    println!("{chip:?}\n{surface:?}\n{out:?}");
    for (i, mip) in mips.iter().enumerate() {
        println!("mip {i}: offset {} pitch {} height {}", mip.offset, mip.pitch, mip.height);
    }
    if let (Some(x), Some(y)) = (get("--x")?, get("--y")?) {
        let (slice, mip) = (get("--slice")?.unwrap_or(0), get("--mip")?.unwrap_or(0));
        println!("element ({x},{y}) slice {slice} mip {mip}: byte {}", addr_from_coord(&chip, &surface, x, y, slice, mip)?);
    }
    Ok(())
}
