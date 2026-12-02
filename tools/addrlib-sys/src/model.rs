//! Pure-equation GFX10.3 layout model (spec 12 §3 E1–E5), parameterised only by tables probed from AddrLib.
//!
//! Probes (per chip, mode, bpe): block dims from surface info; equation masks from unit-vector address probes
//! `addr(2^i, 0) ^ addr(0, 0)` and `addr(0, 2^j) ^ addr(0, 0)` (low 16 bits); pipe/bank-XOR patterns per `pbx` bit; tail
//! fit dims from two-level surfaces (a single level never uses the tail); the tail slot table `(mipTailOffset, tail_x,
//! tail_y)` and the tail capacity from one 16-level chain on a tail-sized surface. Everything else (mip dims, padding,
//! ordering, offsets) is the model under test in `sweep.rs`.

use biscuit_addrlib_sys::{ADDRLIB_COMMIT, AddrLib, Coord, SurfaceIn};
use std::fmt::Write as _;

/// Swizzle modes of the Slice 4 matrix: `SW_LINEAR`, `SW_64KB_S`, `SW_64KB_D`, `SW_64KB_R_X`.
pub const MODES: [u32; 4] = [0, 9, 10, 27];

/// One Slice 4 format.
#[derive(Clone, Copy, Debug)]
pub struct Format {
    /// Vulkan name.
    pub name: &'static str,
    /// `ADDR_FMT_BC*` for block-compressed formats, else 0.
    pub addr_fmt: u32,
    /// Bytes per element.
    pub bpe: u32,
}

/// The spec 12 §2 format matrix.
pub const FORMATS: [Format; 13] = [
    Format { name: "R8G8B8A8_UNORM", addr_fmt: 0, bpe: 4 },
    Format { name: "D32_SFLOAT", addr_fmt: 0, bpe: 4 },
    Format { name: "BC1_RGBA_UNORM_BLOCK", addr_fmt: biscuit_addrlib_sys::ADDR_FMT_BC1, bpe: 8 },
    Format { name: "BC3_UNORM_BLOCK", addr_fmt: biscuit_addrlib_sys::ADDR_FMT_BC3, bpe: 16 },
    Format { name: "BC5_UNORM_BLOCK", addr_fmt: biscuit_addrlib_sys::ADDR_FMT_BC5, bpe: 16 },
    Format { name: "BC7_UNORM_BLOCK", addr_fmt: biscuit_addrlib_sys::ADDR_FMT_BC7, bpe: 16 },
    Format { name: "B8G8R8A8_UNORM", addr_fmt: 0, bpe: 4 },
    Format { name: "R16G16_SFLOAT", addr_fmt: 0, bpe: 4 },
    Format { name: "R16G16B16A16_SFLOAT", addr_fmt: 0, bpe: 8 },
    Format { name: "R32G32B32A32_SFLOAT", addr_fmt: 0, bpe: 16 },
    Format { name: "BC2_UNORM_BLOCK", addr_fmt: biscuit_addrlib_sys::ADDR_FMT_BC2, bpe: 16 },
    Format { name: "BC4_UNORM_BLOCK", addr_fmt: biscuit_addrlib_sys::ADDR_FMT_BC4, bpe: 8 },
    Format { name: "BC6H_UFLOAT_BLOCK", addr_fmt: biscuit_addrlib_sys::ADDR_FMT_BC6, bpe: 16 },
];

/// Probed tables for one (mode, bpe).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeEq {
    /// Swizzle mode.
    pub mode: u32,
    /// log2 bytes per element.
    pub bpe_log2: u32,
    /// log2 block width in elements (linear: 256 B pitch alignment).
    pub bw_log2: u32,
    /// log2 block height in elements (linear: 0).
    pub bh_log2: u32,
    /// Address bit k = parity(x & eq[k] & 0xFFFF) ^ parity(y & eq[k] >> 16).
    pub eq: [u32; 16],
    /// Address XOR contributed by each `pbx` bit (0 for non-X modes).
    pub pbx: [u64; 8],
    /// Address XOR contributed by each slice-index bit, on top of `slice * slice_size` (0 for non-X modes).
    pub slice_xor: [u64; 8],
    /// Largest element dims that start a chain in the tail (0 for linear).
    pub tail_dims: (u32, u32),
    /// Tail slot j = (mipTailOffset, tail_x, tail_y) of mip `first_mip_in_tail + j`; its length is the tail capacity.
    pub tail: Vec<(u32, u32, u32)>,
}

impl ModeEq {
    /// `SW_LINEAR`?
    pub fn linear(&self) -> bool {
        self.mode == 0
    }

    /// E1: the 16 low address bits for element (`x`, `y`).
    pub fn eq(&self, x: u32, y: u32) -> u64 {
        let mut bits = 0;
        for (k, m) in self.eq.iter().enumerate() {
            let p = ((x & m & 0xFFFF).count_ones() + (y & (m >> 16)).count_ones()) & 1;
            bits |= u64::from(p) << k;
        }
        bits
    }

    /// In-block address XOR for a `pbx` value and a slice index (bitwise-linear model).
    pub fn xor(&self, pbx: u32, slice: u32) -> u64 {
        let pick = |v: u32, table: &[u64; 8]| (0..8).filter(|b| v >> b & 1 == 1).fold(0, |acc, b| acc ^ table[b]);
        pick(pbx, &self.pbx) ^ pick(slice, &self.slice_xor)
    }
}

/// `ceil(v / 2^i)`, at least 1.
pub fn ceil_shift(v: u32, i: u32) -> u32 {
    v.div_ceil(1 << i).max(1)
}

fn align(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// Element-unit surface for address probes (convention (b)).
pub fn elem_surface(mode: u32, bpe: u32, w: u32, h: u32, slices: u32, mips: u32, pbx: u32) -> SurfaceIn {
    SurfaceIn {
        swizzle_mode: mode,
        resource_type: 1,
        format: 0,
        bpp: bpe * 8,
        width: w,
        height: h,
        num_slices: slices,
        num_mips: mips,
        num_samples: 1,
        pipe_bank_xor: pbx,
    }
}

/// Probe one (mode, bpe). `Ok(None)` = AddrLib rejects the pair (struck).
pub fn probe(lib: &AddrLib, mode: u32, bpe: u32) -> Result<Option<ModeEq>, String> {
    let bpe_log2 = bpe.trailing_zeros();
    let Ok((out, _)) = lib.surface_info(&elem_surface(mode, bpe, 256, 256, 1, 1, 0)) else { return Ok(None) };
    if out.equation_index == u32::MAX && mode != 0 {
        return Ok(None);
    }
    let (bw, bh) = (out.block_width, out.block_height);
    if !bw.is_power_of_two() || !bh.is_power_of_two() {
        return Err(format!("mode {mode} bpe {bpe}: block {bw}x{bh} not a power of two"));
    }
    let mut eq = [0u32; 16];
    let mut pbx = [0u64; 8];
    let mut slice_xor = [0u64; 8];
    let mut tail_dims = (0, 0);
    let mut tail = Vec::new();
    if mode != 0 {
        // Unit-vector probes on the largest GFX10 2D surface; bits 0..=13 cover every coordinate below 16384.
        let big = elem_surface(mode, bpe, 16384, 16384, 1, 1, 0);
        let mut coords = vec![Coord::default()];
        coords.extend((0..14).map(|i| Coord { x: 1 << i, ..Coord::default() }));
        coords.extend((0..14).map(|j| Coord { y: 1 << j, ..Coord::default() }));
        let a = lib.addr_from_coords(&big, &coords)?;
        if a[0] != 0 {
            return Err(format!("mode {mode} bpe {bpe}: addr(0,0) = {:#x}", a[0]));
        }
        for i in 0..14 {
            for (k, row) in eq.iter_mut().enumerate() {
                *row |= ((a[1 + i] >> k & 1) as u32) << i;
                *row |= ((a[15 + i] >> k & 1) as u32) << (16 + i);
            }
        }
        for (b, p) in pbx.iter_mut().enumerate() {
            let s = elem_surface(mode, bpe, 16384, 16384, 1, 1, 1 << b);
            *p = lib.addr_from_coord(&s, Coord::default())?;
        }
        // Slice bits: 256 slices of a one-block surface; slice s starts at s * sliceSize (a 64 KiB multiple).
        let arr = elem_surface(mode, bpe, bw, bh, 256, 1, 0);
        let slice_size = lib.surface_info(&arr)?.0.slice_size;
        for (b, p) in slice_xor.iter_mut().enumerate() {
            let base = (1u64 << b) * slice_size;
            *p = lib.addr_from_coord(&arr, Coord { slice: 1 << b, ..Coord::default() })? ^ base;
        }
        let in_tail = |w: u32, h: u32| -> Result<bool, String> {
            Ok(lib.surface_info(&elem_surface(mode, bpe, w, h, 1, 2, 0))?.0.mip_chain_in_tail != 0)
        };
        let max_fit = |horizontal: bool| -> Result<u32, String> {
            let mut last = 0;
            for v in 1..=2 * bw.max(bh) {
                let fits = if horizontal { in_tail(v, 1)? } else { in_tail(1, v)? };
                if fits && last + 1 != v {
                    return Err(format!("mode {mode} bpe {bpe}: tail fit not monotone at {v}"));
                }
                if fits {
                    last = v;
                }
            }
            Ok(last)
        };
        tail_dims = (max_fit(true)?, max_fit(false)?);
        if !in_tail(tail_dims.0, tail_dims.1)? {
            return Err(format!("mode {mode} bpe {bpe}: {tail_dims:?} does not start in the tail"));
        }
        // A 16-level chain on a tail-sized surface: the levels that stay outside give the tail capacity.
        let (out, info) = lib.surface_info(&elem_surface(mode, bpe, tail_dims.0, tail_dims.1, 1, 16, 0))?;
        for m in info.iter().skip(out.first_mip_in_tail as usize) {
            if m.macro_block_offset != 0 {
                return Err(format!("mode {mode} bpe {bpe}: tail mip with macroBlockOffset {}", m.macro_block_offset));
            }
            tail.push((m.mip_tail_offset, m.tail_x, m.tail_y));
        }
    }
    Ok(Some(ModeEq { mode, bpe_log2, bw_log2: bw.trailing_zeros(), bh_log2: bh.trailing_zeros(), eq, pbx, slice_xor, tail_dims, tail }))
}

/// Model layout of one mip level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MipLayout {
    /// Element dims (`ceil(W_e / 2^i)`).
    pub w: u32,
    /// Element height.
    pub h: u32,
    /// Padded pitch in elements (non-tail levels).
    pub pitch: u32,
    /// Padded height in elements (non-tail levels).
    pub height: u32,
    /// Byte offset of the level origin from the slice base (tail levels: tail block + `mipTailOffset`).
    pub base: u64,
    /// Tail slot (mipTailOffset, tail_x, tail_y) for tail levels.
    pub tail: Option<(u32, u32, u32)>,
}

/// Model layout of one surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Total bytes.
    pub surf_size: u64,
    /// Bytes per slice (= one mip chain).
    pub slice_size: u64,
    /// Mip 0 padded pitch.
    pub pitch: u32,
    /// Mip 0 padded height.
    pub height: u32,
    /// First tail level (= mip count when there is no tail).
    pub first_mip_in_tail: u32,
    /// Per level.
    pub mips: Vec<MipLayout>,
}

/// E3/E4/E5: layout from element dims, smallest level first within each slice, slices back to back.
pub fn layout(t: &ModeEq, w_e: u32, h_e: u32, slices: u32, mips: u32) -> Result<Layout, String> {
    let (bw, bh, bpe) = (1u32 << t.bw_log2, 1u32 << t.bh_log2, 1u64 << t.bpe_log2);
    let dims: Vec<(u32, u32)> = (0..mips).map(|i| (ceil_shift(w_e, i), ceil_shift(h_e, i))).collect();
    let first_tail = if t.linear() || mips == 1 {
        mips
    } else {
        let fit = dims.iter().position(|&(w, h)| w <= t.tail_dims.0 && h <= t.tail_dims.1).map_or(mips, |p| p as u32);
        fit.max(mips.saturating_sub(t.tail.len() as u32))
    };
    let mut out: Vec<MipLayout> = dims
        .iter()
        .map(|&(w, h)| MipLayout {
            w,
            h,
            pitch: align(u64::from(w), u64::from(bw)) as u32,
            height: align(u64::from(h), u64::from(bh)) as u32,
            base: 0,
            tail: None,
        })
        .collect();
    let mut offset = 0u64;
    if first_tail < mips {
        for (j, m) in out.iter_mut().enumerate().skip(first_tail as usize) {
            let slot = *t.tail.get(j - first_tail as usize).ok_or(format!("tail slot {} not probed", j - first_tail as usize))?;
            m.tail = Some(slot);
            m.base = u64::from(slot.0);
        }
        offset = 65536;
    }
    for m in out.iter_mut().take(first_tail as usize).rev() {
        m.base = offset;
        offset += u64::from(m.pitch) * u64::from(m.height) * bpe;
    }
    let first = out.first().ok_or("no mips")?;
    let (pitch, height) = (first.pitch, first.height);
    Ok(Layout { surf_size: offset * u64::from(slices), slice_size: offset, pitch, height, first_mip_in_tail: first_tail, mips: out })
}

/// E2/E4/E5: byte offset of element (`x`, `y`) of `slice`, level `mip`.
pub fn address(t: &ModeEq, l: &Layout, x: u32, y: u32, slice: u32, mip: u32, pbx: u32) -> u64 {
    let m = &l.mips[mip as usize];
    let slice_base = u64::from(slice) * l.slice_size;
    if t.linear() {
        return slice_base + m.base + (u64::from(y) * u64::from(m.pitch) + u64::from(x)) * (1 << t.bpe_log2);
    }
    let low = |x: u32, y: u32| t.eq(x, y) ^ t.xor(pbx, slice);
    match m.tail {
        Some((_, tx, ty)) => slice_base + low(x + tx, y + ty),
        None => {
            let row_blocks = u64::from(m.pitch >> t.bw_log2);
            let block = u64::from(y >> t.bh_log2) * row_blocks + u64::from(x >> t.bw_log2);
            slice_base + m.base + (block << 16) + low(x, y)
        }
    }
}

/// Probed tables plus the struck (mode, bpe) pairs.
pub type Probed = (Vec<ModeEq>, Vec<(u32, u32)>);

/// Probe every (mode, bpe) of the matrix on `lib`; struck pairs are listed separately.
pub fn probe_all(lib: &AddrLib) -> Result<Probed, String> {
    let (mut tables, mut struck) = (Vec::new(), Vec::new());
    for mode in MODES {
        for bpe in [4, 8, 16] {
            match probe(lib, mode, bpe)? {
                Some(t) => tables.push(t),
                None => struck.push((mode, bpe)),
            }
        }
    }
    Ok((tables, struck))
}

const PREAMBLE: &str = r"/// Probed GFX10.3 64 KiB swizzle tables for one (mode, bytes per element).
#[derive(Clone, Copy, Debug)]
pub struct ModeEq {
    /// `AddrSwizzleMode`.
    pub mode: u32,
    /// log2 bytes per element.
    pub bpe_log2: u32,
    /// log2 64 KiB block width in elements.
    pub bw_log2: u32,
    /// log2 block height.
    pub bh_log2: u32,
    /// Address bit k = parity(x & (eq[k] & 0xFFFF)) ^ parity(y & (eq[k] >> 16)).
    pub eq: [u32; 16],
    /// Address XOR per `pbx` bit (0 for non-X modes).
    pub pbx: [u32; 8],
    /// Address XOR per slice-index bit, on top of `slice * slice_size` (0 for non-X modes).
    pub slice_xor: [u32; 8],
    /// A level (of a chain with more than one level) is in the tail when its element dims are <= these.
    pub tail_dims: (u32, u32),
    /// Slot j = (mipTailOffset, tail_x, tail_y) of level `first_mip_in_tail + j`; the length is the capacity.
    pub tail: &'static [(u32, u32, u32)],
}

";

/// `--emit-equations`: the 64KB tables as a self-contained Rust file with a provenance header.
pub fn emit_rust(lib: &AddrLib) -> Result<String, String> {
    let (tables, struck) = probe_all(lib)?;
    let mut body = String::new();
    body.push_str(PREAMBLE);
    let _ = writeln!(body, "/// Struck (mode, bpe) pairs: AddrLib rejects them.");
    let _ = writeln!(body, "pub const STRUCK: &[(u32, u32)] = &{struck:?};\n");
    let tiled: Vec<&ModeEq> = tables.iter().filter(|t| !t.linear()).collect();
    let _ = writeln!(body, "/// Every non-struck 64 KiB (mode, bpe) of the Slice 4 matrix.");
    let _ = writeln!(body, "pub const GFX1030_EQ: [ModeEq; {}] = [", tiled.len());
    for t in tiled {
        let eq: Vec<String> = t.eq.iter().map(|e| format!("{e:#010x}")).collect();
        let pbx: Vec<String> = t.pbx.iter().map(|p| format!("{p:#06x}")).collect();
        let sx: Vec<String> = t.slice_xor.iter().map(|p| format!("{p:#06x}")).collect();
        let _ = writeln!(body, "    ModeEq {{");
        let _ = writeln!(body, "        mode: {}, bpe_log2: {}, bw_log2: {}, bh_log2: {},", t.mode, t.bpe_log2, t.bw_log2, t.bh_log2);
        let _ = writeln!(body, "        eq: [{}],", eq.join(", "));
        let _ = writeln!(body, "        pbx: [{}],", pbx.join(", "));
        let _ = writeln!(body, "        slice_xor: [{}],", sx.join(", "));
        let _ = writeln!(body, "        tail_dims: {:?},", t.tail_dims);
        let _ = writeln!(body, "        tail: &{:?},", t.tail);
        let _ = writeln!(body, "    }},");
    }
    let _ = writeln!(body, "];");
    let chip = lib.chip();
    let mut out = String::new();
    let _ = writeln!(out, "// @generated by `addrlib-oracle --emit-equations`; do not edit. Provenance [B] (spec 12 §3 E1/E4).");
    let _ = writeln!(out, "// AddrLib: Mesa {ADDRLIB_COMMIT} (src/amd/addrlib, MIT, Copyright AMD; not vendored).");
    let _ = writeln!(
        out,
        "// Chip: family {:#x} revision {:#x} gb_addr_config {:#x} (ChipCfg {{ gb_addr_config: {:#x}, rb_plus: true }}).",
        chip.family, chip.revision, chip.gb_addr_config, chip.gb_addr_config
    );
    let _ = writeln!(out, "// SHA-256 of the body below this header: {}", crate::sha256::hex(body.as_bytes()));
    out.push('\n');
    out.push_str(&body);
    Ok(out)
}
