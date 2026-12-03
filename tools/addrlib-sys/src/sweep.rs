//! `--sweep-slice4`: spec 12 §4 parity sweep of AddrLib against the pure-equation model (`model.rs`).
//!
//! Layout cases: modes × formats × dims² × slices {1,2,6} × full chains. BCn surface info uses convention (a) and is also
//! compared with convention (b). Address cases are deduplicated on what `AddrFromCoord` sees (convention (b) surface +
//! `pbx`): every element when the surface holds ≤ 2^20 elements, else per (mip, slice) corners, a block-edge lattice
//! (≤ 4,096 points), 4,096 random elements and every tail texel. Fully enumerated surfaces are also checked for
//! injectivity and bounds (the tile → detile round trip is then the identity).

use crate::model::{self, FORMATS, Format, Layout, MODES, ModeEq, elem_surface};
use biscuit_addrlib_sys::{ADDRLIB_COMMIT, AddrLib, Chip, Coord, SurfaceIn};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const DIMS: [u32; 25] = [1, 2, 3, 4, 5, 7, 16, 17, 63, 64, 65, 127, 128, 129, 250, 256, 1000, 1023, 1024, 2047, 2048, 4096, 4097, 8191, 8192];
const SLICES: [u32; 3] = [1, 2, 6];
const PBX: [u32; 3] = [0, 0x5A, 0xFF];
const MAX_EXAMPLES: usize = 4;

#[derive(Default)]
struct Stats {
    layout_surfaces: u64,
    layout_mismatch: u64,
    conv_ab_mismatch: u64,
    e4_checks: u64,
    e4_mismatch: u64,
    vk_extent_differs: u64,
    vk_extent_overflow: u64,
    addr_surfaces: u64,
    full_surfaces: u64,
    addresses: u64,
    addr_mismatch: u64,
    roundtrip_fail: u64,
    errors: u64,
    /// Failing events per (kind, mode), plus informational tallies.
    per_mode: BTreeMap<(&'static str, u32), u64>,
    examples: BTreeMap<(&'static str, u32), Vec<String>>,
}

impl Stats {
    fn tally(&mut self, kind: &'static str, mode: u32, n: u64) {
        *self.per_mode.entry((kind, mode)).or_default() += n;
    }

    fn fail(&mut self, kind: &'static str, mode: u32, msg: String) {
        self.tally(kind, mode, 1);
        self.example(kind, mode, msg);
    }

    fn example(&mut self, kind: &'static str, mode: u32, msg: String) {
        let v = self.examples.entry((kind, mode)).or_default();
        if v.len() < MAX_EXAMPLES {
            v.push(msg);
        }
    }

    fn merge(&mut self, o: Stats) {
        self.layout_surfaces += o.layout_surfaces;
        self.layout_mismatch += o.layout_mismatch;
        self.conv_ab_mismatch += o.conv_ab_mismatch;
        self.e4_checks += o.e4_checks;
        self.e4_mismatch += o.e4_mismatch;
        self.vk_extent_differs += o.vk_extent_differs;
        self.vk_extent_overflow += o.vk_extent_overflow;
        self.addr_surfaces += o.addr_surfaces;
        self.full_surfaces += o.full_surfaces;
        self.addresses += o.addresses;
        self.addr_mismatch += o.addr_mismatch;
        self.roundtrip_fail += o.roundtrip_fail;
        self.errors += o.errors;
        for (k, n) in o.per_mode {
            *self.per_mode.entry(k).or_default() += n;
        }
        for (k, v) in o.examples {
            let mine = self.examples.entry(k).or_default();
            mine.extend(v.into_iter().take(MAX_EXAMPLES.saturating_sub(mine.len())));
        }
    }
}

#[derive(Clone, Copy)]
struct LayoutCase {
    mode: u32,
    fmt: Format,
    w: u32,
    h: u32,
    slices: u32,
}

/// What `AddrFromCoord` sees: (mode, bpe, element w, element h, slices, mips, pbx).
type AddrKey = (u32, u32, u32, u32, u32, u32, u32);

fn mips_for(w_px: u32, h_px: u32) -> u32 {
    32 - w_px.max(h_px).leading_zeros()
}

fn elem_dims(fmt: &Format, w: u32, h: u32) -> (u32, u32) {
    if fmt.addr_fmt != 0 { (w.div_ceil(4), h.div_ceil(4)) } else { (w, h) }
}

fn table(tables: &[ModeEq], mode: u32, bpe: u32) -> Option<&ModeEq> {
    tables.iter().find(|t| t.mode == mode && 1 << t.bpe_log2 == bpe)
}

/// Run the sweep; `Ok(true)` when every check passes.
pub fn run(chip: Chip, threads: usize) -> Result<bool, String> {
    let lib = AddrLib::new(chip)?;
    let (tables, struck) = model::probe_all(&lib)?;
    println!("addrlib-oracle --sweep-slice4: Mesa {ADDRLIB_COMMIT}, {chip:?}, {threads} threads");
    report_tables(&lib, &tables, &struck)?;

    let mut layout_cases = Vec::new();
    let mut addr_keys = BTreeSet::new();
    for mode in MODES {
        for fmt in FORMATS {
            if table(&tables, mode, fmt.bpe).is_none() {
                continue;
            }
            for w in DIMS {
                for h in DIMS {
                    for slices in SLICES {
                        layout_cases.push(LayoutCase { mode, fmt, w, h, slices });
                        let (we, he) = elem_dims(&fmt, w, h);
                        for pbx in if mode == 27 { &PBX[..] } else { &PBX[..1] } {
                            addr_keys.insert((mode, fmt.bpe, we, he, slices, mips_for(w, h), *pbx));
                        }
                    }
                }
            }
        }
    }
    let addr_keys: Vec<AddrKey> = addr_keys.into_iter().collect();
    println!("cases: {} layout surfaces, {} distinct address surfaces", layout_cases.len(), addr_keys.len());

    let next = AtomicUsize::new(0);
    let total = Mutex::new(Stats::default());
    let start = std::time::Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut stats = Stats::default();
                match AddrLib::new(chip) {
                    Ok(lib) => loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if let Some(c) = layout_cases.get(i) {
                            check_layout(&lib, &tables, c, &mut stats);
                        } else if let Some(k) = addr_keys.get(i - layout_cases.len()) {
                            check_addresses(&lib, &tables, *k, &mut stats);
                        } else {
                            break;
                        }
                    },
                    Err(e) => {
                        stats.errors += 1;
                        stats.fail("error", 0, e);
                    }
                }
                if let Ok(mut t) = total.lock() {
                    t.merge(stats);
                }
            });
        }
    });
    let s = total.into_inner().map_err(|_| "worker panicked".to_string())?;
    println!("elapsed {:.1} s", start.elapsed().as_secs_f64());
    println!(
        "layout: {} surfaces, {} mismatches; convention (a) vs (b): {} mismatches",
        s.layout_surfaces, s.layout_mismatch, s.conv_ab_mismatch
    );
    println!(
        "E4: {} tail levels, {} slot-table mismatches ((mipTailOffset, tail_x, tail_y) size-independent, tail block at 0)",
        s.e4_checks, s.e4_mismatch
    );
    println!(
        "E3 BCn copy extent: {} (format, size, mip) where Vulkan blocks != AddrLib element dims, {} overflow the level",
        s.vk_extent_differs, s.vk_extent_overflow
    );
    println!(
        "addresses: {} surfaces ({} fully enumerated), {} addresses, {} mismatches; round-trip failures {}; errors {}",
        s.addr_surfaces, s.full_surfaces, s.addresses, s.addr_mismatch, s.roundtrip_fail, s.errors
    );
    for ((kind, mode), n) in &s.per_mode {
        println!("  {kind} mode {mode}: {n}");
    }
    for ((kind, mode), v) in &s.examples {
        for e in v {
            println!("  [{kind} mode {mode}] {e}");
        }
    }
    let failures = s.layout_mismatch + s.conv_ab_mismatch + s.e4_mismatch + s.vk_extent_overflow;
    let pass = failures + s.addr_mismatch + s.roundtrip_fail + s.errors == 0;
    println!("{}", if pass { "PASS: 0 mismatches" } else { "FAIL" });
    Ok(pass)
}

/// Print the probed tables plus the chip-revision and RB+ controls.
fn report_tables(lib: &AddrLib, tables: &[ModeEq], struck: &[model::Key]) -> Result<(), String> {
    println!("struck (mode, bpe): {struck:?}");
    for t in tables {
        let pbx_is_shift8 = t.pbx.iter().enumerate().all(|(b, &p)| p == 1 << (b + 8));
        let pbx_zero = t.pbx.iter().all(|&p| p == 0);
        let above_block = t.eq.iter().any(|&m| (m & 0xFFFF) >> t.bw_log2 != 0 || (m >> 16) >> t.bh_log2 != 0);
        println!(
            "mode {:2} bpe {:2}: block {}x{} tail_dims {:?} tail slots {} pbx {} eq uses bits above block {}",
            t.mode,
            1 << t.bpe_log2,
            1 << t.bw_log2,
            1 << t.bh_log2,
            t.tail_dims,
            t.tail.len(),
            if pbx_is_shift8 { "== pbx << 8" } else if pbx_zero { "ignored" } else { "OTHER" },
            above_block
        );
        if !pbx_is_shift8 && !pbx_zero {
            println!("    pbx patterns {:x?}", t.pbx);
        }
        if t.slice_xor.iter().any(|&x| x != 0) {
            println!("    slice-bit XOR patterns {:x?}", t.slice_xor);
        }
    }
    let chip = lib.chip();
    let controls = [
        ("revision 0x29", Chip { revision: 0x29, ..chip }),
        ("gb_addr_config 0x343", Chip { gb_addr_config: 0x343, ..chip }),
        ("Navi10 (non-RB+) rev 0x01", Chip::NAVI10),
    ];
    for (name, other) in controls {
        let (o, _) = model::probe_all(&AddrLib::new(other)?)?;
        let diff: Vec<String> = tables
            .iter()
            .filter(|t| o.iter().find(|u| u.mode == t.mode && u.bpe_log2 == t.bpe_log2) != Some(t))
            .map(|t| format!("({}, {})", t.mode, 1 << t.bpe_log2))
            .collect();
        println!("control {name}: tables differ for {}", if diff.is_empty() { "none".into() } else { diff.join(" ") });
    }
    Ok(())
}

fn check_layout(lib: &AddrLib, tables: &[ModeEq], c: &LayoutCase, s: &mut Stats) {
    let Some(t) = table(tables, c.mode, c.fmt.bpe) else { return };
    let mips = mips_for(c.w, c.h);
    let (we, he) = elem_dims(&c.fmt, c.w, c.h);
    let tag = format!("mode {} {} {}x{} slices {}", c.mode, c.fmt.name, c.w, c.h, c.slices);
    s.layout_surfaces += 1;
    let conv_b = elem_surface(c.mode, c.fmt.bpe, we, he, c.slices, mips, 0);
    let input = if c.fmt.addr_fmt != 0 { SurfaceIn { format: c.fmt.addr_fmt, bpp: 0, width: c.w, height: c.h, ..conv_b } } else { conv_b };
    let (out, info) = match lib.surface_info(&input) {
        Ok(v) => v,
        Err(e) => {
            s.errors += 1;
            return s.fail("error", c.mode, format!("{tag}: {e}"));
        }
    };
    if c.fmt.addr_fmt != 0 {
        match lib.surface_info(&conv_b) {
            Ok((ob, ib)) if ob == out && ib == info => {}
            Ok(_) => {
                s.conv_ab_mismatch += 1;
                s.fail("conv", c.mode, format!("{tag}: convention (a) and (b) layouts differ"));
            }
            Err(e) => {
                s.errors += 1;
                s.fail("error", c.mode, format!("{tag}: convention (b): {e}"));
            }
        }
        if out.bpp != c.fmt.bpe * 8 {
            s.conv_ab_mismatch += 1;
            s.fail("conv", c.mode, format!("{tag}: convention (a) bpp {}", out.bpp));
        }
    }
    let l = match model::layout(t, we, he, c.slices, mips) {
        Ok(l) => l,
        Err(e) => {
            s.errors += 1;
            return s.fail("error", c.mode, format!("{tag}: model: {e}"));
        }
    };
    let mut bad = Vec::new();
    let tiled = !t.linear();
    if (out.surf_size, out.slice_size, out.pitch, out.height) != (l.surf_size, l.slice_size, l.pitch, l.height) {
        bad.push(format!(
            "size/pitch/height addrlib ({}, {}, {}, {}) model ({}, {}, {}, {})",
            out.surf_size, out.slice_size, out.pitch, out.height, l.surf_size, l.slice_size, l.pitch, l.height
        ));
    }
    if (out.block_width, out.block_height) != (1 << t.bw_log2, 1 << t.bh_log2) {
        bad.push(format!("block {}x{}", out.block_width, out.block_height));
    }
    if tiled && (out.first_mip_in_tail != l.first_mip_in_tail || (out.mip_chain_in_tail != 0) != (l.first_mip_in_tail == 0)) {
        bad.push(format!("first tail addrlib {} (chain {}) model {}", out.first_mip_in_tail, out.mip_chain_in_tail, l.first_mip_in_tail));
    }
    for (i, (a, m)) in info.iter().zip(&l.mips).enumerate() {
        let base = a.macro_block_offset + u64::from(a.mip_tail_offset);
        if base != m.base {
            bad.push(format!("mip {i} base addrlib {base} model {}", m.base));
        }
        match m.tail {
            None if (a.pitch, a.height) != (m.pitch, m.height) => {
                bad.push(format!("mip {i} pitch/height addrlib {}x{} model {}x{}", a.pitch, a.height, m.pitch, m.height));
            }
            Some(slot) => {
                s.e4_checks += 1;
                if u64::from(a.mip_tail_offset) != t.eq(a.tail_x, a.tail_y) {
                    s.tally("info: E4 identity mipTailOffset != eq(tail_x, tail_y)", c.mode, 1);
                }
                if a.macro_block_offset != 0 || slot != (a.mip_tail_offset, a.tail_x, a.tail_y) {
                    s.e4_mismatch += 1;
                    let got = (a.mip_tail_offset, a.tail_x, a.tail_y, a.macro_block_offset);
                    bad.push(format!("mip {i} tail addrlib (offset, x, y, mbo) {got:?} model {slot:?}"));
                }
            }
            None => {}
        }
        if c.fmt.addr_fmt != 0 {
            let (vw, vh) = ((c.w >> i).max(1).div_ceil(4), (c.h >> i).max(1).div_ceil(4));
            if (vw, vh) != (m.w, m.h) {
                s.vk_extent_differs += 1;
            }
            let (pw, ph) = match m.tail {
                Some(_) => (t.tail_dims.0, t.tail_dims.1),
                None => (m.pitch, m.height),
            };
            if vw > m.w || vh > m.h || vw > pw || vh > ph {
                s.vk_extent_overflow += 1;
                bad.push(format!("mip {i} Vulkan extent {vw}x{vh} exceeds {}x{}", m.w, m.h));
            }
        }
    }
    if !bad.is_empty() {
        s.layout_mismatch += 1;
        s.fail("layout", c.mode, format!("{tag}: {}", bad.join("; ")));
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % u64::from(n)) as u32
    }
}

fn edges(n: u32, b: u32) -> Vec<u32> {
    let mut v: Vec<u32> = (1..=n.div_ceil(b)).flat_map(|k| [k * b - 1, k * b]).filter(|&e| e < n).collect();
    v.extend([0, n - 1]);
    v.sort_unstable();
    v.dedup();
    v
}

fn coords_for(t: &ModeEq, l: &Layout, slice: u32, mip: u32, full: bool, rng: &mut Rng) -> Vec<Coord> {
    let m = &l.mips[mip as usize];
    let c = |x, y| Coord { x, y, slice, mip, sample: 0 };
    if full || m.tail.is_some() || u64::from(m.w) * u64::from(m.h) <= 8192 {
        return (0..m.h).flat_map(|y| (0..m.w).map(move |x| c(x, y))).collect();
    }
    let (ex, ey) = (edges(m.w, 1 << t.bw_log2), edges(m.h, 1 << t.bh_log2));
    let mut v: Vec<Coord> = Vec::new();
    if ex.len() * ey.len() <= 4096 {
        v.extend(ey.iter().flat_map(|&y| ex.iter().map(move |&x| c(x, y))));
    } else {
        for _ in 0..4096 {
            let (x, y) = (ex[rng.below(ex.len() as u32) as usize], ey[rng.below(ey.len() as u32) as usize]);
            v.push(c(x, y));
        }
    }
    v.extend((0..4096).map(|_| c(rng.below(m.w), rng.below(m.h))));
    v
}

fn check_addresses(lib: &AddrLib, tables: &[ModeEq], k: AddrKey, s: &mut Stats) {
    let (mode, bpe, we, he, slices, mips, pbx) = k;
    let Some(t) = table(tables, mode, bpe) else { return };
    let tag = format!("mode {mode} bpe {bpe} {we}x{he} el slices {slices} mips {mips} pbx {pbx:#x}");
    let l = match model::layout(t, we, he, slices, mips) {
        Ok(l) => l,
        Err(e) => {
            s.errors += 1;
            return s.fail("error", mode, format!("{tag}: model: {e}"));
        }
    };
    s.addr_surfaces += 1;
    let elements: u64 = l.mips.iter().map(|m| u64::from(m.w) * u64::from(m.h)).sum::<u64>() * u64::from(slices);
    let full = elements <= 1 << 20;
    s.full_surfaces += u64::from(full);
    let surface = elem_surface(mode, bpe, we, he, slices, mips, pbx);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (u64::from(we) << 32 | u64::from(he) << 8 | u64::from(slices) << 4 | u64::from(mode)));
    let mut seen = Vec::new();
    let mut mismatches = 0u64;
    for slice in 0..slices {
        for mip in 0..mips {
            let coords = coords_for(t, &l, slice, mip, full, &mut rng);
            let got = match lib.addr_from_coords(&surface, &coords) {
                Ok(v) => v,
                Err(e) => {
                    s.errors += 1;
                    return s.fail("error", mode, format!("{tag}: {e}"));
                }
            };
            s.addresses += coords.len() as u64;
            for (c, &a) in coords.iter().zip(&got) {
                let m = model::address(t, &l, c.x, c.y, c.slice, c.mip, pbx);
                if m != a {
                    mismatches += 1;
                    if mismatches <= 2 {
                        let (x, y) = (c.x, c.y);
                        let at = format!("({x}, {y}) slice {} mip {}", c.slice, c.mip);
                        s.example("addr", mode, format!("{tag}: {at}: addrlib {a:#x} model {m:#x} xor {:#x}", a ^ m));
                    }
                }
            }
            if full {
                seen.extend(got);
            }
        }
    }
    s.addr_mismatch += mismatches;
    if mismatches != 0 {
        s.tally("address mismatches", mode, mismatches);
    }
    if full {
        let n = seen.len();
        seen.sort_unstable();
        seen.dedup();
        let in_bounds = seen.iter().all(|&a| a % u64::from(bpe) == 0 && a + u64::from(bpe) <= l.surf_size);
        if seen.len() != n || !in_bounds {
            s.roundtrip_fail += 1;
            s.fail("roundtrip", mode, format!("{tag}: address map not injective/in bounds ({} distinct of {n})", seen.len()));
        }
    }
}
