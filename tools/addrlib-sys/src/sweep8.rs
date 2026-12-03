//! `--sweep-slice8`: spec 21 §6 W2 sweep of AddrLib against `biscuit_stream::tile` itself (the committed tables and the
//! runtime layout and address code), over rows T-a (2D 1 B / 2 B), T-b (2D `64KB_Z_X`), T-c (3D) and T-d (MSAA).
//!
//! Layout: every row format × the spec 12 §4 dims² × slices {1, 2, 6} (2D, MSAA) or depth {1, 2, 3, 8, 17, 64, 256}
//! (3D) × full chains (MSAA: one level), compared field by field with convention (b) surface info. `tile` refusing a
//! surface of 4 GiB or more is counted, not failed. Addresses, deduplicated on what `AddrFromCoord` sees (+ `pbx`
//! {0, 0x5A, 0xFF} on `_X` modes): every element (every sample) when the surface holds at most 2^20 elements, else per
//! (mip, slice) the corners, a block-edge lattice (multiples of 32), every tail texel and 4,096 random elements; 3D visits
//! z {0, 1, 2^b - 1, 2^b, last} of each level when not enumerated. Fully enumerated surfaces are also checked for
//! injectivity and bounds. Struck rows must be refused by both sides.
//!
//! `--quick`: dims {1, 17, 64, 129}, slices {1, 2}, depths {1, 3}. `--plant-swizzle-eq` (spec 21 §8): `tile`'s addresses
//! take the flip of `Surface::corrupt_push_words_for_plant`, the one `slice8-load --plant-swizzle-eq` records (an `_X`
//! mode's XOR word changes, flipping those address bits; an S/D mode's two swapped equation rows swap their address
//! bits); the run passes only when address mismatches are reported.

use biscuit_addrlib_sys::{ADDRLIB_COMMIT, AddrLib, Chip, Coord, SurfaceIn};
use biscuit_stream::tile::{self, ChipCfg, Dim, Format, Surface, SwizzleMode, TileError};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const DIMS: [u32; 22] = [1, 2, 3, 4, 5, 7, 16, 17, 63, 64, 65, 127, 128, 129, 250, 256, 1000, 1023, 1024, 2047, 2048, 4096];
const SLICES: [u32; 3] = [1, 2, 6];
const DEPTHS: [u32; 7] = [1, 2, 3, 8, 17, 64, 256];
const QUICK_DIMS: [u32; 4] = [1, 17, 64, 129];
const QUICK_SLICES: [u32; 2] = [1, 2];
const QUICK_DEPTHS: [u32; 2] = [1, 3];
const SAMPLES: [u32; 3] = [2, 4, 8];
const PBX: [u32; 3] = [0, 0x5A, 0xFF];
const RANDOM: u32 = 4096;
const MAX_EXAMPLES: usize = 6;

#[derive(Default)]
struct Stats {
    layouts: u64,
    layout_mismatch: u64,
    refused_4gib: u64,
    struck: u64,
    struck_mismatch: u64,
    addr_surfaces: u64,
    full_surfaces: u64,
    addresses: u64,
    addr_mismatch: u64,
    injective_fail: u64,
    errors: u64,
    examples: Vec<String>,
}

impl Stats {
    fn fail(&mut self, msg: String) {
        if self.examples.len() < MAX_EXAMPLES {
            self.examples.push(msg);
        }
    }

    fn merge(&mut self, o: Stats) {
        self.layouts += o.layouts;
        self.layout_mismatch += o.layout_mismatch;
        self.refused_4gib += o.refused_4gib;
        self.struck += o.struck;
        self.struck_mismatch += o.struck_mismatch;
        self.addr_surfaces += o.addr_surfaces;
        self.full_surfaces += o.full_surfaces;
        self.addresses += o.addresses;
        self.addr_mismatch += o.addr_mismatch;
        self.injective_fail += o.injective_fail;
        self.errors += o.errors;
        let room = MAX_EXAMPLES.saturating_sub(self.examples.len());
        self.examples.extend(o.examples.into_iter().take(room));
    }
}

/// Row formats: (mode, format, dim, samples), every row of the spec 21 §6 table.
fn rows() -> Vec<(SwizzleMode, Format, Dim, u32)> {
    use SwizzleMode::{Linear, Sw64KbD, Sw64KbRX, Sw64KbS, Sw64KbZX};
    let small = [Format::R8Unorm, Format::R8G8Unorm, Format::D16Unorm];
    let plain = |max: u32| Format::ALL.into_iter().filter(move |f| f.block_px() == 1 && f.bpe() <= max);
    let mut v = Vec::new();
    for mode in [Linear, Sw64KbS, Sw64KbD, Sw64KbRX] {
        v.extend(small.map(|f| (mode, f, Dim::D2, 1)));
    }
    v.extend(plain(8).map(|f| (Sw64KbZX, f, Dim::D2, 1)));
    v.extend(Format::ALL.map(|f| (Sw64KbRX, f, Dim::D3, 1)));
    v.extend(plain(8).map(|f| (Sw64KbZX, f, Dim::D3, 1)));
    for samples in SAMPLES {
        v.extend(plain(4).map(|f| (Sw64KbZX, f, Dim::D2, samples)));
    }
    v
}

fn full_chain(w: u32, h: u32, d: u32) -> u32 {
    32 - w.max(h).max(d).leading_zeros()
}

/// What `AddrLib` sees for `s` (convention (b): element dims, bits per element).
fn addr_input(s: &Surface) -> SurfaceIn {
    let b = s.format.block_px();
    SurfaceIn {
        swizzle_mode: s.mode.addr(),
        resource_type: if s.dim == Dim::D3 { 2 } else { 1 },
        format: 0,
        bpp: s.format.bpe() * 8,
        width: s.width_px.div_ceil(b),
        height: s.height_px.div_ceil(b),
        num_slices: s.slices,
        num_mips: s.mips,
        num_samples: s.samples,
        pipe_bank_xor: s.pbx,
    }
}

/// The swizzle-eq plant as an address map: the XOR bits and the swapped in-block bits its push words differ in.
#[derive(Clone, Copy, Default)]
struct Flip {
    xor: u64,
    swap: Option<(usize, usize)>,
}

impl Flip {
    fn of(s: &Surface) -> Result<Self, TileError> {
        let (ex, _) = s.copy_extent(0);
        let good = s.push_words_ext(0, 0, 0, 0, ex * s.format.bpe(), 64)?;
        let mut bad = good;
        s.corrupt_push_words_for_plant(&mut bad);
        let rows: Vec<usize> = (0..16).filter(|&k| good[16 + k] != bad[16 + k]).collect();
        Ok(Self { xor: u64::from(good[9] ^ bad[9]), swap: if let [a, b] = rows[..] { Some((a, b)) } else { None } })
    }

    /// Row `k` of the equation is bit `k` of the in-block offset, which the 64 KiB-aligned base never touches.
    fn apply(self, a: u64) -> u64 {
        let a = a ^ self.xor;
        match self.swap {
            Some((i, j)) if (a >> i ^ a >> j) & 1 != 0 => a ^ (1 << i | 1 << j),
            _ => a,
        }
    }
}

/// Run the sweep; `Ok(true)` when every check passes (`plant`: when address mismatches are reported).
pub fn run(chip: Chip, threads: usize, quick: bool, plant: bool) -> Result<bool, String> {
    let lib = AddrLib::new(chip)?;
    let (tables, struck) = crate::model::probe_keys(&lib, &crate::model::slice8_keys())?;
    println!("addrlib-oracle --sweep-slice8: Mesa {ADDRLIB_COMMIT}, {chip:?}, {threads} threads{}{}", if quick { ", quick" } else { "" }, if plant { ", plant-swizzle-eq" } else { "" });
    let (dims, slices, depths): (&[u32], &[u32], &[u32]) = if quick { (&QUICK_DIMS, &QUICK_SLICES, &QUICK_DEPTHS) } else { (&DIMS, &SLICES, &DEPTHS) };
    println!("rows probed {} struck {struck:?}", tables.len());
    let mut stats = Stats::default();
    check_struck(&lib, &struck, &mut stats);
    let mut layouts = Vec::new();
    let mut addr: BTreeMap<[u32; 10], Surface> = BTreeMap::new();
    for (mode, format, dim, samples) in rows() {
        for &w in dims {
            for &h in dims {
                for &slices in if dim == Dim::D3 { depths } else { slices } {
                    let mips = match (dim, samples) {
                        (_, 2..) => 1,
                        (Dim::D3, _) => full_chain(w, h, slices),
                        (Dim::D2, _) => full_chain(w, h, 1),
                    };
                    let surf = Surface { mode, format, width_px: w, height_px: h, slices, mips, pbx: 0, chip: ChipCfg::NAVI21_0X444, dim, samples };
                    layouts.push(surf);
                    for &pbx in if mode.xor() { &PBX[..] } else { &PBX[..1] } {
                        let s = Surface { pbx, ..surf };
                        let i = addr_input(&s);
                        let key = [i.swizzle_mode, i.resource_type, i.bpp, i.width, i.height, i.num_slices, i.num_mips, i.num_samples, i.pipe_bank_xor, 0];
                        addr.entry(key).or_insert(s);
                    }
                }
            }
        }
    }
    let addr: Vec<Surface> = addr.into_values().collect();
    println!("cases: {} layout surfaces, {} distinct address surfaces", layouts.len(), addr.len());
    let next = AtomicUsize::new(0);
    let total = Mutex::new(stats);
    let start = std::time::Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut st = Stats::default();
                match AddrLib::new(chip) {
                    Ok(lib) => loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if let Some(s) = layouts.get(i) {
                            check_layout(&lib, s, &mut st);
                        } else if let Some(s) = addr.get(i - layouts.len()) {
                            check_addresses(&lib, s, plant, &mut st);
                        } else {
                            break;
                        }
                    },
                    Err(e) => {
                        st.errors += 1;
                        st.fail(e);
                    }
                }
                if let Ok(mut t) = total.lock() {
                    t.merge(st);
                }
            });
        }
    });
    let s = total.into_inner().map_err(|_| "worker panicked".to_string())?;
    println!("elapsed {:.1} s", start.elapsed().as_secs_f64());
    println!("struck rows refused by both sides: {} checked, {} mismatches", s.struck, s.struck_mismatch);
    println!("layout: {} surfaces, {} mismatches, {} refused by tile at 4 GiB or more", s.layouts, s.layout_mismatch, s.refused_4gib);
    println!(
        "addresses: {} surfaces ({} fully enumerated), {} addresses, {} mismatches; injectivity/bounds failures {}; errors {}",
        s.addr_surfaces, s.full_surfaces, s.addresses, s.addr_mismatch, s.injective_fail, s.errors
    );
    for e in &s.examples {
        println!("  {e}");
    }
    if plant {
        let seen = s.addr_mismatch > 0;
        println!("plant-swizzle-eq: {} address mismatches: {}", s.addr_mismatch, if seen { "PLANT DETECTED" } else { "PLANT NOT DETECTED" });
        return Ok(seen);
    }
    let pass = s.layout_mismatch + s.struck_mismatch + s.addr_mismatch + s.injective_fail + s.errors == 0;
    println!("{}", if pass { "PASS: 0 mismatches" } else { "FAIL" });
    Ok(pass)
}

/// Every struck key, and `Z_X` with BCn: AddrLib rejects it and `tile` refuses it with `UnsupportedMode`.
fn check_struck(lib: &AddrLib, struck: &[crate::model::Key], st: &mut Stats) {
    let by_bpe = |b: u32| Format::ALL.into_iter().find(|f| f.bpe() == b && f.block_px() == 1);
    let mut cases: Vec<Surface> = Vec::new();
    for &(mode, bpe, rtype, samples) in struck {
        let (Ok(mode), Some(format)) = (SwizzleMode::from_addr(mode), by_bpe(bpe)) else { continue };
        let dim = if rtype == 2 { Dim::D3 } else { Dim::D2 };
        cases.push(Surface { mode, format, width_px: 64, height_px: 64, slices: 1, mips: 1, pbx: 0, chip: ChipCfg::NAVI21_0X444, dim, samples });
    }
    for format in Format::ALL.into_iter().filter(|f| f.block_px() == 4) {
        for dim in [Dim::D2, Dim::D3] {
            cases.push(Surface { mode: SwizzleMode::Sw64KbZX, format, width_px: 64, height_px: 64, slices: 1, mips: 1, pbx: 0, chip: ChipCfg::NAVI21_0X444, dim, samples: 1 });
        }
    }
    for s in cases {
        st.struck += 1;
        let mut a = addr_input(&s);
        if s.format.block_px() == 4 {
            // Convention (a): AddrLib sees the BCn format.
            a = SurfaceIn { format: 0x31 + u32::from(s.format.bpe() == 16) * 6, bpp: 0, width: s.width_px, height: s.height_px, ..a };
        }
        let addrlib_ok = lib.surface_info(&a).is_ok() && (s.samples == 1 || lib.addr_from_coord(&a, Coord { sample: 1, ..Coord::default() }).is_ok());
        if addrlib_ok || s.layout() != Err(TileError::UnsupportedMode) {
            st.struck_mismatch += 1;
            st.fail(format!("struck {s:?}: addrlib accepts {addrlib_ok}, tile {:?}", s.layout().err()));
        }
    }
}

fn check_layout(lib: &AddrLib, s: &Surface, st: &mut Stats) {
    st.layouts += 1;
    let tag = format!("{:?} {:?} {:?} {}x{}x{} s{} mips {}", s.mode, s.format, s.dim, s.width_px, s.height_px, s.slices, s.samples, s.mips);
    let (out, info) = match lib.surface_info(&addr_input(s)) {
        Ok(v) => v,
        Err(e) => {
            st.errors += 1;
            return st.fail(format!("{tag}: {e}"));
        }
    };
    let l = match s.layout() {
        Ok(l) => l,
        Err(TileError::TooLarge) if out.surf_size >= 1 << 32 => {
            st.refused_4gib += 1;
            return;
        }
        Err(e) => {
            st.layout_mismatch += 1;
            return st.fail(format!("{tag}: tile refuses ({e}), addrlib surf_size {}", out.surf_size));
        }
    };
    let mut bad = Vec::new();
    let m0 = &l.mips[0];
    if (out.surf_size, out.slice_size, out.pitch, out.height) != (l.surf_size, l.slice_size, m0.pitch, m0.height) {
        bad.push(format!("size/slice/pitch/height addrlib {:?} tile {:?}", (out.surf_size, out.slice_size, out.pitch, out.height), (l.surf_size, l.slice_size, m0.pitch, m0.height)));
    }
    if s.mode != SwizzleMode::Linear && (out.first_mip_in_tail != l.first_mip_in_tail || (out.mip_chain_in_tail != 0) != (l.first_mip_in_tail == 0)) {
        bad.push(format!("first tail addrlib {} (chain {}) tile {}", out.first_mip_in_tail, out.mip_chain_in_tail, l.first_mip_in_tail));
    }
    for (i, (a, m)) in info.iter().zip(&l.mips).enumerate() {
        let base = a.macro_block_offset + u64::from(a.mip_tail_offset);
        if base != m.base {
            bad.push(format!("mip {i} base addrlib {base} tile {}", m.base));
        }
        match m.tail {
            None if (a.pitch, a.height) != (m.pitch, m.height) => bad.push(format!("mip {i} pitch/height addrlib {}x{} tile {}x{}", a.pitch, a.height, m.pitch, m.height)),
            Some(t) if (a.macro_block_offset, a.mip_tail_offset, a.tail_x, a.tail_y, a.tail_z) != (0, t.mip_tail_offset, t.tail_x, t.tail_y, 0) => {
                bad.push(format!("mip {i} tail addrlib {a:?} tile {t:?}"));
            }
            _ => {}
        }
    }
    if !bad.is_empty() {
        st.layout_mismatch += 1;
        st.fail(format!("{tag}: {}", bad.join("; ")));
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % u64::from(n.max(1))) as u32
    }
}

fn edges(n: u32, b: u32) -> Vec<u32> {
    let mut v: Vec<u32> = (1..=n.div_ceil(b)).flat_map(|k| [k * b - 1, k * b]).filter(|&e| e < n).collect();
    v.extend([0, n - 1]);
    v.sort_unstable();
    v.dedup();
    v
}

fn check_addresses(lib: &AddrLib, s: &Surface, plant: bool, st: &mut Stats) {
    let tag = format!("{:?} {:?} {:?} {}x{}x{} s{} mips {} pbx {:#x}", s.mode, s.format, s.dim, s.width_px, s.height_px, s.slices, s.samples, s.mips, s.pbx);
    let Ok(l) = s.layout() else { return }; // refusals are judged by the layout check
    let flip = match plant.then(|| Flip::of(s)).transpose() {
        Ok(f) => f.unwrap_or_default(),
        Err(e) => {
            st.errors += 1;
            return st.fail(format!("{tag}: plant push words {e:?}"));
        }
    };
    st.addr_surfaces += 1;
    let input = addr_input(s);
    let d3 = s.dim == Dim::D3;
    let samples = s.samples;
    let planes = |mip: u32| if d3 { s.copy_planes(mip) } else { s.slices };
    let elements: u64 = l.mips.iter().enumerate().map(|(i, m)| u64::from(m.elem_w) * u64::from(m.elem_h) * u64::from(planes(i as u32))).sum::<u64>() * u64::from(samples);
    let full = elements <= 1 << 20;
    st.full_surfaces += u64::from(full);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (u64::from(s.width_px) << 40 | u64::from(s.height_px) << 20 | u64::from(s.slices) << 8 | u64::from(s.pbx)));
    let mut seen = Vec::new();
    let mut mismatches = 0u64;
    for (mip, m) in l.mips.iter().enumerate() {
        let mip = mip as u32;
        let n = planes(mip);
        let zs: Vec<u32> = if full || !d3 {
            (0..n).collect()
        } else {
            let mut z: Vec<u32> = (0..9).flat_map(|b| [(1u32 << b) - 1, 1 << b]).chain([n - 1]).filter(|&z| z < n).collect();
            z.dedup();
            z
        };
        for &z in &zs {
            let mut coords = Vec::new();
            for sample in 0..samples {
                let c = |x, y| tile::Coord { x, y, slice: z, sample, mip };
                if full || m.tail.is_some() || u64::from(m.elem_w) * u64::from(m.elem_h) <= 8192 {
                    coords.extend((0..m.elem_h).flat_map(|y| (0..m.elem_w).map(move |x| c(x, y))));
                    continue;
                }
                let (ex, ey) = (edges(m.elem_w, 32), edges(m.elem_h, 32)); // every block edge (blocks are 32..256 wide)
                if ex.len() * ey.len() <= 4096 {
                    coords.extend(ey.iter().flat_map(|&y| ex.iter().map(move |&x| c(x, y))));
                } else {
                    for _ in 0..4096 {
                        let (x, y) = (ex[rng.below(ex.len() as u32) as usize], ey[rng.below(ey.len() as u32) as usize]);
                        coords.push(c(x, y));
                    }
                }
                for _ in 0..RANDOM / samples {
                    coords.push(c(rng.below(m.elem_w), rng.below(m.elem_h)));
                }
            }
            let oracle: Vec<Coord> = coords.iter().map(|c| Coord { x: c.x, y: c.y, slice: c.slice, mip: c.mip, sample: c.sample }).collect();
            let (want, got) = match (lib.addr_from_coords(&input, &oracle), s.addresses(&coords)) {
                (Ok(a), Ok(b)) => (a, b.into_iter().map(|t| flip.apply(t)).collect::<Vec<_>>()),
                (a, b) => {
                    st.errors += 1;
                    return st.fail(format!("{tag}: mip {mip} z/slice {z}: addrlib {:?} tile {:?}", a.err(), b.err()));
                }
            };
            st.addresses += coords.len() as u64;
            for (c, (&a, &t)) in coords.iter().zip(want.iter().zip(&got)) {
                if a != t {
                    mismatches += 1;
                    if mismatches <= 2 {
                        st.fail(format!("{tag}: {c:?}: addrlib {a:#x} tile {t:#x} xor {:#x}", a ^ t));
                    }
                }
            }
            if full {
                seen.extend(want);
            }
        }
    }
    st.addr_mismatch += mismatches;
    if full {
        let n = seen.len();
        seen.sort_unstable();
        seen.dedup();
        let bpe = u64::from(s.format.bpe());
        if seen.len() != n || !seen.iter().all(|&a| a % bpe == 0 && a + bpe <= l.surf_size) {
            st.injective_fail += 1;
            st.fail(format!("{tag}: address map not injective/in bounds ({} distinct of {n})", seen.len()));
        }
    }
}
