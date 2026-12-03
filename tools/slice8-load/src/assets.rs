//! Every asset of a run, generated at run time: authored procedural bytes (the plaintext, made first), their encodings
//! (stored, zlib from the reference crate, `IBE0` from the tool-side encoder), tiled surfaces built with
//! `biscuit_stream::tile`, and what the guest must hand back. Nothing here is committed and nothing leaves the run
//! directory.

use crate::Res;
use crate::entropy::{CHUNK, Table};
use biscuit_guests::slice8::*;
use biscuit_storage::Frame;
use biscuit_stream::tile::{ChipCfg, Dim, Format, Surface, SwizzleMode};
use miniz_oxide::deflate::compress_to_vec_zlib;
use miniz_oxide::inflate::decompress_to_vec_zlib;
use std::path::Path;

const STREAM_BYTES: usize = 200_000;
/// zlib level of every compressed asset.
const LEVEL: u8 = 6;

/// One texture and what DIRECT must sample from it.
pub struct Texture {
    /// What the guest is told.
    pub tex: Tex,
    /// `(tex_sub, one r | g << 8 | b << 16 | a << 24 word per texel as bytes)` of every sampled plane.
    pub expected: Vec<(u32, Vec<u8>)>,
    /// The entropy table slot of an entropy codec.
    pub slot: Option<u32>,
    /// A label for reports.
    pub label: String,
}

/// The generated run.
pub struct Assets {
    pub streams: [Asset; STREAMS],
    pub stream_plain: Vec<Vec<u8>>,
    pub order: [Asset; 3],
    pub order_plain: [Vec<u8>; 3],
    pub auto: Asset,
    pub auto_plain: Vec<u8>,
    pub sustain: [Asset; 2],
    pub sustain_plain: [Vec<u8>; 2],
    pub textures: Vec<Texture>,
    pub tables: [Table; 2],
    /// Streams damaged for `--plant corrupt-stream`.
    pub corrupted: u32,
}

/// Authored procedural bytes: runs, gradients and a little noise, skewed enough to compress.
fn content(seed: u32, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let n = biscuit_guests::pattern(i as u64 / 5, u64::from(seed) | 0x8_0000_0000);
            match n % 7 {
                0..=2 => ((i / 97) as u32 + seed) as u8 & 0x1F,
                3 | 4 => (i % 13) as u8 + (seed % 5) as u8,
                5 => (n >> 8) as u8 & 0x3F,
                _ => (n >> 16) as u8,
            }
        })
        .collect()
}

fn name(s: &str) -> Res<[u16; NAME_UNITS]> {
    let mut out = [0u16; NAME_UNITS];
    let wide: Vec<u16> = s.encode_utf16().collect();
    if wide.len() >= NAME_UNITS {
        return Err(format!("asset name `{s}` is too long").into());
    }
    out[..wide.len()].copy_from_slice(&wide);
    Ok(out)
}

struct Writer<'a> {
    dir: &'a Path,
    tables: &'a [Table; 2],
    plant: bool,
    corrupted: u32,
}

impl Writer<'_> {
    fn table(&self, slot: u32) -> Res<&Table> {
        self.tables.iter().find(|t| t.slot == slot).ok_or_else(|| format!("no table in slot {slot}").into())
    }

    /// `plain` in `codec`, checked against the reference inflate and the CPU reference decode.
    fn encode(&self, plain: &[u8], codec: u32, slot: u32) -> Res<Vec<u8>> {
        let frame = || -> Res<Vec<u8>> {
            let t = self.table(slot)?;
            let f = t.frame(plain);
            let parsed = Frame::parse(&f, plain.len() as u32).map_err(|e| format!("encoder produced a bad frame: {e:?}"))?;
            if parsed.decode_reference(&f, &t.entries).ok().as_deref() != Some(plain) {
                return Err("the reference decode of the encoder's frame differs from the plaintext".into());
            }
            Ok(f)
        };
        let zlib = |bytes: &[u8]| -> Res<Vec<u8>> {
            let z = compress_to_vec_zlib(bytes, LEVEL);
            if decompress_to_vec_zlib(&z).ok().as_deref() != Some(bytes) {
                return Err("the reference inflate differs from its input".into());
            }
            Ok(z)
        };
        Ok(match codec {
            CODEC_NONE => plain.to_vec(),
            CODEC_ZLIB => zlib(plain)?,
            CODEC_ENTROPY => frame()?,
            CODEC_ZLIB_ENTROPY => {
                let f = frame()?;
                [(f.len() as u32).to_le_bytes().to_vec(), zlib(&f)?].concat()
            }
            other => return Err(format!("unknown codec {other:#x}").into()),
        })
    }

    /// Damages a zlib or entropy stream so the reference decoder of its codec refuses it (the frame header and chunk
    /// table of an entropy stream stay intact: the damage is in the compressed data).
    fn corrupt(&mut self, file: &mut [u8], codec: u32, plain: &[u8], slot: u32) -> Res<()> {
        let first = if codec == CODEC_ZLIB { 2 } else { 24 + 20 * plain.len().div_ceil(CHUNK) };
        for at in (first + (file.len() - first) / 2..file.len()).step_by(7) {
            file[at] ^= 0x10;
            let refused = if codec == CODEC_ZLIB {
                decompress_to_vec_zlib(file).is_err()
            } else {
                let t = self.table(slot)?;
                Frame::parse(file, plain.len() as u32).is_ok_and(|f| f.decode_reference(file, &t.entries).is_err())
            };
            if refused {
                self.corrupted += 1;
                return Ok(());
            }
            file[at] ^= 0x10;
        }
        Err("no damaged byte made the stream invalid".into())
    }

    fn asset(&mut self, file: &str, plain: &[u8], codec: u32, slot: u32, damage: bool) -> Res<Asset> {
        let mut bytes = self.encode(plain, codec, slot)?;
        if damage && self.plant {
            self.corrupt(&mut bytes, codec, plain, slot)?;
        }
        std::fs::write(self.dir.join(file), &bytes)?;
        Ok(Asset { name: name(file)?, codec, src_len: bytes.len() as u32, out_len: plain.len() as u32, pad: 0 })
    }
}

fn up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// The linear footprints of every mip (`GetCopyableFootprints`: 256-byte rows, 512-byte placement), filled from the
/// tight planes.
fn footprints(mips: &[Vec<u8>], width: u32, height: u32, bpp: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for (m, plane) in mips.iter().enumerate() {
        let (row, rows) = (mip_dim(width, m as u32) as usize * bpp as usize, mip_dim(height, m as u32) as usize);
        let pitch = up(row as u64, 256) as usize;
        let base = up(out.len() as u64, 512) as usize;
        out.resize(base + pitch * (rows - 1) + row, 0);
        for y in 0..rows {
            out[base + y * pitch..base + y * pitch + row].copy_from_slice(&plane[y * row..(y + 1) * row]);
        }
    }
    out
}

/// What a sample of every texel of a tight plane returns: missing color channels are 0, missing alpha is 1.
fn sampled(plane: &[u8], bpp: u32) -> Vec<u8> {
    plane.chunks_exact(bpp as usize).flat_map(|t| [t[0], t.get(1).copied().unwrap_or(0), t.get(2).copied().unwrap_or(0), t.get(3).copied().unwrap_or(255)]).collect()
}

/// A texture to generate: `(DXGI format, VkFormat, bytes per texel)`, extent and depth of mip 0, and how it streams.
struct Spec {
    scenario: u32,
    format: (u32, u32, u32),
    size: [u32; 3],
    mips: u32,
    kind: u32,
    mode: u32,
    codec: u32,
    slot: u32,
    presample: bool,
}

const R8: (u32, u32, u32) = (61, 9, 1);
const RG8: (u32, u32, u32) = (49, 16, 2);
const RGBA8: (u32, u32, u32) = (28, 37, 4);

fn specs() -> Vec<Spec> {
    let spec = |scenario, format, size, mips, kind, mode, codec, slot, presample| Spec { scenario, format, size, mips, kind, mode, codec, slot, presample };
    // Scenario 4: the entropy hook into images, linear footprints and tiled, both codecs, both tables.
    let mut out = vec![
        spec(4, RGBA8, [128, 128, 1], 1, KIND_TILED, 27, CODEC_ENTROPY, 1, true),
        spec(4, RG8, [256, 192, 1], 3, KIND_TILED, 9, CODEC_ZLIB_ENTROPY, 5, true),
        spec(4, R8, [256, 128, 1], 3, KIND_MULTI, 0, CODEC_ENTROPY, 5, false),
        spec(4, RGBA8, [200, 120, 1], 1, KIND_REGION, 0, CODEC_ZLIB_ENTROPY, 1, true),
    ];
    // Scenario 5: 1 B and 2 B tiled 2D layouts (spec 21 §6 T-a and T-b), stored and zlib.
    for (i, mode) in [0, 9, 10, 27, 24].into_iter().enumerate() {
        for (j, f) in [R8, RG8].into_iter().enumerate() {
            let codec = if (i + j) % 2 == 0 { CODEC_NONE } else { CODEC_ZLIB };
            out.push(spec(5, f, [301, 211, 1], 3, KIND_TILED, mode, codec, 0, true));
        }
    }
    // Scenario 6: tiled 3D (spec 21 §6 T-c), a different pattern in every depth slice.
    out.push(spec(6, RG8, [96, 80, 24], 2, KIND_TILED, 27, CODEC_ZLIB, 0, true));
    out.push(spec(6, R8, [200, 144, 16], 2, KIND_TILED, 24, CODEC_NONE, 0, false));
    out.push(spec(6, RGBA8, [64, 64, 9], 1, KIND_TILED, 27, CODEC_ENTROPY, 1, true));
    out
}

fn texture(w: &mut Writer<'_>, index: usize, s: &Spec) -> Res<Texture> {
    let [width, height, depth] = s.size;
    let (dxgi, vk, bpp) = s.format;
    // Tight planes of every mip, every depth slice with its own seed.
    let mips: Vec<Vec<u8>> = (0..s.mips)
        .map(|m| {
            let plane = (mip_dim(width, m) * mip_dim(height, m) * bpp) as usize;
            (0..mip_dim(depth, m)).flat_map(|z| content(100 + 1024 * index as u32 + 256 * m + z, plane)).collect()
        })
        .collect();
    let pbx = if s.mode == 27 || s.mode == 24 { 0x5A } else { 0 };
    let tile = Tile { mode: s.mode, format: vk, width, height, slices: depth, mips: s.mips, samples: 1, pbx };
    let plain = if s.kind == KIND_TILED {
        let surface = Surface {
            mode: SwizzleMode::from_addr(s.mode)?,
            format: Format::from_vk(vk)?,
            width_px: width,
            height_px: height,
            slices: depth,
            mips: s.mips,
            pbx,
            chip: ChipCfg::NAVI21_0X444,
            dim: if depth > 1 { Dim::D3 } else { Dim::D2 },
            samples: 1,
        };
        let mut tiled = vec![0u8; usize::try_from(surface.layout()?.surf_size)?];
        for (m, linear) in mips.iter().enumerate() {
            let m = m as u32;
            let r = surface.region_span(m, 0)?;
            surface.tile_mip(m, 0, linear, mip_dim(width, m) * bpp, &mut tiled[r.offset as usize..(r.offset + r.size) as usize])?;
        }
        tiled
    } else {
        footprints(&mips, width, height, bpp)
    };
    let asset = w.asset(&format!("t{index:02}.bin"), &plain, s.codec, s.slot, false)?;
    let kind = ["linear", "tiled", "region"][s.kind as usize];
    let shape = if depth > 1 { format!("3D {width}x{height}x{depth}") } else { format!("{width}x{height}") };
    let label = format!("t{index} {kind} mode {} {bpp} B {shape} mips {} codec {:#04x}", s.mode, s.mips, s.codec);
    let tex = Tex { asset, dxgi, width, height, mips: s.mips, kind: s.kind, scenario: s.scenario, presample: u32::from(s.presample), depth, tile };
    let mut expected = Vec::new();
    for (m, linear) in mips.iter().enumerate() {
        let m = m as u32;
        let plane = (mip_dim(width, m) * mip_dim(height, m) * bpp) as usize;
        for k in 0..planes(depth) {
            let z = if depth > 1 { plane_z(mip_dim(depth, m), k) as usize } else { 0 };
            expected.push((tex_sub(m, k), sampled(&linear[z * plane..(z + 1) * plane], bpp)));
        }
    }
    // A 3D expectation that a 2D (first slice only) upload would also satisfy would prove nothing.
    if depth > 1 && (expected[0].1 == expected[1].1 || expected[1].1 == expected[2].1 || expected[0].1 == expected[2].1) {
        return Err("two sampled depth slices hold the same bytes".into());
    }
    let slot = matches!(s.codec, CODEC_ENTROPY | CODEC_ZLIB_ENTROPY).then_some(s.slot);
    Ok(Texture { tex, expected, slot, label })
}

/// Writes every asset into `dir`; `plant` damages one zlib stream and one entropy chunk of scenario 1.
pub fn generate(dir: &Path, plant: bool) -> Res<Assets> {
    std::fs::create_dir_all(dir)?;
    // Two synthetic table sets: one skewed toward small symbols, one nearly flat.
    let tables = [Table::new(1, 11, |s| 4096 / u64::from(s + 4)), Table::new(5, 9, |s| if s < 64 { 3 } else { 1 })];
    let mut w = Writer { dir, tables: &tables, plant, corrupted: 0 };
    let codecs = [CODEC_NONE, CODEC_ZLIB, CODEC_NONE, CODEC_ZLIB, CODEC_ENTROPY, CODEC_ZLIB_ENTROPY, CODEC_NONE];
    let (mut streams, mut stream_plain) = (Vec::new(), Vec::new());
    for (i, codec) in codecs.into_iter().enumerate() {
        let plain = content(i as u32 + 1, STREAM_BYTES + 4 * i);
        let slot = if i == S_BOTH_BUF { 5 } else { 1 };
        streams.push(w.asset(&format!("s{i}.bin"), &plain, codec, slot, i == S_ZLIB_BUF || i == S_ENTROPY_BUF)?);
        stream_plain.push(plain);
    }
    // The overlay file is the guest's own: nothing is generated for it.
    let n = OVERLAY_BYTES as u32;
    streams.push(Asset { name: name("written.bin")?, codec: CODEC_NONE, src_len: n, out_len: n, pad: 0 });
    stream_plain.push((0..OVERLAY_BYTES).map(overlay_byte).collect());
    let order_plain = [content(40, ORDER_BYTES), content(41, ORDER_BYTES), content(42, ORDER_BYTES)];
    let order = [w.asset("o0.bin", &order_plain[0], CODEC_NONE, 0, false)?, w.asset("o1.bin", &order_plain[1], CODEC_NONE, 0, false)?, w.asset("o2.bin", &order_plain[2], CODEC_NONE, 0, false)?];
    let auto_plain = content(50, (AUTO_REQUESTS * AUTO_BYTES) as usize);
    let auto = w.asset("auto.bin", &auto_plain, CODEC_NONE, 0, false)?;
    let sustain_plain = [content(60, SUSTAIN_BYTES as usize), content(61, SUSTAIN_BYTES as usize)];
    let sustain = [w.asset("u0.bin", &sustain_plain[0], CODEC_NONE, 0, false)?, w.asset("u1.bin", &sustain_plain[1], CODEC_ZLIB, 0, false)?];
    let textures = specs().iter().enumerate().map(|(i, s)| texture(&mut w, i, s)).collect::<Res<Vec<_>>>()?;
    let corrupted = w.corrupted;
    let streams: [Asset; STREAMS] = streams.try_into().map_err(|_| "stream count")?;
    Ok(Assets { streams, stream_plain, order, order_plain, auto, auto_plain, sustain, sustain_plain, textures, tables, corrupted })
}
