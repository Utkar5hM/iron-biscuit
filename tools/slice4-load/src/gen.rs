//! Deterministic synthetic linear payloads for the six Spec 12 §2 formats.
//!
//! Every element is a pure function of `(seed, mip, slice, x, y)` (BCn: block coordinates), so any (mip, slice) region is
//! reproducible byte for byte on any machine. BCn blocks are *well formed and exact on every vendor*: they only select
//! endpoint indices, so decoding involves no interpolation rounding and no reserved/undefined bit patterns. `D32_SFLOAT`
//! texels are normal, finite floats in `[0, 1]`.
//!
//! Provenance: [A] BCn block layouts (Vulkan data-format chapter / public BC format docs); the hash is ours.

/// The six formats of the Spec 12 §2 matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Rgba8,
    D32,
    Bc1,
    Bc3,
    Bc5,
    Bc7,
}

/// All formats, in shader `fmt_kind` order.
pub const ALL: [Format; 6] = [Format::Rgba8, Format::D32, Format::Bc1, Format::Bc3, Format::Bc5, Format::Bc7];

impl Format {
    /// Numeric `VkFormat` value.
    pub fn vk(self) -> u32 {
        match self {
            Format::Rgba8 => 37,
            Format::D32 => 126,
            Format::Bc1 => 133,
            Format::Bc3 => 137,
            Format::Bc5 => 141,
            Format::Bc7 => 145,
        }
    }
    /// `fmt_kind` consumed by `instgen.comp` / `quad.frag`.
    pub fn kind(self) -> u32 {
        match self {
            Format::Rgba8 => 0,
            Format::D32 => 1,
            Format::Bc1 => 2,
            Format::Bc3 => 3,
            Format::Bc5 => 4,
            Format::Bc7 => 5,
        }
    }
    /// Bytes per element (pixel, or 4×4 block for BCn).
    pub fn bpe(self) -> usize {
        match self {
            Format::Rgba8 | Format::D32 => 4,
            Format::Bc1 => 8,
            Format::Bc3 | Format::Bc5 | Format::Bc7 => 16,
        }
    }
    /// Element extent in pixels per axis (1 or 4).
    pub fn block(self) -> u32 {
        match self {
            Format::Rgba8 | Format::D32 => 1,
            _ => 4,
        }
    }
    /// The `biscuit_stream::tile` format.
    pub fn tile(self) -> biscuit_stream::tile::Format {
        use biscuit_stream::tile::Format as T;
        match self {
            Format::Rgba8 => T::R8G8B8A8Unorm,
            Format::D32 => T::D32Sfloat,
            Format::Bc1 => T::Bc1RgbaUnorm,
            Format::Bc3 => T::Bc3Unorm,
            Format::Bc5 => T::Bc5Unorm,
            Format::Bc7 => T::Bc7Unorm,
        }
    }
}

/// Extent of `mip` for a base dimension (Vulkan: `max(1, base >> mip)`).
pub fn mip_extent(base: u32, mip: u32) -> u32 {
    (base >> mip.min(31)).max(1)
}

/// Number of levels of a full chain.
pub fn mip_count(w: u32, h: u32) -> u32 {
    32 - w.max(h).max(1).leading_zeros()
}

/// Element dimensions of a `w_px × h_px` region (the Vulkan copy extent for BCn).
pub fn elem_dims(fmt: Format, w_px: u32, h_px: u32) -> (u32, u32) {
    (w_px.div_ceil(fmt.block()), h_px.div_ceil(fmt.block()))
}

/// Byte length of the tightly packed linear region.
pub fn payload_len(fmt: Format, w_px: u32, h_px: u32) -> usize {
    let (w, h) = elem_dims(fmt, w_px, h_px);
    w as usize * h as usize * fmt.bpe()
}

fn mix64(z: u64) -> u64 {
    let z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn element_hash(seed: u64, mip: u32, slice: u32, x: u32, y: u32) -> u64 {
    let h = mix64(seed);
    let h = mix64(h ^ (u64::from(mip) << 32 | u64::from(slice)));
    mix64(h ^ (u64::from(x) << 32 | u64::from(y)))
}

/// Normal finite float bits in `[0, 1]`: exponent 0x70..=0x7E (>= 2^-15, < 1.0), random 23-bit mantissa; ~1/32 exact 0.0 / 1.0.
fn d32_bits(h: u64) -> u32 {
    match h & 63 {
        0 => 0.0f32.to_bits(),
        1 => 1.0f32.to_bits(),
        _ => (0x70 + ((h >> 8) % 15) as u32) << 23 | ((h >> 16) as u32 & 0x7F_FFFF),
    }
}

/// BC4-style 8-byte block (BC3 alpha, BC5 channel): `a0 > a1`, every index is 0 or 1, i.e. exactly `a0` or `a1`.
fn bc4_block(h: u64) -> [u8; 8] {
    let mut a0 = h as u8;
    let mut a1 = (h >> 8) as u8;
    if a0 == a1 {
        if a0 == 0 {
            a0 = 1;
        } else {
            a1 = a0 - 1;
        }
    }
    if a0 < a1 {
        std::mem::swap(&mut a0, &mut a1);
    }
    let sel = mix64(h ^ 0xB4);
    let idx: u64 = (0..16).fold(0, |acc, k| acc | (((sel >> k) & 1) << (3 * k)));
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    out[2..].copy_from_slice(&idx.to_le_bytes()[..6]);
    out
}

/// BC1 colour block: `c0 > c1` as 16-bit RGB565 words (BC1's four-colour opaque mode), every index is 0 or 1, i.e.
/// exactly endpoint `c0` or `c1`: no interpolated colour is ever selected, so the decode is the endpoint's 5/6-bit
/// channels expanded to 8 bits (`(c << 3) | (c >> 2)`, `(c << 2) | (c >> 4)`, equal to `round(c * 255 / (2^n - 1))`)
/// on every vendor. The same block is BC3's colour half, which always decodes in four-colour mode (the order only
/// matters for BC1); keeping `c0 > c1` there too keeps one generator and one checker for both. `quad.frag` reads it
/// with `texelFetch` only, so no filter ever blends two texels.
fn bc1_block(h: u64) -> [u8; 8] {
    let mut c0 = (h >> 16) as u16;
    let mut c1 = (h >> 32) as u16;
    if c0 == c1 {
        if c0 == 0 {
            c0 = 1;
        } else {
            c1 = c0 - 1;
        }
    }
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let sel = mix64(h ^ 0xC1);
    let idx: u32 = (0..16).fold(0, |acc, k| acc | ((((sel >> k) & 1) as u32) << (2 * k)));
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&idx.to_le_bytes());
    out
}

/// BC7 mode 6 (one subset, 7-bit RGBA endpoints + 1 P-bit each, 4-bit indices). Layout (LSB first): mode `0b1000000` in bits
/// 0..7, endpoints R0 R1 G0 G1 B0 B1 A0 A1 (7 bits each) from bit 7, P0 at 63, P1 at 64, then 63 index bits (pixel 0 has 3 bits:
/// its anchor MSB is implied 0). Indices are only 0 (weight 0 -> endpoint 0) or 15 (weight 64 -> endpoint 1): exact, no reserved bits.
fn bc7_block(h: u64) -> [u8; 16] {
    let ep = mix64(h ^ 0x77);
    let mut v: u128 = 1 << 6;
    for k in 0..8 {
        v |= u128::from((ep >> (7 * k)) & 0x7F) << (7 + 7 * k);
    }
    let misc = mix64(h ^ 0x7B);
    v |= u128::from(misc & 1) << 63 | u128::from((misc >> 1) & 1) << 64;
    let sel = mix64(h ^ 0x15);
    for k in 1..16u32 {
        if (sel >> k) & 1 == 1 {
            v |= 15u128 << (68 + 4 * (k - 1));
        }
    }
    v.to_le_bytes()
}

/// The element at `(x, y)` (BCn: block coordinates) as `bpe` bytes in a 16-byte buffer.
fn element(seed: u64, fmt: Format, mip: u32, slice: u32, x: u32, y: u32) -> [u8; 16] {
    let h = element_hash(seed, mip, slice, x, y);
    let mut out = [0u8; 16];
    match fmt {
        Format::Rgba8 => out[..4].copy_from_slice(&(h as u32).to_le_bytes()),
        Format::D32 => out[..4].copy_from_slice(&d32_bits(h).to_le_bytes()),
        Format::Bc1 => out[..8].copy_from_slice(&bc1_block(h)),
        Format::Bc3 => {
            out[..8].copy_from_slice(&bc4_block(h));
            out[8..].copy_from_slice(&bc1_block(mix64(h ^ 0x3)));
        }
        Format::Bc5 => {
            out[..8].copy_from_slice(&bc4_block(h));
            out[8..].copy_from_slice(&bc4_block(mix64(h ^ 0x5)));
        }
        Format::Bc7 => out = bc7_block(h),
    }
    out
}

/// Tightly packed linear payload of one (mip, slice) region of a `w_px × h_px` mip: rows of `ceil(w_px / block)` elements,
/// `ceil(h_px / block)` rows. This is the byte-exact expectation of detile T1 and of the reference upload path.
pub fn linear_payload(seed: u64, fmt: Format, mip: u32, slice: u32, w_px: u32, h_px: u32) -> Vec<u8> {
    let (w, h) = elem_dims(fmt, w_px, h_px);
    let bpe = fmt.bpe();
    let mut out = Vec::with_capacity(payload_len(fmt, w_px, h_px));
    for y in 0..h {
        for x in 0..w {
            out.extend_from_slice(&element(seed, fmt, mip, slice, x, y)[..bpe]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEEDS: [u64; 3] = [0, 1, 0xDEAD_BEEF_CAFE];

    #[test]
    fn all_formats_deterministic_and_sized() {
        for fmt in ALL {
            for (w, h) in [(1, 1), (3, 5), (4, 4), (17, 63), (65, 1), (130, 129)] {
                let a = linear_payload(7, fmt, 2, 3, w, h);
                assert_eq!(a.len(), payload_len(fmt, w, h), "{fmt:?} {w}x{h}");
                assert_eq!(a, linear_payload(7, fmt, 2, 3, w, h), "{fmt:?} not deterministic");
                if w * h > 1 {
                    assert_ne!(a, linear_payload(8, fmt, 2, 3, w, h), "{fmt:?} seed ignored");
                    assert_ne!(a, linear_payload(7, fmt, 3, 3, w, h), "{fmt:?} mip ignored");
                    assert_ne!(a, linear_payload(7, fmt, 2, 4, w, h), "{fmt:?} slice ignored");
                }
            }
        }
    }

    #[test]
    fn npot_dims_and_chain() {
        assert_eq!(mip_count(1, 1), 1);
        assert_eq!(mip_count(4096, 4096), 13);
        assert_eq!(mip_count(1000, 17), 10);
        assert_eq!(mip_extent(1000, 9), 1);
        assert_eq!(mip_extent(1000, 3), 125);
        assert_eq!(payload_len(Format::Bc7, 5, 3), 2 * 16);
        assert_eq!(payload_len(Format::Bc1, 1, 1), 8);
        assert_eq!(payload_len(Format::Rgba8, 7, 3), 84);
    }

    #[test]
    fn bc1_blocks_are_four_colour_endpoint_selects() {
        for seed in SEEDS {
            for b in linear_payload(seed, Format::Bc1, 0, 0, 64, 64).chunks(8) {
                assert_colour_endpoint_select(b);
            }
        }
    }

    /// A BC1-layout colour block selecting only its endpoints, `c0 > c1`.
    fn assert_colour_endpoint_select(b: &[u8]) {
        let (c0, c1) = (u16::from_le_bytes([b[0], b[1]]), u16::from_le_bytes([b[2], b[3]]));
        assert!(c0 > c1, "c0 {c0:#06x} c1 {c1:#06x}");
        let idx = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        assert!((0..16).all(|k| (idx >> (2 * k)) & 3 <= 1));
    }

    /// A BC4-layout channel block selecting only its endpoints, `a0 > a1` (eight-value mode).
    fn assert_channel_endpoint_select(b: &[u8]) {
        assert!(b[0] > b[1]);
        let idx = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
        assert!((0..16).all(|k| (idx >> (3 * k)) & 7 <= 1));
    }

    #[test]
    fn bc3_bc5_blocks_are_endpoint_selects() {
        for seed in SEEDS {
            for b in linear_payload(seed, Format::Bc3, 1, 1, 64, 64).chunks(16) {
                assert_channel_endpoint_select(&b[0..8]);
                assert_colour_endpoint_select(&b[8..16]);
            }
            for b in linear_payload(seed, Format::Bc5, 1, 1, 64, 64).chunks(16) {
                assert_channel_endpoint_select(&b[0..8]);
                assert_channel_endpoint_select(&b[8..16]);
            }
        }
    }

    #[test]
    fn bc7_is_wellformed_mode6() {
        for seed in SEEDS {
            for b in linear_payload(seed, Format::Bc7, 0, 0, 64, 64).chunks(16) {
                let mut raw = [0u8; 16];
                raw.copy_from_slice(b);
                let v = u128::from_le_bytes(raw);
                assert_eq!(v & 0x7F, 0x40, "mode bits must be mode 6 (six zeros, then a one)");
                assert_eq!((v >> 65) & 7, 0, "anchor index MSB must be 0");
                assert!((1..16u32).all(|k| matches!((v >> (68 + 4 * (k - 1))) & 15, 0 | 15)));
            }
        }
    }

    #[test]
    fn d32_is_finite_normal_unit_range() {
        let bytes = linear_payload(3, Format::D32, 0, 0, 257, 33);
        let mut distinct = std::collections::HashSet::new();
        for c in bytes.chunks(4) {
            let f = f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            assert!(f.is_finite() && (0.0..=1.0).contains(&f), "{f}");
            assert!(f == 0.0 || f.is_normal(), "denormal {f}");
            distinct.insert(f.to_bits());
        }
        assert!(distinct.len() > 1000);
    }
}
