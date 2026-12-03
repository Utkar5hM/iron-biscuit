//! Deterministic multi-frame streaming workload (Spec 12 §9 P0).
//!
//! Per frame: ≤ 4 new texture requests, ≤ 64 live textures, lifetimes 8–64 frames, dims ≤ 2048 px (NPOT included), 1–6 slices,
//! full mip chains (a quarter of the requests are single-level), formats round-robin over all 6 and swizzle modes over all 4
//! (every of the 24 pairs appears within the first 24 requests; `R_X` draws `pbx` from {0, 0x5A, 0xFF}). Each request
//! streams coarse → fine, one upload per frame: first the whole GFX10 mip tail (every level from `first_mip_in_tail`,
//! all in the slice's one 64 KiB tail block, so one staging span per slice), then one non-tail level per frame.

use crate::payload::{self, Format};
use biscuit_stream::tile::{ChipCfg, Dim, Surface, SwizzleMode, TileError};
use std::ops::Range;

/// GFX10.3 64 KiB swizzle modes of the Spec 12 §2 matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Swizzle {
    Linear,
    S64k,
    D64k,
    RX64k,
}

/// All swizzle modes.
pub const SWIZZLES: [Swizzle; 4] = [Swizzle::Linear, Swizzle::S64k, Swizzle::D64k, Swizzle::RX64k];

impl Swizzle {
    /// The `biscuit_stream::tile` mode.
    pub fn tile(self) -> SwizzleMode {
        match self {
            Swizzle::Linear => SwizzleMode::Linear,
            Swizzle::S64k => SwizzleMode::Sw64KbS,
            Swizzle::D64k => SwizzleMode::Sw64KbD,
            Swizzle::RX64k => SwizzleMode::Sw64KbRX,
        }
    }
}

/// Pipe/bank XOR values drawn for `R_X` requests.
pub const PBX: [u32; 3] = [0, 0x5A, 0xFF];

/// Maximum new requests per frame.
pub const MAX_NEW_PER_FRAME: usize = 4;
/// Maximum live textures.
pub const MAX_LIVE: usize = 64;
/// Lifetime bounds in frames.
pub const LIFETIME: std::ops::RangeInclusive<u32> = 8..=64;
/// Maximum dimension in pixels.
pub const MAX_DIM: u32 = 2048;
/// Fixed schedule seed (the workload is identical on every GPU and every run).
pub const SEED: u64 = 0x5EED_0004;

/// One texture request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    /// Dense creation index.
    pub id: u32,
    /// Frame in which the request appears and its coarsest mip is staged.
    pub start: u32,
    /// Texture format.
    pub fmt: Format,
    /// Guest tiling.
    pub swizzle: Swizzle,
    /// Base width in pixels.
    pub width: u32,
    /// Base height in pixels.
    pub height: u32,
    /// Array slices (1..=6).
    pub slices: u32,
    /// Mip levels (full chain, or 1).
    pub mips: u32,
    /// Frames the texture lives (evicted at `start + lifetime`).
    pub lifetime: u32,
    /// Payload seed for `payload::linear_payload`.
    pub seed: u64,
    /// Pipe/bank XOR (`R_X` only, else 0).
    pub pbx: u32,
    /// GFX10 `first_mip_in_tail` of the guest layout (`mips` when there is no tail).
    pub tail_first: u32,
}

impl Request {
    /// First frame in which the texture is no longer live.
    pub fn end(&self) -> u32 {
        self.start + self.lifetime
    }
    /// The guest surface (Navi21 chip config).
    pub fn surface(&self) -> Surface {
        Surface {
            mode: self.swizzle.tile(),
            format: self.fmt.tile(),
            width_px: self.width,
            height_px: self.height,
            slices: self.slices,
            mips: self.mips,
            pbx: self.pbx,
            chip: ChipCfg::NAVI21_0X444,
            dim: Dim::D2,
            samples: 1,
        }
    }
    /// Upload events, coarse → fine: the tail levels as one range (one tail-block span per slice), then each
    /// non-tail level alone.
    pub fn uploads(&self) -> Vec<Range<u32>> {
        let mut out = Vec::with_capacity(self.tail_first as usize + 1);
        if self.tail_first < self.mips {
            out.push(self.tail_first..self.mips);
        }
        out.extend((0..self.tail_first.min(self.mips)).rev().map(|m| m..m + 1));
        out
    }
    /// Mips uploaded in `frame` (one upload event per frame, coarsest first), if any.
    pub fn stream_mips(&self, frame: u32) -> Option<Range<u32>> {
        let age = frame.checked_sub(self.start)?;
        if frame >= self.end() {
            return None;
        }
        self.uploads().into_iter().nth(age as usize)
    }
    /// Pixel extent of `mip`.
    pub fn mip_dims(&self, mip: u32) -> (u32, u32) {
        (payload::mip_extent(self.width, mip), payload::mip_extent(self.height, mip))
    }
    /// Linear payload of one (mip, slice) region.
    pub fn payload(&self, mip: u32, slice: u32) -> Vec<u8> {
        let (w, h) = self.mip_dims(mip);
        payload::linear_payload(self.seed, self.fmt, mip, slice, w, h)
    }
}

/// Events of one frame.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    /// Requests created this frame.
    pub new: Vec<u32>,
    /// Requests evicted at the start of this frame.
    pub evict: Vec<u32>,
    /// `(request id, mips)` uploads of this frame, in id order (a range only for a batched mip tail).
    pub stream: Vec<(u32, Range<u32>)>,
    /// Live textures after this frame's evictions and creations.
    pub live: usize,
}

/// A whole run.
#[derive(Debug)]
pub struct Schedule {
    /// Every request, indexed by `Request::id`.
    pub requests: Vec<Request>,
    /// One entry per frame.
    pub frames: Vec<Frame>,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 11) as usize % n.max(1)
    }
}

const NICE_DIMS: [u32; 21] = [1, 2, 3, 4, 5, 7, 16, 17, 63, 64, 65, 127, 128, 129, 250, 256, 1000, 1023, 1024, 2047, 2048];

fn pick_dim(rng: &mut Rng, bound: u32) -> u32 {
    if rng.below(2) == 0 {
        1 + rng.below(bound as usize) as u32
    } else {
        NICE_DIMS[rng.below(NICE_DIMS.partition_point(|&d| d <= bound))]
    }
}

fn new_request(rng: &mut Rng, id: u32, start: u32) -> Result<Request, TileError> {
    let bound = [64, 256, 1024, MAX_DIM][rng.below(4)];
    let (width, height) = (pick_dim(rng, bound), pick_dim(rng, bound));
    let slices = if width * height > 512 * 512 || rng.below(2) == 0 { 1 } else { 1 + rng.below(6) as u32 };
    let mips = if rng.below(4) == 0 { 1 } else { payload::mip_count(width, height) };
    // Coarse → fine streaming takes `mips` frames; keep the texture live long enough to be sampled at full detail.
    let lifetime = (LIFETIME.start() + rng.below(57) as u32).max(mips + 2);
    let swizzle = SWIZZLES[(id as usize / payload::ALL.len()) % SWIZZLES.len()];
    let seed = rng.next();
    let pbx = if swizzle == Swizzle::RX64k { PBX[rng.below(PBX.len())] } else { 0 };
    let fmt = payload::ALL[id as usize % payload::ALL.len()];
    let mut r = Request { id, start, fmt, swizzle, width, height, slices, mips, lifetime, seed, pbx, tail_first: mips };
    r.tail_first = r.surface().layout()?.first_mip_in_tail;
    Ok(r)
}

impl Schedule {
    /// Generates `frames` frames of the workload for `seed`. Fails only if a generated surface is outside the tile
    /// contract (a generator bug).
    pub fn generate(seed: u64, frames: u32) -> Result<Schedule, TileError> {
        let mut rng = Rng(seed);
        let mut requests: Vec<Request> = Vec::new();
        let mut live: Vec<u32> = Vec::new();
        let mut out = Vec::with_capacity(frames as usize);
        for f in 0..frames {
            let mut frame = Frame::default();
            live.retain(|&id| {
                let dead = requests[id as usize].end() <= f;
                if dead {
                    frame.evict.push(id);
                }
                !dead
            });
            let n = rng.below(MAX_NEW_PER_FRAME + 1).min(MAX_LIVE - live.len());
            for _ in 0..n {
                let id = requests.len() as u32;
                requests.push(new_request(&mut rng, id, f)?);
                live.push(id);
                frame.new.push(id);
            }
            frame.stream = live.iter().filter_map(|&id| requests[id as usize].stream_mips(f).map(|m| (id, m))).collect();
            frame.live = live.len();
            out.push(frame);
        }
        Ok(Schedule { requests, frames: out })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn sched() -> Schedule {
        Schedule::generate(SEED, 600).unwrap_or_else(|e| unreachable!("{e}"))
    }

    #[test]
    fn deterministic() {
        let (a, b) = (sched(), sched());
        assert_eq!(a.requests, b.requests);
        assert!(Schedule::generate(SEED + 1, 600).is_ok_and(|c| c.requests != a.requests));
    }

    #[test]
    fn respects_per_frame_and_live_limits() {
        let s = sched();
        let mut live = HashSet::new();
        let mut peak = 0;
        for (f, fr) in s.frames.iter().enumerate() {
            assert!(fr.new.len() <= MAX_NEW_PER_FRAME, "frame {f}");
            for id in &fr.evict {
                assert!(live.remove(id), "evicting a texture that is not live");
            }
            live.extend(fr.new.iter().copied());
            assert_eq!(live.len(), fr.live);
            assert!(live.len() <= MAX_LIVE, "frame {f}: {} live", live.len());
            peak = peak.max(live.len());
        }
        assert!(peak >= 32, "workload never stresses the live set (peak {peak})");
    }

    #[test]
    fn lifetimes_dims_and_coverage() {
        let s = sched();
        let mut pairs = HashSet::new();
        for r in &s.requests {
            assert!(LIFETIME.contains(&r.lifetime), "lifetime {}", r.lifetime);
            assert!((1..=MAX_DIM).contains(&r.width) && (1..=MAX_DIM).contains(&r.height));
            assert!((1..=6).contains(&r.slices));
            assert!(r.mips == 1 || r.mips == payload::mip_count(r.width, r.height));
            assert!(r.mips <= r.lifetime, "finest mip must be streamed while live");
            pairs.insert((r.fmt, r.swizzle));
        }
        assert_eq!(pairs.len(), payload::ALL.len() * SWIZZLES.len());
        assert!(s.requests.iter().any(|r| r.slices > 1) && s.requests.iter().any(|r| r.width % 2 == 1));
        // Every evicted request lived exactly `lifetime` frames.
        for (f, fr) in s.frames.iter().enumerate() {
            for &id in &fr.evict {
                assert_eq!(s.requests[id as usize].end() as usize, f);
            }
        }
    }

    #[test]
    fn streams_coarse_to_fine_once_each_tail_batched() {
        let s = sched();
        let mut batched = 0;
        for r in &s.requests {
            let ups: Vec<Range<u32>> = (r.start..r.end()).filter_map(|f| r.stream_mips(f)).collect();
            if r.end() as usize > s.frames.len() {
                continue;
            }
            // Every mip exactly once, coarse to fine.
            let mips: Vec<u32> = ups.iter().flat_map(|u| u.clone().rev()).collect();
            assert_eq!(mips, (0..r.mips).rev().collect::<Vec<_>>(), "request {}", r.id);
            // Only the first upload may cover several levels, and then it is exactly the GFX10 tail.
            for (k, u) in ups.iter().enumerate() {
                if u.len() > 1 {
                    assert_eq!((k, u.clone()), (0, r.tail_first..r.mips), "request {}", r.id);
                    batched += 1;
                }
            }
        }
        assert!(batched > 0, "no request has a multi-level tail");
        let staged: usize = s.frames.iter().map(|f| f.stream.len()).sum();
        assert!(staged > 0);
        for fr in &s.frames {
            assert!(fr.stream.windows(2).all(|w| w[0].0 < w[1].0));
        }
    }
}
