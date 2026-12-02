//! Streamed textures of the render loop (spec 12 §8): per schedule request, image A (sparse-resident when the
//! device allows, tiles from the `PagePool` bound on the image bind timeline; plain otherwise) fed by GPU detile, and
//! the reference image B (plain) fed by CPU `tile::detile_mip` output. Both share `resident_min`: an upload is taken
//! for both paths or deferred for both (ring full, W budget, pool empty), never waited for (I9).

use crate::ctx::Ctx;
use crate::schedule::Request;
use crate::{Res, parity};
use ash::vk;
use biscuit_frame::slots::DescSlot;
use biscuit_gpu::{ImageTile, ResidentImage, TailPage, TextureDesc};
use biscuit_mem::page::Slot;
use biscuit_mem::timeline::RetireAt;
use biscuit_stream::stream::RequestId;
use std::ops::Range;
use std::time::Instant;

/// W output / B staging alignment.
pub const ALIGN: u64 = 256;

/// Sparse tiles and tail pages to bind, and the pool slots they take.
pub type TileAlloc = (Vec<ImageTile>, Vec<TailPage>, Vec<Slot>);

/// One streamed texture.
pub struct Tex {
    pub a: ResidentImage,
    pub b: ResidentImage,
    /// Heap slots of A and B (descriptor-heap devices).
    pub slots: Option<(DescSlot, DescSlot)>,
    /// Pool pages bound to A's tiles and Vulkan mip tail.
    pub tiles: Vec<Slot>,
    pub tail_bound: bool,
    /// Lowest resident mip (`mips` = nothing resident yet).
    pub resident_min: u32,
    /// Index of the next upload in `Request::uploads`.
    pub next: usize,
    /// Streamer requests (one per uploaded (upload, slice) span), `Resident` once copied.
    pub streams: Vec<RequestId>,
    /// Evicted streams whose image slot the Streamer has not handed back yet.
    pub pending: usize,
    /// Every submission that touched A or B (init, binds' users, copies, sampling).
    pub last_use: RetireAt,
    pub evicting: bool,
    /// Frame and time the first upload was decoded (stream-to-sample latency).
    pub decoded: Option<(u32, Instant)>,
    pub sampled: bool,
}

fn desc(r: &Request) -> TextureDesc {
    TextureDesc { format: vk::Format::from_raw(r.fmt.vk() as i32), width: r.width, height: r.height, mips: r.mips, layers: r.slices, array_view: true }
}

impl Tex {
    /// Creates A (sparse when `sparse` and possible) and B (plain); the caller records their init transitions.
    pub fn new(ctx: &Ctx<'_>, r: &Request, sparse: bool) -> Res<Self> {
        let a = ResidentImage::new(ctx.dev, desc(r), sparse)?;
        let b = match ResidentImage::new(ctx.dev, desc(r), false) {
            Ok(b) => b,
            Err(e) => {
                // SAFETY: never used by the GPU.
                unsafe { a.destroy(ctx.dev) };
                return Err(e.into());
            }
        };
        Ok(Self {
            a,
            b,
            slots: None,
            tiles: Vec::new(),
            tail_bound: false,
            resident_min: r.mips,
            next: 0,
            streams: Vec::new(),
            pending: 0,
            last_use: RetireAt::NOW,
            evicting: false,
            decoded: None,
            sampled: false,
        })
    }

    /// Something is resident (the texture may enter the live table).
    pub fn sampleable(&self) -> bool {
        !self.evicting && self.resident_min < self.a.desc.mips
    }

    /// Allocates and describes the sparse tiles (and the Vulkan mip tail, once) that mips `m` of A need. `None` when
    /// the pool cannot supply them now (already-taken pages are given back).
    pub fn alloc_tiles(&self, ctx: &mut Ctx<'_>, m: &Range<u32>) -> Res<Option<TileAlloc>> {
        let Some(sp) = self.a.sparse().copied() else { return Ok(Some((Vec::new(), Vec::new(), Vec::new()))) };
        let (mut tiles, mut tail, mut taken) = (Vec::new(), Vec::new(), Vec::new());
        let mut need_tail = false;
        for mip in m.clone() {
            match self.a.tiles(mip) {
                Some((cols, rows)) => {
                    for layer in 0..self.a.desc.layers {
                        for y in 0..rows {
                            for x in 0..cols {
                                tiles.push(ImageTile { mip, layer, x, y, slot: None });
                            }
                        }
                    }
                }
                None => need_tail |= mip >= sp.tail_first_lod,
            }
        }
        if need_tail && !self.tail_bound {
            for layer in 0..self.a.tails() {
                for page in 0..self.a.tail_pages() {
                    tail.push(TailPage { layer, page, slot: None });
                }
            }
        }
        let slots = tiles.iter_mut().map(|t| &mut t.slot).chain(tail.iter_mut().map(|p| &mut p.slot));
        for s in slots {
            match ctx.alloc_tile()? {
                Some(slot) => {
                    *s = Some(slot);
                    taken.push(slot);
                }
                None => {
                    for t in taken {
                        ctx.pool.cancel(t)?;
                    }
                    return Ok(None);
                }
            }
        }
        Ok(Some((tiles, tail, taken)))
    }

    /// Destroys both images and releases A's pages (the caller checked `last_use` retired).
    pub fn destroy(self, ctx: &mut Ctx<'_>) -> Res<()> {
        for s in &self.tiles {
            ctx.pool.release(*s, self.last_use)?;
        }
        // SAFETY: every submission and bind using the images retired (caller); pages are released above.
        unsafe {
            self.a.destroy(ctx.dev);
            self.b.destroy(ctx.dev);
        }
        Ok(())
    }
}

/// One (mip, slice) of an upload.
pub struct Region {
    pub mip: u32,
    pub slice: u32,
    pub ext: (u32, u32),
    pub pitch: u32,
    /// Window byte offset of the A detile output.
    pub w_off: u64,
    /// B staging offset of the CPU-detiled rows.
    pub b_off: u64,
    /// CPU `detile_mip` output (B's texels, the W-check expectation).
    pub cpu: Vec<u8>,
    /// Detile push words (corrupted for `--plant-bad-swizzle` when visible).
    pub words: [u32; 32],
    pub planted: bool,
}

/// W bytes of mips `m` of `r` (every slice, 256-aligned outputs).
pub fn w_bytes(r: &Request, m: &Range<u32>) -> u64 {
    let s = r.surface();
    m.clone().map(|mip| region_bytes(&s, r.fmt.bpe(), mip)).sum::<u64>() * u64::from(r.slices)
}

/// 256-aligned packed bytes of one (mip, slice) region.
pub fn region_bytes(s: &biscuit_stream::tile::Surface, bpe: usize, mip: u32) -> u64 {
    let (ex, ey) = s.copy_extent(mip);
    (u64::from(ex) * u64::from(ey) * bpe as u64).next_multiple_of(ALIGN)
}

/// Builds the regions of one slice of an upload: tiles the generated payloads of mips `m` into `tiled` (the slice's
/// staging region), CPU-detiles them for B, and computes the push words. `w_base` / `b_base` advance per region.
#[allow(clippy::too_many_arguments)]
pub fn build_slice(r: &Request, m: &Range<u32>, slice: u32, tiled: &mut [u8], src_bda: u64, w_addr: impl Fn(u64) -> u64, w_base: &mut u64, b_base: &mut u64, plant: bool) -> Res<Vec<Region>> {
    let s = r.surface();
    let bpe = r.fmt.bpe();
    let mut out = Vec::new();
    let mut payloads = Vec::new();
    for mip in m.clone() {
        let lin = r.payload(mip, slice);
        let ext = s.copy_extent(mip);
        let pitch = ext.0 * bpe as u32;
        s.tile_mip(mip, slice, &lin, pitch, tiled)?;
        let size = region_bytes(&s, bpe, mip);
        out.push(Region { mip, slice, ext, pitch, w_off: *w_base, b_off: *b_base, cpu: Vec::new(), words: [0; 32], planted: false });
        payloads.push(lin);
        *w_base += size;
        *b_base += size;
    }
    for (reg, lin) in out.iter_mut().zip(payloads) {
        let mut cpu = vec![0u8; reg.pitch as usize * reg.ext.1 as usize];
        s.detile_mip(reg.mip, slice, tiled, &mut cpu, reg.pitch)?;
        if cpu != lin {
            return Err(format!("request {} mip {} slice {slice}: CPU detile differs from the payload", r.id, reg.mip).into());
        }
        let mut words = s.push_words(reg.mip, slice, src_bda, w_addr(reg.w_off), reg.pitch)?;
        if plant && s.mode != biscuit_stream::tile::SwizzleMode::Linear {
            let mut bad = words;
            s.corrupt_push_words_for_plant(&mut bad);
            if parity::emulate(&bad, tiled).is_none_or(|o| o != cpu) {
                words = bad;
                reg.planted = true;
            }
        }
        reg.cpu = cpu;
        reg.words = words;
    }
    Ok(out)
}
