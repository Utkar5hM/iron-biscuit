//! The GPU lanes (spec 21 L2 to L4, H3, H4): one staging ring `CONCURRENT` over the lane families, a host-visible
//! status ring for entropy chunk words, and one command pool per lane, all used by the dispatcher thread alone.
//!
//! Per request the dispatcher reserves one staging span holding, at 256-byte aligned offsets: the input (stored or
//! inflated bytes, or the GPU form of an `IBE0` frame), the entropy output when the destination is an image, and the
//! detiled rows of a tiled request. The CPU only writes the input, sequentially, then flushes it; GPU stages read and
//! write the rest by device address. Order inside a request: entropy, then detile, then the image copy (H4); a buffer
//! destination with no tiling is decoded or copied straight into its range. Lane T (COPY pick) takes buffer copies
//! and whole-subresource image copies its `minImageTransferGranularity` allows; lane C (COMPUTE pick) takes the rest.
//! Depth copies need a graphics-capable family [A] and are `Unsupported` on lanes without one.
//!
//! Barriers: one global barrier before each request (everything earlier on the lane, including a previous request's
//! writes, before anything of this one), one between its steps, and one at the end of each lane batch making all
//! writes available to later work and the status words to the host [A] Vulkan 1.4 synchronization2. Ownership
//! transfers of the destination are the sink's (it submits the acquire halves first); same-family lanes need none.
//! Each batch is one command buffer and one [`StreamSink::submit`]; both rings close with the merged lane points, so a
//! span or a status word is reused only after every lane that could read it retired (R1). A full ring defers the
//! request (backpressure, counted) and never waits.

use crate::StorageError;
use crate::abi::{BiscuitTile, Dst, Req};
use biscuit_gpu::entropy::{EntropyPush, Frame, STATUS_OK};
use biscuit_gpu::{DetileMode, DetilePipeline, Device, EntropyHook, Lane, Place, SinkError, SinkWrite, StagingBuffer, StreamSink};
use biscuit_mem::ring::{Ring, RingError};
use biscuit_mem::timeline::{Completed, Point, RetireAt};
use biscuit_stream::stream::{StagingRing, StreamError};
use biscuit_stream::tile::{ChipCfg, Dim, Format, Surface, SwizzleMode, ext_table};
use ash::vk;
use std::collections::VecDeque;
use std::sync::Arc;

/// Status ring bytes (4 per chunk; a frame has at most 4096 chunks, a quarter of the ring).
const STATUS_BYTES: u64 = 64 * 1024;
/// Span sub-allocation alignment.
const ALIGN: u64 = 256;
/// `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` / `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT` [A]: the linear source layout of
/// texture destinations is `GetCopyableFootprints`.
const PITCH: u64 = 256;
const PLACEMENT: u64 = 512;

/// Why staging a request did not happen now.
pub enum StageErr {
    /// A ring is full: retry after a poll (backpressure).
    Full,
    /// The request fails.
    Fail(StorageError),
}

impl From<StorageError> for StageErr {
    fn from(e: StorageError) -> Self {
        Self::Fail(e)
    }
}

/// A request recorded into a lane batch.
pub struct Staged {
    /// Lane index (0 transfer, 1 compute).
    pub lane: usize,
    /// Status words (`offset` in the status ring, chunk count) of an entropy decode.
    pub status: Option<(u64, u32)>,
}

struct LaneCtx {
    lane: Lane,
    family: u32,
    flags: vk::QueueFlags,
    granularity: vk::Extent3D,
    pool: vk::CommandPool,
    free: Vec<vk::CommandBuffer>,
    busy: VecDeque<(RetireAt, vk::CommandBuffer)>,
    cb: Option<vk::CommandBuffer>,
    writes: Vec<SinkWrite>,
}

/// GPU objects of the dispatcher.
pub struct Gpu {
    sink: Arc<dyn StreamSink>,
    staging: StagingBuffer,
    ring: StagingRing,
    status: biscuit_gpu::memory::BoundBuffer,
    status_ring: Ring,
    /// The entropy hook (`None` without `shaderInt64`).
    pub hook: Option<EntropyHook>,
    detile: Option<DetilePipeline>,
    /// The ext rows of every 3D swizzle equation (spec 21 W3), written once and read by device address.
    ext: biscuit_gpu::memory::BoundBuffer,
    lanes: [LaneCtx; 2],
    last_offset: u64,
    /// `ring_full` refusals of the rings [`Gpu::resize`] replaced.
    full_before: u64,
    /// Times the staging ring wrapped.
    pub ring_wraps: u64,
    /// Bytes written into staging spans.
    pub bytes_staged: u64,
    /// Lane batches submitted (T, C).
    pub submits: [u64; 2],
}

// SAFETY: the mapped pointers inside are only used by the dispatcher thread that owns this value.
unsafe impl Send for Gpu {}

fn dev(sink: &Arc<dyn StreamSink>) -> &Device {
    sink.device()
}

fn family_caps(d: &Device, family: u32) -> (vk::QueueFlags, vk::Extent3D) {
    let one = vk::Extent3D { width: 1, height: 1, depth: 1 };
    let roles = [Some(d.image_caps.main), d.image_caps.transfer, d.image_caps.compute];
    roles.into_iter().flatten().find(|r| r.family == family).map_or((vk::QueueFlags::empty(), one), |r| (r.flags, r.min_image_transfer_granularity))
}

/// Texel block (width, height, bytes) and aspect of the formats storage can copy into.
fn block(f: vk::Format) -> Option<(u32, u32, u32, vk::ImageAspectFlags)> {
    use vk::Format as F;
    let c = vk::ImageAspectFlags::COLOR;
    Some(match f {
        F::R8_UNORM | F::R8_UINT => (1, 1, 1, c),
        F::R8G8_UNORM | F::R16_UNORM | F::R16_SFLOAT => (1, 1, 2, c),
        F::D16_UNORM => (1, 1, 2, vk::ImageAspectFlags::DEPTH),
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB | F::R16G16_SFLOAT | F::R32_SFLOAT | F::R32_UINT => (1, 1, 4, c),
        F::D32_SFLOAT => (1, 1, 4, vk::ImageAspectFlags::DEPTH),
        F::R16G16B16A16_SFLOAT | F::R32G32_SFLOAT => (1, 1, 8, c),
        F::R32G32B32A32_SFLOAT => (1, 1, 16, c),
        F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK | F::BC4_UNORM_BLOCK => (4, 4, 8, c),
        F::BC2_UNORM_BLOCK | F::BC3_UNORM_BLOCK | F::BC5_UNORM_BLOCK | F::BC6H_UFLOAT_BLOCK | F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK => (4, 4, 16, c),
        _ => return None,
    })
}

/// One buffer-to-image copy, its source relative to the image data's base in the span.
#[derive(Clone, Copy)]
struct Copy {
    src: u64,
    row_texels: u32,
    height_texels: u32,
    mip: u32,
    layer: u32,
    offset: [u32; 3],
    extent: [u32; 3],
}

/// The detile of one (mip, slice) region: source and destination offsets relative to their areas.
struct Detile {
    mip: u32,
    slice: u32,
    src: u64,
    dst: u64,
    pitch: u32,
}

fn up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

fn mip_dim(v: u32, mip: u32) -> u32 {
    v.checked_shr(mip).unwrap_or(0).max(1)
}

/// The image of a place.
struct Img {
    image: vk::Image,
    format: vk::Format,
    extent: vk::Extent3D,
    mips: u32,
    layers: u32,
    volume: bool,
    layout: vk::ImageLayout,
}

impl Img {
    /// (mip, layer) of subresource `sub`.
    fn sub(&self, sub: u32) -> Option<(u32, u32)> {
        let layers = if self.volume { 1 } else { self.layers };
        (sub < self.mips.checked_mul(layers)?).then(|| (sub % self.mips, sub / self.mips))
    }

    fn dims(&self, mip: u32) -> [u32; 3] {
        let d = if self.volume { mip_dim(self.extent.depth, mip) } else { 1 };
        [mip_dim(self.extent.width, mip), mip_dim(self.extent.height, mip), d]
    }
}

/// `GetCopyableFootprints` [A] of the linear source of `dst` into `img`: the copies and the total bytes.
fn footprints(img: &Img, dst: &Dst) -> Result<(Vec<Copy>, u64), StorageError> {
    let (bw, bh, bytes, _) = block(img.format).ok_or(StorageError::Unsupported)?;
    let one = |mip, layer, offset: [u32; 3], extent: [u32; 3], src| {
        let rows = u64::from(extent[1].div_ceil(bh));
        let row_bytes = u64::from(extent[0].div_ceil(bw)) * u64::from(bytes);
        let pitch = up(row_bytes, PITCH);
        let size = pitch * (rows * u64::from(extent[2]) - 1) + row_bytes;
        let c = Copy { src, row_texels: (pitch / u64::from(bytes)) as u32 * bw, height_texels: rows as u32 * bh, mip, layer, offset, extent };
        (c, size)
    };
    match *dst {
        Dst::Region { sub, bx, .. } => {
            let (mip, layer) = img.sub(sub).ok_or(StorageError::SizeMismatch)?;
            let dim = img.dims(mip);
            let aligned = |o: u32, e: u32, b: u32, full: u32| o % b == 0 && (e % b == 0 || o + e == full);
            let ext = [bx[3] - bx[0], bx[4] - bx[1], bx[5] - bx[2]];
            if bx[3] > dim[0] || bx[4] > dim[1] || bx[5] > dim[2] || !aligned(bx[0], ext[0], bw, dim[0]) || !aligned(bx[1], ext[1], bh, dim[1]) {
                return Err(StorageError::SizeMismatch);
            }
            let (c, size) = one(mip, layer, [bx[0], bx[1], bx[2]], ext, 0);
            Ok((vec![c], size))
        }
        Dst::Multi { first, .. } => {
            let (mut out, mut end) = (Vec::new(), 0u64);
            let mut sub = first;
            while let Some((mip, layer)) = img.sub(sub) {
                let src = up(end, PLACEMENT);
                let (c, size) = one(mip, layer, [0; 3], img.dims(mip), src);
                out.push(c);
                end = src + size;
                sub += 1;
            }
            if out.is_empty() {
                return Err(StorageError::SizeMismatch);
            }
            Ok((out, end))
        }
        _ => Err(StorageError::Unsupported),
    }
}

/// The GFX10.3 surface of a tiled request into `img`: 3D for a 3D image (`depth_or_slices` is its depth), else 2D or
/// 2D array. One sample: multisampled surfaces have no image to fill (spec 21 §10 B4).
fn surface(t: &BiscuitTile, img: &Img) -> Result<Surface, StorageError> {
    let mode = SwizzleMode::from_addr(t.mode).map_err(|_| StorageError::Unsupported)?;
    let format = Format::from_vk(t.format).map_err(|_| StorageError::Unsupported)?;
    if t.samples != 1 || format.vk() != img.format.as_raw() as u32 {
        return Err(StorageError::Unsupported);
    }
    let (dim, slices) = if img.volume { (Dim::D3, img.extent.depth) } else { (Dim::D2, img.layers) };
    if t.width != img.extent.width || t.height != img.extent.height || t.mips != img.mips || t.depth_or_slices != slices {
        return Err(StorageError::SizeMismatch);
    }
    let s = Surface { mode, format, width_px: t.width, height_px: t.height, slices, mips: t.mips, pbx: t.pbx, chip: ChipCfg::NAVI21_0X444, dim, samples: 1 };
    s.layout().map_err(|_| StorageError::Unsupported)?;
    Ok(s)
}

/// The detiles and copies of a tiled request: the (mip, slice) list of `dst`, rows packed at 256-byte pitch.
fn tiled_plan(s: &Surface, img: &Img, dst: &Dst) -> Result<(Vec<Detile>, Vec<Copy>, u64), StorageError> {
    let subs: Vec<(u32, u32)> = match *dst {
        Dst::Region { sub, bx, .. } => {
            let (mip, layer) = img.sub(sub).ok_or(StorageError::SizeMismatch)?;
            let d = img.dims(mip);
            if bx != [0, 0, 0, d[0], d[1], d[2]] {
                return Err(StorageError::Unsupported); // a tiled region is a whole subresource
            }
            vec![(mip, layer)]
        }
        Dst::Multi { first, .. } => (first..).map_while(|s| img.sub(s)).collect(),
        _ => return Err(StorageError::Unsupported),
    };
    // As the linear path: a selection past the last subresource copies nothing, so it is refused, never a success.
    if subs.is_empty() {
        return Err(StorageError::SizeMismatch);
    }
    let (bpe, px) = (s.format.bpe(), s.format.block_px());
    let (mut det, mut copies, mut end) = (Vec::new(), Vec::new(), 0u64);
    for (mip, slice) in subs {
        let r = s.region_span(mip, slice).map_err(|_| StorageError::Unsupported)?;
        let (ex, ey) = s.copy_extent(mip);
        // A 3D region holds every z of its level; the linear side is packed planes `pitch * ey` apart.
        let planes = u64::from(s.copy_planes(mip));
        let pitch = up(u64::from(ex) * u64::from(bpe), PITCH);
        let dst_off = up(end, ALIGN);
        det.push(Detile { mip, slice, src: r.offset, dst: dst_off, pitch: pitch as u32 });
        let d = img.dims(mip);
        copies.push(Copy { src: dst_off, row_texels: (pitch / u64::from(bpe)) as u32 * px, height_texels: ey * px, mip, layer: slice, offset: [0; 3], extent: d });
        end = dst_off + pitch * u64::from(ey) * planes;
    }
    Ok((det, copies, end))
}

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

/// A global barrier: every earlier write before every later access (and the host, at a batch end).
///
/// # Safety
/// `cb` is recording.
unsafe fn barrier(d: &ash::Device, cb: vk::CommandBuffer, host: bool) {
    let (mut stages, mut access) = (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
    if host {
        stages |= S::HOST;
        access |= A::HOST_READ;
    }
    let mb = [vk::MemoryBarrier2::default().src_stage_mask(S::ALL_COMMANDS).src_access_mask(A::MEMORY_WRITE).dst_stage_mask(stages).dst_access_mask(access)];
    // SAFETY: caller contract.
    unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
}

/// One layout transition of one subresource.
///
/// # Safety
/// `cb` is recording; the image is live.
unsafe fn layout(d: &ash::Device, cb: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, old: vk::ImageLayout, new: vk::ImageLayout) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)];
    // SAFETY: caller contract.
    unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

impl Gpu {
    /// Lane pools, a staging ring of `bytes` (rounded up to a power of two), the status ring and the pipelines.
    pub fn new(sink: Arc<dyn StreamSink>, bytes: u64) -> Result<Self, biscuit_gpu::Error> {
        let d = dev(&sink);
        let fams = [Lane::Transfer.family(d), Lane::Compute.family(d)];
        let mut lanes = Vec::new();
        for (lane, family) in [Lane::Transfer, Lane::Compute].into_iter().zip(fams) {
            let info = vk::CommandPoolCreateInfo::default().flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER).queue_family_index(family);
            // SAFETY: valid create info; destroyed in `destroy` (or below on failure).
            let pool = match unsafe { d.device.create_command_pool(&info, None) } {
                Ok(p) => p,
                Err(e) => {
                    for l in &lanes {
                        let l: &LaneCtx = l;
                        // SAFETY: unused pool.
                        unsafe { d.device.destroy_command_pool(l.pool, None) };
                    }
                    return Err(e.into());
                }
            };
            let (flags, granularity) = family_caps(d, family);
            lanes.push(LaneCtx { lane, family, flags, granularity, pool, free: Vec::new(), busy: VecDeque::new(), cb: None, writes: Vec::new() });
        }
        let Ok::<[LaneCtx; 2], _>(lanes) = lanes.try_into() else { return Err(biscuit_gpu::Error::Invalid("lane setup")) };
        let destroy_pools = |lanes: &[LaneCtx; 2]| {
            for l in lanes {
                // SAFETY: unused pool.
                unsafe { d.device.destroy_command_pool(l.pool, None) };
            }
        };
        type F = vk::MemoryPropertyFlags;
        let ty = biscuit_gpu::caps::pick(&d.memory, u32::MAX, &[(F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, F::empty()), (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty())]);
        let status = match ty.ok_or(biscuit_gpu::Error::Invalid("no host-coherent memory for status words")).and_then(|ty| biscuit_gpu::memory::BoundBuffer::new(d, STATUS_BYTES, ty)) {
            Ok(b) => b,
            Err(e) => {
                destroy_pools(&lanes);
                return Err(e);
            }
        };
        let ext = match ty.ok_or(biscuit_gpu::Error::Invalid("no host-coherent memory for the ext rows")).and_then(|ty| Self::ext_rows(d, ty)) {
            Ok(b) => b,
            Err(e) => {
                destroy_pools(&lanes);
                // SAFETY: unused buffer.
                unsafe { status.destroy(d) };
                return Err(e);
            }
        };
        let (staging, ring) = match Self::staging(d, bytes, &fams) {
            Ok(s) => s,
            Err(e) => {
                destroy_pools(&lanes);
                // SAFETY: unused buffers.
                unsafe {
                    status.destroy(d);
                    ext.destroy(d);
                }
                return Err(e);
            }
        };
        let hook = EntropyHook::new(d).ok();
        let detile = DetilePipeline::new(d, DetileMode::Classic).ok();
        let status_ring = Ring::new(STATUS_BYTES).ok_or(biscuit_gpu::Error::Invalid("status ring"))?;
        Ok(Self { sink, staging, ring, status, status_ring, hook, detile, ext, lanes, last_offset: 0, full_before: 0, ring_wraps: 0, bytes_staged: 0, submits: [0; 2] })
    }

    /// A buffer of memory type `ty` holding [`ext_table`].
    fn ext_rows(d: &Device, ty: u32) -> Result<biscuit_gpu::memory::BoundBuffer, biscuit_gpu::Error> {
        let bytes: Vec<u8> = ext_table().iter().flat_map(|w| w.to_le_bytes()).collect();
        let b = biscuit_gpu::memory::BoundBuffer::new(d, bytes.len() as u64, ty)?;
        // SAFETY: a fresh buffer of that size that nothing reads yet.
        if let Err(e) = unsafe { b.write(0, &bytes) } {
            // SAFETY: unused buffer.
            unsafe { b.destroy(d) };
            return Err(e);
        }
        Ok(b)
    }

    fn staging(d: &Device, bytes: u64, fams: &[u32; 2]) -> Result<(StagingBuffer, StagingRing), biscuit_gpu::Error> {
        let bytes = bytes.max(biscuit_mem::ring::MIN_RING).checked_next_power_of_two().ok_or(biscuit_gpu::Error::Invalid("staging size"))?;
        let families: &[u32] = if fams[0] == fams[1] { &fams[..1] } else { fams };
        let staging = StagingBuffer::shared(d, bytes, families)?;
        match StagingRing::new(staging.size(), staging.non_coherent_atom_size()) {
            Ok(r) => Ok((staging, r)),
            Err(_) => {
                // SAFETY: unused buffer.
                unsafe { staging.destroy(d) };
                Err(biscuit_gpu::Error::Invalid("staging ring size"))
            }
        }
    }

    /// Nothing is recorded or in flight.
    pub fn idle(&self) -> bool {
        self.lanes.iter().all(|l| l.cb.is_none() && l.busy.is_empty())
    }

    /// Replaces the staging ring with one of `bytes` (spec 21 S2). Only while [`Gpu::idle`] and no span is live.
    pub fn resize(&mut self, bytes: u64) -> Result<(), biscuit_gpu::Error> {
        if !self.idle() || self.ring.used() != 0 {
            return Err(biscuit_gpu::Error::Invalid("staging ring in use"));
        }
        let d = dev(&self.sink);
        let (staging, ring) = Self::staging(d, bytes, &[self.lanes[0].family, self.lanes[1].family])?;
        let old = std::mem::replace(&mut self.staging, staging);
        self.full_before += self.ring.ring_full_count();
        self.ring = ring;
        self.last_offset = 0;
        // SAFETY: idle (checked): no GPU work uses the old buffer.
        unsafe { old.destroy(d) };
        Ok(())
    }

    /// Staging ring size.
    pub fn staging_size(&self) -> u64 {
        self.ring.capacity()
    }

    /// Raw `ring_full` count of every staging ring so far.
    pub fn ring_full(&self) -> u64 {
        self.full_before + self.ring.ring_full_count()
    }

    fn reserve(&mut self, len: u64) -> Result<u64, StageErr> {
        match self.ring.reserve(len.max(1)) {
            Ok(span) => {
                if span.offset < self.last_offset || (span.offset == 0 && self.bytes_staged > 0) {
                    self.ring_wraps += 1;
                }
                self.last_offset = span.offset;
                Ok(span.offset)
            }
            Err(StreamError::RingFull(_)) => Err(StageErr::Full),
            Err(_) => Err(StageErr::Fail(StorageError::TooLarge)),
        }
    }

    /// The recording command buffer of `lane`, begun on first use.
    fn cb(&mut self, lane: usize) -> Result<vk::CommandBuffer, StorageError> {
        let d = &dev(&self.sink).device;
        let l = &mut self.lanes[lane];
        if let Some(cb) = l.cb {
            return Ok(cb);
        }
        let cb = match l.free.pop() {
            Some(cb) => cb,
            None => {
                let info = vk::CommandBufferAllocateInfo::default().command_pool(l.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
                // SAFETY: our pool, used by this thread only.
                unsafe { d.allocate_command_buffers(&info) }.ok().and_then(|v| v.first().copied()).ok_or(StorageError::Sink("command buffer allocation"))?
            }
        };
        // SAFETY: a fresh or reset command buffer of our pool.
        if unsafe { d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }.is_err() {
            l.free.push(cb);
            return Err(StorageError::Sink("command buffer begin"));
        }
        l.cb = Some(cb);
        Ok(cb)
    }

    /// Plans, stages and records one request whose codec output (or GPU frame input) is `data`, into `place`.
    pub fn stage(&mut self, data: &[u8], req: &Req, frame: Option<&Frame>, place: Place) -> Result<Staged, StageErr> {
        let res = match req.dst {
            Dst::Buffer { res, .. } | Dst::Region { res, .. } | Dst::Multi { res, .. } => res,
            Dst::Memory { .. } => return Err(StorageError::Unsupported.into()),
        };
        let out = u64::from(req.out_len());
        let in_len = up(data.len() as u64, ALIGN);
        enum Plan {
            Buffer { buffer: vk::Buffer, at: u64, bda: u64, off: u64 },
            Image { img: Img, copies: Vec<Copy>, det: Vec<Detile>, surf: Option<Surface>, area: u64 },
        }
        let plan = match place {
            Place::Buffer { buffer, offset, bda, bytes } => {
                let Dst::Buffer { offset: off, len, .. } = req.dst else { return Err(StorageError::Unsupported.into()) };
                if req.tile.is_some() || u64::from(len) != out || off.checked_add(out).is_none_or(|e| e > bytes) {
                    return Err(StorageError::SizeMismatch.into());
                }
                Plan::Buffer { buffer, at: offset + off, bda: bda + off, off }
            }
            Place::Image { image, format, extent, mips, layers, volume, layout, .. } => {
                if layout == vk::ImageLayout::UNDEFINED || layout == vk::ImageLayout::PREINITIALIZED {
                    return Err(StorageError::Sink("image layout cannot be returned").into());
                }
                let img = Img { image, format, extent, mips, layers, volume, layout };
                match &req.tile {
                    Some(t) => {
                        let s = surface(t, &img)?;
                        let surf_size = s.layout().map_err(|_| StorageError::Unsupported)?.surf_size;
                        if surf_size != out {
                            return Err(StorageError::SizeMismatch.into());
                        }
                        let (det, copies, area) = tiled_plan(&s, &img, &req.dst)?;
                        Plan::Image { img, copies, det, surf: Some(s), area }
                    }
                    None => {
                        let (copies, total) = footprints(&img, &req.dst)?;
                        if total != out {
                            return Err(StorageError::SizeMismatch.into());
                        }
                        Plan::Image { img, copies, det: Vec::new(), surf: None, area: 0 }
                    }
                }
            }
            Place::Host { .. } => return Err(StorageError::Unsupported.into()),
        };
        // Lane and span layout: [input][entropy output, for images][detiled rows].
        let ent = frame.is_some();
        let (lane, ent_len, det_len) = match &plan {
            Plan::Buffer { .. } => (usize::from(ent), 0, 0),
            Plan::Image { img, copies, det, area, .. } => {
                let (bw, bh, _, aspect) = block(img.format).ok_or(StorageError::Unsupported)?;
                let whole = copies.iter().all(|c| c.offset == [0; 3] && c.extent == img.dims(c.mip));
                let g = self.lanes[0].granularity;
                let gran_ok = whole || (g.width == 1 && g.height == 1 && g.depth == 1 && bw == 1 && bh == 1);
                let ok = |l: &LaneCtx| aspect == vk::ImageAspectFlags::COLOR || l.flags.contains(vk::QueueFlags::GRAPHICS);
                let lane = if !ent && det.is_empty() && gran_ok && ok(&self.lanes[0]) { 0 } else { 1 };
                if !ok(&self.lanes[lane]) {
                    return Err(StorageError::Unsupported.into());
                }
                (lane, if ent { up(out, ALIGN) } else { 0 }, up(*area, ALIGN))
            }
        };
        if (ent && self.hook.is_none()) || (det_len != 0 && self.detile.is_none()) {
            return Err(StorageError::Unsupported.into());
        }
        let status = match frame {
            Some(f) => {
                let n = f.chunks.len() as u32;
                match self.status_ring.reserve(u64::from(n.max(1)) * 4, 4) {
                    Ok(s) => Some((s.offset, n)),
                    Err(RingError::BadRequest) => return Err(StorageError::TooLarge.into()),
                    Err(_) => return Err(StageErr::Full),
                }
            }
            None => None,
        };
        let span = self.reserve(in_len + ent_len + det_len)?;
        let cb = self.cb(lane)?;
        // SAFETY: the span was just reserved (R1: no pending GPU work uses it) and only this thread writes it; spans
        // start at `span_align` multiples, so the widened flush range is the span's own.
        unsafe {
            self.staging.write_span(span, data).map_err(|_| StorageError::TooLarge)?;
            self.staging.flush_span(dev(&self.sink), span, data.len() as u64).map_err(|_| StorageError::TooLarge)?;
        }
        self.bytes_staged += data.len() as u64;
        let base = self.staging.bda() + span;
        let d = dev(&self.sink).device.clone();
        // SAFETY: `cb` is recording on this lane's family; every address below lies in the span, the status ring or
        // the destination the sink placed, and every step is ordered by the barriers recorded with it.
        unsafe {
            barrier(&d, cb, false);
            let decode = |dst: u64| -> Result<(), StorageError> {
                let (Some(f), Some((st, n)), Some(hook)) = (frame, status, self.hook.as_ref()) else { return Ok(()) };
                let p = EntropyPush {
                    chunks: base,
                    words: base + f.gpu_data_offset(),
                    dst,
                    status: self.status.address + st,
                    count: n,
                    slot: f.slot,
                    log: f.log,
                    data_words: f.data_words,
                };
                hook.record(cb, &p).map_err(|_| StorageError::NoTables)?;
                barrier(&d, cb, false);
                Ok(())
            };
            match plan {
                Plan::Buffer { buffer, at, bda, off } => {
                    if ent {
                        decode(bda)?;
                    } else {
                        let r = [vk::BufferCopy2::default().src_offset(span).dst_offset(at).size(out)];
                        d.cmd_copy_buffer2(cb, &vk::CopyBufferInfo2::default().src_buffer(self.staging.buffer()).dst_buffer(buffer).regions(&r));
                    }
                    self.lanes[lane].writes.push(SinkWrite::Buffer { resource: res, offset: off, len: out });
                }
                Plan::Image { img, copies, det, surf, .. } => {
                    let tiled_src = if ent {
                        decode(base + in_len)?;
                        in_len
                    } else {
                        0
                    };
                    let copy_base = if let (Some(s), Some(p)) = (surf, self.detile.as_ref()) {
                        let det_base = base + in_len + ent_len;
                        for t in &det {
                            let (ex, ey) = s.copy_extent(t.mip);
                            let src = base + tiled_src + t.src;
                            let dst = det_base + t.dst;
                            let planes = u64::from(s.copy_planes(t.mip));
                            #[cfg_attr(not(feature = "fault-injection"), allow(unused_mut))]
                            let mut push = if s.dim == Dim::D3 {
                                s.push_words_ext(t.mip, t.slice, src, dst, t.pitch, self.ext.address)
                            } else {
                                s.push_words(t.mip, t.slice, src, dst, t.pitch)
                            }
                            .map_err(|_| StorageError::Unsupported)?;
                            #[cfg(feature = "fault-injection")]
                            crate::plant::corrupt_swizzle(&s, &mut push);
                            let r = if s.format.bpe() < 4 {
                                let region = s.region_span(t.mip, t.slice).map_err(|_| StorageError::Unsupported)?;
                                p.record_dispatch_subdword(cb, &push, (ex, ey), src..src + region.size, dst..dst + u64::from(t.pitch) * u64::from(ey) * planes)
                            } else {
                                p.record_dispatch(cb, &push, (ex, ey))
                            };
                            r.map_err(|_| StorageError::Unsupported)?;
                        }
                        barrier(&d, cb, false);
                        span + in_len + ent_len
                    } else {
                        span + tiled_src
                    };
                    let aspect = block(img.format).map_or(vk::ImageAspectFlags::COLOR, |b| b.3);
                    for c in &copies {
                        let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: c.mip, level_count: 1, base_array_layer: c.layer, layer_count: 1 };
                        layout(&d, cb, img.image, range, img.layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                        let sub = vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: c.mip, base_array_layer: c.layer, layer_count: 1 };
                        let r = [vk::BufferImageCopy2::default()
                            .buffer_offset(copy_base + c.src)
                            .buffer_row_length(c.row_texels)
                            .buffer_image_height(c.height_texels)
                            .image_subresource(sub)
                            .image_offset(vk::Offset3D { x: c.offset[0] as i32, y: c.offset[1] as i32, z: c.offset[2] as i32 })
                            .image_extent(vk::Extent3D { width: c.extent[0], height: c.extent[1], depth: c.extent[2] })];
                        let info = vk::CopyBufferToImageInfo2::default()
                            .src_buffer(self.staging.buffer())
                            .dst_image(img.image)
                            .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .regions(&r);
                        d.cmd_copy_buffer_to_image2(cb, &info);
                        layout(&d, cb, img.image, range, vk::ImageLayout::TRANSFER_DST_OPTIMAL, img.layout);
                        self.lanes[lane].writes.push(SinkWrite::Image { resource: res, range });
                    }
                }
            }
        }
        Ok(Staged { lane, status })
    }

    /// Ends and submits every lane batch; returns each recorded lane's point (or why its submit failed), and closes
    /// both rings with the merged points.
    pub fn flush(&mut self) -> [Option<Result<Point, SinkError>>; 2] {
        let mut out = [None, None];
        let mut at = RetireAt::NOW;
        let d = dev(&self.sink).device.clone();
        for (i, l) in self.lanes.iter_mut().enumerate() {
            let Some(cb) = l.cb.take() else { continue };
            // SAFETY: recording command buffer of this lane.
            let ended = unsafe {
                barrier(&d, cb, true);
                d.end_command_buffer(cb)
            };
            let writes = std::mem::take(&mut l.writes);
            let r = match ended {
                Ok(()) => self.sink.submit(l.lane, &[cb], &writes),
                Err(_) => Err(SinkError::Refused("command buffer end")),
            };
            match r {
                Ok(p) => {
                    at = at.after(p);
                    l.busy.push_back((RetireAt::NOW.after(p), cb));
                    self.submits[i] += 1;
                }
                Err(_) => {
                    // SAFETY: never submitted.
                    if unsafe { d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }.is_ok() {
                        l.free.push(cb);
                    }
                }
            }
            out[i] = Some(r);
        }
        self.ring.close(at);
        self.status_ring.close(at);
        out
    }

    /// Applies polled values: frees ring spans and command buffers whose lane points retired.
    pub fn poll(&mut self, done: &Completed) {
        self.ring.retire(done);
        self.status_ring.retire(done);
        let d = &dev(&self.sink).device;
        for l in &mut self.lanes {
            while l.busy.front().is_some_and(|(at, _)| at.is_retired(done)) {
                let Some((_, cb)) = l.busy.pop_front() else { break };
                // SAFETY: its submission completed.
                if unsafe { d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }.is_ok() {
                    l.free.push(cb);
                }
            }
        }
    }

    /// True when every status word of `(offset, count)` is `STATUS_OK` (read once, after the lane point completed).
    pub fn status_ok(&self, (offset, count): (u64, u32)) -> bool {
        (0..u64::from(count)).all(|i| {
            // SAFETY: the words lie in the mapped, coherent status buffer; the GPU writes to them completed and were
            // made visible to the host by the batch-end barrier.
            let w = unsafe { self.status.ptr.add((offset + i * 4) as usize).cast::<u32>().read_volatile() };
            w == STATUS_OK
        })
    }

    /// Destroys every object.
    ///
    /// # Safety
    /// No submitted batch is pending (all lane points retired, or the device was lost).
    pub unsafe fn destroy(self) {
        let d = dev(&self.sink);
        // SAFETY: caller contract.
        unsafe {
            for l in &self.lanes {
                d.device.destroy_command_pool(l.pool, None);
            }
            if let Some(h) = self.hook {
                h.destroy(d);
            }
            drop(self.detile);
            self.staging.destroy(d);
            self.status.destroy(d);
            self.ext.destroy(d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MULTIPLE_SUBRESOURCES` starting at the subresource count selects nothing: the tiled plan refuses it like the
    /// linear footprints do, instead of reporting a success that copied nothing.
    #[test]
    fn tiled_selection_past_the_last_subresource_is_refused() {
        let img = Img { image: vk::Image::null(), format: vk::Format::R8_UNORM, extent: vk::Extent3D { width: 64, height: 64, depth: 1 }, mips: 2, layers: 3, volume: false, layout: vk::ImageLayout::GENERAL };
        let s = Surface { mode: SwizzleMode::Sw64KbS, format: Format::R8Unorm, width_px: 64, height_px: 64, slices: 3, mips: 2, pbx: 0, chip: ChipCfg::NAVI21_0X444, dim: Dim::D2, samples: 1 };
        let past = Dst::Multi { res: 0, first: 6 };
        assert_eq!(footprints(&img, &past).err(), Some(StorageError::SizeMismatch));
        assert_eq!(tiled_plan(&s, &img, &past).err(), Some(StorageError::SizeMismatch));
        let last = Dst::Multi { res: 0, first: 5 };
        assert!(tiled_plan(&s, &img, &last).is_ok_and(|(det, copies, _)| det.len() == 1 && copies.len() == 1));
    }
}
