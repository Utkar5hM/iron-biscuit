//! The two word streams of a command list and the host encoder (spec 21 R6).
//!
//! [`Ops`] is a preallocated stream of 64-bit words. One op is a header word `op | payload words << 8 | arg << 32`
//! and its payload. A list holds two:
//! - its *calls* (`C_*`): what the guest called, by value, appended by the recording call and nothing else;
//! - its *host ops* (`OP_*`): what the replay of those calls ([`super::bake`]) resolved them to, as raw handles and
//!   plain numbers. Every guest range, descriptor and view was resolved and checked by the replay, so the encoder
//!   only translates.
//!
//! [`Encoder`] turns host ops into Vulkan commands. Inside one command buffer it drops what the buffer already holds:
//! a pipeline, viewport, scissor or index buffer equal to the bound one, the descriptor heaps, and the end and begin
//! of two consecutive rendering instances on the same attachments (lists recorded on several threads against one
//! target become one instance). [`encode`] is the submission owner's use of it: the deferred lists of one
//! `ExecuteCommandLists` share command buffers until the tracker asks for an alias barrier before a segment (spec 19
//! D3), and the buffers of the lists their own threads encoded go between them in order.

use crate::rt::{Descriptors, Runtime};
use ash::vk;
use ash::vk::Handle;
use biscuit_gpu::constants::PushTarget;
use biscuit_gpu::heap::{MAX_PUSH_WRITES, PushInfo, PushWrite};

/// Host op words of one replay (256 KiB; an op beyond them refuses the list, `E_OUTOFMEMORY`). A replay covers at
/// most [`FLUSH_WORDS`] words of calls and their longest ops.
pub const OPS_WORDS: usize = 1 << 15;
/// Call words at which a list stops being deferred: its thread replays and encodes what it recorded, then and at
/// every later [`FLUSH_WORDS`] (about 36 draws that each rebind two root arguments). Below it a list costs its
/// thread only the appends, and the owner about as much encoding as one list's own command buffer and rendering
/// instance cost.
pub const FLUSH_WORDS: usize = 256;
/// Call words one list holds: [`FLUSH_WORDS`] and the longest call.
pub const CALL_WORDS: usize = 2 * FLUSH_WORDS;

// Calls. `c` is the bind point: bit 31 of the arg, set for compute.
/// `DrawInstanced`: the [`OP_DRAW`] payload.
pub const C_DRAW: u32 = 1;
/// `DrawIndexedInstanced`: the [`OP_DRAW_INDEXED`] payload.
pub const C_DRAW_INDEXED: u32 = 2;
/// `Dispatch`: the [`OP_DISPATCH`] payload.
pub const C_DISPATCH: u32 = 3;
/// `CopyBufferRegion`: destination, destination offset, source, source offset, bytes.
pub const C_COPY_BUFFER: u32 = 4;
/// `CopyTextureRegion`: arg bit 0 a box; six words per location (destination, source), `x | y << 32`, `z`, the box.
pub const C_COPY_TEXTURE: u32 = 5;
/// `IASetPrimitiveTopology`: arg the topology.
pub const C_TOPOLOGY: u32 = 6;
/// `RSSetViewports`: arg the count; the first viewport (three words) when there is one.
pub const C_VIEWPORT: u32 = 7;
/// `RSSetScissorRects`: arg the count; `left | top << 32`, `right | bottom << 32` when there is one.
pub const C_SCISSOR: u32 = 8;
/// `SetPipelineState`: the pipeline; arg 1 for the initial pipeline of `Reset` (a foreign pointer means none).
pub const C_PSO: u32 = 9;
/// `ResourceBarrier`: arg the count.
pub const C_BARRIER: u32 = 10;
/// `SetDescriptorHeaps`: arg the count; the heaps when it is at most two.
pub const C_HEAPS: u32 = 11;
/// `Set*RootSignature`: arg `c`; the root signature.
pub const C_ROOT: u32 = 12;
/// `Set*RootDescriptorTable`: arg `parameter | c`; the handle.
pub const C_TABLE: u32 = 13;
/// `Set*RootConstantBufferView`: arg `parameter | c`; the address.
pub const C_CBV: u32 = 14;
/// `Set*Root32BitConstants`: arg `count | c`; `parameter | first << 32`, then the dwords, two per word.
pub const C_CONSTANTS: u32 = 15;
/// `IASetIndexBuffer`: arg 1 with a view; address, `bytes | format << 32`.
pub const C_INDEX: u32 = 16;
/// `IASetVertexBuffers`: arg `count`, bit 31 for null views; `start`, then address and `bytes | stride << 32` each.
pub const C_VERTEX: u32 = 17;
/// `OMSetRenderTargets`: arg `colors | depth << 8`; the resources behind the views, read when it was called.
pub const C_TARGETS: u32 = 18;
/// `ClearRenderTargetView`: the resource behind the view, four `f32` in two words.
pub const C_CLEAR_COLOR: u32 = 19;
/// `ClearDepthStencilView`: arg the flags; the resource behind the view, `depth bits | stencil << 32`.
pub const C_CLEAR_DEPTH: u32 = 20;

/// The next segment starts here (spec 19 D3).
pub const OP_CUT: u32 = 1;
/// Begin rendering: arg `colors | depth << 8`; payload extent `w | h << 32`, the color views, the depth view.
pub const OP_BEGIN: u32 = 2;
/// End rendering.
pub const OP_END: u32 = 3;
/// The guest's viewport: six `f32` (`x, y, w, h, min, max`) in three words.
pub const OP_VIEWPORT: u32 = 4;
/// Scissor: `x | y << 32`, `w | h << 32`.
pub const OP_SCISSOR: u32 = 5;
/// Bind the device descriptor heaps (heap backend).
pub const OP_HEAPS: u32 = 6;
/// Bind a pipeline: arg 1 for compute; payload the pipeline.
pub const OP_PIPELINE: u32 = 7;
/// Push bytes: arg `offset | bytes << 16 | compute << 31`; payload the pipeline layout, then the bytes.
pub const OP_PUSH: u32 = 8;
/// Push descriptors: arg `count | compute << 31`; payload the layout, then four words per write.
pub const OP_WRITES: u32 = 9;
/// Bind the index buffer: arg the index type; payload buffer, offset.
pub const OP_INDEX: u32 = 10;
/// Draw: `vertices | instances << 32`, `first | first instance << 32`.
pub const OP_DRAW: u32 = 11;
/// Indexed draw: `indices | instances << 32`, `first | first instance << 32`, base vertex.
pub const OP_DRAW_INDEXED: u32 = 12;
/// Dispatch: `x | y << 32`, `z`.
pub const OP_DISPATCH: u32 = 13;
/// A global memory barrier: arg 1 makes device writes visible to the host (READBACK).
pub const OP_BARRIER: u32 = 14;
/// Buffer copy: source, destination, source offset, destination offset, bytes.
pub const OP_COPY_BUFFER: u32 = 15;
/// Buffer to image (arg 0) or image to buffer (arg 1): buffer, image, buffer offset, `row length | mip << 32`,
/// image offset `x | y << 32`, extent `w | h << 32`.
pub const OP_COPY_FOOTPRINT: u32 = 16;
/// Image copy: source, destination, `source mip | destination mip << 32`, source offset, destination offset, extent.
pub const OP_COPY_IMAGE: u32 = 17;
/// Clear a color image: image, two words of four `f32`, `layers`.
pub const OP_CLEAR_COLOR: u32 = 18;
/// Clear a depth image: image, `depth bits | stencil << 32`, `layers`.
pub const OP_CLEAR_DEPTH: u32 = 19;

/// Two `u32` in one word.
pub const fn pair(lo: u32, hi: u32) -> u64 {
    lo as u64 | (hi as u64) << 32
}

/// The header word of an op with `n` (at most three) payload words.
pub const fn head3(op: u32, arg: u32, n: usize) -> u64 {
    op as u64 | (n as u64 & 3) << 8 | (arg as u64) << 32
}

/// The low `u32` of a word.
pub const fn lo(w: u64) -> u32 {
    w as u32
}

/// The high `u32` of a word.
pub const fn hi(w: u64) -> u32 {
    (w >> 32) as u32
}

/// One op of a stream: `(op, arg, payload, where the next op starts)`; `None` at the end or on a torn op.
pub fn op(w: &[u64], at: usize) -> Option<(u32, u32, &[u64], usize)> {
    let head = *w.get(at)?;
    let end = at + 1 + (head >> 8 & 0xFFFF) as usize;
    Some((head as u32 & 0xFF, hi(head), w.get(at + 1..end)?, end))
}

/// A stream of ops in `N` words. Allocated once; an op that does not fit sets [`Ops::full`]. Sixteen bytes, so a
/// list's calls sit on the line of its header.
pub struct Ops<const N: usize> {
    words: Box<[u64; N]>,
    len: u32,
    full: bool,
}

impl<const N: usize> Default for Ops<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// What the guest called on a list (`C_*`).
pub type Calls = Ops<CALL_WORDS>;
/// What a replay resolved those calls to (`OP_*`).
pub type HostOps = Ops<OPS_WORDS>;

impl<const N: usize> Ops<N> {
    /// An empty stream (untouched pages cost nothing).
    pub fn new() -> Self {
        // A vector of exactly `N` words always converts; the fallback is never built.
        let words = vec![0; N].into_boxed_slice().try_into().unwrap_or_else(|_| Box::new([0; N]));
        Self { words, len: 0, full: false }
    }

    /// Words recorded.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// True when nothing is recorded.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Empties the stream.
    pub fn clear(&mut self) {
        (self.len, self.full) = (0, false);
    }

    /// An op was dropped: the recording is incomplete and must not execute.
    pub fn full(&self) -> bool {
        self.full
    }

    /// The recorded words.
    pub fn words(&self) -> &[u64] {
        &self.words[..self.len as usize]
    }

    /// Reserves one op with `n` payload words and writes its header.
    #[inline]
    pub fn reserve(&mut self, op: u32, arg: u32, n: usize) -> Option<&mut [u64]> {
        let (at, end) = (self.len as usize, self.len as usize + 1 + n);
        if end > N || n > 0xFFFF {
            self.full = true;
            return None;
        }
        self.words[at] = u64::from(op) | (n as u64) << 8 | u64::from(arg) << 32;
        self.len = end as u32;
        Some(&mut self.words[at + 1..end])
    }

    /// Appends one op.
    #[inline]
    pub fn put(&mut self, op: u32, arg: u32, payload: &[u64]) {
        if let Some(p) = self.reserve(op, arg, payload.len()) {
            p.copy_from_slice(payload);
        }
    }

    /// Appends one op with the first `n` (at most three) words of `p` as payload. All three words are stored and `n`
    /// kept: four plain stores, no copy whose length is known only at run time (the path of every short call).
    #[inline]
    pub fn put3(&mut self, op: u32, arg: u32, n: usize, p: &[u64; 3]) {
        self.put_head(head3(op, arg, n.min(3)), p[0], p[1], p[2]);
    }

    /// [`Ops::put3`] with the header word built by the caller ([`head3`]) and the three words by value.
    #[inline]
    pub fn put_head(&mut self, head: u64, a: u64, b: u64, c: u64) {
        let at = self.len as usize;
        match self.words.get_mut(at..at + 4) {
            Some(w) => {
                (w[0], w[1], w[2], w[3]) = (head, a, b, c);
                self.len = (at + 1 + (head >> 8 & 3) as usize) as u32;
            }
            None => self.full = true,
        }
    }

    /// Appends [`OP_PUSH`]: `bytes` at `offset` of the push range of bind point `slot`.
    #[inline]
    pub fn put_push(&mut self, slot: usize, layout: vk::PipelineLayout, offset: usize, bytes: &[u8]) {
        let arg = offset as u32 | (bytes.len() as u32) << 16 | (slot as u32) << 31;
        let Some(p) = self.reserve(OP_PUSH, arg, 1 + bytes.len().div_ceil(8)) else { return };
        p[0] = layout.as_raw();
        for (w, c) in p[1..].iter_mut().zip(bytes.chunks(8)) {
            let mut b = [0; 8];
            b[..c.len()].copy_from_slice(c);
            *w = u64::from_le_bytes(b);
        }
    }

    /// Appends [`OP_WRITES`]: the pushed descriptors of bind point `slot`.
    pub fn put_writes(&mut self, slot: usize, layout: vk::PipelineLayout, writes: &[PushWrite]) {
        let Some(p) = self.reserve(OP_WRITES, writes.len() as u32 | (slot as u32) << 31, 1 + 4 * writes.len()) else { return };
        p[0] = layout.as_raw();
        for (w, x) in p[1..].chunks_exact_mut(4).zip(writes) {
            let head = pair(x.binding, x.ty.as_raw() as u32);
            match x.info {
                PushInfo::Image(i) => w.copy_from_slice(&[head, i.sampler.as_raw(), i.image_view.as_raw(), i.image_layout.as_raw() as u64]),
                PushInfo::Buffer(b) => w.copy_from_slice(&[head | 1 << 63, b.buffer.as_raw(), b.offset, b.range]),
            }
        }
    }
}

type S2 = vk::PipelineStageFlags2;
type A2 = vk::AccessFlags2;

const ALL_MEMORY: vk::MemoryBarrier2<'static> = vk::MemoryBarrier2 {
    s_type: vk::StructureType::MEMORY_BARRIER_2,
    p_next: std::ptr::null(),
    src_stage_mask: S2::ALL_COMMANDS,
    src_access_mask: A2::MEMORY_WRITE,
    dst_stage_mask: S2::ALL_COMMANDS,
    dst_access_mask: A2::from_raw(A2::MEMORY_READ.as_raw() | A2::MEMORY_WRITE.as_raw()),
    _marker: std::marker::PhantomData,
};

/// Device writes made available and visible to the host domain: a host wait on the list's signal then sees the
/// READBACK bytes ([A] Vulkan 1.4: a fence or semaphore host wait alone does not make device writes visible to the
/// host; a dependency with destination `HOST` / `HOST_READ` is required).
const TO_HOST: vk::MemoryBarrier2<'static> = vk::MemoryBarrier2 { dst_stage_mask: S2::HOST, dst_access_mask: A2::HOST_READ, ..ALL_MEMORY };

/// Most words of an [`OP_BEGIN`] payload: the extent, eight color views, the depth view.
const KEY: usize = 10;

/// A host op the encoder cannot translate: the stream is torn or names a backend this runtime does not use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Malformed;

/// The replay state of one host command buffer.
pub struct Encoder {
    cb: vk::CommandBuffer,
    /// The open rendering instance: its [`OP_BEGIN`] arg and payload.
    key: (u32, [u64; KEY], usize),
    open: bool,
    /// The stream ended the open instance; it stays open for a begin on the same attachments.
    ended: bool,
    heaps: bool,
    bound: [vk::Pipeline; 2],
    viewport: Option<[u64; 3]>,
    scissor: Option<[u64; 2]>,
    index: Option<(u32, u64, u64)>,
    /// Rendering instances that continued the previous one instead of ending and beginning.
    pub merged: u64,
}

impl Default for Encoder {
    fn default() -> Self {
        Self {
            cb: vk::CommandBuffer::null(),
            key: (0, [0; KEY], 0),
            open: false,
            ended: false,
            heaps: false,
            bound: [vk::Pipeline::null(); 2],
            viewport: None,
            scissor: None,
            index: None,
            merged: 0,
        }
    }
}

impl Encoder {
    /// The buffer being encoded (null: none).
    pub fn cb(&self) -> vk::CommandBuffer {
        self.cb
    }

    /// Ends the open rendering instance, if any: what follows runs outside rendering.
    pub fn outside(&mut self, rt: &Runtime) {
        if self.open {
            // SAFETY: `cb` is recording inside the rendering instance this encoder began.
            unsafe { rt.dev.device.cmd_end_rendering(self.cb) };
            (self.open, self.ended) = (false, false);
        }
    }

    /// Continues on `cb` (recording with nothing bound, or null for none): the previous buffer is left outside
    /// rendering.
    pub fn switch(&mut self, rt: &Runtime, cb: vk::CommandBuffer) {
        self.outside(rt);
        self.cb = cb;
        self.heaps = false;
        self.bound = [vk::Pipeline::null(); 2];
        (self.viewport, self.scissor, self.index) = (None, None, None);
    }

    fn barrier(&self, rt: &Runtime, b: &[vk::MemoryBarrier2<'_>]) {
        // SAFETY: `cb` is recording outside rendering (callers end it first).
        unsafe { rt.dev.device.cmd_pipeline_barrier2(self.cb, &vk::DependencyInfo::default().memory_barriers(b)) };
    }

    /// Dynamic rendering on the attachments of an [`OP_BEGIN`], loading what is there; a begin equal to the instance
    /// the stream just ended continues it.
    fn begin(&mut self, rt: &Runtime, arg: u32, p: &[u64]) -> Option<()> {
        let (colors, depth) = ((arg & 0xFF) as usize, arg >> 8 != 0);
        if p.len() != 1 + colors + usize::from(depth) || colors > 8 {
            return None;
        }
        if self.open && self.key.0 == arg && self.key.1[..self.key.2] == *p {
            self.merged += u64::from(std::mem::take(&mut self.ended));
            return Some(());
        }
        self.outside(rt);
        let at = |v: u64| {
            vk::RenderingAttachmentInfo::default()
                .image_view(vk::ImageView::from_raw(v))
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
        };
        let mut views = [vk::RenderingAttachmentInfo::default(); 8];
        for (v, &raw) in views.iter_mut().zip(&p[1..=colors]) {
            *v = at(raw);
        }
        let depth_view = depth.then(|| at(p[1 + colors]));
        // Dynamic rendering has no implicit dependency between instances ([A] Vulkan 1.4). Order attachment stores
        // of an earlier instance, list or submission before the loads of this one, on the bound attachment stages.
        let tests = S2::EARLY_FRAGMENT_TESTS | S2::LATE_FRAGMENT_TESTS;
        let b = [
            vk::MemoryBarrier2::default()
                .src_stage_mask(S2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(A2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(S2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(A2::COLOR_ATTACHMENT_READ | A2::COLOR_ATTACHMENT_WRITE),
            vk::MemoryBarrier2::default()
                .src_stage_mask(tests)
                .src_access_mask(A2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(tests)
                .dst_access_mask(A2::DEPTH_STENCIL_ATTACHMENT_READ | A2::DEPTH_STENCIL_ATTACHMENT_WRITE),
        ];
        let b = match (colors > 0, depth) {
            (true, true) => &b[..],
            (true, false) => &b[..1],
            (false, _) => &b[1..],
        };
        self.barrier(rt, b);
        let extent = vk::Extent2D { width: lo(p[0]), height: hi(p[0]) };
        let mut info = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent }).layer_count(1).color_attachments(&views[..colors]);
        if let Some(d) = depth_view.as_ref() {
            info = info.depth_attachment(d);
        }
        // SAFETY: recording outside rendering; the replay checked every view: a live single-mip 2D attachment view
        // in `GENERAL` whose resource the guest keeps alive until the list completes (PC rule).
        unsafe { rt.dev.device.cmd_begin_rendering(self.cb, &info) };
        self.key.0 = arg;
        self.key.1[..p.len()].copy_from_slice(p);
        self.key.2 = p.len();
        (self.open, self.ended) = (true, false);
        Some(())
    }

    fn push(&self, rt: &Runtime, arg: u32, p: &[u64]) -> Option<()> {
        let (offset, n, compute) = (arg & 0xFFFF, (arg >> 16 & 0x7FFF) as usize, arg >> 31 != 0);
        let (&layout, words) = p.split_first()?;
        let mut bytes = [0u8; 256];
        if n > bytes.len() || words.len() != n.div_ceil(8) {
            return None;
        }
        for (c, w) in bytes.chunks_mut(8).zip(words) {
            c.copy_from_slice(&w.to_le_bytes());
        }
        match &rt.desc {
            // SAFETY: recording; the root layout keeps the push bytes within `maxPushDataSize`.
            Descriptors::Heap(h) => unsafe { h.push_data(self.cb, offset, &bytes[..n]) },
            Descriptors::Push(_) => {
                let stages = if compute { vk::ShaderStageFlags::COMPUTE } else { vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT };
                // SAFETY: recording; the pipeline layout's push range covers these stages and bytes.
                unsafe { rt.dev.device.cmd_push_constants(self.cb, vk::PipelineLayout::from_raw(layout), stages, offset, &bytes[..n]) };
            }
        }
        Some(())
    }

    fn writes(&self, rt: &Runtime, arg: u32, p: &[u64]) -> Option<()> {
        let (n, compute) = ((arg & 0x7FFF_FFFF) as usize, arg >> 31 != 0);
        let (&layout, words) = p.split_first()?;
        let Descriptors::Push(push) = &rt.desc else { return None };
        if n > MAX_PUSH_WRITES || words.len() != 4 * n {
            return None;
        }
        let mut writes = [PushWrite { binding: 0, ty: vk::DescriptorType::SAMPLER, info: PushInfo::Image(vk::DescriptorImageInfo::default()) }; MAX_PUSH_WRITES];
        for (x, w) in writes.iter_mut().zip(words.chunks_exact(4)) {
            let info = if w[0] >> 63 != 0 {
                PushInfo::Buffer(vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(w[1]), offset: w[2], range: w[3] })
            } else {
                PushInfo::Image(vk::DescriptorImageInfo {
                    sampler: vk::Sampler::from_raw(w[1]),
                    image_view: vk::ImageView::from_raw(w[2]),
                    image_layout: vk::ImageLayout::from_raw(w[3] as i32),
                })
            };
            *x = PushWrite { binding: lo(w[0]), ty: vk::DescriptorType::from_raw((hi(w[0]) & 0x7FFF_FFFF) as i32), info };
        }
        let (bind_point, stages) = if compute {
            (vk::PipelineBindPoint::COMPUTE, vk::ShaderStageFlags::COMPUTE)
        } else {
            (vk::PipelineBindPoint::GRAPHICS, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        };
        let target = PushTarget { bind_point, layout: vk::PipelineLayout::from_raw(layout), set: 0, stages };
        // SAFETY: recording; set 0 of the layout is the push set declaring these bindings; the replay resolved
        // every view, sampler and buffer from live objects.
        unsafe { push.push_writes(self.cb, &target, &writes[..n]) }.ok()
    }

    /// Encodes the host ops `w` from `at` up to the next [`OP_CUT`] or the end; returns where the next segment starts
    /// (`None`: the stream ended). `Err`: a malformed stream (nothing of it may be submitted).
    pub fn segment(&mut self, rt: &Runtime, w: &[u64], mut at: usize) -> Result<Option<usize>, Malformed> {
        let (d, cb) = (&rt.dev.device, self.cb);
        while at < w.len() {
            let (code, arg, p, next) = op(w, at).ok_or(Malformed)?;
            at = next;
            match (code, p) {
                (OP_CUT, []) => return Ok(Some(at)),
                (OP_BEGIN, _) => self.begin(rt, arg, p).ok_or(Malformed)?,
                (OP_END, []) => self.ended = self.open,
                (OP_VIEWPORT, &[a, b, c]) => {
                    if self.viewport.replace([a, b, c]) != Some([a, b, c]) {
                        let f = |v: u32| f32::from_bits(v);
                        let (x, y, width, h) = (f(lo(a)), f(hi(a)), f(lo(b)), f(hi(b)));
                        // Flipped (negative height, Vulkan 1.1 core): the guest's y-up clip space and winding.
                        let v = vk::Viewport { x, y: y + h, width, height: -h, min_depth: f(lo(c)), max_depth: f(hi(c)) };
                        // SAFETY: recording; viewport is dynamic in every pipeline of the compiler.
                        unsafe { d.cmd_set_viewport(cb, 0, &[v]) };
                    }
                }
                (OP_SCISSOR, &[a, b]) => {
                    if self.scissor.replace([a, b]) != Some([a, b]) {
                        let s = vk::Rect2D { offset: vk::Offset2D { x: lo(a) as i32, y: hi(a) as i32 }, extent: vk::Extent2D { width: lo(b), height: hi(b) } };
                        // SAFETY: recording; scissor is dynamic in every pipeline of the compiler.
                        unsafe { d.cmd_set_scissor(cb, 0, &[s]) };
                    }
                }
                (OP_HEAPS, []) => {
                    let Descriptors::Heap(h) = &rt.desc else { return Err(Malformed) };
                    if !std::mem::replace(&mut self.heaps, true) {
                        // SAFETY: `cb` is a recording primary buffer of this device.
                        unsafe { h.bind(cb) };
                    }
                }
                (OP_PIPELINE, &[raw]) => {
                    let (slot, p) = (usize::from(arg != 0), vk::Pipeline::from_raw(raw));
                    if std::mem::replace(&mut self.bound[slot], p) != p {
                        let point = if arg != 0 { vk::PipelineBindPoint::COMPUTE } else { vk::PipelineBindPoint::GRAPHICS };
                        // SAFETY: recording; a ready pipeline of this device's compiler cache.
                        unsafe { d.cmd_bind_pipeline(cb, point, p) };
                    }
                }
                (OP_PUSH, _) => self.push(rt, arg, p).ok_or(Malformed)?,
                (OP_WRITES, _) => self.writes(rt, arg, p).ok_or(Malformed)?,
                (OP_INDEX, &[buffer, offset]) => {
                    if self.index.replace((arg, buffer, offset)) != Some((arg, buffer, offset)) {
                        // SAFETY: recording; the buffer holds the guest's index range.
                        unsafe { d.cmd_bind_index_buffer(cb, vk::Buffer::from_raw(buffer), offset, vk::IndexType::from_raw(arg as i32)) };
                    }
                }
                (OP_DRAW | OP_DRAW_INDEXED, _) if !self.open || self.ended => return Err(Malformed),
                // SAFETY: recording inside rendering with a graphics pipeline bound (the replay's flush order).
                (OP_DRAW, &[a, b]) => unsafe { d.cmd_draw(cb, lo(a), hi(a), lo(b), hi(b)) },
                // SAFETY: as above, with the index buffer bound.
                (OP_DRAW_INDEXED, &[a, b, base]) => unsafe { d.cmd_draw_indexed(cb, lo(a), hi(a), lo(b), base as i32, hi(b)) },
                _ => {
                    self.outside(rt);
                    self.transfer(rt, code, arg, p).ok_or(Malformed)?;
                }
            }
        }
        Ok(None)
    }

    /// The commands that run outside rendering.
    fn transfer(&self, rt: &Runtime, op: u32, arg: u32, p: &[u64]) -> Option<()> {
        let d = &rt.dev.device;
        let cb = self.cb;
        let general = vk::ImageLayout::GENERAL;
        let color = |mip: u32| vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip, base_array_layer: 0, layer_count: 1 };
        let off = |w: u64| vk::Offset3D { x: lo(w) as i32, y: hi(w) as i32, z: 0 };
        let ext = |w: u64| vk::Extent3D { width: lo(w), height: hi(w), depth: 1 };
        let range = |aspect, layers: u64| vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: layers as u32 };
        match (op, p) {
            // SAFETY: recording outside rendering with a compute pipeline bound.
            (OP_DISPATCH, &[xy, z]) => unsafe { d.cmd_dispatch(cb, lo(xy), hi(xy), lo(z)) },
            (OP_BARRIER, []) => self.barrier(rt, &[if arg != 0 { TO_HOST } else { ALL_MEMORY }]),
            (OP_COPY_BUFFER, &[src, dst, src_offset, dst_offset, size]) => {
                let region = vk::BufferCopy { src_offset, dst_offset, size };
                // SAFETY: recording outside rendering; the replay checked both ranges in live buffers.
                unsafe { d.cmd_copy_buffer(cb, vk::Buffer::from_raw(src), vk::Buffer::from_raw(dst), &[region]) };
            }
            (OP_COPY_FOOTPRINT, &[buffer, image, buffer_offset, row_mip, at, extent]) => {
                let region = vk::BufferImageCopy {
                    buffer_offset,
                    buffer_row_length: lo(row_mip),
                    buffer_image_height: 0,
                    image_subresource: color(hi(row_mip)),
                    image_offset: off(at),
                    image_extent: ext(extent),
                };
                let (buffer, image) = (vk::Buffer::from_raw(buffer), vk::Image::from_raw(image));
                // SAFETY: recording outside rendering; images stay in `GENERAL`; the replay checked the region in
                // the subresource and the buffer range in one live placement.
                unsafe {
                    if arg == 0 {
                        d.cmd_copy_buffer_to_image(cb, buffer, image, general, &[region]);
                    } else {
                        d.cmd_copy_image_to_buffer(cb, image, general, buffer, &[region]);
                    }
                }
            }
            (OP_COPY_IMAGE, &[src, dst, mips, src_at, dst_at, extent]) => {
                let region = vk::ImageCopy { src_subresource: color(lo(mips)), src_offset: off(src_at), dst_subresource: color(hi(mips)), dst_offset: off(dst_at), extent: ext(extent) };
                // SAFETY: recording outside rendering; both images live and in `GENERAL`; regions checked in range.
                unsafe { d.cmd_copy_image(cb, vk::Image::from_raw(src), general, vk::Image::from_raw(dst), general, &[region]) };
            }
            (OP_CLEAR_COLOR, &[image, rg, ba, layers]) => {
                let f = |v: u32| f32::from_bits(v);
                let value = vk::ClearColorValue { float32: [f(lo(rg)), f(hi(rg)), f(lo(ba)), f(hi(ba))] };
                // SAFETY: recording outside rendering; the image is in `GENERAL` with `TRANSFER_DST` usage.
                unsafe { d.cmd_clear_color_image(cb, vk::Image::from_raw(image), general, &value, &[range(vk::ImageAspectFlags::COLOR, layers)]) };
            }
            (OP_CLEAR_DEPTH, &[image, value, layers]) => {
                let v = vk::ClearDepthStencilValue { depth: f32::from_bits(lo(value)), stencil: hi(value) };
                // SAFETY: recording outside rendering; a depth image in `GENERAL` with `TRANSFER_DST` usage.
                unsafe { d.cmd_clear_depth_stencil_image(cb, vk::Image::from_raw(image), general, &v, &[range(vk::ImageAspectFlags::DEPTH, layers)]) };
            }
            _ => return None,
        }
        Some(())
    }
}

/// One list of a submission, for [`encode`].
pub enum Stream<'a> {
    /// A deferred list: its host ops, encoded here.
    Deferred(&'a HostOps),
    /// A list its own thread encoded: its ended command buffers, one per segment.
    Encoded(&'a [vk::CommandBuffer]),
}

/// Builds the command buffers of one submission from its lists, in order (owner thread, spec 21 R6).
///
/// `first` is a recording buffer the deferred lists continue in (the owner's `pre`), or null. `flagged` holds the
/// ascending indices, counted over every segment of every list, of the segments that take the alias barrier before
/// them. Deferred segments share one buffer until a flagged one, which starts the next; buffers come from `take` and
/// are pushed to `owned` and `out`. An encoded list's buffers go to `out` as they are. `before` receives the indices
/// in `out` of the buffers the alias barrier precedes. Every taken buffer is ended here; `first` is left recording,
/// outside rendering. Returns the rendering instances merged, or `None`: a buffer could not be taken or ended, or a
/// stream is malformed; nothing may be submitted and the caller gives the buffers of `owned` back.
pub fn encode<'a>(
    rt: &Runtime,
    first: vk::CommandBuffer,
    lists: impl Iterator<Item = Stream<'a>>,
    flagged: &[u32],
    mut take: impl FnMut() -> Option<vk::CommandBuffer>,
    (out, owned, before): (&mut Vec<vk::CommandBuffer>, &mut Vec<vk::CommandBuffer>, &mut Vec<u32>),
) -> Option<u64> {
    let d = &rt.dev.device;
    let mut e = Encoder::default();
    e.switch(rt, first);
    // The encoder's buffer is one of `owned` (ended when it is left), not the caller's `first`.
    let mut own = false;
    let leave = |e: &mut Encoder, own: &mut bool| {
        e.outside(rt);
        // SAFETY: a buffer `take` began, recording outside rendering.
        !std::mem::take(own) || unsafe { d.end_command_buffer(e.cb()) }.is_ok()
    };
    let mut flagged = flagged.iter().peekable();
    let mut segment = 0u32;
    for list in lists {
        match list {
            Stream::Deferred(ops) => {
                let mut at = (!ops.full()).then_some(0);
                at?;
                while let Some(from) = at {
                    let barrier = flagged.next_if(|&&f| f == segment).is_some();
                    segment += 1;
                    if barrier || e.cb() == vk::CommandBuffer::null() {
                        if !leave(&mut e, &mut own) {
                            return None;
                        }
                        let cb = take()?;
                        owned.push(cb);
                        if barrier {
                            before.push(out.len() as u32);
                        }
                        out.push(cb);
                        e.switch(rt, cb);
                        own = true;
                    }
                    at = e.segment(rt, ops.words(), from).ok()?;
                }
            }
            Stream::Encoded(cbs) => {
                if !leave(&mut e, &mut own) {
                    return None;
                }
                e.switch(rt, vk::CommandBuffer::null());
                for &cb in cbs {
                    if flagged.next_if(|&&f| f == segment).is_some() {
                        before.push(out.len() as u32);
                    }
                    segment += 1;
                    out.push(cb);
                }
            }
        }
    }
    (flagged.next().is_none() && leave(&mut e, &mut own)).then_some(e.merged)
}
