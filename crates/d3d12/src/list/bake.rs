//! The replay of a list's recorded calls (spec 19 D2, D3; spec 21 R2 to R4, R6): the state machine that turns what
//! the guest called into the list's [`RecordList`] (the guest ranges and descriptor uses the owner's merge reads) and
//! its host ops ([`HostOps`]).
//!
//! Setters only store state and set dirty bits; a draw or dispatch flushes what changed: it resolves the changed root
//! arguments through the slot tables (heap backend: pushed host slot indices; push backend: pushed descriptors),
//! translates root CBV and vertex buffer addresses to device addresses, records the guest ranges the command
//! touches, starts a new segment when the record reports an aliased run (D3), and emits only the changed state. A
//! draw whose state did not change emits one op. The first refused call ends the replay with the list in an error
//! state; nothing partial is ever executed.
//!
//! Two callers, never at once (the list's claim): the submission owner replays a deferred list whole at
//! `ExecuteCommandLists` and encodes its host ops into its own command buffers; a list that outgrew deferral is
//! replayed by its recording thread, a stretch of calls at a time, and encoded into its own ([`encode_own`]).

use super::copy;
use super::ops::{self, *};
use super::{ALLOC_BUFFERS, Allocator, List};
use crate::com::{Com, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, Hresult, S_OK};
use crate::descriptors::{Desc, Heap, TYPE_SAMPLER};
use crate::pso::{Pso, RootData, RootSig, Targets, Used};
use crate::resource::Res;
use crate::rootsig::VERTEX_SLOTS;
use crate::rt::{Descriptors, HostRange, Stats};
use ash::vk;
use ash::vk::Handle;
use biscuit_frame::record::{RecordCaps, RecordList};
use biscuit_frame::slots::GuestDesc;
use biscuit_frame::track::{DrawError, Use};
use biscuit_gpu::heap::root::{RootParam, RootSlot};
use biscuit_gpu::heap::{MAX_PUSH_WRITES, PushInfo, PushWrite};
use biscuit_gpu::{DescKind, GuestQueue, PipelineState};
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Most distinct images and `H` buffers one list touches (beyond them the list is `E_OUTOFMEMORY`).
pub const MAX_EXT: usize = 512;
/// Most distinct descriptor heaps one list binds.
pub const MAX_LIST_HEAPS: usize = 16;
/// Most guest ranges one command reads or writes through its pipeline (descriptors, root CBVs, vertex slots).
const MAX_USES: usize = 96;
/// The most one replay adds to a recording (spec 24 B1): a stretch is under [`CALL_WORDS`] words of calls, a command
/// that records takes at least three of them (a barrier one), and records at most `MAX_USES + 1` ranges (the index
/// buffer) and `MAX_USES` descriptor handles. Each replay first grows the recording to hold this much more.
const STRETCH: RecordCaps = {
    let commands = CALL_WORDS as u32 / 3 + 1;
    RecordCaps { items: CALL_WORDS as u32, runs: commands * (MAX_USES as u32 + 1), descs: commands * MAX_USES as u32, cuts: 0 }
};
// A new recording holds one stretch without growing.
const _: () = {
    let d = RecordCaps::DEFAULT;
    assert!(STRETCH.items <= d.items && STRETCH.runs <= d.runs && STRETCH.descs <= d.descs);
};

// Dirty bits of `Rec::dirty` (spec 21 R3): state a setter stored and the next draw has not flushed. Root arguments
// carry their own bits per bind point (`Bind::dirty`).
const D_PSO: u32 = 1;
const D_VIEWPORT: u32 = 1 << 1;
const D_SCISSOR: u32 = 1 << 2;
const D_TARGETS: u32 = 1 << 3;
const D_TOPOLOGY: u32 = 1 << 4;
const D_VB: u32 = 1 << 5;
const D_IB: u32 = 1 << 6;
const D_IB_BIND: u32 = 1 << 7; // the index buffer is not bound in the current segment yet
/// What a graphics draw flushes (`D_IB` and `D_IB_BIND` only when indexed).
const D_DRAW: u32 = D_PSO | D_VIEWPORT | D_SCISSOR | D_TARGETS | D_TOPOLOGY | D_VB;

/// A texture or `H` buffer a list touches (outside `RecordList`).
#[derive(Clone, Copy, Debug)]
pub struct Ext {
    /// The resource.
    pub res: *const Res,
    /// Written.
    pub write: bool,
}

/// Root arguments of one bind point and what they resolved to for its pipeline (spec 19 D2: resolved once per change
/// of pipeline, table base or root argument).
struct Bind {
    /// The bound root signature (the guest keeps it alive while recording, PC rule).
    root: *const RootData,
    /// Root parameters set since `root` was bound (bit = parameter).
    set: u64,
    /// Root parameters changed since their last resolution.
    dirty: u64,
    tables: [u64; 64],
    cbv: [u64; 64],
    push: [u8; 256],
    /// Bytes of `push` not pushed yet (`lo..hi`, empty when `lo >= hi`).
    push_lo: u32,
    push_hi: u32,
    /// The pipeline the entries below were resolved for (null: none).
    pso: *const Com<Pso>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    push_bytes: u32,
    /// Per `Used` entry (descriptors, root CBVs, vertex slots in that order): its guest range in `W` (`has` bit).
    uses: [Use; MAX_USES],
    has: u128,
    /// The `has` entries of `uses` packed in order, one slot spare (the index buffer): what each command records.
    packed: [Use; MAX_USES + 1],
    n_packed: usize,
    /// Heap backend: per descriptor entry, the handle and list heap the owner checks at execute.
    descs: [Option<(GuestDesc, u8)>; MAX_USES],
    /// Entries of `descs` that changed since the last command recorded them (spec 24 B1: the owner's check reads
    /// a list's handles as a set, so a handle is recorded once per change, not once per command).
    fresh: u128,
    /// Push backend: per descriptor entry, its pushed descriptor; `writes_dirty` until pushed.
    writes: [PushWrite; MAX_PUSH_WRITES],
    nw: usize,
    writes_dirty: bool,
}

impl Bind {
    fn new() -> Self {
        let w = PushWrite { binding: 0, ty: vk::DescriptorType::SAMPLER, info: PushInfo::Image(vk::DescriptorImageInfo::default()) };
        Self {
            root: std::ptr::null(),
            set: 0,
            dirty: u64::MAX,
            tables: [0; 64],
            cbv: [0; 64],
            push: [0; 256],
            push_lo: 0,
            push_hi: 256,
            pso: std::ptr::null(),
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            push_bytes: 0,
            uses: [Use::read(0, 0); MAX_USES],
            has: 0,
            packed: [Use::read(0, 0); MAX_USES + 1],
            n_packed: 0,
            descs: [None; MAX_USES],
            fresh: 0,
            writes: [w; MAX_PUSH_WRITES],
            nw: 0,
            writes_dirty: false,
        }
    }

    /// Binds `root`: every argument is unset and the cache is stale. Arrays keep their bytes (the `set` bits guard them).
    fn rebind(&mut self, root: *const RootData) {
        self.root = root;
        self.set = 0;
        self.dirty = u64::MAX;
        // A new recording starts with no handle recorded (`begin` rebinds both bind points).
        self.descs = [None; MAX_USES];
        self.fresh = 0;
        self.pso = std::ptr::null();
        self.touch();
    }

    /// Everything is pushed again (new pipeline or new segment).
    fn touch(&mut self) {
        (self.push_lo, self.push_hi) = (0, 256);
        self.writes_dirty = true;
    }

    /// Stores `bytes` at `at` in the push range; true when they differ.
    fn store(&mut self, at: usize, bytes: &[u8]) -> Result<bool, Hresult> {
        let dst = self.push.get_mut(at..at + bytes.len()).ok_or(E_INVALIDARG)?;
        if dst == bytes {
            return Ok(false);
        }
        dst.copy_from_slice(bytes);
        self.push_lo = self.push_lo.min(at as u32);
        self.push_hi = self.push_hi.max((at + bytes.len()) as u32);
        Ok(true)
    }

    fn param_set(&self, p: u32) -> bool {
        p < 64 && self.set >> p & 1 == 1
    }
}

/// A list's replayed recording: what the merge reads, and the host side of it.
pub struct Rec {
    /// Direct mode: the list's allocator (borrowed from the list for the replay: its segment budget and command
    /// buffers). Null in a deferred replay, which the owner runs and which never reads the allocator.
    alloc: *const Com<Allocator>,
    /// The recorded guest ranges and descriptor uses.
    pub rl: RecordList,
    /// The host ops of the calls replayed and not encoded yet: a deferred list's whole recording.
    pub ops: HostOps,
    /// Direct mode: the list's own command buffers, one per segment, and the encoder of the current one.
    pub cbs: Vec<vk::CommandBuffer>,
    enc: Encoder,
    /// First item index of each segment (a segment is where an execute-time barrier can go, spec 19 D3).
    pub heads: Vec<u32>,
    /// Textures and `H` buffers touched.
    pub ext: Vec<Ext>,
    /// Per `rl.descs()` entry: index into `heaps`.
    pub desc_heap: Vec<u8>,
    /// Shader-visible heaps the descriptor uses resolve in.
    pub heaps: [*const Heap; MAX_LIST_HEAPS],
    n_heaps: usize,
    /// First refusal (`S_OK` when none).
    pub error: Hresult,
    rendering: bool,
    /// The descriptor heaps are bound in the current segment.
    heaps_bound: bool,
    /// The bind point that pushed last in the current segment (2: none).
    pushed: usize,
    gfx: Bind,
    cmp: Bind,
    pso: *const Com<Pso>,
    bound: [vk::Pipeline; 2],
    cur_heaps: [*const Heap; 2],
    vbs: [(u64, u64); VERTEX_SLOTS as usize],
    ib: Option<(u64, u64, vk::IndexType)>,
    /// The resolved index buffer and its `W` range.
    ib_host: Option<(HostRange, vk::IndexType, Option<Use>)>,
    rtv: [*const Res; 8],
    n_rtv: usize,
    dsv: *const Res,
    /// The guest's viewport (`x, y, w, h, min, max`).
    viewport: Option<[f32; 6]>,
    scissor: Option<vk::Rect2D>,
    topology: u32,
    /// `D_*` bits.
    dirty: u32,
    /// The previous command was a draw (`Some(indexed)`) this one may repeat without recording (spec 21 R4).
    repeat: Option<bool>,
    /// Counters folded into [`Stats`] when the replay ends (spec 21 R2).
    draws: u64,
    elided: u64,
    repeats: u64,
}

impl Rec {
    pub(super) fn new() -> Self {
        let caps = RecordCaps::DEFAULT;
        Self {
            alloc: std::ptr::null(),
            rl: RecordList::with_caps(caps),
            ops: HostOps::new(),
            // An allocator grants at most `ALLOC_BUFFERS` segments, so these never grow.
            cbs: Vec::with_capacity(ALLOC_BUFFERS as usize),
            enc: Encoder::default(),
            heads: Vec::with_capacity(ALLOC_BUFFERS as usize),
            ext: Vec::with_capacity(MAX_EXT),
            desc_heap: Vec::with_capacity(caps.descs as usize),
            heaps: [std::ptr::null(); MAX_LIST_HEAPS],
            n_heaps: 0,
            error: S_OK,
            rendering: false,
            heaps_bound: false,
            pushed: 2,
            gfx: Bind::new(),
            cmp: Bind::new(),
            pso: std::ptr::null(),
            bound: [vk::Pipeline::null(); 2],
            cur_heaps: [std::ptr::null(); 2],
            vbs: [(0, 0); VERTEX_SLOTS as usize],
            ib: None,
            ib_host: None,
            rtv: [std::ptr::null(); 8],
            n_rtv: 0,
            dsv: std::ptr::null(),
            viewport: None,
            scissor: None,
            topology: 0,
            dirty: u32::MAX,
            repeat: None,
            draws: 0,
            elided: 0,
            repeats: 0,
        }
    }

    /// Starts the replay of a recording: everything recorded is cleared, keeping every buffer's capacity, and the
    /// first segment starts. `alloc` is the list's allocator when its recording thread replays it (direct), null
    /// when the owner does (deferred).
    pub(super) fn begin(&mut self, alloc: *const Com<Allocator>) {
        self.alloc = alloc;
        self.rl.clear();
        self.ops.clear();
        self.cbs.clear();
        self.enc = Encoder::default();
        self.heads.clear();
        self.ext.clear();
        self.desc_heap.clear();
        self.heaps = [std::ptr::null(); MAX_LIST_HEAPS];
        self.n_heaps = 0;
        self.error = S_OK;
        self.rendering = false;
        self.heaps_bound = false;
        self.gfx.rebind(std::ptr::null());
        self.cmp.rebind(std::ptr::null());
        self.pso = std::ptr::null();
        self.bound = [vk::Pipeline::null(); 2];
        self.cur_heaps = [std::ptr::null(); 2];
        self.vbs = [(0, 0); VERTEX_SLOTS as usize];
        self.ib = None;
        self.ib_host = None;
        self.rtv = [std::ptr::null(); 8];
        self.n_rtv = 0;
        self.dsv = std::ptr::null();
        self.viewport = None;
        self.scissor = None;
        self.topology = 0;
        self.dirty = u32::MAX;
        self.repeat = None;
        (self.draws, self.elided, self.repeats) = (0, 0, 0);
        start_segment(self, 0);
    }

    /// The allocator this recording used.
    pub fn allocator(&self) -> Option<&Allocator> {
        // SAFETY: the list holds a reference on its allocator from `Reset` until the next `Reset` or its release,
        // and a replay runs inside the list's claim.
        unsafe { self.alloc.as_ref() }.map(|a| &a.body)
    }

    fn fail(&mut self, hr: Hresult) {
        if self.error == S_OK {
            self.error = hr;
        }
    }

    /// Sets `bit` when `changed`, else counts an elided bind.
    fn mark(&mut self, changed: bool, bit: u32) {
        if changed {
            self.dirty |= bit;
        } else {
            self.elided += 1;
        }
    }
}

/// A global memory barrier (outside any rendering).
pub(super) fn memory_barrier(rec: &mut Rec) {
    end_rendering(rec);
    rec.ops.put(OP_BARRIER, 0, &[]);
}

/// Starts a segment at item `head`: every bound state is emitted again before its next use.
fn start_segment(rec: &mut Rec, head: u32) {
    rec.heads.push(head);
    rec.bound = [vk::Pipeline::null(); 2];
    rec.heaps_bound = false;
    rec.pushed = 2;
    rec.gfx.touch();
    rec.cmp.touch();
    rec.dirty |= D_VIEWPORT | D_SCISSOR | D_IB_BIND;
}

pub(super) fn end_rendering(rec: &mut Rec) {
    if std::mem::take(&mut rec.rendering) {
        rec.ops.put(OP_END, 0, &[]);
    }
}

/// Ends the current segment and starts the next at item `head` (spec 19 D3: an aliased command). False when the
/// budget is spent. A direct replay runs on the recording thread and takes the segment from its allocator; a
/// deferred replay runs at every execution of the closed list, so its cuts spend a budget of the list's own (at
/// most [`ALLOC_BUFFERS`] segments, the first one included) and the same list replays the same way each time.
fn cut(rec: &mut Rec, head: u32) -> bool {
    let granted = match rec.allocator() {
        Some(a) => a.grant(),
        None => rec.heads.len() < ALLOC_BUFFERS as usize,
    };
    if !granted {
        return false;
    }
    end_rendering(rec);
    rec.ops.put(OP_CUT, 0, &[]);
    start_segment(rec, head);
    true
}

/// Begins dynamic rendering on the bound targets (loading what is there) unless already inside it.
fn ensure_rendering(rec: &mut Rec) -> bool {
    if rec.rendering {
        return true;
    }
    // Extent, then the color views, then the depth view.
    let mut p = [0u64; 10];
    let mut extent: Option<vk::Extent2D> = None;
    let mut fit = |e: vk::Extent2D| extent = Some(extent.map_or(e, |x| vk::Extent2D { width: x.width.min(e.width), height: x.height.min(e.height) }));
    for (slot, &r) in p[1..].iter_mut().zip(&rec.rtv[..rec.n_rtv]) {
        // SAFETY: render target views point at live resources (guest contract).
        let Some(t) = (unsafe { r.as_ref() }).and_then(Res::texture) else { return false };
        *slot = t.image.view.as_raw();
        fit(t.extent);
    }
    let mut n = 1 + rec.n_rtv;
    // SAFETY: as above.
    if let Some(t) = unsafe { rec.dsv.as_ref() }.and_then(Res::texture) {
        fit(t.extent);
        p[n] = t.image.view.as_raw();
        n += 1;
    }
    let Some(extent) = extent else { return false };
    p[0] = pair(extent.width, extent.height);
    rec.ops.put(OP_BEGIN, rec.n_rtv as u32 | ((n - 1 - rec.n_rtv) as u32) << 8, &p[..n]);
    rec.rendering = true;
    true
}

/// Notes that the list touches `res`; false past [`MAX_EXT`] distinct resources. The whole list is searched, newest
/// first: a list that cycles over more resources than a short window would append one duplicate per bind and refuse
/// a long list that touches few resources.
pub(super) fn add_ext(ext: &mut Vec<Ext>, res: *const Res, write: bool) -> bool {
    if let Some(e) = ext.iter_mut().rev().find(|e| std::ptr::eq(e.res, res)) {
        e.write |= write;
        return true;
    }
    if ext.len() == MAX_EXT {
        return false;
    }
    ext.push(Ext { res, write });
    true
}

fn heap_slot(heaps: &mut [*const Heap; MAX_LIST_HEAPS], n: &mut usize, heap: &Heap) -> Option<u8> {
    let p = std::ptr::from_ref(heap);
    if let Some(i) = heaps[..*n].iter().position(|&h| std::ptr::eq(h, p)) {
        return Some(i as u8);
    }
    let i = *n;
    (i < MAX_LIST_HEAPS).then(|| {
        heaps[i] = p;
        *n += 1;
        i as u8
    })
}

/// The guest range of `h` in `W`, if any.
fn window_use(h: HostRange, va: u64, len: u64, write: bool) -> Option<Use> {
    h.window.then(|| if write { Use::write(va, len) } else { Use::read(va, len) })
}

/// Binds the bound pipeline to its bind point's cache when it changed (or the root signature did): checks it, reads
/// its compiled pipeline and marks every argument for resolution. Creation blocked until the pipeline was ready or
/// failed (spec 21 R5), so a pending one here is counted and refused, never waited for.
fn flush_pso(l: &List, rec: &mut Rec, compute: bool) -> Result<(), Hresult> {
    let bind = if compute { &mut rec.cmp } else { &mut rec.gfx };
    if bind.pso == rec.pso && !bind.pso.is_null() {
        return Ok(());
    }
    // SAFETY: the guest keeps a bound pipeline and root signature alive while recording and executing (PC rule).
    let pso = unsafe { rec.pso.as_ref() }.map(|p| &p.body).filter(|p| p.compute == compute).ok_or(E_INVALIDARG)?;
    // SAFETY: as above.
    let root = unsafe { bind.root.as_ref() }.ok_or(E_INVALIDARG)?;
    if !std::ptr::eq(root, Arc::as_ptr(&pso.root)) && root.layout != pso.root.layout {
        return Err(E_INVALIDARG);
    }
    let rt = &*l.rt;
    let pipeline = match rt.compiler.poll(pso.id) {
        PipelineState::Ready(p) => p,
        PipelineState::Pending => {
            Stats::bump(&rt.stats.record_pso_waits);
            return Err(E_INVALIDARG);
        }
        PipelineState::Failed(_) => return Err(E_INVALIDARG),
    };
    pso.used.get().ok_or(E_INVALIDARG)?;
    bind.pipeline = pipeline;
    bind.layout = rt.compiler.layout(pso.id).map_or(vk::PipelineLayout::null(), |l| l.0);
    bind.push_bytes = root.layout.push_bytes();
    bind.pso = rec.pso;
    bind.dirty = u64::MAX;
    bind.touch();
    rec.dirty |= D_VB;
    Ok(())
}

/// Resolves the root arguments and vertex slots changed since the bind point's last command (spec 19 D2): their guest
/// ranges, push bytes, pushed descriptors and recorded handles land in the bind point's cache.
fn resolve(l: &List, rec: &mut Rec, compute: bool) -> Result<(), Hresult> {
    let rt = &*l.rt;
    let Rec { gfx, cmp, ext, heaps, n_heaps, cur_heaps, vbs, dirty, .. } = rec;
    let bind = if compute { cmp } else { gfx };
    let vb_dirty = !compute && *dirty & D_VB != 0;
    if bind.dirty == 0 && !vb_dirty {
        return Ok(());
    }
    // SAFETY: `flush_pso` checked both (PC rule: the guest keeps them alive while recording).
    let (pso, root) = unsafe { (&(*bind.pso).body, &*bind.root) };
    let used: &Used = pso.used.get().ok_or(E_INVALIDARG)?;
    let heap_backend = matches!(rt.desc, Descriptors::Heap(_));
    let (nd, nc) = (used.descs.len(), used.cbvs.len());
    if nd + nc + used.vbs.len() > MAX_USES {
        return Err(E_OUTOFMEMORY);
    }
    for (k, u) in used.descs.iter().enumerate() {
        if bind.dirty >> u.param & 1 == 0 {
            continue;
        }
        if !bind.param_set(u.param) {
            return Err(E_INVALIDARG);
        }
        let table = bind.tables[u.param as usize];
        // SAFETY: a table handle the guest set from a live shader-visible heap.
        let (heap, base) = unsafe { Heap::at(table) }.ok_or(E_INVALIDARG)?;
        // The table must lie in the shader-visible heap of its type bound by `SetDescriptorHeaps` ([A] PC).
        if !std::ptr::eq(cur_heaps[usize::from(heap.ty == TYPE_SAMPLER)], heap) {
            return Err(E_INVALIDARG);
        }
        let index = base.checked_add(u.offset).ok_or(E_INVALIDARG)?;
        let record = heap.record(index).ok_or(E_INVALIDARG)?;
        // One consistent snapshot of the view, its push sampler and its host slot (a writer of this index publishing
        // meanwhile makes the read retry, then refuse).
        let slots = heap.slots.as_deref();
        let snap = record.read(|| slots.and_then(|t| t.resolve(index))).ok_or(E_INVALIDARG)?;
        let mut write = None;
        let (ok, range) = match (u.kind, snap.desc) {
            (DescKind::StorageBuffer, Desc::Buffer { va, size, uav }) => {
                let h = rt.host(va, size).ok_or(E_INVALIDARG)?;
                // UPLOAD and READBACK are never shader-writable ([A] PC): no `H` write escapes the READBACK rule.
                if uav && !h.window {
                    return Err(E_INVALIDARG);
                }
                let info = vk::DescriptorBufferInfo { buffer: h.buffer, offset: h.offset, range: size };
                write = Some((vk::DescriptorType::STORAGE_BUFFER, PushInfo::Buffer(info)));
                (heap.ty != TYPE_SAMPLER, window_use(h, va, size, uav))
            }
            (DescKind::SampledImage, Desc::Srv(r)) | (DescKind::StorageImage, Desc::Uav(r)) => {
                let storage = u.kind == DescKind::StorageImage;
                // SAFETY: views point at live resources (guest contract; resources are buried behind the GPU).
                let t = unsafe { r.as_ref() }.and_then(Res::texture).ok_or(E_INVALIDARG)?;
                // A view whose dimension differs from the shader's declaration is refused, never bound.
                if u.volume != (t.image.spec().image_type == vk::ImageType::TYPE_3D) {
                    return Err(E_INVALIDARG);
                }
                if !add_ext(ext, r, storage) {
                    return Err(E_OUTOFMEMORY);
                }
                let info = vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: t.image.view, image_layout: vk::ImageLayout::GENERAL };
                let ty = if storage { vk::DescriptorType::STORAGE_IMAGE } else { vk::DescriptorType::SAMPLED_IMAGE };
                write = Some((ty, PushInfo::Image(info)));
                (heap.ty != TYPE_SAMPLER, None)
            }
            (DescKind::Sampler, Desc::Sampler(_)) => {
                let info = vk::DescriptorImageInfo { sampler: snap.sampler, ..Default::default() };
                write = Some((vk::DescriptorType::SAMPLER, PushInfo::Image(info)));
                (heap.ty == TYPE_SAMPLER, None)
            }
            _ => (false, None),
        };
        if !ok {
            return Err(E_INVALIDARG);
        }
        bind.uses[k] = range.unwrap_or(bind.uses[k]);
        bind.has = bind.has & !(1 << k) | u128::from(range.is_some()) << k;
        if heap_backend {
            let mut handle = None;
            if let (Some(slots), Some(at)) = (slots, u.push_offset) {
                let (gd, slot) = snap.also.ok_or(E_INVALIDARG)?;
                let host_index = (slots.slot_offset_of(slot) / heap.stride.max(1)) as u32;
                let hi = heap_slot(heaps, n_heaps, heap).ok_or(E_OUTOFMEMORY)?;
                handle = Some((gd, hi));
                bind.store(at as usize, &host_index.to_le_bytes())?;
            }
            bind.fresh = bind.fresh & !(1 << k) | u128::from(handle.is_some() && handle != bind.descs[k]) << k;
            bind.descs[k] = handle;
        } else if let Some((ty, info)) = write {
            *bind.writes.get_mut(k).ok_or(E_INVALIDARG)? = PushWrite { binding: u.binding, ty, info };
            bind.writes_dirty = true;
        }
    }
    bind.nw = if heap_backend { 0 } else { nd };
    let base = root.layout.cbv_base() as usize;
    for (j, c) in used.cbvs.iter().enumerate() {
        if bind.dirty >> c.param & 1 == 0 {
            continue;
        }
        if !bind.param_set(c.param) {
            return Err(E_INVALIDARG);
        }
        let va = bind.cbv[c.param as usize];
        // The declared block from the 256-aligned address must lie in one placement, whole (spec 19 D2).
        let len = u64::from(c.bytes);
        let h = rt.host(va, len).ok_or(E_INVALIDARG)?;
        // UPLOAD and READBACK are never shader-writable ([A] PC), through a root view either.
        if c.write && !h.window {
            return Err(E_INVALIDARG);
        }
        bind.store(base + 8 * c.param as usize, &h.bda.to_le_bytes())?;
        let k = nd + j;
        bind.uses[k] = window_use(h, va, len, c.write).unwrap_or(bind.uses[k]);
        bind.has = bind.has & !(1 << k) | u128::from(h.window) << k;
    }
    bind.dirty = 0;
    if vb_dirty {
        for (j, &slot) in used.vbs.iter().enumerate() {
            let (va, size) = vbs[slot as usize];
            let h = rt.host(va, size).ok_or(E_INVALIDARG)?;
            bind.store(base + 8 * (root.guest() + slot) as usize, &h.bda.to_le_bytes())?;
            let k = nd + nc + j;
            bind.uses[k] = window_use(h, va, size, false).unwrap_or(bind.uses[k]);
            bind.has = bind.has & !(1 << k) | u128::from(h.window) << k;
        }
        *dirty &= !D_VB;
    }
    let mut has = bind.has;
    bind.n_packed = 0;
    while has != 0 {
        bind.packed[bind.n_packed] = bind.uses[has.trailing_zeros() as usize];
        bind.n_packed += 1;
        has &= has - 1;
    }
    Ok(())
}

/// Records the guest ranges and descriptor handles of one command from the bind point's cache; starts a segment when
/// the command is aliased.
fn record(l: &List, rec: &mut Rec, compute: bool, ib: Option<Use>) -> Result<(), Hresult> {
    let Rec { gfx, cmp, rl, desc_heap, .. } = rec;
    let bind = if compute { cmp } else { gfx };
    if matches!(l.rt.desc, Descriptors::Heap(_)) {
        // SAFETY: `flush_pso` checked the pipeline.
        let nd = unsafe { (*bind.pso).body.used.get() }.map_or(0, |u| u.descs.len().min(MAX_USES));
        let mut fresh = bind.fresh & ((1u128 << nd) - 1);
        while fresh != 0 {
            let k = fresh.trailing_zeros() as usize;
            fresh &= fresh - 1;
            let Some((gd, hi)) = bind.descs[k] else { continue };
            // `desc_heap` holds as many entries as the recording's descriptor capacity (`grow`): no allocation.
            if rl.desc(gd).is_err() {
                rl.drop_pending_descs();
                desc_heap.truncate(rl.descs().len());
                return Err(E_OUTOFMEMORY);
            }
            desc_heap.push(hi);
        }
        bind.fresh = 0;
    }
    let mut n = bind.n_packed;
    if let Some(u) = ib {
        bind.packed[n] = u;
        n += 1;
    }
    let r = rl.record(&bind.packed[..n], &l.rt.aliases);
    recorded(rec, r)
}

/// Records one command's guest ranges; starts a segment when it is aliased.
pub(super) fn record_uses(l: &List, rec: &mut Rec, uses: &[Use]) -> Result<(), Hresult> {
    let r = rec.rl.record(uses, &l.rt.aliases);
    recorded(rec, r)
}

fn recorded(rec: &mut Rec, r: Result<u32, DrawError>) -> Result<(), Hresult> {
    rec.repeat = None;
    match r {
        Ok(item) => {
            if rec.rl.is_cut(item) && rec.heads.last() != Some(&item) && !cut(rec, item) {
                return Err(E_OUTOFMEMORY);
            }
            Ok(())
        }
        Err(e) => {
            rec.rl.drop_pending_descs();
            rec.desc_heap.truncate(rec.rl.descs().len());
            Err(if e == DrawError::Full { E_OUTOFMEMORY } else { E_INVALIDARG })
        }
    }
}

/// Appends what changed for the bind point: heaps, pipeline, push bytes, pushed descriptors.
fn emit(l: &List, rec: &mut Rec, compute: bool) -> Result<(), Hresult> {
    let slot = usize::from(compute);
    let Rec { gfx, cmp, ops, heaps_bound, bound, pushed, .. } = rec;
    let bind = if compute { cmp } else { gfx };
    let push = match &l.rt.desc {
        Descriptors::Heap(_) => {
            // A pipeline that reads no descriptor needs no heap; the heaps stay bound for the rest of the segment.
            // SAFETY: `flush_pso` checked the pipeline.
            if !*heaps_bound && unsafe { (*bind.pso).body.used.get() }.is_some_and(|u| !u.descs.is_empty()) {
                ops.put(OP_HEAPS, 0, &[]);
                *heaps_bound = true;
            }
            None
        }
        Descriptors::Push(p) => Some(p),
    };
    if bound[slot] != bind.pipeline {
        ops.put(OP_PIPELINE, slot as u32, &[bind.pipeline.as_raw()]);
        bound[slot] = bind.pipeline;
    }
    // Push bytes are command buffer state: after the other bind point pushed, this one pushes everything again.
    if *pushed != slot {
        bind.touch();
        *pushed = slot;
    }
    let (lo, hi) = (bind.push_lo as usize, bind.push_hi.min(bind.push_bytes) as usize);
    let bytes = bind.push.get(lo..hi).unwrap_or_default();
    if !bytes.is_empty() {
        ops.put_push(slot, bind.layout, lo, bytes);
    }
    if let Some(p) = push.filter(|_| bind.writes_dirty && bind.nw > 0) {
        if bind.nw > (p.max_descriptors() as usize).min(MAX_PUSH_WRITES) {
            return Err(E_INVALIDARG);
        }
        ops.put_writes(slot, bind.layout, &bind.writes[..bind.nw]);
    }
    bind.writes_dirty = false;
    (bind.push_lo, bind.push_hi) = (256, 0);
    Ok(())
}

/// The bound render and depth targets have exactly the pipeline's attachment formats (count, order, depth presence):
/// dynamic rendering requires the pipeline's formats to equal the views'.
fn targets_match(rec: &Rec, t: &Targets) -> bool {
    // SAFETY: views point at live resources (guest contract).
    let fmt = |r: *const Res| unsafe { r.as_ref() }.and_then(Res::texture).map(|t| t.image.desc.format);
    let colors = rec.n_rtv == t.n && rec.rtv[..rec.n_rtv].iter().zip(&t.colors).all(|(&r, &f)| fmt(r) == Some(f));
    let depth = if t.depth == vk::Format::UNDEFINED { rec.dsv.is_null() } else { fmt(rec.dsv) == Some(t.depth) };
    colors && depth
}

/// The draw-time flush (spec 21 R3): only the dirty state, in a fixed order, then the draw (`op`). A draw whose state
/// did not change since the previous draw repeats it: one host op, nothing resolved or recorded (R4).
fn draw_with(l: &List, rec: &mut Rec, indexed: bool, op: u32, payload: &[u64]) {
    let ib_bits = if indexed { D_IB | D_IB_BIND } else { 0 };
    let same = rec.repeat == Some(indexed) && rec.rendering && rec.dirty & (D_DRAW | ib_bits) == 0 && rec.gfx.dirty == 0;
    if same && rec.gfx.push_lo >= rec.gfx.push_hi {
        rec.repeats += 1;
    } else if let Err(hr) = flush_draw(l, rec, indexed) {
        return rec.fail(hr);
    }
    // Two or three words (the replay matched the call's length): plain stores.
    let w = |i: usize| payload.get(i).copied().unwrap_or(0);
    rec.ops.put3(op, 0, payload.len(), &[w(0), w(1), w(2)]);
    rec.draws += 1;
}

fn flush_draw(l: &List, rec: &mut Rec, indexed: bool) -> Result<(), Hresult> {
    if l.kind != GuestQueue::Direct {
        return Err(E_INVALIDARG);
    }
    let checks = rec.dirty & (D_PSO | D_TOPOLOGY | D_TARGETS) != 0 || rec.gfx.pso != rec.pso;
    flush_pso(l, rec, false)?;
    if checks {
        // SAFETY: `flush_pso` checked the pipeline.
        let p = unsafe { &(*rec.pso).body };
        if rec.topology != p.topology || !targets_match(rec, &p.targets) {
            return Err(E_INVALIDARG);
        }
    }
    if rec.dirty & D_TARGETS != 0 {
        for i in 0..rec.n_rtv {
            if !add_ext(&mut rec.ext, rec.rtv[i], true) {
                return Err(E_OUTOFMEMORY);
            }
        }
        if !rec.dsv.is_null() && !add_ext(&mut rec.ext, rec.dsv, true) {
            return Err(E_OUTOFMEMORY);
        }
    }
    resolve(l, rec, false)?;
    if indexed && rec.dirty & D_IB != 0 {
        let (va, size, ty) = rec.ib.ok_or(E_INVALIDARG)?;
        let h = l.rt.host(va, size).ok_or(E_INVALIDARG)?;
        rec.ib_host = Some((h, ty, window_use(h, va, size, false)));
        rec.dirty = rec.dirty & !D_IB | D_IB_BIND;
    }
    let ib = match (indexed, rec.ib_host) {
        (false, _) => None,
        (true, Some((.., u))) => u,
        (true, None) => return Err(E_INVALIDARG),
    };
    record(l, rec, false, ib)?;
    if !ensure_rendering(rec) {
        return Err(E_INVALIDARG);
    }
    if rec.dirty & D_VIEWPORT != 0 {
        if let Some(v) = rec.viewport {
            let b = v.map(f32::to_bits);
            rec.ops.put(OP_VIEWPORT, 0, &[pair(b[0], b[1]), pair(b[2], b[3]), pair(b[4], b[5])]);
        }
    }
    if rec.dirty & D_SCISSOR != 0 {
        if let Some(s) = rec.scissor {
            rec.ops.put(OP_SCISSOR, 0, &[pair(s.offset.x as u32, s.offset.y as u32), pair(s.extent.width, s.extent.height)]);
        }
    }
    emit(l, rec, false)?;
    if let (true, Some((h, ty, _))) = (indexed && rec.dirty & D_IB_BIND != 0, rec.ib_host) {
        rec.ops.put(OP_INDEX, ty.as_raw() as u32, &[h.buffer.as_raw(), h.offset]);
        rec.dirty &= !D_IB_BIND;
    }
    rec.dirty &= !D_DRAW;
    // A command that started a segment is not repeated: a repeat would share its execute-time barrier.
    if !rec.rl.is_cut(rec.rl.len() as u32 - 1) {
        rec.repeat = Some(indexed);
    }
    Ok(())
}


fn dispatch(l: &List, rec: &mut Rec, p: &[u64]) -> Result<(), Hresult> {
    if l.kind == GuestQueue::Copy {
        return Err(E_INVALIDARG);
    }
    flush_pso(l, rec, true)?;
    resolve(l, rec, true)?;
    record(l, rec, true, None)?;
    end_rendering(rec);
    emit(l, rec, true)?;
    rec.ops.put(OP_DISPATCH, 0, p);
    rec.draws += 1;
    Ok(())
}

/// Stores root argument `p` (a table handle or a CBV address) when the parameter has kind `is`.
fn set_arg(rec: &mut Rec, compute: bool, p: u32, v: u64, is: impl Fn(&RootParam) -> bool, table: bool) {
    let b = if compute { &mut rec.cmp } else { &mut rec.gfx };
    // SAFETY: the guest keeps a bound root signature alive while recording (PC rule).
    let ok = unsafe { b.root.as_ref() }.and_then(|r| r.params.get(p as usize)).is_some_and(is);
    if !ok || p >= 64 {
        return rec.fail(E_INVALIDARG);
    }
    let unset = !b.param_set(p);
    let slot = if table { &mut b.tables[p as usize] } else { &mut b.cbv[p as usize] };
    let changed = std::mem::replace(slot, v) != v || unset;
    b.set |= 1 << p;
    if changed {
        b.dirty |= 1 << p;
    } else {
        rec.elided += 1;
    }
}


/// The bit of an arg that names the compute bind point, and the rest of it.
const fn point(arg: u32) -> (bool, u32) {
    (arg >> 31 != 0, arg & 0x7FFF_FFFF)
}

/// Replays one recorded call (`C_*`): what the call did when it recorded directly.
fn call(l: &List, rec: &mut Rec, code: u32, arg: u32, p: &[u64]) -> Result<(), Hresult> {
    let (compute, n) = point(arg);
    match (code, p) {
        (C_DRAW, &[_, _]) => draw_with(l, rec, false, OP_DRAW, p),
        (C_DRAW_INDEXED, &[_, _, _]) => draw_with(l, rec, true, OP_DRAW_INDEXED, p),
        (C_DISPATCH, &[_, _]) => dispatch(l, rec, p)?,
        (C_COPY_BUFFER, &[dst, dst_off, src, src_off, bytes]) => copy::buffer(l, rec, (dst, dst_off), (src, src_off), bytes)?,
        (C_COPY_TEXTURE, _) => copy::texture(l, rec, arg, p)?,
        (C_TOPOLOGY, []) => {
            rec.mark(rec.topology != arg, D_TOPOLOGY);
            rec.topology = arg;
        }
        (C_VIEWPORT, []) if arg == 0 => {}
        (C_VIEWPORT, &[a, b, c]) if arg == 1 => {
            let v = [lo(a), hi(a), lo(b), hi(b), lo(c), hi(c)].map(f32::from_bits);
            rec.mark(rec.viewport != Some(v), D_VIEWPORT);
            rec.viewport = Some(v);
        }
        (C_SCISSOR, []) if arg == 0 => {}
        (C_SCISSOR, &[lt, rb]) if arg == 1 => {
            let (left, top, right, bottom) = (lo(lt) as i32, hi(lt) as i32, lo(rb) as i32, hi(rb) as i32);
            if right < left || bottom < top {
                return Err(E_INVALIDARG);
            }
            // Vulkan needs a non-negative origin; the part left of or above 0 lies outside every target anyway.
            let (x, y) = (left.max(0), top.max(0));
            let extent = vk::Extent2D { width: right.max(x).abs_diff(x), height: bottom.max(y).abs_diff(y) };
            let s = Some(vk::Rect2D { offset: vk::Offset2D { x, y }, extent });
            rec.mark(rec.scissor != s, D_SCISSOR);
            rec.scissor = s;
        }
        // SAFETY: COM contract: a pipeline pointer the guest keeps alive until the list completes (PC rule).
        (C_PSO, &[pso]) => match unsafe { Com::<Pso>::from(pso as *mut c_void) } {
            Some(pso) => {
                let pso = std::ptr::from_ref(pso);
                rec.mark(rec.pso != pso, D_PSO);
                rec.pso = pso;
            }
            // `Reset` with a foreign initial pipeline starts with none.
            None if arg == 1 => {}
            None => return Err(E_INVALIDARG),
        },
        (C_BARRIER, []) => {
            if !rec.rl.barrier() {
                return Err(E_OUTOFMEMORY);
            }
            rec.repeat = None;
            memory_barrier(rec);
        }
        // At most one heap of each shader-visible type [A] PC.
        (C_HEAPS, _) if p.len() == arg as usize && p.len() <= 2 => {
            let old = rec.cur_heaps;
            for &h in p {
                // SAFETY: COM contract: heap pointers the guest keeps alive until the list completes.
                match unsafe { Com::<Heap>::from(h as *mut c_void) } {
                    Some(h) if h.body.slots.is_some() => rec.cur_heaps[usize::from(h.body.ty == TYPE_SAMPLER)] = std::ptr::from_ref(&h.body),
                    _ => return Err(E_INVALIDARG),
                }
            }
            // Tables resolve against the bound heaps: every table is resolved again.
            if rec.cur_heaps == old {
                rec.elided += 1;
            } else {
                rec.gfx.dirty = u64::MAX;
                rec.cmp.dirty = u64::MAX;
            }
        }
        (C_ROOT, &[rs]) => {
            // SAFETY: COM contract: a root signature pointer the guest keeps alive until the list completes.
            let r = unsafe { Com::<RootSig>::from(rs as *mut c_void) }.ok_or(E_INVALIDARG)?;
            // The same signature again keeps its arguments; another one leaves them all unset ([A] PC).
            let root = Arc::as_ptr(&r.body.data);
            let b = if compute { &mut rec.cmp } else { &mut rec.gfx };
            if std::ptr::eq(b.root, root) {
                rec.elided += 1;
            } else {
                b.rebind(root);
            }
        }
        (C_TABLE, &[handle]) => set_arg(rec, compute, n, handle, |x| matches!(x, RootParam::Table(_)), true),
        // Root CBV addresses are 256-byte aligned [A] PC.
        (C_CBV, &[va]) if va % 256 == 0 => set_arg(rec, compute, n, va, |x| *x == RootParam::Cbv, false),
        (C_CONSTANTS, [head, data @ ..]) if data.len() == (n as usize).div_ceil(2) => {
            let (param, dst) = (lo(*head), hi(*head));
            let b = if compute { &mut rec.cmp } else { &mut rec.gfx };
            // SAFETY: the guest keeps a bound root signature alive until the list completes (PC rule).
            let slot = unsafe { b.root.as_ref() }.and_then(|r| r.layout.entry(param, 0)).map(|e| e.slot);
            let Some(RootSlot::Constants { push_offset, dwords }) = slot else { return Err(E_INVALIDARG) };
            // `dst + n <= dwords` and the root layout keeps `push_offset + 4 dwords` within the push bytes.
            if dst.checked_add(n).filter(|&e| e <= dwords).and_then(|e| push_offset.checked_add(4 * e)).is_none() {
                return Err(E_INVALIDARG);
            }
            let mut changed = false;
            for i in 0..n {
                let w = data[i as usize / 2];
                let v = if i % 2 == 0 { lo(w) } else { hi(w) };
                changed |= b.store((push_offset + 4 * (dst + i)) as usize, &v.to_le_bytes())?;
            }
            rec.elided += u64::from(!changed);
        }
        (C_INDEX, _) => {
            let ib = match (arg, p) {
                (0, []) => None,
                (1, &[va, sf]) if hi(sf) == 57 => Some((va, u64::from(lo(sf)), vk::IndexType::UINT16)),
                (1, &[va, sf]) if hi(sf) == 42 => Some((va, u64::from(lo(sf)), vk::IndexType::UINT32)),
                _ => return Err(E_INVALIDARG),
            };
            rec.mark(rec.ib != ib, D_IB);
            rec.ib = ib;
        }
        // Bit 31 of this arg: null views, which unbind the slots.
        (C_VERTEX, [start, views @ ..]) if views.len() == if compute { 0 } else { 2 * n as usize } => {
            let (start, null) = (lo(*start), compute);
            if start.checked_add(n).is_none_or(|e| e > VERTEX_SLOTS) {
                return Err(E_INVALIDARG);
            }
            let mut changed = false;
            for i in 0..n as usize {
                let vb = if null { (0, 0) } else { (views[2 * i], u64::from(lo(views[2 * i + 1]))) };
                changed |= std::mem::replace(&mut rec.vbs[start as usize + i], vb) != vb;
            }
            rec.mark(changed, D_VB);
        }
        (C_TARGETS, _) if p.len() == (arg & 0xFF) as usize + (arg >> 8) as usize && arg & 0xFF <= 8 => {
            let colors = (arg & 0xFF) as usize;
            let mut rtv = [std::ptr::null(); 8];
            for (slot, &r) in rtv.iter_mut().zip(&p[..colors]) {
                *slot = r as *const Res;
            }
            let dsv = p.get(colors).map_or(std::ptr::null(), |&r| r as *const Res);
            let changed = rec.n_rtv != colors || rec.rtv != rtv || !std::ptr::eq(rec.dsv, dsv);
            rec.mark(changed, D_TARGETS);
            if changed {
                // The next draw renders into the new targets.
                end_rendering(rec);
                (rec.rtv, rec.n_rtv, rec.dsv) = (rtv, colors, dsv);
            }
        }
        (C_CLEAR_COLOR, &[res, rg, ba]) => copy::clear(rec, res as *const Res, |rec, t| {
            // The image is in `GENERAL` with `TRANSFER_DST` usage: mip 0, every layer.
            rec.ops.put(OP_CLEAR_COLOR, 0, &[t.image.image.as_raw(), rg, ba, u64::from(t.image.desc.layers)]);
            true
        })?,
        (C_CLEAR_DEPTH, &[res, value]) => copy::clear(rec, res as *const Res, |rec, t| {
            // `D3D12_CLEAR_FLAG_DEPTH`; a depth image in `GENERAL` with `TRANSFER_DST` usage.
            if arg & 1 == 0 {
                return false;
            }
            rec.ops.put(OP_CLEAR_DEPTH, 0, &[t.image.image.as_raw(), value, u64::from(t.image.desc.layers)]);
            true
        })?,
        _ => return Err(E_INVALIDARG),
    }
    Ok(())
}

/// Replays the recorded calls `w` into `rec`, up to the first refusal. The recording first grows to hold what the
/// stretch can add ([`STRETCH`]): a no-op unless a recording of this list ran this long before, so the steady state
/// allocates nothing; past [`RecordCaps::MAX`], or when the host cannot allocate the growth, the list is refused whole
/// (`E_OUTOFMEMORY`, counted at execution).
pub(super) fn replay(l: &List, rec: &mut Rec, w: &[u64]) {
    let Ok(caps) = rec.rl.grow(STRETCH) else { return rec.fail(E_OUTOFMEMORY) };
    let more = (caps.descs as usize).saturating_sub(rec.desc_heap.len());
    if rec.desc_heap.capacity() < caps.descs as usize && rec.desc_heap.try_reserve_exact(more).is_err() {
        return rec.fail(E_OUTOFMEMORY);
    }
    let mut at = 0;
    while rec.error == S_OK && at < w.len() {
        let Some((code, arg, p, next)) = ops::op(w, at) else { return rec.fail(E_FAIL) };
        at = next;
        if let Err(hr) = call(l, rec, code, arg, p) {
            rec.fail(hr);
        }
    }
    // A host op that did not fit: the recording is incomplete.
    if rec.ops.full() {
        rec.fail(E_OUTOFMEMORY);
    }
}

/// Ends a replayed recording (what `Close` ends): the open rendering instance, the host-domain barrier of a list that
/// wrote READBACK (an `H` buffer destination), and the list's counters, once per replay (spec 21 R2).
pub(super) fn finish(l: &List, rec: &mut Rec) {
    end_rendering(rec);
    // SAFETY: resources a list touches stay alive until it completes (PC rule).
    if rec.ext.iter().any(|e| e.write && unsafe { e.res.as_ref() }.is_some_and(|r| r.texture().is_none())) {
        rec.ops.put(OP_BARRIER, 1, &[]);
    }
    if rec.ops.full() {
        rec.fail(E_OUTOFMEMORY);
    }
    let s = &l.rt.stats;
    for (c, v) in [(&s.commands, rec.draws), (&s.binds_elided, rec.elided), (&s.draws_repeated, rec.repeats)] {
        if v > 0 {
            c.fetch_add(v, Ordering::Relaxed);
        }
    }
    (rec.draws, rec.elided, rec.repeats) = (0, 0, 0);
}

/// Direct mode: ends the list's current command buffer, if any, and begins the next one of its allocator. False
/// (the list fails) when a buffer cannot be ended or taken.
fn next_buffer(l: &List, rec: &mut Rec) -> bool {
    let ended = end_buffer(l, rec);
    let Some(cb) = rec.allocator().and_then(Allocator::take) else { return false };
    rec.cbs.push(cb);
    rec.enc.switch(&l.rt, cb);
    ended
}

/// Direct mode: ends the list's current command buffer outside rendering (true when there is none).
pub(super) fn end_buffer(l: &List, rec: &mut Rec) -> bool {
    rec.enc.outside(&l.rt);
    let cb = rec.enc.cb();
    rec.enc.switch(&l.rt, vk::CommandBuffer::null());
    // SAFETY: a buffer of the list's allocator that this thread began and records, outside rendering.
    cb == vk::CommandBuffer::null() || unsafe { l.rt.dev.device.end_command_buffer(cb) }.is_ok()
}

/// Direct mode (spec 21 R6): encodes the host ops replayed since the last call into the list's own command buffers,
/// one per segment, on the recording thread, and empties them.
pub(super) fn encode_own(l: &List, rec: &mut Rec) {
    let mut at = (rec.error == S_OK).then_some(0);
    if at.is_some() && rec.cbs.is_empty() && !next_buffer(l, rec) {
        rec.fail(E_OUTOFMEMORY);
        at = None;
    }
    while let Some(from) = at {
        at = match rec.enc.segment(&l.rt, rec.ops.words(), from) {
            // A cut: the next segment records into the next buffer.
            Ok(Some(next)) if next_buffer(l, rec) => Some(next),
            Ok(Some(_)) => {
                rec.fail(E_OUTOFMEMORY);
                None
            }
            Ok(None) => None,
            Err(Malformed) => {
                rec.fail(E_FAIL);
                None
            }
        };
    }
    rec.ops.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list that rebinds ten textures in turn over 1,000 draws (`guest3`'s R1 list) notes ten resources.
    #[test]
    fn ext_cycle_is_deduplicated() {
        let mut ext = Vec::new();
        for k in 0..1000_usize {
            assert!(add_ext(&mut ext, std::ptr::without_provenance(64 * (1 + k % 10)), false));
        }
        assert_eq!(ext.len(), 10);
    }
}
