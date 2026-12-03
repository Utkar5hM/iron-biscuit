//! Command allocators and thread-direct command lists (spec 19 D1 to D3, C5, C6; spec 21 R2 to R4).
//!
//! A guest call records on the calling thread straight into a host `VkCommandBuffer` from its allocator's pool and
//! into the list's preallocated [`RecordList`]: no marshalling, no lock, no allocation once warm (command buffers
//! are reused after the allocator's `Reset`). Setters only store state and set dirty bits; a draw or dispatch flushes
//! what changed: it resolves the changed root arguments through the slot tables (heap backend: pushed host slot
//! indices; push backend: pushed descriptors), translates root CBV and vertex buffer addresses to device addresses,
//! records the guest ranges the command touches, starts a new host segment when the record reports an aliased run
//! (D3), and pushes only the changed bytes. A draw whose state did not change records nothing but the driver call. A
//! refused command puts the list in an error state that `Close` returns; nothing partial is ever executed.
//!
//! Exclusivity: one thread records per allocator and per list ([A] PC rules). `Reset` claims the list by compare-and-swap
//! until `Close`; a recording call does one state load. A refused claim is an error or counted, never a wait.

use crate::com::{
    Com, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, Guid, Hresult, IID_COMMAND_LIST, IID_GRAPHICS_COMMAND_LIST, Interface, S_OK,
    child_iids,
};
use crate::descriptors::{Desc, Heap, INCREMENT, TYPE_SAMPLER};
use crate::pso::{Pso, RootData, Targets, Used};
use crate::queue::{Grave, bury};
use crate::rootsig::VERTEX_SLOTS;
use crate::rt::{Descriptors, HostRange, Runtime, Section, Stats};
use crate::resource::Res;
use ash::vk;
use biscuit_frame::record::{RecordCaps, RecordList};
use biscuit_frame::slots::GuestDesc;
use biscuit_frame::track::{DrawError, Use};
use biscuit_gpu::constants::PushTarget;
use biscuit_gpu::heap::root::{RootParam, RootSlot};
use biscuit_gpu::heap::{MAX_PUSH_WRITES, PushInfo, PushWrite};
use biscuit_gpu::{DescKind, GuestQueue, PipelineState};
use biscuit_mem::timeline::{Point, QueueId};
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

mod alloc;
mod copy;
pub use alloc::{ALLOC_BUFFERS, Allocator, create_allocator};
pub use copy::CopyLocation;
use copy::{clear_color, clear_depth, copy_buffer, copy_texture};

/// Most image and `H` uses one list records (beyond them the list is `E_OUTOFMEMORY`).
pub const MAX_EXT: usize = 512;
/// Most distinct descriptor heaps one list binds.
pub const MAX_LIST_HEAPS: usize = 16;
/// Most guest ranges one command reads or writes through its pipeline (descriptors, root CBVs, vertex slots).
const MAX_USES: usize = 96;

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

/// List states (spec 21 R2): a list records between `Reset` and `Close`; `HELD` while `Reset`, `Close` or the owner
/// (`ExecuteCommandLists`) works on it.
const CLOSED: u8 = 0;
const RECORDING: u8 = 1;
const HELD: u8 = 2;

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

/// A list's recorded state.
pub struct Rec {
    alloc: *const Com<Allocator>,
    /// The recorded guest ranges and descriptor uses.
    pub rl: RecordList,
    /// Host segments in order.
    pub segs: Vec<vk::CommandBuffer>,
    /// First item index of each segment.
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
    /// `Close` succeeded.
    pub closed: bool,
    /// The allocator's generation when recording began (a later allocator `Reset` refuses the list).
    pub generation: u64,
    cb: vk::CommandBuffer,
    rendering: bool,
    /// The next rendering instance needs to order attachment loads after earlier stores.
    ended: bool,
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
    /// Counters folded into [`Stats`] at `Close` (spec 21 R2).
    draws: u64,
    elided: u64,
    repeats: u64,
}

impl Rec {
    fn new() -> Self {
        let caps = RecordCaps::DEFAULT;
        Self {
            alloc: std::ptr::null(),
            rl: RecordList::with_caps(caps),
            // One allocator buffer per segment: never more than `ALLOC_BUFFERS`, so these never grow.
            segs: Vec::with_capacity(ALLOC_BUFFERS as usize),
            heads: Vec::with_capacity(ALLOC_BUFFERS as usize),
            ext: Vec::with_capacity(MAX_EXT),
            desc_heap: Vec::with_capacity(caps.descs as usize),
            heaps: [std::ptr::null(); MAX_LIST_HEAPS],
            n_heaps: 0,
            error: S_OK,
            closed: false,
            generation: 0,
            cb: vk::CommandBuffer::null(),
            rendering: false,
            ended: true,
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

    /// Clears everything recorded, keeping every buffer's capacity (the allocator is kept).
    fn clear(&mut self) {
        self.rl.clear();
        self.segs.clear();
        self.heads.clear();
        self.ext.clear();
        self.desc_heap.clear();
        self.heaps = [std::ptr::null(); MAX_LIST_HEAPS];
        self.n_heaps = 0;
        self.error = S_OK;
        self.closed = false;
        self.cb = vk::CommandBuffer::null();
        self.rendering = false;
        self.ended = true;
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
    }

    /// The allocator this recording used.
    pub fn allocator(&self) -> Option<&Allocator> {
        // SAFETY: the list holds a reference on its allocator from `Reset` until the next `Reset` or its release.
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

    /// Drops the list's allocator reference, and its recording claim while it holds one: `Close` already gave the
    /// claim back, and another list may hold it now.
    fn drop_alloc(&mut self) {
        let a = std::mem::replace(&mut self.alloc, std::ptr::null());
        // SAFETY: the list's own reference.
        if let Some(a) = unsafe { a.as_ref() } {
            if !self.closed {
                a.body.recording.store(false, Ordering::Release);
            }
            // SAFETY: we own that reference and drop it here.
            unsafe { a.release() };
        }
    }
}

/// `ID3D12GraphicsCommandList`.
pub struct List {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// List type.
    pub kind: GuestQueue,
    state: AtomicU8,
    rec: UnsafeCell<Rec>,
    /// The latest execution of the current recording, packed `queue << 56 | value` (0: none).
    exec: AtomicU64,
}

// SAFETY: `rec` is reached only by the thread that moved `state` to `RECORDING` (`Reset`, then recording calls until
// `Close`, one thread at a time per PC rules) or to `HELD` (`Close`, `Reset`, the owner's claim).
unsafe impl Sync for List {}
// SAFETY: the raw pointers in `rec` name COM objects the guest keeps alive across threads (PC free-threading); the
// list owns no thread-affine state.
unsafe impl Send for List {}

impl List {
    /// Claims the recorded state of a closed list for the owner at execute time; `None` while a thread records or
    /// resets it. `Reset` and `Close` racing the execution are refused, and recording calls dropped, until
    /// [`List::unclaim`].
    ///
    /// # Safety
    /// The caller holds the owner lock and calls [`List::unclaim`] once it no longer reads the returned state.
    pub unsafe fn claim(&self) -> Option<&Rec> {
        // SAFETY: the claim gives exclusive access until `unclaim`.
        self.hold(CLOSED).then(|| unsafe { &*self.rec.get() })
    }

    /// Ends a [`List::claim`].
    pub fn unclaim(&self) {
        self.state.store(CLOSED, Ordering::Release);
    }

    fn hold(&self, from: u8) -> bool {
        self.state.compare_exchange(from, HELD, Ordering::Acquire, Ordering::Relaxed).is_ok()
    }

    /// Owner: the point of the current recording's latest execution (value 0: never executed).
    pub fn last_exec(&self) -> Point {
        let v = self.exec.load(Ordering::Acquire);
        Point { queue: QueueId::new((v >> 56) as u8).unwrap_or(QueueId::MAIN), value: v & ((1 << 56) - 1) }
    }

    /// Owner: records that the current recording was submitted at `p`.
    pub fn executed(&self, p: Point) {
        self.exec.store(u64::from(p.queue.index() as u8) << 56 | p.value, Ordering::Release);
    }
}

impl Interface for List {
    const NAME: &'static str = "ID3D12GraphicsCommandList";
    const TRAP: usize = 3;
    const IIDS: &'static [Guid] = child_iids!(IID_COMMAND_LIST, IID_GRAPHICS_COMMAND_LIST);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        let set: [(usize, usize); 26] = [
            (9, close as *const () as usize),
            (10, reset as *const () as usize),
            (12, draw as *const () as usize),
            (13, draw_indexed as *const () as usize),
            (14, dispatch as *const () as usize),
            (15, copy_buffer as *const () as usize),
            (16, copy_texture as *const () as usize),
            (20, set_topology as *const () as usize),
            (21, set_viewports as *const () as usize),
            (22, set_scissors as *const () as usize),
            (25, set_pso as *const () as usize),
            (26, barrier as *const () as usize),
            (28, set_heaps as *const () as usize),
            (29, set_compute_root as *const () as usize),
            (30, set_graphics_root as *const () as usize),
            (31, compute_table as *const () as usize),
            (32, graphics_table as *const () as usize),
            (35, compute_constants as *const () as usize),
            (36, graphics_constants as *const () as usize),
            (37, compute_cbv as *const () as usize),
            (38, graphics_cbv as *const () as usize),
            (43, set_index_buffer as *const () as usize),
            (44, set_vertex_buffers as *const () as usize),
            (46, set_targets as *const () as usize),
            (47, clear_depth as *const () as usize),
            (48, clear_color as *const () as usize),
        ];
        crate::com::build::<Self, 3>(&V, 60, &set)
    }
    fn last_release(obj: Box<Com<Self>>) {
        let rt = obj.body.rt.clone();
        bury(&rt, Grave::List(obj));
    }
}

impl Drop for List {
    fn drop(&mut self) {
        self.rec.get_mut().drop_alloc();
    }
}

/// Runs `f` on the recording of the list behind `this` (skipped once the list holds an error or is not recording).
/// One state load: the recording claim was taken at `Reset` and is held until `Close` (spec 21 R2).
///
/// # Safety
/// `this` is a COM pointer the guest received from this frontend.
unsafe fn with(this: *mut c_void, f: impl FnOnce(&List, &mut Rec)) {
    // SAFETY: caller contract.
    let Some(l) = (unsafe { Com::<List>::from(this) }) else { return };
    let l = &l.body;
    match l.state.load(Ordering::Acquire) {
        RECORDING => {}
        HELD => return Stats::bump(&l.rt.stats.refused_calls),
        _ => return Stats::bump(&l.rt.stats.calls_skipped),
    }
    // SAFETY: the recording claim gives this thread exclusive access (one recording thread per list, PC rule).
    let rec = unsafe { &mut *l.rec.get() };
    if rec.error == S_OK {
        let _recording = Section::enter(Section::RECORD, &l.rt.stats);
        f(l, rec);
    } else {
        Stats::bump(&l.rt.stats.calls_skipped);
    }
}

/// Starts a fresh recording on `alloc` with initial pipeline `pso` (`CreateCommandList`, `Reset`).
fn begin(l: &List, rec: &mut Rec, alloc: *mut c_void, pso: *mut c_void) -> Hresult {
    // SAFETY: COM contract: `alloc` is null or an allocator pointer.
    let Some(a) = (unsafe { Com::<Allocator>::from(alloc) }) else { return E_INVALIDARG };
    if a.body.kind != l.kind {
        return E_INVALIDARG;
    }
    if a.body.recording.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        return E_INVALIDARG;
    }
    let Some(cb) = a.body.take() else {
        a.body.recording.store(false, Ordering::Release);
        return E_OUTOFMEMORY;
    };
    a.add_ref();
    rec.drop_alloc();
    rec.clear();
    rec.alloc = std::ptr::from_ref(a);
    rec.generation = a.body.generation();
    l.exec.store(0, Ordering::Release);
    // SAFETY: COM contract: null or a pipeline pointer.
    rec.pso = unsafe { Com::<Pso>::from(pso) }.map_or(std::ptr::null(), std::ptr::from_ref);
    start_segment(rec, cb, 0);
    S_OK
}

/// `CreateCommandList` body: a list in the recording state.
pub fn create_list(rt: &Arc<Runtime>, kind: GuestQueue, alloc: *mut c_void, pso: *mut c_void) -> Result<*mut c_void, Hresult> {
    let list = List { rt: rt.clone(), kind, state: AtomicU8::new(HELD), rec: UnsafeCell::new(Rec::new()), exec: AtomicU64::new(0) };
    let obj = Com::create(list);
    // SAFETY: just created, not shared yet.
    let Some(l) = (unsafe { Com::<List>::from(obj) }) else { return Err(E_INVALIDARG) };
    // SAFETY: not shared yet: this thread has exclusive access.
    let hr = begin(&l.body, unsafe { &mut *l.body.rec.get() }, alloc, pso);
    if hr != S_OK {
        // SAFETY: the creation reference.
        unsafe { l.release() };
        return Err(hr);
    }
    l.body.state.store(RECORDING, Ordering::Release);
    Ok(obj)
}

const ALL_MEMORY: vk::MemoryBarrier2<'static> = vk::MemoryBarrier2 {
    s_type: vk::StructureType::MEMORY_BARRIER_2,
    p_next: std::ptr::null(),
    src_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
    src_access_mask: vk::AccessFlags2::MEMORY_WRITE,
    dst_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
    dst_access_mask: vk::AccessFlags2::from_raw(vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw()),
    _marker: std::marker::PhantomData,
};

/// Device writes made available and visible to the host domain: a host wait on the list's signal then sees the
/// READBACK bytes ([A] Vulkan 1.4: a fence or semaphore host wait alone does not make device writes visible to the
/// host; a dependency with destination `HOST` / `HOST_READ` is required).
const TO_HOST: vk::MemoryBarrier2<'static> = vk::MemoryBarrier2 {
    dst_stage_mask: vk::PipelineStageFlags2::HOST,
    dst_access_mask: vk::AccessFlags2::HOST_READ,
    ..ALL_MEMORY
};

/// A global memory barrier (outside any rendering).
fn memory_barrier(l: &List, cb: vk::CommandBuffer) {
    let b = [ALL_MEMORY];
    // SAFETY: `cb` is recording on this thread, outside a render pass instance (callers end rendering first).
    unsafe { l.rt.dev.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

/// Makes `cb` the current segment, starting at item `head`: every bound state is emitted again before its next use.
fn start_segment(rec: &mut Rec, cb: vk::CommandBuffer, head: u32) {
    rec.cb = cb;
    rec.segs.push(cb);
    rec.heads.push(head);
    rec.bound = [vk::Pipeline::null(); 2];
    rec.heaps_bound = false;
    rec.pushed = 2;
    rec.gfx.touch();
    rec.cmp.touch();
    rec.dirty |= D_VIEWPORT | D_SCISSOR | D_IB_BIND;
}

fn end_rendering(l: &List, rec: &mut Rec) {
    if rec.rendering {
        // SAFETY: a render pass instance begun on this buffer by `ensure_rendering`.
        unsafe { l.rt.dev.device.cmd_end_rendering(rec.cb) };
        rec.rendering = false;
        rec.ended = true;
    }
}

/// Ends the current segment and starts the next at item `head` (spec 19 D3: an aliased command).
fn cut(l: &List, rec: &mut Rec, head: u32) -> bool {
    let Some(cb) = rec.allocator().and_then(Allocator::take) else { return false };
    end_rendering(l, rec);
    // SAFETY: the current buffer is recording, outside rendering.
    let ended = unsafe { l.rt.dev.device.end_command_buffer(rec.cb) }.is_ok();
    start_segment(rec, cb, head);
    ended
}

/// Begins dynamic rendering on the bound targets (loading what is there) unless already inside it.
fn ensure_rendering(l: &List, rec: &mut Rec) -> bool {
    if rec.rendering {
        return true;
    }
    let mut colors = [vk::RenderingAttachmentInfo::default(); 8];
    let mut extent: Option<vk::Extent2D> = None;
    let mut fit = |e: vk::Extent2D| extent = Some(extent.map_or(e, |x| vk::Extent2D { width: x.width.min(e.width), height: x.height.min(e.height) }));
    for (c, &r) in colors.iter_mut().zip(&rec.rtv[..rec.n_rtv]) {
        // SAFETY: render target views point at live resources (guest contract).
        let Some(t) = (unsafe { r.as_ref() }).and_then(Res::texture) else { return false };
        *c = vk::RenderingAttachmentInfo::default()
            .image_view(t.image.view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        fit(t.extent);
    }
    // SAFETY: as above.
    let depth = match unsafe { rec.dsv.as_ref() }.and_then(Res::texture) {
        Some(t) => {
            fit(t.extent);
            Some(
                vk::RenderingAttachmentInfo::default()
                    .image_view(t.image.view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE),
            )
        }
        None => None,
    };
    let Some(extent) = extent else { return false };
    if std::mem::take(&mut rec.ended) {
        // Dynamic rendering has no implicit dependency between instances ([A] Vulkan 1.4). Order attachment stores
        // from an earlier list or segment before the loads of this instance, using only the bound attachment stages.
        let mut b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE); 2];
        let fragment_tests = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        let ds = vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
        b[1] = vk::MemoryBarrier2::default()
            .src_stage_mask(fragment_tests)
            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_stage_mask(fragment_tests)
            .dst_access_mask(ds);
        let b = match (rec.n_rtv > 0, depth.is_some()) {
            (true, true) => &b[..],
            (true, false) => &b[..1],
            (false, _) => &b[1..],
        };
        // SAFETY: recording outside rendering.
        unsafe { l.rt.dev.device.cmd_pipeline_barrier2(rec.cb, &vk::DependencyInfo::default().memory_barriers(b)) };
    }
    let mut info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
        .layer_count(1)
        .color_attachments(&colors[..rec.n_rtv]);
    if let Some(d) = depth.as_ref() {
        info = info.depth_attachment(d);
    }
    // SAFETY: recording outside rendering; every view is a live single-mip 2D attachment view in `GENERAL`.
    unsafe { l.rt.dev.device.cmd_begin_rendering(rec.cb, &info) };
    rec.rendering = true;
    true
}

fn add_ext(ext: &mut Vec<Ext>, res: *const Res, write: bool) -> bool {
    if let Some(e) = ext.iter_mut().rev().take(8).find(|e| std::ptr::eq(e.res, res)) {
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
            bind.descs[k] = None;
            if let (Some(slots), Some(at)) = (slots, u.push_offset) {
                let (gd, slot) = snap.also.ok_or(E_INVALIDARG)?;
                let host_index = (slots.slot_offset_of(slot) / heap.stride.max(1)) as u32;
                let hi = heap_slot(heaps, n_heaps, heap).ok_or(E_OUTOFMEMORY)?;
                bind.descs[k] = Some((gd, hi));
                bind.store(at as usize, &host_index.to_le_bytes())?;
            }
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
        for &(gd, hi) in bind.descs[..nd].iter().flatten() {
            if rl.desc(gd).is_err() {
                rl.drop_pending_descs();
                desc_heap.truncate(rl.descs().len());
                return Err(E_OUTOFMEMORY);
            }
            desc_heap.push(hi);
        }
    }
    let mut n = bind.n_packed;
    if let Some(u) = ib {
        bind.packed[n] = u;
        n += 1;
    }
    let r = rl.record(&bind.packed[..n], &l.rt.aliases);
    recorded(l, rec, r)
}

/// Records one command's guest ranges; starts a segment when it is aliased.
fn record_uses(l: &List, rec: &mut Rec, uses: &[Use]) -> Result<(), Hresult> {
    let r = rec.rl.record(uses, &l.rt.aliases);
    recorded(l, rec, r)
}

fn recorded(l: &List, rec: &mut Rec, r: Result<u32, DrawError>) -> Result<(), Hresult> {
    rec.repeat = None;
    match r {
        Ok(item) => {
            if rec.rl.is_cut(item) && rec.heads.last() != Some(&item) && !cut(l, rec, item) {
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

/// Emits what changed for the bind point: heaps, pipeline, push bytes, pushed descriptors.
fn emit(l: &List, rec: &mut Rec, compute: bool) -> Result<(), Hresult> {
    let d = &l.rt.dev.device;
    let (point, stages) = if compute {
        (vk::PipelineBindPoint::COMPUTE, vk::ShaderStageFlags::COMPUTE)
    } else {
        (vk::PipelineBindPoint::GRAPHICS, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
    };
    let cb = rec.cb;
    let slot = usize::from(compute);
    let bind = if compute { &mut rec.cmp } else { &mut rec.gfx };
    match &l.rt.desc {
        Descriptors::Heap(h) => {
            // A pipeline that reads no descriptor needs no heap; the heaps stay bound for the rest of the segment.
            // SAFETY: `flush_pso` checked the pipeline.
            if !rec.heaps_bound && unsafe { (*bind.pso).body.used.get() }.is_some_and(|u| !u.descs.is_empty()) {
                // SAFETY: `cb` is a recording primary buffer of this device.
                unsafe { h.bind(cb) };
                rec.heaps_bound = true;
            }
        }
        Descriptors::Push(_) => {}
    }
    if rec.bound[slot] != bind.pipeline {
        // SAFETY: recording; a ready pipeline of this device.
        unsafe { d.cmd_bind_pipeline(cb, point, bind.pipeline) };
        rec.bound[slot] = bind.pipeline;
    }
    // Push bytes are command buffer state: after the other bind point pushed, this one pushes everything again.
    if rec.pushed != slot {
        bind.touch();
        rec.pushed = slot;
    }
    let (lo, hi) = (bind.push_lo as usize, bind.push_hi.min(bind.push_bytes) as usize);
    let bytes = bind.push.get(lo..hi).unwrap_or_default();
    match &l.rt.desc {
        Descriptors::Heap(h) => {
            if !bytes.is_empty() {
                // SAFETY: recording; the root layout keeps `push_bytes` within `maxPushDataSize`.
                unsafe { h.push_data(cb, lo as u32, bytes) };
            }
        }
        Descriptors::Push(p) => {
            if !bytes.is_empty() {
                // SAFETY: recording; the pipeline layout's push range covers these stages and bytes.
                unsafe { d.cmd_push_constants(cb, bind.layout, stages, lo as u32, bytes) };
            }
            if bind.writes_dirty && bind.nw > 0 {
                let target = PushTarget { bind_point: point, layout: bind.layout, set: 0, stages };
                // SAFETY: recording; set 0 of the layout is the push set declaring these bindings.
                unsafe { p.push_writes(cb, &target, &bind.writes[..bind.nw]) }.map_err(|_| E_INVALIDARG)?;
            }
        }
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

/// The draw-time flush (spec 21 R3): only the dirty state, in a fixed order, then `f`. A draw whose state did not
/// change since the previous draw repeats it: one driver call, nothing resolved or recorded (R4).
fn draw_with(l: &List, rec: &mut Rec, indexed: bool, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) {
    let ib_bits = if indexed { D_IB | D_IB_BIND } else { 0 };
    let same = rec.repeat == Some(indexed) && rec.rendering && rec.dirty & (D_DRAW | ib_bits) == 0 && rec.gfx.dirty == 0;
    if same && rec.gfx.push_lo >= rec.gfx.push_hi {
        rec.repeats += 1;
    } else if let Err(hr) = flush_draw(l, rec, indexed) {
        return rec.fail(hr);
    }
    f(&l.rt.dev.device, rec.cb);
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
    if !ensure_rendering(l, rec) {
        return Err(E_INVALIDARG);
    }
    let d = &l.rt.dev.device;
    if rec.dirty & D_VIEWPORT != 0 {
        if let Some([x, y, w, h, min, max]) = rec.viewport {
            // Flipped (negative height, Vulkan 1.1 core): the guest's y-up clip space and winding.
            let v = vk::Viewport { x, y: y + h, width: w, height: -h, min_depth: min, max_depth: max };
            // SAFETY: recording; viewport is dynamic in every pipeline of the compiler.
            unsafe { d.cmd_set_viewport(rec.cb, 0, &[v]) };
        }
    }
    if rec.dirty & D_SCISSOR != 0 {
        if let Some(s) = rec.scissor {
            // SAFETY: recording; scissor is dynamic in every pipeline of the compiler.
            unsafe { d.cmd_set_scissor(rec.cb, 0, &[s]) };
        }
    }
    emit(l, rec, false)?;
    if let (true, Some((h, ty, _))) = (indexed && rec.dirty & D_IB_BIND != 0, rec.ib_host) {
        // SAFETY: recording; the buffer holds the guest's index range.
        unsafe { d.cmd_bind_index_buffer(rec.cb, h.buffer, h.offset, ty) };
        rec.dirty &= !D_IB_BIND;
    }
    rec.dirty &= !D_DRAW;
    // A command that started a segment is not repeated: a repeat would share its execute-time barrier.
    if !rec.rl.is_cut(rec.rl.len() as u32 - 1) {
        rec.repeat = Some(indexed);
    }
    Ok(())
}

unsafe extern "system" fn draw(this: *mut c_void, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    let f = |l: &List, rec: &mut Rec| {
        // SAFETY: recording inside rendering with a graphics pipeline bound.
        draw_with(l, rec, false, |d, cb| unsafe { d.cmd_draw(cb, vertices, instances, first, first_instance) });
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn draw_indexed(this: *mut c_void, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    let f = |l: &List, rec: &mut Rec| {
        // SAFETY: recording inside rendering with a graphics pipeline and an index buffer bound.
        draw_with(l, rec, true, |d, cb| unsafe { d.cmd_draw_indexed(cb, indices, instances, first, base, first_instance) });
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    let f = |l: &List, rec: &mut Rec| {
        let mut run = || {
            if l.kind == GuestQueue::Copy {
                return Err(E_INVALIDARG);
            }
            flush_pso(l, rec, true)?;
            resolve(l, rec, true)?;
            record(l, rec, true, None)?;
            end_rendering(l, rec);
            emit(l, rec, true)?;
            // SAFETY: recording outside rendering with a compute pipeline bound.
            unsafe { l.rt.dev.device.cmd_dispatch(rec.cb, x, y, z) };
            rec.draws += 1;
            Ok(())
        };
        if let Err(hr) = run() {
            rec.fail(hr);
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn set_topology(this: *mut c_void, t: u32) {
    // SAFETY: COM contract.
    unsafe {
        with(this, |_, rec| {
            rec.mark(rec.topology != t, D_TOPOLOGY);
            rec.topology = t;
        })
    };
}

unsafe extern "system" fn set_viewports(this: *mut c_void, n: u32, v: *const [f32; 6]) {
    let f = |_: &List, rec: &mut Rec| {
        // SAFETY: `n` readable viewports (COM contract).
        match (n, unsafe { v.as_ref() }) {
            (0, _) => {}
            (1, Some(&v)) => {
                rec.mark(rec.viewport != Some(v), D_VIEWPORT);
                rec.viewport = Some(v);
            }
            _ => rec.fail(E_INVALIDARG),
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn set_scissors(this: *mut c_void, n: u32, r: *const [i32; 4]) {
    let f = |_: &List, rec: &mut Rec| {
        // SAFETY: `n` readable rectangles (COM contract).
        match (n, unsafe { r.as_ref() }) {
            (0, _) => {}
            (1, Some(&[left, top, right, bottom])) if right >= left && bottom >= top => {
                // Vulkan needs a non-negative origin; the part left of or above 0 lies outside every target anyway.
                let (x, y) = (left.max(0), top.max(0));
                let extent = vk::Extent2D { width: right.max(x).abs_diff(x), height: bottom.max(y).abs_diff(y) };
                let s = Some(vk::Rect2D { offset: vk::Offset2D { x, y }, extent });
                rec.mark(rec.scissor != s, D_SCISSOR);
                rec.scissor = s;
            }
            _ => rec.fail(E_INVALIDARG),
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn set_pso(this: *mut c_void, pso: *mut c_void) {
    let f = |_: &List, rec: &mut Rec| {
        // SAFETY: COM contract.
        match unsafe { Com::<Pso>::from(pso) } {
            Some(p) => {
                let p = std::ptr::from_ref(p);
                rec.mark(rec.pso != p, D_PSO);
                rec.pso = p;
            }
            None => rec.fail(E_INVALIDARG),
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn barrier(this: *mut c_void, n: u32, _barriers: *const c_void) {
    let f = |l: &List, rec: &mut Rec| {
        if n == 0 {
            return;
        }
        if !rec.rl.barrier() {
            return rec.fail(E_OUTOFMEMORY);
        }
        rec.repeat = None;
        end_rendering(l, rec);
        memory_barrier(l, rec.cb);
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn set_heaps(this: *mut c_void, n: u32, heaps: *const *mut c_void) {
    let f = |_: &List, rec: &mut Rec| {
        // At most one heap of each shader-visible type [A] PC; a null array with a count is refused, never read.
        if n > 2 || (n > 0 && heaps.is_null()) {
            return rec.fail(E_INVALIDARG);
        }
        let old = rec.cur_heaps;
        for i in 0..n as usize {
            // SAFETY: `n` readable heap pointers (COM contract).
            match unsafe { Com::<Heap>::from(*heaps.add(i)) } {
                Some(h) if h.body.slots.is_some() => rec.cur_heaps[usize::from(h.body.ty == TYPE_SAMPLER)] = std::ptr::from_ref(&h.body),
                _ => return rec.fail(E_INVALIDARG),
            }
        }
        // Tables resolve against the bound heaps: every table is resolved again.
        if rec.cur_heaps == old {
            rec.elided += 1;
        } else {
            rec.gfx.dirty = u64::MAX;
            rec.cmp.dirty = u64::MAX;
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

/// # Safety
/// COM contract: `this` and `rs` are the guest's pointers.
unsafe fn set_root(this: *mut c_void, rs: *mut c_void, compute: bool) {
    let f = |_: &List, rec: &mut Rec| {
        // SAFETY: COM contract.
        match unsafe { Com::<crate::pso::RootSig>::from(rs) } {
            Some(r) => {
                // The same signature again keeps its arguments; another one leaves them all unset ([A] PC).
                let root = Arc::as_ptr(&r.body.data);
                let b = if compute { &mut rec.cmp } else { &mut rec.gfx };
                if std::ptr::eq(b.root, root) {
                    rec.elided += 1;
                } else {
                    b.rebind(root);
                }
            }
            None => rec.fail(E_INVALIDARG),
        }
    };
    // SAFETY: caller contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn set_compute_root(this: *mut c_void, rs: *mut c_void) {
    // SAFETY: COM contract.
    unsafe { set_root(this, rs, true) };
}

unsafe extern "system" fn set_graphics_root(this: *mut c_void, rs: *mut c_void) {
    // SAFETY: COM contract.
    unsafe { set_root(this, rs, false) };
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

/// # Safety
/// COM contract.
unsafe fn set_table(this: *mut c_void, p: u32, handle: u64, compute: bool) {
    // SAFETY: caller contract.
    unsafe { with(this, |_, rec| set_arg(rec, compute, p, handle, |x| matches!(x, RootParam::Table(_)), true)) };
}

unsafe extern "system" fn compute_table(this: *mut c_void, p: u32, handle: u64) {
    // SAFETY: COM contract.
    unsafe { set_table(this, p, handle, true) };
}

unsafe extern "system" fn graphics_table(this: *mut c_void, p: u32, handle: u64) {
    // SAFETY: COM contract.
    unsafe { set_table(this, p, handle, false) };
}

/// # Safety
/// COM contract: `src` holds `n` readable dwords.
unsafe fn set_constants(this: *mut c_void, p: u32, n: u32, src: *const u32, dst: u32, compute: bool) {
    let f = |_: &List, rec: &mut Rec| {
        let b = if compute { &mut rec.cmp } else { &mut rec.gfx };
        // SAFETY: the guest keeps a bound root signature alive while recording (PC rule).
        let slot = unsafe { b.root.as_ref() }.and_then(|r| r.layout.entry(p, 0)).map(|e| e.slot);
        let (Some(RootSlot::Constants { push_offset, dwords }), false) = (slot, src.is_null()) else {
            return rec.fail(E_INVALIDARG);
        };
        // `dst + n <= dwords` and the root layout keeps `push_offset + 4 dwords` within the push bytes.
        if dst.checked_add(n).filter(|&e| e <= dwords).and_then(|e| push_offset.checked_add(4 * e)).is_none() {
            return rec.fail(E_INVALIDARG);
        }
        let mut changed = false;
        for i in 0..n {
            // SAFETY: `n` readable dwords (COM contract).
            let v = unsafe { *src.add(i as usize) };
            match b.store((push_offset + 4 * (dst + i)) as usize, &v.to_le_bytes()) {
                Ok(c) => changed |= c,
                Err(hr) => return rec.fail(hr),
            }
        }
        if !changed {
            rec.elided += 1;
        }
    };
    // SAFETY: caller contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn compute_constants(this: *mut c_void, p: u32, n: u32, src: *const u32, dst: u32) {
    // SAFETY: COM contract.
    unsafe { set_constants(this, p, n, src, dst, true) };
}

unsafe extern "system" fn graphics_constants(this: *mut c_void, p: u32, n: u32, src: *const u32, dst: u32) {
    // SAFETY: COM contract.
    unsafe { set_constants(this, p, n, src, dst, false) };
}

/// # Safety
/// COM contract.
unsafe fn set_cbv(this: *mut c_void, p: u32, va: u64, compute: bool) {
    // SAFETY: caller contract.
    unsafe {
        with(this, |_, rec| {
            // Root CBV addresses are 256-byte aligned [A] PC.
            if va % 256 != 0 {
                return rec.fail(E_INVALIDARG);
            }
            set_arg(rec, compute, p, va, |x| *x == RootParam::Cbv, false);
        })
    };
}

unsafe extern "system" fn compute_cbv(this: *mut c_void, p: u32, va: u64) {
    // SAFETY: COM contract.
    unsafe { set_cbv(this, p, va, true) };
}

unsafe extern "system" fn graphics_cbv(this: *mut c_void, p: u32, va: u64) {
    // SAFETY: COM contract.
    unsafe { set_cbv(this, p, va, false) };
}

/// `D3D12_INDEX_BUFFER_VIEW` and `D3D12_VERTEX_BUFFER_VIEW` (16 bytes each).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BufferView {
    va: u64,
    size: u32,
    /// Index format, or vertex stride.
    third: u32,
}

unsafe extern "system" fn set_index_buffer(this: *mut c_void, view: *const BufferView) {
    let f = |_: &List, rec: &mut Rec| {
        // SAFETY: null or a readable view.
        let ib = match unsafe { view.as_ref() }.copied() {
            None => None,
            Some(BufferView { va, size, third: 57 }) => Some((va, u64::from(size), vk::IndexType::UINT16)),
            Some(BufferView { va, size, third: 42 }) => Some((va, u64::from(size), vk::IndexType::UINT32)),
            Some(_) => return rec.fail(E_INVALIDARG),
        };
        rec.mark(rec.ib != ib, D_IB);
        rec.ib = ib;
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn set_vertex_buffers(this: *mut c_void, start: u32, n: u32, views: *const BufferView) {
    let f = |_: &List, rec: &mut Rec| {
        if start.checked_add(n).is_none_or(|e| e > VERTEX_SLOTS) {
            return rec.fail(E_INVALIDARG);
        }
        let mut changed = false;
        for i in 0..n {
            // SAFETY: null or `n` readable views.
            let v = (!views.is_null()).then(|| unsafe { *views.add(i as usize) });
            let vb = v.map_or((0, 0), |v| (v.va, u64::from(v.size)));
            changed |= std::mem::replace(&mut rec.vbs[(start + i) as usize], vb) != vb;
        }
        rec.mark(changed, D_VB);
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

/// The view at a CPU handle.
///
/// # Safety
/// `h` is a handle of a live heap.
unsafe fn view(h: u64) -> Option<Desc> {
    // SAFETY: caller contract.
    unsafe { Heap::at(h) }.and_then(|(heap, i)| heap.record(i)).and_then(|r| r.load())
}

unsafe extern "system" fn set_targets(this: *mut c_void, n: u32, rtvs: *const u64, single: i32, dsv: *const u64) {
    let f = |l: &List, rec: &mut Rec| {
        if n > 8 || (n > 0 && rtvs.is_null()) {
            return rec.fail(E_INVALIDARG);
        }
        let mut rtv = [std::ptr::null(); 8];
        for (i, slot) in rtv.iter_mut().enumerate().take(n as usize) {
            // SAFETY: readable handles (COM contract): one base handle when `single`, else `n`.
            let h = unsafe { if single != 0 { *rtvs + i as u64 * u64::from(INCREMENT) } else { *rtvs.add(i) } };
            // SAFETY: a handle of a live heap.
            match unsafe { view(h) } {
                Some(Desc::Rtv(r)) => *slot = r,
                _ => return rec.fail(E_INVALIDARG),
            }
        }
        // SAFETY: null or a readable handle of a live heap.
        let dsv = match unsafe { dsv.as_ref() }.map(|&h| unsafe { view(h) }) {
            None => std::ptr::null(),
            Some(Some(Desc::Dsv(r))) => r,
            Some(_) => return rec.fail(E_INVALIDARG),
        };
        let changed = rec.n_rtv != n as usize || rec.rtv != rtv || !std::ptr::eq(rec.dsv, dsv);
        rec.mark(changed, D_TARGETS);
        if changed {
            // The next draw renders into the new targets.
            end_rendering(l, rec);
            (rec.rtv, rec.n_rtv, rec.dsv) = (rtv, n as usize, dsv);
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn close(this: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(l) = (unsafe { Com::<List>::from(this) }) else { return E_INVALIDARG };
    let l = &l.body;
    if !l.hold(RECORDING) {
        return E_FAIL;
    }
    // SAFETY: held.
    let rec = unsafe { &mut *l.rec.get() };
    end_rendering(l, rec);
    // A list that wrote READBACK (an `H` buffer destination) ends with the host-domain barrier.
    // SAFETY: resources a list touches stay alive while it records (PC rule).
    if rec.ext.iter().any(|e| e.write && unsafe { e.res.as_ref() }.is_some_and(|r| r.texture().is_none())) {
        let b = [TO_HOST];
        // SAFETY: the current segment is recording, outside rendering.
        unsafe { l.rt.dev.device.cmd_pipeline_barrier2(rec.cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
    }
    // SAFETY: the current segment is recording, outside rendering.
    if unsafe { l.rt.dev.device.end_command_buffer(rec.cb) }.is_err() {
        rec.fail(E_OUTOFMEMORY);
    }
    rec.closed = true;
    if let Some(a) = rec.allocator() {
        a.recording.store(false, Ordering::Release);
    }
    // The list's counters, once per recording (spec 21 R2).
    let s = &l.rt.stats;
    for (c, v) in [(&s.commands, rec.draws), (&s.binds_elided, rec.elided), (&s.draws_repeated, rec.repeats)] {
        if v > 0 {
            c.fetch_add(v, Ordering::Relaxed);
        }
    }
    let hr = rec.error;
    l.state.store(CLOSED, Ordering::Release);
    hr
}

unsafe extern "system" fn reset(this: *mut c_void, alloc: *mut c_void, pso: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(l) = (unsafe { Com::<List>::from(this) }) else { return E_INVALIDARG };
    let l = &l.body;
    // Only a closed list resets ([A] PC); the claim is held from here until `Close`.
    if !l.hold(CLOSED) {
        return E_FAIL;
    }
    // SAFETY: held.
    let hr = begin(l, unsafe { &mut *l.rec.get() }, alloc, pso);
    l.state.store(if hr == S_OK { RECORDING } else { CLOSED }, Ordering::Release);
    hr
}
