//! Command allocators and thread-direct command lists (spec 19 D1 to D3, C5, C6).
//!
//! A guest call records on the calling thread straight into a host `VkCommandBuffer` from its allocator's pool and
//! into the list's preallocated [`RecordList`]: no marshalling, no lock, no allocation once warm (command buffers
//! are reused after the allocator's `Reset`). Each draw or dispatch resolves the bound pipeline's descriptors
//! through the slot tables (heap backend: pushed host slot indices; push backend: pushed descriptors from the
//! records), translates root CBV and vertex buffer addresses to device addresses, records the guest ranges it
//! touches, and starts a new host segment when the record reports an aliased run (D3). A refused command puts the
//! list in an error state that `Close` returns; nothing partial is ever executed.
//!
//! Exclusivity: one thread records per allocator and per list ([A] PC rules). Both are enforced with a flag
//! (compare-and-swap, never a wait); a violation is `E_INVALIDARG` / counted, not undefined behaviour.

use crate::com::{
    Com, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, Guid, Hresult, IID_COMMAND_ALLOCATOR, IID_COMMAND_LIST, IID_GRAPHICS_COMMAND_LIST, IID_PAGEABLE, Interface, S_OK,
    child_iids,
};
use crate::descriptors::{Desc, Heap, INCREMENT, TYPE_SAMPLER};
use crate::pso::{Pso, RootData, Targets, Used};
use crate::queue::{Grave, bury};
use crate::rootsig::VERTEX_SLOTS;
use crate::rt::{Descriptors, HostRange, Runtime, Stats, is_depth, texel_bytes};
use crate::resource::{HEAP_READBACK, Res, Texture};
use ash::vk;
use biscuit_frame::record::{RecordCaps, RecordList};
use biscuit_frame::track::{DrawError, Use};
use biscuit_gpu::constants::PushTarget;
use biscuit_gpu::heap::root::{RootParam, RootSlot};
use biscuit_gpu::heap::{MAX_PUSH_WRITES, PushInfo, PushWrite};
use biscuit_gpu::{DescKind, GuestQueue, PipelineState};
use biscuit_mem::timeline::{MAX_QUEUES, Point, QueueId};
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Most image and `H` uses one list records (beyond them the list is `E_OUTOFMEMORY`).
pub const MAX_EXT: usize = 512;
/// Most distinct descriptor heaps one list binds.
pub const MAX_LIST_HEAPS: usize = 16;

/// A texture or `H` buffer a list touches (outside `RecordList`).
#[derive(Clone, Copy, Debug)]
pub struct Ext {
    /// The resource.
    pub res: *const Res,
    /// Written.
    pub write: bool,
}

/// `ID3D12CommandAllocator`: one command pool, its buffers, and the points of its last executions.
pub struct Allocator {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// List type.
    pub kind: GuestQueue,
    pool: vk::CommandPool,
    recording: AtomicBool,
    cbs: UnsafeCell<(Vec<vk::CommandBuffer>, Vec<vk::CommandBuffer>)>,
    /// Last submitted value per queue id that executed one of its lists (owner writes).
    pub last: [AtomicU64; MAX_QUEUES],
}

// SAFETY: `cbs` is touched only by the thread that won `recording` (list recording) or by `Reset` while nobody
// records (checked with the same flag); everything else is immutable or atomic.
unsafe impl Sync for Allocator {}

impl Allocator {
    /// A command buffer from the pool (reused after `Reset`), begun.
    fn take(&self) -> Option<vk::CommandBuffer> {
        // SAFETY: the caller is the thread that holds `recording` (see the `Sync` note).
        let (free, used) = unsafe { &mut *self.cbs.get() };
        let cb = match free.pop() {
            Some(cb) => cb,
            None => {
                let info = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
                // SAFETY: the pool is live and externally synchronized by the `recording` flag.
                unsafe { self.rt.dev.device.allocate_command_buffers(&info) }.ok()?.pop()?
            }
        };
        used.push(cb);
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: a buffer of this pool in the initial state (fresh or after a pool reset).
        unsafe { self.rt.dev.device.begin_command_buffer(cb, &begin) }.ok()?;
        Some(cb)
    }

    fn idle(&self) -> bool {
        (0..MAX_QUEUES as u8).all(|q| {
            let value = self.last[q as usize].load(Ordering::Acquire);
            QueueId::new(q).is_none_or(|queue| self.rt.completed(Point { queue, value }))
        })
    }
}

impl Interface for Allocator {
    const NAME: &'static str = "ID3D12CommandAllocator";
    const TRAP: usize = 2;
    const IIDS: &'static [Guid] = child_iids!(IID_PAGEABLE, IID_COMMAND_ALLOCATOR);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        crate::com::build::<Self, 2>(&V, 9, &[(8, alloc_reset as *const () as usize)])
    }
    fn last_release(obj: Box<Com<Self>>) {
        let rt = obj.body.rt.clone();
        bury(&rt, Grave::Allocator(obj));
    }
}

impl Drop for Allocator {
    fn drop(&mut self) {
        // The graveyard drops it once every execution retired.
        // SAFETY: no buffer of the pool is pending or recording.
        unsafe { self.rt.dev.device.destroy_command_pool(self.pool, None) };
    }
}

unsafe extern "system" fn alloc_reset(this: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(a) = (unsafe { Com::<Allocator>::from(this) }) else { return E_INVALIDARG };
    let a = &a.body;
    if a.recording.swap(true, Ordering::Acquire) {
        return E_FAIL;
    }
    let hr = if a.idle() {
        // SAFETY: no list records (flag held) and every execution completed: no buffer is pending.
        let ok = unsafe { a.rt.dev.device.reset_command_pool(a.pool, vk::CommandPoolResetFlags::empty()) }.is_ok();
        // SAFETY: flag held.
        let (free, used) = unsafe { &mut *a.cbs.get() };
        free.append(used);
        if ok { S_OK } else { E_FAIL }
    } else {
        E_FAIL
    };
    a.recording.store(false, Ordering::Release);
    hr
}

/// `CreateCommandAllocator` body.
pub fn create_allocator(rt: &Arc<Runtime>, kind: GuestQueue) -> Result<*mut c_void, Hresult> {
    let family = rt.dev.guest_queue(kind).family;
    let info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    // SAFETY: valid create info; destroyed by `Drop`.
    let pool = unsafe { rt.dev.device.create_command_pool(&info, None) }.map_err(|_| E_OUTOFMEMORY)?;
    Ok(Com::create(Allocator {
        rt: rt.clone(),
        kind,
        pool,
        recording: AtomicBool::new(false),
        cbs: UnsafeCell::new((Vec::new(), Vec::new())),
        last: Default::default(),
    }))
}

/// Root arguments of one bind point.
struct Bind {
    root: Option<Arc<RootData>>,
    tables: [u64; 64],
    cbv: [u64; 64],
    push: [u8; 256],
}

impl Bind {
    fn new() -> Self {
        Self { root: None, tables: [0; 64], cbv: [0; 64], push: [0; 256] }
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
    cb: vk::CommandBuffer,
    rendering: bool,
    gfx: Bind,
    cmp: Bind,
    pso: *const Com<Pso>,
    bound: [vk::Pipeline; 2],
    cur_heaps: [*const Heap; 2],
    vbs: [(u64, u64); VERTEX_SLOTS as usize],
    ib: Option<(u64, u64, vk::IndexType)>,
    rtv: [*const Res; 8],
    n_rtv: usize,
    dsv: *const Res,
    viewport: Option<vk::Viewport>,
    scissor: Option<vk::Rect2D>,
    topology: u32,
}

impl Rec {
    fn new() -> Self {
        let caps = RecordCaps::DEFAULT;
        Self {
            alloc: std::ptr::null(),
            rl: RecordList::with_caps(caps),
            segs: Vec::with_capacity(caps.cuts as usize + 1),
            heads: Vec::with_capacity(caps.cuts as usize + 1),
            ext: Vec::with_capacity(MAX_EXT),
            desc_heap: Vec::with_capacity(caps.descs as usize),
            heaps: [std::ptr::null(); MAX_LIST_HEAPS],
            n_heaps: 0,
            error: S_OK,
            closed: false,
            cb: vk::CommandBuffer::null(),
            rendering: false,
            gfx: Bind::new(),
            cmp: Bind::new(),
            pso: std::ptr::null(),
            bound: [vk::Pipeline::null(); 2],
            cur_heaps: [std::ptr::null(); 2],
            vbs: [(0, 0); VERTEX_SLOTS as usize],
            ib: None,
            rtv: [std::ptr::null(); 8],
            n_rtv: 0,
            dsv: std::ptr::null(),
            viewport: None,
            scissor: None,
            topology: 0,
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
        self.gfx = Bind::new();
        self.cmp = Bind::new();
        self.pso = std::ptr::null();
        self.bound = [vk::Pipeline::null(); 2];
        self.cur_heaps = [std::ptr::null(); 2];
        self.vbs = [(0, 0); VERTEX_SLOTS as usize];
        self.ib = None;
        self.rtv = [std::ptr::null(); 8];
        self.n_rtv = 0;
        self.dsv = std::ptr::null();
        self.viewport = None;
        self.scissor = None;
        self.topology = 0;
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

    /// Drops the list's allocator reference and recording claim.
    fn drop_alloc(&mut self) {
        let a = std::mem::replace(&mut self.alloc, std::ptr::null());
        // SAFETY: the list's own reference.
        if let Some(a) = unsafe { a.as_ref() } {
            a.body.recording.store(false, Ordering::Release);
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
    busy: AtomicBool,
    rec: UnsafeCell<Rec>,
}

// SAFETY: `rec` is reached only by the thread that wins `busy` (recording calls) or by the owner under its lock while
// the list is closed (`ExecuteCommandLists`), which the guest's PC rules order after `Close`.
unsafe impl Sync for List {}
// SAFETY: the raw pointers in `rec` name COM objects the guest keeps alive across threads (PC free-threading); the
// list owns no thread-affine state.
unsafe impl Send for List {}

impl List {
    /// The recorded state, for the owner at execute time; `None` while a thread records.
    ///
    /// # Safety
    /// The caller holds the owner lock; the guest does not record into the list during the call (PC rule).
    pub unsafe fn rec(&self) -> Option<&Rec> {
        // SAFETY: caller contract, checked with `busy`.
        (!self.busy.load(Ordering::Acquire)).then(|| unsafe { &*self.rec.get() })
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

/// Runs `f` on the recording of the list behind `this` (skipped once the list holds an error or is closed); a
/// concurrent call from a second thread is counted and dropped.
///
/// # Safety
/// `this` is a COM pointer the guest received from this frontend.
unsafe fn with(this: *mut c_void, f: impl FnOnce(&List, &mut Rec)) {
    // SAFETY: caller contract.
    let Some(l) = (unsafe { Com::<List>::from(this) }) else { return };
    let l = &l.body;
    if l.busy.swap(true, Ordering::Acquire) {
        Stats::bump(&l.rt.stats.refused_calls);
        return;
    }
    // SAFETY: `busy` gives this thread exclusive access.
    let rec = unsafe { &mut *l.rec.get() };
    if !rec.closed && rec.error == S_OK && !rec.cb.is_null_handle() {
        f(l, rec);
    }
    l.busy.store(false, Ordering::Release);
}

trait NullHandle {
    fn is_null_handle(&self) -> bool;
}

impl NullHandle for vk::CommandBuffer {
    fn is_null_handle(&self) -> bool {
        *self == vk::CommandBuffer::null()
    }
}

/// Starts a fresh recording on `alloc` with initial pipeline `pso` (`CreateCommandList`, `Reset`).
fn begin(l: &List, rec: &mut Rec, alloc: *mut c_void, pso: *mut c_void) -> Hresult {
    // SAFETY: COM contract: `alloc` is null or an allocator pointer.
    let Some(a) = (unsafe { Com::<Allocator>::from(alloc) }) else { return E_INVALIDARG };
    if a.body.kind != l.kind {
        return E_INVALIDARG;
    }
    rec.drop_alloc();
    rec.clear();
    if a.body.recording.swap(true, Ordering::Acquire) {
        return E_INVALIDARG;
    }
    a.add_ref();
    rec.alloc = std::ptr::from_ref(a);
    // SAFETY: COM contract: null or a pipeline pointer.
    rec.pso = unsafe { Com::<Pso>::from(pso) }.map_or(std::ptr::null(), std::ptr::from_ref);
    match a.body.take() {
        Some(cb) => {
            start_segment(l, rec, cb, 0);
            S_OK
        }
        None => {
            rec.drop_alloc();
            E_OUTOFMEMORY
        }
    }
}

/// `CreateCommandList` body: a list in the recording state.
pub fn create_list(rt: &Arc<Runtime>, kind: GuestQueue, alloc: *mut c_void, pso: *mut c_void) -> Result<*mut c_void, Hresult> {
    let obj = Com::create(List { rt: rt.clone(), kind, busy: AtomicBool::new(false), rec: UnsafeCell::new(Rec::new()) });
    // SAFETY: just created, not shared yet.
    let Some(l) = (unsafe { Com::<List>::from(obj) }) else { return Err(E_INVALIDARG) };
    // SAFETY: not shared yet: this thread has exclusive access.
    let hr = begin(&l.body, unsafe { &mut *l.body.rec.get() }, alloc, pso);
    if hr != S_OK {
        // SAFETY: the creation reference.
        unsafe { l.release() };
        return Err(hr);
    }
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

/// Makes `cb` the current segment, starting at item `head`, and re-establishes bound state in it.
fn start_segment(l: &List, rec: &mut Rec, cb: vk::CommandBuffer, head: u32) {
    rec.cb = cb;
    rec.segs.push(cb);
    rec.heads.push(head);
    rec.bound = [vk::Pipeline::null(); 2];
    let d = &l.rt.dev.device;
    if let (Descriptors::Heap(h), false) = (&l.rt.desc, l.kind == GuestQueue::Copy) {
        // SAFETY: `cb` is a freshly begun primary buffer of this device.
        unsafe { h.bind(cb) };
    }
    // SAFETY: recording; viewport and scissor are dynamic in every pipeline of the compiler.
    unsafe {
        if let Some(v) = rec.viewport {
            d.cmd_set_viewport(cb, 0, &[v]);
        }
        if let Some(s) = rec.scissor {
            d.cmd_set_scissor(cb, 0, &[s]);
        }
    }
}

fn end_rendering(l: &List, rec: &mut Rec) {
    if rec.rendering {
        // SAFETY: a render pass instance begun on this buffer by `ensure_rendering`.
        unsafe { l.rt.dev.device.cmd_end_rendering(rec.cb) };
        rec.rendering = false;
    }
}

/// Ends the current segment and starts the next at item `head` (spec 19 D3: an aliased command).
fn cut(l: &List, rec: &mut Rec, head: u32) -> bool {
    end_rendering(l, rec);
    // SAFETY: the current buffer is recording, outside rendering.
    if unsafe { l.rt.dev.device.end_command_buffer(rec.cb) }.is_err() {
        return false;
    }
    match rec.allocator().and_then(Allocator::take) {
        Some(cb) => {
            start_segment(l, rec, cb, head);
            true
        }
        None => false,
    }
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

fn add_ext(rec: &mut Rec, res: *const Res, write: bool) -> bool {
    if let Some(e) = rec.ext.iter_mut().rev().take(8).find(|e| std::ptr::eq(e.res, res)) {
        e.write |= write;
        return true;
    }
    if rec.ext.len() == MAX_EXT {
        return false;
    }
    rec.ext.push(Ext { res, write });
    true
}

fn heap_slot(rec: &mut Rec, heap: &Heap) -> Option<u8> {
    let p = std::ptr::from_ref(heap);
    if let Some(i) = rec.heaps[..rec.n_heaps].iter().position(|&h| std::ptr::eq(h, p)) {
        return Some(i as u8);
    }
    let i = rec.n_heaps;
    (i < MAX_LIST_HEAPS).then(|| {
        rec.heaps[i] = p;
        rec.n_heaps += 1;
        i as u8
    })
}

/// Per-command scratch on the stack.
struct Scratch {
    uses: [Use; 96],
    n: usize,
    writes: [PushWrite; MAX_PUSH_WRITES],
    nw: usize,
}

impl Scratch {
    fn new() -> Self {
        let w = PushWrite { binding: 0, ty: vk::DescriptorType::SAMPLER, info: PushInfo::Image(vk::DescriptorImageInfo::default()) };
        Self { uses: [Use::read(0, 0); 96], n: 0, writes: [w; MAX_PUSH_WRITES], nw: 0 }
    }

    fn use_(&mut self, h: HostRange, va: u64, len: u64, write: bool) -> Result<(), Hresult> {
        if !h.window {
            return Ok(());
        }
        let slot = self.uses.get_mut(self.n).ok_or(E_OUTOFMEMORY)?;
        *slot = if write { Use::write(va, len) } else { Use::read(va, len) };
        self.n += 1;
        Ok(())
    }

    fn write(&mut self, w: PushWrite) -> Result<(), Hresult> {
        *self.writes.get_mut(self.nw).ok_or(E_INVALIDARG)? = w;
        self.nw += 1;
        Ok(())
    }
}

/// What a resolved command binds.
struct Bound {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    push_bytes: u32,
}

/// Resolves the bound pipeline's reads for one draw or dispatch (spec 19 D2).
fn resolve(l: &List, rec: &mut Rec, compute: bool, s: &mut Scratch) -> Result<Bound, Hresult> {
    let rt = &*l.rt;
    // SAFETY: the guest keeps a bound pipeline alive while recording and executing (PC rule).
    let pso = unsafe { rec.pso.as_ref() }.map(|p| &p.body).filter(|p| p.compute == compute).ok_or(E_INVALIDARG)?;
    let mut state = rt.compiler.poll(pso.id);
    if state == PipelineState::Pending {
        Stats::bump(&rt.stats.record_pso_waits);
        state = rt.compiler.wait(pso.id);
    }
    let PipelineState::Ready(pipeline) = state else { return Err(E_INVALIDARG) };
    let layout = rt.compiler.layout(pso.id).map_or(vk::PipelineLayout::null(), |l| l.0);
    let used: &Used = pso.used.get().ok_or(E_INVALIDARG)?;
    let bind = if compute { &rec.cmp } else { &rec.gfx };
    let root = bind.root.as_ref().ok_or(E_INVALIDARG)?;
    if !Arc::ptr_eq(root, &pso.root) && root.layout != pso.root.layout {
        return Err(E_INVALIDARG);
    }
    let root = root.clone();
    let heap_backend = matches!(rt.desc, Descriptors::Heap(_));
    for u in &used.descs {
        let bind = if compute { &rec.cmp } else { &rec.gfx };
        let table = *bind.tables.get(u.param as usize).ok_or(E_INVALIDARG)?;
        // SAFETY: a table handle the guest set from a live shader-visible heap.
        let (heap, base) = unsafe { Heap::at(table) }.ok_or(E_INVALIDARG)?;
        let index = base.checked_add(u.offset).ok_or(E_INVALIDARG)?;
        let record = heap.record(index).ok_or(E_INVALIDARG)?;
        // One consistent snapshot of the view, its push sampler and its host slot (a writer of this index publishing
        // meanwhile makes the read retry, then refuse).
        let slots = heap.slots.as_deref();
        let snap = record.read(|| slots.and_then(|t| t.resolve(index))).ok_or(E_INVALIDARG)?;
        let ok = match (u.kind, snap.desc) {
            (DescKind::StorageBuffer, Desc::Buffer { va, size, uav }) => {
                let h = rt.host(va, size).ok_or(E_INVALIDARG)?;
                // UPLOAD and READBACK are never shader-writable ([A] PC): no `H` write escapes the READBACK rule.
                if uav && !h.window {
                    return Err(E_INVALIDARG);
                }
                s.use_(h, va, size, uav)?;
                if !heap_backend {
                    let info = vk::DescriptorBufferInfo { buffer: h.buffer, offset: h.offset, range: size };
                    s.write(PushWrite { binding: u.binding, ty: vk::DescriptorType::STORAGE_BUFFER, info: PushInfo::Buffer(info) })?;
                }
                heap.ty != TYPE_SAMPLER
            }
            (DescKind::SampledImage, Desc::Srv(r)) | (DescKind::StorageImage, Desc::Uav(r)) => {
                let storage = u.kind == DescKind::StorageImage;
                // SAFETY: views point at live resources (guest contract; resources are buried behind the GPU).
                let t = unsafe { r.as_ref() }.and_then(Res::texture).ok_or(E_INVALIDARG)?;
                let view = t.image.view;
                if !add_ext(rec, r, storage) {
                    return Err(E_OUTOFMEMORY);
                }
                if !heap_backend {
                    let info = vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL };
                    let ty = if storage { vk::DescriptorType::STORAGE_IMAGE } else { vk::DescriptorType::SAMPLED_IMAGE };
                    s.write(PushWrite { binding: u.binding, ty, info: PushInfo::Image(info) })?;
                }
                heap.ty != TYPE_SAMPLER
            }
            (DescKind::Sampler, Desc::Sampler(_)) => {
                if !heap_backend {
                    let info = vk::DescriptorImageInfo { sampler: snap.sampler, ..Default::default() };
                    s.write(PushWrite { binding: u.binding, ty: vk::DescriptorType::SAMPLER, info: PushInfo::Image(info) })?;
                }
                heap.ty == TYPE_SAMPLER
            }
            _ => false,
        };
        if !ok {
            return Err(E_INVALIDARG);
        }
        if let (true, Some(slots), Some(at)) = (heap_backend, slots, u.push_offset) {
            let (gd, slot) = snap.also.ok_or(E_INVALIDARG)?;
            let host_index = (slots.slot_offset_of(slot) / heap.stride.max(1)) as u32;
            let hi = heap_slot(rec, heap).ok_or(E_OUTOFMEMORY)?;
            rec.rl.desc(gd).map_err(|_| E_OUTOFMEMORY)?;
            rec.desc_heap.push(hi);
            let bind = if compute { &mut rec.cmp } else { &mut rec.gfx };
            bind.push.get_mut(at as usize..at as usize + 4).ok_or(E_INVALIDARG)?.copy_from_slice(&host_index.to_le_bytes());
        }
    }
    let base = root.layout.cbv_base() as usize;
    for c in &used.cbvs {
        let bind = if compute { &mut rec.cmp } else { &mut rec.gfx };
        let va = *bind.cbv.get(c.param as usize).ok_or(E_INVALIDARG)?;
        // The declared block from the 256-aligned address must lie in one placement, whole (spec 19 D2).
        let len = u64::from(c.bytes);
        let h = rt.host(va, len).ok_or(E_INVALIDARG)?;
        let at = base + 8 * c.param as usize;
        bind.push.get_mut(at..at + 8).ok_or(E_INVALIDARG)?.copy_from_slice(&h.bda.to_le_bytes());
        s.use_(h, va, len, c.write)?;
    }
    for &slot in &used.vbs {
        let (va, size) = rec.vbs[slot as usize];
        let h = rt.host(va, size).ok_or(E_INVALIDARG)?;
        let at = base + 8 * (root.guest() + slot) as usize;
        rec.gfx.push.get_mut(at..at + 8).ok_or(E_INVALIDARG)?.copy_from_slice(&h.bda.to_le_bytes());
        s.use_(h, va, size, false)?;
    }
    Ok(Bound { pipeline, layout, push_bytes: root.layout.push_bytes() })
}

/// Records the guest ranges of one command; starts a segment when it is aliased.
fn record(l: &List, rec: &mut Rec, s: &Scratch) -> Result<(), Hresult> {
    match rec.rl.record(&s.uses[..s.n], &l.rt.aliases) {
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

/// Binds the pipeline (once per segment), pushes data and descriptors.
fn emit(l: &List, rec: &mut Rec, compute: bool, b: &Bound, s: &Scratch) -> Result<(), Hresult> {
    let d = &l.rt.dev.device;
    let (point, stages) = if compute {
        (vk::PipelineBindPoint::COMPUTE, vk::ShaderStageFlags::COMPUTE)
    } else {
        (vk::PipelineBindPoint::GRAPHICS, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
    };
    let cb = rec.cb;
    let slot = usize::from(compute);
    if rec.bound[slot] != b.pipeline {
        // SAFETY: recording; a ready pipeline of this device.
        unsafe { d.cmd_bind_pipeline(cb, point, b.pipeline) };
        rec.bound[slot] = b.pipeline;
    }
    let push = if compute { &rec.cmp.push } else { &rec.gfx.push };
    let bytes = &push[..b.push_bytes as usize];
    match &l.rt.desc {
        Descriptors::Heap(h) => {
            if !bytes.is_empty() {
                // SAFETY: recording; the root layout keeps `push_bytes` within `maxPushDataSize`.
                unsafe { h.push_data(cb, 0, bytes) };
            }
        }
        Descriptors::Push(p) => {
            if !bytes.is_empty() {
                // SAFETY: recording; the pipeline layout's push range covers these stages and bytes.
                unsafe { d.cmd_push_constants(cb, b.layout, stages, 0, bytes) };
            }
            if s.nw > 0 {
                let target = PushTarget { bind_point: point, layout: b.layout, set: 0, stages };
                // SAFETY: recording; set 0 of the layout is the push set declaring these bindings.
                unsafe { p.push_writes(cb, &target, &s.writes[..s.nw]) }.map_err(|_| E_INVALIDARG)?;
            }
        }
    }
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

/// A draw: resolve, record, segment, render, emit, then `f`.
fn draw_with(l: &List, rec: &mut Rec, indexed: bool, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) {
    let run = || {
        // SAFETY: see `resolve`.
        let (topology, targets) = unsafe { rec.pso.as_ref() }.map_or((0, Targets::default()), |p| (p.body.topology, p.body.targets));
        if l.kind != GuestQueue::Direct || rec.topology != topology || !targets_match(rec, &targets) {
            return Err(E_INVALIDARG);
        }
        let mut s = Scratch::new();
        let b = resolve(l, rec, false, &mut s)?;
        let ib = match (indexed, rec.ib) {
            (false, _) => None,
            (true, Some((va, size, ty))) => {
                let h = l.rt.host(va, size).ok_or(E_INVALIDARG)?;
                s.use_(h, va, size, false)?;
                Some((h, ty))
            }
            (true, None) => return Err(E_INVALIDARG),
        };
        for i in 0..rec.n_rtv {
            if !add_ext(rec, rec.rtv[i], true) {
                return Err(E_OUTOFMEMORY);
            }
        }
        if !rec.dsv.is_null() && !add_ext(rec, rec.dsv, true) {
            return Err(E_OUTOFMEMORY);
        }
        record(l, rec, &s)?;
        if !ensure_rendering(l, rec) {
            return Err(E_INVALIDARG);
        }
        emit(l, rec, false, &b, &s)?;
        if let Some((h, ty)) = ib {
            // SAFETY: recording; the buffer holds the guest's index range.
            unsafe { l.rt.dev.device.cmd_bind_index_buffer(rec.cb, h.buffer, h.offset, ty) };
        }
        f(&l.rt.dev.device, rec.cb);
        Stats::bump(&l.rt.stats.commands);
        Ok(())
    };
    if let Err(hr) = run() {
        rec.fail(hr);
    }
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
            let mut s = Scratch::new();
            let b = resolve(l, rec, true, &mut s)?;
            record(l, rec, &s)?;
            end_rendering(l, rec);
            emit(l, rec, true, &b, &s)?;
            // SAFETY: recording outside rendering with a compute pipeline bound.
            unsafe { l.rt.dev.device.cmd_dispatch(rec.cb, x, y, z) };
            Stats::bump(&l.rt.stats.commands);
            Ok(())
        };
        if let Err(hr) = run() {
            rec.fail(hr);
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

/// The resource behind a COM pointer.
///
/// # Safety
/// `p` is null or a live resource pointer of this frontend.
unsafe fn res<'a>(p: *mut c_void) -> Option<&'a Res> {
    // SAFETY: caller contract.
    unsafe { Com::<Res>::from(p) }.map(|r| &r.body)
}

/// Records a copy range: in `W` as a use, an `H` destination as an external write. An `H` range is a copy source in
/// UPLOAD and a copy destination in READBACK only ([A] PC heap rules); anything else is `E_INVALIDARG`.
fn copy_use(rec: &mut Rec, s: &mut Scratch, r: &Res, h: HostRange, va: u64, len: u64, write: bool) -> Result<(), Hresult> {
    if !h.window && write != (r.heap_type == HEAP_READBACK) {
        return Err(E_INVALIDARG);
    }
    s.use_(h, va, len, write)?;
    if !h.window && write && !add_ext(rec, r, true) {
        return Err(E_OUTOFMEMORY);
    }
    Ok(())
}

unsafe extern "system" fn copy_buffer(this: *mut c_void, dst: *mut c_void, dst_off: u64, src: *mut c_void, src_off: u64, n: u64) {
    let f = |l: &List, rec: &mut Rec| {
        let mut run = || {
            // SAFETY: COM contract.
            let (Some(d), Some(sr)) = (unsafe { res(dst) }, unsafe { res(src) }) else { return Err(E_INVALIDARG) };
            let ends = dst_off.checked_add(n).zip(src_off.checked_add(n));
            if n == 0 || ends.is_none_or(|(a, b)| a > d.bytes || b > sr.bytes) {
                return Err(E_INVALIDARG);
            }
            let (dva, sva) = (d.va + dst_off, sr.va + src_off);
            let (dh, sh) = (l.rt.host(dva, n).ok_or(E_INVALIDARG)?, l.rt.host(sva, n).ok_or(E_INVALIDARG)?);
            let mut s = Scratch::new();
            copy_use(rec, &mut s, sr, sh, sva, n, false)?;
            copy_use(rec, &mut s, d, dh, dva, n, true)?;
            record(l, rec, &s)?;
            end_rendering(l, rec);
            let region = vk::BufferCopy { src_offset: sh.offset, dst_offset: dh.offset, size: n };
            // SAFETY: recording outside rendering; both ranges lie in live buffers.
            unsafe { l.rt.dev.device.cmd_copy_buffer(rec.cb, sh.buffer, dh.buffer, &[region]) };
            Ok(())
        };
        if let Err(hr) = run() {
            rec.fail(hr);
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

/// `D3D12_TEXTURE_COPY_LOCATION` (48 bytes, x64).
#[repr(C)]
pub struct CopyLocation {
    res: *mut c_void,
    ty: u32,
    /// `PlacedFootprint.Offset`, or `SubresourceIndex` in the low dword.
    offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

const _: () = assert!(size_of::<CopyLocation>() == 48);

unsafe extern "system" fn copy_texture(this: *mut c_void, dst: *const CopyLocation, x: u32, y: u32, z: u32, src: *const CopyLocation, bx: *const [u32; 6]) {
    let f = |l: &List, rec: &mut Rec| {
        let mut run = || {
            // SAFETY: COM contract: readable locations and an optional box.
            let (Some(dl), Some(sl), bx) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }, unsafe { bx.as_ref() }) else { return Err(E_INVALIDARG) };
            // SAFETY: COM contract.
            let (Some(dr), Some(sr)) = (unsafe { res(dl.res) }, unsafe { res(sl.res) }) else { return Err(E_INVALIDARG) };
            copy_texture_region(l, rec, (dl, dr), (x, y, z), (sl, sr), bx)
        };
        if let Err(hr) = run() {
            rec.fail(hr);
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

fn layers(mip: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip, base_array_layer: 0, layer_count: 1 }
}

/// `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` and `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT` **[A]**.
const PITCH_ALIGN: u32 = 256;
const PLACEMENT_ALIGN: u64 = 512;

/// One side of a texture copy, validated.
enum Loc<'a> {
    /// A color subresource (mip) of a 2D texture, and its extent.
    Tex(&'a Res, &'a Texture, u32, (u32, u32)),
    /// A placed footprint in a buffer, and its texel bytes.
    Buf(&'a Res, &'a CopyLocation, u32),
}

impl<'a> Loc<'a> {
    /// Checks a copy location: a texture subresource in range (color formats only: copies use the color aspect), or
    /// a 2D footprint whose format has a texel size, nonzero extent, 256-aligned pitch covering a row, 512-aligned
    /// placement, and which lies whole inside its buffer.
    fn new(l: &'a CopyLocation, r: &'a Res) -> Result<Self, Hresult> {
        match (l.ty, r.texture()) {
            (0, Some(t)) => {
                // `SubresourceIndex` is the union's low `UINT` (the high dword is unspecified); one layer, one plane.
                let mip = Some(l.offset as u32).filter(|&m| m < t.image.desc.mips).ok_or(E_INVALIDARG)?;
                if is_depth(t.image.desc.format) {
                    return Err(E_INVALIDARG);
                }
                Ok(Loc::Tex(r, t, mip, t.image.mip_extent(mip)))
            }
            (1, None) => {
                let texel = texel_bytes(l.format).ok_or(E_INVALIDARG)?;
                let row = l.width.checked_mul(texel).ok_or(E_INVALIDARG)?;
                let bad = l.depth != 1 || l.width == 0 || l.height == 0 || l.row_pitch % PITCH_ALIGN != 0 || l.row_pitch % texel != 0;
                if bad || l.row_pitch < row || l.offset % PLACEMENT_ALIGN != 0 {
                    return Err(E_INVALIDARG);
                }
                let bytes = u64::from(l.row_pitch) * u64::from(l.height - 1) + u64::from(row);
                if l.offset.checked_add(bytes).is_none_or(|e| e > r.bytes) {
                    return Err(E_INVALIDARG);
                }
                Ok(Loc::Buf(r, l, texel))
            }
            _ => Err(E_INVALIDARG),
        }
    }

    fn extent(&self) -> (u32, u32) {
        match self {
            Loc::Tex(.., e) => *e,
            Loc::Buf(_, l, _) => (l.width, l.height),
        }
    }
}

/// `x + w <= limit` without overflow.
fn fits(x: u32, w: u32, limit: u32) -> bool {
    x.checked_add(w).is_some_and(|e| e <= limit)
}

/// The buffer range of a `w` x `h` region at `(x, y)` of a footprint, and its host placement (checked whole in one).
fn footprint_range(l: &List, r: &Res, fp: &CopyLocation, texel: u32, (x, y): (u32, u32), (w, h): (u32, u32)) -> Result<(u64, u64, HostRange), Hresult> {
    let pitch = u64::from(fp.row_pitch);
    let start = fp.offset + u64::from(y) * pitch + u64::from(x) * u64::from(texel);
    let len = u64::from(h - 1) * pitch + u64::from(w) * u64::from(texel);
    let va = r.va.checked_add(start).ok_or(E_INVALIDARG)?;
    let host = l.rt.host(va, len).ok_or(E_INVALIDARG)?;
    // Vulkan: a color copy's buffer offset is a multiple of the texel size, and of 4 on a transfer-only queue.
    if host.offset % u64::from(texel) != 0 || host.offset % 4 != 0 {
        return Err(E_INVALIDARG);
    }
    Ok((va, len, host))
}

fn copy_texture_region(l: &List, rec: &mut Rec, dst: (&CopyLocation, &Res), at: (u32, u32, u32), src: (&CopyLocation, &Res), bx: Option<&[u32; 6]>) -> Result<(), Hresult> {
    let d = &l.rt.dev.device;
    let (dloc, sloc) = (Loc::new(dst.0, dst.1)?, Loc::new(src.0, src.1)?);
    // 2D only: destination z 0, box front 0 and back 1, right >= left and bottom >= top.
    if at.2 != 0 || bx.is_some_and(|b| b[2] != 0 || b[5] != 1 || b[3] < b[0] || b[4] < b[1]) {
        return Err(E_INVALIDARG);
    }
    let ((sw, sh), (dw, dh)) = (sloc.extent(), dloc.extent());
    let (sx, sy, w, h) = bx.map_or((0, 0, sw, sh), |b| (b[0], b[1], b[3] - b[0], b[4] - b[1]));
    let (dx, dy) = (at.0, at.1);
    if !(fits(sx, w, sw) && fits(sy, h, sh) && fits(dx, w, dw) && fits(dy, h, dh)) {
        return Err(E_INVALIDARG);
    }
    let off = |x: u32, y: u32| Some(vk::Offset3D { x: i32::try_from(x).ok()?, y: i32::try_from(y).ok()?, z: 0 });
    let (Some(src_off), Some(dst_off)) = (off(sx, sy), off(dx, dy)) else { return Err(E_INVALIDARG) };
    let extent = vk::Extent3D { width: w, height: h, depth: 1 };
    let mut s = Scratch::new();
    match (&dloc, &sloc) {
        // A buffer footprint into a texture subresource, or back: the formats are the same.
        (Loc::Tex(tr, t, mip, _), Loc::Buf(br, fp, texel)) | (Loc::Buf(br, fp, texel), Loc::Tex(tr, t, mip, _)) => {
            let upload = matches!(dloc, Loc::Tex(..));
            if fp.format != tr.desc.format {
                return Err(E_INVALIDARG);
            }
            if w == 0 || h == 0 {
                return Ok(());
            }
            let (fp_at, img_off) = if upload { ((sx, sy), dst_off) } else { ((dx, dy), src_off) };
            let (va, len, host) = footprint_range(l, br, fp, *texel, fp_at, (w, h))?;
            copy_use(rec, &mut s, br, host, va, len, !upload)?;
            if !add_ext(rec, std::ptr::from_ref(*tr), upload) {
                return Err(E_OUTOFMEMORY);
            }
            record(l, rec, &s)?;
            end_rendering(l, rec);
            let region = vk::BufferImageCopy {
                buffer_offset: host.offset,
                buffer_row_length: fp.row_pitch / texel,
                buffer_image_height: 0,
                image_subresource: layers(*mip),
                image_offset: img_off,
                image_extent: extent,
            };
            // SAFETY: recording outside rendering; images stay in `GENERAL`; the region lies in the subresource and
            // the buffer range lies in one live placement (both checked above).
            unsafe {
                if upload {
                    d.cmd_copy_buffer_to_image(rec.cb, host.buffer, t.image.image, vk::ImageLayout::GENERAL, &[region]);
                } else {
                    d.cmd_copy_image_to_buffer(rec.cb, t.image.image, vk::ImageLayout::GENERAL, host.buffer, &[region]);
                }
            }
        }
        (Loc::Tex(dr, td, dm, _), Loc::Tex(sr, ts, sm, _)) => {
            if dr.desc.format != sr.desc.format {
                return Err(E_INVALIDARG);
            }
            if w == 0 || h == 0 {
                return Ok(());
            }
            if !add_ext(rec, std::ptr::from_ref(*sr), false) || !add_ext(rec, std::ptr::from_ref(*dr), true) {
                return Err(E_OUTOFMEMORY);
            }
            record(l, rec, &s)?;
            end_rendering(l, rec);
            let region =
                vk::ImageCopy { src_subresource: layers(*sm), src_offset: src_off, dst_subresource: layers(*dm), dst_offset: dst_off, extent };
            // SAFETY: recording outside rendering; both images live and in `GENERAL`; both regions checked in range.
            unsafe { d.cmd_copy_image(rec.cb, ts.image.image, vk::ImageLayout::GENERAL, td.image.image, vk::ImageLayout::GENERAL, &[region]) };
        }
        _ => return Err(E_INVALIDARG),
    }
    Ok(())
}

unsafe extern "system" fn set_topology(this: *mut c_void, t: u32) {
    // SAFETY: COM contract.
    unsafe { with(this, |_, rec| rec.topology = t) };
}

unsafe extern "system" fn set_viewports(this: *mut c_void, n: u32, v: *const [f32; 6]) {
    let f = |l: &List, rec: &mut Rec| {
        // SAFETY: `n` readable viewports (COM contract).
        match (n, unsafe { v.as_ref() }) {
            (0, _) => {}
            (1, Some(&[x, y, w, h, min, max])) => {
                // Flipped (negative height, Vulkan 1.1 core): the guest's y-up clip space and winding.
                let vp = vk::Viewport { x, y: y + h, width: w, height: -h, min_depth: min, max_depth: max };
                rec.viewport = Some(vp);
                // SAFETY: recording; viewport is dynamic.
                unsafe { l.rt.dev.device.cmd_set_viewport(rec.cb, 0, &[vp]) };
            }
            _ => rec.fail(E_INVALIDARG),
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn set_scissors(this: *mut c_void, n: u32, r: *const [i32; 4]) {
    let f = |l: &List, rec: &mut Rec| {
        // SAFETY: `n` readable rectangles (COM contract).
        match (n, unsafe { r.as_ref() }) {
            (0, _) => {}
            (1, Some(&[left, top, right, bottom])) if right >= left && bottom >= top => {
                let extent = vk::Extent2D { width: (right - left) as u32, height: (bottom - top) as u32 };
                let s = vk::Rect2D { offset: vk::Offset2D { x: left, y: top }, extent };
                rec.scissor = Some(s);
                // SAFETY: recording; scissor is dynamic.
                unsafe { l.rt.dev.device.cmd_set_scissor(rec.cb, 0, &[s]) };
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
            Some(p) => rec.pso = std::ptr::from_ref(p),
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
        for i in 0..n as usize {
            // SAFETY: `n` readable heap pointers (COM contract).
            match unsafe { Com::<Heap>::from(*heaps.add(i)) } {
                Some(h) if h.body.slots.is_some() => rec.cur_heaps[usize::from(h.body.ty == TYPE_SAMPLER)] = std::ptr::from_ref(&h.body),
                _ => rec.fail(E_INVALIDARG),
            }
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
                let b = if compute { &mut rec.cmp } else { &mut rec.gfx };
                *b = Bind::new();
                b.root = Some(r.body.data.clone());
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

fn param_is(rec: &Rec, compute: bool, p: u32, f: impl Fn(&RootParam) -> bool) -> bool {
    let b = if compute { &rec.cmp } else { &rec.gfx };
    b.root.as_ref().and_then(|r| r.params.get(p as usize)).is_some_and(f)
}

/// # Safety
/// COM contract.
unsafe fn set_table(this: *mut c_void, p: u32, handle: u64, compute: bool) {
    let f = |_: &List, rec: &mut Rec| {
        if param_is(rec, compute, p, |x| matches!(x, RootParam::Table(_))) {
            let b = if compute { &mut rec.cmp } else { &mut rec.gfx };
            b.tables[p as usize] = handle;
        } else {
            rec.fail(E_INVALIDARG);
        }
    };
    // SAFETY: caller contract.
    unsafe { with(this, f) };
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
        let slot = b.root.as_ref().and_then(|r| r.layout.entry(p, 0)).map(|e| e.slot);
        let (Some(RootSlot::Constants { push_offset, dwords }), false) = (slot, src.is_null()) else {
            return rec.fail(E_INVALIDARG);
        };
        // `dst + n <= dwords` and the root layout keeps `push_offset + 4 dwords` within the push bytes.
        let Some(end) = dst.checked_add(n).filter(|&e| e <= dwords).and_then(|e| push_offset.checked_add(4 * e)) else {
            return rec.fail(E_INVALIDARG);
        };
        if end as usize > b.push.len() {
            return rec.fail(E_INVALIDARG);
        }
        for i in 0..n {
            // SAFETY: `n` readable dwords (COM contract).
            let v = unsafe { *src.add(i as usize) };
            let at = (push_offset + 4 * (dst + i)) as usize;
            b.push[at..at + 4].copy_from_slice(&v.to_le_bytes());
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
    let f = |_: &List, rec: &mut Rec| {
        // Root CBV addresses are 256-byte aligned [A] PC.
        if param_is(rec, compute, p, |x| *x == RootParam::Cbv) && va % 256 == 0 {
            let b = if compute { &mut rec.cmp } else { &mut rec.gfx };
            b.cbv[p as usize] = va;
        } else {
            rec.fail(E_INVALIDARG);
        }
    };
    // SAFETY: caller contract.
    unsafe { with(this, f) };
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
        rec.ib = match unsafe { view.as_ref() }.copied() {
            None => None,
            Some(BufferView { va, size, third: 57 }) => Some((va, u64::from(size), vk::IndexType::UINT16)),
            Some(BufferView { va, size, third: 42 }) => Some((va, u64::from(size), vk::IndexType::UINT32)),
            Some(_) => return rec.fail(E_INVALIDARG),
        };
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn set_vertex_buffers(this: *mut c_void, start: u32, n: u32, views: *const BufferView) {
    let f = |_: &List, rec: &mut Rec| {
        if start.checked_add(n).is_none_or(|e| e > VERTEX_SLOTS) {
            return rec.fail(E_INVALIDARG);
        }
        for i in 0..n {
            // SAFETY: null or `n` readable views.
            let v = (!views.is_null()).then(|| unsafe { *views.add(i as usize) });
            rec.vbs[(start + i) as usize] = v.map_or((0, 0), |v| (v.va, u64::from(v.size)));
        }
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
        end_rendering(l, rec);
        for i in 0..n as usize {
            // SAFETY: readable handles (COM contract): one base handle when `single`, else `n`.
            let h = unsafe { if single != 0 { *rtvs + i as u64 * u64::from(INCREMENT) } else { *rtvs.add(i) } };
            // SAFETY: a handle of a live heap.
            match unsafe { view(h) } {
                Some(Desc::Rtv(r)) => rec.rtv[i] = r,
                _ => return rec.fail(E_INVALIDARG),
            }
        }
        rec.n_rtv = n as usize;
        // SAFETY: null or a readable handle of a live heap.
        rec.dsv = match unsafe { dsv.as_ref() }.map(|&h| unsafe { view(h) }) {
            None => std::ptr::null(),
            Some(Some(Desc::Dsv(r))) => r,
            Some(_) => return rec.fail(E_INVALIDARG),
        };
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

/// A clear of a whole image (rectangles refused), then a global barrier.
fn clear(l: &List, rec: &mut Rec, handle: u64, rects: u32, f: impl FnOnce(&ash::Device, vk::CommandBuffer, &Res) -> bool) {
    // SAFETY: a handle of a live heap (COM contract).
    let r = match unsafe { view(handle) } {
        Some(Desc::Rtv(r) | Desc::Dsv(r)) if rects == 0 => r,
        _ => return rec.fail(E_INVALIDARG),
    };
    // SAFETY: views point at live resources.
    let Some(res) = (unsafe { r.as_ref() }) else { return rec.fail(E_INVALIDARG) };
    if !add_ext(rec, r, true) {
        return rec.fail(E_OUTOFMEMORY);
    }
    end_rendering(l, rec);
    if !f(&l.rt.dev.device, rec.cb, res) {
        return rec.fail(E_INVALIDARG);
    }
    memory_barrier(l, rec.cb);
}

unsafe extern "system" fn clear_color(this: *mut c_void, handle: u64, color: *const [f32; 4], rects: u32, _r: *const c_void) {
    let f = |l: &List, rec: &mut Rec| {
        // SAFETY: a readable color (COM contract).
        let Some(&c) = (unsafe { color.as_ref() }) else { return rec.fail(E_INVALIDARG) };
        clear(l, rec, handle, rects, |d, cb, r| {
            let Some(t) = r.texture() else { return false };
            let range = t.image.subresource_range(0, 1);
            // SAFETY: recording outside rendering; the image is in `GENERAL` with `TRANSFER_DST` usage.
            unsafe { d.cmd_clear_color_image(cb, t.image.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: c }, &[range]) };
            true
        });
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn clear_depth(this: *mut c_void, handle: u64, flags: u32, depth: f32, stencil: u8, rects: u32, _r: *const c_void) {
    let f = |l: &List, rec: &mut Rec| {
        clear(l, rec, handle, rects, |d, cb, r| {
            let Some(t) = r.texture() else { return false };
            let mut aspect = vk::ImageAspectFlags::empty();
            if flags & 1 != 0 {
                aspect |= vk::ImageAspectFlags::DEPTH;
            }
            if flags & 2 != 0 && t.image.desc.format == vk::Format::D24_UNORM_S8_UINT {
                aspect |= vk::ImageAspectFlags::STENCIL;
            }
            if aspect.is_empty() {
                return false;
            }
            let range = vk::ImageSubresourceRange { aspect_mask: aspect, ..t.image.subresource_range(0, 1) };
            let v = vk::ClearDepthStencilValue { depth, stencil: u32::from(stencil) };
            // SAFETY: recording outside rendering; a depth image in `GENERAL` with `TRANSFER_DST` usage.
            unsafe { d.cmd_clear_depth_stencil_image(cb, t.image.image, vk::ImageLayout::GENERAL, &v, &[range]) };
            true
        });
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

unsafe extern "system" fn close(this: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(l) = (unsafe { Com::<List>::from(this) }) else { return E_INVALIDARG };
    let l = &l.body;
    if l.busy.swap(true, Ordering::Acquire) {
        return E_FAIL;
    }
    // SAFETY: `busy` held.
    let rec = unsafe { &mut *l.rec.get() };
    let hr = if rec.closed || rec.cb.is_null_handle() {
        E_FAIL
    } else {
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
        rec.error
    };
    l.busy.store(false, Ordering::Release);
    hr
}

unsafe extern "system" fn reset(this: *mut c_void, alloc: *mut c_void, pso: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(l) = (unsafe { Com::<List>::from(this) }) else { return E_INVALIDARG };
    let l = &l.body;
    if l.busy.swap(true, Ordering::Acquire) {
        return E_FAIL;
    }
    // SAFETY: `busy` held.
    let rec = unsafe { &mut *l.rec.get() };
    let hr = if rec.closed { begin(l, rec, alloc, pso) } else { E_FAIL };
    l.busy.store(false, Ordering::Release);
    hr
}
