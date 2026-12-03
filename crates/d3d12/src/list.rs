//! Command allocators and command lists (spec 19 D1 to D3, C5, C6; spec 21 R2 to R6).
//!
//! A recording call appends what the guest called, by value, to the list's calls ([`ops`]): no Vulkan call, no
//! lock, no allocation, and only the list's own cache lines. What a call would have to read later from memory the
//! guest may rewrite (render target and depth views) is read at the call ([A] PC). The calls are replayed
//! ([`bake`]) into the list's tracking and host ops by whoever encodes the list:
//! - a *deferred* list (under [`ops::FLUSH_WORDS`] of calls) by the submission owner at `ExecuteCommandLists`, into
//!   the owner's command buffers, where the lists of one call share a buffer and a rendering instance. Its refused
//!   calls refuse the list there, whole and counted (spec 19 C6);
//! - a list that outgrows deferral by its own recording thread, a stretch of calls at a time, into command buffers
//!   of its allocator (*direct*): many large lists encode in parallel, as their threads record them. `Close` returns
//!   the first refusal of such a list.
//!
//! The recording entry points sit together in one text section (`.text$brec`, with the allocator's `Reset`): a
//! thread that wakes to record a short list runs them cold, and adjacent code costs it fewer cache lines.
//!
//! Exclusivity: one thread records per allocator and per list ([A] PC rules). `Reset` claims the list by
//! compare-and-swap until `Close`; a recording call does one state load. A refused claim is an error or counted,
//! never a wait.

use crate::com::{
    Com, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, Guid, Hresult, IID_COMMAND_LIST, IID_GRAPHICS_COMMAND_LIST, Interface, S_OK,
    child_iids,
};
use crate::descriptors::{Heap, INCREMENT};
use crate::queue::{Grave, bury};
use crate::rootsig::VERTEX_SLOTS;
use crate::rt::{Runtime, Section, Stats};
use biscuit_gpu::GuestQueue;
use biscuit_mem::timeline::{Point, QueueId};
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

mod alloc;
mod bake;
mod copy;
pub mod ops;
pub use alloc::{ALLOC_BUFFERS, Allocator, create_allocator};
pub use bake::{Ext, MAX_EXT, MAX_LIST_HEAPS, Rec};
pub use copy::CopyLocation;
use copy::{clear_color, clear_depth, copy_buffer, copy_texture};
use ops::*;

/// List states (spec 21 R2): a list records between `Reset` and `Close`; `HELD` while `Reset`, `Close` or the owner
/// (`ExecuteCommandLists`) works on it.
const CLOSED: u8 = 0;
const RECORDING: u8 = 1;
const HELD: u8 = 2;

/// What the recording thread writes of a list (spec 21 R6): 40 bytes.
#[repr(C)]
pub struct Front {
    /// The list's allocator: the list holds a reference from `Reset` until the next `Reset` or its release.
    alloc: *const Com<Allocator>,
    /// The allocator's generation when recording began (a later `Reset` of its pool refuses a direct list).
    pub generation: u64,
    /// First refusal of a recording call or, in direct mode, of the replay (`S_OK` when none): `Close` returns it.
    pub error: Hresult,
    /// The list outgrew deferral: its thread replayed and encoded it, and `rec` holds the recording.
    pub direct: bool,
    /// What the guest called since `Reset` or the last flush.
    calls: Calls,
}

// The COM header, the state and the front share the object's first cache line.
const _: () = assert!(std::mem::offset_of!(Com<List>, body) + std::mem::offset_of!(List, front) + size_of::<Front>() <= 64);

impl Front {
    /// The allocator this recording used.
    pub fn allocator(&self) -> Option<&Allocator> {
        // SAFETY: the list's own reference (see `alloc`).
        unsafe { self.alloc.as_ref() }.map(|a| &a.body)
    }

    fn fail(&mut self, hr: Hresult) {
        if self.error == S_OK {
            self.error = hr;
        }
    }
}

/// `ID3D12GraphicsCommandList`. What a recording call reads comes first, on the line of the object's COM header.
#[repr(C)]
pub struct List {
    state: AtomicU8,
    /// List type.
    pub kind: GuestQueue,
    front: UnsafeCell<Front>,
    /// The latest execution of the current recording, packed `queue << 56 | value` (0: none).
    exec: AtomicU64,
    /// The recording thread's (see [`Views`]).
    views: UnsafeCell<Views>,
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// The replayed recording: written by the owner inside its claim (deferred) or by the recording thread (direct).
    rec: UnsafeCell<Rec>,
}

// SAFETY: `front`, `views` and `rec` are reached only by the thread that moved `state` to `RECORDING` (`Reset`, then
// recording calls until `Close`, one thread at a time per PC rules) or to `HELD` (`Close`, `Reset`, the owner's claim).
unsafe impl Sync for List {}
// SAFETY: the raw pointers in `front` and `rec` name COM objects the guest keeps alive across threads (PC
// free-threading); the list owns no thread-affine state.
unsafe impl Send for List {}

impl List {
    /// Claims a closed list for the owner at execute time; `None` while a thread records or resets it. `Reset` and
    /// `Close` racing the execution are refused, and recording calls dropped, until [`List::unclaim`].
    ///
    /// # Safety
    /// The caller holds the owner lock and calls [`List::unclaim`] once it no longer reads the list.
    pub unsafe fn claim(&self) -> Option<&Front> {
        // SAFETY: the claim gives exclusive access until `unclaim`.
        self.hold(CLOSED).then(|| unsafe { &*self.front.get() })
    }

    /// The recording of a claimed list. A deferred list is replayed here, now: its descriptors, placements and alias
    /// tags are the ones of this execution, and its host ops wait in [`Rec::ops`] for the owner's encoder.
    ///
    /// # Safety
    /// Inside a [`List::claim`] of the calling thread, which reads no earlier result of this call any more.
    pub unsafe fn recording(&self) -> &Rec {
        // SAFETY: the claim gives exclusive access to both.
        let (f, rec) = unsafe { (&*self.front.get(), &mut *self.rec.get()) };
        if !f.direct {
            // No allocator: the owner never reads it, and replaying the same closed list again spends nothing of it.
            rec.begin(std::ptr::null());
            bake::replay(self, rec, f.calls.words());
            bake::finish(self, rec);
        }
        rec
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

/// What every recording call reads of the process, on one cache line: the list vtable (built with the first list)
/// and a count of the changes to render target and depth views.
#[repr(C, align(64))]
struct Hot {
    table: OnceLock<Box<[usize]>>,
    views: AtomicU64,
}

static HOT: Hot = Hot { table: OnceLock::new(), views: AtomicU64::new(0) };

/// A render target or depth view was written, or a descriptor heap created: what `OMSetRenderTargets` resolved
/// before this is resolved again ([`Views`]).
pub(crate) fn target_views_changed() {
    HOT.views.fetch_add(1, Ordering::Release);
}

/// The one render target and the depth view a list set last, and the resources they resolved to. `OMSetRenderTargets`
/// reads its views at the call ([A] PC); with the same handles and no such view written since ([`Hot::views`]) the
/// call would read the same resources again, so it takes them from here: the list's own second line instead of two
/// descriptor records that a thread recording a short list finds cold (spec 21 R6).
struct Views {
    /// [`Hot::views`] when the handles were resolved (`u64::MAX`: nothing held).
    stamp: u64,
    rtv: u64,
    /// The depth view's handle (0: none).
    dsv: u64,
    res: [u64; 2],
}

impl Interface for List {
    const NAME: &'static str = "ID3D12GraphicsCommandList";
    const TRAP: usize = 3;
    const IIDS: &'static [Guid] = child_iids!(IID_COMMAND_LIST, IID_GRAPHICS_COMMAND_LIST);
    #[inline]
    fn vtable() -> &'static [usize] {
        #[inline]
        fn table() -> &'static [usize] {
            match HOT.table.get() {
                Some(v) => v,
                None => build(),
            }
        }
        #[cold]
        fn build() -> &'static [usize] {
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
            crate::com::build::<List, 3>(&HOT.table, 60, &set)
        }
        table()
    }
    fn last_release(obj: Box<Com<Self>>) {
        let rt = obj.body.rt.clone();
        bury(&rt, Grave::List(obj));
    }
}

impl Drop for List {
    fn drop(&mut self) {
        let recording = *self.state.get_mut() == RECORDING;
        let f = self.front.get_mut();
        // SAFETY: the list's own reference.
        if let Some(a) = unsafe { f.alloc.as_ref() } {
            // Released while recording: the claim `Close` would have given back.
            if recording {
                a.body.recording.store(false, Ordering::Release);
            }
            // SAFETY: we own that reference and drop it here.
            unsafe { a.release() };
        }
    }
}

#[cold]
fn dropped(l: &List, state: u8) {
    Stats::bump(if state == HELD { &l.rt.stats.refused_calls } else { &l.rt.stats.calls_skipped });
}

/// The recording front of the list behind `this`; `None` (counted) once the list holds an error or while it is not
/// recording. One state load: the recording claim was taken at `Reset` and is held until `Close` (spec 21 R2).
///
/// # Safety
/// `this` is a COM pointer the guest received from this frontend.
#[inline]
unsafe fn front<'a>(this: *mut c_void) -> Option<(&'a List, &'a mut Front)> {
    // The table as it is now, never built here: before the first list exists `this` cannot be one.
    let table = HOT.table.get().map_or(std::ptr::null(), |v| v.as_ptr());
    // SAFETY: caller contract.
    let l = &unsafe { Com::<List>::from_table(this, table) }?.body;
    let state = l.state.load(Ordering::Acquire);
    if state != RECORDING {
        dropped(l, state);
        return None;
    }
    // SAFETY: the recording claim gives this thread exclusive access (one recording thread per list, PC rule).
    let f = unsafe { &mut *l.front.get() };
    if f.error != S_OK {
        dropped(l, CLOSED);
        return None;
    }
    Some((l, f))
}

/// Appends one call to a recording list; a list that reaches [`FLUSH_WORDS`] is replayed and encoded by this thread.
#[inline]
fn log(l: &List, f: &mut Front, code: u32, arg: u32, payload: &[u64]) {
    match payload {
        [] => f.calls.put3(code, arg, 0, &[0; 3]),
        &[a] => f.calls.put3(code, arg, 1, &[a, 0, 0]),
        &[a, b] => f.calls.put3(code, arg, 2, &[a, b, 0]),
        &[a, b, c] => f.calls.put3(code, arg, 3, &[a, b, c]),
        _ => f.calls.put(code, arg, payload),
    }
    if f.calls.len() >= FLUSH_WORDS {
        flush(l, f);
    }
}

/// Appends one call of at most three words to the list behind `this` (spec 21 R6): the whole of a recording call
/// that needs nothing read. `head` is the op's header ([`head3`]); the words travel in registers. One function for
/// every such call, so a thread that records a short list cold pays for its code once.
///
/// # Safety
/// `this` is a COM pointer the guest received from this frontend.
#[inline(never)]
#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe fn call3(this: *mut c_void, head: u64, a: u64, b: u64, c: u64) {
    // SAFETY: caller contract.
    if let Some((l, f)) = unsafe { front(this) } {
        f.calls.put_head(head, a, b, c);
        if f.calls.len() >= FLUSH_WORDS {
            flush(l, f);
        }
    }
}

/// [`call3`] for a payload given as a short array.
///
/// # Safety
/// As [`call3`].
#[inline(always)]
unsafe fn call<const N: usize>(this: *mut c_void, code: u32, arg: u32, payload: &[u64; N]) {
    const { assert!(N <= 3) };
    let w = |i: usize| payload.get(i).copied().unwrap_or(0);
    // SAFETY: caller contract.
    unsafe { call3(this, head3(code, arg, N), w(0), w(1), w(2)) };
}

/// Direct mode (spec 21 R6): this thread replays the calls recorded so far into the list's own recording and encodes
/// them into command buffers of its allocator. From the first flush on the list is the owner's to submit as it is.
#[inline(never)]
fn flush(l: &List, f: &mut Front) {
    let _recording = Section::enter(Section::RECORD, &l.rt.stats);
    // SAFETY: the recording claim gives this thread exclusive access.
    let rec = unsafe { &mut *l.rec.get() };
    if !std::mem::replace(&mut f.direct, true) {
        rec.begin(f.alloc);
    }
    bake::replay(l, rec, f.calls.words());
    f.calls.clear();
    bake::encode_own(l, rec);
    f.fail(rec.error);
}

/// Starts a fresh recording on `alloc` with initial pipeline `pso` (`CreateCommandList`, `Reset`).
#[inline]
fn begin(l: &List, f: &mut Front, alloc: *mut c_void, pso: *mut c_void) -> Hresult {
    // The allocator of the previous recording was checked then and is still referenced: no second look.
    let same = !alloc.is_null() && std::ptr::eq(f.alloc.cast::<c_void>(), alloc);
    // SAFETY: COM contract: `alloc` is null or an allocator pointer; `f.alloc` is the list's own reference.
    let Some(a) = (unsafe { if same { f.alloc.as_ref() } else { Com::<Allocator>::from(alloc) } }) else { return E_INVALIDARG };
    if a.body.kind != l.kind {
        return E_INVALIDARG;
    }
    if a.body.recording.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        return E_INVALIDARG;
    }
    if !a.body.grant() {
        a.body.recording.store(false, Ordering::Release);
        return E_OUTOFMEMORY;
    }
    if !same {
        a.add_ref();
        // SAFETY: the list's own reference on its previous allocator; `Close` gave that one's claim back.
        if let Some(old) = unsafe { std::mem::replace(&mut f.alloc, std::ptr::from_ref(a)).as_ref() } {
            // SAFETY: we own that reference and drop it here.
            unsafe { old.release() };
        }
    }
    f.generation = a.body.generation();
    (f.error, f.direct) = (S_OK, false);
    f.calls.clear();
    l.exec.store(0, Ordering::Release);
    if !pso.is_null() {
        f.calls.put(C_PSO, 1, &[pso as u64]);
    }
    S_OK
}

/// `CreateCommandList` body: a list in the recording state.
pub fn create_list(rt: &Arc<Runtime>, kind: GuestQueue, alloc: *mut c_void, pso: *mut c_void) -> Result<*mut c_void, Hresult> {
    let front = Front { alloc: std::ptr::null(), generation: 0, error: S_OK, direct: false, calls: Calls::new() };
    let list = List { state: AtomicU8::new(HELD), kind, front: UnsafeCell::new(front), exec: AtomicU64::new(0), views: UnsafeCell::new(Views { stamp: u64::MAX, rtv: 0, dsv: 0, res: [0; 2] }), rt: rt.clone(), rec: UnsafeCell::new(Rec::new()) };
    let obj = Com::create(list);
    // SAFETY: just created, not shared yet.
    let Some(l) = (unsafe { Com::<List>::from(obj) }) else { return Err(E_INVALIDARG) };
    // SAFETY: not shared yet: this thread has exclusive access.
    let hr = begin(&l.body, unsafe { &mut *l.body.front.get() }, alloc, pso);
    if hr != S_OK {
        // SAFETY: the creation reference.
        unsafe { l.release() };
        return Err(hr);
    }
    l.body.state.store(RECORDING, Ordering::Release);
    Ok(obj)
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn draw(this: *mut c_void, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    // SAFETY: COM contract.
    unsafe { call(this, C_DRAW, 0, &[pair(vertices, instances), pair(first, first_instance)]) };
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn draw_indexed(this: *mut c_void, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    // SAFETY: COM contract.
    unsafe { call(this, C_DRAW_INDEXED, 0, &[pair(indices, instances), pair(first, first_instance), u64::from(base as u32)]) };
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    // SAFETY: COM contract.
    unsafe { call(this, C_DISPATCH, 0, &[pair(x, y), u64::from(z)]) };
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_topology(this: *mut c_void, t: u32) {
    // SAFETY: COM contract.
    unsafe { call(this, C_TOPOLOGY, t, &[]) };
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_viewports(this: *mut c_void, n: u32, v: *const [f32; 6]) {
    // SAFETY: `n` readable viewports (COM contract). One viewport; more are refused by the replay.
    match (n, unsafe { v.as_ref() }) {
        (1, Some(v)) => {
            let b = v.map(f32::to_bits);
            // SAFETY: COM contract.
            unsafe { call(this, C_VIEWPORT, 1, &[pair(b[0], b[1]), pair(b[2], b[3]), pair(b[4], b[5])]) }
        }
        // SAFETY: COM contract.
        _ => unsafe { call(this, C_VIEWPORT, n.min(2), &[]) },
    }
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_scissors(this: *mut c_void, n: u32, r: *const [i32; 4]) {
    // SAFETY: `n` readable rectangles (COM contract). One rectangle; more are refused by the replay.
    match (n, unsafe { r.as_ref() }) {
        // SAFETY: COM contract.
        (1, Some(&[left, top, right, bottom])) => unsafe { call(this, C_SCISSOR, 1, &[pair(left as u32, top as u32), pair(right as u32, bottom as u32)]) },
        // SAFETY: COM contract.
        _ => unsafe { call(this, C_SCISSOR, n.min(2), &[]) },
    }
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_pso(this: *mut c_void, pso: *mut c_void) {
    // SAFETY: COM contract.
    unsafe { call(this, C_PSO, 0, &[pso as u64]) };
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn barrier(this: *mut c_void, n: u32, _barriers: *const c_void) {
    if n != 0 {
        // SAFETY: COM contract.
        unsafe { call(this, C_BARRIER, 0, &[]) };
    }
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_heaps(this: *mut c_void, n: u32, heaps: *const *mut c_void) {
    // At most one heap of each shader-visible type [A] PC; a null array with a count is refused, never read.
    let mut p = [0; 2];
    let ok = n <= 2 && (n == 0 || !heaps.is_null());
    for (i, slot) in p.iter_mut().enumerate().take(if ok { n as usize } else { 0 }) {
        // SAFETY: `n` readable heap pointers (COM contract).
        *slot = unsafe { *heaps.add(i) } as u64;
    }
    // SAFETY: COM contract.
    unsafe { call3(this, head3(C_HEAPS, if ok { n } else { 3 }, if ok { n as usize } else { 0 }), p[0], p[1], 0) };
}

/// `c` of a call's arg: bit 31 for the compute bind point.
const fn c(compute: bool) -> u32 {
    (compute as u32) << 31
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_compute_root(this: *mut c_void, rs: *mut c_void) {
    // SAFETY: COM contract.
    unsafe { call(this, C_ROOT, c(true), &[rs as u64]) };
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_graphics_root(this: *mut c_void, rs: *mut c_void) {
    // SAFETY: COM contract.
    unsafe { call(this, C_ROOT, c(false), &[rs as u64]) };
}

// A root parameter index beyond 63 is none: it is recorded as 64 and refused by the replay.
#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn compute_table(this: *mut c_void, p: u32, handle: u64) {
    // SAFETY: COM contract.
    unsafe { call(this, C_TABLE, p.min(64) | c(true), &[handle]) };
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn graphics_table(this: *mut c_void, p: u32, handle: u64) {
    // SAFETY: COM contract.
    unsafe { call(this, C_TABLE, p.min(64) | c(false), &[handle]) };
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn compute_cbv(this: *mut c_void, p: u32, va: u64) {
    // SAFETY: COM contract.
    unsafe { call(this, C_CBV, p.min(64) | c(true), &[va]) };
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn graphics_cbv(this: *mut c_void, p: u32, va: u64) {
    // SAFETY: COM contract.
    unsafe { call(this, C_CBV, p.min(64) | c(false), &[va]) };
}

/// # Safety
/// COM contract: `src` holds `n` readable dwords.
unsafe fn set_constants(this: *mut c_void, p: u32, n: u32, src: *const u32, dst: u32, compute: bool) {
    // SAFETY: caller contract.
    let Some((l, f)) = (unsafe { front(this) }) else { return };
    // The push range is at most 256 bytes: more dwords than that fit no root parameter and are never read.
    if n > 64 || src.is_null() {
        return f.fail(E_INVALIDARG);
    }
    let mut w = [0; 33];
    w[0] = pair(p, dst);
    for i in 0..n as usize {
        // SAFETY: `n` readable dwords (COM contract).
        w[1 + i / 2] |= u64::from(unsafe { *src.add(i) }) << (32 * (i % 2));
    }
    log(l, f, C_CONSTANTS, n | c(compute), &w[..1 + (n as usize).div_ceil(2)]);
}

unsafe extern "system" fn compute_constants(this: *mut c_void, p: u32, n: u32, src: *const u32, dst: u32) {
    // SAFETY: COM contract.
    unsafe { set_constants(this, p, n, src, dst, true) };
}

unsafe extern "system" fn graphics_constants(this: *mut c_void, p: u32, n: u32, src: *const u32, dst: u32) {
    // SAFETY: COM contract.
    unsafe { set_constants(this, p, n, src, dst, false) };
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

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_index_buffer(this: *mut c_void, view: *const BufferView) {
    // SAFETY: null or a readable view.
    match unsafe { view.as_ref() } {
        // SAFETY: COM contract.
        Some(v) => unsafe { call(this, C_INDEX, 1, &[v.va, pair(v.size, v.third)]) },
        // SAFETY: COM contract.
        None => unsafe { call(this, C_INDEX, 0, &[]) },
    }
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_vertex_buffers(this: *mut c_void, start: u32, n: u32, views: *const BufferView) {
    // SAFETY: COM contract.
    let Some((l, f)) = (unsafe { front(this) }) else { return };
    if start.checked_add(n).is_none_or(|e| e > VERTEX_SLOTS) {
        return f.fail(E_INVALIDARG);
    }
    let mut w = [0; 1 + 2 * VERTEX_SLOTS as usize];
    w[0] = u64::from(start);
    if views.is_null() {
        return log(l, f, C_VERTEX, n | 1 << 31, &w[..1]);
    }
    for i in 0..n as usize {
        // SAFETY: `n` readable views.
        let v = unsafe { *views.add(i) };
        (w[1 + 2 * i], w[2 + 2 * i]) = (v.va, pair(v.size, v.third));
    }
    log(l, f, C_VERTEX, n, &w[..1 + 2 * n as usize]);
}

/// The resource behind the render target (`depth` false) or depth view at a CPU handle; `None` for any other view.
///
/// # Safety
/// `h` is a handle of a live heap.
unsafe fn view(h: u64, depth: bool) -> Option<u64> {
    // SAFETY: caller contract.
    unsafe { Heap::target(h) }.filter(|t| t.0 == depth).map(|t| t.1 as u64)
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn set_targets(this: *mut c_void, n: u32, rtvs: *const u64, single: i32, dsv: *const u64) {
    // SAFETY: COM contract.
    let Some((l, f)) = (unsafe { front(this) }) else { return };
    // Before any view is read: a view written from here on makes what is resolved below stale.
    let stamp = HOT.views.load(Ordering::Acquire);
    // SAFETY: the recording claim gives this thread exclusive access.
    let held = unsafe { &mut *l.views.get() };
    if n == 1 && !rtvs.is_null() {
        // SAFETY: null or a readable handle.
        let depth_view = unsafe { dsv.as_ref() }.copied();
        // SAFETY: one readable handle.
        if held.stamp == stamp && held.rtv == unsafe { *rtvs } && depth_view != Some(0) && held.dsv == depth_view.unwrap_or(0) {
            // The same views as last time and none written since: the same resources (see `Views`).
            let depth = usize::from(held.dsv != 0);
            f.calls.put_head(head3(C_TARGETS, 1 | (depth as u32) << 8, 1 + depth), held.res[0], held.res[1], 0);
            if f.calls.len() >= FLUSH_WORDS {
                flush(l, f);
            }
            return;
        }
    }
    // SAFETY: COM contract.
    unsafe { resolve_targets(l, f, (held, stamp), n, rtvs, single, dsv) };
}

/// `OMSetRenderTargets` when the views must be read: the resources behind them, read now (the guest may rewrite a
/// view right after the call, [A] PC), and kept for the next call when there is one render target.
///
/// # Safety
/// COM contract of `OMSetRenderTargets`: `n` readable handles (one base handle when `single`), `dsv` null or readable.
#[inline(never)]
unsafe fn resolve_targets(l: &List, f: &mut Front, (held, stamp): (&mut Views, u64), n: u32, rtvs: *const u64, single: i32, dsv: *const u64) {
    if n > 8 || (n > 0 && rtvs.is_null()) {
        return f.fail(E_INVALIDARG);
    }
    let mut p = [0; 9];
    for (i, slot) in p.iter_mut().enumerate().take(n as usize) {
        // SAFETY: readable handles (COM contract): one base handle when `single`, else `n`.
        let h = unsafe { if single != 0 { *rtvs + i as u64 * u64::from(INCREMENT) } else { *rtvs.add(i) } };
        // SAFETY: a handle of a live heap.
        match unsafe { view(h, false) } {
            Some(r) => *slot = r,
            None => return f.fail(E_INVALIDARG),
        }
    }
    // SAFETY: null or a readable handle.
    let depth_view = unsafe { dsv.as_ref() }.copied();
    // SAFETY: a handle of a live heap.
    let depth = match depth_view.map(|h| unsafe { view(h, true) }) {
        None => 0,
        Some(Some(r)) => {
            p[n as usize] = r;
            1
        }
        Some(None) => return f.fail(E_INVALIDARG),
    };
    if n == 1 {
        // SAFETY: one readable handle.
        *held = Views { stamp, rtv: unsafe { *rtvs }, dsv: depth_view.unwrap_or(0), res: [p[0], p[1]] };
    }
    log(l, f, C_TARGETS, n | depth << 8, &p[..(n + depth) as usize]);
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn close(this: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(l) = (unsafe { Com::<List>::from(this) }) else { return E_INVALIDARG };
    let l = &l.body;
    if !l.hold(RECORDING) {
        return E_FAIL;
    }
    // SAFETY: held.
    let f = unsafe { &mut *l.front.get() };
    if f.direct {
        // The rest of the calls, then what ends the recording, into the list's last command buffer.
        flush(l, f);
        let _recording = Section::enter(Section::RECORD, &l.rt.stats);
        // SAFETY: held.
        let rec = unsafe { &mut *l.rec.get() };
        bake::finish(l, rec);
        bake::encode_own(l, rec);
        // Ended whatever the list holds: a buffer left recording could not be begun again.
        if !bake::end_buffer(l, rec) {
            f.fail(E_OUTOFMEMORY);
        }
        f.fail(rec.error);
    }
    // A call that did not fit: the recording is incomplete.
    if f.calls.full() {
        f.fail(E_OUTOFMEMORY);
    }
    if let Some(a) = f.allocator() {
        a.recording.store(false, Ordering::Release);
    }
    let hr = f.error;
    l.state.store(CLOSED, Ordering::Release);
    hr
}

#[cfg_attr(windows, unsafe(link_section = ".text$brec"))]
unsafe extern "system" fn reset(this: *mut c_void, alloc: *mut c_void, pso: *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(l) = (unsafe { Com::<List>::from(this) }) else { return E_INVALIDARG };
    let l = &l.body;
    // Only a closed list resets ([A] PC); the claim is held from here until `Close`.
    if !l.hold(CLOSED) {
        return E_FAIL;
    }
    // SAFETY: held.
    let hr = begin(l, unsafe { &mut *l.front.get() }, alloc, pso);
    l.state.store(if hr == S_OK { RECORDING } else { CLOSED }, Ordering::Release);
    hr
}
