//! Objects, the four recording threads and the frame loop of `guest2` (see the crate notes).

use crate::d3d::{self, Obj};
use crate::{Failed, Shared, cpu, ensure, hr, note, probe, publish, qpc, shaders};
use biscuit_guests::slice7::*;
use core::ffi::c_void;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicU32, Ordering::SeqCst};

const PAGE: u64 = 0x1_0000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x2000 | 0x4_0000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_PRESERVE_PLACEHOLDER: u32 = 2;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_NOACCESS: u32 = 1;
const PAGE_READWRITE: u32 = 4;
const SEC_COMMIT: u32 = 0x800_0000;
const WAIT_MS: u32 = 60_000;

mod third;
/// Frames before the allocation probe is armed (capacities and caches warm up).
const WARM: u32 = 8;

// UPLOAD buffer layout: vertex constants at 256-byte strides, kernel constants, then the COPY sources.
const UP_PARAMS: u64 = 0x1000;
const UP_SHARED: u64 = 0x2000;
const UP_X: u64 = 0x4000;
const UP_Y: u64 = 0x5000;
const UP_SENTINEL: u64 = 0x6000;
const UP_SCENE: u64 = 0x7000;
const UP_BYTES: u64 = 0x8000;
const REGION: u64 = 4 * REGION_WORDS as u64;

// Shader-visible heap indices: one (input SRV, output UAV) pair per table.
const T_RENAME: u32 = 0;
const T_SHARED: u32 = 2;
const T_PUBLISH_1: u32 = 4;
const T_PUBLISH_2: u32 = 6;
const T_ALIAS_WRITE: u32 = 8;
const T_ALIAS_READ: u32 = 10;

// `outs[i]`: rename A, rename B, publish 1, publish 2, alias read.
const OUTS: usize = 5;

#[repr(C)]
#[derive(Clone, Copy)]
struct Thread {
    alloc: Obj,
    list: Obj,
    start: *mut c_void,
    done: *mut c_void,
    handle: *mut c_void,
}

/// Everything the guest creates. Written by the entry thread; recording threads read it between their events.
#[derive(Clone, Copy)]
struct State {
    device: Obj,
    qd: Obj,
    qc: Obj,
    qy: Obj,
    fd: Obj,
    fc: Obj,
    fy: Obj,
    alloc_copy: Obj,
    alloc_compute: Obj,
    alloc_direct: Obj,
    copy: Obj,
    /// Compute lists: shared tail, rename before, rename after, publish 1, publish 2, alias pair.
    kernel: [Obj; 6],
    prologue: Obj,
    epilogue: Obj,
    rs_compute: Obj,
    rs_graphics: Obj,
    pso_compute: Obj,
    pso_graphics: Obj,
    views: Obj,
    rtvs: Obj,
    dsvs: Obj,
    rtv: u64,
    dsv: u64,
    table: u64,
    step: u64,
    upload: Obj,
    readback: Obj,
    color: Obj,
    depth: Obj,
    heap_default: Obj,
    shared: Obj,
    x: Obj,
    y: Obj,
    outs: [Obj; OUTS],
    /// Alias heaps and buffers: publish buffer, alias writer, alias reader.
    alias_heaps: [Obj; 3],
    alias: [Obj; 3],
    sections: [*mut c_void; 2],
    /// The publish section's second view.
    view: u64,
    up: *mut u8,
    up_va: u64,
    shared_va: u64,
    mapped: *const u8,
    present: Obj,
    threads: [Thread; THREADS as usize],
    third: third::Third,
}

static STATE: Shared<State> = Shared::new(
    // SAFETY: every field is a raw pointer, an integer or an array of them: all zero is a valid value.
    unsafe { core::mem::zeroed() },
);
static FRAME: AtomicU32 = AtomicU32::new(0);
/// Draws each recording thread records per list (`FLAG_DRAWS_SHIFT`).
static LIST_DRAWS: AtomicU32 = AtomicU32::new(DRAWS_PER_LIST);
static QUIT: AtomicU32 = AtomicU32::new(0);
static BROKEN: AtomicU32 = AtomicU32::new(0);

fn state() -> &'static State {
    // SAFETY: the entry thread writes `STATE` only while every recording thread waits for its start event.
    unsafe { &*STATE.get() }
}

fn root_blob<const N: usize, const P: usize>(payload: [u32; P]) -> [u32; N] {
    let mut out = [0u32; N];
    let head = [u32::from_le_bytes(*b"DXBC"), 0, 0, 0, 0, 1, 4 * N as u32, 1, 36, u32::from_le_bytes(*b"RTS0"), 4 * P as u32];
    out[..11].copy_from_slice(&head);
    out[11..].copy_from_slice(&payload);
    out
}

/// Compute root signature: parameter 0 a table {SRV at 0, UAV at 1}, parameter 1 a root CBV.
fn compute_blob() -> [u32; 37] {
    root_blob([1, 2, 24, 0, 0, 0, 0, 0, 48, 2, 0, 96, 2, 56, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0])
}

/// Graphics root signature: two root CBVs (vertex constants, colors).
fn graphics_blob() -> [u32; 27] {
    root_blob([1, 2, 24, 0, 0, 0, 2, 0, 48, 2, 0, 56, 0, 0, 1, 0])
}

fn section() -> Result<*mut c_void, Failed> {
    let s = d3d::CreateFileMappingW(-1, null(), PAGE_READWRITE | SEC_COMMIT, 0, PAGE as u32, null());
    ensure!(!s.is_null());
    Ok(s)
}

fn map_at(section: *mut c_void, at: u64) -> Result<(), Failed> {
    let got = d3d::MapViewOfFile3(section, null_mut(), at as *mut c_void, 0, PAGE as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, null_mut(), 0);
    ensure!(got as u64 == at);
    Ok(())
}

/// Replaces the device view of the DEFAULT buffer at `va` with a view of `section`.
fn adopt(section: *mut c_void, va: u64) -> Result<(), Failed> {
    ensure!(d3d::UnmapViewOfFile2(null_mut(), va as *mut c_void, MEM_PRESERVE_PLACEHOLDER) != 0);
    map_at(section, va)
}

fn handle(s: &State, index: u32) -> u64 {
    s.table + u64::from(index) * s.step
}

/// Writes the (input SRV, output UAV) pair of `table`, telling the host which identity each index takes.
fn pair(s: &State, table: u32, input: Obj, first: u64, output: Obj, out_first: u64) {
    let n = REGION_WORDS as u32;
    note(N_DESC, u64::from(table), d3d::gpu_va(input) + 4 * first);
    d3d::srv(s.device, input, first, n, handle(s, table));
    note(N_DESC_DONE, u64::from(table), 0);
    note(N_DESC, u64::from(table + 1), d3d::gpu_va(output) + 4 * out_first);
    d3d::uav(s.device, output, out_first, n, handle(s, table + 1));
    note(N_DESC_DONE, u64::from(table + 1), 0);
}

fn list(s: &State, ty: u32, alloc: Obj) -> Result<Obj, Failed> {
    let mut l = null_mut();
    hr!(d3d::create_list(s.device, ty, alloc, &mut l));
    hr!(d3d::close(l));
    Ok(l)
}

fn allocator(s: &State, ty: u32) -> Result<Obj, Failed> {
    let mut a = null_mut();
    hr!(d3d::create_allocator(s.device, ty, &mut a));
    Ok(a)
}

fn buffer(s: &State, heap: Obj, offset: u64, bytes: u64) -> Result<Obj, Failed> {
    let mut r = null_mut();
    hr!(d3d::create_placed(s.device, heap, offset, &d3d::ResDesc::buffer(bytes), &mut r));
    Ok(r)
}

fn committed(s: &State, heap: u32, desc: &d3d::ResDesc) -> Result<Obj, Failed> {
    let mut r = null_mut();
    hr!(d3d::create_committed(s.device, heap, desc, &mut r));
    Ok(r)
}

fn create_objects(s: &mut State) -> Result<(), Failed> {
    hr!(d3d::BiscuitD3D12CreateDevice(&d3d::IID_DEVICE, &mut s.device));
    hr!(d3d::create_queue(s.device, d3d::DIRECT, &mut s.qd));
    hr!(d3d::create_queue(s.device, d3d::COMPUTE, &mut s.qc));
    hr!(d3d::create_queue(s.device, d3d::COPY, &mut s.qy));
    hr!(d3d::create_fence(s.device, &mut s.fd));
    hr!(d3d::create_fence(s.device, &mut s.fc));
    hr!(d3d::create_fence(s.device, &mut s.fy));
    s.alloc_copy = allocator(s, d3d::COPY)?;
    s.alloc_compute = allocator(s, d3d::COMPUTE)?;
    s.alloc_direct = allocator(s, d3d::DIRECT)?;
    s.copy = list(s, d3d::COPY, s.alloc_copy)?;
    for i in 0..s.kernel.len() {
        s.kernel[i] = list(s, d3d::COMPUTE, s.alloc_compute)?;
    }
    s.prologue = list(s, d3d::DIRECT, s.alloc_direct)?;
    s.epilogue = list(s, d3d::DIRECT, s.alloc_direct)?;

    hr!(d3d::create_descriptor_heap(s.device, 0, DESCRIPTORS, 1, &mut s.views));
    hr!(d3d::create_descriptor_heap(s.device, 2, 1, 0, &mut s.rtvs));
    hr!(d3d::create_descriptor_heap(s.device, 3, 1, 0, &mut s.dsvs));
    s.step = u64::from(d3d::increment(s.device, 0));
    (s.table, s.rtv, s.dsv) = (d3d::heap_start(s.views, true), d3d::heap_start(s.rtvs, false), d3d::heap_start(s.dsvs, false));
    ensure!(s.table != 0 && s.table == d3d::heap_start(s.views, false) && s.step != 0);

    s.upload = committed(s, d3d::HEAP_UPLOAD, &d3d::ResDesc::buffer(UP_BYTES))?;
    s.readback = committed(s, d3d::HEAP_READBACK, &d3d::ResDesc::buffer(READBACK_BYTES as u64))?;
    s.color = committed(s, d3d::HEAP_DEFAULT, &d3d::ResDesc::texture(d3d::R8G8B8A8_UNORM, RT, 1))?;
    s.depth = committed(s, d3d::HEAP_DEFAULT, &d3d::ResDesc::texture(d3d::D32_FLOAT, RT, 2))?;
    d3d::rtv(s.device, s.color, s.rtv);
    d3d::dsv(s.device, s.depth, s.dsv);

    hr!(d3d::create_heap(s.device, d3d::HEAP_DEFAULT, 8 * PAGE, &mut s.heap_default));
    s.shared = buffer(s, s.heap_default, 0, 2 * REGION)?;
    s.x = buffer(s, s.heap_default, PAGE, REGION)?;
    s.y = buffer(s, s.heap_default, 2 * PAGE, REGION)?;
    for i in 0..OUTS {
        s.outs[i] = buffer(s, s.heap_default, (3 + i as u64) * PAGE, REGION)?;
    }
    for i in 0..3 {
        hr!(d3d::create_heap(s.device, d3d::HEAP_DEFAULT, PAGE, &mut s.alias_heaps[i]));
        s.alias[i] = buffer(s, s.alias_heaps[i], 0, PAGE)?;
    }
    // The publish buffer and the pair that aliases one another become views of guest sections.
    s.sections = [section()?, section()?];
    adopt(s.sections[0], d3d::gpu_va(s.alias[0]))?;
    adopt(s.sections[1], d3d::gpu_va(s.alias[1]))?;
    adopt(s.sections[1], d3d::gpu_va(s.alias[2]))?;
    s.third = third::create(s)?;
    let at = d3d::VirtualAlloc2(null_mut(), null_mut(), PAGE as usize, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, null_mut(), 0);
    ensure!(!at.is_null());
    s.view = at as u64;
    map_at(s.sections[0], s.view)?;

    let mut p = null_mut();
    hr!(d3d::map(s.upload, &mut p));
    s.up = p.cast();
    hr!(d3d::map(s.readback, &mut p));
    s.mapped = p.cast_const().cast();
    s.up_va = d3d::gpu_va(s.upload);
    s.shared_va = d3d::gpu_va(s.shared);
    ensure!(s.up_va % 256 == 0 && s.shared_va % 256 == 0 && s.up_va != 0 && s.shared_va != 0);

    pair(s, T_SHARED, s.shared, 0, s.shared, REGION_WORDS as u64);
    pair(s, T_PUBLISH_1, s.alias[0], 0, s.outs[2], 0);
    pair(s, T_PUBLISH_2, s.alias[0], 0, s.outs[3], 0);
    pair(s, T_ALIAS_WRITE, s.x, 0, s.alias[1], 0);
    pair(s, T_ALIAS_READ, s.alias[2], 0, s.outs[4], 0);
    pair(s, T_RENAME, s.x, 0, s.outs[0], 0);

    let blob = compute_blob();
    hr!(d3d::create_root(s.device, &blob, &mut s.rs_compute));
    let blob = graphics_blob();
    hr!(d3d::create_root(s.device, &blob, &mut s.rs_graphics));
    Ok(())
}

fn create_pipelines(s: &mut State) -> Result<(), Failed> {
    let c = d3d::ComputePso { root: s.rs_compute, cs: d3d::Bytecode::of(&shaders::COMPUTE), node_mask: 0, cached: [0; 2], flags: 0 };
    hr!(d3d::create_compute(s.device, &c, &mut s.pso_compute));
    // Blend ONE/ZERO/ADD (disabled), solid fill, no culling, depth clip, depth test LESS with writes.
    let blend = d3d::RtBlend { enable: 0, logic: 0, factors: [2, 1, 1, 2, 1, 1], logic_op: 4, mask: 0xF };
    let g = d3d::GraphicsPso {
        root: s.rs_graphics,
        vs: d3d::Bytecode::of(&shaders::VERTEX),
        ps: d3d::Bytecode::of(&shaders::PIXEL),
        other: [d3d::Bytecode::NONE; 3],
        stream_out: [0; 4],
        alpha_to_coverage: 0,
        independent: 0,
        blend: [blend; 8],
        sample_mask: u32::MAX,
        raster: [3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        depth_enable: 1,
        depth_write: 1,
        depth_func: 2,
        stencil: 0,
        stencil_masks: [0; 2],
        stencil_ops: [1, 1, 1, 8, 1, 1, 1, 8],
        input: [0; 2],
        strip_cut: 0,
        topology_type: 3,
        num_rts: 1,
        rtv_formats: [d3d::R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: d3d::D32_FLOAT,
        samples: [1, 0],
        node_mask: 0,
        cached: [0; 2],
        flags: 0,
    };
    hr!(d3d::create_graphics(s.device, &g, &mut s.pso_graphics));
    Ok(())
}

/// One recording thread's list of one frame.
fn record_thread(s: &State, t: u32, frame: u32) -> Result<(), Failed> {
    let th = &s.threads[t as usize];
    let l = th.list;
    let draws = LIST_DRAWS.load(SeqCst);
    // This thread's CPU over the list, read outside the timed span so the `N_RECORD` metric stays as it was.
    let cpu_from = cpu();
    if frame >= WARM {
        probe(true);
    }
    let from = qpc();
    let reset = (d3d::reset_allocator(th.alloc), d3d::reset(l, th.alloc));
    d3d::graphics_root(l, s.rs_graphics);
    d3d::set_pipeline(l, s.pso_graphics);
    d3d::topology(l, 4);
    d3d::viewport(l, &[0.0, 0.0, RT as f32, RT as f32, 0.0, 1.0]);
    d3d::scissor(l, &[0, 0, RT as i32, RT as i32]);
    d3d::targets(l, s.rtv, s.dsv);
    let setup = qpc();
    for k in 0..draws {
        let d = t * DRAWS_PER_LIST + k % DRAWS_PER_LIST;
        d3d::graphics_cbv(l, 0, s.up_va + 256 * u64::from(d));
        d3d::graphics_cbv(l, 1, s.shared_va + REGION + 4 * u64::from(color_word(d)));
        d3d::draw(l, 3);
    }
    let looped = qpc();
    let closed = d3d::close(l);
    let end = qpc();
    let ticks = end - from;
    probe(false);
    let cycles = cpu() - cpu_from;
    hr!(reset.0);
    hr!(reset.1);
    hr!(closed);
    note(N_RECORD, ticks as u64, u64::from(draws));
    let part = |a: i64, b: i64| (b - a) as u64 & 0xFFFF_FFFF;
    note(N_RECORD_PARTS, part(from, setup) << 32 | part(setup, looped), part(looped, end));
    note(N_THREAD_CPU, cycles, 0);
    Ok(())
}

unsafe extern "system" fn thread_main(param: *mut c_void) -> u32 {
    let t = param as usize as u32;
    loop {
        let th = state().threads[t as usize];
        if d3d::WaitForSingleObject(th.start, WAIT_MS) != 0 || QUIT.load(SeqCst) != 0 {
            break;
        }
        if record_thread(state(), t, FRAME.load(SeqCst)).is_err() {
            BROKEN.store(1, SeqCst);
        }
        d3d::SetEvent(th.done);
    }
    0
}

fn start_threads(s: &mut State) -> Result<(), Failed> {
    for t in 0..THREADS as usize {
        let alloc = allocator(s, d3d::DIRECT)?;
        let list = list(s, d3d::DIRECT, alloc)?;
        let (start, done) = (d3d::CreateEventW(null(), 0, 0, null()), d3d::CreateEventW(null(), 0, 0, null()));
        ensure!(!start.is_null() && !done.is_null());
        s.threads[t] = Thread { alloc, list, start, done, handle: null_mut() };
        let h = d3d::CreateThread(null(), 0, thread_main, t as *mut c_void, 0, null_mut());
        ensure!(!h.is_null());
        s.threads[t].handle = h;
    }
    Ok(())
}

fn submit(queue: Obj, lists: &[Obj]) {
    let from = qpc();
    d3d::execute(queue, lists);
    note(N_SUBMIT, (qpc() - from) as u64, 0);
}

/// Writes `words` words of `f(i)` at `at`.
///
/// # Safety
/// `at` is mapped, writable and at least `words` words long.
unsafe fn fill(at: *mut u8, words: usize, f: impl Fn(u32) -> u32) {
    let p = at.cast::<u32>();
    for i in 0..words {
        // SAFETY: caller contract.
        unsafe { p.add(i).write_volatile(f(i as u32)) };
    }
}

fn write_upload(s: &State, v: u32) {
    // SAFETY: the UPLOAD buffer is mapped for `UP_BYTES`; the previous frame's readers all completed.
    unsafe {
        for d in 0..DRAWS {
            let g = geometry(v, d);
            fill(s.up.add(256 * d as usize), 8, |i| g[i as usize].to_bits());
        }
        fill(s.up.add(UP_PARAMS as usize), 2, |i| if i == 0 { elements(v) } else { addend(v) });
        let n = REGION_WORDS;
        fill(s.up.add(UP_SHARED as usize), n, |i| input(Stream::Shared, v, i));
        fill(s.up.add(UP_SHARED as usize + 4 * n), n, |_| SENTINEL);
        fill(s.up.add(UP_X as usize), n, |i| input(Stream::X, v, i));
        fill(s.up.add(UP_Y as usize), n, |i| input(Stream::Y, v, i));
        fill(s.up.add(UP_SENTINEL as usize), n, |_| SENTINEL);
        fill(s.up.add(UP_SCENE as usize), n, |i| input(Stream::Scene, v, i));
    }
}

/// Writes the publish section through its second view and publishes it.
fn publish_view(s: &State, stream: Stream, v: u32) -> Result<(), Failed> {
    // SAFETY: `s.view` is this guest's read-write view of one page.
    unsafe { fill(s.view as *mut u8, REGION_WORDS, |i| input(stream, v, i)) };
    ensure!(publish(s.view, PAGE));
    Ok(())
}

fn record_copy(s: &State) -> Result<(), Failed> {
    hr!(d3d::reset_allocator(s.alloc_copy));
    hr!(d3d::reset(s.copy, s.alloc_copy));
    d3d::copy_buffer(s.copy, s.shared, 0, s.upload, UP_SHARED, 2 * REGION);
    d3d::copy_buffer(s.copy, s.x, 0, s.upload, UP_X, REGION);
    d3d::copy_buffer(s.copy, s.y, 0, s.upload, UP_Y, REGION);
    for i in 0..OUTS {
        d3d::copy_buffer(s.copy, s.outs[i], 0, s.upload, UP_SENTINEL, REGION);
    }
    hr!(d3d::close(s.copy));
    Ok(())
}

/// Records one compute list dispatching the tail kernel over each table of `tables`, and submits it.
fn kernel(s: &State, which: usize, tables: &[u32], v: u32, armed: bool) -> Result<(), Failed> {
    let l = s.kernel[which];
    if armed {
        probe(true);
    }
    let reset = d3d::reset(l, s.alloc_compute);
    d3d::compute_root(l, s.rs_compute);
    d3d::set_heaps(l, s.views);
    d3d::set_pipeline(l, s.pso_compute);
    for &t in tables {
        d3d::compute_table(l, 0, handle(s, t));
        d3d::compute_cbv(l, 1, s.up_va + UP_PARAMS);
        d3d::dispatch(l, elements(v).div_ceil(GROUP));
    }
    let closed = d3d::close(l);
    probe(false);
    hr!(reset);
    hr!(closed);
    note(N_READS, tables.iter().fold(0, |m, &t| m | 3 << t), 0);
    submit(s.qc, &[l]);
    note(N_READS_DONE, 0, 0);
    Ok(())
}

fn compute_work(s: &State, v: u32, armed: bool, first: bool) -> Result<(), Failed> {
    hr!(d3d::reset_allocator(s.alloc_compute));
    // The alias view is published before the first compute submission of the frame.
    publish_view(s, Stream::PublishFirst, v)?;
    kernel(s, 0, &[T_SHARED], v, armed)?;
    // Rename: the table is rewritten while the list that read it is in flight.
    pair(s, T_RENAME, s.x, 0, s.outs[0], 0);
    kernel(s, 1, &[T_RENAME], v, armed)?;
    if armed {
        probe(true);
    }
    pair(s, T_RENAME, s.y, 0, s.outs[1], 0);
    probe(false);
    kernel(s, 2, &[T_RENAME], v, armed)?;
    // Mid-frame publish: the second dispatch must see the second contents, the first one the first.
    kernel(s, 3, &[T_PUBLISH_1], v, armed)?;
    publish_view(s, Stream::PublishSecond, v)?;
    kernel(s, 4, &[T_PUBLISH_2], v, armed)?;
    // Written through one alias, read through the other, no guest barrier: the owner places it. The aliased read
    // cuts a segment, so this list is armed from its first use (the allocator's buffers exist before any recording).
    kernel(s, 5, &[T_ALIAS_WRITE, T_ALIAS_READ], v, armed || first)
}

fn direct_work(s: &State, frame: u32, value: u64) -> Result<(), Failed> {
    FRAME.store(frame, SeqCst);
    let cpu_from = cpu();
    let from = qpc();
    for t in &s.threads {
        ensure!(d3d::SetEvent(t.start) != 0);
    }
    for t in &s.threads {
        ensure!(d3d::WaitForSingleObject(t.done, WAIT_MS) == 0);
    }
    ensure!(BROKEN.load(SeqCst) == 0);

    hr!(d3d::reset_allocator(s.alloc_direct));
    hr!(d3d::reset(s.prologue, s.alloc_direct));
    d3d::barrier(s.prologue);
    d3d::clear_color(s.prologue, s.rtv, &CLEAR);
    d3d::clear_depth(s.prologue, s.dsv, 1.0);
    hr!(d3d::close(s.prologue));

    let e = s.epilogue;
    hr!(d3d::reset(e, s.alloc_direct));
    d3d::barrier(e);
    let dst = d3d::CopyLocation { res: s.readback, ty: 1, offset: 0, format: d3d::R8G8B8A8_UNORM, width: RT, height: RT, depth: 1, row_pitch: RT * 4 };
    let src = d3d::CopyLocation { res: s.color, ty: 0, offset: 0, format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 };
    d3d::copy_texture(e, &dst, &src);
    let at = |i: u64| RT_BYTES as u64 + i * REGION;
    d3d::copy_buffer(e, s.readback, at(0), s.shared, REGION, REGION);
    for i in 0..OUTS {
        d3d::copy_buffer(e, s.readback, at(1 + i as u64), s.outs[i], 0, REGION);
    }
    hr!(d3d::close(e));

    let t = &s.threads;
    submit(s.qd, &[s.prologue, t[3].list, t[2].list, t[1].list, t[0].list, e]);
    let submitted = qpc();
    let cycles = cpu() - cpu_from;
    note(N_DIRECT, (submitted - from) as u64, cycles);
    hr!(d3d::signal(s.qd, s.fd, value));
    Ok(())
}

fn one_frame(h: &Host2, s: &State, frame: u32) -> Result<bool, Failed> {
    let v = frame % VARIANTS;
    // Values 0 and 1 are the creation value and the setup signal.
    let value = u64::from(frame) + 2;
    write_upload(s, v);
    // First, before this frame orders any queue behind another: only the owner's own waits order the scene.
    third::run(s)?;
    record_copy(s)?;
    submit(s.qy, &[s.copy]);
    hr!(d3d::signal(s.qy, s.fy, value));
    hr!(d3d::wait(s.qc, s.fy, value));
    compute_work(s, v, frame >= WARM, frame == 0)?;
    hr!(d3d::signal(s.qc, s.fc, value));
    hr!(d3d::wait(s.qd, s.fc, value));
    direct_work(s, frame, value)?;
    if h.flags & FLAG_PRESENT != 0 {
        let plane = Plane { resource: s.color, src: [0, 0, RT as i32, RT as i32], interval: 1 };
        hr!(d3d::present(s.present, &plane));
    }
    hr!(d3d::block_until(s.fd, value));
    third::collect(s);
    // SAFETY: the host's callback; the READBACK buffer is mapped for `READBACK_BYTES` and its writer completed.
    Ok(unsafe { (h.frame)(frame, s.mapped, READBACK_BYTES as u64) } == 0)
}

/// The first submission applies the heaps' binds and the guest views before anything records against them.
fn flush_setup(s: &State) -> Result<(), Failed> {
    // SAFETY: `s.view` is mapped; the alias writer's range is this guest's own mapped view too.
    unsafe {
        fill(s.view as *mut u8, REGION_WORDS, |_| 0);
        fill(d3d::gpu_va(s.alias[1]) as *mut u8, REGION_WORDS, |_| 0);
    }
    ensure!(publish(s.view, PAGE));
    ensure!(publish(d3d::gpu_va(s.alias[1]), PAGE));
    hr!(d3d::reset_allocator(s.alloc_compute));
    hr!(d3d::reset(s.kernel[0], s.alloc_compute));
    hr!(d3d::close(s.kernel[0]));
    submit(s.qc, &[s.kernel[0]]);
    hr!(d3d::signal(s.qc, s.fc, 1));
    hr!(d3d::block_until(s.fc, 1));
    Ok(())
}

/// Stops and joins every started recording thread, closing its handles. A thread that does not join may still run
/// guest code: it and everything after it stay as they are, and the entry reports [`RESULT_STRANDED`].
fn join(s: &State) -> Result<(), Failed> {
    QUIT.store(1, SeqCst);
    for t in s.threads.iter().filter(|t| !t.handle.is_null()) {
        d3d::SetEvent(t.start);
        if d3d::WaitForSingleObject(t.handle, WAIT_MS) != 0 {
            crate::STRANDED.store(1, SeqCst);
            ensure!(false);
        }
        for h in [t.handle, t.start, t.done] {
            ensure!(d3d::CloseHandle(h) != 0);
        }
    }
    Ok(())
}

/// Releases everything once [`join`] joined every recording thread.
fn teardown(s: &State) -> Result<(), Failed> {
    for t in &s.threads {
        d3d::release(t.list);
        d3d::release(t.alloc);
    }
    d3d::BiscuitD3D12Shutdown();
    d3d::release(s.present);
    third::release(&s.third)?;
    for o in s.kernel.into_iter().chain([s.prologue, s.epilogue, s.alloc_compute, s.alloc_direct]) {
        d3d::release(o);
    }
    for o in [s.pso_compute, s.pso_graphics, s.rs_compute, s.rs_graphics, s.views, s.rtvs, s.dsvs] {
        d3d::release(o);
    }
    for o in s.outs.into_iter().chain(s.alias).chain([s.shared, s.x, s.y, s.upload, s.readback, s.color, s.depth]) {
        d3d::release(o);
    }
    for o in s.alias_heaps.into_iter().chain([s.heap_default]) {
        d3d::release(o);
    }
    ensure!(d3d::UnmapViewOfFile2(null_mut(), s.view as *mut c_void, MEM_PRESERVE_PLACEHOLDER) != 0);
    ensure!(d3d::VirtualFree(s.view as *mut c_void, 0, MEM_RELEASE) != 0);
    for h in s.sections {
        ensure!(d3d::CloseHandle(h) != 0);
    }
    // The graveyard frees behind the GPU; one empty submission then carries the unbinds those frees queued.
    d3d::BiscuitD3D12Shutdown();
    hr!(d3d::reset_allocator(s.alloc_copy));
    hr!(d3d::reset(s.copy, s.alloc_copy));
    hr!(d3d::close(s.copy));
    submit(s.qy, &[s.copy]);
    d3d::BiscuitD3D12Shutdown();
    for o in [s.copy, s.alloc_copy, s.fd, s.fc, s.fy, s.qd, s.qc, s.qy, s.device] {
        d3d::release(o);
    }
    d3d::BiscuitD3D12Shutdown();
    Ok(())
}

fn probe_sampler(device: Obj) -> Result<(), Failed> {
    let mut heap = null_mut();
    hr!(d3d::create_descriptor_heap(device, 1, 1, 1, &mut heap));
    let dest = d3d::heap_start(heap, false);
    let nearest_clamp = [0, 3, 3, 3, 0, 1, 8, 0, 0, 0, 0, 0, 0];
    d3d::create_sampler(device, &nearest_clamp, dest);
    probe(true);
    d3d::create_sampler(device, &nearest_clamp, dest);
    probe(false);
    d3d::release(heap);
    Ok(())
}

/// First use, armed: resetting a closed list while another list of the same allocator records is refused (the closed
/// list gave its claim back and must not release the recorder's), and the allocator's preallocated command buffers
/// end in a refusal, never a grow.
fn probe_lists(device: Obj) -> Result<(), Failed> {
    const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
    const E_OUTOFMEMORY: i32 = 0x8007_000E_u32 as i32;
    let (mut a, mut closed, mut open) = (null_mut(), null_mut(), null_mut());
    hr!(d3d::create_allocator(device, d3d::COPY, &mut a));
    hr!(d3d::create_list(device, d3d::COPY, a, &mut closed));
    hr!(d3d::close(closed));
    hr!(d3d::create_list(device, d3d::COPY, a, &mut open));
    probe(true);
    let stolen = d3d::reset(closed, a);
    let done = d3d::close(open);
    let retry = d3d::reset(closed, a);
    let done_retry = d3d::close(closed);
    let mut refused = 0;
    for _ in 0..1024 {
        refused = d3d::reset(open, a);
        if refused != 0 || d3d::close(open) != 0 {
            break;
        }
    }
    let reset = d3d::reset_allocator(a);
    probe(false);
    for o in [closed, open, a] {
        d3d::release(o);
    }
    ensure!(stolen == E_INVALIDARG);
    hr!(done);
    hr!(retry);
    hr!(done_retry);
    ensure!(refused == E_OUTOFMEMORY);
    hr!(reset);
    Ok(())
}

pub fn run(h: &Host2) -> Result<(), Failed> {
    // SAFETY: no recording thread exists yet: this thread has exclusive access to `STATE`.
    let s = unsafe { &mut *STATE.get() };
    create_objects(s)?;
    probe_sampler(s.device)?;
    probe_lists(s.device)?;
    let compiled_from = qpc();
    create_pipelines(s)?;
    note(N_PREWARM, (qpc() - compiled_from) as u64, 0);
    if h.flags & FLAG_PRESENT != 0 {
        hr!(d3d::query(s.qd, &d3d::IID_PRESENT, &mut s.present));
    }
    flush_setup(s)?;
    if h.flags >> FLAG_DRAWS_SHIFT != 0 {
        LIST_DRAWS.store(h.flags >> FLAG_DRAWS_SHIFT, SeqCst);
    }
    let started = start_threads(s);
    let s = state();
    // Every started thread is joined before the guest returns, whatever the frames did.
    let ran = started.and_then(|()| frames(h, s, compiled_from));
    let joined = join(s);
    ran?;
    joined?;
    teardown(s)
}

fn frames(h: &Host2, s: &State, compiled_from: i64) -> Result<(), Failed> {
    for frame in 0..h.frames {
        let from = qpc();
        let go = one_frame(h, s, frame)?;
        note(N_FRAME, (qpc() - from) as u64, u64::from(frame));
        if frame == 0 {
            note(N_PSO, (qpc() - compiled_from) as u64, 0);
        }
        if !go {
            return Ok(());
        }
    }
    if h.flags & FLAG_FENCES != 0 {
        return fences(h, s);
    }
    Ok(())
}

/// Spec 24 H0 item 4: the last frame's COPY list submitted again [`FENCE_ROUNDS`] times per wait path, the paths taking
/// turns so drift spreads over all three; each submission is timed from `ExecuteCommandLists` to the waiter's return.
fn fences(h: &Host2, s: &State) -> Result<(), Failed> {
    let event = d3d::CreateEventW(null(), 0, 0, null());
    ensure!(!event.is_null());
    // Values up to `frames + 1` signalled the frames.
    let first = u64::from(h.frames) + 2;
    let timed = (|| -> Result<(), Failed> {
        for round in 0..3 * FENCE_ROUNDS {
            let (value, path) = (first + u64::from(round), u64::from(round % 3));
            let from = qpc();
            d3d::execute(s.qy, &[s.copy]);
            hr!(d3d::signal(s.qy, s.fy, value));
            match path {
                FENCE_SPIN => while d3d::completed(s.fy) < value {},
                FENCE_BLOCK => hr!(d3d::block_until(s.fy, value)),
                _ => {
                    hr!(d3d::set_event(s.fy, value, event));
                    ensure!(d3d::WaitForSingleObject(event, WAIT_MS) == 0);
                }
            }
            note(N_FENCE, (qpc() - from) as u64, path);
        }
        Ok(())
    })();
    ensure!(d3d::CloseHandle(event) != 0);
    timed
}
