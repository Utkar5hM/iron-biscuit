//! The spec 21 R1 workload (the spec 20 §6 metric, as `guest2`'s): a recording thread records DIRECT lists of draws
//! that sample the streamed 2D textures in their vertex stage, the texture table and the root CBV changed before
//! every draw. This thread submits each list and waits for it before the recorder is woken for the next one.

use crate::d3d::{self, Obj};
use crate::gpu::{Gpu, WAIT_MS, qpc};
use crate::{Failed, Shared, ensure, gpu, hr, note, shaders, shaders2};
use biscuit_guests::slice8::*;
use core::ffi::c_void;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicU32, Ordering::SeqCst};

/// Edge of the render target.
const RT: u32 = 64;
/// Root CBV records (256-byte stride) the draws cycle through.
const CBVS: u32 = 16;

/// What the recording thread reads. The guest thread writes it only while the recorder waits for `start`; the
/// recorder writes `ok` only before it signals `done`.
struct Job {
    alloc: Obj,
    list: Obj,
    root: Obj,
    pso: Obj,
    heaps: [Obj; 2],
    rtv: u64,
    sampler: u64,
    cbv: u64,
    tables: [u64; MAX_TEX],
    n: u32,
    draws: u32,
    ok: bool,
}

static JOB: Shared<Job> = Shared::new(Job {
    alloc: null_mut(),
    list: null_mut(),
    root: null_mut(),
    pso: null_mut(),
    heaps: [null_mut(); 2],
    rtv: 0,
    sampler: 0,
    cbv: 0,
    tables: [0; MAX_TEX],
    n: 0,
    draws: 0,
    ok: false,
});
static QUIT: AtomicU32 = AtomicU32::new(0);
/// The recorder's events (`start`, `done`), read by the thread at its start.
static EVENTS: Shared<[*mut c_void; 2]> = Shared::new([null_mut(); 2]);
/// `WaitForSingleObject` timed out.
const WAIT_TIMEOUT: u32 = 0x102;

/// The recording thread and its events.
pub struct Recorder {
    thread: *mut c_void,
    start: *mut c_void,
    done: *mut c_void,
}

/// One list: allocator reset to the return of `Close`, noted as `N3_RECORD` of kind `REC_DRAW`.
fn record(j: &Job) -> Result<(), Failed> {
    let l = j.list;
    let from = qpc();
    let reset = (d3d::reset_allocator(j.alloc), d3d::reset(l, j.alloc));
    d3d::set_heaps2(l, j.heaps);
    d3d::graphics_root(l, j.root);
    d3d::set_pipeline(l, j.pso);
    d3d::topology(l, 4);
    d3d::viewport(l, &[0.0, 0.0, RT as f32, RT as f32, 0.0, 1.0]);
    d3d::scissor(l, &[0, 0, RT as i32, RT as i32]);
    d3d::target(l, j.rtv);
    d3d::graphics_table(l, 2, j.sampler);
    for k in 0..j.draws {
        d3d::graphics_table(l, 1, j.tables[(k % j.n) as usize]);
        d3d::graphics_cbv(l, 0, j.cbv + 256 * u64::from(k % CBVS));
        d3d::draw(l, 3);
    }
    let closed = d3d::close(l);
    let end = qpc();
    hr!(reset.0);
    hr!(reset.1);
    hr!(closed);
    if let (Some(from), Some(end)) = (from, end) {
        note(N3_RECORD, (end - from) as u64, REC_DRAW << REC_SHIFT | u64::from(j.draws));
    }
    Ok(())
}

unsafe extern "system" fn recorder(param: *mut c_void) -> u32 {
    // SAFETY: `Recorder::new` passes its two events, which outlive this thread.
    let [start, done] = unsafe { *param.cast::<[*mut c_void; 2]>() };
    loop {
        match d3d::WaitForSingleObject(start, WAIT_MS) {
            0 => {}
            WAIT_TIMEOUT => continue,
            _ => return 1,
        }
        if QUIT.load(SeqCst) != 0 {
            return 0;
        }
        // SAFETY: the guest thread does not touch the job between `start` and `done`.
        let job = unsafe { &mut *JOB.get() };
        job.ok = record(job).is_ok();
        d3d::SetEvent(done);
    }
}

impl Recorder {
    /// Creates the draw objects and starts the recording thread; `draws` per list (0: [`DRAWS_PER_LIST`]).
    pub fn new(g: &mut Gpu, draws: u32) -> Result<Self, Failed> {
        ensure!(draws <= MAX_DRAWS);
        let mut root = null_mut();
        hr!(d3d::create_root(g.device, &shaders::DRAW_ROOT, &mut root));
        g.keep(root)?;
        // Blend disabled, solid fill, no culling, depth clip, no depth buffer.
        let blend = d3d::RtBlend { enable: 0, logic: 0, factors: [2, 1, 1, 2, 1, 1], logic_op: 4, mask: 0xF };
        let desc = d3d::GraphicsPso {
            root,
            vs: d3d::Bytecode::of(&shaders::DRAW_VS),
            ps: d3d::Bytecode::of(&shaders2::PIXEL),
            other: [d3d::Bytecode::NONE; 3],
            stream_out: [0; 4],
            alpha_to_coverage: 0,
            independent: 0,
            blend: [blend; 8],
            sample_mask: u32::MAX,
            raster: [3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            depth_enable: 0,
            depth_write: 0,
            depth_func: 2,
            stencil: 0,
            stencil_masks: [0; 2],
            stencil_ops: [1, 1, 1, 8, 1, 1, 1, 8],
            input: [0; 2],
            strip_cut: 0,
            topology_type: 3,
            num_rts: 1,
            rtv_formats: [d3d::R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
            samples: [1, 0],
            node_mask: 0,
            cached: [0; 2],
            flags: 0,
        };
        let mut pso = null_mut();
        hr!(d3d::create_graphics(g.device, &desc, &mut pso));
        g.keep(pso)?;
        let color = g.committed(d3d::HEAP_DEFAULT, &d3d::ResDesc::texture(d3d::R8G8B8A8_UNORM, RT, 1))?;
        let mut rtvs = null_mut();
        hr!(d3d::create_descriptor_heap(g.device, 2, 1, 0, &mut rtvs));
        g.keep(rtvs)?;
        let rtv = d3d::heap_start(rtvs, false);
        d3d::rtv(g.device, color, rtv);
        // Per record: a 0.1-unit triangle at its own place, sampling the texel centre of the middle of the texture.
        let upload = g.buffer(d3d::HEAP_UPLOAD, u64::from(CBVS) * 256)?;
        let mut p = null_mut();
        hr!(d3d::map(upload, &mut p));
        let cbv = d3d::gpu_va(upload);
        ensure!(cbv != 0 && cbv % 256 == 0);
        for k in 0..CBVS {
            let at = (k % 4) as f32 * 0.4 - 0.8;
            let k8 = [at, (k / 4) as f32 * 0.4 - 0.8, 0.1, 0.1, 0.5, 0.5, 0.5, 0.0].map(f32::to_bits);
            // SAFETY: record `k` of the mapped UPLOAD buffer of `CBVS` 256-byte records; nothing reads it yet.
            unsafe { p.cast::<u8>().add(256 * k as usize).cast::<[u32; 8]>().write(k8) };
        }
        let (mut alloc, mut list) = (null_mut(), null_mut());
        hr!(d3d::create_allocator(g.device, d3d::DIRECT, &mut alloc));
        g.keep(alloc)?;
        hr!(d3d::create_list(g.device, d3d::DIRECT, alloc, &mut list));
        g.keep(list)?;
        hr!(d3d::close(list));
        // SAFETY: no recorder runs yet.
        let job = unsafe { &mut *JOB.get() };
        let draws = if draws == 0 { DRAWS_PER_LIST } else { draws };
        *job = Job { alloc, list, root, pso, heaps: g.heaps(), rtv, sampler: g.sampler(), cbv, tables: [0; MAX_TEX], n: 0, draws, ok: false };
        // The render target's first use is a clear.
        g.run(REC_DRAW, |_, l| {
            d3d::clear_color(l, rtv, &[0.0; 4]);
            0
        })?;
        let (start, done) = (d3d::CreateEventW(null(), 0, 0, null()), d3d::CreateEventW(null(), 0, 0, null()));
        ensure!(!start.is_null() && !done.is_null());
        QUIT.store(0, SeqCst);
        // SAFETY: no recorder runs yet.
        unsafe { *EVENTS.get() = [start, done] };
        let thread = d3d::CreateThread(null(), 0, recorder, EVENTS.get().cast(), 0, null_mut());
        if thread.is_null() {
            d3d::CloseHandle(start);
            d3d::CloseHandle(done);
        }
        ensure!(!thread.is_null());
        Ok(Self { thread, start, done })
    }

    /// Records [`DRAW_LISTS`] lists over `tables` (the textures' shader-visible tables) on the recording thread and
    /// executes each on DIRECT; nothing when `tables` is empty.
    pub fn pass(&self, g: &mut Gpu, tables: &[u64]) -> Result<(), Failed> {
        if tables.is_empty() {
            return Ok(());
        }
        ensure!(tables.len() <= MAX_TEX);
        let list = {
            // SAFETY: the recorder waits for `start`; this reference ends before it is set.
            let job = unsafe { &mut *JOB.get() };
            job.tables[..tables.len()].copy_from_slice(tables);
            job.n = tables.len() as u32;
            job.list
        };
        for _ in 0..DRAW_LISTS {
            gpu::LISTS.fetch_add(1, SeqCst);
            d3d::SetEvent(self.start);
            ensure!(d3d::WaitForSingleObject(self.done, WAIT_MS) == 0);
            // SAFETY: the recorder wrote `ok` before `done` and waits for `start` again.
            ensure!(unsafe { (*JOB.get()).ok });
            g.execute(list)?;
        }
        Ok(())
    }

    /// Stops the recording thread and closes its handles. A thread that does not join may still run guest code: its
    /// handles and everything it records with stay as they are, and the entry reports [`RESULT_STRANDED`].
    pub fn stop(self) -> Result<(), Failed> {
        QUIT.store(1, SeqCst);
        d3d::SetEvent(self.start);
        if d3d::WaitForSingleObject(self.thread, WAIT_MS) != 0 {
            crate::STRANDED.store(1, SeqCst);
            ensure!(false);
        }
        for h in [self.thread, self.start, self.done] {
            d3d::CloseHandle(h);
        }
        Ok(())
    }
}
