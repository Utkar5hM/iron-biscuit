//! The D3D12 side of `guest3`: its objects, one-list submissions on the DIRECT queue, fence waits that are always
//! bounded, and the texture sampling pass.

use crate::d3d::{self, Obj};
use crate::{Failed, Shared, ensure, hr, note, shaders};
use biscuit_guests::slice8::*;
use core::ffi::c_void;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicU32, Ordering::SeqCst};

/// Longest wait for any fence or status entry.
pub const WAIT_MS: u32 = 60_000;
/// Bytes of the READBACK buffer.
pub const READBACK: u64 = 32 << 20;
/// Bytes of the sampled-texel buffer.
pub const SAMPLED: u64 = 16 << 20;
/// Most COM objects the guest releases at the end.
const KEEP: usize = 96;
/// The objects to release, outside [`Gpu`] so no frame of this guest needs a stack probe.
static KEPT: Shared<[Obj; KEEP]> = Shared::new([core::ptr::null_mut(); KEEP]);
/// Lists [`Gpu::run`] began.
pub static LISTS: AtomicU32 = AtomicU32::new(0);

/// The performance counter (`None`: the query failed).
pub fn qpc() -> Option<i64> {
    let mut t = 0i64;
    (d3d::QueryPerformanceCounter(&mut t) != 0).then_some(t)
}

/// Everything the guest creates on the device.
pub struct Gpu {
    pub device: Obj,
    pub queue: Obj,
    fence: Obj,
    value: u64,
    alloc: Obj,
    list: Obj,
    pub event: *mut c_void,
    root: Obj,
    /// 2D and 3D sampling kernels.
    pso: [Obj; 2],
    views: Obj,
    samplers: Obj,
    view_start: (u64, u64),
    step: u64,
    sampler_gpu: u64,
    pub sampled: Obj,
    pub readback: Obj,
    pub mapped: *const u8,
    kept: usize,
}

/// Waits until `fence` reaches `value`, bounded by [`WAIT_MS`], and tells the host.
pub fn wait_fence(fence: Obj, value: u64, event: *mut c_void) -> Result<(), Failed> {
    hr!(d3d::set_event(fence, value, event));
    let ok = d3d::WaitForSingleObject(event, WAIT_MS) == 0;
    note(N3_FENCE, value, u64::from(ok));
    ensure!(ok);
    ensure!(d3d::completed(fence) >= value);
    Ok(())
}

impl Gpu {
    /// Remembers `o` for release at the end.
    pub fn keep(&mut self, o: Obj) -> Result<Obj, Failed> {
        ensure!(self.kept < KEEP);
        // SAFETY: in range; this guest's one thread.
        unsafe { (*KEPT.get())[self.kept] = o };
        self.kept += 1;
        Ok(o)
    }

    pub fn committed(&mut self, heap: u32, desc: &d3d::ResDesc) -> Result<Obj, Failed> {
        let mut r = null_mut();
        hr!(d3d::create_committed(self.device, heap, desc, &mut r));
        self.keep(r)
    }

    pub fn buffer(&mut self, heap: u32, bytes: u64) -> Result<Obj, Failed> {
        self.committed(heap, &d3d::ResDesc::buffer(bytes))
    }

    pub fn fence(&mut self) -> Result<Obj, Failed> {
        let mut f = null_mut();
        hr!(d3d::create_fence(self.device, &mut f));
        self.keep(f)
    }

    pub fn new() -> Result<Self, Failed> {
        // SAFETY: every field is a raw pointer, an integer or an array of them: all zero is a valid value.
        let mut s: Self = unsafe { core::mem::zeroed() };
        hr!(d3d::BiscuitD3D12CreateDevice(&d3d::IID_DEVICE, &mut s.device));
        // The submission objects are released last, after the submission that carries the unbinds.
        hr!(d3d::create_queue(s.device, d3d::DIRECT, &mut s.queue));
        hr!(d3d::create_fence(s.device, &mut s.fence));
        hr!(d3d::create_allocator(s.device, d3d::DIRECT, &mut s.alloc));
        hr!(d3d::create_list(s.device, d3d::DIRECT, s.alloc, &mut s.list));
        hr!(d3d::close(s.list));
        s.event = d3d::CreateEventW(null(), 0, 0, null());
        ensure!(!s.event.is_null());
        hr!(d3d::create_root(s.device, &shaders::ROOT, &mut s.root));
        s.keep(s.root)?;
        for (i, words) in [&shaders::SAMPLE_2D, &shaders::SAMPLE_3D].into_iter().enumerate() {
            let desc = d3d::ComputePso { root: s.root, cs: d3d::Bytecode::of(words), node_mask: 0, cached: [0; 2], flags: 0 };
            hr!(d3d::create_compute(s.device, &desc, &mut s.pso[i]));
            s.keep(s.pso[i])?;
        }
        hr!(d3d::create_descriptor_heap(s.device, 0, 2 * MAX_TEX as u32, 1, &mut s.views));
        s.keep(s.views)?;
        hr!(d3d::create_descriptor_heap(s.device, 1, 1, 1, &mut s.samplers));
        s.keep(s.samplers)?;
        // Point filtering, clamp, comparison NEVER, LOD 0 to 1000.
        let mut sampler = [0u32; 13];
        sampler[1..4].copy_from_slice(&[3, 3, 3]);
        sampler[5] = 1;
        sampler[6] = 1;
        sampler[12] = 1000.0f32.to_bits();
        d3d::create_sampler(s.device, &sampler, d3d::heap_start(s.samplers, false));
        s.view_start = (d3d::heap_start(s.views, false), d3d::heap_start(s.views, true));
        s.sampler_gpu = d3d::heap_start(s.samplers, true);
        s.step = u64::from(d3d::increment(s.device, 0));
        s.sampled = s.buffer(d3d::HEAP_DEFAULT, SAMPLED)?;
        s.readback = s.buffer(d3d::HEAP_READBACK, READBACK)?;
        let mut p = null_mut();
        hr!(d3d::map(s.readback, &mut p));
        s.mapped = p.cast();
        Ok(s)
    }

    /// Records `f` into the list, executes it on DIRECT and waits for it; `f` returns the commands of `kind`
    /// (`REC_*`) it recorded. The recording, allocator reset to `Close`, is noted as `N3_RECORD`.
    pub fn run(&mut self, kind: u64, f: impl FnOnce(&Self, Obj) -> u32) -> Result<(), Failed> {
        LISTS.fetch_add(1, SeqCst);
        let from = qpc();
        hr!(d3d::reset_allocator(self.alloc));
        hr!(d3d::reset(self.list, self.alloc));
        let commands = f(self, self.list);
        let closed = d3d::close(self.list);
        let end = qpc();
        hr!(closed);
        if let (Some(from), Some(end)) = (from, end) {
            note(N3_RECORD, (end - from) as u64, kind << REC_SHIFT | u64::from(commands));
        }
        self.execute(self.list)
    }

    /// Executes the closed `list` on DIRECT and waits for it.
    pub fn execute(&mut self, list: Obj) -> Result<(), Failed> {
        d3d::execute(self.queue, &[list]);
        self.value += 1;
        hr!(d3d::signal(self.queue, self.fence, self.value));
        wait_fence(self.fence, self.value, self.event)
    }

    /// One copy of `bytes` bytes from the start of `src` to the start of `dst`, executed on DIRECT and waited for.
    pub fn copy(&mut self, dst: Obj, src: Obj, bytes: u64) -> Result<(), Failed> {
        self.run(REC_COPY, |_, l| {
            d3d::copy_buffer(l, dst, 0, src, 0, bytes);
            1
        })
    }

    /// The (SRV, UAV) table of texture `index`.
    pub fn views(&self, index: u32, texture: Obj) {
        let at = self.view_start.0 + u64::from(2 * index) * self.step;
        d3d::srv_texture(self.device, texture, at);
        d3d::uav(self.device, self.sampled, 0, (SAMPLED / 4) as u32, at + self.step);
    }

    /// The shader-visible table of texture `index` (its SRV first).
    pub fn table(&self, index: u32) -> u64 {
        self.view_start.1 + u64::from(2 * index) * self.step
    }

    /// The sampler table.
    pub fn sampler(&self) -> u64 {
        self.sampler_gpu
    }

    /// The shader-visible heaps (views, samplers).
    pub fn heaps(&self) -> [Obj; 2] {
        [self.views, self.samplers]
    }

    /// Records the sampling of one plane of one mip of texture `index` into words from `first`; `slice` is
    /// `Some((z, depth))` of the level for a 3D texture.
    pub fn sample(&self, l: Obj, index: u32, [w, h]: [u32; 2], mip: u32, slice: Option<(u32, u32)>, first: u32) {
        d3d::set_heaps2(l, self.heaps());
        d3d::compute_root(l, self.root);
        d3d::set_pipeline(l, self.pso[usize::from(slice.is_some())]);
        d3d::compute_table(l, 0, self.table(index));
        d3d::compute_table(l, 1, self.sampler_gpu);
        let across = slice.map_or(0.0, |(z, d)| (z as f32 + 0.5) / d as f32);
        let k = [w, h, (1.0 / w as f32).to_bits(), (1.0 / h as f32).to_bits(), (mip as f32).to_bits(), first, across.to_bits()];
        d3d::compute_constants(l, 2, &k);
        d3d::dispatch2(l, w.div_ceil(8), h.div_ceil(8));
        d3d::barrier(l);
    }

    /// A committed DEFAULT buffer the caller releases itself.
    pub fn loose_buffer(&self, bytes: u64) -> Result<Obj, Failed> {
        let mut r = null_mut();
        hr!(d3d::create_committed(self.device, d3d::HEAP_DEFAULT, &d3d::ResDesc::buffer(bytes), &mut r));
        Ok(r)
    }

    /// Releases every object and the device.
    pub fn release(mut self) -> Result<(), Failed> {
        while self.kept > 0 {
            self.kept -= 1;
            // SAFETY: as in `keep`.
            d3d::release(unsafe { (*KEPT.get())[self.kept] });
        }
        // The graveyard frees behind the GPU; one empty submission then carries the unbinds those frees queued.
        d3d::BiscuitD3D12Shutdown();
        self.run(REC_COPY, |_, _| 0)?;
        for o in [self.list, self.alloc, self.fence, self.queue] {
            d3d::release(o);
        }
        d3d::CloseHandle(self.event);
        d3d::release(self.device);
        d3d::BiscuitD3D12Shutdown();
        Ok(())
    }
}
