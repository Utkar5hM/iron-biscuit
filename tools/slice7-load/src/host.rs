//! The host half of the `guest2` fixture ABI: the callbacks, the byte comparison of every frame, the telemetry
//! samples and the allocation probe of the recording and descriptor paths.

use crate::causal;
use crate::window::AppWindow;
use biscuit_guests::slice7::*;
use biscuit_os::Xmem;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
}

/// Allocations made by this process's Rust allocator while the calling thread was armed.
static ALLOCS: AtomicU64 = AtomicU64::new(0);
/// Armed regions entered (a probe that never armed proves nothing).
static REGIONS: AtomicU64 = AtomicU64::new(0);

/// Runs the harness's own instrumentation with the probe off: the shim's bookkeeping is not the runtime's.
pub fn unprobed<R>(f: impl FnOnce() -> R) -> R {
    let armed = ARMED.try_with(|a| a.replace(false)).unwrap_or(false);
    let r = f();
    let _ = ARMED.try_with(|a| a.set(armed));
    r
}

fn count() {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
    }
}

/// The process allocator, counting while armed. The frontend is in this process, so its allocations are seen; the
/// Vulkan driver's own allocator is not.
struct Probe;

// SAFETY: every method forwards to `System` unchanged; counting touches only an atomic and a const thread local.
unsafe impl GlobalAlloc for Probe {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count();
        // SAFETY: caller contract.
        unsafe { System.alloc(l) }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        count();
        // SAFETY: caller contract.
        unsafe { System.alloc_zeroed(l) }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: caller contract.
        unsafe { System.dealloc(p, l) }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        count();
        // SAFETY: caller contract.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static ALLOCATOR: Probe = Probe;

/// What one device run collected.
#[derive(Default)]
pub struct Log {
    /// Expected readback per variant.
    pub expected: Vec<Vec<u8>>,
    pub frames: u32,
    pub wrong_frames: u32,
    /// Frames whose third-queue observer region differs.
    pub observer_wrong: u32,
    /// The first difference, described.
    pub first_wrong: Option<String>,
    pub stop_on_wrong: bool,
    pub drop_publish: bool,
    pub dropped_publishes: u64,
    /// `(ticks, draws)` of every recorded list.
    pub records: Vec<(u64, u64)>,
    /// `(setup, draw loop, close)` ticks of every recorded list, in `records` order.
    pub parts: Vec<(u64, u64, u64)>,
    /// Per frame, the DIRECT work: QPC ticks from record start to submission, and the CPU cycles
    /// (`QueryThreadCycleTime`) of the frame's recording threads over their lists plus the submitting thread's over
    /// that span.
    pub direct: Vec<(u64, u64)>,
    /// `N_DIRECT` notes that did not follow exactly one `N_THREAD_CPU` per recording thread.
    pub direct_incomplete: u32,
    /// `N_THREAD_CPU` notes of the frame not yet closed by its `N_DIRECT`: (cycles, notes).
    pub pending_cpu: (u64, u32),
    /// `N_THREAD_CPU` notes in all.
    pub thread_cpus: usize,
    /// Cycles per second of the counter behind `QueryThreadCycleTime` (the TSC), calibrated against the wall clock
    /// over the run (0: unknown).
    pub cycles_hz: f64,
    /// Ticks of every frame, in order.
    pub frame_ticks: Vec<u64>,
    /// Ticks the guest's pipeline creations took (they return ready).
    pub prewarm_ticks: u64,
    pub submits: Vec<u64>,
    pub pso_ticks: u64,
    pub qpf: u64,
    pub result: Option<(u64, u64)>,
    pub hresults: Vec<(u64, u64)>,
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);
static XMEM: AtomicPtr<Xmem> = AtomicPtr::new(std::ptr::null_mut());
static WINDOW: AtomicPtr<AppWindow> = AtomicPtr::new(std::ptr::null_mut());
static CLOSED: AtomicBool = AtomicBool::new(false);
/// The run's start: (wall clock, time stamp counter), to calibrate [`Log::cycles_hz`].
static START: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);

/// The time stamp counter (0 where there is none).
fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `rdtsc` is present on every x86-64 processor.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

fn log() -> MutexGuard<'static, Option<Log>> {
    LOG.lock().unwrap_or_else(PoisonError::into_inner)
}

fn with<R: Default>(f: impl FnOnce(&mut Log) -> R) -> R {
    log().as_mut().map(f).unwrap_or_default()
}

/// Starts a run: `xmem` and `window` must outlive it (until [`finish`]).
pub fn begin(new: Log, xmem: &Xmem, window: Option<&AppWindow>) {
    *log() = Some(new);
    XMEM.store(std::ptr::from_ref(xmem).cast_mut(), Ordering::Release);
    WINDOW.store(window.map_or(std::ptr::null_mut(), |w| std::ptr::from_ref(w).cast_mut()), Ordering::Release);
    CLOSED.store(false, Ordering::Release);
    ALLOCS.store(0, Ordering::Relaxed);
    REGIONS.store(0, Ordering::Relaxed);
    *START.lock().unwrap_or_else(PoisonError::into_inner) = Some((std::time::Instant::now(), tsc()));
}

/// Ends the run: the log, the allocations seen while armed and the armed regions.
pub fn finish() -> (Log, u64, u64) {
    XMEM.store(std::ptr::null_mut(), Ordering::Release);
    WINDOW.store(std::ptr::null_mut(), Ordering::Release);
    let mut log = log().take().unwrap_or_default();
    if let Some((at, from)) = START.lock().unwrap_or_else(PoisonError::into_inner).take() {
        let secs = at.elapsed().as_secs_f64();
        log.cycles_hz = if secs > 0.0 { tsc().wrapping_sub(from) as f64 / secs } else { 0.0 };
    }
    (log, ALLOCS.load(Ordering::Relaxed), REGIONS.load(Ordering::Relaxed))
}

unsafe extern "system" fn publish(addr: u64, bytes: u64) -> u32 {
    if with(|l| {
        l.dropped_publishes += u64::from(l.drop_publish);
        l.drop_publish
    }) {
        return 0; // the planted fault: accepted, never marked
    }
    // SAFETY: `begin` stored a pointer to the engine of this run, cleared by `finish` after the guest returned.
    let x = unsafe { XMEM.load(Ordering::Acquire).as_ref() };
    u32::from(x.is_none_or(|x| x.publish(addr, bytes).is_err()))
}

unsafe extern "system" fn note(key: u32, a: u64, b: u64) {
    if matches!(key, N_DESC | N_DESC_DONE | N_READS | N_READS_DONE) {
        return causal::note(key, a, b);
    }
    with(|l| match key {
        N_RESULT => l.result = Some((a, b)),
        N_RECORD => l.records.push((a, b)),
        N_RECORD_PARTS => l.parts.push((a >> 32, a & 0xFFFF_FFFF, b)),
        N_FRAME => l.frame_ticks.push(a),
        N_THREAD_CPU => {
            l.pending_cpu = (l.pending_cpu.0 + a, l.pending_cpu.1 + 1);
            l.thread_cpus += 1;
        }
        N_DIRECT => {
            let (threads, n) = std::mem::take(&mut l.pending_cpu);
            l.direct_incomplete += u32::from(n != THREADS);
            l.direct.push((a, b + threads));
        }
        N_PREWARM => l.prewarm_ticks = a,
        N_SUBMIT => l.submits.push(a),
        N_PSO => l.pso_ticks = a,
        N_QPF => l.qpf = a,
        N_HRESULT => l.hresults.push((a, b)),
        _ => {}
    });
}

/// Where byte `at` of a readback lies.
fn place(at: usize) -> String {
    if at < RT_BYTES {
        let t = at / 4;
        return format!("render target texel ({}, {})", t % RT as usize, t / RT as usize);
    }
    let names = [
        "shared (COPY, COMPUTE, DIRECT)",
        "rename before rewrite",
        "rename after rewrite",
        "publish before frame",
        "publish mid-frame",
        "alias write then read",
        "third-queue first reader (COPY)",
        "third-queue observer (COMPUTE)",
    ];
    let w = (at - RT_BYTES) / 4;
    format!("{} word {}", names.get(w / REGION_WORDS).copied().unwrap_or("?"), w % REGION_WORDS)
}

unsafe extern "system" fn frame(n: u32, data: *const u8, bytes: u64) -> u32 {
    // SAFETY: `begin` stored the run's window; only this (the main) thread touches it.
    if let Some(w) = unsafe { WINDOW.load(Ordering::Acquire).as_ref() }
        && !w.pump()
    {
        CLOSED.store(true, Ordering::Release);
    }
    if data.is_null() || bytes != READBACK_BYTES as u64 {
        return 1;
    }
    // SAFETY: the guest passes its mapped READBACK buffer of `READBACK_BYTES`, written before the fence it waited.
    let got = unsafe { std::slice::from_raw_parts(data, READBACK_BYTES) };
    let stop = with(|l| {
        l.frames += 1;
        let Some(want) = l.expected.get((n % VARIANTS) as usize) else { return true };
        if got != want.as_slice() {
            l.wrong_frames += 1;
            let observer = RT_BYTES + OBSERVER * REGION_WORDS * 4..RT_BYTES + (OBSERVER + 1) * REGION_WORDS * 4;
            l.observer_wrong += u32::from(got.get(observer.clone()) != want.get(observer));
            if l.first_wrong.is_none() {
                let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(0);
                let diff = got.iter().zip(want).filter(|(a, b)| a != b).count();
                let word = |s: &[u8]| s.get(at & !3..(at & !3) + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                l.first_wrong = Some(format!("frame {n}: {diff} bytes differ, first at {} (got {:#010x}, want {:#010x})", place(at), word(got), word(want)));
            }
            return l.stop_on_wrong;
        }
        false
    });
    u32::from(stop || CLOSED.load(Ordering::Acquire))
}

unsafe extern "system" fn probe(on: u32) {
    if on != 0 {
        REGIONS.fetch_add(1, Ordering::Relaxed);
    }
    ARMED.set(on != 0);
}

/// The CPU cycles the calling thread has used, user and kernel mode.
unsafe extern "system" fn cpu() -> u64 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::{Threading::GetCurrentThread, WindowsProgramming::QueryThreadCycleTime};
        let mut cycles = 0u64;
        // SAFETY: the calling thread's pseudo handle and a writable `u64`.
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
        cycles
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// The table of one run.
pub fn table(mode: u32, frames: u32, flags: u32) -> Host2 {
    Host2 { size: size_of::<Host2>() as u32, mode, frames, flags, publish, note, frame, probe, cpu }
}
