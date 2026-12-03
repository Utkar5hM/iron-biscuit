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
    /// The calling thread's last two [`cpu`] readings, oldest first.
    static READINGS: Cell<[Option<Reading>; 2]> = const { Cell::new([None; 2]) };
}

/// One reading of the calling thread's CPU counters; `None` fields are queries that failed.
#[derive(Clone, Copy)]
struct Reading {
    /// `QueryThreadCycleTime`: cycles, not convertible to time (Microsoft Learn).
    cycles: Option<u64>,
    /// `GetThreadTimes`: kernel plus user time, 100 ns units.
    time: Option<u64>,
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
    /// Per complete frame, the DIRECT work: QPC ticks from record start to submission, and the CPU of the frame's
    /// recording threads over their lists plus the submitting thread's over that span, as cycles
    /// (`QueryThreadCycleTime`) and as 100 ns units of thread time (`GetThreadTimes`).
    pub direct: Vec<(u64, u64, u64)>,
    /// `N_DIRECT` notes left out of `direct`: not exactly one good `N_THREAD_CPU` per recording thread, or the
    /// submitting thread's own span failed.
    pub direct_incomplete: u32,
    /// Good `N_THREAD_CPU` spans of the frame not yet closed by its `N_DIRECT`: (cycles, 100 ns units, notes).
    pub pending_cpu: (u64, u64, u32),
    /// `N_THREAD_CPU` notes in all.
    pub thread_cpus: usize,
    /// CPU spans (`N_THREAD_CPU` and `N_DIRECT`) whose counter query failed or whose readings did not match the
    /// guest's cycles: never entered as zero.
    pub cpu_failed: u32,
    /// Ticks of every frame, in order.
    pub frame_ticks: Vec<u64>,
    /// Ticks the guest's pipeline creations took (they return ready).
    pub prewarm_ticks: u64,
    pub submits: Vec<u64>,
    pub pso_ticks: u64,
    pub qpf: u64,
    pub result: Option<(u64, u64)>,
    pub hresults: Vec<(u64, u64)>,
    /// `(ticks, path)` of every timed fence wait (`--fence-latency`, spec 24 H0 item 4).
    pub fences: Vec<(u64, u64)>,
    /// When the first frame matched the expected readback (launch to first correct frame).
    pub first_ok: Option<std::time::Instant>,
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);
static XMEM: AtomicPtr<Xmem> = AtomicPtr::new(std::ptr::null_mut());
static WINDOW: AtomicPtr<AppWindow> = AtomicPtr::new(std::ptr::null_mut());
static CLOSED: AtomicBool = AtomicBool::new(false);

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
}

/// Ends the run: the log, the allocations seen while armed and the armed regions.
pub fn finish() -> (Log, u64, u64) {
    XMEM.store(std::ptr::null_mut(), Ordering::Release);
    WINDOW.store(std::ptr::null_mut(), Ordering::Release);
    let log = log().take().unwrap_or_default();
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
    // The calling thread's span over its last two `cpu` readings (the guest reads both on the noting thread).
    let own = match key {
        N_THREAD_CPU => span(a),
        N_DIRECT => span(b),
        _ => None,
    };
    with(|l| match key {
        N_RESULT => l.result = Some((a, b)),
        N_RECORD => l.records.push((a, b)),
        N_RECORD_PARTS => l.parts.push((a >> 32, a & 0xFFFF_FFFF, b)),
        N_FRAME => l.frame_ticks.push(a),
        N_THREAD_CPU => {
            l.thread_cpus += 1;
            match own {
                Some((cycles, time)) => l.pending_cpu = (l.pending_cpu.0 + cycles, l.pending_cpu.1 + time, l.pending_cpu.2 + 1),
                None => l.cpu_failed += 1,
            }
        }
        N_DIRECT => {
            let (cycles, time, n) = std::mem::take(&mut l.pending_cpu);
            l.cpu_failed += u32::from(own.is_none());
            match own {
                Some((c, t)) if n == THREADS => l.direct.push((a, cycles + c, time + t)),
                _ => l.direct_incomplete += 1,
            }
        }
        N_PREWARM => l.prewarm_ticks = a,
        N_SUBMIT => l.submits.push(a),
        N_PSO => l.pso_ticks = a,
        N_QPF => l.qpf = a,
        N_HRESULT => l.hresults.push((a, b)),
        N_FENCE => l.fences.push((a, b)),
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
        l.first_ok.get_or_insert_with(std::time::Instant::now);
        false
    });
    unprobed(|| crate::count::frame(n));
    u32::from(stop || CLOSED.load(Ordering::Acquire))
}

unsafe extern "system" fn probe(on: u32) {
    if on != 0 {
        REGIONS.fetch_add(1, Ordering::Relaxed);
    }
    ARMED.set(on != 0);
}

/// Reads the calling thread's counters, each query checked.
fn read_cpu() -> Reading {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
        let mut cycles = 0u64;
        // SAFETY: the calling thread's pseudo handle and a writable `u64`.
        let cycles = (unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) } != 0).then_some(cycles);
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let [mut created, mut exited, mut kernel, mut user] = [zero; 4];
        // SAFETY: the calling thread's pseudo handle and four writable `FILETIME`s.
        let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) } != 0;
        let units = |t: FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
        Reading { cycles, time: ok.then(|| units(kernel) + units(user)) }
    }
    #[cfg(not(windows))]
    {
        Reading { cycles: None, time: None }
    }
}

/// The calling thread's span over its last two [`cpu`] readings, consumed: `(cycles, 100 ns units)` when all four
/// queries succeeded and the cycles match `guest` (the span the guest measured), else `None`.
fn span(guest: u64) -> Option<(u64, u64)> {
    let [Some(from), Some(to)] = READINGS.try_with(|r| r.replace([None; 2])).ok()? else { return None };
    let cycles = to.cycles?.checked_sub(from.cycles?)?;
    let time = to.time?.checked_sub(from.time?)?;
    (cycles == guest).then_some((cycles, time))
}

/// The resolution of `GetThreadTimes`: thread time is charged at the clock interrupt, whose period
/// `GetSystemTimeAdjustment` reports in 100 ns units (`None`: the query failed).
pub fn cpu_time_tick() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::GetSystemTimeAdjustment;
        let (mut adjustment, mut increment, mut disabled) = (0u32, 0u32, 0);
        // SAFETY: three writable locals.
        let ok = unsafe { GetSystemTimeAdjustment(&mut adjustment, &mut increment, &mut disabled) } != 0;
        (ok && increment > 0).then_some(u64::from(increment))
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// The CPU cycles the calling thread has used, user and kernel mode. A failed query returns the thread's previous
/// cycles (so the guest's difference cannot wrap) and fails the span that uses it in [`span`].
unsafe extern "system" fn cpu() -> u64 {
    let now = read_cpu();
    READINGS
        .try_with(|r| {
            let [_, last] = r.get();
            r.set([last, Some(now)]);
            now.cycles.or_else(|| last.and_then(|l| l.cycles)).unwrap_or(0)
        })
        .unwrap_or(0)
}

/// The table of one run.
pub fn table(mode: u32, frames: u32, flags: u32) -> Host2 {
    Host2 { size: size_of::<Host2>() as u32, mode, frames, flags, publish, note, frame, probe, cpu }
}
