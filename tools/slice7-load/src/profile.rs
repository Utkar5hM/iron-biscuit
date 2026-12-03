//! `--profile`: a harness sampling profiler (spec 24 B2: profile before any edit), for machines where kernel sampling
//! needs rights the harness lacks. A thread wakes every [`PERIOD`], suspends each other thread of the process, reads
//! its instruction pointer (`GetThreadContext`, control registers) and resumes it; nothing allocates while a thread is
//! suspended. A thread that used no cycles since the previous tick (`QueryThreadCycleTime`) is parked and skipped, so
//! the samples are of running code only. At the end every sampled address is symbolized with its inline frames (DbgHelp
//! `SymQueryInlineTrace`), so a cost inlined into a caller is still named. Report only; not part of the runtime.

use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

type Handle = *mut c_void;

#[link(name = "kernel32", kind = "raw-dylib")]
unsafe extern "system" {
    fn GetCurrentProcess() -> Handle;
    fn GetCurrentProcessId() -> u32;
    fn GetCurrentThreadId() -> u32;
    fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> Handle;
    fn Thread32First(snap: Handle, entry: *mut ThreadEntry) -> i32;
    fn Thread32Next(snap: Handle, entry: *mut ThreadEntry) -> i32;
    fn OpenThread(access: u32, inherit: i32, tid: u32) -> Handle;
    fn SuspendThread(thread: Handle) -> u32;
    fn ResumeThread(thread: Handle) -> u32;
    fn GetThreadContext(thread: Handle, ctx: *mut Context) -> i32;
    fn QueryThreadCycleTime(thread: Handle, cycles: *mut u64) -> i32;
    fn CloseHandle(h: Handle) -> i32;
}

#[link(name = "dbghelp", kind = "raw-dylib")]
unsafe extern "system" {
    fn SymSetOptions(options: u32) -> u32;
    fn SymInitialize(process: Handle, path: *const u8, invade: i32) -> i32;
    fn SymCleanup(process: Handle) -> i32;
    fn SymAddrIncludeInlineTrace(process: Handle, addr: u64) -> u32;
    fn SymQueryInlineTrace(process: Handle, start: u64, start_ctx: u32, start_ret: u64, cur: u64, ctx: *mut u32, index: *mut u32) -> i32;
    fn SymFromInlineContext(process: Handle, addr: u64, ctx: u32, displacement: *mut u64, symbol: *mut SymbolInfo) -> i32;
    fn SymGetLineFromInlineContext(process: Handle, addr: u64, ctx: u32, base: u64, displacement: *mut u32, line: *mut Line64) -> i32;
}

/// `THREADENTRY32`.
#[repr(C)]
struct ThreadEntry {
    size: u32,
    usage: u32,
    tid: u32,
    pid: u32,
    base_pri: i32,
    delta_pri: i32,
    flags: u32,
}

/// x64 `CONTEXT` (1232 bytes, 16-aligned): `ContextFlags` at 0x30, `Rip` at 0xF8.
#[repr(C, align(16))]
struct Context([u8; 1232]);

/// `SYMBOL_INFO` with room for the name.
#[repr(C)]
struct SymbolInfo {
    size: u32,
    type_index: u32,
    reserved: [u64; 2],
    index: u32,
    sym_size: u32,
    mod_base: u64,
    flags: u32,
    value: u64,
    address: u64,
    register: u32,
    scope: u32,
    tag: u32,
    name_len: u32,
    max_name_len: u32,
    name: [u8; 512],
}

/// `IMAGEHLP_LINE64`.
#[repr(C)]
struct Line64 {
    size: u32,
    key: *mut c_void,
    line: u32,
    file: *const u8,
    address: u64,
}

const TH32CS_SNAPTHREAD: u32 = 4;
const THREAD_ACCESS: u32 = 0x0002 | 0x0008 | 0x0040; // suspend/resume, get context, query information
const CONTEXT_CONTROL: u32 = 0x0010_0001;
const SYMOPT_DEFERRED_LOADS_UNDNAME_LINES: u32 = 0x4 | 0x2 | 0x10;
/// Sampling period.
const PERIOD: Duration = Duration::from_micros(250);

/// A running profiler.
pub struct Profiler {
    stop: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<HashMap<u64, u32>>,
}

static RESULT: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);

/// Starts sampling every other thread of this process.
pub fn start() -> Profiler {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let thread = std::thread::spawn(move || sample(&flag));
    Profiler { stop, thread }
}

fn threads(me: u32, pid: u32, out: &mut Vec<(u32, Handle, u64)>) {
    for (_, h, _) in out.drain(..) {
        // SAFETY: a handle this profiler opened.
        unsafe { CloseHandle(h) };
    }
    // SAFETY: plain Toolhelp enumeration of this process's threads.
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap.is_null() || snap as isize == -1 {
            return;
        }
        let mut e = ThreadEntry { size: size_of::<ThreadEntry>() as u32, usage: 0, tid: 0, pid: 0, base_pri: 0, delta_pri: 0, flags: 0 };
        let mut ok = Thread32First(snap, &mut e) != 0;
        while ok {
            if e.pid == pid && e.tid != me {
                let h = OpenThread(THREAD_ACCESS, 0, e.tid);
                if !h.is_null() {
                    out.push((e.tid, h, 0));
                }
            }
            ok = Thread32Next(snap, &mut e) != 0;
        }
        CloseHandle(snap);
    }
}

fn sample(stop: &AtomicBool) -> HashMap<u64, u32> {
    // SAFETY: plain queries of this thread and process.
    let (me, pid) = unsafe { (GetCurrentThreadId(), GetCurrentProcessId()) };
    let (mut targets, mut rips, mut counts) = (Vec::new(), Vec::with_capacity(256), HashMap::new());
    let mut listed = Instant::now() - Duration::from_secs(1);
    let mut ctx = Context([0; 1232]);
    while !stop.load(Ordering::Relaxed) {
        if listed.elapsed() > Duration::from_millis(50) {
            threads(me, pid, &mut targets);
            listed = Instant::now();
        }
        let next = Instant::now() + PERIOD;
        rips.clear();
        for (_, h, last) in &mut targets {
            let (h, mut cycles) = (*h, 0u64);
            // SAFETY: a thread handle with query rights.
            if unsafe { QueryThreadCycleTime(h, &mut cycles) } == 0 || std::mem::replace(last, cycles) == cycles {
                continue;
            }
            ctx.0[0x30..0x34].copy_from_slice(&CONTEXT_CONTROL.to_le_bytes());
            // SAFETY: a thread of this process opened with suspend and context rights; nothing allocates or locks
            // between suspend and resume.
            unsafe {
                if SuspendThread(h) == u32::MAX {
                    continue;
                }
                let got = GetThreadContext(h, &mut ctx) != 0;
                ResumeThread(h);
                if got {
                    rips.push(u64::from_le_bytes(ctx.0[0xF8..0x100].try_into().unwrap_or([0; 8])));
                }
            }
        }
        for &r in &rips {
            *counts.entry(r).or_insert(0u32) += 1;
        }
        while Instant::now() < next {
            std::hint::spin_loop();
        }
    }
    threads(me, pid, &mut targets);
    counts
}

impl Profiler {
    /// Stops sampling; the samples wait for [`report`].
    pub fn stop(self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Ok(c) = self.thread.join() {
            *RESULT.lock().unwrap_or_else(PoisonError::into_inner) = Some(c);
        }
    }
}

/// The inline frames of `addr`, innermost first: (function, file:line).
fn frames(p: Handle, addr: u64) -> Vec<(String, String)> {
    let mut out = Vec::new();
    // SAFETY: DbgHelp queries over an initialized process; the out structures are sized as declared.
    unsafe {
        let n = SymAddrIncludeInlineTrace(p, addr);
        let (mut ctx, mut index) = (0u32, 0u32);
        if n == 0 || SymQueryInlineTrace(p, addr, 0, addr, addr, &mut ctx, &mut index) == 0 {
            ctx = 0;
        }
        for i in 0..=n {
            let c = if n == 0 { 0 } else { ctx + i };
            let mut s: SymbolInfo = std::mem::zeroed();
            s.size = 88;
            s.max_name_len = 512;
            let mut disp = 0u64;
            let name = if SymFromInlineContext(p, addr, c, &mut disp, &mut s) != 0 {
                String::from_utf8_lossy(&s.name[..(s.name_len as usize).min(511)]).into_owned()
            } else {
                "?".into()
            };
            let mut l: Line64 = std::mem::zeroed();
            l.size = size_of::<Line64>() as u32;
            let mut d = 0u32;
            let line = if SymGetLineFromInlineContext(p, addr, c, 0, &mut d, &mut l) != 0 && !l.file.is_null() {
                let f = CStr::from_ptr(l.file.cast()).to_string_lossy();
                let short = f.rsplit(['\\', '/']).take(2).collect::<Vec<_>>();
                format!("{}/{}:{}", short.get(1).copied().unwrap_or(""), short[0], l.line)
            } else {
                String::new()
            };
            out.push((name, line));
        }
    }
    out
}

/// Prints the `top` hottest innermost frames and the `top` hottest first frames inside the runtime crates.
pub fn report(top: usize) {
    let Some(counts) = RESULT.lock().unwrap_or_else(PoisonError::into_inner).take() else { return };
    let total: u32 = counts.values().sum();
    // SAFETY: DbgHelp over this process; single-threaded use here.
    let p = unsafe { GetCurrentProcess() };
    // The executable's directory and its `deps` (where the linker wrote the program database).
    let dir = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.to_path_buf())).unwrap_or_default();
    let path = format!("{};{}\0", dir.display(), dir.join("deps").display()).replace(r"\\?\", "");
    // SAFETY: as above; `path` is NUL-terminated.
    unsafe {
        SymSetOptions(SYMOPT_DEFERRED_LOADS_UNDNAME_LINES);
        SymInitialize(p, path.as_ptr(), 1);
    }
    let (mut leaf, mut ours, mut chain, mut func) = (HashMap::<String, u32>::new(), HashMap::<String, u32>::new(), HashMap::<String, u32>::new(), HashMap::<String, u32>::new());
    for (&addr, &n) in &counts {
        let f = frames(p, addr);
        let Some(first) = f.first() else { continue };
        *leaf.entry(format!("{} {}", first.0, first.1)).or_default() += n;
        let runtime = |s: &(String, String)| ["d3d12/", "frame/", "gpu/", "mem/"].iter().any(|c| s.1.contains(&format!("src/{c}")) || s.1.starts_with(c)) || s.0.starts_with("biscuit_");
        if let Some(o) = f.iter().find(|s| runtime(s)) {
            *ours.entry(format!("{} {}", o.0, o.1)).or_default() += n;
            *func.entry(o.0.clone()).or_default() += n;
        }
        let c: Vec<&str> = f.iter().take(4).map(|s| s.0.rsplit("::").next().unwrap_or("?")).collect();
        *chain.entry(c.join(" < ")).or_default() += n;
    }
    // SAFETY: initialized above.
    unsafe { SymCleanup(p) };
    let runtime_total: u32 = func.values().sum();
    println!("profile: {runtime_total} of {total} samples in the runtime crates");
    for (title, map) in [("innermost frame", leaf), ("first runtime frame (inline-aware)", ours), ("first runtime function", func), ("inline chain", chain)] {
        let mut v: Vec<(String, u32)> = map.into_iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        println!("profile: top {top} by {title} over {total} samples (every {} us, running threads but the sampler):", PERIOD.as_micros());
        for (k, n) in v.into_iter().take(top) {
            println!("profile:   {:5.1}% {n:7} {k}", 100.0 * f64::from(n) / f64::from(total.max(1)));
        }
    }
}
