//! The task engine from the guest's side (spec 17 §5.3, §7.1): the four dispatch modes, delayed items, termination
//! of pending items with a termination callback, `XAsyncRun` and a custom `XAsyncProvider` round trip. Callbacks are
//! guest code that the engine runs on its own pool threads, so they use atomics only.

use crate::api::*;
use crate::{Shared, check, qpc, wait_for};
use core::ffi::c_void;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicI64, AtomicU32, Ordering::SeqCst};

const IDS: u32 = 30_000;
const E_ABORT: i32 = 0x8000_4004_u32 as i32;
const E_FAIL: i32 = 0x8000_4005_u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007A_u32 as i32;
const E_ILLEGAL_METHOD_CALL: i32 = 0x8000_000E_u32 as i32;

/// What one callback invocation leaves behind.
struct Probe {
    ran: AtomicU32,
    canceled: AtomicU32,
    tid: AtomicU32,
    at: AtomicI64,
}

impl Probe {
    const fn new() -> Self {
        Self { ran: AtomicU32::new(0), canceled: AtomicU32::new(0), tid: AtomicU32::new(0), at: AtomicI64::new(0) }
    }

    fn ctx(&self) -> *mut c_void {
        core::ptr::from_ref(self).cast_mut().cast()
    }
}

unsafe extern "system" fn probe_cb(ctx: *mut c_void, canceled: bool) {
    // SAFETY: every context passed with this callback is a `&'static Probe`.
    let p = unsafe { &*ctx.cast::<Probe>() };
    p.tid.store(GetCurrentThreadId(), SeqCst);
    p.at.store(qpc(), SeqCst);
    if canceled {
        p.canceled.fetch_add(1, SeqCst);
    }
    p.ran.fetch_add(1, SeqCst);
}

static PROBES: [Probe; 24] = [const { Probe::new() }; 24];

/// Items of the serialized queue: each records the order it ran in and whether two ever ran at once.
struct Item {
    index: u32,
}
static ITEMS: [Item; 8] = [Item { index: 0 }, Item { index: 1 }, Item { index: 2 }, Item { index: 3 }, Item { index: 4 }, Item { index: 5 }, Item { index: 6 }, Item { index: 7 }];
static ORDER: [AtomicU32; 8] = [const { AtomicU32::new(u32::MAX) }; 8];
static NEXT: AtomicU32 = AtomicU32::new(0);
static INFLIGHT: AtomicU32 = AtomicU32::new(0);
static OVERLAPS: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn serial_cb(ctx: *mut c_void, _canceled: bool) {
    // SAFETY: every context passed with this callback is one of `ITEMS`.
    let item = unsafe { &*ctx.cast::<Item>() };
    if INFLIGHT.fetch_add(1, SeqCst) != 0 {
        OVERLAPS.fetch_add(1, SeqCst);
    }
    Sleep(2);
    let slot = NEXT.fetch_add(1, SeqCst) as usize;
    if let Some(o) = ORDER.get(slot) {
        o.store(item.index, SeqCst);
    }
    INFLIGHT.fetch_sub(1, SeqCst);
}

static TERMINATED: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

unsafe extern "system" fn term_cb(ctx: *mut c_void) {
    // SAFETY: the context is one of `TERMINATED`.
    unsafe { &*ctx.cast::<AtomicU32>() }.fetch_add(1, SeqCst);
}

fn create(work: u32, completion: u32) -> *mut c_void {
    let mut q = null_mut();
    check!(XTaskQueueCreate(work, completion, &mut q) == 0);
    check!(!q.is_null());
    q
}

fn submit(q: *mut c_void, port: u32, probe: &'static Probe) -> i32 {
    XTaskQueueSubmitCallback(q, port, probe.ctx(), Some(probe_cb))
}

/// Manual: nothing runs until `XTaskQueueDispatch`, one item per call, on the dispatching thread.
fn manual() {
    let me = GetCurrentThreadId();
    let q = create(0, 0);
    check!(submit(q, 0, &PROBES[0]) == 0);
    check!(PROBES[0].ran.load(SeqCst) == 0);
    check!(!XTaskQueueDispatch(q, 1, 0));
    check!(XTaskQueueDispatch(q, 0, 0));
    check!(PROBES[0].ran.load(SeqCst) == 1 && PROBES[0].tid.load(SeqCst) == me && PROBES[0].canceled.load(SeqCst) == 0);
    check!(!XTaskQueueDispatch(q, 0, 0));
    check!(submit(q, 1, &PROBES[1]) == 0);
    check!(XTaskQueueDispatch(q, 1, 0));
    check!(PROBES[1].ran.load(SeqCst) == 1);
    let mut dup = null_mut();
    check!(XTaskQueueDuplicateHandle(q, &mut dup) == 0 && dup == q);
    XTaskQueueCloseHandle(dup);
    XTaskQueueCloseHandle(q);
}

/// Immediate: the callback has run on this thread before the submit returns.
fn immediate() {
    let q = create(3, 3);
    check!(submit(q, 0, &PROBES[2]) == 0);
    check!(PROBES[2].ran.load(SeqCst) == 1 && PROBES[2].tid.load(SeqCst) == GetCurrentThreadId());
    XTaskQueueCloseHandle(q);
}

/// ThreadPool: items run on engine threads, none of them this one.
fn pool() {
    let me = GetCurrentThreadId();
    let q = create(1, 1);
    for p in &PROBES[3..7] {
        check!(submit(q, 0, p) == 0);
    }
    check!(wait_for(2000, || PROBES[3..7].iter().all(|p| p.ran.load(SeqCst) == 1)));
    check!(PROBES[3..7].iter().all(|p| p.tid.load(SeqCst) != me));
    XTaskQueueCloseHandle(q);
}

/// SerializedThreadPool: FIFO, never two at once, off this thread.
fn serialized() {
    let q = create(2, 2);
    for item in &ITEMS {
        check!(XTaskQueueSubmitCallback(q, 0, core::ptr::from_ref(item).cast_mut().cast(), Some(serial_cb)) == 0);
    }
    check!(wait_for(2000, || NEXT.load(SeqCst) == 8 && INFLIGHT.load(SeqCst) == 0));
    check!((0..8).all(|i| ORDER[i].load(SeqCst) == i as u32));
    check!(OVERLAPS.load(SeqCst) == 0);
    XTaskQueueCloseHandle(q);
}

/// A delayed item is not run early and not before its delay.
fn delayed() {
    let mut freq = 0i64;
    QueryPerformanceFrequency(&mut freq);
    let q = create(1, 1);
    let start = qpc();
    check!(XTaskQueueSubmitDelayedCallback(q, 0, 60, PROBES[7].ctx(), Some(probe_cb)) == 0);
    check!(PROBES[7].ran.load(SeqCst) == 0);
    check!(wait_for(2000, || PROBES[7].ran.load(SeqCst) == 1));
    check!((PROBES[7].at.load(SeqCst) - start) * 1000 / freq.max(1) >= 59);
    XTaskQueueCloseHandle(q);
}

/// Terminate on a thread-pool queue with `wait`: the delayed item is cancelled (invoked once, `canceled`), the
/// termination callback has run when the call returns, and later submits fail with `E_ABORT`.
fn terminate_pool() {
    let q = create(1, 1);
    check!(XTaskQueueSubmitDelayedCallback(q, 0, 10_000, PROBES[8].ctx(), Some(probe_cb)) == 0);
    check!(PROBES[8].ran.load(SeqCst) == 0);
    check!(XTaskQueueTerminate(q, 1, TERMINATED[0].as_ptr().cast(), Some(term_cb)) == 0);
    check!(TERMINATED[0].load(SeqCst) == 1);
    check!(PROBES[8].ran.load(SeqCst) == 1 && PROBES[8].canceled.load(SeqCst) == 1);
    check!(submit(q, 0, &PROBES[9]) == E_ABORT);
    check!(PROBES[9].ran.load(SeqCst) == 0);
    XTaskQueueCloseHandle(q);
}

/// Terminate on a manual queue: the pending and the delayed items are delivered cancelled by `XTaskQueueDispatch`,
/// each exactly once, then the termination callback runs once.
fn terminate_manual() {
    let q = create(0, 0);
    for p in &PROBES[10..13] {
        check!(submit(q, 0, p) == 0);
    }
    check!(XTaskQueueSubmitDelayedCallback(q, 0, 10_000, PROBES[13].ctx(), Some(probe_cb)) == 0);
    check!(XTaskQueueTerminate(q, 0, TERMINATED[1].as_ptr().cast(), Some(term_cb)) == 0);
    for _ in 0..200 {
        if TERMINATED[1].load(SeqCst) == 1 {
            break;
        }
        XTaskQueueDispatch(q, 0, 5);
        XTaskQueueDispatch(q, 1, 0);
    }
    check!(TERMINATED[1].load(SeqCst) == 1);
    check!(PROBES[10..14].iter().all(|p| p.ran.load(SeqCst) == 1 && p.canceled.load(SeqCst) == 1));
    XTaskQueueCloseHandle(q);
}

static RUN_BLOCK: Shared<AsyncBlock> = Shared::new(AsyncBlock::new(Some(run_done)));
static RUN_DONE: AtomicU32 = AtomicU32::new(0);
static RUN_WORK_TID: AtomicU32 = AtomicU32::new(0);
static RUN_RESULT: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn run_work(_block: *mut AsyncBlock) -> i32 {
    RUN_WORK_TID.store(GetCurrentThreadId(), SeqCst);
    RUN_RESULT.load(SeqCst) as i32
}

unsafe extern "system" fn run_done(_block: *mut AsyncBlock) {
    RUN_DONE.fetch_add(1, SeqCst);
}

/// `XAsyncRun` on the process queue: the work runs off this thread, the status is its return value, and the
/// completion callback runs once per call. The block is reused only after its callback returned.
fn run_async() {
    for (expect, round) in [(0, 1), (E_FAIL, 2)] {
        RUN_RESULT.store(expect as u32, SeqCst);
        // SAFETY: the block is this image's static, unused until the previous round's callback ran (checked below).
        unsafe { RUN_BLOCK.get().write(AsyncBlock::new(Some(run_done))) };
        check!(XAsyncRun(RUN_BLOCK.get(), Some(run_work)) == 0);
        check!(XAsyncGetStatus(RUN_BLOCK.get(), 1) == expect);
        check!(wait_for(2000, || RUN_DONE.load(SeqCst) == round));
        check!(RUN_WORK_TID.load(SeqCst) != GetCurrentThreadId());
    }
    check!(XAsyncRun(RUN_BLOCK.get(), None) == E_INVALIDARG);
}

static IDENTITY: u8 = 0;
static OTHER_IDENTITY: u8 = 0;
static PROV_BLOCK: Shared<AsyncBlock> = Shared::new(AsyncBlock::new(Some(prov_done)));
static PROV_OPS: [AtomicU32; 5] = [const { AtomicU32::new(0) }; 5];
static PROV_DONE: AtomicU32 = AtomicU32::new(0);
const PROV_VALUE: u64 = 0xFEED_C0DE_1234_5678;

unsafe extern "system" fn provider(op: u32, data: *const ProviderData) -> i32 {
    // SAFETY: the engine passes a live provider data record.
    let d = unsafe { &*data };
    if let Some(n) = PROV_OPS.get(op as usize) {
        n.fetch_add(1, SeqCst);
    }
    match op {
        0 => XAsyncSchedule(d.block, 0),
        1 => {
            XAsyncComplete(d.block, 0, size_of::<u64>());
            0
        }
        2 => {
            if d.buffer_size < size_of::<u64>() {
                return E_NOT_SUFFICIENT_BUFFER;
            }
            // SAFETY: the engine checked `buffer` for `buffer_size >= 8` bytes.
            unsafe { d.buffer.cast::<u64>().write_unaligned(PROV_VALUE) };
            0
        }
        _ => 0,
    }
}

unsafe extern "system" fn prov_done(_block: *mut AsyncBlock) {
    PROV_DONE.fetch_add(1, SeqCst);
}

/// A custom provider: `Begin` schedules, `DoWork` completes with an 8-byte payload, `GetResult` writes it, and
/// `Cleanup` runs once per call. Each call allows one result fetch, whatever its outcome (the engine marks it
/// fetched), so the three ways to fetch badly or well each get their own call: a foreign identity, a short buffer, and
/// the right fetch followed by a second one.
fn provider_round_trip() {
    let ident = core::ptr::from_ref(&IDENTITY).cast();
    let other = core::ptr::from_ref(&OTHER_IDENTITY).cast();
    for round in 0..3u32 {
        // SAFETY: the block is this image's static and unused until the previous call's callback ran (checked below).
        unsafe { PROV_BLOCK.get().write(AsyncBlock::new(Some(prov_done))) };
        check!(XAsyncBegin(PROV_BLOCK.get(), null_mut(), ident, c"guest1.provider".as_ptr(), Some(provider)) == 0);
        check!(XAsyncGetStatus(PROV_BLOCK.get(), 1) == 0);
        check!(wait_for(2000, || PROV_DONE.load(SeqCst) == round + 1));
        let mut size = 0usize;
        check!(XAsyncGetResultSize(PROV_BLOCK.get(), &mut size) == 0 && size == 8);
        let (mut out, mut used) = (0u64, 0usize);
        let buffer = core::ptr::from_mut(&mut out).cast();
        match round {
            0 => check!(XAsyncGetResult(PROV_BLOCK.get(), other, 8, buffer, &mut used) == E_INVALIDARG),
            1 => check!(XAsyncGetResult(PROV_BLOCK.get(), ident, 4, buffer, &mut used) == E_NOT_SUFFICIENT_BUFFER),
            _ => {
                check!(XAsyncGetResult(PROV_BLOCK.get(), ident, 8, buffer, &mut used) == 0);
                check!(out == PROV_VALUE && used == 8);
            }
        }
        check!(XAsyncGetResult(PROV_BLOCK.get(), ident, 8, buffer, &mut used) == E_ILLEGAL_METHOD_CALL);
        check!(wait_for(2000, || PROV_OPS[4].load(SeqCst) == round + 1));
    }
    check!(PROV_OPS[0].load(SeqCst) == 3 && PROV_OPS[1].load(SeqCst) == 3);
    check!(PROV_OPS[2].load(SeqCst) == 1); // GetResult reached the provider only for the one good fetch
}

pub fn run() {
    manual();
    immediate();
    pool();
    serialized();
    delayed();
    terminate_pool();
    terminate_manual();
    let mut process = null_mut();
    check!(XTaskQueueGetCurrentProcessTaskQueue(&mut process) && !process.is_null());
    XTaskQueueCloseHandle(process);
    run_async();
    provider_round_trip();
}
