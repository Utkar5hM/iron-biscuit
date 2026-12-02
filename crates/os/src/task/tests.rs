//! Regressions for the races of the task engine. One test: the engine is process-wide, and its last step stops it.

use super::*;
use std::ptr::null_mut;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::time::{Duration, Instant};

const POOL: u32 = XTaskQueueDispatchMode::ThreadPool as u32;
const MANUAL: u32 = XTaskQueueDispatchMode::Manual as u32;
const WORK: u32 = XTaskQueuePort::Work as u32;
const COMPLETION: u32 = XTaskQueuePort::Completion as u32;
const PAYLOAD: u64 = 0xFEED_C0DE_1234_5678;

/// What one callback saw. `closed` is set by the test once the queue's termination returned.
#[derive(Default)]
struct Probe {
    ran: AtomicU32,
    canceled: AtomicU32,
    late: AtomicU32,
    closed: AtomicBool,
    hold: AtomicBool,
}

impl Probe {
    fn ctx(&self) -> *mut c_void {
        std::ptr::from_ref(self).cast_mut().cast()
    }
}

unsafe extern "system" fn probe_cb(context: *mut c_void, canceled: bool) {
    // SAFETY: the context is a `Probe` the test keeps alive until the engine has stopped.
    let p = unsafe { &*context.cast_const().cast::<Probe>() };
    p.late.fetch_add(u32::from(p.closed.load(SeqCst)), SeqCst);
    p.canceled.fetch_add(u32::from(canceled), SeqCst);
    p.ran.fetch_add(1, SeqCst);
    while p.hold.load(SeqCst) {
        std::thread::yield_now();
    }
}

unsafe extern "system" fn term_cb(context: *mut c_void) {
    // SAFETY: the context is an `AtomicU32` of the test.
    unsafe { &*context.cast_const().cast::<AtomicU32>() }.fetch_add(1, SeqCst);
}

fn until(what: impl Fn() -> bool) -> bool {
    let end = Instant::now() + Duration::from_secs(5);
    while !what() && Instant::now() < end {
        std::thread::yield_now();
    }
    what()
}

fn create(work: u32, completion: u32) -> XTaskQueueHandle {
    let mut q = null_mut();
    // SAFETY: a valid out-pointer.
    assert_eq!(unsafe { XTaskQueueCreate(work, completion, &mut q) }, S_OK);
    q
}

static GET_IN: AtomicU32 = AtomicU32::new(0);
static READERS_BACK: AtomicU32 = AtomicU32::new(0);
static WORK_RAN: AtomicU32 = AtomicU32::new(0);
static IDENTITY: u8 = 0;

unsafe extern "system" fn provider(op: XAsyncOp, data: *const XAsyncProviderData) -> HRESULT {
    // SAFETY: the engine calls providers with a valid data block.
    let d = unsafe { &*data };
    match op {
        // SAFETY: the provider's block of a live call.
        XAsyncOp::Begin => unsafe { XAsyncSchedule(d.r#async, 0) },
        XAsyncOp::DoWork => {
            // SAFETY: as above.
            unsafe { XAsyncComplete(d.r#async, S_OK, size_of::<u64>()) };
            S_OK
        }
        XAsyncOp::GetResult => {
            GET_IN.fetch_add(1, SeqCst);
            // Stay inside until the other reader came back: it must be refused without entering.
            until(|| READERS_BACK.load(SeqCst) >= 1);
            // SAFETY: the engine checked the buffer for the 8 bytes given to `XAsyncComplete`.
            unsafe { d.buffer.cast::<u64>().write_unaligned(PAYLOAD) };
            S_OK
        }
        _ => S_OK,
    }
}

unsafe extern "system" fn run_work(_block: *mut XAsyncBlock) -> HRESULT {
    WORK_RAN.fetch_add(1, SeqCst);
    S_OK
}

/// Gate findings 2 to 6 of Stage 6D, in one engine lifetime:
/// - a composite queue with nothing of its own terminates while another queue's callback runs on the shared port;
/// - no callback of a queue runs after `XTaskQueueTerminate(wait)` returned, whatever a racing submit does, and
///   every submit that was accepted ran;
/// - two concurrent `XAsyncGetResult` readers: one enters the provider, the other is refused;
/// - a call canceled before its `DoWork` started completes with `E_ABORT` and the work never runs;
/// - `shutdown` calls a delayed item of a queue nobody terminated, once, canceled, and leaves nothing live.
#[test]
fn termination_fetch_cancel_and_shutdown_races() {
    // SAFETY: every handle, block and context passed below is owned by this test and outlives its use; the callbacks
    // are the ones above.
    unsafe {
        // Composite over a busy shared port.
        let (a, blocker, terminated) = (create(POOL, POOL), Probe::default(), AtomicU32::new(0));
        let (mut work, mut completion, mut b) = (null_mut(), null_mut(), null_mut());
        assert_eq!(XTaskQueueGetPort(a, 0, &mut work), S_OK);
        assert_eq!(XTaskQueueGetPort(a, 1, &mut completion), S_OK);
        assert_eq!(XTaskQueueCreateComposite(work, completion, &mut b), S_OK);
        blocker.hold.store(true, SeqCst);
        assert_eq!(XTaskQueueSubmitCallback(a, WORK, blocker.ctx(), Some(probe_cb)), S_OK);
        assert!(until(|| blocker.ran.load(SeqCst) == 1));
        let terminated_ctx = std::ptr::from_ref(&terminated).cast_mut().cast();
        assert_eq!(XTaskQueueTerminate(b, 1, terminated_ctx, Some(term_cb)), S_OK);
        assert_eq!(terminated.load(SeqCst), 1, "the composite terminated under the other queue's running callback");
        blocker.hold.store(false, SeqCst);
        assert_eq!(XTaskQueueTerminate(a, 1, null_mut(), None), S_OK);
        XTaskQueueCloseHandle(b);
        XTaskQueueCloseHandle(a);

        // A submit that passed the open check and has not queued its item yet (the hold `Queue::submit` takes
        // first): the termination is not signalled under it, only after it.
        let (m, terminated) = (create(MANUAL, MANUAL), AtomicU32::new(0));
        let inner = queue::queue_ref(m);
        assert!(inner.is_some());
        inner.iter().for_each(|q| q.hold(XTaskQueuePort::Work));
        assert_eq!(XTaskQueueTerminate(m, 0, std::ptr::from_ref(&terminated).cast_mut().cast(), Some(term_cb)), S_OK);
        assert!(!XTaskQueueDispatch(m, WORK, 0) && !XTaskQueueDispatch(m, COMPLETION, 0));
        assert_eq!(terminated.load(SeqCst), 0, "not terminated under a submit in flight");
        inner.iter().for_each(|q| q.release(XTaskQueuePort::Work));
        assert!(!XTaskQueueDispatch(m, WORK, 0) && !XTaskQueueDispatch(m, COMPLETION, 0));
        assert_eq!(terminated.load(SeqCst), 1);
        drop(inner);
        XTaskQueueCloseHandle(m);

        // Terminate against a racing submitter: every accepted item ran, and none after the call returned.
        for _ in 0..50 {
            let (q, probe) = (create(POOL, POOL), Probe::default());
            let accepted = std::thread::scope(|s| {
                let (q, ctx) = (q as usize, probe.ctx() as usize);
                let submitter = s.spawn(move || {
                    let submit = || XTaskQueueSubmitCallback(q as XTaskQueueHandle, WORK, ctx as *mut c_void, Some(probe_cb));
                    (0..100_000u32).take_while(|_| submit() == S_OK).count() as u32
                });
                std::thread::yield_now();
                assert_eq!(XTaskQueueTerminate(q as XTaskQueueHandle, 1, null_mut(), None), S_OK);
                probe.closed.store(true, SeqCst);
                let ran = probe.ran.load(SeqCst);
                let accepted = submitter.join().unwrap_or(u32::MAX);
                assert_eq!(ran, accepted, "every accepted submit ran before the termination returned");
                accepted
            });
            assert_eq!((probe.ran.load(SeqCst), probe.late.load(SeqCst)), (accepted, 0), "nothing ran afterwards");
            XTaskQueueCloseHandle(q);
        }

        // Two readers, one fetch.
        let q = create(POOL, POOL);
        let identity = (&raw const IDENTITY).cast::<c_void>();
        let mut block = XAsyncBlock { queue: q, context: null_mut(), callback: None, internal: [0; 32] };
        assert_eq!(XAsyncBegin(&mut block, null_mut(), identity, null_mut(), Some(provider)), S_OK);
        assert_eq!(XAsyncGetStatus(&mut block, 1), S_OK);
        let (start, block_at) = (Barrier::new(2), &raw mut block as usize);
        let mut results = std::thread::scope(|s| {
            let reader = || {
                let (mut out, mut used) = (0u64, 0usize);
                start.wait();
                let hr = XAsyncGetResult(block_at as *mut XAsyncBlock, (&raw const IDENTITY).cast(), 8, (&raw mut out).cast(), &mut used);
                READERS_BACK.fetch_add(1, SeqCst);
                (hr, out)
            };
            let readers = [s.spawn(reader), s.spawn(reader)];
            readers.map(|r| r.join().unwrap_or((E_FAIL, 0)))
        });
        results.sort_unstable();
        assert_eq!(results, [(E_ILLEGAL_METHOD_CALL, 0), (S_OK, PAYLOAD)]);
        assert_eq!(GET_IN.load(SeqCst), 1, "one reader entered the provider");
        XTaskQueueCloseHandle(q);

        // Cancel before the work started.
        let m = create(MANUAL, MANUAL);
        let mut block = XAsyncBlock { queue: m, context: null_mut(), callback: None, internal: [0; 32] };
        assert_eq!(XAsyncRun(&mut block, Some(run_work)), S_OK);
        XAsyncCancel(&mut block);
        assert!(XTaskQueueDispatch(m, WORK, 0), "the queued work entry is consumed");
        assert_eq!((XAsyncGetStatus(&mut block, 1), WORK_RAN.load(SeqCst)), (E_ABORT, 0));
        XTaskQueueCloseHandle(m);

        // Shutdown with an item still delayed on a queue that is not terminated.
        let (d, delayed) = (create(MANUAL, MANUAL), Probe::default());
        assert_eq!(XTaskQueueSubmitDelayedCallback(d, WORK, 600_000, delayed.ctx(), Some(probe_cb)), S_OK);
        shutdown();
        assert_eq!((delayed.ran.load(SeqCst), delayed.canceled.load(SeqCst)), (1, 1), "called once, canceled");
        XTaskQueueCloseHandle(d);
        assert_eq!(live_counts(), (0, 0), "no queue and no async call left");
    }
}
