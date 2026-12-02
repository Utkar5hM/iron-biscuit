//! A frame handler declared in `.pdata` (spec 17 §4.1 step 5 and §7.1): `guest_try` is assembly with
//! `.seh_handler`, so its unwind info names `guest_seh_handler` as the language-specific handler. An exception
//! raised three calls deeper through `kernelx!RaiseException` reaches that handler, which unwinds to the guard's
//! resume label with a known return value. That only works when the loader registered this image's function table
//! (`RtlAddFunctionTable`) before any guest code ran.

use crate::api::{RaiseException, RtlLookupFunctionEntry, RtlUnwindEx};
use crate::{check, tls};
use biscuit_guests::KEY_SEH;
use core::ffi::c_void;
use core::hint::black_box;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

const IDS: u32 = 50_000;
/// A private exception code (software exception, customer bit set).
const CODE: u32 = 0xE047_5331;
/// What the guard returns when the handler caught the exception.
const CAUGHT: usize = 0xC0DE;
const NORMAL: u32 = 0x600D;

static DEPTH: AtomicU32 = AtomicU32::new(0);
static HITS: AtomicU32 = AtomicU32::new(0);
static SEEN_CODE: AtomicU32 = AtomicU32::new(0);
static SEEN_PARAM: AtomicU64 = AtomicU64::new(0);
static RESUMED_AFTER_RAISE: AtomicU32 = AtomicU32::new(0);

/// `EXCEPTION_RECORD` (x64).
#[repr(C)]
pub struct ExceptionRecord {
    code: u32,
    flags: u32,
    next: *mut ExceptionRecord,
    address: *mut c_void,
    count: u32,
    info: [usize; 15],
}

core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl guest_try",
    ".seh_proc guest_try",
    "guest_try:",
    "sub rsp, 40",
    ".seh_stackalloc 40",
    ".seh_endprologue",
    "call rcx",
    "nop", // a return address that is not the start of the epilogue, or the unwinder skips the handler
    ".globl guest_try_resume",
    "guest_try_resume:",
    "add rsp, 40",
    "ret",
    ".seh_handler guest_seh_handler, @except",
    ".seh_endproc",
);

unsafe extern "system" {
    /// Calls `f` under the frame handler; returns what `f` returned, or `CAUGHT` when the handler caught.
    fn guest_try(f: extern "system" fn() -> u32) -> u32;
    fn guest_try_resume();
}

/// The language-specific handler named by `guest_try`'s unwind info.
///
/// # Safety
/// Called by `RtlDispatchException` with the documented `EXCEPTION_ROUTINE` arguments.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn guest_seh_handler(record: *mut ExceptionRecord, frame: *mut c_void, ctx: *mut c_void, _dispatcher: *mut c_void) -> i32 {
    const CONTINUE_SEARCH: i32 = 1;
    // SAFETY: the dispatcher passes a live exception record.
    let r = unsafe { &*record };
    // EXCEPTION_UNWINDING | EXCEPTION_EXIT_UNWIND: the second pass runs this handler again; nothing to do.
    if r.flags & 6 != 0 || r.code != CODE {
        return CONTINUE_SEARCH;
    }
    HITS.fetch_add(1, SeqCst);
    SEEN_CODE.store(r.code, SeqCst);
    SEEN_PARAM.store(r.info[0] as u64, SeqCst);
    RtlUnwindEx(frame, guest_try_resume as *mut c_void, record.cast(), CAUGHT as *mut c_void, ctx, core::ptr::null_mut());
    CONTINUE_SEARCH
}

#[inline(never)]
extern "system" fn deep3() -> u32 {
    DEPTH.store(black_box(3), SeqCst);
    RaiseException(CODE, 0, 1, &raw const FEED);
    RESUMED_AFTER_RAISE.fetch_add(1, SeqCst);
    black_box(0)
}

#[inline(never)]
extern "system" fn deep2() -> u32 {
    DEPTH.store(black_box(2), SeqCst);
    deep3() + black_box(1)
}

#[inline(never)]
extern "system" fn deep1() -> u32 {
    DEPTH.store(black_box(1), SeqCst);
    deep2() + black_box(1)
}

#[inline(never)]
extern "system" fn quiet() -> u32 {
    black_box(NORMAL)
}

/// The one exception parameter.
static FEED: usize = 0xFEED;

/// Runs the checks: a guarded call that raises three frames deep is caught, a guarded call that does not is
/// untouched, and `RtlLookupFunctionEntry` finds this image's own code (the host checks it is gone after unload).
pub fn run() {
    // SAFETY: `guest_try` is the assembly guard above; both callbacks are `extern "system" fn() -> u32`.
    let (caught, plain) = unsafe { (guest_try(deep1), guest_try(quiet)) };
    check!(caught == CAUGHT as u32);
    check!(plain == NORMAL);
    check!(HITS.load(SeqCst) == 1);
    check!(DEPTH.load(SeqCst) == 3);
    check!(RESUMED_AFTER_RAISE.load(SeqCst) == 0);
    check!(SEEN_CODE.load(SeqCst) == CODE);
    check!(SEEN_PARAM.load(SeqCst) == 0xFEED);
    crate::note(KEY_SEH, u64::from(HITS.load(SeqCst)), u64::from(SEEN_CODE.load(SeqCst)));

    let mut base = 0u64;
    let entry = RtlLookupFunctionEntry(deep1 as *const () as usize as u64, &mut base, core::ptr::null_mut());
    check!(!entry.is_null());
    check!(base == tls::BASE.load(SeqCst));
    // An address outside every module and table has no entry.
    let mut other = 0u64;
    check!(RtlLookupFunctionEntry(0x1000, &mut other, core::ptr::null_mut()).is_null());
}
