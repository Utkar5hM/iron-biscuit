//! Static TLS (spec 17 §4.2): a template with a non-zero initial value, a zero-fill tail and callbacks.
//!
//! There is no C runtime here, so this image defines the two symbols the linker looks for itself: `_tls_used`
//! (the `IMAGE_TLS_DIRECTORY64`, which the linker publishes as data directory 9) and `_tls_index`. The loader gives
//! the index its Windows-assigned value, so every thread (the primary one, `CreateThread` workers and the task
//! engine's pool threads) finds its own copy of the template through `gs:[0x58]`.

use crate::api::GetCurrentThreadId;
use crate::check;
use biscuit_guests::{KEY_IMAGE_BASE, KEY_TLS_PROCESS_DETACH};
use core::arch::asm;
use core::ffi::c_void;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

const IDS: u32 = 60_000;
/// First template word.
pub const MAGIC: u64 = 0x5453_4955_4342_534C;
/// Second template word: the per-thread counter's initial value.
pub const COUNTER: u64 = 0x1000;
/// Bytes of the initialized template.
const TEMPLATE_BYTES: usize = 16;
/// Zero-filled bytes after the template.
const ZERO_FILL: u32 = 64;

type TlsCallback = unsafe extern "system" fn(*mut c_void, u32, *mut c_void);

/// The template: this section is the `[StartAddressOfRawData, EndAddressOfRawData)` range of the directory.
#[unsafe(link_section = ".tls")]
static TEMPLATE: crate::Shared<[u64; 2]> = crate::Shared::new([MAGIC, COUNTER]);

/// Filled in by the loader from the index Windows assigned to the TLS donor.
#[unsafe(no_mangle)]
pub static _tls_index: AtomicU32 = AtomicU32::new(0);

static CALLBACKS: [Option<TlsCallback>; 2] = [Some(on_tls), None];

/// `IMAGE_TLS_DIRECTORY64`.
#[repr(C)]
pub struct TlsDirectory {
    start: *const u8,
    end: *const u8,
    index: *const AtomicU32,
    callbacks: *const Option<TlsCallback>,
    zero_fill: u32,
    characteristics: u32,
}

// SAFETY: plain addresses of statics, read only by the linker and the loader.
unsafe impl Sync for TlsDirectory {}

#[used]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".rdata$T")]
pub static _tls_used: TlsDirectory = TlsDirectory {
    start: (&raw const TEMPLATE).cast::<u8>(),
    end: (&raw const TEMPLATE).cast::<u8>().wrapping_add(TEMPLATE_BYTES),
    index: &raw const _tls_index,
    callbacks: (&raw const CALLBACKS).cast::<Option<TlsCallback>>(),
    zero_fill: ZERO_FILL,
    characteristics: 0,
};

/// The image base the process-attach callback received.
pub static BASE: AtomicU64 = AtomicU64::new(0);
/// Process attach callbacks run, and whether the first one found the template intact on its thread.
pub static PROCESS_ATTACH: AtomicU32 = AtomicU32::new(0);
pub static PROCESS_ATTACH_INTACT: AtomicU32 = AtomicU32::new(0);
/// Threads that were attached or detached, by thread id (pool workers included), and how many threads found a
/// damaged template on attach.
static ATTACHED: [AtomicU32; 64] = [const { AtomicU32::new(0) }; 64];
static DETACHED: [AtomicU32; 64] = [const { AtomicU32::new(0) }; 64];
pub static DAMAGED: AtomicU32 = AtomicU32::new(0);

fn record(list: &[AtomicU32], tid: u32) {
    for slot in list {
        if slot.compare_exchange(0, tid, SeqCst, SeqCst).is_ok() {
            return;
        }
    }
}

/// Whether the thread with id `tid` ran a thread attach (or detach) callback.
pub fn attached(tid: u32) -> bool {
    ATTACHED.iter().any(|s| s.load(SeqCst) == tid)
}

pub fn detached(tid: u32) -> bool {
    DETACHED.iter().any(|s| s.load(SeqCst) == tid)
}

/// This thread's TLS block: `ThreadLocalStoragePointer[_tls_index]`.
pub fn block() -> *mut u8 {
    let vector: *const *mut u8;
    // SAFETY: reads `NtCurrentTeb()->ThreadLocalStoragePointer` (gs:[0x58]); no memory is written.
    unsafe { asm!("mov {}, gs:[0x58]", out(reg) vector, options(nostack, readonly, preserves_flags)) };
    // SAFETY: Windows (through the loader's donor) gave every thread a block at this index.
    unsafe { *vector.add(_tls_index.load(SeqCst) as usize) }
}

/// Whether this thread's block still holds the template and a zero tail (nothing written yet).
pub fn pristine() -> bool {
    let b = block().cast::<u64>();
    // SAFETY: the block holds the 16 template bytes and the 64 zero-fill bytes.
    unsafe { b.read() == MAGIC && b.add(1).read() == COUNTER && (2..10).all(|i| b.add(i).read() == 0) }
}

/// Writes this thread's counter and the tail's first word.
pub fn scribble(counter: u64, tail: u64) {
    let b = block().cast::<u64>();
    // SAFETY: inside this thread's own block.
    unsafe {
        b.add(1).write(counter);
        b.add(2).write(tail);
    }
}

/// This thread's counter and the tail's first word.
pub fn read_back() -> (u64, u64) {
    let b = block().cast::<u64>();
    // SAFETY: inside this thread's own block.
    unsafe { (b.add(1).read(), b.add(2).read()) }
}

unsafe extern "system" fn on_tls(base: *mut c_void, reason: u32, _reserved: *mut c_void) {
    match reason {
        1 => {
            BASE.store(base as u64, SeqCst);
            PROCESS_ATTACH.fetch_add(1, SeqCst);
            PROCESS_ATTACH_INTACT.store(u32::from(pristine()), SeqCst);
        }
        2 => {
            if !pristine() {
                DAMAGED.fetch_add(1, SeqCst);
            }
            record(&ATTACHED, GetCurrentThreadId());
        }
        3 => record(&DETACHED, GetCurrentThreadId()),
        0 => crate::note(KEY_TLS_PROCESS_DETACH, 1, 0),
        _ => {}
    }
}

/// Checks of the primary thread: the callback ran before the entry point and saw the template; the counter is ours.
pub fn primary_checks() {
    check!(PROCESS_ATTACH.load(SeqCst) == 1);
    check!(PROCESS_ATTACH_INTACT.load(SeqCst) == 1);
    crate::note(KEY_IMAGE_BASE, BASE.load(SeqCst), 0);
    check!(block().cast::<u64>() as usize != 0);
    check!(read_back().0 == COUNTER || read_back().0 == 0xA11CE);
    scribble(0xA11CE, 0xB0B);
    check!(read_back() == (0xA11CE, 0xB0B));
}
