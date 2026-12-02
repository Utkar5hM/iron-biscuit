//! `guest1-trap`: the smallest planted fault. It imports `xgameruntime.dll!XSystemGetConsoleId`, which no service
//! implements, and calls it with four recognizable raw arguments (spec 17 §7.3). Under the loader the call reaches
//! a fail-loud trampoline: the process ends with `TRAP_EXIT` and one log line names the DLL, the export and the four
//! arguments. Never run natively: its imports resolve only through the loader.

#![no_std]
#![no_main]

use biscuit_guests::{HostTable, TRAP_ARGS};
use core::sync::atomic::{AtomicPtr, Ordering};

#[path = "../rt.rs"]
mod rt;

#[link(name = "xgameruntime", kind = "raw-dylib")]
unsafe extern "system" {
    fn XSystemGetConsoleId(a: u64, b: u64, c: u64, d: u64) -> u64;
}

/// A pointer to static data, so the image carries a base relocation and loads under `ForceRelocate` too.
static ARGS: AtomicPtr<[u64; 4]> = AtomicPtr::new(core::ptr::from_ref(&TRAP_ARGS).cast_mut());

/// Entry point (the PE entry): one call that never returns when the trampoline is in place.
///
/// # Safety
/// Called by the harness through the loader; `_host` is unused.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn guest_entry(_host: *const HostTable) -> u32 {
    // SAFETY: the pointer was initialized to the address of `TRAP_ARGS`, a live static.
    let [a, b, c, d] = unsafe { *ARGS.load(Ordering::Relaxed) };
    // SAFETY: an import bound to a trampoline slot; the arguments are plain integers.
    let r = unsafe { XSystemGetConsoleId(a, b, c, d) };
    // Only reachable if the import was (wrongly) implemented: report that as a distinct non-zero code.
    0x7000_0000 | (r as u32 & 0xFFFF)
}
