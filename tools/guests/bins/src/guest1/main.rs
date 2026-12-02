//! `guest1`: the source-built PE64 guest of Slice 6 (spec 17 §7). One executable, three modes chosen by the harness
//! through the [`HostTable`] it receives as the only argument of its entry point:
//!
//! - `MODE_SERVICES` (§7.1): TLS callbacks and a template value on the primary and a worker thread, an exception
//!   raised three frames deep and caught by a frame handler declared in `.pdata`, `RtlLookupFunctionEntry`, the task
//!   queue in all four modes, `XAsync`, `XSystem`, offline `XUser`, `XGameSave`, the absent-device sinks and dynamic
//!   lookup hits;
//! - `MODE_ALIAS` (§7.2): 64 KiB and 4 MiB views of one physical allocation at two addresses through the `kernelx`
//!   placeholder calls, byte-exact writes through A read through B, a subrange remapped onto a second allocation, and
//!   `host.publish` of chosen pages;
//! - `MODE_PROBE`: the one planted `GetProcAddress` miss (one loader probe), never part of a clean boot.
//!
//! `#![no_std]`, no C runtime: the image links only the four runtime modules (`api`), so it is a real PE32+ with a
//! base relocation table, a static TLS directory with callbacks, and a `.pdata` that holds our own frame handler.
//! Never run natively: its imports resolve only through the loader.

#![no_std]
#![no_main]

use biscuit_guests::{HostTable, KEY_CODE_ADDR, KEY_RESULT, MODE_ALIAS, MODE_PROBE, MODE_SERVICES};
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering::SeqCst};

mod alias;
mod api;
mod seh;
mod services;
mod tasks;
mod tls;

#[path = "../rt.rs"]
mod rt;

/// A static the guest mutates through raw pointers only (never a reference), shared between its threads.
pub struct Shared<T>(UnsafeCell<T>);

// SAFETY: every access goes through `get()` and raw pointers; each user documents who else touches the value.
unsafe impl<T> Sync for Shared<T> {}

impl<T> Shared<T> {
    /// Wraps `v`.
    pub const fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }

    /// The raw pointer to the value.
    pub const fn get(&self) -> *mut T {
        self.0.get()
    }
}

/// The table of the call in progress (null before the first entry).
static HOST: AtomicPtr<HostTable> = AtomicPtr::new(core::ptr::null_mut());
static FAILED: AtomicU32 = AtomicU32::new(0);
static CHECKS: AtomicU32 = AtomicU32::new(0);

/// Reports one observation to the harness (a no-op before the first entry).
pub fn note(key: u32, a: u64, b: u64) {
    let h = HOST.load(SeqCst);
    if !h.is_null() {
        // SAFETY: the harness table outlives every call into this image; `note` is its callback of the same ABI.
        unsafe { ((*h).note)(key, a, b) };
    }
}

/// Declares `[addr, addr + bytes)` published; `true` when the harness accepted it.
pub fn publish(addr: u64, bytes: u64) -> bool {
    let h = HOST.load(SeqCst);
    // SAFETY: as in `note`; `publish` is the harness callback of the same ABI.
    !h.is_null() && unsafe { ((*h).publish)(addr, bytes) } == 0
}

/// Records the outcome of one check. The id is the source line plus the module's `IDS` base (services 20000,
/// tasks 30000, alias 40000, seh 50000, tls 60000), so a failure names itself.
pub fn record(line: u32, ok: bool) {
    CHECKS.fetch_add(1, SeqCst);
    if !ok {
        let _ = FAILED.compare_exchange(0, line, SeqCst, SeqCst);
    }
}

macro_rules! check {
    ($ok:expr) => {
        $crate::record(IDS + line!(), $ok)
    };
}
pub(crate) use check;

/// Polls `done` every millisecond for up to `ms`.
pub fn wait_for(ms: u32, done: impl Fn() -> bool) -> bool {
    for _ in 0..ms {
        if done() {
            return true;
        }
        api::Sleep(1);
    }
    done()
}

/// The current `QueryPerformanceCounter` value.
pub fn qpc() -> i64 {
    let mut t = 0i64;
    api::QueryPerformanceCounter(&mut t);
    t
}

/// A NUL-terminated UTF-16 string for the `W` calls (`N` = length + 1).
pub const fn wide<const N: usize>(s: &str) -> [u16; N] {
    let b = s.as_bytes();
    let mut out = [0u16; N];
    let mut i = 0;
    while i < b.len() {
        out[i] = b[i] as u16;
        i += 1;
    }
    out
}

/// The PE entry point: the harness calls it (after `process_attach`) once per phase.
///
/// # Safety
/// Called through the loader with a live [`HostTable`] (or null, which is refused).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn guest_entry(host: *const HostTable) -> u32 {
    // SAFETY: the harness passes a table that lives for the whole call, or null.
    let Some(h) = (unsafe { host.as_ref() }) else { return 0xFFFF_0001 };
    if h.size as usize != size_of::<HostTable>() {
        return 0xFFFF_0002;
    }
    HOST.store(host.cast_mut(), SeqCst);
    FAILED.store(0, SeqCst);
    CHECKS.store(0, SeqCst);
    note(KEY_CODE_ADDR, guest_entry as *const () as usize as u64, 0);
    match h.mode {
        MODE_SERVICES => services::run(h),
        MODE_ALIAS => alias::run(h),
        MODE_PROBE => services::probe(),
        _ => return 0xFFFF_0003,
    }
    let failed = FAILED.load(SeqCst);
    note(KEY_RESULT, u64::from(failed), u64::from(CHECKS.load(SeqCst)));
    failed
}
