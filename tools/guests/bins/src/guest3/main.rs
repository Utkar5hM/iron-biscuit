//! `guest3`: the source-built PE64 guest of Slice 8 (spec 21 §8). It reaches storage only through the one export of
//! `biscuit_storage.dll` and the PC DirectStorage COM surface, the frontend only through `biscuit_d3d12.dll`, and
//! files only through the mounted `kernelx` shims. It takes a [`Host3`] table as its entry argument; the harness
//! generates every file it names at run time and judges every byte it hands back.
//!
//! Scenarios (each quiescent before the next):
//! 1. async streaming of stored, zlib, entropy and zlib-then-entropy requests to memory, DEFAULT and READBACK
//!    buffers (DIRECT owns the DEFAULT buffer first and reads it back after), one from a file the guest wrote through
//!    the overlay; one status entry per request and a fence signal;
//! 2. ordering: a delayed first request that a later one overtakes, a status entry read by the guest as completion
//!    marker, a queue that submits itself at half capacity, and a cancelled tag group;
//! 3. sustained streaming through a shrunken staging ring;
//! 4. to 6. textures (entropy-coded, tiled 1 B / 2 B, then tiled 3D) streamed and then sampled on DIRECT; after
//!    each, a recording thread draws that scenario's 2D textures (spec 21 R1, `draws.rs`);
//! 7. and 8. shutdown with requests pending and the staging ring being reused: queue `Close`, then the runtime
//!    uninstalled under the guest.

#![no_std]
#![no_main]

use biscuit_guests::slice8::*;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering::SeqCst};

#[path = "../guest2/d3d.rs"]
#[allow(dead_code)]
mod base;
mod d3d;
mod draws;
mod gpu;
mod scenes;
mod shaders;
#[path = "../guest2/shaders.rs"]
#[allow(dead_code)]
mod shaders2;
mod shutdown;
mod storage;
mod textures;

#[path = "../rt.rs"]
mod rt;

/// A static reached through raw pointers only; each user states who else touches it.
pub struct Shared<T>(UnsafeCell<T>);

// SAFETY: one guest thread touches these, except the recording thread's job, which the two hand over by events
// (`draws.rs`); storage writes destinations only between `Submit` and their completion, during which the guest does
// not read them.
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

static HOST: AtomicPtr<Host3> = AtomicPtr::new(core::ptr::null_mut());
static FAILED: AtomicU32 = AtomicU32::new(0);
static CHECKS: AtomicU32 = AtomicU32::new(0);
/// Set when a thread of this image did not join; the entry then returns [`RESULT_STRANDED`].
pub static STRANDED: AtomicU32 = AtomicU32::new(0);

/// The host table of this call.
pub fn host() -> &'static Host3 {
    // SAFETY: set by the entry before anything calls this; the table outlives the call.
    unsafe { &*HOST.load(SeqCst) }
}

/// Reports one observation (`N3_*`).
pub fn note(key: u32, a: u64, b: u64) {
    // SAFETY: the host's callback of this ABI.
    unsafe { (host().note)(key, a, b) };
}

/// Hands the host `bytes` bytes at `data` (`D_*`).
#[allow(clippy::not_unsafe_ptr_arg_deref)] // the pointer is only forwarded to the host's callback
pub fn data(kind: u32, index: u32, sub: u32, data: *const u8, bytes: u64) {
    // SAFETY: as above; the bytes are live and written.
    unsafe { (host().data)(kind, index, sub, data, bytes) };
}

/// A failed check; the first one names the run's result.
#[derive(Clone, Copy)]
pub struct Failed;

/// Counts one check made at source line `line`.
pub fn check(line: u32, ok: bool) -> Result<(), Failed> {
    CHECKS.fetch_add(1, SeqCst);
    if ok {
        return Ok(());
    }
    let _ = FAILED.compare_exchange(0, line, SeqCst, SeqCst);
    Err(Failed)
}

/// [`check`] of an HRESULT, reporting a failing value.
pub fn status(line: u32, hr: i32) -> Result<(), Failed> {
    if hr != 0 {
        note(N3_HRESULT, u64::from(line), u64::from(hr as u32));
    }
    check(line, hr == 0)
}

macro_rules! ensure {
    ($ok:expr) => {
        $crate::check(line!(), $ok)?
    };
}
macro_rules! hr {
    ($call:expr) => {
        $crate::status(line!(), $call)?
    };
}
pub(crate) use {ensure, hr};

/// The PE entry point.
///
/// # Safety
/// Called through the loader with a live [`Host3`] (or null, which is refused).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn guest_entry(table: *const Host3) -> u32 {
    // SAFETY: the host passes a table that lives for the whole call, or null.
    let Some(h) = (unsafe { table.as_ref() }) else { return 0xFFFF_0001 };
    if h.size as usize != size_of::<Host3>() || h.mode != MODE3_RUN {
        return 0xFFFF_0002;
    }
    HOST.store(table.cast_mut(), SeqCst);
    let mut f = 0i64;
    if d3d::QueryPerformanceFrequency(&mut f) != 0 && f > 0 {
        note(N3_QPF, f as u64, 0);
    }
    let _ = scenes::run(h);
    note(N3_LISTS, u64::from(gpu::LISTS.load(SeqCst)), 0);
    if STRANDED.load(SeqCst) != 0 {
        return RESULT_STRANDED;
    }
    let failed = FAILED.load(SeqCst);
    note(N3_RESULT, u64::from(failed), u64::from(CHECKS.load(SeqCst)));
    failed
}
