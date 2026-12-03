//! `guest2`: the source-built PE64 guest of Slice 7 (spec 19 §7). It reaches the frontend only through the two flat
//! exports of `biscuit_d3d12.dll` and the PC COM surface, and takes a [`Host2`] table as its entry argument.
//!
//! `MODE2_FRAMES`, per frame:
//! - first, the third-queue alias scene (`frames/third.rs`): DIRECT writes, COPY reads, COMPUTE observes, each
//!   through its own address of one section, with no guest fence between them;
//! - COPY queue: UPLOAD to the shared buffer, the two rename inputs and the output sentinels; COMPUTE waits its fence.
//! - COMPUTE queue: the tail kernel (ceil-divided dispatch, bounds predicates, a convergent group barrier) over the
//!   shared buffer; a descriptor pair rewritten while its list is in flight (rename); an alias view published before
//!   one dispatch and again mid-frame before the next; a write through one alias of a section read through another
//!   with no guest barrier (the owner must place it); DIRECT waits its fence.
//! - DIRECT queue: four threads record four lists of depth-tested, interpolated triangles whose root CBVs sit at
//!   256-byte strides (positions from UPLOAD, colors from what COMPUTE wrote); they are submitted in reversed order
//!   between a clear list and a readback list, presented, and the READBACK buffer is mapped after the fence and handed
//!   to the host.
//!
//! `MODE2_COM_TRAP` calls one unimplemented slot and must never return.
//!
//! Seam this guest works around: no D3D12 call places a heap over a guest view, so the alias buffers are DEFAULT heaps
//! whose range the guest unmaps and re-maps with its own section through the Slice 6 placeholder calls.

#![no_std]
#![no_main]

use biscuit_guests::slice7::*;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering::SeqCst};

mod d3d;
mod frames;
mod shaders;

#[path = "../rt.rs"]
mod rt;

/// A static reached through raw pointers only; each user states who else touches it.
pub struct Shared<T>(UnsafeCell<T>);

// SAFETY: every access goes through `get()`; the frame events order the threads' accesses.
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

static HOST: AtomicPtr<Host2> = AtomicPtr::new(core::ptr::null_mut());
static FAILED: AtomicU32 = AtomicU32::new(0);
static CHECKS: AtomicU32 = AtomicU32::new(0);
/// Set when a thread of this image did not join; the entry then returns [`RESULT_STRANDED`].
pub static STRANDED: AtomicU32 = AtomicU32::new(0);

/// The host table of this call.
pub fn host() -> &'static Host2 {
    // SAFETY: set by the entry before anything calls this; the table outlives the call.
    unsafe { &*HOST.load(SeqCst) }
}

/// Reports one observation (`N_*`).
pub fn note(key: u32, a: u64, b: u64) {
    // SAFETY: the host's callback of this ABI.
    unsafe { (host().note)(key, a, b) };
}

/// Arms or disarms the host's allocation counter on this thread.
pub fn probe(on: bool) {
    // SAFETY: as above.
    unsafe { (host().probe)(u32::from(on)) };
}

/// Declares `[addr, addr + bytes)` published; true when accepted.
pub fn publish(addr: u64, bytes: u64) -> bool {
    // SAFETY: as above.
    unsafe { (host().publish)(addr, bytes) == 0 }
}

/// CPU cycles this thread has used so far (the host's `QueryThreadCycleTime`).
pub fn cpu() -> u64 {
    // SAFETY: the host's callback of this ABI.
    unsafe { (host().cpu)() }
}

/// The performance counter.
pub fn qpc() -> i64 {
    let mut t = 0i64;
    d3d::QueryPerformanceCounter(&mut t);
    t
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
        note(N_HRESULT, u64::from(line), u64::from(hr as u32));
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
/// Called through the loader with a live [`Host2`] (or null, which is refused).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn guest_entry(table: *const Host2) -> u32 {
    // SAFETY: the host passes a table that lives for the whole call, or null.
    let Some(h) = (unsafe { table.as_ref() }) else { return 0xFFFF_0001 };
    if h.size as usize != size_of::<Host2>() {
        return 0xFFFF_0002;
    }
    HOST.store(table.cast_mut(), SeqCst);
    let mut f = 0i64;
    d3d::QueryPerformanceFrequency(&mut f);
    note(N_QPF, f as u64, 0);
    let _ = match h.mode {
        MODE2_FRAMES => frames::run(h),
        MODE2_COM_TRAP => com_trap(),
        _ => return 0xFFFF_0003,
    };
    if STRANDED.load(SeqCst) != 0 {
        return RESULT_STRANDED;
    }
    let failed = FAILED.load(SeqCst);
    note(N_RESULT, u64::from(failed), u64::from(CHECKS.load(SeqCst)));
    failed
}

/// `ID3D12Device::GetNodeCount` is not in this slice: the call must end the process through the counting trap.
fn com_trap() -> Result<(), Failed> {
    let mut device = core::ptr::null_mut();
    hr!(d3d::BiscuitD3D12CreateDevice(&d3d::IID_DEVICE, &mut device));
    let n = d3d::node_count(device);
    note(N_HRESULT, u64::from(line!()), u64::from(n));
    ensure!(false); // reached only if the slot returned
    Ok(())
}
