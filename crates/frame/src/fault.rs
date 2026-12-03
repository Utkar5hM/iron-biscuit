//! Planted-fault switches of the Slice 7 gate (spec 19 §7; feature `fault-injection`, never in production builds).
//! Process-wide because the structures they bend are owned deep inside a frontend runtime. Each switch counts the
//! times it changed an outcome, so a harness can tell a plant that ran from one that was never exercised.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// A planted fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// `--plant-third-queue` (F4 off): an exposed entry is skipped by every queue once any queue waited for it (the
    /// baseline two-queue rule), not only by the queues that waited.
    ThirdQueue,
    /// `--plant-desc-inplace` (F2 rename off): `GuestSlotTable::write` rewrites a host slot in place while a
    /// submission that read it may still run.
    DescInPlace,
}

static ARMED: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
static HITS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Arms or disarms `f`; arming resets its hit count.
pub fn arm(f: Fault, on: bool) {
    if on {
        HITS[f as usize].store(0, Ordering::Relaxed);
    }
    ARMED[f as usize].store(on, Ordering::Release);
}

/// True while `f` is armed.
pub fn armed(f: Fault) -> bool {
    ARMED[f as usize].load(Ordering::Acquire)
}

/// Times `f` changed an outcome since it was armed: a wait skipped that F4 keeps (`ThirdQueue`), a slot rewritten
/// in place that F2 renames (`DescInPlace`).
pub fn hits(f: Fault) -> u64 {
    HITS[f as usize].load(Ordering::Relaxed)
}

pub(crate) fn hit(f: Fault) {
    HITS[f as usize].fetch_add(1, Ordering::Relaxed);
}
