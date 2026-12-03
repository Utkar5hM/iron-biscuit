//! The wrong-swizzle-equation plant of the Slice 8 gate (spec 21 §8; feature `fault-injection`): while armed, every
//! detile this runtime records uses a corrupted equation. Linear surfaces have no equation and are never touched, so
//! the hit count says how often the plant really changed a dispatch.

use biscuit_stream::tile::Surface;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static ARMED: AtomicBool = AtomicBool::new(false);
static HITS: AtomicU64 = AtomicU64::new(0);

/// Arms or disarms the plant; arming resets its hit count.
pub fn arm_swizzle(on: bool) {
    if on {
        HITS.store(0, Ordering::Relaxed);
    }
    ARMED.store(on, Ordering::Release);
}

/// Detile dispatches recorded with a corrupted equation since the plant was armed.
pub fn swizzle_hits() -> u64 {
    HITS.load(Ordering::Relaxed)
}

pub(crate) fn corrupt_swizzle(surface: &Surface, push: &mut [u32; 32]) {
    if ARMED.load(Ordering::Acquire) {
        let before = *push;
        surface.corrupt_push_words_for_plant(push);
        HITS.fetch_add(u64::from(before != *push), Ordering::Relaxed);
    }
}
