//! The third-queue alias scene (spec 19 F4 and §7): one section seen at three guest addresses, one per queue. Every
//! frame DIRECT writes it through address 0 after a chain of serialised copies, COPY reads it through address 1 and
//! records a barrier, and COMPUTE reads it through address 2. No guest fence orders the three submissions: the owner
//! places both waits. COMPUTE is the third observer: the COPY queue's wait covers the COPY queue only, so the DIRECT
//! write must stay exposed to COMPUTE. With the F4 mask off it is not, and the observer's read races the write.
//!
//! Each reader copies into a READBACK buffer of its own: a shared one would order the observer after the first reader
//! (the owner waits for a placement's last write), and a DEFAULT destination read later by DIRECT would need a family
//! transfer whose release also orders it. Either would hide the lost dependency.

use super::{PAGE, REGION, State, UP_SCENE, adopt, allocator, buffer, committed, fill, list, section, submit};
use crate::d3d::{self, Obj};
use crate::{Failed, ensure, hr};
use biscuit_guests::slice7::*;
use core::ffi::c_void;
use core::ptr::null_mut;

const QUEUES: usize = 3;

/// The scene's objects, in queue order DIRECT, COPY, COMPUTE.
#[derive(Clone, Copy)]
pub struct Third {
    allocs: [Obj; QUEUES],
    lists: [Obj; QUEUES],
    heaps: [Obj; QUEUES],
    /// The section at three guest addresses.
    views: [Obj; QUEUES],
    /// Two DIRECT-only pages the writer's delay chain copies between.
    slow_heap: Obj,
    slow: Obj,
    section: *mut c_void,
    /// First reader's and observer's READBACK buffers, and their mappings.
    reads: [Obj; 2],
    mapped: [*const u32; 2],
}

pub(super) fn create(s: &State) -> Result<Third, Failed> {
    // SAFETY: every field is a raw pointer or an array of them: all zero is a valid value.
    let mut t: Third = unsafe { core::mem::zeroed() };
    t.section = section()?;
    for (i, kind) in [d3d::DIRECT, d3d::COPY, d3d::COMPUTE].into_iter().enumerate() {
        t.allocs[i] = allocator(s, kind)?;
        t.lists[i] = list(s, kind, t.allocs[i])?;
        hr!(d3d::create_heap(s.device, d3d::HEAP_DEFAULT, PAGE, &mut t.heaps[i]));
        t.views[i] = buffer(s, t.heaps[i], 0, PAGE)?;
        adopt(t.section, d3d::gpu_va(t.views[i]))?;
    }
    hr!(d3d::create_heap(s.device, d3d::HEAP_DEFAULT, 2 * PAGE, &mut t.slow_heap));
    t.slow = buffer(s, t.slow_heap, 0, 2 * PAGE)?;
    for i in 0..2 {
        t.reads[i] = committed(s, d3d::HEAP_READBACK, &d3d::ResDesc::buffer(REGION))?;
        let mut p = null_mut();
        hr!(d3d::map(t.reads[i], &mut p));
        ensure!(!p.is_null());
        t.mapped[i] = p.cast_const().cast();
    }
    Ok(t)
}

/// Records and submits the writer, the first reader and the observer, in that order, with no fence between them.
pub(super) fn run(s: &State) -> Result<(), Failed> {
    let t = &s.third;
    for i in 0..QUEUES {
        hr!(d3d::reset_allocator(t.allocs[i]));
        hr!(d3d::reset(t.lists[i], t.allocs[i]));
    }
    let [writer, first, observer] = t.lists;
    for _ in 0..SCENE_COPIES {
        d3d::copy_buffer(writer, t.slow, PAGE, t.slow, 0, PAGE);
        d3d::barrier(writer);
    }
    d3d::copy_buffer(writer, t.views[0], 0, s.upload, UP_SCENE, REGION);
    // The barrier is what lets the first reader's wait mark the write as waited for by its queue.
    d3d::barrier(first);
    d3d::copy_buffer(first, t.reads[0], 0, t.views[1], 0, REGION);
    d3d::copy_buffer(observer, t.reads[1], 0, t.views[2], 0, REGION);
    for l in t.lists {
        hr!(d3d::close(l));
    }
    submit(s.qd, &[writer]);
    submit(s.qy, &[first]);
    submit(s.qc, &[observer]);
    Ok(())
}

/// Appends both readers' words to the frame's readback, in regions no GPU command writes. Call once the frame fence
/// completed: the COPY and COMPUTE queues run later submissions the DIRECT queue waits for.
pub(super) fn collect(s: &State) {
    for (i, &src) in s.third.mapped.iter().enumerate() {
        let at = RT_BYTES + (OBSERVER - 1 + i) * REGION as usize;
        // SAFETY: both sources are mapped for `REGION` bytes and their writers completed; the destination lies in the
        // mapped main READBACK buffer (`READBACK_BYTES`), in a region only this thread writes.
        unsafe { fill(s.mapped.cast_mut().add(at), REGION_WORDS, |w| src.add(w as usize).read_volatile()) };
    }
}

pub(super) fn release(t: &Third) -> Result<(), Failed> {
    for o in t.lists.into_iter().chain(t.allocs).chain(t.views).chain(t.reads).chain([t.slow]) {
        d3d::release(o);
    }
    for o in t.heaps.into_iter().chain([t.slow_heap]) {
        d3d::release(o);
    }
    ensure!(d3d::CloseHandle(t.section) != 0);
    Ok(())
}
