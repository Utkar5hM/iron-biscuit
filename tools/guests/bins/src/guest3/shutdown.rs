//! Scenarios 7 and 8 of `guest3`: shutdown with requests in flight. A delayed first request sits on one queue while a
//! bulk queue streams through a shrunken staging ring; once the ring has been reused, either both queues are closed
//! (7) or the storage runtime is uninstalled under them (8). Every request must then already have ended, completed or
//! cancelled, nothing may write a destination any more, and the destination buffer is released at once.

use crate::d3d::{self, Obj};
use crate::gpu::{Gpu, WAIT_MS, wait_fence};
use crate::scenes::{Io, counter, staging};
use crate::storage::{self as ds, Dest, Request};
use crate::{Failed, Shared, data, ensure, hr, note};
use biscuit_guests::slice8::*;

const BYTES: usize = SUSTAIN_BYTES as usize;
const MEMORIES: usize = (SHUT_REQUESTS / SHUT_MEM_EVERY) as usize;
const TOTAL: u64 = SHUT_REQUESTS as u64 * SUSTAIN_BYTES as u64;
const POISON: u8 = 0xCD;

/// Memory destinations of the bulk queue.
static MEMORY: Shared<[[u8; BYTES]; MEMORIES]> = Shared::new([[0; BYTES]; MEMORIES]);
/// Memory destination of the delayed request and of the late one.
static HELD: Shared<[u8; ORDER_BYTES]> = Shared::new([0; ORDER_BYTES]);

fn in_memory(k: u32) -> bool {
    k % SHUT_MEM_EVERY == SHUT_MEM_AT
}

fn memory(k: u32) -> *mut u8 {
    // SAFETY: in range; written by storage only while the request is pending.
    unsafe { MEMORY.get().cast::<u8>().add((k / SHUT_MEM_EVERY) as usize * BYTES) }
}

/// Fills every memory destination with the poison byte, waits and checks that nothing wrote after the shutdown.
fn quiet() -> Result<(), Failed> {
    let areas = [(MEMORY.get().cast::<u8>(), MEMORIES * BYTES), (HELD.get().cast::<u8>(), ORDER_BYTES)];
    for (p, n) in areas {
        // SAFETY: the static destinations; every request into them has ended.
        unsafe { core::ptr::write_bytes(p, POISON, n) };
    }
    ds::Sleep(200);
    for (p, n) in areas {
        for i in 0..n {
            // SAFETY: as above; volatile because a straggling write is exactly what is looked for.
            ensure!(unsafe { p.add(i).read_volatile() } == POISON);
        }
    }
    Ok(())
}

pub fn run(g: &mut Gpu, io: &mut Io, h: &Host3, scenario: u32) -> Result<(), Failed> {
    staging(io, h, SUSTAIN_RING)?;
    let dst = g.loose_buffer(TOTAL)?;
    let held_queue = io.queue(g, 128)?;
    let bulk = io.queue(g, 256)?;
    // SAFETY: the host's callback of this ABI.
    ensure!(unsafe { (h.delay)(u64::MAX, TAG_SHUT, u32::MAX) } == 0);
    // SAFETY: the static destination.
    let mut held = io.whole(g, &h.order[0], Dest::Memory(HELD.get().cast(), h.order[0].out_len))?;
    held.tag = TAG_SHUT;
    ds::enqueue(held_queue, &held);
    ds::enqueue_status(held_queue, io.status, SHUT_HELD_STATUS);
    let files = [io.open(g, &h.sustain[0])?, io.open(g, &h.sustain[1])?];
    for k in 0..SHUT_REQUESTS {
        let a = &h.sustain[(k % 2) as usize];
        let to = if in_memory(k) { Dest::Memory(memory(k), a.out_len) } else { Dest::Buffer(dst, u64::from(k) * u64::from(SUSTAIN_BYTES), a.out_len) };
        ds::enqueue(bulk, &Request::file(files[(k % 2) as usize], 0, a.src_len, a.codec, a.out_len, to));
        ds::enqueue_status(bulk, io.status, SHUT_STATUS + k);
    }
    io.value += 1;
    ds::enqueue_signal(bulk, io.fence, io.value);
    let wraps = counter(h, C_WRAPS);
    ds::submit(held_queue);
    ds::submit(bulk);
    // The ring has been reused, and requests are still pending.
    let mut polls = 0;
    while counter(h, C_WRAPS) < wraps + 2 {
        ensure!(polls < WAIT_MS);
        ds::Sleep(1);
        polls += 1;
    }
    let live = counter(h, C_LIVE);
    ensure!(live > 1);
    note(N3_SHUT, u64::from(scenario), live);
    if scenario == SCENE_CLOSE {
        ds::close_queue(held_queue);
        ds::close_queue(bulk);
    } else {
        // SAFETY: the host's callback of this ABI.
        ensure!(unsafe { (h.shutdown)() } == 0);
    }
    // Both ways out return only once every request has ended: no polling.
    ensure!(ds::is_complete(io.status, SHUT_HELD_STATUS));
    let hr = ds::status_hr(io.status, SHUT_HELD_STATUS);
    note(N3_SHUT_STATUS, u64::from(scenario) << 32 | u64::from(SHUT_REQUESTS), u64::from(hr as u32));
    ensure!(hr == ds::E_ABORT);
    let (mut done, mut aborted) = (0, 0);
    for k in 0..SHUT_REQUESTS {
        ensure!(ds::is_complete(io.status, SHUT_STATUS + k));
        let hr = ds::status_hr(io.status, SHUT_STATUS + k);
        note(N3_SHUT_STATUS, u64::from(scenario) << 32 | u64::from(k), u64::from(hr as u32));
        ensure!(hr == 0 || hr == ds::E_ABORT);
        if hr == 0 {
            done += 1;
            if in_memory(k) {
                data(D_SHUT_MEM, scenario, k, memory(k), u64::from(SUSTAIN_BYTES));
            }
        } else {
            aborted += 1;
        }
    }
    ensure!(done > 0 && aborted > 0);
    // The signal behind the abandoned requests still arrives.
    wait_fence(io.fence, io.value, g.event)?;
    hr!(d3d::wait(g.queue, io.fence, io.value));
    quiet()?;
    note(N3_SHUT_QUIET, u64::from(scenario), 1);
    let readback = g.readback;
    g.run(|_, l| d3d::copy_buffer(l, readback, 0, dst, 0, TOTAL))?;
    data(D_SHUT, scenario, 0, g.mapped, TOTAL);
    // Released at once: any later storage access to it would be a use after free the validation layer reports.
    d3d::release(dst);
    if scenario == SCENE_CLOSE {
        return staging(io, h, DEFAULT_RING);
    }
    late(g, io, h, bulk, [held_queue, bulk])
}

/// A request enqueued after the uninstall ends cancelled, at once, and its markers still fire.
fn late(g: &mut Gpu, io: &mut Io, h: &Host3, q: Obj, close: [Obj; 2]) -> Result<(), Failed> {
    // SAFETY: the static destination.
    let r = io.whole(g, &h.order[0], Dest::Memory(HELD.get().cast(), h.order[0].out_len));
    // `OpenFile` on a stopped runtime still resolves through the mount.
    let r = r?;
    ds::enqueue(q, &r);
    ds::enqueue_status(q, io.status, SHUT_LATE_STATUS);
    io.value += 1;
    ds::enqueue_signal(q, io.fence, io.value);
    ds::submit(q);
    ensure!(ds::is_complete(io.status, SHUT_LATE_STATUS) && ds::status_hr(io.status, SHUT_LATE_STATUS) == ds::E_ABORT);
    wait_fence(io.fence, io.value, g.event)?;
    for q in close {
        ds::close_queue(q);
    }
    Ok(())
}
