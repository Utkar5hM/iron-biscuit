//! Scenarios 1 to 3 of `guest3`, the storage helpers every scenario shares and the run around all of them.

use crate::d3d::{self, Obj};
use crate::draws::Recorder;
use crate::gpu::{Gpu, WAIT_MS, wait_fence};
use crate::storage::{self as ds, Dest, Request};
use crate::{Failed, Shared, data, ensure, hr, note, shutdown, textures};
use biscuit_guests::slice8::*;
use core::ptr::{null, null_mut};

const SLOTS: usize = SLOT as usize;
const AUTO_TOTAL: usize = (AUTO_REQUESTS * AUTO_BYTES) as usize;
const SUSTAIN_TOTAL: u64 = SUSTAIN_REQUESTS as u64 * SUSTAIN_BYTES as u64;

/// Memory destinations: stored, zlib, overlay.
static MEMORY: Shared<[[u8; SLOTS]; 3]> = Shared::new([[0; SLOTS]; 3]);
/// Ordered destinations: shared (delayed and overtaking), other, cancelled.
static ORDERED: Shared<[[u8; ORDER_BYTES]; 3]> = Shared::new([[0; ORDER_BYTES]; 3]);
static AUTO: Shared<[u8; AUTO_TOTAL]> = Shared::new([0; AUTO_TOTAL]);
static OVERLAY: Shared<[u8; OVERLAY_BYTES]> = Shared::new([0; OVERLAY_BYTES]);

/// The storage side: the factory, one status array and the fence every queue signals.
pub struct Io {
    pub factory: Obj,
    pub status: Obj,
    pub fence: Obj,
    pub value: u64,
}

impl Io {
    fn new(g: &mut Gpu) -> Result<Self, Failed> {
        let mut factory = null_mut();
        hr!(ds::BiscuitStorageGetFactory(&ds::IID_FACTORY, &mut factory));
        g.keep(factory)?;
        let mut status = null_mut();
        hr!(ds::create_status_array(factory, STATUS_ENTRIES, &mut status));
        g.keep(status)?;
        Ok(Self { factory, status, fence: g.fence()?, value: 0 })
    }

    pub fn queue(&self, g: &mut Gpu, capacity: u16) -> Result<Obj, Failed> {
        let mut q = null_mut();
        hr!(ds::create_queue(self.factory, capacity, &mut q));
        g.keep(q)
    }

    pub fn open(&self, g: &mut Gpu, a: &Asset) -> Result<Obj, Failed> {
        let mut f = null_mut();
        hr!(ds::open_file(self.factory, a.name.as_ptr(), &mut f));
        g.keep(f)
    }

    /// A request for the whole of asset `a` into `dest`.
    pub fn whole(&self, g: &mut Gpu, a: &Asset, dest: Dest) -> Result<Request, Failed> {
        Ok(Request::file(self.open(g, a)?, 0, a.src_len, a.codec, a.out_len, dest))
    }

    /// Enqueues the fence signal behind everything on `q`, submits, waits for it (bounded) and makes DIRECT wait on it.
    pub fn finish(&mut self, g: &Gpu, q: Obj) -> Result<(), Failed> {
        self.value += 1;
        ds::enqueue_signal(q, self.fence, self.value);
        ds::submit(q);
        wait_fence(self.fence, self.value, g.event)?;
        hr!(d3d::wait(g.queue, self.fence, self.value));
        Ok(())
    }

    /// Polls status entry `index` until it completes (bounded) and returns the polls it took.
    pub fn marker(&self, index: u32) -> Result<u64, Failed> {
        let mut polls = 0u32;
        while !ds::is_complete(self.status, index) {
            ensure!(polls < WAIT_MS);
            ds::Sleep(1);
            polls += 1;
        }
        Ok(u64::from(polls))
    }
}

fn streaming(g: &mut Gpu, io: &mut Io, h: &Host3) -> Result<(), Failed> {
    // The overlay: written through the mounted shims, then read back through storage.
    let text = OVERLAY.get();
    for i in 0..OVERLAY_BYTES {
        // SAFETY: single thread; nothing else reads the buffer yet.
        unsafe { (*text)[i] = overlay_byte(i) };
    }
    let file = ds::CreateFileW(h.streams[S_OVERLAY].name.as_ptr(), 0x4000_0000, 0, null(), 2, 0x80, null_mut());
    ensure!(file as isize != -1);
    let mut done = 0;
    ensure!(ds::WriteFile(file, text.cast(), OVERLAY_BYTES as u32, &mut done, null_mut()) != 0 && done == OVERLAY_BYTES as u32);
    ensure!(d3d::CloseHandle(file) != 0);

    let bytes = STREAMS as u64 * SLOT;
    let dst = g.buffer(d3d::HEAP_DEFAULT, bytes)?;
    let host_dst = g.buffer(d3d::HEAP_READBACK, SLOT)?;
    let upload = g.buffer(d3d::HEAP_UPLOAD, bytes)?;
    let mut p = null_mut();
    hr!(d3d::map(upload, &mut p));
    // SAFETY: the mapped UPLOAD buffer of `bytes` bytes.
    unsafe { core::ptr::write_bytes(p.cast::<u8>(), 0xA5, bytes as usize) };
    // DIRECT owns the DEFAULT destination first: the lanes must take it over.
    g.copy(dst, upload, bytes)?;

    let q = io.queue(g, 256)?;
    for (i, a) in h.streams.iter().enumerate() {
        let memory = |k: usize| {
            // SAFETY: in range; the destination is not read until the request completed.
            Dest::Memory(unsafe { (&raw mut (*MEMORY.get())[k]).cast() }, a.out_len)
        };
        let dest = match i {
            S_STORED_MEM => memory(0),
            S_ZLIB_MEM => memory(1),
            S_OVERLAY => memory(2),
            S_STORED_HOST => Dest::Buffer(host_dst, 0, a.out_len),
            _ => Dest::Buffer(dst, i as u64 * SLOT, a.out_len),
        };
        // The overlay file's stored length is the guest's own.
        let r = io.whole(g, a, dest)?;
        ds::enqueue(q, &r);
        ds::enqueue_status(q, io.status, i as u32);
    }
    io.finish(g, q)?;
    for i in 0..STREAMS {
        ensure!(ds::is_complete(io.status, i as u32));
        note(N3_STREAM_STATUS, i as u64, u64::from(ds::status_hr(io.status, i as u32) as u32));
    }
    let readback = g.readback;
    g.copy(readback, dst, bytes)?;
    // A READBACK destination is read where it is: it is never a copy source.
    let mut host_bytes = null_mut();
    hr!(d3d::map(host_dst, &mut host_bytes));
    for (i, a) in h.streams.iter().enumerate() {
        let from = match i {
            // SAFETY: completed above.
            S_STORED_MEM => unsafe { (&raw const (*MEMORY.get())[0]).cast() },
            // SAFETY: as above.
            S_ZLIB_MEM => unsafe { (&raw const (*MEMORY.get())[1]).cast() },
            // SAFETY: as above.
            S_OVERLAY => unsafe { (&raw const (*MEMORY.get())[2]).cast() },
            S_STORED_HOST => host_bytes.cast_const().cast(),
            _ => g.mapped.wrapping_add(i * SLOTS),
        };
        data(D_STREAM, i as u32, 0, from, u64::from(a.out_len));
    }
    ds::close_queue(q);
    Ok(())
}

fn ordering(g: &mut Gpu, io: &mut Io, h: &Host3) -> Result<(), Failed> {
    let ordered = |k: usize| {
        // SAFETY: in range; read only after completion.
        unsafe { (&raw mut (*ORDERED.get())[k]).cast::<u8>() }
    };
    // The delayed first request and a later one write the same bytes: the last writer finished last.
    // SAFETY: the host's callback of this ABI.
    ensure!(unsafe { (h.delay)(u64::MAX, TAG_DELAY, 2) } == 0);
    let q = io.queue(g, 128)?;
    let mut first = io.whole(g, &h.order[0], Dest::Memory(ordered(0), h.order[0].out_len))?;
    first.tag = TAG_DELAY;
    ds::enqueue(q, &first);
    ds::enqueue_status(q, io.status, 0);
    let second = io.whole(g, &h.order[1], Dest::Memory(ordered(0), h.order[1].out_len))?;
    ds::enqueue(q, &second);
    let third = io.whole(g, &h.order[2], Dest::Memory(ordered(1), h.order[2].out_len))?;
    ds::enqueue(q, &third);
    ds::enqueue_status(q, io.status, 1);
    ensure!(!ds::is_complete(io.status, 0) && !ds::is_complete(io.status, 1) && ds::status_hr(io.status, 1) == ds::E_PENDING);
    io.value += 1;
    ds::enqueue_signal(q, io.fence, io.value);
    ds::submit(q);
    let polls = io.marker(1)?;
    // The later marker never completes ahead of the earlier one.
    ensure!(ds::is_complete(io.status, 0));
    ensure!(ds::status_hr(io.status, 0) == 0 && ds::status_hr(io.status, 1) == 0);
    wait_fence(io.fence, io.value, g.event)?;
    note(N3_ORDER, polls, d3d::completed(io.fence));
    data(D_ORDER_SHARED, 0, 0, ordered(0), u64::from(h.order[0].out_len));
    data(D_ORDER_OTHER, 0, 0, ordered(1), u64::from(h.order[2].out_len));
    ds::close_queue(q);

    // Auto-submit: no `Submit` call; the marker is the entry that reaches half the capacity.
    let q = io.queue(g, AUTO_CAPACITY)?;
    // SAFETY: plain data, all zero is valid.
    let mut info: ds::QueueInfo = unsafe { core::mem::zeroed() };
    let mut until = [0u64; 3];
    ds::query_info(q, &mut info);
    until[0] = u64::from(info.request_count_until_auto_submit);
    let file = io.open(g, &h.auto)?;
    for k in 0..AUTO_REQUESTS {
        let at = (k * AUTO_BYTES) as usize;
        // SAFETY: in range of the destination.
        let to = Dest::Memory(unsafe { AUTO.get().cast::<u8>().add(at) }, AUTO_BYTES);
        ds::enqueue(q, &Request::file(file, at as u64, AUTO_BYTES, CODEC_NONE, AUTO_BYTES, to));
    }
    ds::query_info(q, &mut info);
    until[1] = u64::from(info.request_count_until_auto_submit);
    ds::enqueue_status(q, io.status, 2);
    ds::query_info(q, &mut info);
    until[2] = u64::from(info.request_count_until_auto_submit);
    note(N3_AUTO, until[0] << 32 | until[1], until[2]);
    ensure!(until == [u64::from(AUTO_CAPACITY / 2), 1, u64::from(AUTO_CAPACITY / 2)]);
    io.marker(2)?;
    ensure!(ds::status_hr(io.status, 2) == 0);
    data(D_AUTO, 0, 0, AUTO.get().cast(), AUTO_TOTAL as u64);

    // A tag group cancelled before submission.
    for _ in 0..CANCELLED {
        let mut r = io.whole(g, &h.order[0], Dest::Memory(ordered(2), h.order[0].out_len))?;
        r.tag = TAG_CANCEL;
        ds::enqueue(q, &r);
    }
    ds::cancel(q, u64::MAX, TAG_CANCEL);
    ds::enqueue_status(q, io.status, 3);
    ds::submit(q);
    io.marker(3)?;
    ensure!(ds::status_hr(io.status, 3) == ds::E_ABORT);
    ds::close_queue(q);
    Ok(())
}

/// A live storage counter (`C_*`).
pub fn counter(h: &Host3, which: u32) -> u64 {
    // SAFETY: the host's callback of this ABI.
    unsafe { (h.counter)(which) }
}

/// `SetStagingBufferSize`, then waits (bounded) until the ring has that size.
pub fn staging(io: &Io, h: &Host3, bytes: u32) -> Result<(), Failed> {
    hr!(ds::set_staging(io.factory, bytes));
    let mut polls = 0;
    while counter(h, C_STAGING) != u64::from(bytes) {
        ensure!(polls < WAIT_MS);
        ds::Sleep(1);
        polls += 1;
    }
    Ok(())
}

fn sustained(g: &mut Gpu, io: &mut Io, h: &Host3) -> Result<(), Failed> {
    staging(io, h, SUSTAIN_RING)?;
    // Never touched by DIRECT before storage: its heap binds at the lanes' first submission.
    let dst = g.buffer(d3d::HEAP_DEFAULT, SUSTAIN_TOTAL)?;
    let q = io.queue(g, 256)?;
    let files = [io.open(g, &h.sustain[0])?, io.open(g, &h.sustain[1])?];
    for k in 0..SUSTAIN_REQUESTS {
        let a = &h.sustain[(k % 2) as usize];
        let to = Dest::Buffer(dst, u64::from(k) * u64::from(SUSTAIN_BYTES), a.out_len);
        ds::enqueue(q, &Request::file(files[(k % 2) as usize], 0, a.src_len, a.codec, a.out_len, to));
    }
    ds::enqueue_status(q, io.status, 4);
    io.finish(g, q)?;
    hr!(ds::status_hr(io.status, 4));
    let readback = g.readback;
    g.copy(readback, dst, SUSTAIN_TOTAL)?;
    data(D_SUSTAIN, 0, 0, g.mapped, SUSTAIN_TOTAL);
    ds::close_queue(q);
    staging(io, h, DEFAULT_RING)
}

/// Scenarios 1 to 6.
fn streamed(g: &mut Gpu, io: &mut Io, h: &Host3, rec: &Recorder) -> Result<(), Failed> {
    note(N3_PHASE, 1, 0);
    streaming(g, io, h)?;
    note(N3_PHASE, 2, 0);
    ordering(g, io, h)?;
    note(N3_PHASE, 3, 0);
    sustained(g, io, h)?;
    for scenario in [4, 5, 6] {
        note(N3_PHASE, u64::from(scenario), 0);
        textures::stream(g, io, h, scenario, rec)?;
    }
    Ok(())
}

/// Every scenario, then the release of every object.
pub fn run(h: &Host3) -> Result<(), Failed> {
    let mut g = Gpu::new()?;
    let mut io = Io::new(&mut g)?;
    let rec = Recorder::new(&mut g, h.draws)?;
    // The recording thread is stopped before the guest returns, whatever the scenarios did.
    let done = streamed(&mut g, &mut io, h, &rec);
    let stopped = rec.stop();
    done?;
    stopped?;
    note(N3_PHASE, u64::from(SCENE_CLOSE), 0);
    shutdown::run(&mut g, &mut io, h, SCENE_CLOSE)?;
    // Last: the storage runtime is gone afterwards.
    note(N3_PHASE, u64::from(SCENE_UNINSTALL), 0);
    shutdown::run(&mut g, &mut io, h, SCENE_UNINSTALL)?;
    g.release()
}
