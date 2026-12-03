//! The Slice 7 fixture ABI (spec 19 §7): the table `slice7-load` passes `guest2`, the project-owned present plane and
//! the scene both sides derive their numbers from. Plain data and integer math only: `no_std`, no unsafe.

use core::ffi::c_void;

/// `Host2::mode`: the frame loop.
pub const MODE2_FRAMES: u32 = 0;
/// `Host2::mode`: call one unimplemented COM slot (`ID3D12Device::GetNodeCount`, slot 7), which must never return.
pub const MODE2_COM_TRAP: u32 = 1;
/// `guest2`'s entry result when a recording thread did not join in time: it may still run guest code, so the host
/// must not unload the image or free anything the thread can reach, and exits nonzero instead.
pub const RESULT_STRANDED: u32 = 0xFFFF_0010;
/// `Host2::flags`: present every frame through `IBiscuitPresent`.
pub const FLAG_PRESENT: u32 = 1;

/// `Host2::note` keys: first failing check (`a` = source line, 0 = none; `b` = checks run).
pub const N_RESULT: u32 = 1;
/// One recording thread's list: `a` = QPC ticks, `b` = draws.
pub const N_RECORD: u32 = 2;
/// One `ExecuteCommandLists`: `a` = QPC ticks.
pub const N_SUBMIT: u32 = 3;
/// Pipeline creation to the end of the first recorded draw that bound it: `a` = QPC ticks.
pub const N_PSO: u32 = 4;
/// QPC frequency: `a` = ticks per second.
pub const N_QPF: u32 = 5;
/// An HRESULT that was not `S_OK`: `a` = source line, `b` = value.
pub const N_HRESULT: u32 = 6;
/// A shader-visible descriptor write starts: `a` = heap index, `b` = guest address of the new view.
pub const N_DESC: u32 = 7;
/// That write returned: `a` = heap index.
pub const N_DESC_DONE: u32 = 8;
/// The next `ExecuteCommandLists` reads these heap indices: `a` = bit mask.
pub const N_READS: u32 = 9;
/// That `ExecuteCommandLists` returned.
pub const N_READS_DONE: u32 = 10;
/// The DIRECT work of one frame: `a` = QPC ticks from releasing the recording threads to the return of
/// `ExecuteCommandLists` (record start to submission), `b` = [`Host2::cpu`] cycles the submitting thread used over
/// the same span (its events, its own two lists and that `ExecuteCommandLists`; waiting costs none). With the
/// frame's [`N_THREAD_CPU`] cycles that is the CPU time of the frame's DIRECT work.
pub const N_DIRECT: u32 = 14;
/// One recording thread's list: `a` = [`Host2::cpu`] cycles that thread used from just before the `N_RECORD` span
/// began to just after it ended. Noted after `N_RECORD`, before the thread reports the list done.
pub const N_THREAD_CPU: u32 = 15;
/// The parts of the `N_RECORD` list just noted: `a` = reset and setup ticks `<< 32` | draw loop ticks, `b` = close ticks.
pub const N_RECORD_PARTS: u32 = 11;
/// One frame of the frame loop, start to end: `a` = QPC ticks, `b` = frame index.
pub const N_FRAME: u32 = 12;
/// `Create*PipelineState` of every pipeline (they return ready): `a` = QPC ticks.
pub const N_PREWARM: u32 = 13;

/// Render target edge in texels.
pub const RT: u32 = 256;
/// Bytes of the render target readback (row pitch `RT * 4`).
pub const RT_BYTES: usize = (RT * RT * 4) as usize;
/// Parameter variants: frame `f` uses variant `f % VARIANTS`.
pub const VARIANTS: u32 = 8;
/// Recording threads.
pub const THREADS: u32 = 4;
/// Draws each recording thread records.
pub const DRAWS_PER_LIST: u32 = 3;
/// `Host2::flags` above this shift: draws each recording thread records per list (0: [`DRAWS_PER_LIST`]). Every draw
/// past the first [`DRAWS_PER_LIST`] repeats one of them with both root CBVs changed since the previous draw; the
/// depth test (`LESS`) rejects every repeated fragment, so the frame does not change.
pub const FLAG_DRAWS_SHIFT: u32 = 8;
/// Most draws per list (`slice7-load --draws`; spec 24 H0).
pub const MAX_DRAWS: u32 = 16384;
/// `Host2::flags`: after the frames, time [`FENCE_ROUNDS`] COPY submissions per fence wait path ([`N_FENCE`]).
pub const FLAG_FENCES: u32 = 2;
/// Submissions timed per fence wait path.
pub const FENCE_ROUNDS: u32 = 500;
/// One timed submission (spec 24 H0 item 4): `a` = QPC ticks from `ExecuteCommandLists` to the waiter's return, `b` =
/// the path ([`FENCE_SPIN`], [`FENCE_BLOCK`], [`FENCE_EVENT`]).
pub const N_FENCE: u32 = 16;
/// `N_FENCE` path: `GetCompletedValue` polled in a loop (the completion as soon as the CPU can see it).
pub const FENCE_SPIN: u64 = 0;
/// `N_FENCE` path: `SetEventOnCompletion` with a null event (the blocking path).
pub const FENCE_BLOCK: u64 = 1;
/// `N_FENCE` path: `SetEventOnCompletion` with an event, then `WaitForSingleObject` (the event path).
pub const FENCE_EVENT: u64 = 2;
/// All draws of a frame.
pub const DRAWS: u32 = THREADS * DRAWS_PER_LIST;
/// Descriptors of the guest's shader-visible heap.
pub const DESCRIPTORS: u32 = 12;
/// Words of one compute input or output region.
pub const REGION_WORDS: usize = 1024;
/// Output regions in the readback after the render target: shared, rename A, rename B, publish 1, publish 2, alias,
/// third-queue scene first reader, third-queue scene observer.
pub const OUTPUTS: usize = 8;
/// The output region of the third-queue scene's observer (its first reader's is the one before).
pub const OBSERVER: usize = 7;
/// Lists per frame that copy into a READBACK buffer: the epilogue and the third-queue scene's two readers.
pub const READBACK_LISTS: u64 = 3;
/// Serialised page copies the third-queue scene's writer runs before its write, so an unordered read arrives first.
pub const SCENE_COPIES: u32 = 64;
/// Whole readback in bytes.
pub const READBACK_BYTES: usize = RT_BYTES + OUTPUTS * REGION_WORDS * 4;
/// The word every output region holds before its dispatch.
pub const SENTINEL: u32 = 0xA5A5_A5A5;
/// Guest workgroup size of the tail kernel.
pub const GROUP: u32 = 64;
/// Clear color of the render target.
pub const CLEAR: [f32; 4] = [0.125, 0.25, 0.375, 1.0];

/// Elements of variant `v`: never a multiple of [`GROUP`], and past the last color word (`64 * 11 + 3`).
pub const fn elements(v: u32) -> u32 {
    721 + 5 * v
}

/// The constant the tail kernel adds in variant `v`.
pub const fn addend(v: u32) -> u32 {
    0x1000 + v
}

/// Input streams of the tail kernel.
#[derive(Clone, Copy)]
pub enum Stream {
    /// The COPY to COMPUTE to DIRECT resource.
    Shared,
    /// Rename input before the rewrite.
    X,
    /// Rename input after the rewrite.
    Y,
    /// Alias view, first publish.
    PublishFirst,
    /// Alias view, mid-frame publish.
    PublishSecond,
    /// The third-queue scene: written through one alias, read through two others.
    Scene,
}

/// Word `i` of input stream `s` in variant `v`.
pub const fn input(s: Stream, v: u32, i: u32) -> u32 {
    let seed = 0x7100_0000_0000_0000u64 | ((s as u64) << 32) | v as u64;
    crate::pattern(i as u64, seed) as u32
}

/// Word `i` of the tail kernel's output over `src` with `n` elements: lanes at or past `n` write 0 to group memory
/// before the barrier, so the neighbor read of the last group is defined.
pub fn tail(src: impl Fn(u32) -> u32, n: u32, k: u32, i: u32) -> u32 {
    if i >= n {
        return SENTINEL;
    }
    let l = i % GROUP;
    let j = i - l + ((l + 1) % GROUP);
    let w = if j < n { src(j) } else { 0 };
    src(i).wrapping_mul(3).wrapping_add(w).wrapping_add(k)
}

/// Vertex constants of draw `d` in variant `v`: `[ox, oy, sx, sy, z, 0, 0, 0]`. Every value is a multiple of 1/64 and
/// the depths of the twelve draws differ, so the image does not depend on submission order.
pub fn geometry(v: u32, d: u32) -> [f32; 8] {
    let ox = (22 * (d % 4) as i32 + v as i32 - 58) as f32 / 64.0;
    let oy = (29 * (d / 4) as i32 - 58) as f32 / 64.0;
    let z = (2 + (d * 5 + v) % 12) as f32 / 16.0;
    [ox, oy, 70.0 / 64.0, 77.0 / 64.0, z, 0.0, 0.0, 0.0]
}

/// First word of draw `d`'s three color words in the shared output region (a 256-byte root CBV stride).
pub const fn color_word(d: u32) -> u32 {
    64 * d
}

/// `BiscuitPlane`: the project-owned present plane (spec 19 C3), 32 bytes on x64.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Plane {
    /// The `ID3D12Resource` to show.
    pub resource: *mut c_void,
    /// Source rectangle `{left, top, right, bottom}`.
    pub src: [i32; 4],
    /// Sync interval.
    pub interval: u32,
}

const _: () = assert!(core::mem::size_of::<Plane>() == 32);

/// What `slice7-load` passes `guest2`'s entry point.
#[repr(C)]
pub struct Host2 {
    /// `size_of::<Host2>()`.
    pub size: u32,
    /// `MODE2_*`.
    pub mode: u32,
    /// Frames to run.
    pub frames: u32,
    /// `FLAG_*`.
    pub flags: u32,
    /// `Xmem::publish` of `[addr, addr + bytes)` (0 = accepted).
    pub publish: unsafe extern "system" fn(addr: u64, bytes: u64) -> u32,
    /// One observation (`N_*`).
    pub note: unsafe extern "system" fn(key: u32, a: u64, b: u64),
    /// One frame's mapped readback of [`READBACK_BYTES`] bytes; non-zero asks the guest to stop.
    pub frame: unsafe extern "system" fn(frame: u32, data: *const u8, bytes: u64) -> u32,
    /// Arms (1) or disarms (0) the host's allocation counter on the calling thread (recording and descriptor paths).
    pub probe: unsafe extern "system" fn(on: u32),
    /// CPU cycles the calling thread has used so far, user and kernel mode (`QueryThreadCycleTime`).
    pub cpu: unsafe extern "system" fn() -> u64,
}

/// The entry point of `guest2`.
pub type Guest2Entry = unsafe extern "system" fn(host: *const Host2) -> u32;
