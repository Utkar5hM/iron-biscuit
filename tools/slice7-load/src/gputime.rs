//! `--gpu-time`: GPU timestamps around the guest's rendering submissions, a harness measurement of a layers-off run
//! (spec 19 §8, reported only). The production path writes no timestamp. This shim replaces `vkQueueSubmit2` in the
//! device table the frontend receives and forwards every other command to the loader untouched.
//!
//! A call on the DIRECT host queue (guest lists, the owner's uploads and barriers, the present blit; COMPUTE or COPY
//! work too when they share that host queue) gets one prerecorded buffer first (reset its two queries, timestamp at
//! `ALL_COMMANDS`) and one last (timestamp at `ALL_COMMANDS`). A timestamp is written once every earlier command in
//! submission order completed the stage [A Vulkan 1.3 `vkCmdWriteTimestamp2`]. A sample is the span between the two:
//! the GPU time of that call's batches, from the start of the first (after its semaphore waits) to the end of the last,
//! including any cross-queue wait inside the call, in nanoseconds (`timestampPeriod`, ticks masked to the family's
//! `timestampValidBits`). It is not a frame time and not a present interval. A slot is reused once both its queries
//! are available, read without waiting; a call that finds its slot still in flight is forwarded unmeasured and counted.

use crate::host;
use ash::vk;
use biscuit_gpu::Device;
use std::ffi::{CStr, c_char, c_void};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

/// Query pairs (and buffer pairs) in the ring.
const SLOTS: usize = 64;

struct Shim {
    /// The loader's table (the shim's own objects and the final idle wait).
    device: ash::Device,
    queue: vk::Queue,
    submit: vk::PFN_vkQueueSubmit2,
    pool: vk::QueryPool,
    commands: vk::CommandPool,
    pre: Vec<vk::CommandBuffer>,
    post: Vec<vk::CommandBuffer>,
    period_ns: f64,
    mask: u64,
    state: Mutex<State>,
}

struct State {
    next: usize,
    used: [bool; SLOTS],
    samples: Vec<f64>,
    busy: u64,
    done: bool,
}

/// What the shim measured.
pub struct Summary {
    /// Per-call spans, nanoseconds.
    pub samples: Vec<f64>,
    /// Calls forwarded unmeasured (their slot was still in flight).
    pub busy: u64,
    /// Measured calls whose queries never became available.
    pub lost: u64,
}

static SHIM: OnceLock<Shim> = OnceLock::new();

fn lock(m: &Mutex<State>) -> MutexGuard<'_, State> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Installs the shim on `dev` for the DIRECT host queue `queue` of `family`. `Err` names why timestamps are unavailable.
pub fn arm(dev: &mut Device, queue: vk::Queue, family: u32) -> Result<(), String> {
    let bits = dev.binding.timestamp_bits;
    if family != dev.family || bits == 0 {
        return Err(format!("the DIRECT family {family} reports no valid timestamp bits ({bits} on family {})", dev.family));
    }
    let d = dev.device.clone();
    let gdpa = dev.instance.fp_v1_0().get_device_proc_addr;
    let handle = d.handle();
    // SAFETY: a live device of this instance and a NUL-terminated name.
    let get = move |name: *const c_char| unsafe { gdpa(handle, name) };
    let raw = get(c"vkQueueSubmit2".as_ptr()).ok_or("vkQueueSubmit2 missing")?;
    // SAFETY: the loader returned it under exactly this name.
    let submit = unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkQueueSubmit2>(raw) };
    let n = SLOTS as u32;
    // SAFETY: valid create infos on a live device; on failure everything created here is destroyed (the command pool
    // frees its buffers); the buffers are recorded once and only ever submitted by `hook`.
    let (pool, commands, cbs) = unsafe {
        let pool = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * n), None).map_err(|e| e.to_string())?;
        let commands = match d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None) {
            Ok(c) => c,
            Err(e) => {
                d.destroy_query_pool(pool, None);
                return Err(e.to_string());
            }
        };
        let recorded = (|| -> Result<Vec<vk::CommandBuffer>, vk::Result> {
            let cbs =
                d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(commands).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(2 * n))?;
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
            for i in 0..n {
                let (pre, post) = (cbs[i as usize], cbs[(n + i) as usize]);
                d.begin_command_buffer(pre, &begin)?;
                d.cmd_reset_query_pool(pre, pool, 2 * i, 2);
                d.cmd_write_timestamp2(pre, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 2 * i);
                d.end_command_buffer(pre)?;
                d.begin_command_buffer(post, &begin)?;
                d.cmd_write_timestamp2(post, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 2 * i + 1);
                d.end_command_buffer(post)?;
            }
            Ok(cbs)
        })();
        match recorded {
            Ok(cbs) => (pool, commands, cbs),
            Err(e) => {
                d.destroy_command_pool(commands, None);
                d.destroy_query_pool(pool, None);
                return Err(e.to_string());
            }
        }
    };
    let (pre, post) = cbs.split_at(SLOTS);
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let state = Mutex::new(State { next: 0, used: [false; SLOTS], samples: Vec::with_capacity(1 << 16), busy: 0, done: false });
    let shim = Shim { device: d, queue, submit, pool, commands, pre: pre.to_vec(), post: post.to_vec(), period_ns: f64::from(dev.binding.timestamp_period), mask, state };
    if let Err(s) = SHIM.set(shim) {
        // SAFETY: never submitted.
        unsafe { s.device.destroy_command_pool(s.commands, None) };
        // SAFETY: as above.
        unsafe { s.device.destroy_query_pool(s.pool, None) };
        return Err("the GPU-time shim is already armed".into());
    }
    let load = move |name: &CStr| -> *const c_void {
        if name == c"vkQueueSubmit2" { hook as vk::PFN_vkQueueSubmit2 as *const _ } else { get(name.as_ptr()).map_or(std::ptr::null(), |f| f as *const _) }
    };
    // SAFETY: the same device handle; every entry is the loader's own except the forwarding `vkQueueSubmit2`.
    dev.device = unsafe { ash::Device::load_with(load, handle) };
    Ok(())
}

impl Shim {
    /// Reads slot `i` into a sample when both queries are available (blocking when `wait`); false when not.
    fn collect(&self, st: &mut State, i: usize, wait: bool) -> bool {
        let mut data = [[0u64; 2]; 2];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY | if wait { vk::QueryResultFlags::WAIT } else { vk::QueryResultFlags::empty() };
        // SAFETY: a live pool; two queries of `[value, availability]` pairs.
        let r = unsafe { self.device.get_query_pool_results(self.pool, 2 * i as u32, &mut data, flags) };
        if !matches!(r, Ok(()) | Err(vk::Result::NOT_READY)) || data[0][1] == 0 || data[1][1] == 0 {
            return false;
        }
        st.samples.push((data[1][0].wrapping_sub(data[0][0]) & self.mask) as f64 * self.period_ns);
        st.used[i] = false;
        true
    }

    /// Forwards one DIRECT call with slot buffers around it.
    ///
    /// # Safety
    /// The `vkQueueSubmit2` contract for `n` readable `infos`.
    unsafe fn timed(&self, queue: vk::Queue, n: u32, infos: *const vk::SubmitInfo2<'_>, fence: vk::Fence) -> vk::Result {
        let mut st = lock(&self.state);
        let i = st.next;
        st.next = (i + 1) % SLOTS;
        if st.done || (st.used[i] && !self.collect(&mut st, i, false)) {
            st.busy += u64::from(!st.done);
            // SAFETY: caller contract.
            return unsafe { (self.submit)(queue, n, infos, fence) };
        }
        // SAFETY: caller contract.
        let infos = unsafe { std::slice::from_raw_parts(infos, n as usize) };
        let wrap = |cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb);
        let lists: Vec<Vec<vk::CommandBufferSubmitInfo<'_>>> = infos
            .iter()
            .enumerate()
            .map(|(k, s)| {
                // SAFETY: caller contract: each info's buffer array holds its count of entries.
                let own = (0..s.command_buffer_info_count as usize).map(|j| unsafe { *s.p_command_buffer_infos.add(j) });
                let first = (k == 0).then(|| wrap(self.pre[i]));
                let last = (k + 1 == infos.len()).then(|| wrap(self.post[i]));
                first.into_iter().chain(own).chain(last).collect()
            })
            .collect();
        let patched: Vec<vk::SubmitInfo2<'_>> =
            infos.iter().zip(&lists).map(|(s, l)| vk::SubmitInfo2 { command_buffer_info_count: l.len() as u32, p_command_buffer_infos: l.as_ptr(), ..*s }).collect();
        // SAFETY: the caller's batches with the slot's buffers first and last; `lists` and `patched` outlive the call.
        let r = unsafe { (self.submit)(queue, n, patched.as_ptr(), fence) };
        st.used[i] = r == vk::Result::SUCCESS;
        r
    }
}

unsafe extern "system" fn hook(queue: vk::Queue, n: u32, infos: *const vk::SubmitInfo2<'_>, fence: vk::Fence) -> vk::Result {
    let Some(s) = SHIM.get() else { return vk::Result::ERROR_UNKNOWN };
    if queue != s.queue || n == 0 {
        // SAFETY: the caller's own arguments.
        return unsafe { (s.submit)(queue, n, infos, fence) };
    }
    // SAFETY: the caller's own arguments.
    host::unprobed(|| unsafe { s.timed(queue, n, infos, fence) })
}

/// Ends the measurement after the guest returned (nothing submits any more): waits for the device to idle, reads every
/// outstanding slot and destroys the shim's objects. `None` when the shim was never armed.
pub fn finish() -> Option<Summary> {
    let s = SHIM.get()?;
    let mut st = lock(&s.state);
    if st.done {
        return None;
    }
    st.done = true;
    // SAFETY: the guest's threads have returned, so no other thread uses a queue of this device.
    let _ = unsafe { s.device.device_wait_idle() };
    let mut lost = 0;
    for i in 0..SLOTS {
        if st.used[i] && !s.collect(&mut st, i, true) {
            lost += 1;
        }
    }
    // SAFETY: the device is idle; nothing submits the shim's buffers any more (`done`).
    unsafe {
        s.device.destroy_command_pool(s.commands, None);
        s.device.destroy_query_pool(s.pool, None);
    }
    Some(Summary { samples: std::mem::take(&mut st.samples), busy: st.busy, lost })
}
