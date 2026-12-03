//! Independent causal trackers of the shimmed runs (spec 19 §7). They read what reaches the driver (sparse binds,
//! copies, pushed descriptors, descriptor writes, submissions, timeline queries) and the guest's own declarations,
//! never `SlotWriters` or a slot table's bookkeeping. Nothing here changes a submission or a wait.
//!
//! **Cross-alias order (F4).** Sparse binds give the memory page behind every window address. A copy that reaches a
//! page through one address after a write through another must happen after that write: through timeline waits
//! (vector clocks over the submitted waits and signals; a signal covers everything earlier in its queue's submission
//! order and a wait covers everything later [A] Vulkan 1.4, semaphore operation scopes), or, on one queue, through
//! the barrier that leads the batch. A host observation of completion does not count: it makes no write visible.
//!
//! **Descriptor identity in flight (F2, I9).** A submission that reads a heap index pins the storage behind it until
//! the runtime itself has queried a timeline value at or past its signal. A later write that lands in pinned storage
//! rewrote an identity in flight. Heap backend: storage is the host address `vkWriteResourceDescriptorsEXT` writes,
//! so the production slot table is under test. Push backend: production snapshots each descriptor into the command
//! buffer and never takes a host slot, so no byte can differ; the same guest writes, production submissions and
//! production completion queries drive a mirror `GuestSlotTable` of the heap backend's F2 code, whose slot offsets
//! are the storage. The pushed descriptors confirm that each declared read recorded the identity held at that time.

use crate::host::unprobed;
use ash::vk;
use ash::vk::Handle;
use biscuit_frame::slots::{GuestSlotTable, SpaceLayout};
use biscuit_guests::slice7::{N_DESC, N_DESC_DONE, N_READS, N_READS_DONE};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, PoisonError};

const PAGE: u64 = 0x1_0000;
/// Most distinct host queues.
const QUEUES: usize = 16;
/// Guest heap indices followed (one bit each in `N_READS`).
const INDICES: usize = 32;
type Clock = [u64; QUEUES];
/// A memory page: `(VkDeviceMemory, page index)`.
type Phys = (u64, u64);

#[derive(Clone, Copy)]
enum Command {
    Copy { buffer: u64, offset: u64, bytes: u64, write: bool },
    Pushed { buffer: u64, offset: u64 },
}

/// The last write of a memory page: queue, position in its submission order, window page it went through.
#[derive(Clone, Copy)]
struct Written {
    queue: usize,
    seq: u64,
    page: (u64, u64),
}

/// A submitted read of a descriptor's storage: complete once `semaphore` was seen at `value`.
#[derive(Clone, Copy)]
struct Pin {
    index: usize,
    storage: u64,
    semaphore: u64,
    value: u64,
    seq: u64,
}

/// The submission window of one declared read.
#[derive(Default)]
struct Reading {
    mask: u64,
    signal: Option<(u64, u64)>,
    pushed: HashSet<(u64, u64)>,
}

/// Cross-alias findings.
#[derive(Clone, Debug, Default)]
pub struct Alias {
    /// Cross-queue accesses through another address than the last write's, each checked.
    pub checked: u64,
    /// Accesses through another address with no happens-before from the last write.
    pub violations: u64,
    /// The first violation.
    pub first: Option<String>,
}

/// Descriptor identity findings.
#[derive(Clone, Debug, Default)]
pub struct Descriptors {
    /// Index reads pinned to a submission.
    pub reads: u64,
    /// Writes to an index while a submission that read it was in flight, giving it another identity.
    pub mutations: u64,
    /// Writes that landed in storage a submission in flight reads.
    pub violations: u64,
    /// Push backend: declared reads whose identity the submission's recorded pushes hold, and those they do not.
    pub confirmed: u64,
    pub unconfirmed: u64,
    /// Writes or reads the tracker could not attribute.
    pub unattributed: u64,
    /// The first violation.
    pub first: Option<String>,
}

#[derive(Default)]
struct Trace {
    base: u64,
    commands: HashMap<u64, Vec<Command>>,
    sparse: HashSet<u64>,
    pages: HashMap<(u64, u64), Phys>,
    refs: HashMap<Phys, u32>,
    writes: HashMap<Phys, Written>,
    queues: Vec<(u64, u64, Clock)>,
    signals: HashMap<u64, Vec<(u64, Clock)>>,
    seen: HashMap<u64, u64>,
    mirror: Option<GuestSlotTable>,
    identity: [u64; INDICES],
    storage: [Option<u64>; INDICES],
    /// The descriptor write in progress: index, new identity, storage.
    writing: Option<(usize, u64, Option<u64>)>,
    reading: Option<Reading>,
    pins: Vec<Pin>,
    sequence: u64,
    overflow: bool,
    alias: Alias,
    desc: Descriptors,
}

static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

fn with(f: impl FnOnce(&mut Trace)) {
    unprobed(|| {
        if let Some(t) = TRACE.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
            f(t);
        }
    });
}

/// Starts tracing the guest window at `base`. `mirror_len` is the shader-visible heap length of a push-backend run.
pub fn begin(base: u64, mirror_len: Option<u32>) -> Result<(), String> {
    // The layout production gives a push-backend heap: one rename in flight per index, and 64 spare.
    let mirror = mirror_len
        .map(|len| {
            let bytes = (u64::from(len) * 2 + 64) * 64;
            GuestSlotTable::new(len, SpaceLayout { reserved: 0, size: 64, align: 64, heap_bytes: bytes }).map_err(|e| format!("mirror slot table: {e:?}"))
        })
        .transpose()?;
    *TRACE.lock().unwrap_or_else(PoisonError::into_inner) = Some(Trace { base, mirror, ..Trace::default() });
    Ok(())
}

/// Ends tracing: the findings, and whether a bound of the tracker was exceeded (its counts are then unknown).
pub fn finish() -> Option<(Alias, Descriptors, bool)> {
    TRACE.lock().unwrap_or_else(PoisonError::into_inner).take().map(|t| (t.alias, t.desc, t.overflow))
}

pub fn begin_commands(cb: vk::CommandBuffer) {
    with(|t| {
        if let Some(c) = t.commands.get_mut(&cb.as_raw()) {
            c.clear();
        }
    });
}

pub fn copy(cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, regions: &[vk::BufferCopy]) {
    with(|t| {
        let list = t.commands.entry(cb.as_raw()).or_default();
        for r in regions {
            list.push(Command::Copy { buffer: src.as_raw(), offset: r.src_offset, bytes: r.size, write: false });
            list.push(Command::Copy { buffer: dst.as_raw(), offset: r.dst_offset, bytes: r.size, write: true });
        }
    });
}

pub fn pushed(cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64) {
    with(|t| t.commands.entry(cb.as_raw()).or_default().push(Command::Pushed { buffer: buffer.as_raw(), offset }));
}

/// The runtime queried `semaphore` and got `value`.
pub fn observed(semaphore: vk::Semaphore, value: u64) {
    with(|t| {
        let v = t.seen.entry(semaphore.as_raw()).or_default();
        *v = (*v).max(value);
    });
}

/// `vkWriteResourceDescriptorsEXT` wrote a descriptor at host address `at`.
pub fn descriptor_written(at: u64) {
    with(|t| {
        if let Some(w) = &mut t.writing {
            w.2 = Some(at);
        }
    });
}

fn join(into: &mut Clock, from: &Clock) {
    for (a, b) in into.iter_mut().zip(from) {
        *a = (*a).max(*b);
    }
}

/// One accepted `vkQueueBindSparse` batch: its buffer pages and its timeline edges.
///
/// # Safety
/// `info` and everything it points to is readable (the Vulkan contract of the call).
pub unsafe fn bound(info: &vk::BindSparseInfo<'_>) {
    with(|t| {
        for i in 0..info.buffer_bind_count as usize {
            // SAFETY: caller contract.
            let b = unsafe { &*info.p_buffer_binds.add(i) };
            t.sparse.insert(b.buffer.as_raw());
            for k in 0..b.bind_count as usize {
                // SAFETY: caller contract.
                let m = unsafe { *b.p_binds.add(k) };
                for p in 0..m.size / PAGE {
                    let page = (b.buffer.as_raw(), m.resource_offset / PAGE + p);
                    let new = (m.memory != vk::DeviceMemory::null()).then(|| (m.memory.as_raw(), m.memory_offset / PAGE + p));
                    t.rebind(page, new);
                }
            }
        }
        let mut next = info.p_next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: caller contract: a valid `pNext` chain.
        while let Some(s) = unsafe { next.as_ref() } {
            if s.s_type == vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
                // SAFETY: the structure type names this layout.
                let v = unsafe { &*next.cast::<vk::TimelineSemaphoreSubmitInfo<'_>>() };
                let mut clock = Clock::default();
                for i in 0..info.wait_semaphore_count.min(v.wait_semaphore_value_count) as usize {
                    // SAFETY: caller contract: `i` is within both arrays.
                    let (s, value) = unsafe { (*info.p_wait_semaphores.add(i), *v.p_wait_semaphore_values.add(i)) };
                    t.wait(&mut clock, s.as_raw(), value);
                }
                for i in 0..info.signal_semaphore_count.min(v.signal_semaphore_value_count) as usize {
                    // SAFETY: as above.
                    let (s, value) = unsafe { (*info.p_signal_semaphores.add(i), *v.p_signal_semaphore_values.add(i)) };
                    t.signal(s.as_raw(), value, clock);
                }
            }
            next = s.p_next;
        }
    });
}

/// One `VkSubmitInfo2` as the runtime built it. `leading` says its first command buffer carries a barrier.
///
/// # Safety
/// `info`'s arrays are readable (the Vulkan contract of the call).
pub unsafe fn submitted(queue: vk::Queue, info: &vk::SubmitInfo2<'_>, leading: bool) {
    with(|t| {
        let raw = queue.as_raw();
        let q = match t.queues.iter().position(|e| e.0 == raw) {
            Some(q) => q,
            None if t.queues.len() < QUEUES => {
                t.queues.push((raw, 0, Clock::default()));
                t.queues.len() - 1
            }
            None => {
                t.overflow = true;
                return;
            }
        };
        let mut clock = t.queues[q].2;
        for i in 0..info.wait_semaphore_info_count as usize {
            // SAFETY: caller contract.
            let w = unsafe { &*info.p_wait_semaphore_infos.add(i) };
            t.wait(&mut clock, w.semaphore.as_raw(), w.value);
        }
        t.queues[q].1 += 1;
        t.queues[q].2 = clock;
        let seq = t.queues[q].1;
        let mut pushed = HashSet::new();
        for i in 0..info.command_buffer_info_count as usize {
            // SAFETY: caller contract.
            let cb = unsafe { (*info.p_command_buffer_infos.add(i)).command_buffer }.as_raw();
            let commands = t.commands.get(&cb).cloned().unwrap_or_default();
            for c in commands {
                match c {
                    Command::Pushed { buffer, offset } => {
                        pushed.insert((buffer, offset));
                    }
                    Command::Copy { buffer, offset, bytes, write } if t.sparse.contains(&buffer) && bytes > 0 => {
                        for page in offset / PAGE..=(offset + bytes - 1) / PAGE {
                            t.access((buffer, page), write, q, seq, &clock, leading);
                        }
                    }
                    Command::Copy { .. } => {}
                }
            }
        }
        let mut after = clock;
        after[q] = after[q].max(seq);
        let mut first = None;
        for i in 0..info.signal_semaphore_info_count as usize {
            // SAFETY: caller contract.
            let s = unsafe { &*info.p_signal_semaphore_infos.add(i) };
            t.signal(s.semaphore.as_raw(), s.value, after);
            if s.value > 0 && first.is_none() {
                first = Some((s.semaphore.as_raw(), s.value));
            }
        }
        if let Some(r) = &mut t.reading {
            (r.signal, r.pushed) = (first, pushed);
        }
    });
}

/// A guest declaration (`N_DESC`, `N_DESC_DONE`, `N_READS`, `N_READS_DONE`).
pub fn note(key: u32, a: u64, b: u64) {
    with(|t| match key {
        N_DESC => t.write_begins(a as usize, b),
        N_DESC_DONE => t.write_done(),
        N_READS => t.reading = Some(Reading { mask: a, ..Reading::default() }),
        N_READS_DONE => t.read_submitted(),
        _ => {}
    });
}

impl Trace {
    fn rebind(&mut self, page: (u64, u64), new: Option<Phys>) {
        if let Some(old) = self.pages.remove(&page)
            && let Some(n) = self.refs.get_mut(&old)
        {
            *n -= 1;
            // No address reaches the memory page any more: its next user starts a new life.
            if *n == 0 {
                self.refs.remove(&old);
                self.writes.remove(&old);
            }
        }
        if let Some(p) = new {
            self.pages.insert(page, p);
            *self.refs.entry(p).or_default() += 1;
        }
    }

    /// Adds what a wait for `value` of `semaphore` is ordered after: the first signal reaching it.
    fn wait(&self, clock: &mut Clock, semaphore: u64, value: u64) {
        if value == 0 {
            return; // a binary semaphore
        }
        if let Some(list) = self.signals.get(&semaphore)
            && let Some(s) = list.get(list.partition_point(|e| e.0 < value))
        {
            join(clock, &s.1);
        }
    }

    fn signal(&mut self, semaphore: u64, value: u64, clock: Clock) {
        if value > 0 {
            self.signals.entry(semaphore).or_default().push((value, clock));
        }
    }

    fn access(&mut self, page: (u64, u64), write: bool, queue: usize, seq: u64, clock: &Clock, leading: bool) {
        let Some(&phys) = self.pages.get(&page) else { return };
        if let Some(w) = self.writes.get(&phys).copied()
            && w.page != page
            && (w.queue, w.seq) != (queue, seq)
        {
            self.alias.checked += u64::from(w.queue != queue);
            if clock[w.queue] < w.seq && !(w.queue == queue && leading) {
                self.alias.violations += 1;
                let base = self.base;
                self.alias.first.get_or_insert_with(|| {
                    let at = |p: u64| base + p * PAGE;
                    format!(
                        "host queue {queue} submission {seq} {} {:#x} with no wait for host queue {} submission {}, which wrote the same memory through {:#x}",
                        if write { "writes" } else { "reads" },
                        at(page.1),
                        w.queue,
                        w.seq,
                        at(w.page.1)
                    )
                });
            }
        }
        if write {
            self.writes.insert(phys, Written { queue, seq, page });
        }
    }

    fn complete(&self, p: &Pin) -> bool {
        self.seen.get(&p.semaphore).is_some_and(|&v| v >= p.value)
    }

    /// Drops the pins the runtime has seen complete; returns the last sequence with every earlier read complete.
    fn retire(&mut self) -> u64 {
        let mut pins = std::mem::take(&mut self.pins);
        pins.retain(|p| !self.complete(p));
        self.pins = pins;
        self.pins.iter().map(|p| p.seq - 1).min().unwrap_or(self.sequence)
    }

    fn write_begins(&mut self, index: usize, identity: u64) {
        if index >= INDICES {
            self.overflow = true;
            return;
        }
        let done = self.retire();
        let storage = self.mirror.as_ref().and_then(|m| {
            m.retire_completed(done);
            m.write(index as u32).ok().map(|w| w.offset)
        });
        self.writing = Some((index, identity, storage));
    }

    fn write_done(&mut self) {
        let Some((index, identity, storage)) = self.writing.take() else { return };
        let Some(storage) = storage else {
            self.desc.unattributed += 1;
            return;
        };
        let old = self.identity[index];
        self.desc.mutations += u64::from(old != identity && self.pins.iter().any(|p| p.index == index));
        if let Some(p) = self.pins.iter().find(|p| p.storage == storage) {
            self.desc.violations += 1;
            let (at, value) = (p.index, p.value);
            self.desc.first.get_or_insert_with(|| {
                format!("index {index} rewritten from {old:#x} to {identity:#x} in storage {storage:#x}, which the unfinished submission signalling {value} reads through index {at}")
            });
        }
        (self.identity[index], self.storage[index]) = (identity, Some(storage));
    }

    fn read_submitted(&mut self) {
        let Some(r) = self.reading.take() else { return };
        let Some((semaphore, value)) = r.signal else {
            self.desc.unattributed += 1;
            return;
        };
        self.sequence += 1;
        let seq = self.sequence;
        for index in (0..INDICES).filter(|i| r.mask >> i & 1 != 0) {
            let Some(storage) = self.storage[index] else {
                self.desc.unattributed += 1;
                continue;
            };
            if let Some(m) = &self.mirror {
                // The stamp the heap backend's owner makes for a recorded handle.
                if m.resolve(index as u32).is_none_or(|(h, _)| m.used_at(h, seq).is_err()) {
                    self.desc.unattributed += 1;
                }
                let offset = self.identity[index].wrapping_sub(self.base);
                let held = r.pushed.iter().any(|&(b, o)| o == offset && self.sparse.contains(&b));
                self.desc.confirmed += u64::from(held);
                self.desc.unconfirmed += u64::from(!held);
            }
            self.desc.reads += 1;
            self.pins.push(Pin { index, storage, semaphore, value, seq });
        }
    }
}
