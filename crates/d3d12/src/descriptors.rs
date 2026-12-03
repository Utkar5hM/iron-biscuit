//! Descriptor heaps and views (spec 19 G2, F2).
//!
//! A guest heap is an array of 128-byte records; a CPU or GPU descriptor handle is the address of its record, whose
//! first word points back at the heap, so a handle resolves with two loads and no lock. The record holds the view
//! (the CPU copy the guest wrote). A shader-visible heap also owns a [`GuestSlotTable`]: on the descriptor-heap
//! backend every write of index `i` takes a host slot (in place, or renamed while the GPU still reads the old one)
//! and writes the host descriptor there; the push backend reads the records when it records a draw.
//!
//! Increment: 128 bytes for every heap type (`GetDescriptorHandleIncrementSize`). Records and slot tables are sized at
//! creation; writes never allocate.

use crate::com::{Com, E_INVALIDARG, E_OUTOFMEMORY, Hresult, IID_DESCRIPTOR_HEAP, IID_PAGEABLE, Interface, S_OK, child_iids};
use crate::resource::{Res, ResKind};
use crate::rt::{Descriptors, Runtime, Stats, lock};
use ash::vk;
use ash::vk::Handle;
use biscuit_frame::slots::{GuestSlotTable, SlotError, SpaceLayout};
use biscuit_gpu::ext::DeviceAddressRange;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{Arc, OnceLock};

/// Bytes between descriptor handles of every heap type.
pub const INCREMENT: u32 = 128;
/// `D3D12_DESCRIPTOR_HEAP_TYPE` values **[A]**.
pub const TYPE_CBV_SRV_UAV: u32 = 0;
/// Sampler heap.
pub const TYPE_SAMPLER: u32 = 1;
/// Render target heap.
pub const TYPE_RTV: u32 = 2;
/// Depth-stencil heap.
pub const TYPE_DSV: u32 = 3;
const SHADER_VISIBLE: u32 = 1;
/// Largest guest heap.
pub const MAX_DESCRIPTORS: u32 = 1 << 20;

/// One guest descriptor.
///
/// Publication is a sequence lock without waiting: `seq` is even when the words are stable and odd while one writer
/// publishes. A writer claims the record with one compare-exchange (a lost exchange is a race: nothing changed), then
/// stores the words and releases `seq + 2`. A reader snapshots the words (and anything it resolves alongside, such as
/// the host slot) between two loads of `seq` and accepts the snapshot only when both are the same even value, so a
/// tag is never paired with another write's pointer. No lock, no allocation; a reader retries a bounded number of
/// times and then refuses.
#[repr(C, align(128))]
pub struct Record {
    heap: AtomicU64,
    seq: AtomicU64,
    w: [AtomicU64; 7],
    /// Push backend: the interned `VkSampler` of a sampler view.
    sampler: AtomicU64,
}

/// Consistent-read attempts before a reader refuses (a writer of the same index is mid-publish).
const READ_TRIES: u32 = 64;

/// A view as the record holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Desc {
    /// Never written.
    Null,
    /// A buffer range (CBV, buffer SRV or UAV): read and written through a storage-buffer descriptor.
    Buffer {
        /// Guest address.
        va: u64,
        /// Bytes.
        size: u64,
        /// A UAV (written by shaders).
        uav: bool,
    },
    /// A texture SRV.
    Srv(*const Res),
    /// A texture UAV.
    Uav(*const Res),
    /// A render target view (mip 0).
    Rtv(*const Res),
    /// A depth-stencil view (mip 0).
    Dsv(*const Res),
    /// A sampler: the 13 dwords of `D3D12_SAMPLER_DESC`.
    Sampler([u32; 13]),
}

/// One consistent snapshot of a record.
#[derive(Clone, Copy, Debug)]
pub struct Snapshot<T> {
    /// The view.
    pub desc: Desc,
    /// Push backend: the `VkSampler` of a sampler view (null otherwise).
    pub sampler: vk::Sampler,
    /// What the reader resolved inside the same window.
    pub also: T,
}

fn encode(d: Desc) -> [u64; 7] {
    let mut w = [0u64; 7];
    match d {
        Desc::Null => {}
        Desc::Buffer { va, size, uav } => w = [1 | u64::from(uav) << 8, va, size, 0, 0, 0, 0],
        Desc::Srv(r) => w[..2].copy_from_slice(&[2, r as u64]),
        Desc::Uav(r) => w[..2].copy_from_slice(&[3, r as u64]),
        Desc::Rtv(r) => w[..2].copy_from_slice(&[4, r as u64]),
        Desc::Dsv(r) => w[..2].copy_from_slice(&[5, r as u64]),
        Desc::Sampler(s) => {
            w[0] = 6 | u64::from(s[0]) << 32;
            for (i, pair) in s[1..].chunks_exact(2).enumerate() {
                w[1 + i] = u64::from(pair[0]) | u64::from(pair[1]) << 32;
            }
        }
    }
    w
}

fn decode(w: [u64; 7]) -> Desc {
    let ptr = w[1] as *const Res;
    match w[0] & 0xFF {
        1 => Desc::Buffer { va: w[1], size: w[2], uav: w[0] >> 8 & 1 != 0 },
        2 => Desc::Srv(ptr),
        3 => Desc::Uav(ptr),
        4 => Desc::Rtv(ptr),
        5 => Desc::Dsv(ptr),
        6 => {
            let mut s = [0u32; 13];
            s[0] = (w[0] >> 32) as u32;
            for i in 0..6 {
                (s[1 + 2 * i], s[2 + 2 * i]) = (w[1 + i] as u32, (w[1 + i] >> 32) as u32);
            }
            Desc::Sampler(s)
        }
        _ => Desc::Null,
    }
}

impl Record {
    fn new() -> Self {
        Self { heap: AtomicU64::new(0), seq: AtomicU64::new(0), w: Default::default(), sampler: AtomicU64::new(0) }
    }

    /// Claims the record for one publish: the even sequence it held, or `None` when another writer holds it.
    fn begin(&self) -> Option<u64> {
        let s = self.seq.load(Ordering::Relaxed);
        if s & 1 != 0 || self.seq.compare_exchange(s, s + 1, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return None;
        }
        // Orders the odd sequence before every store of this publish (and of the slot table) for the readers.
        fence(Ordering::Release);
        Some(s)
    }

    /// Ends a claim without changing anything (the words still hold sequence `s`'s view).
    fn abort(&self, s: u64) {
        self.seq.store(s, Ordering::Release);
    }

    /// Publishes `d` (and its push-backend sampler) under the claim `s`.
    fn publish(&self, s: u64, d: Desc, sampler: u64) {
        let words = encode(d);
        // A render target or depth view appears, changes or goes: lists stop trusting what they resolved before.
        let target = |w: u64| matches!(w & 0xFF, 4 | 5);
        let changed = target(self.w[0].load(Ordering::Relaxed)) || target(words[0]);
        for (a, v) in self.w.iter().zip(words) {
            a.store(v, Ordering::Relaxed);
        }
        self.sampler.store(sampler, Ordering::Relaxed);
        self.seq.store(s + 2, Ordering::Release);
        if changed {
            crate::list::target_views_changed();
        }
    }

    /// A consistent snapshot, with `also` evaluated inside the same read window; `None` while a writer of this index
    /// keeps publishing (the caller refuses).
    pub fn read<T>(&self, mut also: impl FnMut() -> T) -> Option<Snapshot<T>> {
        for _ in 0..READ_TRIES {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 == 0 {
                let w: [u64; 7] = std::array::from_fn(|i| self.w[i].load(Ordering::Relaxed));
                let sampler = self.sampler.load(Ordering::Relaxed);
                let t = also();
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Relaxed) == s1 {
                    return Some(Snapshot { desc: decode(w), sampler: vk::Sampler::from_raw(sampler), also: t });
                }
            }
            std::hint::spin_loop();
        }
        None
    }

    /// The view held now (a consistent snapshot; `None` while a writer of this index publishes).
    pub fn load(&self) -> Option<Desc> {
        self.read(|| ()).map(|s| s.desc)
    }

    /// The resource of the render target (`false`) or depth (`true`) view held now, `None` for any other view: the
    /// same snapshot rule as [`Record::read`] over the two words such a view fills ([`encode`]), which lie on the
    /// record's first cache line.
    fn target(&self) -> Option<(bool, *const Res)> {
        for _ in 0..READ_TRIES {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 == 0 {
                let (kind, res) = (self.w[0].load(Ordering::Relaxed) & 0xFF, self.w[1].load(Ordering::Relaxed));
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Relaxed) == s1 {
                    return matches!(kind, 4 | 5).then_some((kind == 5, res as *const Res));
                }
            }
            std::hint::spin_loop();
        }
        None
    }
}

/// A guest descriptor heap.
pub struct Heap {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// `D3D12_DESCRIPTOR_HEAP_TYPE`.
    pub ty: u32,
    /// Descriptor count.
    pub len: u32,
    records: Box<[Record]>,
    /// Shader-visible heaps: the guest-index to host-slot table.
    pub slots: Option<Arc<GuestSlotTable>>,
    /// Heap backend: this heap's partition of the device heap `(start, bytes)`, and the host slot stride.
    part: Option<(u64, u64)>,
    /// Bytes between host slots (heap backend), for `HEAP_WITH_PUSH_INDEX` indices.
    pub stride: u64,
    desc: [u32; 4],
}

impl Heap {
    /// The record of a CPU or GPU handle, and its index.
    ///
    /// # Safety
    /// `handle` is 0 or a handle this frontend handed out from a heap that is still alive.
    pub unsafe fn at<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
        if handle == 0 || handle % u64::from(INCREMENT) != 0 {
            return None;
        }
        // SAFETY: caller contract: a live record.
        let rec = unsafe { &*(handle as *const Record) };
        let heap = rec.heap.load(Ordering::Relaxed) as *const Heap;
        // SAFETY: a record's back pointer is set at creation to its live heap.
        let heap = unsafe { heap.as_ref()? };
        let index = (handle - heap.records.as_ptr() as u64) / u64::from(INCREMENT);
        (index < u64::from(heap.len)).then_some((heap, index as u32))
    }

    /// The resource of the render target (`false`) or depth (`true`) view at CPU handle `handle`, read as
    /// `OMSetRenderTargets` and the clears read it: at the call. One cache line: the record names its heap (set at
    /// creation, never cleared), which is all [`Heap::at`] could add for a handle inside that heap.
    ///
    /// # Safety
    /// `handle` is 0 or a handle this frontend handed out from a heap that is still alive.
    pub unsafe fn target(handle: u64) -> Option<(bool, *const Res)> {
        if handle == 0 || handle % u64::from(INCREMENT) != 0 {
            return None;
        }
        // SAFETY: caller contract: a live record.
        let rec = unsafe { &*(handle as *const Record) };
        (rec.heap.load(Ordering::Relaxed) != 0).then(|| rec.target()).flatten()
    }

    /// Record `index`.
    pub fn record(&self, index: u32) -> Option<&Record> {
        self.records.get(index as usize)
    }

    /// Handle of record 0.
    pub fn start(&self) -> u64 {
        self.records.as_ptr() as u64
    }

    /// Writes view `d` at `index`. Everything is validated first; then the record is claimed (a concurrent writer
    /// of the same index is a race: nothing changes), the host slot is taken and written (heap backend,
    /// shader-visible; a `Null` view clears the index instead), and the view is published. A failure after the claim
    /// leaves the record and slot unchanged, or (host write failed after the slot was taken) clears the index and
    /// publishes `Null` so no reader pairs the view with that slot.
    pub fn write(&self, index: u32, d: Desc) -> Result<(), Hresult> {
        let rec = self.records.get(index as usize).ok_or(E_INVALIDARG)?;
        let host_heap = match (&self.slots, &self.rt.desc) {
            (Some(slots), Descriptors::Heap(heaps)) => Some((slots, heaps)),
            _ => None,
        };
        // 1. Validate: heap type, placement, resource kind, sampler state.
        let want = match d {
            Desc::Null => self.ty,
            Desc::Buffer { .. } | Desc::Srv(_) | Desc::Uav(_) => TYPE_CBV_SRV_UAV,
            Desc::Sampler(_) => TYPE_SAMPLER,
            Desc::Rtv(_) => TYPE_RTV,
            Desc::Dsv(_) => TYPE_DSV,
        };
        if want != self.ty {
            return Err(E_INVALIDARG);
        }
        let mut sampler = 0;
        let host = match d {
            Desc::Buffer { va, size, .. } => {
                let h = self.rt.host(va, size).filter(|_| size > 0).ok_or(E_INVALIDARG)?;
                HostWrite::Buffer(DeviceAddressRange { address: h.bda, size })
            }
            Desc::Srv(r) | Desc::Uav(r) => {
                // SAFETY: view creation passes a live resource of this frontend.
                let Some(ResKind::Texture(t)) = (unsafe { r.as_ref() }).map(|r| &r.kind) else { return Err(E_INVALIDARG) };
                let ty = if matches!(d, Desc::Srv(_)) { vk::DescriptorType::SAMPLED_IMAGE } else { vk::DescriptorType::STORAGE_IMAGE };
                HostWrite::Image(ty, &t.image)
            }
            Desc::Sampler(s) => {
                let info = sampler_info(&s).ok_or(E_INVALIDARG)?;
                if let Descriptors::Push(_) = self.rt.desc {
                    sampler = self.rt.samplers.intern(&self.rt.dev.device, &s).ok_or(E_INVALIDARG)?.as_raw();
                }
                HostWrite::Sampler(info)
            }
            Desc::Null | Desc::Rtv(_) | Desc::Dsv(_) => HostWrite::None,
        };
        // 2. Claim the record.
        let s = rec.begin().ok_or(E_INVALIDARG)?;
        // 3. Heap backend: a `Null` view clears the index (its generation moves on and the old slot retires behind
        // its readers), so a closed list recorded against the old view is refused at execute as stale. Any other view
        // takes and fills a host slot.
        if let (Some((slots, _)), true) = (host_heap, d == Desc::Null) {
            if let Err(e) = slots.clear(index) {
                rec.abort(s);
                return Err(slot_error(e));
            }
        } else if let (Some((slots, heaps)), false) = (host_heap, matches!(host, HostWrite::None)) {
            let w = match slots.write(index) {
                Ok(w) => w,
                Err(e) => {
                    rec.abort(s);
                    return Err(slot_error(e));
                }
            };
            // SAFETY: the slot was just taken for this index: no submission reads it (renamed otherwise), and the
            // record claim keeps every other writer of this index off it.
            let done = unsafe {
                match &host {
                    HostWrite::Buffer(range) => heaps.write_buffer(w.offset, vk::DescriptorType::STORAGE_BUFFER, *range),
                    HostWrite::Image(ty, image) => heaps.write_image(w.offset, *ty, &image.view_info(), vk::ImageLayout::GENERAL),
                    HostWrite::Sampler(info) => heaps.write_sampler(w.offset, info),
                    HostWrite::None => Ok(()),
                }
            };
            if done.is_err() {
                // The write already moved the generation on; clearing also retires the slot it took.
                let _ = slots.clear(index);
                rec.publish(s, Desc::Null, 0);
                return Err(E_INVALIDARG);
            }
        }
        // 4. Publish.
        rec.publish(s, d, sampler);
        Ok(())
    }
}

/// The host descriptor a validated view writes (heap backend).
enum HostWrite<'a> {
    None,
    Buffer(DeviceAddressRange),
    Image(vk::DescriptorType, &'a biscuit_gpu::ResidentImage),
    Sampler(vk::SamplerCreateInfo<'static>),
}

/// Push backend: distinct sampler descriptions the cache holds. Below the 4000 `maxSamplerAllocationCount` every
/// Vulkan device reports at least **[A]**, leaving room for the runtime's own samplers.
pub const SAMPLER_CACHE: usize = 2048;

/// Entry states. An entry only moves forward from `EMPTY` and its key never changes once `BUSY`, so a reader that
/// saw `BUSY`, `IDLE` or `READY` with `Acquire` can compare the key words with plain loads.
const EMPTY: u64 = 0;
/// One thread is storing the key.
const CLAIMED: u64 = 1;
/// Key stable; one thread is creating the sampler.
const BUSY: u64 = 2;
/// Key stable; creation failed (the next writer of the same description retries).
const IDLE: u64 = 3;
/// Key and sampler stable.
const READY: u64 = 4;

struct SamplerEntry {
    state: AtomicU64,
    key: [AtomicU64; 7],
    sampler: AtomicU64,
}

/// Push backend: the `VkSampler` of each distinct `D3D12_SAMPLER_DESC`, created once and reused until uninstall.
///
/// A fixed open-addressed table sized at install: no lock and no heap allocation on any call. A hit is a few atomic
/// loads. A miss claims an empty entry with one compare-exchange and calls `vkCreateSampler` on the writing thread
/// (the only driver allocation, once per description). An entry another thread is keying or creating is contention
/// and a full table is capacity: both refuse the write (`None`, counted by the caller), never wait.
pub struct SamplerCache {
    entries: Box<[SamplerEntry]>,
}

impl SamplerCache {
    /// A table of `cap` entries (0 on the heap backend: every lookup refuses).
    pub fn new(cap: usize) -> Self {
        let entries = (0..cap)
            .map(|_| SamplerEntry { state: AtomicU64::new(EMPTY), key: Default::default(), sampler: AtomicU64::new(0) })
            .collect();
        Self { entries }
    }

    /// The sampler of `s`, creating it on first sight; `None` for an invalid description, a failed creation,
    /// contention on its entry or a full table.
    pub fn intern(&self, dev: &ash::Device, s: &[u32; 13]) -> Option<vk::Sampler> {
        let n = self.entries.len();
        let key = encode(Desc::Sampler(*s));
        let h = key.iter().fold(0u64, |h, &w| (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29));
        let start = (h % n.max(1) as u64) as usize;
        for k in 0..n {
            let e = &self.entries[(start + k) % n];
            let mut st = e.state.load(Ordering::Acquire);
            if st == EMPTY {
                match e.state.compare_exchange(EMPTY, CLAIMED, Ordering::Relaxed, Ordering::Acquire) {
                    Ok(_) => {
                        for (a, v) in e.key.iter().zip(key) {
                            a.store(v, Ordering::Relaxed);
                        }
                        e.state.store(BUSY, Ordering::Release);
                        return e.create(dev, s);
                    }
                    Err(now) => st = now,
                }
            }
            if st == CLAIMED {
                return None;
            }
            if e.key.iter().zip(key).any(|(a, v)| a.load(Ordering::Relaxed) != v) {
                continue;
            }
            return match st {
                READY => Some(vk::Sampler::from_raw(e.sampler.load(Ordering::Relaxed))),
                IDLE if e.state.compare_exchange(IDLE, BUSY, Ordering::Acquire, Ordering::Relaxed).is_ok() => e.create(dev, s),
                _ => None,
            };
        }
        None
    }

    /// Destroys every sampler created.
    ///
    /// # Safety
    /// The device is idle and no list records with these samplers again.
    pub unsafe fn destroy(&self, dev: &ash::Device) {
        for e in self.entries.iter().filter(|e| e.state.load(Ordering::Acquire) == READY) {
            // SAFETY: caller contract; each handle was created once by `intern` and is destroyed once here.
            unsafe { dev.destroy_sampler(vk::Sampler::from_raw(e.sampler.load(Ordering::Relaxed)), None) };
        }
    }
}

impl SamplerEntry {
    /// Creates the sampler of a `BUSY` entry this thread holds and publishes it (`READY`), or releases the entry for
    /// a retry (`IDLE`).
    fn create(&self, dev: &ash::Device, s: &[u32; 13]) -> Option<vk::Sampler> {
        // SAFETY: valid create info; destroyed by `SamplerCache::destroy` at uninstall.
        let made = sampler_info(s).and_then(|info| unsafe { dev.create_sampler(&info, None) }.ok());
        match made {
            Some(v) => {
                self.sampler.store(v.as_raw(), Ordering::Relaxed);
                self.state.store(READY, Ordering::Release);
            }
            None => self.state.store(IDLE, Ordering::Release),
        }
        made
    }
}

fn slot_error(e: SlotError) -> Hresult {
    match e {
        SlotError::Exhausted(_) => E_OUTOFMEMORY,
        _ => E_INVALIDARG,
    }
}

/// `VkSamplerCreateInfo` of a `D3D12_SAMPLER_DESC` (Slice 7: point and linear filters, the four plain address
/// modes, the three opaque or transparent border colors; anisotropy refused).
pub fn sampler_info(s: &[u32; 13]) -> Option<vk::SamplerCreateInfo<'static>> {
    let filter = s[0];
    if filter & 0x40 != 0 || filter & !0xD5 != 0 {
        return None;
    }
    let lin = |bit: u32| if filter & bit != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let mode = |m: u32| {
        Some(match m {
            1 => vk::SamplerAddressMode::REPEAT,
            2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            _ => return None,
        })
    };
    let f = |i: usize| f32::from_bits(s[i]);
    let border = match [f(7), f(8), f(9), f(10)] {
        [0.0, 0.0, 0.0, 0.0] => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        [0.0, 0.0, 0.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        [1.0, 1.0, 1.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => return None,
    };
    let compare = filter & 0x80 != 0;
    let op = vk::CompareOp::from_raw(s[6].checked_sub(1).filter(|&c| c < 8)? as i32);
    Some(
        vk::SamplerCreateInfo::default()
            .mag_filter(lin(0x04))
            .min_filter(lin(0x10))
            .mipmap_mode(if filter & 1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .address_mode_u(mode(s[1])?)
            .address_mode_v(mode(s[2])?)
            .address_mode_w(mode(s[3])?)
            .mip_lod_bias(f(4))
            .compare_enable(compare)
            .compare_op(op)
            .min_lod(f(11))
            .max_lod(f(12))
            .border_color(border),
    )
}

impl Interface for Heap {
    const NAME: &'static str = "ID3D12DescriptorHeap";
    const TRAP: usize = 6;
    const IIDS: &'static [crate::com::Guid] = child_iids!(IID_PAGEABLE, IID_DESCRIPTOR_HEAP);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        crate::com::build::<Self, 6>(&V, 11, &[(8, get_desc as *const () as usize), (9, cpu_start as *const () as usize), (10, gpu_start as *const () as usize)])
    }
    fn last_release(obj: Box<Com<Self>>) {
        let rt = obj.body.rt.clone();
        crate::queue::bury(&rt, crate::queue::Grave::Heap(obj));
    }
}

impl Heap {
    /// Returns this heap's host partition (called by the owner once the GPU is done with it).
    pub fn free_partition(&self) {
        if let Some((start, bytes)) = self.part {
            let i = usize::from(self.ty == TYPE_SAMPLER);
            lock(&self.rt.partitions)[i].push((start, bytes));
        }
    }
}

/// `GetDesc` (hidden result pointer, x64 rule): `D3D12_DESCRIPTOR_HEAP_DESC` (four `u32`).
unsafe extern "system" fn get_desc(this: *mut c_void, out: *mut [u32; 4]) -> *mut [u32; 4] {
    // SAFETY: COM contract; `out` is writable.
    if let (Some(h), false) = (unsafe { Com::<Heap>::from(this) }, out.is_null()) {
        // SAFETY: as above.
        unsafe { *out = h.body.desc };
    }
    out
}

unsafe extern "system" fn cpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
    // SAFETY: COM contract; `out` is writable.
    if let (Some(h), false) = (unsafe { Com::<Heap>::from(this) }, out.is_null()) {
        // SAFETY: as above.
        unsafe { *out = h.body.start() };
    }
    out
}

unsafe extern "system" fn gpu_start(this: *mut c_void, out: *mut u64) -> *mut u64 {
    // SAFETY: COM contract; `out` is writable.
    if let (Some(h), false) = (unsafe { Com::<Heap>::from(this) }, out.is_null()) {
        let visible = h.body.slots.is_some();
        // SAFETY: as above.
        unsafe { *out = if visible { h.body.start() } else { 0 } };
    }
    out
}

/// Takes `bytes` (a multiple of `align`) from the device heap's free partitions (first fit).
fn take_partition(rt: &Runtime, which: usize, bytes: u64, align: u64) -> Option<(u64, u64)> {
    let mut parts = lock(&rt.partitions);
    let free = &mut parts[which];
    let i = free.iter().position(|&(s, len)| {
        let a = s.next_multiple_of(align);
        a + bytes <= s + len
    })?;
    let (s, len) = free.swap_remove(i);
    let a = s.next_multiple_of(align);
    if a > s {
        free.push((s, a - s));
    }
    if a + bytes < s + len {
        free.push((a + bytes, s + len - a - bytes));
    }
    Some((a, bytes))
}

/// `CreateDescriptorHeap` body: `desc` is `{Type, NumDescriptors, Flags, NodeMask}`.
pub fn create(rt: &Arc<Runtime>, desc: [u32; 4]) -> Result<*mut c_void, Hresult> {
    let [ty, len, flags, _] = desc;
    if ty > TYPE_DSV || len == 0 || len > MAX_DESCRIPTORS || flags & !SHADER_VISIBLE != 0 {
        return Err(E_INVALIDARG);
    }
    let visible = flags & SHADER_VISIBLE != 0;
    if visible && ty > TYPE_SAMPLER {
        return Err(E_INVALIDARG);
    }
    let (mut slots, mut part, mut stride) = (None, None, 0);
    if visible {
        // Room for every index plus one rename in flight per index.
        let host = u64::from(len) * 2 + 64;
        let layout = match &rt.desc {
            Descriptors::Heap(h) => {
                let l = if ty == TYPE_SAMPLER { h.sampler_layout() } else { h.resource_layout() };
                stride = l.size.next_multiple_of(l.align);
                let p = take_partition(rt, usize::from(ty == TYPE_SAMPLER), host * stride, stride).ok_or(E_OUTOFMEMORY)?;
                part = Some(p);
                SpaceLayout { reserved: p.0, size: l.size, align: l.align, heap_bytes: p.0 + p.1 }
            }
            Descriptors::Push(_) => SpaceLayout { reserved: 0, size: 64, align: 64, heap_bytes: host * 64 },
        };
        match GuestSlotTable::new(len, layout) {
            Ok(t) => slots = Some(Arc::new(t)),
            Err(_) => {
                if let Some(p) = part {
                    lock(&rt.partitions)[usize::from(ty == TYPE_SAMPLER)].push(p);
                }
                return Err(E_OUTOFMEMORY);
            }
        }
    }
    let records = (0..len).map(|_| Record::new()).collect();
    let body = Heap { rt: rt.clone(), ty, len, records, slots: slots.clone(), part, stride, desc };
    let obj = Com::create(body);
    // SAFETY: just created; not yet visible to any other thread.
    let heap = unsafe { Com::<Heap>::from(obj) }.ok_or(E_INVALIDARG)?;
    for r in heap.body.records.iter() {
        r.heap.store(std::ptr::from_ref(&heap.body) as u64, Ordering::Relaxed);
    }
    // Its handles may reuse the addresses of a released heap's: nothing resolved from those stays trusted.
    crate::list::target_views_changed();
    if let Some(t) = slots {
        lock(&rt.owner).tables.push(t);
    }
    Ok(obj)
}

/// Writes a view at a CPU handle, counting a refusal (the view-creation methods return nothing).
///
/// # Safety
/// `handle` is a handle this frontend handed out from a live heap.
pub unsafe fn write_at(rt: &Runtime, handle: u64, d: Desc) {
    // SAFETY: caller contract.
    let r = match unsafe { Heap::at(handle) } {
        Some((h, i)) => h.write(i, d),
        None => Err(E_INVALIDARG),
    };
    if r.is_err() {
        Stats::bump(&rt.stats.refused_calls);
    }
}

/// `CopyDescriptorsSimple`: `n` records from `src` to `dst` (same type), written as fresh views.
///
/// # Safety
/// Both handles were handed out by this frontend from live heaps.
pub unsafe fn copy_simple(rt: &Runtime, n: u32, dst: u64, src: u64, ty: u32) -> Hresult {
    // SAFETY: caller contract.
    let (Some((dh, di)), Some((sh, si))) = (unsafe { Heap::at(dst) }, unsafe { Heap::at(src) }) else {
        Stats::bump(&rt.stats.refused_calls);
        return E_INVALIDARG;
    };
    if dh.ty != ty || sh.ty != ty || di.checked_add(n).is_none_or(|e| e > dh.len) || si.checked_add(n).is_none_or(|e| e > sh.len) {
        Stats::bump(&rt.stats.refused_calls);
        return E_INVALIDARG;
    }
    for k in 0..n {
        // A source mid-publish by another thread is refused like any failed write.
        let d = sh.record(si + k).and_then(Record::load);
        if d.is_none_or(|d| dh.write(di + k, d).is_err()) {
            Stats::bump(&rt.stats.refused_calls);
        }
    }
    S_OK
}
