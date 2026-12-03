//! Vulkan objects behind `biscuit-mem`'s bookkeeping: the queue timeline, write-ring memory, page-pool slabs and the
//! sparse window buffer. Each is destroyed explicitly with the device that made it (`destroy`), after the GPU has
//! finished with it.

use crate::caps::RingPlan;
use crate::device::{Device, Error, Result};
use ash::vk;

/// Sparse page size of the window (the console's 64 KiB graphics page).
pub const WINDOW_PAGE: u64 = 64 * 1024;

/// Usage of the window and ring buffers. `UNIFORM_BUFFER`: guest constant buffers are read from the window as UBOs,
/// by push descriptor or by heap push address (VUID-vkCmdDraw-None-11438). `VERTEX_BUFFER | INDEX_BUFFER |
/// INDIRECT_BUFFER`: W pages back vertex, index, instance and indirect-draw buffers (spec 12 §8); `TRANSFER_SRC`:
/// detile outputs are copied from W into texture slots (spec 12 §7).
pub(crate) fn usage() -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
}

/// The queue's timeline semaphore. Values are handed out strictly increasing; `completed` never waits.
pub struct Timeline {
    semaphore: vk::Semaphore,
    last: u64,
}

impl Timeline {
    /// Creates the semaphore at value 0.
    pub fn new(dev: &Device) -> Result<Self> {
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        // SAFETY: valid create info; destroyed by `destroy`.
        let semaphore = unsafe { dev.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)? };
        Ok(Self { semaphore, last: 0 })
    }

    /// The value for the next submission to signal (one more than the last handed out).
    pub fn next_value(&mut self) -> u64 {
        self.last += 1;
        self.last
    }

    /// The value [`Timeline::next_value`] would hand out next, without claiming it. Claim it only once the
    /// submission that signals it has been accepted, so no value is ever left unsignaled.
    pub fn peek_next(&self) -> u64 {
        self.last + 1
    }

    /// The last value handed out.
    pub fn last_value(&self) -> u64 {
        self.last
    }

    /// The semaphore, for submit infos.
    pub fn semaphore(&self) -> vk::Semaphore {
        self.semaphore
    }

    /// The value the GPU has completed. A query, never a wait: safe on the submit path.
    pub fn completed(&self, dev: &Device) -> Result<u64> {
        // SAFETY: live timeline semaphore of `dev`.
        Ok(unsafe { dev.device.get_semaphore_counter_value(self.semaphore)? })
    }

    /// Blocks until `value` completes or `timeout_ns` passes; true when completed.
    /// **Not for the submit path**: only for shutdown, tools, and a guest thread waiting on its own fence.
    pub fn wait(&self, dev: &Device, value: u64, timeout_ns: u64) -> Result<bool> {
        let (s, v) = ([self.semaphore], [value]);
        // SAFETY: live timeline semaphore of `dev`.
        match unsafe { dev.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    /// Destroys the semaphore.
    ///
    /// # Safety
    /// No pending submission or wait may use it.
    pub unsafe fn destroy(self, dev: &Device) {
        // SAFETY: guaranteed by the caller.
        unsafe { dev.device.destroy_semaphore(self.semaphore, None) };
    }
}

/// A buffer bound to its own allocation, with its device address and (when host-visible) its CPU mapping.
pub struct BoundBuffer {
    /// The buffer.
    pub buffer: vk::Buffer,
    /// Its memory.
    pub memory: vk::DeviceMemory,
    /// Device address of byte 0.
    pub address: u64,
    /// CPU mapping of byte 0, or null.
    pub ptr: *mut u8,
    /// Size in bytes.
    pub bytes: u64,
    /// Memory type index.
    pub memory_type: u32,
    /// The memory type is `HOST_COHERENT` (or not host-visible): [`BoundBuffer::flush`] is a no-op.
    pub coherent: bool,
    /// `nonCoherentAtomSize`: flush ranges are widened to it.
    pub atom: u64,
}

impl BoundBuffer {
    /// Allocates `bytes` of `memory_type` as one BDA buffer; maps it when host-visible.
    pub fn new(dev: &Device, bytes: u64, memory_type: u32) -> Result<Self> {
        Self::with_usage(dev, bytes, memory_type, usage())
    }

    /// As [`BoundBuffer::new`] with `usage` (which must include `SHADER_DEVICE_ADDRESS`). `Invalid` when it does not,
    /// or when `memory_type` is not one of the device's memory types.
    pub fn with_usage(dev: &Device, bytes: u64, memory_type: u32, usage: vk::BufferUsageFlags) -> Result<Self> {
        Self::create(dev, bytes, memory_type, usage, &[])
    }

    /// As [`BoundBuffer::new`], `CONCURRENT` over `families` when it names two or more (a buffer several queue
    /// families use with no ownership transfer, such as a staging ring every guest queue copies from).
    pub fn concurrent(dev: &Device, bytes: u64, memory_type: u32, families: &[u32]) -> Result<Self> {
        Self::create(dev, bytes, memory_type, usage(), families)
    }

    /// As [`BoundBuffer::with_usage`], `CONCURRENT` over `families` when it names two or more.
    pub fn shared_usage(dev: &Device, bytes: u64, memory_type: u32, usage: vk::BufferUsageFlags, families: &[u32]) -> Result<Self> {
        Self::create(dev, bytes, memory_type, usage, families)
    }

    fn create(dev: &Device, bytes: u64, memory_type: u32, usage: vk::BufferUsageFlags, families: &[u32]) -> Result<Self> {
        if memory_type >= dev.memory.memory_type_count || memory_type >= 32 {
            return Err(Error::Invalid("memory type index out of range"));
        }
        if !usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
            return Err(Error::Invalid("bound buffer usage must include SHADER_DEVICE_ADDRESS"));
        }
        if bytes == 0 {
            return Err(Error::Invalid("bound buffer size is zero"));
        }
        let d = &dev.device;
        let mut info = vk::BufferCreateInfo::default().size(bytes).usage(usage);
        if families.len() > 1 {
            info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(families);
        }
        // SAFETY: valid create info; destroyed by `destroy` or on the failure paths below.
        let buffer = unsafe { d.create_buffer(&info, None)? };
        // SAFETY: live buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        if req.memory_type_bits & (1 << memory_type) == 0 {
            // SAFETY: unused buffer.
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(Error::Invalid("memory type not allowed for a device-address buffer"));
        }
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(memory_type).push_next(&mut flags);
        // SAFETY: valid allocate info.
        let memory = match unsafe { d.allocate_memory(&info, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused buffer.
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(e.into());
            }
        };
        let flags = dev.memory.memory_types[memory_type as usize].property_flags;
        let host_visible = flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let coherent = !host_visible || flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        let atom = dev.caps.non_coherent_atom.max(1);
        // SAFETY: fresh buffer and memory of matching requirements; mapping once, freed with the memory.
        let mapped = unsafe {
            d.bind_buffer_memory(buffer, memory, 0)
                .and_then(|()| if host_visible { d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map(|p| p.cast::<u8>()) } else { Ok(std::ptr::null_mut()) })
        };
        let ptr = match mapped {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: nothing uses them.
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(e.into());
            }
        };
        // SAFETY: SHADER_DEVICE_ADDRESS usage and the feature are enabled.
        let address = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(Self { buffer, memory, address, ptr, bytes, memory_type, coherent, atom })
    }

    /// Copies `data` into the mapping at `offset`. Errors when unmapped or out of bounds. On non-coherent memory,
    /// follow with [`BoundBuffer::flush`] before the submission that reads the range.
    ///
    /// # Safety
    /// No pending or concurrently recorded GPU work reads or writes `[offset, offset + data.len())` (the caller's
    /// ring / retire discipline: the range is reserved and its last use has retired), and no other host thread
    /// accesses that range during the call. On non-coherent memory the caller owns the range widened to
    /// `nonCoherentAtomSize` (see [`BoundBuffer::flush`]), since the flush that follows covers it whole.
    pub unsafe fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let end = offset.checked_add(data.len() as u64).ok_or(Error::Invalid("write range overflows"))?;
        if self.ptr.is_null() || end > self.bytes {
            return Err(Error::Invalid("write outside a mapped buffer"));
        }
        // SAFETY: `[offset, end)` lies inside the mapping (checked above); no GPU or host access overlaps it
        // (caller contract).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(offset as usize), data.len()) };
        Ok(())
    }

    /// Makes host writes to `[offset, offset + len)` available to the device: `vkFlushMappedMemoryRanges` over the
    /// range widened to `nonCoherentAtomSize` (to the end of the allocation when the widened end passes the buffer),
    /// or nothing on coherent memory. Call it after [`BoundBuffer::write`] and before the submission.
    ///
    /// # Safety
    /// On non-coherent memory the flush makes the host's view of every byte of the widened range
    /// `[offset rounded down to the atom, end rounded up to the atom or to the allocation end)` available to the
    /// device, so the caller owns that whole widened range, not only `[offset, offset + len)`: no pending or
    /// concurrently recorded GPU work writes any byte of it (a device write there could be overwritten by stale host
    /// data), and no other host thread writes it during the call. Ranges aligned to `nonCoherentAtomSize` (staging
    /// spans: [`crate::StagingBuffer::span_align`]) own their widened range by construction.
    pub unsafe fn flush(&self, dev: &Device, offset: u64, len: u64) -> Result<()> {
        let end = offset.checked_add(len).filter(|e| *e <= self.bytes).ok_or(Error::Invalid("flush outside the buffer"))?;
        if self.coherent || len == 0 {
            return Ok(());
        }
        if self.ptr.is_null() {
            return Err(Error::Invalid("flush of an unmapped buffer"));
        }
        let start = offset - offset % self.atom;
        // VUID-VkMappedMemoryRange-size-01390: a multiple of the atom, or reaching the end of the allocation.
        let size = match end.checked_next_multiple_of(self.atom) {
            Some(e) if e <= self.bytes => e - start,
            _ => vk::WHOLE_SIZE,
        };
        let range = [vk::MappedMemoryRange::default().memory(self.memory).offset(start).size(size)];
        // SAFETY: the memory is mapped whole for the buffer's lifetime; `start` is atom-aligned and inside the
        // allocation; `size` is an atom multiple inside it, or WHOLE_SIZE; the caller owns the widened range.
        unsafe { dev.device.flush_mapped_memory_ranges(&range)? };
        Ok(())
    }

    /// Destroys the buffer and frees its memory.
    ///
    /// # Safety
    /// No pending GPU work may use it.
    pub unsafe fn destroy(self, dev: &Device) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            dev.device.destroy_buffer(self.buffer, None);
            dev.device.free_memory(self.memory, None);
        }
    }
}

/// Creates the write ring's memory from the capability plan.
pub fn ring_memory(dev: &Device, plan: &RingPlan) -> Result<BoundBuffer> {
    BoundBuffer::new(dev, plan.bytes, plan.memory_type)
}

/// One page-pool slab: `caps.slab_bytes` of the window's memory type, bound into the window page by page.
pub struct Slab {
    /// The memory.
    pub memory: vk::DeviceMemory,
    /// Size in bytes.
    pub bytes: u64,
}

impl Slab {
    /// Allocates one slab of `dev.caps.slab_bytes` from `dev.caps.window_type`.
    pub fn new(dev: &Device) -> Result<Self> {
        let bytes = dev.caps.slab_bytes;
        let info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(dev.caps.window_type);
        // SAFETY: valid allocate info; freed by `destroy`.
        let memory = unsafe { dev.device.allocate_memory(&info, None)? };
        Ok(Self { memory, bytes })
    }

    /// Pages of [`WINDOW_PAGE`] in the slab (the count to register with `biscuit_mem::pool::PagePool::add_slab`).
    pub fn pages(&self) -> u32 {
        (self.bytes / WINDOW_PAGE) as u32
    }

    /// Frees the slab.
    ///
    /// # Safety
    /// No window page may still be bound to it, and no pending GPU work may use it.
    pub unsafe fn destroy(self, dev: &Device) {
        // SAFETY: guaranteed by the caller.
        unsafe { dev.device.free_memory(self.memory, None) };
    }
}

/// The GPU window: one sparse BDA buffer. Guest address `g` in the window is at device address
/// `address + (g - guest_base)`. Pages are bound by Part B with `vkQueueBindSparse`.
pub struct SparseWindow {
    /// The sparse buffer.
    pub buffer: vk::Buffer,
    /// Device address of window byte 0.
    pub address: u64,
    /// Size in bytes (a multiple of [`WINDOW_PAGE`]).
    pub bytes: u64,
}

impl SparseWindow {
    /// Creates a window of `bytes` (a multiple of 64 KiB, at most `sparseAddressSpaceSize`). No page is bound.
    pub fn new(dev: &Device, bytes: u64) -> Result<Self> {
        if bytes == 0 || bytes % WINDOW_PAGE != 0 || bytes > dev.caps.sparse_address_space {
            return Err(Error::Invalid("window size"));
        }
        let mut flags = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
        if dev.caps.sparse_aliased {
            flags |= vk::BufferCreateFlags::SPARSE_ALIASED;
        }
        let info = vk::BufferCreateInfo::default().size(bytes).usage(usage()).flags(flags);
        // SAFETY: valid create info; destroyed by `destroy`.
        let buffer = unsafe { dev.device.create_buffer(&info, None)? };
        // SAFETY: live buffer.
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        if req.alignment > WINDOW_PAGE || req.memory_type_bits & (1 << dev.caps.window_type) == 0 {
            // SAFETY: unused buffer.
            unsafe { dev.device.destroy_buffer(buffer, None) };
            return Err(Error::Invalid("sparse page larger than 64 KiB, or window type rejected"));
        }
        // SAFETY: SHADER_DEVICE_ADDRESS usage and the feature are enabled.
        let address = unsafe { dev.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(Self { buffer, address, bytes })
    }

    /// Destroys the window buffer.
    ///
    /// # Safety
    /// No pending GPU work or sparse bind may use it.
    pub unsafe fn destroy(self, dev: &Device) {
        // SAFETY: guaranteed by the caller.
        unsafe { dev.device.destroy_buffer(self.buffer, None) };
    }
}
