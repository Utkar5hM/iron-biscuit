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
}

impl BoundBuffer {
    /// Allocates `bytes` of `memory_type` as one BDA buffer; maps it when host-visible.
    pub fn new(dev: &Device, bytes: u64, memory_type: u32) -> Result<Self> {
        Self::with_usage(dev, bytes, memory_type, usage())
    }

    /// As [`BoundBuffer::new`] with `usage` (which must include `SHADER_DEVICE_ADDRESS`).
    pub fn with_usage(dev: &Device, bytes: u64, memory_type: u32, usage: vk::BufferUsageFlags) -> Result<Self> {
        let d = &dev.device;
        // SAFETY: valid create info; destroyed by `destroy` or on the failure paths below.
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(usage), None)? };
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
        let host_visible = dev.memory.memory_types[memory_type as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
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
        Ok(Self { buffer, memory, address, ptr, bytes, memory_type })
    }

    /// Copies `data` into the mapping at `offset`. Errors when unmapped or out of bounds.
    pub fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let end = offset.checked_add(data.len() as u64).ok_or(Error::Invalid("write range overflows"))?;
        if self.ptr.is_null() || end > self.bytes {
            return Err(Error::Invalid("write outside a mapped buffer"));
        }
        // SAFETY: `[offset, end)` lies inside the mapping; the caller's ring/retire discipline guarantees the GPU
        // is not reading this range.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(offset as usize), data.len()) };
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
