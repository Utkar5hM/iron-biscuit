//! Placement `H` (spec 19 G3): a buffer over imported host pages (`VK_EXT_external_memory_host` **[A]**,
//! `minImportedHostPointerAlignment` measured in spec 05 **[M]**). The guest's UPLOAD and READBACK heaps are views of
//! the Slice 6 window whose CPU pages the GPU reads and writes in place: no copy, no write ring. The pages stay owned
//! by the caller and must outlive the buffer; nothing here frees them. The import is `HOST_COHERENT` or refused:
//! nothing flushes or invalidates the guest's direct accesses (**[A]** Vulkan 1.4 host access to device memory).

use crate::caps::pick;
use crate::device::{Device, Error, Result};
use ash::vk;

/// A buffer over imported host pages and its device address.
#[derive(Debug)]
pub struct HostBuffer {
    /// The buffer (every usage of the sparse window, so copies, vertex, index and constant reads may use it).
    pub buffer: vk::Buffer,
    /// The imported memory.
    pub memory: vk::DeviceMemory,
    /// Device address of byte 0.
    pub bda: u64,
    /// Size in bytes.
    pub bytes: u64,
}

impl HostBuffer {
    /// Imports `[ptr, ptr + bytes)`. `Invalid` without the extension or for a pointer or size that is not a multiple
    /// of `minImportedHostPointerAlignment`.
    ///
    /// # Safety
    /// The range is committed, readable and writable host memory of this process that stays mapped until
    /// [`HostBuffer::destroy`], and is not imported twice.
    pub unsafe fn import(dev: &Device, ptr: *mut u8, bytes: u64) -> Result<Self> {
        let ext = dev.host_import.as_ref().ok_or(Error::Invalid("VK_EXT_external_memory_host is not enabled"))?;
        let align = dev.caps.import_alignment.filter(|a| a.is_power_of_two()).ok_or(Error::Invalid("no import alignment"))?;
        if bytes == 0 || (ptr as u64) % align != 0 || bytes % align != 0 {
            return Err(Error::Invalid("host import range not aligned to minImportedHostPointerAlignment"));
        }
        let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: caller contract (a live host allocation); `props` outlives the call.
        unsafe { (ext.fp().get_memory_host_pointer_properties_ext)(ext.device(), handle, ptr.cast(), &mut props) }.result()?;
        let d = &dev.device;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
        // Every guest queue reads UPLOAD and writes READBACK with no ownership transfer: `CONCURRENT` over their
        // families when there are several.
        let (families, n) = dev.guest_families();
        let mut info = vk::BufferCreateInfo::default().size(bytes).usage(crate::memory::usage()).push_next(&mut external);
        if n > 1 {
            info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families[..n]);
        }
        // SAFETY: valid create info; destroyed below on failure or by `destroy`.
        let buffer = unsafe { d.create_buffer(&info, None)? };
        // SAFETY: live buffer.
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let bits = req.memory_type_bits & props.memory_type_bits;
        // Coherent only: the guest reads and writes these pages directly, with no flush or invalidate to place.
        let Some(ty) = pick(&dev.memory, bits, &[(hv | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::empty())]) else {
            // SAFETY: unused buffer.
            unsafe { d.destroy_buffer(buffer, None) };
            return Err(Error::Invalid("no host-coherent memory type accepts the imported pointer"));
        };
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(handle).host_pointer(ptr.cast());
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(ty).push_next(&mut import).push_next(&mut flags);
        // SAFETY: caller contract for the pointer; size and pointer are aligned (checked above).
        let memory = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused buffer.
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(e.into());
            }
        };
        // SAFETY: the imported memory covers the buffer from offset 0.
        if let Err(e) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: unused objects.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return Err(e.into());
        }
        // SAFETY: SHADER_DEVICE_ADDRESS usage, memory allocated with DEVICE_ADDRESS.
        let bda = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(Self { buffer, memory, bda, bytes })
    }

    /// Destroys the buffer and releases the import (the host pages stay with their owner).
    ///
    /// # Safety
    /// No pending GPU work uses the buffer.
    pub unsafe fn destroy(self, dev: &Device) {
        // SAFETY: caller contract; owned handles.
        unsafe {
            dev.device.destroy_buffer(self.buffer, None);
            dev.device.free_memory(self.memory, None);
        }
    }
}
