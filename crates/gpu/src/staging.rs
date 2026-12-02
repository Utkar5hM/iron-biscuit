//! Staging backing of the stream ring (spec 12 §6): one persistently mapped BDA buffer that `biscuit_mem::ring::Ring`
//! carves into spans (reserve / close / retire live in `biscuit-mem`; this type only owns the memory).
//!
//! Memory: the device's [`crate::RingPlan`] type (RTX: ReBAR `FullBar`, CPU write-only) when there is a write ring;
//! otherwise (`ring = None`, UMA / `direct`, the iGPU) the sparse window's own host-visible type, mapped directly.
//! A non-coherent type needs [`StagingBuffer::flush_span`] after writing a span and before the `vkQueueSubmit2` that
//! reads it (the submit is the host → device domain operation, so no barrier is recorded); on coherent memory the
//! flush is a no-op. Spans must be aligned to [`StagingBuffer::span_align`] so flushes never touch a neighbour.

use crate::caps::pick;
use crate::device::{Device, Error, Result};
use crate::memory::BoundBuffer;
use ash::vk;

/// Staging usage: read by the detile shader (BDA) or copied from directly.
const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);
/// Smallest span alignment (spec 12 §6).
const MIN_SPAN_ALIGN: u64 = 256;

/// The mapped staging buffer.
pub struct StagingBuffer {
    buf: BoundBuffer,
    coherent: bool,
    atom: u64,
}

impl StagingBuffer {
    /// Allocates `bytes` (rounded up to [`StagingBuffer::span_align`]) of staging memory, persistently mapped.
    pub fn new(dev: &Device, bytes: u64) -> Result<Self> {
        let atom = dev.caps.non_coherent_atom.max(1);
        let align = MIN_SPAN_ALIGN.max(atom);
        let bytes = bytes.checked_next_multiple_of(align).filter(|b| *b > 0).ok_or(Error::Invalid("staging size"))?;
        let ty = match dev.caps.ring {
            Some(plan) => plan.memory_type,
            None if dev.caps.direct => dev.caps.window_type,
            None => {
                type F = vk::MemoryPropertyFlags;
                let (dl, hv, hc) = (F::DEVICE_LOCAL, F::HOST_VISIBLE, F::HOST_COHERENT);
                pick(&dev.memory, u32::MAX, &[(dl | hv | hc, F::empty()), (dl | hv, F::empty()), (hv | hc, F::empty()), (hv, F::empty())])
                    .ok_or(Error::Invalid("no host-visible memory type for staging"))?
            }
        };
        let buf = BoundBuffer::with_usage(dev, bytes, ty, USAGE)?;
        if buf.ptr.is_null() {
            // SAFETY: fresh buffer, never used by the GPU.
            unsafe { buf.destroy(dev) };
            return Err(Error::Invalid("staging memory type is not host-visible"));
        }
        let coherent = dev.memory.memory_types[ty as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        Ok(Self { buf, coherent, atom })
    }

    /// The buffer (for `vkCmdCopyBufferToImage2` or barriers).
    pub fn buffer(&self) -> vk::Buffer {
        self.buf.buffer
    }

    /// Device address of byte 0 (the detile push word `src` is `bda() + span offset`).
    pub fn bda(&self) -> u64 {
        self.buf.address
    }

    /// Size in bytes (the `Ring` capacity).
    pub fn size(&self) -> u64 {
        self.buf.bytes
    }

    /// The memory is host-coherent (flushes are no-ops).
    pub fn coherent(&self) -> bool {
        self.coherent
    }

    /// `nonCoherentAtomSize`.
    pub fn non_coherent_atom_size(&self) -> u64 {
        self.atom
    }

    /// Span offset alignment: max(256, `nonCoherentAtomSize`) (spec 12 §6).
    pub fn span_align(&self) -> u64 {
        MIN_SPAN_ALIGN.max(self.atom)
    }

    /// Copies `data` into the mapping at `offset`. The span must be reserved from the ring and not in flight (R1).
    pub fn write_span(&self, offset: u64, data: &[u8]) -> Result<()> {
        self.buf.write(offset, data)
    }

    /// Makes host writes to `[offset, offset + len)` available to the device: `vkFlushMappedMemoryRanges` over the
    /// range widened to `nonCoherentAtomSize`, or nothing on coherent memory.
    pub fn flush_span(&self, dev: &Device, offset: u64, len: u64) -> Result<()> {
        let end = offset.checked_add(len).filter(|e| *e <= self.buf.bytes).ok_or(Error::Invalid("flush outside the staging buffer"))?;
        if self.coherent || len == 0 {
            return Ok(());
        }
        // The size is a multiple of the atom (`new`), so the widened end stays inside the allocation.
        let start = offset - offset % self.atom;
        let end = end.next_multiple_of(self.atom).min(self.buf.bytes);
        let range = [vk::MappedMemoryRange::default().memory(self.buf.memory).offset(start).size(end - start)];
        // SAFETY: the memory is mapped for the buffer's lifetime; the range is atom-aligned and inside the allocation.
        unsafe { dev.device.flush_mapped_memory_ranges(&range)? };
        Ok(())
    }

    /// Destroys the buffer and frees its memory.
    ///
    /// # Safety
    /// No pending GPU work may use it.
    pub unsafe fn destroy(self, dev: &Device) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.buf.destroy(dev) };
    }
}
