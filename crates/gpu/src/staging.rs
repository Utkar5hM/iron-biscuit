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
}

impl StagingBuffer {
    /// Allocates `bytes` (rounded up to [`StagingBuffer::span_align`]) of staging memory, persistently mapped.
    pub fn new(dev: &Device, bytes: u64) -> Result<Self> {
        Self::shared(dev, bytes, &[])
    }

    /// As [`StagingBuffer::new`], `CONCURRENT` over `families` when it names two or more (the storage ring every
    /// lane family reads with no ownership transfer, spec 21 L2).
    pub fn shared(dev: &Device, bytes: u64, families: &[u32]) -> Result<Self> {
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
        let buf = BoundBuffer::shared_usage(dev, bytes, ty, USAGE, families)?;
        if buf.ptr.is_null() {
            // SAFETY: fresh buffer, never used by the GPU.
            unsafe { buf.destroy(dev) };
            return Err(Error::Invalid("staging memory type is not host-visible"));
        }
        Ok(Self { buf })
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
        self.buf.coherent
    }

    /// `nonCoherentAtomSize`.
    pub fn non_coherent_atom_size(&self) -> u64 {
        self.buf.atom
    }

    /// Span offset alignment: max(256, `nonCoherentAtomSize`) (spec 12 §6).
    pub fn span_align(&self) -> u64 {
        MIN_SPAN_ALIGN.max(self.buf.atom)
    }

    /// Copies `data` into the mapping at `offset`.
    ///
    /// # Safety
    /// The span is reserved from the ring and not in flight (R1): no pending GPU work reads it, and no other host
    /// thread writes it during the call ([`BoundBuffer::write`]). The caller owns the span widened to
    /// `nonCoherentAtomSize`: spans start at a multiple of [`StagingBuffer::span_align`], so the widened range of a
    /// span never reaches into a neighbour.
    pub unsafe fn write_span(&self, offset: u64, data: &[u8]) -> Result<()> {
        // SAFETY: caller contract.
        unsafe { self.buf.write(offset, data) }
    }

    /// Makes host writes to `[offset, offset + len)` available to the device: `vkFlushMappedMemoryRanges` over the
    /// range widened to `nonCoherentAtomSize`, or nothing on coherent memory.
    ///
    /// # Safety
    /// As [`BoundBuffer::flush`]: the caller owns the widened range (no pending GPU work writes any of it; a span at a
    /// multiple of [`StagingBuffer::span_align`], reserved and written as in [`StagingBuffer::write_span`], does).
    pub unsafe fn flush_span(&self, dev: &Device, offset: u64, len: u64) -> Result<()> {
        // SAFETY: caller contract.
        unsafe { self.buf.flush(dev, offset, len) }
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
