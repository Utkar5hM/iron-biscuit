//! Slab suballocator for plain (non-sparse) images (audit P1-7).
//!
//! A dedicated `vkAllocateMemory` per texture hits `maxMemoryAllocationCount` (4,096 on many drivers [A]) long before
//! VRAM runs out. [`ImageAllocator`] carves plain images out of a few large device-local `VkDeviceMemory` slabs, one
//! list of slabs per memory type:
//! - every range starts on `max(alignment, bufferImageGranularity)` and its size is rounded up to
//!   `bufferImageGranularity`, so no two resources ever share a granularity page, whatever their tiling
//!   (Vulkan 1.4 §12.7 "Buffer-Image Granularity" [A]);
//! - the memory type is the image's `memoryTypeBits` intersected with device-local types (host-visible ones last);
//! - an image larger than half a slab, or one whose driver requires a dedicated allocation
//!   (`VkMemoryDedicatedRequirements::requiresDedicatedAllocation`), gets its own allocation;
//! - freed ranges coalesce with their free neighbours (first fit over an offset-sorted free list); a slab left empty
//!   is released unless it is the last slab of its type.
//!
//! Not thread-safe: one allocator per recording thread or behind the caller's lock. Freeing is the caller's job,
//! after the GPU has finished with the image (same rule as every `destroy` in this crate).

use crate::caps::pick;
use crate::device::{Device, Error, Result};
use ash::vk;

/// Default slab size: 128 MiB (inside the 64-256 MiB band; small enough for an iGPU carve-out).
pub const DEFAULT_SLAB: u64 = 128 << 20;
/// Smallest slab accepted by [`ImageAllocator::new`].
pub const MIN_SLAB: u64 = 16 << 20;

/// Free ranges of one slab, sorted by offset, never adjacent (coalesced). Pure bookkeeping: no Vulkan calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FreeList {
    size: u64,
    free: Vec<(u64, u64)>,
}

impl FreeList {
    /// One free range covering `size` bytes.
    pub fn new(size: u64) -> Self {
        Self { size, free: if size > 0 { vec![(0, size)] } else { Vec::new() } }
    }

    /// Size of the managed range.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Free bytes.
    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|r| r.1).sum()
    }

    /// Number of free ranges (1 when empty and fully coalesced).
    pub fn ranges(&self) -> usize {
        self.free.len()
    }

    /// Nothing is allocated.
    pub fn is_empty(&self) -> bool {
        self.free.len() == 1 && self.free[0] == (0, self.size)
    }

    /// First fit of `size` bytes at a multiple of `align` (a power of two); returns the offset. The caller frees
    /// exactly `(offset, size)`.
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        if size == 0 || !align.is_power_of_two() {
            return None;
        }
        let (i, start, off) = self.free.iter().enumerate().find_map(|(i, &(s, l))| {
            let off = s.checked_next_multiple_of(align)?;
            (off.checked_add(size)? <= s + l).then_some((i, s, off))
        })?;
        let end = self.free[i].0 + self.free[i].1;
        let (head, tail) = ((start, off - start), (off + size, end - (off + size)));
        match (head.1 > 0, tail.1 > 0) {
            (true, true) => {
                self.free[i] = head;
                self.free.insert(i + 1, tail);
            }
            (true, false) => self.free[i] = head,
            (false, true) => self.free[i] = tail,
            (false, false) => {
                self.free.remove(i);
            }
        }
        Some(off)
    }

    /// Returns `(offset, size)` to the list, merging with free neighbours. `false` (and no change) when the range
    /// is outside the list or overlaps a free range (a double free).
    pub fn free(&mut self, offset: u64, size: u64) -> bool {
        let Some(end) = offset.checked_add(size).filter(|e| size > 0 && *e <= self.size) else { return false };
        let i = self.free.partition_point(|r| r.0 < offset);
        if self.free.get(i).is_some_and(|n| n.0 < end) || i.checked_sub(1).and_then(|p| self.free.get(p)).is_some_and(|p| p.0 + p.1 > offset) {
            return false;
        }
        let merge_prev = i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == offset;
        let merge_next = self.free.get(i).is_some_and(|n| n.0 == end);
        match (merge_prev, merge_next) {
            (true, true) => {
                self.free[i - 1].1 += size + self.free[i].1;
                self.free.remove(i);
            }
            (true, false) => self.free[i - 1].1 += size,
            (false, true) => self.free[i] = (offset, size + self.free[i].1),
            (false, false) => self.free.insert(i, (offset, size)),
        }
        true
    }
}

/// Placement rule for one request: `(size, align)` rounded to the buffer-image granularity `gran` (a power of two).
pub fn placement(size: u64, align: u64, gran: u64) -> Option<(u64, u64)> {
    let gran = gran.max(1);
    let align = align.max(1).max(gran);
    if !align.is_power_of_two() || !gran.is_power_of_two() {
        return None;
    }
    Some((size.checked_next_multiple_of(gran)?, align))
}

/// Where one image's memory lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageAlloc {
    /// The memory object (a slab, or the image's own allocation).
    pub memory: vk::DeviceMemory,
    /// Offset of the image in `memory`.
    pub offset: u64,
    /// Bytes reserved (granularity-rounded).
    pub size: u64,
    /// Memory type index.
    pub memory_type: u32,
    /// Slab index inside the allocator; `None` for a dedicated allocation.
    slab: Option<u32>,
}

impl ImageAlloc {
    /// The image has its own `VkDeviceMemory`.
    pub fn dedicated(&self) -> bool {
        self.slab.is_none()
    }
}

struct Slab {
    memory: vk::DeviceMemory,
    memory_type: u32,
    list: FreeList,
}

/// Device-local slab suballocator for plain images (module notes).
pub struct ImageAllocator {
    slab_bytes: u64,
    granularity: u64,
    slabs: Vec<Option<Slab>>,
    dedicated: usize,
}

impl ImageAllocator {
    /// An allocator with `slab_bytes` slabs (clamped to at least [`MIN_SLAB`], rounded to the granularity). No memory
    /// is allocated until the first image.
    pub fn new(dev: &Device, slab_bytes: u64) -> Result<Self> {
        // SAFETY: `physical` came from `instance`.
        let gran = unsafe { dev.instance.get_physical_device_properties(dev.physical) }.limits.buffer_image_granularity.max(1);
        if !gran.is_power_of_two() {
            return Err(Error::Invalid("bufferImageGranularity is not a power of two"));
        }
        let slab_bytes = slab_bytes.max(MIN_SLAB).checked_next_multiple_of(gran).ok_or(Error::Invalid("slab size"))?;
        Ok(Self { slab_bytes, granularity: gran, slabs: Vec::new(), dedicated: 0 })
    }

    /// Slab size in bytes.
    pub fn slab_bytes(&self) -> u64 {
        self.slab_bytes
    }

    /// Live `VkDeviceMemory` objects (slabs plus dedicated allocations).
    pub fn memory_objects(&self) -> usize {
        self.slabs.iter().flatten().count() + self.dedicated
    }

    /// Allocates and binds memory for `image`.
    ///
    /// # Safety
    /// `image` is a live, plain (not sparse) image created on `dev` with no memory bound yet, and it is not bound or
    /// destroyed concurrently. On success it stays bound to the returned range until it is destroyed; free the range
    /// with [`ImageAllocator::free`] only after that.
    pub unsafe fn bind_image(&mut self, dev: &Device, image: vk::Image) -> Result<ImageAlloc> {
        let d = &dev.device;
        let mut ded = vk::MemoryDedicatedRequirements::default();
        let mut req2 = vk::MemoryRequirements2::default().push_next(&mut ded);
        // SAFETY: live image of `dev` (caller contract); the chained struct outlives the call.
        unsafe { d.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut req2) };
        let req = req2.memory_requirements;
        let requires_dedicated = ded.requires_dedicated_allocation != 0;
        type F = vk::MemoryPropertyFlags;
        let ty = pick(&dev.memory, req.memory_type_bits, &[(F::DEVICE_LOCAL, F::HOST_VISIBLE), (F::DEVICE_LOCAL, F::empty())])
            .ok_or(Error::Invalid("no device-local memory type for a texture"))?;
        let (size, align) = placement(req.size, req.alignment, self.granularity).ok_or(Error::Invalid("image alignment not a power of two"))?;
        let a = if requires_dedicated || size > self.slab_bytes / 2 { self.alloc_dedicated(dev, image, req.size, ty)? } else { self.alloc_pooled(dev, size, align, ty)? };
        // SAFETY: unbound plain image (caller contract); `a.offset` is aligned to its requirement and
        // `[offset, offset + req.size)` lies in the memory.
        if let Err(e) = unsafe { d.bind_image_memory(image, a.memory, a.offset) } {
            // SAFETY: nothing was bound.
            unsafe { self.free(dev, a) };
            return Err(e.into());
        }
        Ok(a)
    }

    fn alloc_dedicated(&mut self, dev: &Device, image: vk::Image, size: u64, ty: u32) -> Result<ImageAlloc> {
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut dedicated);
        // SAFETY: valid allocate info; freed by `free`.
        let memory = unsafe { dev.device.allocate_memory(&info, None)? };
        self.dedicated += 1;
        Ok(ImageAlloc { memory, offset: 0, size, memory_type: ty, slab: None })
    }

    fn alloc_pooled(&mut self, dev: &Device, size: u64, align: u64, ty: u32) -> Result<ImageAlloc> {
        for (i, s) in self.slabs.iter_mut().enumerate() {
            if let Some(s) = s.as_mut().filter(|s| s.memory_type == ty) {
                if let Some(offset) = s.list.alloc(size, align) {
                    return Ok(ImageAlloc { memory: s.memory, offset, size, memory_type: ty, slab: Some(i as u32) });
                }
            }
        }
        let info = vk::MemoryAllocateInfo::default().allocation_size(self.slab_bytes).memory_type_index(ty);
        // SAFETY: valid allocate info; freed by `free` or `destroy`.
        let memory = unsafe { dev.device.allocate_memory(&info, None)? };
        let mut list = FreeList::new(self.slab_bytes);
        let Some(offset) = list.alloc(size, align) else {
            // SAFETY: unused memory.
            unsafe { dev.device.free_memory(memory, None) };
            return Err(Error::Invalid("image does not fit an empty slab"));
        };
        let slab = Some(Slab { memory, memory_type: ty, list });
        let i = match self.slabs.iter().position(Option::is_none) {
            Some(i) => {
                self.slabs[i] = slab;
                i
            }
            None => {
                self.slabs.push(slab);
                self.slabs.len() - 1
            }
        };
        Ok(ImageAlloc { memory, offset, size, memory_type: ty, slab: Some(i as u32) })
    }

    /// Returns `a` (its image already destroyed or never bound). An emptied slab is released unless it is the last
    /// slab of its memory type.
    ///
    /// # Safety
    /// `a` came from this allocator and is freed once; no pending GPU work uses the image that occupied it.
    pub unsafe fn free(&mut self, dev: &Device, a: ImageAlloc) {
        let Some(i) = a.slab else {
            // SAFETY: caller contract; the dedicated memory belongs to `a` alone.
            unsafe { dev.device.free_memory(a.memory, None) };
            self.dedicated = self.dedicated.saturating_sub(1);
            return;
        };
        let i = i as usize;
        let Some(s) = self.slabs.get_mut(i).and_then(Option::as_mut).filter(|s| s.memory == a.memory) else { return };
        if !s.list.free(a.offset, a.size) || !s.list.is_empty() {
            return;
        }
        let ty = s.memory_type;
        let others = self.slabs.iter().enumerate().any(|(j, o)| j != i && o.as_ref().is_some_and(|o| o.memory_type == ty));
        if others {
            if let Some(s) = self.slabs[i].take() {
                // SAFETY: the slab is empty and nothing pending uses it (caller contract).
                unsafe { dev.device.free_memory(s.memory, None) };
            }
        }
    }

    /// Frees every slab. Dedicated allocations still live stay with their images.
    ///
    /// # Safety
    /// Every image placed in a slab has been destroyed and no pending GPU work uses them.
    pub unsafe fn destroy(mut self, dev: &Device) {
        for s in self.slabs.drain(..).flatten() {
            // SAFETY: caller contract.
            unsafe { dev.device.free_memory(s.memory, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_and_split() {
        let mut f = FreeList::new(1 << 20);
        assert_eq!(f.alloc(100, 256), Some(0));
        assert_eq!(f.alloc(4096, 4096), Some(4096));
        assert_eq!(f.ranges(), 2, "head gap [100, 4096) and tail stay free");
        assert_eq!(f.alloc(64, 64), Some(128), "first fit reuses the head gap");
        assert_eq!(f.free_bytes(), (1 << 20) - 100 - 4096 - 64);
    }

    #[test]
    fn coalesce_and_reuse() {
        let mut f = FreeList::new(3 * 1024);
        let (a, b, c) = (f.alloc(1024, 1024), f.alloc(1024, 1024), f.alloc(1024, 1024));
        assert_eq!((a, b, c), (Some(0), Some(1024), Some(2048)));
        assert_eq!(f.alloc(1, 1), None, "full");
        assert!(f.free(0, 1024));
        assert!(f.free(2048, 1024));
        assert_eq!(f.ranges(), 2);
        assert!(f.free(1024, 1024));
        assert!(f.is_empty(), "three neighbours coalesce into one range");
        assert_eq!(f.alloc(3 * 1024, 1024), Some(0));
    }

    #[test]
    fn double_and_foreign_free_refused() {
        let mut f = FreeList::new(4096);
        let a = f.alloc(1024, 1024);
        assert_eq!(a, Some(0));
        assert!(f.free(0, 1024));
        assert!(!f.free(0, 1024), "double free");
        assert!(!f.free(4000, 1024), "beyond the slab");
        assert!(!f.free(0, 0), "empty range");
        assert!(f.is_empty());
    }

    #[test]
    fn granularity_rounding() {
        assert_eq!(placement(100, 256, 1024), Some((1024, 1024)));
        assert_eq!(placement(4096, 65536, 1024), Some((4096, 65536)));
        assert_eq!(placement(10, 4, 1), Some((10, 4)));
        assert_eq!(placement(10, 3, 1), None);
        let mut f = FreeList::new(1 << 16);
        let (s1, a1) = placement(100, 16, 1024).unwrap_or_default();
        let (s2, a2) = placement(100, 16, 1024).unwrap_or_default();
        let (x, y) = (f.alloc(s1, a1), f.alloc(s2, a2));
        assert_eq!((x, y), (Some(0), Some(1024)), "two small images never share a 1 KiB granularity page");
    }

    #[test]
    fn many_small_fit_one_slab() {
        let mut f = FreeList::new(DEFAULT_SLAB);
        let n = (0..4096).filter(|_| f.alloc(16 << 10, 4096).is_some()).count();
        assert_eq!(n, 4096, "4,096 x 16 KiB textures fit one 128 MiB slab");
    }
}
