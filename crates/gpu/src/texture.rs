//! Texture slots (spec 12 §8): one 2D / 2D-array image of a spec 12 §2 format, copied into and then sampled.
//!
//! - **Sparse-resident** when asked and the device allows it: `sparseResidencyImage2D`, the standard 2D block shape,
//!   the format's sparse support (`Slice4Caps::formats`), a 64 KiB sparse block and the slab type in the image's
//!   `memoryTypeBits`. Tiles are `PagePool` slots bound by [`crate::SparseBinder::bind_image`] on the bind timeline
//!   (I2); the Vulkan mip tail is bound opaque, page by page. Sparse requirements come from the created image
//!   (`vkGetImageSparseMemoryRequirements2`), never `vkGetDeviceImageSparseMemoryRequirements` (crashes the RDNA2
//!   iGPU driver 25.10.30.02 [M]).
//! - **Plain** otherwise (D32 on the iGPU, sparse not asked or not allowed): one dedicated device-local allocation.
//!
//! Both have the same view and lifecycle; `destroy` after the last sampling point retired. The Vulkan sparse mip tail
//! (host image memory) is unrelated to the GFX10 tail of the guest layout (spec 12 §3 E4).

use crate::caps::pick;
use crate::device::{Device, Error, Result};
use crate::memory::WINDOW_PAGE;
use crate::slice4::{FORMATS, TEXTURE_USAGE};
use ash::vk;
use biscuit_mem::page::Slot;

/// Texel block of a spec 12 §2 format: (block width, block height, bytes per block); `None` for other formats.
pub fn texel_block(format: vk::Format) -> Option<(u32, u32, u32)> {
    match format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::D32_SFLOAT => Some((1, 1, 4)),
        vk::Format::BC1_RGBA_UNORM_BLOCK => Some((4, 4, 8)),
        vk::Format::BC3_UNORM_BLOCK | vk::Format::BC5_UNORM_BLOCK | vk::Format::BC7_UNORM_BLOCK => Some((4, 4, 16)),
        _ => None,
    }
}

/// A texture slot's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureDesc {
    /// One of [`FORMATS`].
    pub format: vk::Format,
    /// Width of mip 0 in texels.
    pub width: u32,
    /// Height of mip 0 in texels.
    pub height: u32,
    /// Mip levels (full chain or fewer).
    pub mips: u32,
    /// Array layers (slices).
    pub layers: u32,
    /// View as `2D_ARRAY` even with one layer (for `sampler2DArray` shaders); otherwise `2D` when `layers == 1`.
    pub array_view: bool,
}

/// Sparse residency layout of an image (the first aspect's `VkSparseImageMemoryRequirements`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseLayout {
    /// Tile size in texels (64 KiB of memory).
    pub granularity: vk::Extent3D,
    /// First mip in the Vulkan mip tail (`mips` or more: no tail).
    pub tail_first_lod: u32,
    /// Tail bytes per tail (a multiple of 64 KiB).
    pub tail_size: u64,
    /// Opaque offset of the first tail.
    pub tail_offset: u64,
    /// Opaque stride between layers' tails (unused with `single_tail`).
    pub tail_stride: u64,
    /// One tail for all layers (`SINGLE_MIPTAIL`).
    pub single_tail: bool,
}

/// One 64 KiB tile of a non-tail mip: `slot` binds it, `None` unbinds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageTile {
    /// Mip level (below `tail_first_lod`).
    pub mip: u32,
    /// Array layer.
    pub layer: u32,
    /// Tile column.
    pub x: u32,
    /// Tile row.
    pub y: u32,
    /// Memory page, or `None` to unbind.
    pub slot: Option<Slot>,
}

/// One 64 KiB page of a Vulkan mip tail (bound opaque): `slot` binds it, `None` unbinds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailPage {
    /// Array layer (ignored with `single_tail`).
    pub layer: u32,
    /// Page within the tail (below [`ResidentImage::tail_pages`]).
    pub page: u32,
    /// Memory page, or `None` to unbind.
    pub slot: Option<Slot>,
}

/// One texture slot.
pub struct ResidentImage {
    /// The image.
    pub image: vk::Image,
    /// Its view (all mips and layers), for push descriptors.
    pub view: vk::ImageView,
    /// Its shape.
    pub desc: TextureDesc,
    aspect: vk::ImageAspectFlags,
    memory: vk::DeviceMemory,
    sparse: Option<SparseLayout>,
}

const SPARSE: vk::ImageCreateFlags =
    vk::ImageCreateFlags::from_raw(vk::ImageCreateFlags::SPARSE_BINDING.as_raw() | vk::ImageCreateFlags::SPARSE_RESIDENCY.as_raw());

impl ResidentImage {
    /// Creates a slot; sparse-resident when `sparse` and the device allows it (see the module notes), else plain.
    /// Sparse tiles start unbound: bind every mip and tail page before the first copy into it.
    pub fn new(dev: &Device, desc: TextureDesc, sparse: bool) -> Result<Self> {
        let index = FORMATS.iter().position(|f| *f == desc.format).ok_or(Error::Invalid("texture format outside spec 12 §2"))?;
        let caps = dev.slice4.formats[index];
        let (max_dim, max_mips, max_layers) = caps.texture.ok_or(Error::Invalid("format not usable as a sampled transfer-dst texture"))?;
        if desc.width == 0 || desc.height == 0 || desc.width.max(desc.height) > max_dim || desc.mips == 0 || desc.layers == 0 {
            return Err(Error::Invalid("texture extent"));
        }
        let full_chain = 32 - desc.width.max(desc.height).leading_zeros();
        if desc.mips > full_chain.min(max_mips) || desc.layers > max_layers {
            return Err(Error::Invalid("texture mips or layers"));
        }
        let aspect = if desc.format == vk::Format::D32_SFLOAT { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        let s4 = &dev.slice4;
        // Spec 12 §8: D32 is never sparse (one plain image per slot).
        if sparse && desc.format != vk::Format::D32_SFLOAT && s4.sparse_residency_image2d && s4.sparse_standard_2d_block_shape && caps.sparse.is_some() {
            if let Some(image) = Self::create(dev, desc, aspect, true)? {
                return Ok(image);
            }
        }
        Self::create(dev, desc, aspect, false)?.ok_or(Error::Invalid("plain texture refused"))
    }

    /// Creates the image (and its memory when plain) and view; `Ok(None)` when a sparse image's requirements do not
    /// fit the page pool (the caller falls back to plain).
    fn create(dev: &Device, desc: TextureDesc, aspect: vk::ImageAspectFlags, sparse: bool) -> Result<Option<Self>> {
        let d = &dev.device;
        let info = vk::ImageCreateInfo::default()
            .flags(if sparse { SPARSE } else { vk::ImageCreateFlags::empty() })
            .image_type(vk::ImageType::TYPE_2D)
            .format(desc.format)
            .extent(vk::Extent3D { width: desc.width, height: desc.height, depth: 1 })
            .mip_levels(desc.mips)
            .array_layers(desc.layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(TEXTURE_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info (format, extent, mips, layers checked against the probed limits); destroyed below
        // on failure or by `destroy`.
        let image = unsafe { d.create_image(&info, None)? };
        let mut this = Self { image, view: vk::ImageView::null(), desc, aspect, memory: vk::DeviceMemory::null(), sparse: None };
        match this.back(dev, sparse) {
            Ok(true) => {}
            Ok(false) => {
                // SAFETY: nothing is bound or in use.
                unsafe { this.destroy(dev) };
                return Ok(None);
            }
            Err(e) => {
                // SAFETY: as above.
                unsafe { this.destroy(dev) };
                return Err(e);
            }
        }
        let view_info = this.view_info();
        // SAFETY: live image; valid view of all its subresources; destroyed by `destroy` (or by the caller on error).
        match unsafe { d.create_image_view(&view_info, None) } {
            Ok(v) => this.view = v,
            Err(e) => {
                // SAFETY: as above.
                unsafe { this.destroy(dev) };
                return Err(e.into());
            }
        }
        Ok(Some(this))
    }

    /// Sparse: reads the sparse layout (false when it does not fit 64 KiB pool slots). Plain: allocates and binds.
    fn back(&mut self, dev: &Device, sparse: bool) -> Result<bool> {
        let d = &dev.device;
        // SAFETY: live image.
        let req = unsafe { d.get_image_memory_requirements(self.image) };
        if sparse {
            if req.alignment != WINDOW_PAGE || req.memory_type_bits & (1 << dev.caps.window_type) == 0 {
                return Ok(false);
            }
            let q = vk::ImageSparseMemoryRequirementsInfo2::default().image(self.image);
            // SAFETY: live sparse image; `q` outlives the calls.
            let n = unsafe { d.get_image_sparse_memory_requirements2_len(&q) };
            let mut reqs = vec![vk::SparseImageMemoryRequirements2::default(); n];
            // SAFETY: as above; the slice is sized by the length query just before.
            unsafe { d.get_image_sparse_memory_requirements2(&q, &mut reqs) };
            // A metadata aspect must be bound before use and this binder never binds it: fall back to a plain image.
            if reqs.iter().any(|r| r.memory_requirements.format_properties.aspect_mask.contains(vk::ImageAspectFlags::METADATA)) {
                return Ok(false);
            }
            let Some(r) = reqs.iter().map(|r| r.memory_requirements).find(|r| r.format_properties.aspect_mask.contains(self.aspect)) else {
                return Ok(false);
            };
            let p = r.format_properties;
            let tail_ok = r.image_mip_tail_first_lod >= self.desc.mips || r.image_mip_tail_size % WINDOW_PAGE == 0;
            if p.flags.contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE) || !tail_ok || p.image_granularity.width == 0 || p.image_granularity.height == 0 {
                return Ok(false);
            }
            // [M] RTX 5070 (NVIDIA 621.47): a mip reported outside the tail although its texel extent is under one
            // sparse block (BC7 mip 328x255, BC5 852x255; 256x256 blocks) is sampled from other bytes than copies
            // write and read back. Such images stay plain.
            let g = p.image_granularity;
            if (0..r.image_mip_tail_first_lod.min(self.desc.mips)).map(|m| self.mip_extent(m)).any(|(w, h)| w < g.width || h < g.height) {
                return Ok(false);
            }
            self.sparse = Some(SparseLayout {
                granularity: p.image_granularity,
                tail_first_lod: r.image_mip_tail_first_lod,
                tail_size: r.image_mip_tail_size,
                tail_offset: r.image_mip_tail_offset,
                tail_stride: r.image_mip_tail_stride,
                single_tail: p.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL),
            });
            return Ok(true);
        }
        type F = vk::MemoryPropertyFlags;
        let ty = pick(&dev.memory, req.memory_type_bits, &[(F::DEVICE_LOCAL, F::HOST_VISIBLE), (F::DEVICE_LOCAL, F::empty())])
            .ok_or(Error::Invalid("no device-local memory type for a texture"))?;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(self.image);
        let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut dedicated);
        // SAFETY: valid allocate info; freed by `destroy`.
        self.memory = unsafe { d.allocate_memory(&info, None)? };
        // SAFETY: fresh image and memory of matching requirements.
        unsafe { d.bind_image_memory(self.image, self.memory, 0)? };
        Ok(true)
    }

    /// The view create info (all mips and layers): the `pView` of a descriptor-heap image descriptor.
    pub fn view_info(&self) -> vk::ImageViewCreateInfo<'static> {
        let ty = if self.desc.layers > 1 || self.desc.array_view { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        vk::ImageViewCreateInfo::default().image(self.image).view_type(ty).format(self.desc.format).subresource_range(self.subresource_range(0, self.desc.mips))
    }

    /// `DEPTH` for `D32_SFLOAT`, else `COLOR`.
    pub fn aspect(&self) -> vk::ImageAspectFlags {
        self.aspect
    }

    /// Mips `base .. base + count` of every layer.
    pub fn subresource_range(&self, base: u32, count: u32) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange { aspect_mask: self.aspect, base_mip_level: base, level_count: count, base_array_layer: 0, layer_count: self.desc.layers }
    }

    /// Texel extent of `mip` (Vulkan's: `max(1, dim >> mip)`).
    pub fn mip_extent(&self, mip: u32) -> (u32, u32) {
        ((self.desc.width >> mip).max(1), (self.desc.height >> mip).max(1))
    }

    /// The sparse layout; `None` for a plain image.
    pub fn sparse(&self) -> Option<&SparseLayout> {
        self.sparse.as_ref()
    }

    /// Tiles (columns, rows) of `mip` when it is a tiled (non-tail) mip of a sparse image.
    pub fn tiles(&self, mip: u32) -> Option<(u32, u32)> {
        let s = self.sparse.as_ref().filter(|s| mip < s.tail_first_lod.min(self.desc.mips))?;
        let (w, h) = self.mip_extent(mip);
        Some((w.div_ceil(s.granularity.width), h.div_ceil(s.granularity.height)))
    }

    /// 64 KiB pages per Vulkan mip tail (0 without a tail or for a plain image).
    pub fn tail_pages(&self) -> u32 {
        self.sparse.filter(|s| s.tail_first_lod < self.desc.mips).map_or(0, |s| (s.tail_size / WINDOW_PAGE) as u32)
    }

    /// Mip tails to bind: 1 with `single_tail`, else one per layer (0 without a tail).
    pub fn tails(&self) -> u32 {
        match self.sparse {
            Some(s) if s.tail_first_lod < self.desc.mips => {
                if s.single_tail {
                    1
                } else {
                    self.desc.layers
                }
            }
            _ => 0,
        }
    }

    /// The image bind of `tile` without memory (offset and extent in texels); `None` when outside the tiled mips.
    pub(crate) fn tile_bind(&self, tile: &ImageTile) -> Option<vk::SparseImageMemoryBind> {
        let g = self.sparse?.granularity;
        let (cols, rows) = self.tiles(tile.mip)?;
        if tile.x >= cols || tile.y >= rows || tile.layer >= self.desc.layers {
            return None;
        }
        let (w, h) = self.mip_extent(tile.mip);
        let (x, y) = (tile.x * g.width, tile.y * g.height);
        Some(vk::SparseImageMemoryBind {
            subresource: vk::ImageSubresource { aspect_mask: self.aspect, mip_level: tile.mip, array_layer: tile.layer },
            offset: vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
            extent: vk::Extent3D { width: g.width.min(w - x), height: g.height.min(h - y), depth: 1 },
            ..Default::default()
        })
    }

    /// The opaque `resourceOffset` of tail `page`; `None` when outside the tail.
    pub(crate) fn tail_offset(&self, page: &TailPage) -> Option<u64> {
        let s = self.sparse?;
        if page.page >= self.tail_pages() || page.layer >= self.desc.layers {
            return None;
        }
        let layer = if s.single_tail { 0 } else { u64::from(page.layer) * s.tail_stride };
        Some(s.tail_offset + layer + u64::from(page.page) * WINDOW_PAGE)
    }

    /// Destroys the view and image and frees a plain image's memory. Sparse pages stay owned by the pool.
    ///
    /// # Safety
    /// No pending GPU work or sparse bind may use the image; its pool slots are released by the caller.
    pub unsafe fn destroy(self, dev: &Device) {
        // SAFETY: guaranteed by the caller; null handles are ignored.
        unsafe {
            dev.device.destroy_image_view(self.view, None);
            dev.device.destroy_image(self.image, None);
            dev.device.free_memory(self.memory, None);
        }
    }
}
