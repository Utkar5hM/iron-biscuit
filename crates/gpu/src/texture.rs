//! Texture slots (spec 12 §8): one 2D / 2D-array image of a spec 12 §2 format, copied into and then sampled, and
//! (Slice 4.5, audit P1-7) general plain images described by a [`TextureSpec`]: render targets, depth/stencil,
//! storage, cube, 3D, MSAA and mutable-format images of any format the device accepts.
//!
//! - **Sparse-resident** when asked and the device allows it: `sparseResidencyImage2D`, the standard 2D block shape,
//!   the format's sparse support (`ImageCaps::formats`), a 64 KiB sparse block and the slab type in the image's
//!   `memoryTypeBits`. Tiles are `PagePool` slots bound by [`crate::SparseBinder::bind_image`] on the bind timeline
//!   (I2); the Vulkan mip tail is bound opaque, page by page. Sparse requirements come from the created image
//!   (`vkGetImageSparseMemoryRequirements2`), never `vkGetDeviceImageSparseMemoryRequirements` (crashes the RDNA2
//!   iGPU driver 25.10.30.02 [M]).
//! - **Plain** otherwise (D32 on the iGPU, sparse not asked or not allowed): one dedicated device-local allocation
//!   ([`ResidentImage::new`]), or a range of a shared slab ([`ResidentImage::new_in`], [`crate::ImageAllocator`]) so
//!   thousands of textures stay far below `maxMemoryAllocationCount`. Destroy a slab-backed image with
//!   [`ResidentImage::destroy_in`].
//!
//! Both have the same view and lifecycle; `destroy` after the last sampling point retired. The Vulkan sparse mip tail
//! (host image memory) is unrelated to the GFX10 tail of the guest layout (spec 12 §3 E4).

use crate::alloc::{ImageAlloc, ImageAllocator};
use crate::caps::pick;
use crate::device::{Device, Error, Result};
use crate::image_caps::{FORMATS, TEXTURE_USAGE};
use crate::memory::WINDOW_PAGE;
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
    /// One of [`FORMATS`] (any format through [`TextureSpec`]).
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

/// A general image: a [`TextureDesc`] plus usage, sample count, dimensionality and create flags. Built with
/// [`TextureSpec::from`] (the spec 12 texture defaults) and the builder methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureSpec {
    /// Format, extent of mip 0, mips, layers and the `array_view` choice.
    pub desc: TextureDesc,
    /// Image usage (default [`TEXTURE_USAGE`]).
    pub usage: vk::ImageUsageFlags,
    /// Sample count (default 1; above 1 needs one mip and a 2D image).
    pub samples: vk::SampleCountFlags,
    /// `TYPE_2D` (default) or `TYPE_3D`.
    pub image_type: vk::ImageType,
    /// Cube-compatible (2D, square, layers a multiple of 6); viewed as `CUBE` / `CUBE_ARRAY`.
    pub cube: bool,
    /// Depth of mip 0 (3D images; 1 otherwise).
    pub depth: u32,
    /// `MUTABLE_FORMAT`: views may reinterpret the format (same compatibility class).
    pub mutable_format: bool,
}

impl From<TextureDesc> for TextureSpec {
    fn from(desc: TextureDesc) -> Self {
        Self { desc, usage: TEXTURE_USAGE, samples: vk::SampleCountFlags::TYPE_1, image_type: vk::ImageType::TYPE_2D, cube: false, depth: 1, mutable_format: false }
    }
}

impl TextureSpec {
    /// With `usage`.
    pub fn usage(mut self, usage: vk::ImageUsageFlags) -> Self {
        self.usage = usage;
        self
    }

    /// With `samples`.
    pub fn samples(mut self, samples: vk::SampleCountFlags) -> Self {
        self.samples = samples;
        self
    }

    /// A 3D image of `depth` slices (one layer).
    pub fn volume(mut self, depth: u32) -> Self {
        self.image_type = vk::ImageType::TYPE_3D;
        self.depth = depth;
        self
    }

    /// Cube-compatible.
    pub fn cube(mut self, cube: bool) -> Self {
        self.cube = cube;
        self
    }

    /// `MUTABLE_FORMAT`.
    pub fn mutable_format(mut self, mutable: bool) -> Self {
        self.mutable_format = mutable;
        self
    }

    fn flags(&self) -> vk::ImageCreateFlags {
        let mut f = vk::ImageCreateFlags::empty();
        if self.cube {
            f |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if self.mutable_format {
            f |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        f
    }

    /// Shape rules of `VkImageCreateInfo`'s valid usage (Vulkan 1.4 §12.3 [A]), checked before any device query.
    fn check_shape(&self) -> Result<()> {
        let d = &self.desc;
        let volume = self.image_type == vk::ImageType::TYPE_3D;
        let single = self.samples == vk::SampleCountFlags::TYPE_1;
        if self.image_type != vk::ImageType::TYPE_2D && !volume {
            return Err(Error::Invalid("image type must be 2D or 3D"));
        }
        if d.width == 0 || d.height == 0 || self.depth == 0 || d.mips == 0 || d.layers == 0 || self.usage.is_empty() {
            return Err(Error::Invalid("texture extent, mips, layers or usage empty"));
        }
        let samples = self.samples.as_raw();
        if !samples.is_power_of_two() || samples > vk::SampleCountFlags::TYPE_64.as_raw() {
            return Err(Error::Invalid("sample count must be exactly one of 1, 2, 4, 8, 16, 32 or 64"));
        }
        if (volume && (d.layers != 1 || self.cube || !single)) || (!volume && self.depth != 1) {
            return Err(Error::Invalid("3D images have one layer, one sample and no cube; 2D images have depth 1"));
        }
        if self.cube && (d.width != d.height || d.layers % 6 != 0) {
            return Err(Error::Invalid("cube images are square with a multiple of 6 layers"));
        }
        if !single && (d.mips != 1 || self.cube) {
            return Err(Error::Invalid("multisampled images have one mip and are not cube-compatible"));
        }
        let largest = d.width.max(d.height).max(self.depth);
        if d.mips > 32 - largest.leading_zeros() {
            return Err(Error::Invalid("texture mips beyond the full chain"));
        }
        Ok(())
    }

    /// Logical-device features the shape needs (Vulkan 1.4 [A]), given what [`Device`] enabled
    /// ([`crate::ImageCaps`]): the `CUBE_ARRAY` view of a cube with more than 6 layers needs `imageCubeArray`
    /// (VUID-VkImageViewCreateInfo-viewType-01004); a multisampled storage image `shaderStorageImageMultisample`
    /// (VUID-VkImageCreateInfo-usage-00968). Physical-device format queries do not check either.
    fn check_features(&self, image_cube_array: bool, storage_multisample: bool) -> Result<()> {
        if self.cube && self.desc.layers > 6 && !image_cube_array {
            return Err(Error::Invalid("cube array views need the imageCubeArray feature"));
        }
        if self.samples != vk::SampleCountFlags::TYPE_1 && self.usage.contains(vk::ImageUsageFlags::STORAGE) && !storage_multisample {
            return Err(Error::Invalid("multisampled storage images need the shaderStorageImageMultisample feature"));
        }
        Ok(())
    }
}

/// Aspects of `format`: (every aspect, for barriers and copies; the aspect a sampled view reads).
fn aspects(format: vk::Format) -> (vk::ImageAspectFlags, vk::ImageAspectFlags) {
    type F = vk::Format;
    type A = vk::ImageAspectFlags;
    match format {
        F::D16_UNORM | F::X8_D24_UNORM_PACK32 | F::D32_SFLOAT => (A::DEPTH, A::DEPTH),
        F::S8_UINT => (A::STENCIL, A::STENCIL),
        F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => (A::DEPTH | A::STENCIL, A::DEPTH),
        _ => (A::COLOR, A::COLOR),
    }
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
    /// A cube image's `2D_ARRAY` view of all faces, mips and layers (spec 15 §3: `image_load` / `image_store` /
    /// `image_get_resinfo` on a cube bind a `D2Array` view of the same T#, `OpImageFetch` forbids `Dim Cube`). Null for
    /// every other shape.
    pub layer_view: vk::ImageView,
    /// Its shape.
    pub desc: TextureDesc,
    spec: TextureSpec,
    aspect: vk::ImageAspectFlags,
    view_aspect: vk::ImageAspectFlags,
    memory: vk::DeviceMemory,
    pooled: Option<ImageAlloc>,
    sparse: Option<SparseLayout>,
}

const SPARSE: vk::ImageCreateFlags =
    vk::ImageCreateFlags::from_raw(vk::ImageCreateFlags::SPARSE_BINDING.as_raw() | vk::ImageCreateFlags::SPARSE_RESIDENCY.as_raw());

impl ResidentImage {
    /// Creates a slot; sparse-resident when `sparse` and the device allows it (see the module notes), else plain
    /// with a dedicated allocation. Sparse tiles start unbound: bind every mip and tail page before the first copy.
    pub fn new(dev: &Device, desc: TextureDesc, sparse: bool) -> Result<Self> {
        Self::texture(dev, None, desc, sparse)
    }

    /// As [`ResidentImage::new`], but a plain image takes a range of one of `alloc`'s slabs instead of its own
    /// allocation. Destroy it with [`ResidentImage::destroy_in`] on the same allocator.
    pub fn new_in(dev: &Device, alloc: &mut ImageAllocator, desc: TextureDesc, sparse: bool) -> Result<Self> {
        Self::texture(dev, Some(alloc), desc, sparse)
    }

    fn texture(dev: &Device, alloc: Option<&mut ImageAllocator>, desc: TextureDesc, sparse: bool) -> Result<Self> {
        let index = FORMATS.iter().position(|f| *f == desc.format).ok_or(Error::Invalid("texture format outside spec 12 §2"))?;
        let caps = dev.image_caps.formats[index];
        let (max_dim, max_mips, max_layers) = caps.texture.ok_or(Error::Invalid("format not usable as a sampled transfer-dst texture"))?;
        if desc.width == 0 || desc.height == 0 || desc.width.max(desc.height) > max_dim || desc.mips == 0 || desc.layers == 0 {
            return Err(Error::Invalid("texture extent"));
        }
        let full_chain = 32 - desc.width.max(desc.height).leading_zeros();
        if desc.mips > full_chain.min(max_mips) || desc.layers > max_layers {
            return Err(Error::Invalid("texture mips or layers"));
        }
        let spec = TextureSpec::from(desc);
        let ic = &dev.image_caps;
        // Spec 12 §8: D32 is never sparse (one plain image per slot).
        if sparse && desc.format != vk::Format::D32_SFLOAT && ic.sparse_residency_image2d && ic.sparse_standard_2d_block_shape && caps.sparse.is_some() {
            if let Some(image) = Self::create(dev, None, spec, true)? {
                return Ok(image);
            }
        }
        Self::create(dev, alloc, spec, false)?.ok_or(Error::Invalid("plain texture refused"))
    }

    /// A plain image of any shape `spec` describes (render target, depth/stencil, storage, cube, 3D, MSAA, mutable
    /// format), validated with `vkGetPhysicalDeviceImageFormatProperties2` for exactly that shape. Memory comes from
    /// `alloc` when given (destroy with [`ResidentImage::destroy_in`]), else a dedicated allocation. Never sparse.
    pub fn new_with_spec(dev: &Device, alloc: Option<&mut ImageAllocator>, spec: TextureSpec) -> Result<Self> {
        spec.check_shape()?;
        spec.check_features(dev.image_caps.image_cube_array, dev.image_caps.shader_storage_image_multisample)?;
        let d = &spec.desc;
        let info = vk::PhysicalDeviceImageFormatInfo2::default().format(d.format).ty(spec.image_type).tiling(vk::ImageTiling::OPTIMAL).usage(spec.usage).flags(spec.flags());
        let mut out = vk::ImageFormatProperties2::default();
        // SAFETY: `physical` came from `instance`; `info` and `out` outlive the call.
        unsafe { dev.instance.get_physical_device_image_format_properties2(dev.physical, &info, &mut out) }.map_err(|_| Error::Invalid("image shape refused by the device"))?;
        let p = out.image_format_properties;
        let e = p.max_extent;
        let over = d.width > e.width || d.height > e.height || spec.depth > e.depth || d.mips > p.max_mip_levels || d.layers > p.max_array_layers;
        if over || !p.sample_counts.contains(spec.samples) {
            return Err(Error::Invalid("image extent, mips, layers or samples above the device limits"));
        }
        Self::create(dev, alloc, spec, false)?.ok_or(Error::Invalid("plain image refused"))
    }

    /// Creates the image (and its memory when plain: from `alloc` when given) and view; `Ok(None)` when a sparse
    /// image's requirements do not fit the page pool (the caller falls back to plain).
    fn create(dev: &Device, alloc: Option<&mut ImageAllocator>, spec: TextureSpec, sparse: bool) -> Result<Option<Self>> {
        let d = &dev.device;
        let desc = spec.desc;
        let info = vk::ImageCreateInfo::default()
            .flags(if sparse { SPARSE | spec.flags() } else { spec.flags() })
            .image_type(spec.image_type)
            .format(desc.format)
            .extent(vk::Extent3D { width: desc.width, height: desc.height, depth: spec.depth })
            .mip_levels(desc.mips)
            .array_layers(desc.layers)
            .samples(spec.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(spec.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create info (format, extent, mips, layers and samples checked against the probed limits);
        // destroyed below on failure or by `destroy`.
        let image = unsafe { d.create_image(&info, None)? };
        let (aspect, view_aspect) = aspects(desc.format);
        let mut this = Self { image, view: vk::ImageView::null(), layer_view: vk::ImageView::null(), desc, spec, aspect, view_aspect, memory: vk::DeviceMemory::null(), pooled: None, sparse: None };
        let mut alloc = alloc;
        let backed = match alloc.as_deref_mut() {
            // SAFETY: `image` was just created on `dev` and nothing is bound to it yet.
            Some(a) if !sparse => unsafe { a.bind_image(dev, image) }.map(|p| this.pooled = Some(p)).map(|()| true),
            _ => this.back(dev, sparse),
        };
        match backed {
            Ok(true) => {}
            Ok(false) => {
                // SAFETY: nothing is bound or in use.
                unsafe { this.destroy(dev) };
                return Ok(None);
            }
            Err(e) => {
                // SAFETY: as above (a failed slab bind returned its own range).
                unsafe { this.destroy(dev) };
                return Err(e);
            }
        }
        let view_info = this.view_info();
        // SAFETY: live image; valid views of all its subresources (a cube image is 2D with layers % 6 == 0, so a
        // `2D_ARRAY` view of it is valid); destroyed by `destroy` (or by the caller on error).
        let views = unsafe {
            d.create_image_view(&view_info, None).map(|v| this.view = v).and_then(|()| match this.layer_view_info() {
                Some(info) => d.create_image_view(&info, None).map(|v| this.layer_view = v),
                None => Ok(()),
            })
        };
        match views {
            Ok(()) => {}
            Err(e) => {
                // SAFETY: as above; a slab range goes back to the allocator that placed it.
                unsafe {
                    match alloc {
                        Some(a) => this.destroy_in(dev, a),
                        None => this.destroy(dev),
                    }
                }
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

    /// The view create info (all mips and layers): the `pView` of a descriptor-heap image descriptor. Depth/stencil
    /// formats view the depth aspect.
    pub fn view_info(&self) -> vk::ImageViewCreateInfo<'static> {
        type T = vk::ImageViewType;
        let array = self.desc.layers > 1 || self.desc.array_view;
        let ty = match (self.spec.image_type, self.spec.cube) {
            (vk::ImageType::TYPE_3D, _) => T::TYPE_3D,
            (_, true) if self.desc.layers > 6 => T::CUBE_ARRAY,
            (_, true) => T::CUBE,
            _ if array => T::TYPE_2D_ARRAY,
            _ => T::TYPE_2D,
        };
        let range = vk::ImageSubresourceRange { aspect_mask: self.view_aspect, ..self.subresource_range(0, self.desc.mips) };
        vk::ImageViewCreateInfo::default().image(self.image).view_type(ty).format(self.desc.format).subresource_range(range)
    }

    /// The `2D_ARRAY` view create info of a cube image (all mips, every face of every cube as a layer); `None` for any
    /// other shape. The `pView` of the `D2Array` descriptor that cube loads, stores and `resinfo` use.
    pub fn layer_view_info(&self) -> Option<vk::ImageViewCreateInfo<'static>> {
        (self.spec.cube && self.spec.image_type == vk::ImageType::TYPE_2D).then(|| self.view_info().view_type(vk::ImageViewType::TYPE_2D_ARRAY))
    }

    /// Every aspect of the format: `DEPTH` (and `STENCIL`) for depth formats, else `COLOR`.
    pub fn aspect(&self) -> vk::ImageAspectFlags {
        self.aspect
    }

    /// The full shape (usage, samples, type, flags).
    pub fn spec(&self) -> &TextureSpec {
        &self.spec
    }

    /// The slab range of a slab-backed plain image.
    pub fn pooled(&self) -> Option<&ImageAlloc> {
        self.pooled.as_ref()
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

    /// Destroys the view and image and frees a dedicated plain image's memory. Sparse pages stay owned by the pool.
    /// A slab-backed image goes through [`ResidentImage::destroy_in`]; here its range stays reserved until the
    /// allocator is destroyed (slab memory is never freed by an image).
    ///
    /// # Safety
    /// No pending GPU work or sparse bind may use the image; its pool slots are released by the caller.
    pub unsafe fn destroy(self, dev: &Device) {
        // SAFETY: guaranteed by the caller; null handles are ignored; `memory` is null for slab-backed images.
        unsafe {
            dev.device.destroy_image_view(self.layer_view, None);
            dev.device.destroy_image_view(self.view, None);
            dev.device.destroy_image(self.image, None);
            dev.device.free_memory(self.memory, None);
        }
    }

    /// As [`ResidentImage::destroy`], returning a slab-backed image's range to `alloc`.
    ///
    /// # Safety
    /// As [`ResidentImage::destroy`]; `alloc` is the allocator that placed the image (when slab-backed).
    pub unsafe fn destroy_in(self, dev: &Device, alloc: &mut ImageAllocator) {
        let pooled = self.pooled;
        // SAFETY: caller contract.
        unsafe { self.destroy(dev) };
        if let Some(p) = pooled {
            // SAFETY: the image occupying the range is destroyed and idle (caller contract); freed once.
            unsafe { alloc.free(dev, p) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(layers: u32) -> TextureSpec {
        TextureSpec::from(TextureDesc { format: vk::Format::R8G8B8A8_UNORM, width: 64, height: 64, mips: 1, layers, array_view: false })
    }

    /// A sample mask is exactly one supported count bit; a cube array view and a multisampled storage image need the
    /// logical-device features `Device` enabled, whatever the physical-device format query says.
    #[test]
    fn sample_masks_and_enabled_features() {
        type S = vk::SampleCountFlags;
        for bad in [S::empty(), S::TYPE_1 | S::TYPE_4, S::from_raw(0x80)] {
            assert!(spec(1).samples(bad).check_shape().is_err(), "{bad:?}");
        }
        assert!(spec(1).samples(S::TYPE_4).check_shape().is_ok());
        let cube_array = spec(12).cube(true);
        assert!(cube_array.check_shape().is_ok());
        assert!(cube_array.check_features(false, true).is_err() && cube_array.check_features(true, false).is_ok());
        assert!(spec(6).cube(true).check_features(false, false).is_ok(), "one cube is a CUBE view");
        let ms_storage = spec(1).samples(S::TYPE_4).usage(vk::ImageUsageFlags::STORAGE);
        assert!(ms_storage.check_features(true, false).is_err() && ms_storage.check_features(false, true).is_ok());
        assert!(spec(1).usage(vk::ImageUsageFlags::STORAGE).check_features(false, false).is_ok(), "single-sample storage");
    }
}
