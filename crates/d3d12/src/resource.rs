//! Heaps and resources: placement `W` and `H` (spec 19 D4).
//!
//! Every D3D12 heap is a reserved range of the Slice 6 guest window, so a buffer's `GetGPUVirtualAddress` is a guest
//! address. DEFAULT heaps are `W`: an `Xmem::map_device` view, bound in the sparse window at the next boundary,
//! GPU-only (`Map` is `E_INVALIDARG` [A] PC). UPLOAD and READBACK heaps are `H`: an `Xmem::map_host` view (private
//! pages at the guest address, no sparse binds, publish a no-op) imported as a `HostBuffer`; `Map` returns the guest
//! address itself and `Unmap` is a no-op (the import is host-coherent or refused). UPLOAD is GPU read-only and
//! READBACK a copy destination only [A] PC; a list that writes READBACK makes its writes visible to the host before its signal (`list.rs`, `Close`). Textures (2D, and 3D without attachment flags) are their own `VkImage` (GPU address 0), tracked by image id, and committed only: a placed texture is `E_INVALIDARG`.
//!
//! Struct layouts **[A]\*** from `d3d12.h` v1.619.5 (x64): `D3D12_HEAP_PROPERTIES` 20 bytes, `D3D12_HEAP_DESC` 48,
//! `D3D12_RESOURCE_DESC` 56.

use crate::com::{Com, E_INVALIDARG, E_OUTOFMEMORY, Guid, Hresult, IID_HEAP, IID_PAGEABLE, IID_RESOURCE, Interface, S_OK, child_iids};
use crate::queue::{Grave, bury};
use crate::rt::{HostPlace, Runtime, format, is_depth, lock};
use ash::vk;
use biscuit_gpu::host::HostBuffer;
use biscuit_gpu::{ResidentImage, TextureDesc, TextureSpec};
use biscuit_mem::page::PAGE_SIZE;
use std::ffi::c_void;
use biscuit_mem::timeline::{MAX_QUEUES, Point, QueueId, RetireAt};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// `D3D12_HEAP_TYPE` **[A]**.
const HEAP_DEFAULT: u32 = 1;
const HEAP_UPLOAD: u32 = 2;
pub(crate) const HEAP_READBACK: u32 = 3;
/// `D3D12_RESOURCE_DIMENSION` **[A]**.
const DIM_BUFFER: u32 = 1;
const DIM_TEX2D: u32 = 3;
const DIM_TEX3D: u32 = 4;
/// `D3D12_RESOURCE_FLAGS` **[A]**.
pub(crate) const ALLOW_RT: u32 = 1;
pub(crate) const ALLOW_DS: u32 = 2;
pub(crate) const ALLOW_UAV: u32 = 4;

/// `D3D12_HEAP_PROPERTIES`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HeapProps {
    /// `D3D12_HEAP_TYPE`.
    pub ty: u32,
    /// CPU page property.
    pub cpu: u32,
    /// Memory pool.
    pub pool: u32,
    /// Creation node mask.
    pub creation: u32,
    /// Visible node mask.
    pub visible: u32,
}

/// `D3D12_HEAP_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HeapDesc {
    /// Bytes.
    pub size: u64,
    /// Properties.
    pub props: HeapProps,
    /// Alignment.
    pub alignment: u64,
    /// `D3D12_HEAP_FLAGS`.
    pub flags: u32,
}

/// `D3D12_RESOURCE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ResDesc {
    /// `D3D12_RESOURCE_DIMENSION`.
    pub dimension: u32,
    /// Alignment.
    pub alignment: u64,
    /// Width (bytes for a buffer).
    pub width: u64,
    /// Height.
    pub height: u32,
    /// Depth or array size.
    pub depth: u16,
    /// Mip levels (0 = full chain, refused here).
    pub mips: u16,
    /// `DXGI_FORMAT`.
    pub format: u32,
    /// Sample count.
    pub samples: u32,
    /// Sample quality.
    pub quality: u32,
    /// `D3D12_TEXTURE_LAYOUT`.
    pub layout: u32,
    /// `D3D12_RESOURCE_FLAGS`.
    pub flags: u32,
}

const _: () = assert!(size_of::<HeapProps>() == 20 && size_of::<HeapDesc>() == 48 && size_of::<ResDesc>() == 56);

/// A placement: one reserved window range and its backing.
pub struct Place {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// Guest address.
    pub va: u64,
    /// Bytes (a multiple of 64 KiB).
    pub bytes: u64,
    /// `D3D12_HEAP_TYPE`.
    pub ty: u32,
    /// `H` backing: the imported buffer over the `Xmem::map_host` view at `va`.
    pub host: Option<(HostBuffer, Box<HostPlace>)>,
    /// `H` only: per queue id, the last submitted value that wrote the placement (READBACK copy destinations), the
    /// one cross-queue edge of an `H` range (spec 19 D4). Owner only.
    last_write: [AtomicU64; MAX_QUEUES],
}

impl Place {
    /// Reserves and maps a placement of `bytes` (rounded up to 64 KiB).
    pub fn new(rt: &Arc<Runtime>, ty: u32, bytes: u64) -> Result<Arc<Self>, Hresult> {
        if !matches!(ty, HEAP_DEFAULT | HEAP_UPLOAD | HEAP_READBACK) || bytes == 0 {
            return Err(E_INVALIDARG);
        }
        let bytes = bytes.checked_next_multiple_of(PAGE_SIZE).ok_or(E_INVALIDARG)?;
        let x = &rt.xmem;
        let va = x.reserve_placement(bytes).map_err(|_| E_OUTOFMEMORY)?;
        if ty == HEAP_DEFAULT {
            // `map_device` admits the heap's binds against the pool pages that are free beside every bind already
            // queued, Slice 6 views included (spec 19 X8): a heap whose binds could never be satisfied is refused here,
            // never left queued to defer every later bind. A refusal queued no bind.
            if x.map_device(va, bytes).is_err() {
                let _ = x.release_placement(va);
                return Err(E_OUTOFMEMORY);
            }
            rt.place_window(va, bytes);
            return Ok(Arc::new(Self { rt: rt.clone(), va, bytes, ty, host: None, last_write: Default::default() }));
        }
        // A refused `map_host` leaves the placeholder and no allocation; a refused import unmaps (freeing the pages).
        if x.map_host(va, bytes).is_err() {
            let _ = x.release_placement(va);
            return Err(E_OUTOFMEMORY);
        }
        // SAFETY: `[va, va + bytes)` is a committed read-write view of this process that stays mapped until the
        // placement is buried (destroy, then unmap), and is imported once.
        let buf = match unsafe { HostBuffer::import(&rt.dev, va as *mut u8, bytes) } {
            Ok(b) => b,
            Err(_) => {
                let _ = x.release_placement(va);
                return Err(E_OUTOFMEMORY);
            }
        };
        let place = Box::new(HostPlace { base: va, bytes, buffer: buf.buffer, bda: buf.bda });
        rt.place_host(&place);
        Ok(Arc::new(Self { rt: rt.clone(), va, bytes, ty, host: Some((buf, place)), last_write: Default::default() }))
    }

    /// Owner only: the points a new write of this placement waits for (write after write across queues).
    pub fn written(&self) -> RetireAt {
        let mut at = RetireAt::NOW;
        for (i, v) in self.last_write.iter().enumerate() {
            let value = v.load(Ordering::Acquire);
            if let (Some(queue), true) = (QueueId::new(i as u8), value != 0) {
                at = at.after(Point { queue, value });
            }
        }
        at
    }

    /// Owner only: a submission at `point` wrote this placement.
    pub fn wrote_at(&self, point: Point) {
        self.last_write[point.queue.index()].fetch_max(point.value, Ordering::AcqRel);
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        // The last holder is the owner's graveyard, after every submission that could read it retired.
        let x = &self.rt.xmem;
        self.rt.unplace(self.va, self.bytes);
        if let Some((buf, place)) = self.host.take() {
            // SAFETY: no pending GPU work uses it (graveyard contract). Destroyed before the view goes.
            unsafe { buf.destroy(&self.rt.dev) };
            // A concurrent `Runtime::host` may still hold the page value naming this record.
            lock(&self.rt.retired_hosts).push(place);
        }
        // `W`: queues the unbinds of whatever view is there now (the device view, or a Slice 6 view the guest mapped
        // in its place); a range the guest already unmapped queued its unbinds then. Nothing is charged to the heap
        // itself: the pool pages count as free again when the owner has them back (spec 19 X8). `H`: unmaps the view
        // and frees its private pages.
        let _ = x.release_placement(self.va);
    }
}

/// `ID3D12Heap`.
pub struct HeapObj {
    /// Its placement.
    pub place: Arc<Place>,
    desc: HeapDesc,
}

impl Interface for HeapObj {
    const NAME: &'static str = "ID3D12Heap";
    const TRAP: usize = 9;
    const IIDS: &'static [Guid] = child_iids!(IID_PAGEABLE, IID_HEAP);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        crate::com::build::<Self, 9>(&V, 9, &[(8, heap_get_desc as *const () as usize)])
    }
    fn last_release(obj: Box<Com<Self>>) {
        let rt = obj.body.place.rt.clone();
        bury(&rt, Grave::Place(obj.body.place.clone()));
    }
}

unsafe extern "system" fn heap_get_desc(this: *mut c_void, out: *mut HeapDesc) -> *mut HeapDesc {
    // SAFETY: COM contract.
    if let (Some(h), false) = (unsafe { Com::<HeapObj>::from(this) }, out.is_null()) {
        // SAFETY: `out` is writable.
        unsafe { *out = h.body.desc };
    }
    out
}

/// `CreateHeap` body.
pub fn create_heap(rt: &Arc<Runtime>, desc: &HeapDesc) -> Result<*mut c_void, Hresult> {
    let place = Place::new(rt, desc.props.ty, desc.size)?;
    Ok(Com::create(HeapObj { place, desc: *desc }))
}

/// A texture's image and tracking id.
pub struct Texture {
    /// The image (kept in `GENERAL` for its whole life).
    pub image: ResidentImage,
    /// Image id in the family map.
    pub id: u32,
    /// Extent of mip 0.
    pub extent: vk::Extent2D,
    /// Owner only: the `UNDEFINED -> GENERAL` transition was recorded.
    pub initialized: AtomicBool,
}

/// What a resource is.
pub enum ResKind {
    /// A buffer at `Res::va`.
    Buffer,
    /// A texture.
    Texture(Box<Texture>),
}

/// `ID3D12Resource`.
pub struct Res {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// The placement it lives in (buffers), kept alive by the resource.
    pub place: Option<Arc<Place>>,
    /// Guest address (0 for textures).
    pub va: u64,
    /// Bytes (buffers).
    pub bytes: u64,
    /// Kind.
    pub kind: ResKind,
    /// The description it was created with.
    pub desc: ResDesc,
    /// `D3D12_HEAP_TYPE` of its heap.
    pub heap_type: u32,
}

impl Res {
    /// The texture, if this is one.
    pub fn texture(&self) -> Option<&Texture> {
        match &self.kind {
            ResKind::Texture(t) => Some(&**t),
            ResKind::Buffer => None,
        }
    }
}

impl Interface for Res {
    const NAME: &'static str = "ID3D12Resource";
    const TRAP: usize = 4;
    const IIDS: &'static [Guid] = child_iids!(IID_PAGEABLE, IID_RESOURCE);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        crate::com::build::<Self, 4>(&V, 15, &[(8, map as *const () as usize), (9, unmap as *const () as usize), (10, get_desc as *const () as usize), (11, gpu_va as *const () as usize)])
    }
    fn last_release(obj: Box<Com<Self>>) {
        let rt = obj.body.rt.clone();
        bury(&rt, Grave::Resource(obj));
    }
}

unsafe extern "system" fn map(this: *mut c_void, sub: u32, _read: *const c_void, out: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(r) = (unsafe { Com::<Res>::from(this) }) else { return E_INVALIDARG };
    let r = &r.body;
    if sub != 0 || !matches!(r.heap_type, HEAP_UPLOAD | HEAP_READBACK) || r.texture().is_some() {
        return E_INVALIDARG;
    }
    if !out.is_null() {
        // SAFETY: `out` is writable (COM contract); the guest address is the host address of the mapped view.
        unsafe { *out = r.va as *mut c_void };
    }
    S_OK
}

unsafe extern "system" fn unmap(_this: *mut c_void, _sub: u32, _written: *const c_void) {}

unsafe extern "system" fn get_desc(this: *mut c_void, out: *mut ResDesc) -> *mut ResDesc {
    // SAFETY: COM contract.
    if let (Some(r), false) = (unsafe { Com::<Res>::from(this) }, out.is_null()) {
        // SAFETY: `out` is writable.
        unsafe { *out = r.body.desc };
    }
    out
}

unsafe extern "system" fn gpu_va(this: *mut c_void) -> u64 {
    // SAFETY: COM contract.
    unsafe { Com::<Res>::from(this) }.map_or(0, |r| r.body.va)
}

fn texture(rt: &Arc<Runtime>, d: &ResDesc) -> Result<Texture, Hresult> {
    let fmt = format(d.format).ok_or(E_INVALIDARG)?;
    let target = d.flags & (ALLOW_RT | ALLOW_DS) != 0;
    // A volume is sampled or written by shaders and copies; it is never an attachment here.
    let volume = d.dimension == DIM_TEX3D;
    if (!volume && d.depth != 1) || (volume && target) || d.depth == 0 || d.mips == 0 || d.samples != 1 || d.height == 0 || d.width == 0 || (target && d.mips != 1) {
        return Err(E_INVALIDARG);
    }
    if (d.flags & ALLOW_DS != 0) != is_depth(fmt) {
        return Err(E_INVALIDARG);
    }
    let width = u32::try_from(d.width).map_err(|_| E_INVALIDARG)?;
    let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    if d.flags & ALLOW_RT != 0 {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if d.flags & ALLOW_DS != 0 {
        usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if d.flags & ALLOW_UAV != 0 {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    let desc = TextureDesc { format: fmt, width, height: d.height, mips: u32::from(d.mips), layers: 1, array_view: false };
    let id = lock(&rt.owner).take_image_id().ok_or(E_OUTOFMEMORY)?;
    let spec = TextureSpec::from(desc).usage(usage);
    match ResidentImage::new_with_spec(&rt.dev, None, if volume { spec.volume(u32::from(d.depth)) } else { spec }) {
        Ok(image) => Ok(Texture { image, id, extent: vk::Extent2D { width, height: d.height }, initialized: AtomicBool::new(false) }),
        Err(_) => {
            lock(&rt.owner).free_image_id(id);
            Err(E_OUTOFMEMORY)
        }
    }
}

/// Creates a resource of `d` in heap type `heap_type`: a buffer in `place` at `offset` (or a committed placement
/// when `place` is `None`), or a texture.
pub fn create(rt: &Arc<Runtime>, heap_type: u32, place: Option<Arc<Place>>, offset: u64, d: &ResDesc) -> Result<*mut c_void, Hresult> {
    match d.dimension {
        DIM_BUFFER => {
            if d.width == 0 || d.height != 1 || d.depth != 1 || d.mips != 1 || d.format != 0 {
                return Err(E_INVALIDARG);
            }
            let place = match place {
                Some(p) => {
                    if offset % PAGE_SIZE != 0 || offset.checked_add(d.width).is_none_or(|e| e > p.bytes) {
                        return Err(E_INVALIDARG);
                    }
                    p
                }
                None => Place::new(rt, heap_type, d.width)?,
            };
            let (va, heap_type) = (place.va + offset, place.ty);
            Ok(Com::create(Res { rt: rt.clone(), place: Some(place), va, bytes: d.width, kind: ResKind::Buffer, desc: *d, heap_type }))
        }
        // A placed texture would need its image bound over the heap's pages (the overlap semantics of placed
        // resources); a separate image is not that, so only committed textures exist until then.
        DIM_TEX2D | DIM_TEX3D if heap_type == HEAP_DEFAULT && place.is_none() => {
            let t = texture(rt, d)?;
            Ok(Com::create(Res { rt: rt.clone(), place, va: 0, bytes: 0, kind: ResKind::Texture(Box::new(t)), desc: *d, heap_type }))
        }
        _ => Err(E_INVALIDARG),
    }
}

/// `GetResourceAllocationInfo`-free sizing used by `CreatePlacedResource`: the heap of `heap` and its type.
///
/// # Safety
/// `heap` is null or a live `ID3D12Heap` of this frontend.
pub unsafe fn heap_place(heap: *mut c_void) -> Option<Arc<Place>> {
    // SAFETY: caller contract.
    unsafe { Com::<HeapObj>::from(heap) }.map(|h| h.body.place.clone())
}
