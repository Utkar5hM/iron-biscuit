//! `ID3D12Device` (spec 19 C2): object creation and descriptor views.
//!
//! Slot order **[A]\*** from `d3d12.h` in MIT `DirectX-Headers` v1.619.5 (`ee479f0`): `IUnknown` 0-2, `ID3D12Object`
//! 3-6, `GetNodeCount` 7, then `CreateCommandQueue` 8 through `GetAdapterLuid` 43. View description layouts are the
//! x64 `D3D12_*_VIEW_DESC` structs of the same header. Every slot not listed in [`Device`]'s vtable is a trap.

use crate::com::{Com, E_INVALIDARG, Guid, Hresult, IID_DEVICE, IID_IUNKNOWN, IID_OBJECT, Interface, hand_out};
use crate::descriptors::{self, Desc, INCREMENT};
use crate::list::{Allocator, List, create_allocator, create_list};
use crate::pso::{ComputePsoDesc, GraphicsPsoDesc, Pso, RootSig, create_compute, create_graphics, create_root};
use crate::queue::{Queue, create_queue, list_type};
use crate::resource::{self, ALLOW_DS, ALLOW_RT, ALLOW_UAV, HeapDesc, HeapObj, HeapProps, Res, ResDesc};
use crate::rt::{Runtime, Stats, format, texel_bytes};
use crate::sync::{Fence, create_fence};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

/// `D3D12_SRV_DIMENSION` / `D3D12_UAV_DIMENSION` **[A]**: BUFFER 1, TEXTURE2D 4; `D3D12_DSV_DIMENSION_TEXTURE2D` 3,
/// `D3D12_RTV_DIMENSION_TEXTURE2D` 4.
const DIM_BUFFER: u32 = 1;
const DIM_TEX2D: u32 = 4;
const DSV_TEX2D: u32 = 3;
/// `DXGI_FORMAT_R32_TYPELESS` with `D3D12_BUFFER_SRV_FLAG_RAW` / `D3D12_BUFFER_UAV_FLAG_RAW` (both 1) **[A]**.
const R32_TYPELESS: u32 = 39;
const RAW: u32 = 1;

/// `ID3D12Device`.
pub struct Device {
    /// The runtime.
    pub rt: Arc<Runtime>,
}

impl Interface for Device {
    const NAME: &'static str = "ID3D12Device";
    const TRAP: usize = 0;
    const IIDS: &'static [Guid] = &[IID_IUNKNOWN, IID_OBJECT, IID_DEVICE];
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        let set: [(usize, usize); 19] = [
            (8, create_command_queue as *const () as usize),
            (9, create_command_allocator as *const () as usize),
            (10, create_graphics_pso as *const () as usize),
            (11, create_compute_pso as *const () as usize),
            (12, create_command_list as *const () as usize),
            (14, create_descriptor_heap as *const () as usize),
            (15, increment_size as *const () as usize),
            (16, create_root_signature as *const () as usize),
            (17, create_cbv as *const () as usize),
            (18, create_srv as *const () as usize),
            (19, create_uav as *const () as usize),
            (20, create_rtv as *const () as usize),
            (21, create_dsv as *const () as usize),
            (22, create_sampler as *const () as usize),
            (24, copy_descriptors_simple as *const () as usize),
            (27, create_committed as *const () as usize),
            (28, create_heap as *const () as usize),
            (29, create_placed as *const () as usize),
            (36, create_fence_slot as *const () as usize),
        ];
        crate::com::build::<Self, 0>(&V, 44, &set)
    }
}

/// The device behind `this`.
///
/// # Safety
/// COM contract.
unsafe fn dev<'a>(this: *mut c_void) -> Option<&'a Arc<Runtime>> {
    // SAFETY: caller contract.
    unsafe { Com::<Device>::from(this) }.map(|d| &d.body.rt)
}

/// Hands out a created object, or returns the creation error (null `ppv`: `S_FALSE` after the checks, as on PC).
///
/// # Safety
/// `riid` is null or a GUID; `out` is null or writable.
unsafe fn out<T: Interface>(r: Result<*mut c_void, Hresult>, riid: *const Guid, out: *mut *mut c_void) -> Hresult {
    match r {
        // SAFETY: caller contract.
        Ok(obj) => unsafe { hand_out::<T>(obj, riid, out) },
        Err(hr) => {
            if !out.is_null() {
                // SAFETY: caller contract.
                unsafe { *out = std::ptr::null_mut() };
            }
            hr
        }
    }
}

unsafe extern "system" fn create_command_queue(this: *mut c_void, desc: *const [u32; 4], riid: *const Guid, ppv: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let (Some(rt), false) = (unsafe { dev(this) }, desc.is_null()) else { return E_INVALIDARG };
    // SAFETY: a readable `D3D12_COMMAND_QUEUE_DESC` (16 bytes).
    let r = create_queue(rt, unsafe { *desc });
    // SAFETY: COM contract.
    unsafe { out::<Queue>(r, riid, ppv) }
}

unsafe extern "system" fn create_command_allocator(this: *mut c_void, ty: u32, riid: *const Guid, ppv: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return E_INVALIDARG };
    let r = list_type(ty).ok_or(E_INVALIDARG).and_then(|k| create_allocator(rt, k));
    // SAFETY: COM contract.
    unsafe { out::<Allocator>(r, riid, ppv) }
}

unsafe extern "system" fn create_graphics_pso(this: *mut c_void, desc: *const GraphicsPsoDesc, riid: *const Guid, ppv: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let (Some(rt), false) = (unsafe { dev(this) }, desc.is_null()) else { return E_INVALIDARG };
    // SAFETY: a readable description whose pointers follow the PC contract.
    let r = unsafe { create_graphics(rt, &*desc) };
    // SAFETY: COM contract.
    unsafe { out::<Pso>(r, riid, ppv) }
}

unsafe extern "system" fn create_compute_pso(this: *mut c_void, desc: *const ComputePsoDesc, riid: *const Guid, ppv: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let (Some(rt), false) = (unsafe { dev(this) }, desc.is_null()) else { return E_INVALIDARG };
    // SAFETY: as above.
    let r = unsafe { create_compute(rt, &*desc) };
    // SAFETY: COM contract.
    unsafe { out::<Pso>(r, riid, ppv) }
}

unsafe extern "system" fn create_command_list(
    this: *mut c_void,
    _node: u32,
    ty: u32,
    alloc: *mut c_void,
    pso: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> Hresult {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return E_INVALIDARG };
    let r = list_type(ty).ok_or(E_INVALIDARG).and_then(|k| create_list(rt, k, alloc, pso));
    // SAFETY: COM contract.
    unsafe { out::<List>(r, riid, ppv) }
}

unsafe extern "system" fn create_descriptor_heap(this: *mut c_void, desc: *const [u32; 4], riid: *const Guid, ppv: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let (Some(rt), false) = (unsafe { dev(this) }, desc.is_null()) else { return E_INVALIDARG };
    // SAFETY: a readable `D3D12_DESCRIPTOR_HEAP_DESC` (16 bytes).
    let r = descriptors::create(rt, unsafe { *desc });
    // SAFETY: COM contract.
    unsafe { out::<descriptors::Heap>(r, riid, ppv) }
}

unsafe extern "system" fn increment_size(_this: *mut c_void, _ty: u32) -> u32 {
    INCREMENT
}

unsafe extern "system" fn create_root_signature(
    this: *mut c_void,
    _node: u32,
    blob: *const u8,
    len: usize,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> Hresult {
    // SAFETY: COM contract.
    let (Some(rt), false) = (unsafe { dev(this) }, blob.is_null()) else { return E_INVALIDARG };
    // SAFETY: the guest passes `len` readable bytes.
    let r = create_root(rt, unsafe { std::slice::from_raw_parts(blob, len) });
    // SAFETY: COM contract.
    unsafe { out::<RootSig>(r, riid, ppv) }
}

/// Writes `d` at `dest`, or counts a refused view.
///
/// # Safety
/// `dest` is a CPU handle of this frontend.
unsafe fn view(rt: &Runtime, d: Option<Desc>, dest: u64) {
    match d {
        // SAFETY: caller contract.
        Some(d) => unsafe { descriptors::write_at(rt, dest, d) },
        None => Stats::bump(&rt.stats.refused_calls),
    }
}

/// The resource behind a view call.
///
/// # Safety
/// COM contract.
unsafe fn res<'a>(p: *mut c_void) -> Option<&'a Res> {
    // SAFETY: caller contract.
    unsafe { Com::<Res>::from(p) }.map(|r| &r.body)
}

/// `D3D12_CONSTANT_BUFFER_VIEW_DESC` (x64, 16 bytes) **[A]\***: `BufferLocation` (`D3D12_GPU_VIRTUAL_ADDRESS`),
/// `SizeInBytes` (`UINT`), tail padding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CbvDesc {
    location: u64,
    size: u32,
}

const _: () = assert!(size_of::<CbvDesc>() == 16 && align_of::<CbvDesc>() == 8);

unsafe extern "system" fn create_cbv(this: *mut c_void, desc: *const CbvDesc, dest: u64) {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return };
    // SAFETY: null or a readable `D3D12_CONSTANT_BUFFER_VIEW_DESC`. Placement and size are multiples of 256 [A] PC.
    let d = unsafe { desc.as_ref() }.and_then(|&CbvDesc { location: va, size }| {
        (va % 256 == 0 && size % 256 == 0 && size > 0).then_some(Desc::Buffer { va, size: u64::from(size), uav: false })
    });
    // SAFETY: COM contract.
    unsafe { view(rt, if desc.is_null() { Some(Desc::Null) } else { d }, dest) };
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` (x64, 40 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SrvDesc {
    format: u32,
    dim: u32,
    mapping: u32,
    first: u64,
    count: u32,
    stride: u32,
    flags: u32,
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` (x64, 40 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UavDesc {
    format: u32,
    dim: u32,
    first: u64,
    count: u32,
    stride: u32,
    counter: u64,
    flags: u32,
}

const _: () = assert!(size_of::<SrvDesc>() == 40 && size_of::<UavDesc>() == 40);

/// A buffer view `[first, first + count)` of elements (`stride`, or the format's texel, or 4 bytes raw).
fn buffer_view(r: &Res, format: u32, first: u64, count: u32, stride: u32, flags: u32, uav: bool) -> Option<Desc> {
    let elem = match (stride, flags & RAW != 0) {
        (0, true) if format == R32_TYPELESS => 4,
        (0, false) => texel_bytes(format)?,
        (s, false) if format == 0 => s,
        _ => return None,
    };
    let off = first.checked_mul(u64::from(elem))?;
    let size = u64::from(count).checked_mul(u64::from(elem))?;
    (r.texture().is_none() && size > 0 && off.checked_add(size)? <= r.bytes).then_some(Desc::Buffer { va: r.va + off, size, uav })
}

/// A texture view: whole texture, mip 0 up, the resource's own format (or `UNKNOWN`).
/// A texture created with `flag` (`ALLOW_*`), so its image has the matching Vulkan usage.
fn allows(r: &Res, flag: u32) -> bool {
    r.texture().is_some() && r.desc.flags & flag != 0
}

fn texture_ok(r: &Res, f: u32, mip: u32) -> bool {
    r.texture().is_some() && mip == 0 && (f == 0 || f == r.desc.format) && format(r.desc.format).is_some()
}

unsafe extern "system" fn create_srv(this: *mut c_void, resource: *mut c_void, desc: *const SrvDesc, dest: u64) {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return };
    // SAFETY: COM contract.
    let (r, d) = (unsafe { res(resource) }, unsafe { desc.as_ref() });
    let v = match (r, d) {
        (None, _) => Some(Desc::Null),
        (Some(r), None) => r.texture().is_some().then_some(Desc::Srv(r)),
        (Some(r), Some(d)) if d.dim == DIM_BUFFER => buffer_view(r, d.format, d.first, d.count, d.stride, d.flags, false),
        // Texture2D: `first` holds MostDetailedMip (low half) and MipLevels (high half).
        (Some(r), Some(d)) if d.dim == DIM_TEX2D => texture_ok(r, d.format, d.first as u32).then_some(Desc::Srv(r)),
        _ => None,
    };
    // SAFETY: COM contract.
    unsafe { view(rt, v, dest) };
}

unsafe extern "system" fn create_uav(this: *mut c_void, resource: *mut c_void, counter: *mut c_void, desc: *const UavDesc, dest: u64) {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return };
    if !counter.is_null() {
        Stats::bump(&rt.stats.refused_calls);
        return;
    }
    // SAFETY: COM contract.
    let (r, d) = (unsafe { res(resource) }, unsafe { desc.as_ref() });
    let v = match (r, d) {
        (None, _) => Some(Desc::Null),
        (Some(r), None) => allows(r, ALLOW_UAV).then_some(Desc::Uav(r)),
        (Some(r), Some(d)) if d.dim == DIM_BUFFER && d.counter == 0 => buffer_view(r, d.format, d.first, d.count, d.stride, d.flags, true),
        // Texture2D: `first` holds MipSlice (low half) and PlaneSlice (high half).
        (Some(r), Some(d)) if d.dim == DIM_TEX2D => (allows(r, ALLOW_UAV) && texture_ok(r, d.format, d.first as u32)).then_some(Desc::Uav(r)),
        _ => None,
    };
    // SAFETY: COM contract.
    unsafe { view(rt, v, dest) };
}

unsafe extern "system" fn create_rtv(this: *mut c_void, resource: *mut c_void, desc: *const [u32; 4], dest: u64) {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return };
    // SAFETY: COM contract; `D3D12_RENDER_TARGET_VIEW_DESC` {format, dimension, mip slice, plane slice}.
    let (r, d) = (unsafe { res(resource) }, unsafe { desc.as_ref() });
    let v = r.filter(|r| allows(r, ALLOW_RT)).and_then(|r| match d {
        None => r.texture().is_some().then_some(Desc::Rtv(r)),
        Some(&[f, dim, mip, plane]) => (dim == DIM_TEX2D && plane == 0 && texture_ok(r, f, mip)).then_some(Desc::Rtv(r)),
    });
    // SAFETY: COM contract.
    unsafe { view(rt, v, dest) };
}

unsafe extern "system" fn create_dsv(this: *mut c_void, resource: *mut c_void, desc: *const [u32; 4], dest: u64) {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return };
    // SAFETY: COM contract; `D3D12_DEPTH_STENCIL_VIEW_DESC` {format, dimension, flags, mip slice}.
    let (r, d) = (unsafe { res(resource) }, unsafe { desc.as_ref() });
    let v = r.filter(|r| allows(r, ALLOW_DS)).and_then(|r| match d {
        None => r.texture().is_some().then_some(Desc::Dsv(r)),
        Some(&[f, dim, flags, mip]) => (dim == DSV_TEX2D && flags == 0 && texture_ok(r, f, mip)).then_some(Desc::Dsv(r)),
    });
    // SAFETY: COM contract.
    unsafe { view(rt, v, dest) };
}

unsafe extern "system" fn create_sampler(this: *mut c_void, desc: *const [u32; 13], dest: u64) {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return };
    // SAFETY: null or a readable `D3D12_SAMPLER_DESC` (13 dwords).
    let v = unsafe { desc.as_ref() }.filter(|s| descriptors::sampler_info(s).is_some()).map(|s| Desc::Sampler(*s));
    // SAFETY: COM contract.
    unsafe { view(rt, v, dest) };
}

unsafe extern "system" fn copy_descriptors_simple(this: *mut c_void, n: u32, dst: u64, src: u64, ty: u32) {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return };
    // SAFETY: COM contract: handles of this frontend.
    let _ = unsafe { descriptors::copy_simple(rt, n, dst, src, ty) };
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn create_committed(
    this: *mut c_void,
    props: *const HeapProps,
    _heap_flags: u32,
    desc: *const ResDesc,
    _state: u32,
    _clear: *const c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> Hresult {
    // SAFETY: COM contract.
    let (Some(rt), false, false) = (unsafe { dev(this) }, props.is_null(), desc.is_null()) else { return E_INVALIDARG };
    // SAFETY: readable structs (COM contract).
    let (p, d) = unsafe { (*props, *desc) };
    let r = resource::create(rt, p.ty, None, 0, &d);
    // SAFETY: COM contract.
    unsafe { out::<Res>(r, riid, ppv) }
}

unsafe extern "system" fn create_heap(this: *mut c_void, desc: *const HeapDesc, riid: *const Guid, ppv: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let (Some(rt), false) = (unsafe { dev(this) }, desc.is_null()) else { return E_INVALIDARG };
    // SAFETY: a readable `D3D12_HEAP_DESC`.
    let r = resource::create_heap(rt, unsafe { &*desc });
    // SAFETY: COM contract.
    unsafe { out::<HeapObj>(r, riid, ppv) }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn create_placed(
    this: *mut c_void,
    heap: *mut c_void,
    offset: u64,
    desc: *const ResDesc,
    _state: u32,
    _clear: *const c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> Hresult {
    // SAFETY: COM contract.
    let (Some(rt), false) = (unsafe { dev(this) }, desc.is_null()) else { return E_INVALIDARG };
    // SAFETY: COM contract: a live heap of this frontend.
    let r = match unsafe { resource::heap_place(heap) } {
        // SAFETY: a readable `D3D12_RESOURCE_DESC`.
        Some(p) => resource::create(rt, p.ty, Some(p), offset, unsafe { &*desc }),
        None => Err(E_INVALIDARG),
    };
    // SAFETY: COM contract.
    unsafe { out::<Res>(r, riid, ppv) }
}

unsafe extern "system" fn create_fence_slot(this: *mut c_void, initial: u64, flags: u32, riid: *const Guid, ppv: *mut *mut c_void) -> Hresult {
    // SAFETY: COM contract.
    let Some(rt) = (unsafe { dev(this) }) else { return E_INVALIDARG };
    let r = if flags == 0 { Ok(create_fence(rt, initial)) } else { Err(E_INVALIDARG) };
    // SAFETY: COM contract.
    unsafe { out::<Fence>(r, riid, ppv) }
}

/// A new `ID3D12Device` over `rt`.
pub fn create_device(rt: &Arc<Runtime>) -> *mut c_void {
    Com::create(Device { rt: rt.clone() })
}
