//! Every import of `guest2` and the thin COM calls it makes. Interface vtable order, IIDs and x64 struct layouts are
//! those of the public PC `d3d12.h` (MIT `DirectX-Headers` v1.619.5, `ee479f0`; spec 19 C2); `IBiscuitPresent` and its
//! plane are the project's own.

// Every item carries the name of the `d3d12.h` or Win32 entity it mirrors; per-item prose would only repeat it.
#![allow(missing_docs)]

use biscuit_guests::slice7::Plane;
use core::ffi::c_void;
use core::ptr::{null, null_mut};

/// A COM interface pointer.
pub type Obj = *mut c_void;

#[link(name = "biscuit_d3d12", kind = "raw-dylib")]
unsafe extern "system" {
    pub safe fn BiscuitD3D12CreateDevice(riid: *const Guid, ppv: *mut Obj) -> i32;
    pub safe fn BiscuitD3D12Shutdown();
}

#[link(name = "kernelx", kind = "raw-dylib")]
unsafe extern "system" {
    pub safe fn QueryPerformanceCounter(out: *mut i64) -> i32;
    pub safe fn QueryPerformanceFrequency(out: *mut i64) -> i32;
    pub safe fn CreateThread(attrs: *const c_void, stack: usize, start: unsafe extern "system" fn(*mut c_void) -> u32, param: *mut c_void, flags: u32, id: *mut u32) -> *mut c_void;
    pub safe fn CreateEventW(attrs: *const c_void, manual: i32, initial: i32, name: *const u16) -> *mut c_void;
    pub safe fn SetEvent(event: *mut c_void) -> i32;
    pub safe fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
    pub safe fn VirtualAlloc2(process: *mut c_void, base: *mut c_void, size: usize, kind: u32, protect: u32, params: *mut c_void, count: u32) -> *mut c_void;
    pub safe fn VirtualFree(base: *mut c_void, size: usize, kind: u32) -> i32;
    pub safe fn CreateFileMappingW(file: isize, attrs: *const c_void, protect: u32, high: u32, low: u32, name: *const u16) -> *mut c_void;
    pub safe fn MapViewOfFile3(mapping: *mut c_void, process: *mut c_void, base: *mut c_void, offset: u64, size: usize, kind: u32, protect: u32, params: *mut c_void, count: u32) -> *mut c_void;
    pub safe fn UnmapViewOfFile2(process: *mut c_void, base: *mut c_void, flags: u32) -> i32;
    pub safe fn CloseHandle(handle: *mut c_void) -> i32;
}

/// A GUID.
#[repr(C)]
pub struct Guid(u32, u16, u16, [u8; 8]);

pub const fn guid(a: u32, b: u16, c: u16, d: u64) -> Guid {
    Guid(a, b, c, d.to_be_bytes())
}

pub static IID_DEVICE: Guid = guid(0x1898_19f1, 0x1db6, 0x4b57, 0xbe54_1821_339b_85f7);
pub static IID_QUEUE: Guid = guid(0x0ec8_70a6, 0x5d7e, 0x4c22, 0x8cfc_5baa_e076_16ed);
pub static IID_ALLOCATOR: Guid = guid(0x6102_dee4, 0xaf59, 0x4b09, 0xb999_b44d_73f0_9b24);
pub static IID_LIST: Guid = guid(0x5b16_0d0f, 0xac1b, 0x4185, 0x8ba8_b3ae_42a5_a455);
pub static IID_RESOURCE: Guid = guid(0x6964_42be, 0xa72e, 0x4059, 0xbc79_5b5c_9804_0fad);
pub static IID_FENCE: Guid = guid(0x0a75_3dcf, 0xc4d8, 0x4b91, 0xadf6_be5a_60d9_5a76);
pub static IID_DESCRIPTOR_HEAP: Guid = guid(0x8efb_471d, 0x616c, 0x4f49, 0x90f7_127b_b763_fa51);
pub static IID_PIPELINE: Guid = guid(0x765a_30f3, 0xf624, 0x4c6f, 0xa828_ace9_4862_2445);
pub static IID_ROOT_SIGNATURE: Guid = guid(0xc54a_6b66, 0x72df, 0x4ee8, 0x8be5_a946_a142_9214);
pub static IID_HEAP: Guid = guid(0x6b3b_2502, 0x6e51, 0x45b3, 0x90ee_9884_265e_8df3);
pub static IID_PRESENT: Guid = guid(0x6b1f_3c2a, 0x9d4e, 0x4f7a, 0x8b21_5c0e_7d3a_9f14);

/// `D3D12_COMMAND_LIST_TYPE`.
pub const DIRECT: u32 = 0;
pub const COMPUTE: u32 = 2;
pub const COPY: u32 = 3;
/// `D3D12_HEAP_TYPE`.
pub const HEAP_DEFAULT: u32 = 1;
pub const HEAP_UPLOAD: u32 = 2;
pub const HEAP_READBACK: u32 = 3;
/// `DXGI_FORMAT`.
pub const R8G8B8A8_UNORM: u32 = 28;
pub const R32_TYPELESS: u32 = 39;
pub const D32_FLOAT: u32 = 40;

#[repr(C)]
pub struct HeapProps {
    pub ty: u32,
    pub rest: [u32; 4],
}

#[repr(C)]
pub struct HeapDesc {
    pub size: u64,
    pub props: HeapProps,
    pub alignment: u64,
    pub flags: u32,
}

#[repr(C)]
pub struct ResDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth: u16,
    pub mips: u16,
    pub format: u32,
    pub samples: u32,
    pub quality: u32,
    pub layout: u32,
    pub flags: u32,
}

impl ResDesc {
    pub const fn buffer(bytes: u64) -> Self {
        Self { dimension: 1, alignment: 0, width: bytes, height: 1, depth: 1, mips: 1, format: 0, samples: 1, quality: 0, layout: 1, flags: 4 }
    }

    pub const fn texture(format: u32, edge: u32, flags: u32) -> Self {
        Self { dimension: 3, alignment: 0, width: edge as u64, height: edge, depth: 1, mips: 1, format, samples: 1, quality: 0, layout: 0, flags }
    }
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` for a raw buffer.
#[repr(C)]
struct SrvDesc {
    format: u32,
    dim: u32,
    mapping: u32,
    first: u64,
    count: u32,
    stride: u32,
    flags: u32,
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` for a raw buffer.
#[repr(C)]
struct UavDesc {
    format: u32,
    dim: u32,
    first: u64,
    count: u32,
    stride: u32,
    counter: u64,
    flags: u32,
}

/// `D3D12_TEXTURE_COPY_LOCATION`.
#[repr(C)]
pub struct CopyLocation {
    pub res: Obj,
    pub ty: u32,
    pub offset: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bytecode {
    pub ptr: *const u32,
    pub len: usize,
}

impl Bytecode {
    pub const NONE: Self = Self { ptr: null(), len: 0 };

    pub fn of(words: &'static [u32]) -> Self {
        Self { ptr: words.as_ptr(), len: words.len() * 4 }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RtBlend {
    pub enable: i32,
    pub logic: i32,
    pub factors: [u32; 6],
    pub logic_op: u32,
    pub mask: u8,
}

/// `D3D12_GRAPHICS_PIPELINE_STATE_DESC` (656 bytes).
#[repr(C)]
pub struct GraphicsPso {
    pub root: Obj,
    pub vs: Bytecode,
    pub ps: Bytecode,
    pub other: [Bytecode; 3],
    pub stream_out: [u64; 4],
    pub alpha_to_coverage: i32,
    pub independent: i32,
    pub blend: [RtBlend; 8],
    pub sample_mask: u32,
    /// fill, cull, front CCW, bias, bias clamp, slope, depth clip, MSAA, AA lines, forced samples, conservative.
    pub raster: [u32; 11],
    pub depth_enable: i32,
    pub depth_write: u32,
    pub depth_func: u32,
    pub stencil: i32,
    pub stencil_masks: [u8; 2],
    pub stencil_ops: [u32; 8],
    pub input: [u64; 2],
    pub strip_cut: u32,
    pub topology_type: u32,
    pub num_rts: u32,
    pub rtv_formats: [u32; 8],
    pub dsv_format: u32,
    pub samples: [u32; 2],
    pub node_mask: u32,
    pub cached: [u64; 2],
    pub flags: u32,
}

/// `D3D12_COMPUTE_PIPELINE_STATE_DESC` (56 bytes).
#[repr(C)]
pub struct ComputePso {
    pub root: Obj,
    pub cs: Bytecode,
    pub node_mask: u32,
    pub cached: [u64; 2],
    pub flags: u32,
}

const _: () = assert!(size_of::<GraphicsPso>() == 656 && size_of::<ComputePso>() == 56 && size_of::<CopyLocation>() == 48);
const _: () = assert!(size_of::<HeapDesc>() == 48 && size_of::<ResDesc>() == 56 && size_of::<SrvDesc>() == 40 && size_of::<UavDesc>() == 40);

/// The function in slot `index` of `obj`'s vtable, as `F`.
///
/// # Safety
/// `obj` is a live interface pointer and `F` is the signature of that slot.
pub unsafe fn slot<F: Copy>(obj: Obj, index: usize) -> F {
    // SAFETY: caller contract: a COM object starts with its vtable pointer; `F` is a function pointer.
    unsafe { core::mem::transmute_copy::<usize, F>(&*(*obj.cast::<*const usize>()).add(index)) }
}

/// Calls slot `$index` of `$obj` with the given signature.
macro_rules! com {
    ($obj:expr, $index:expr, ($($ty:ty),*) -> $ret:ty, $($arg:expr),*) => {{
        let obj: Obj = $obj;
        // SAFETY: a live interface of this frontend, called with the `d3d12.h` signature of the slot; every pointer
        // argument names live memory of this image for the duration of the call.
        unsafe { slot::<unsafe extern "system" fn(Obj $(, $ty)*) -> $ret>(obj, $index)(obj $(, $arg)*) }
    }};
}

pub fn release(o: Obj) {
    if !o.is_null() {
        com!(o, 2, () -> u32,);
    }
}

pub fn query(o: Obj, iid: &Guid, out: *mut Obj) -> i32 {
    com!(o, 0, (*const Guid, *mut Obj) -> i32, iid, out)
}

/// `ID3D12Device::GetNodeCount` (slot 7): not implemented by the frontend, so it must reach the counting trap.
pub fn node_count(d: Obj) -> u32 {
    com!(d, 7, () -> u32,)
}

pub fn create_queue(d: Obj, ty: u32, out: *mut Obj) -> i32 {
    let desc = [ty, 0, 0, 0];
    com!(d, 8, (*const [u32; 4], *const Guid, *mut Obj) -> i32, &desc, &IID_QUEUE, out)
}

pub fn create_allocator(d: Obj, ty: u32, out: *mut Obj) -> i32 {
    com!(d, 9, (u32, *const Guid, *mut Obj) -> i32, ty, &IID_ALLOCATOR, out)
}

pub fn create_graphics(d: Obj, desc: *const GraphicsPso, out: *mut Obj) -> i32 {
    com!(d, 10, (*const GraphicsPso, *const Guid, *mut Obj) -> i32, desc, &IID_PIPELINE, out)
}

pub fn create_compute(d: Obj, desc: *const ComputePso, out: *mut Obj) -> i32 {
    com!(d, 11, (*const ComputePso, *const Guid, *mut Obj) -> i32, desc, &IID_PIPELINE, out)
}

pub fn create_list(d: Obj, ty: u32, alloc: Obj, out: *mut Obj) -> i32 {
    com!(d, 12, (u32, u32, Obj, Obj, *const Guid, *mut Obj) -> i32, 0, ty, alloc, null_mut(), &IID_LIST, out)
}

pub fn create_descriptor_heap(d: Obj, ty: u32, count: u32, flags: u32, out: *mut Obj) -> i32 {
    let desc = [ty, count, flags, 0];
    com!(d, 14, (*const [u32; 4], *const Guid, *mut Obj) -> i32, &desc, &IID_DESCRIPTOR_HEAP, out)
}

pub fn create_sampler(d: Obj, desc: &[u32; 13], dest: u64) {
    com!(d, 22, (*const [u32; 13], u64) -> (), desc, dest)
}

pub fn increment(d: Obj, ty: u32) -> u32 {
    com!(d, 15, (u32) -> u32, ty)
}

pub fn create_root(d: Obj, blob: &[u32], out: *mut Obj) -> i32 {
    com!(d, 16, (u32, *const u32, usize, *const Guid, *mut Obj) -> i32, 0, blob.as_ptr(), blob.len() * 4, &IID_ROOT_SIGNATURE, out)
}

/// A raw buffer SRV of `count` words from word `first`.
pub fn srv(d: Obj, res: Obj, first: u64, count: u32, handle: u64) {
    let v = SrvDesc { format: R32_TYPELESS, dim: 1, mapping: 0x1688, first, count, stride: 0, flags: 1 };
    com!(d, 18, (Obj, *const SrvDesc, u64) -> (), res, &v, handle);
}

/// A raw buffer UAV of `count` words from word `first`.
pub fn uav(d: Obj, res: Obj, first: u64, count: u32, handle: u64) {
    let v = UavDesc { format: R32_TYPELESS, dim: 1, first, count, stride: 0, counter: 0, flags: 1 };
    com!(d, 19, (Obj, Obj, *const UavDesc, u64) -> (), res, null_mut(), &v, handle);
}

pub fn rtv(d: Obj, res: Obj, handle: u64) {
    com!(d, 20, (Obj, *const c_void, u64) -> (), res, null(), handle);
}

pub fn dsv(d: Obj, res: Obj, handle: u64) {
    com!(d, 21, (Obj, *const c_void, u64) -> (), res, null(), handle);
}

pub fn create_committed(d: Obj, heap_ty: u32, desc: &ResDesc, out: *mut Obj) -> i32 {
    let props = HeapProps { ty: heap_ty, rest: [0; 4] };
    com!(d, 27, (*const HeapProps, u32, *const ResDesc, u32, *const c_void, *const Guid, *mut Obj) -> i32, &props, 0, desc, 0, null(), &IID_RESOURCE, out)
}

pub fn create_heap(d: Obj, ty: u32, size: u64, out: *mut Obj) -> i32 {
    let desc = HeapDesc { size, props: HeapProps { ty, rest: [0; 4] }, alignment: 0, flags: 0 };
    com!(d, 28, (*const HeapDesc, *const Guid, *mut Obj) -> i32, &desc, &IID_HEAP, out)
}

pub fn create_placed(d: Obj, heap: Obj, offset: u64, desc: &ResDesc, out: *mut Obj) -> i32 {
    com!(d, 29, (Obj, u64, *const ResDesc, u32, *const c_void, *const Guid, *mut Obj) -> i32, heap, offset, desc, 0, null(), &IID_RESOURCE, out)
}

pub fn create_fence(d: Obj, out: *mut Obj) -> i32 {
    com!(d, 36, (u64, u32, *const Guid, *mut Obj) -> i32, 0, 0, &IID_FENCE, out)
}

pub fn execute(q: Obj, lists: &[Obj]) {
    com!(q, 10, (u32, *const Obj) -> (), lists.len() as u32, lists.as_ptr());
}

pub fn signal(q: Obj, fence: Obj, value: u64) -> i32 {
    com!(q, 14, (Obj, u64) -> i32, fence, value)
}

pub fn wait(q: Obj, fence: Obj, value: u64) -> i32 {
    com!(q, 15, (Obj, u64) -> i32, fence, value)
}

pub fn present(p: Obj, plane: &Plane) -> i32 {
    com!(p, 3, (*const Plane, u32) -> i32, plane, 1)
}

/// `ID3D12Fence::GetCompletedValue`.
pub fn completed(fence: Obj) -> u64 {
    com!(fence, 8, () -> u64,)
}

/// `ID3D12Fence::SetEventOnCompletion` with an event: sets it once `value` completed.
pub fn set_event(fence: Obj, value: u64, event: *mut c_void) -> i32 {
    com!(fence, 9, (u64, *mut c_void) -> i32, value, event)
}

/// `ID3D12Fence::SetEventOnCompletion` with a null event: blocks until `value`.
pub fn block_until(fence: Obj, value: u64) -> i32 {
    com!(fence, 9, (u64, *mut c_void) -> i32, value, null_mut())
}

pub fn reset_allocator(a: Obj) -> i32 {
    com!(a, 8, () -> i32,)
}

pub fn close(l: Obj) -> i32 {
    com!(l, 9, () -> i32,)
}

pub fn reset(l: Obj, alloc: Obj) -> i32 {
    com!(l, 10, (Obj, Obj) -> i32, alloc, null_mut())
}

pub fn draw(l: Obj, vertices: u32) {
    com!(l, 12, (u32, u32, u32, u32) -> (), vertices, 1, 0, 0);
}

pub fn dispatch(l: Obj, groups: u32) {
    com!(l, 14, (u32, u32, u32) -> (), groups, 1, 1);
}

pub fn copy_buffer(l: Obj, dst: Obj, dst_off: u64, src: Obj, src_off: u64, bytes: u64) {
    com!(l, 15, (Obj, u64, Obj, u64, u64) -> (), dst, dst_off, src, src_off, bytes);
}

pub fn copy_texture(l: Obj, dst: &CopyLocation, src: &CopyLocation) {
    com!(l, 16, (*const CopyLocation, u32, u32, u32, *const CopyLocation, *const c_void) -> (), dst, 0, 0, 0, src, null());
}

pub fn topology(l: Obj, t: u32) {
    com!(l, 20, (u32) -> (), t);
}

pub fn viewport(l: Obj, v: &[f32; 6]) {
    com!(l, 21, (u32, *const [f32; 6]) -> (), 1, v);
}

pub fn scissor(l: Obj, r: &[i32; 4]) {
    com!(l, 22, (u32, *const [i32; 4]) -> (), 1, r);
}

pub fn set_pipeline(l: Obj, p: Obj) {
    com!(l, 25, (Obj) -> (), p);
}

/// One `ResourceBarrier` call (the frontend records a global barrier; the description is not read).
pub fn barrier(l: Obj) {
    let desc = [0u64; 4];
    com!(l, 26, (u32, *const [u64; 4]) -> (), 1, &desc);
}

pub fn set_heaps(l: Obj, heap: Obj) {
    com!(l, 28, (u32, *const Obj) -> (), 1, &heap);
}

pub fn compute_root(l: Obj, rs: Obj) {
    com!(l, 29, (Obj) -> (), rs);
}

pub fn graphics_root(l: Obj, rs: Obj) {
    com!(l, 30, (Obj) -> (), rs);
}

pub fn compute_table(l: Obj, param: u32, handle: u64) {
    com!(l, 31, (u32, u64) -> (), param, handle);
}

pub fn compute_cbv(l: Obj, param: u32, va: u64) {
    com!(l, 37, (u32, u64) -> (), param, va);
}

pub fn graphics_cbv(l: Obj, param: u32, va: u64) {
    com!(l, 38, (u32, u64) -> (), param, va);
}

pub fn targets(l: Obj, rtv: u64, dsv: u64) {
    com!(l, 46, (u32, *const u64, i32, *const u64) -> (), 1, &rtv, 0, &dsv);
}

pub fn clear_depth(l: Obj, handle: u64, depth: f32) {
    com!(l, 47, (u64, u32, f32, u8, u32, *const c_void) -> (), handle, 1, depth, 0, 0, null());
}

pub fn clear_color(l: Obj, handle: u64, color: &[f32; 4]) {
    com!(l, 48, (u64, *const [f32; 4], u32, *const c_void) -> (), handle, color, 0, null());
}

pub fn map(res: Obj, out: *mut *mut c_void) -> i32 {
    com!(res, 8, (u32, *const c_void, *mut *mut c_void) -> i32, 0, null(), out)
}

pub fn gpu_va(res: Obj) -> u64 {
    com!(res, 11, () -> u64,)
}

/// Handle of record 0 (`GetCPUDescriptorHandleForHeapStart` 9, `GetGPUDescriptorHandleForHeapStart` 10): a struct
/// return, so a hidden result pointer follows `this`.
pub fn heap_start(heap: Obj, gpu: bool) -> u64 {
    let mut h = 0u64;
    com!(heap, if gpu { 10 } else { 9 }, (*mut u64) -> *mut u64, &mut h);
    h
}
