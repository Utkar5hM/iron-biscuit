//! Transfer commands of a command list: buffer copies, texture subresources to and from placed footprints, and clears.

use super::{List, Rec, add_ext, end_rendering, memory_barrier, record_uses, view, with};
use crate::descriptors::Desc;
use crate::com::{Com, E_INVALIDARG, E_OUTOFMEMORY, Hresult};
use crate::resource::{HEAP_READBACK, Res, Texture};
use crate::rt::{HostRange, is_depth, texel_bytes};
use ash::vk;
use biscuit_frame::track::Use;
use std::ffi::c_void;

/// Per-command scratch on the stack (copies).
struct Scratch {
    uses: [Use; 4],
    n: usize,
}

impl Scratch {
    fn new() -> Self {
        Self { uses: [Use::read(0, 0); 4], n: 0 }
    }

    fn use_(&mut self, h: HostRange, va: u64, len: u64, write: bool) -> Result<(), Hresult> {
        if !h.window {
            return Ok(());
        }
        let slot = self.uses.get_mut(self.n).ok_or(E_OUTOFMEMORY)?;
        *slot = if write { Use::write(va, len) } else { Use::read(va, len) };
        self.n += 1;
        Ok(())
    }
}

/// The resource behind a COM pointer.
///
/// # Safety
/// `p` is null or a live resource pointer of this frontend.
unsafe fn res<'a>(p: *mut c_void) -> Option<&'a Res> {
    // SAFETY: caller contract.
    unsafe { Com::<Res>::from(p) }.map(|r| &r.body)
}

/// Records a copy range: in `W` as a use, an `H` destination as an external write. An `H` range is a copy source in
/// UPLOAD and a copy destination in READBACK only ([A] PC heap rules); anything else is `E_INVALIDARG`.
fn copy_use(rec: &mut Rec, s: &mut Scratch, r: &Res, h: HostRange, va: u64, len: u64, write: bool) -> Result<(), Hresult> {
    if !h.window && write != (r.heap_type == HEAP_READBACK) {
        return Err(E_INVALIDARG);
    }
    s.use_(h, va, len, write)?;
    if !h.window && write && !add_ext(&mut rec.ext, r, true) {
        return Err(E_OUTOFMEMORY);
    }
    Ok(())
}

pub(super) unsafe extern "system" fn copy_buffer(this: *mut c_void, dst: *mut c_void, dst_off: u64, src: *mut c_void, src_off: u64, n: u64) {
    let f = |l: &List, rec: &mut Rec| {
        let mut run = || {
            // SAFETY: COM contract.
            let (Some(d), Some(sr)) = (unsafe { res(dst) }, unsafe { res(src) }) else { return Err(E_INVALIDARG) };
            let ends = dst_off.checked_add(n).zip(src_off.checked_add(n));
            if n == 0 || ends.is_none_or(|(a, b)| a > d.bytes || b > sr.bytes) {
                return Err(E_INVALIDARG);
            }
            let (dva, sva) = (d.va + dst_off, sr.va + src_off);
            let (dh, sh) = (l.rt.host(dva, n).ok_or(E_INVALIDARG)?, l.rt.host(sva, n).ok_or(E_INVALIDARG)?);
            let mut s = Scratch::new();
            copy_use(rec, &mut s, sr, sh, sva, n, false)?;
            copy_use(rec, &mut s, d, dh, dva, n, true)?;
            record_uses(l, rec, &s.uses[..s.n])?;
            end_rendering(l, rec);
            let region = vk::BufferCopy { src_offset: sh.offset, dst_offset: dh.offset, size: n };
            // SAFETY: recording outside rendering; both ranges lie in live buffers.
            unsafe { l.rt.dev.device.cmd_copy_buffer(rec.cb, sh.buffer, dh.buffer, &[region]) };
            Ok(())
        };
        if let Err(hr) = run() {
            rec.fail(hr);
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

/// `D3D12_TEXTURE_COPY_LOCATION` (48 bytes, x64).
#[repr(C)]
pub struct CopyLocation {
    res: *mut c_void,
    ty: u32,
    /// `PlacedFootprint.Offset`, or `SubresourceIndex` in the low dword.
    offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

const _: () = assert!(size_of::<CopyLocation>() == 48);

pub(super) unsafe extern "system" fn copy_texture(this: *mut c_void, dst: *const CopyLocation, x: u32, y: u32, z: u32, src: *const CopyLocation, bx: *const [u32; 6]) {
    let f = |l: &List, rec: &mut Rec| {
        let mut run = || {
            // SAFETY: COM contract: readable locations and an optional box.
            let (Some(dl), Some(sl), bx) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }, unsafe { bx.as_ref() }) else { return Err(E_INVALIDARG) };
            // SAFETY: COM contract.
            let (Some(dr), Some(sr)) = (unsafe { res(dl.res) }, unsafe { res(sl.res) }) else { return Err(E_INVALIDARG) };
            copy_texture_region(l, rec, (dl, dr), (x, y, z), (sl, sr), bx)
        };
        if let Err(hr) = run() {
            rec.fail(hr);
        }
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

fn layers(mip: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip, base_array_layer: 0, layer_count: 1 }
}

/// `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` and `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT` **[A]**.
const PITCH_ALIGN: u32 = 256;
const PLACEMENT_ALIGN: u64 = 512;

/// One side of a texture copy, validated.
enum Loc<'a> {
    /// A color subresource (mip) of a 2D texture, and its extent.
    Tex(&'a Res, &'a Texture, u32, (u32, u32)),
    /// A placed footprint in a buffer, and its texel bytes.
    Buf(&'a Res, &'a CopyLocation, u32),
}

impl<'a> Loc<'a> {
    /// Checks a copy location: a texture subresource in range (color formats only: copies use the color aspect), or
    /// a 2D footprint whose format has a texel size, nonzero extent, 256-aligned pitch covering a row, 512-aligned
    /// placement, and which lies whole inside its buffer.
    fn new(l: &'a CopyLocation, r: &'a Res) -> Result<Self, Hresult> {
        match (l.ty, r.texture()) {
            (0, Some(t)) => {
                // `SubresourceIndex` is the union's low `UINT` (the high dword is unspecified); one layer, one plane.
                let mip = Some(l.offset as u32).filter(|&m| m < t.image.desc.mips).ok_or(E_INVALIDARG)?;
                if is_depth(t.image.desc.format) {
                    return Err(E_INVALIDARG);
                }
                Ok(Loc::Tex(r, t, mip, t.image.mip_extent(mip)))
            }
            (1, None) => {
                let texel = texel_bytes(l.format).ok_or(E_INVALIDARG)?;
                let row = l.width.checked_mul(texel).ok_or(E_INVALIDARG)?;
                let bad = l.depth != 1 || l.width == 0 || l.height == 0 || l.row_pitch % PITCH_ALIGN != 0 || l.row_pitch % texel != 0;
                if bad || l.row_pitch < row || l.offset % PLACEMENT_ALIGN != 0 {
                    return Err(E_INVALIDARG);
                }
                let bytes = u64::from(l.row_pitch) * u64::from(l.height - 1) + u64::from(row);
                if l.offset.checked_add(bytes).is_none_or(|e| e > r.bytes) {
                    return Err(E_INVALIDARG);
                }
                Ok(Loc::Buf(r, l, texel))
            }
            _ => Err(E_INVALIDARG),
        }
    }

    fn extent(&self) -> (u32, u32) {
        match self {
            Loc::Tex(.., e) => *e,
            Loc::Buf(_, l, _) => (l.width, l.height),
        }
    }
}

/// `x + w <= limit` without overflow.
fn fits(x: u32, w: u32, limit: u32) -> bool {
    x.checked_add(w).is_some_and(|e| e <= limit)
}

/// The buffer range of a `w` x `h` region at `(x, y)` of a footprint, and its host placement (checked whole in one).
fn footprint_range(l: &List, r: &Res, fp: &CopyLocation, texel: u32, (x, y): (u32, u32), (w, h): (u32, u32)) -> Result<(u64, u64, HostRange), Hresult> {
    let pitch = u64::from(fp.row_pitch);
    let start = fp.offset + u64::from(y) * pitch + u64::from(x) * u64::from(texel);
    let len = u64::from(h - 1) * pitch + u64::from(w) * u64::from(texel);
    let va = r.va.checked_add(start).ok_or(E_INVALIDARG)?;
    let host = l.rt.host(va, len).ok_or(E_INVALIDARG)?;
    // Vulkan: a color copy's buffer offset is a multiple of the texel size, and of 4 on a transfer-only queue.
    if host.offset % u64::from(texel) != 0 || host.offset % 4 != 0 {
        return Err(E_INVALIDARG);
    }
    Ok((va, len, host))
}

fn copy_texture_region(l: &List, rec: &mut Rec, dst: (&CopyLocation, &Res), at: (u32, u32, u32), src: (&CopyLocation, &Res), bx: Option<&[u32; 6]>) -> Result<(), Hresult> {
    let d = &l.rt.dev.device;
    let (dloc, sloc) = (Loc::new(dst.0, dst.1)?, Loc::new(src.0, src.1)?);
    // 2D only: destination z 0, box front 0 and back 1, right >= left and bottom >= top.
    if at.2 != 0 || bx.is_some_and(|b| b[2] != 0 || b[5] != 1 || b[3] < b[0] || b[4] < b[1]) {
        return Err(E_INVALIDARG);
    }
    let ((sw, sh), (dw, dh)) = (sloc.extent(), dloc.extent());
    let (sx, sy, w, h) = bx.map_or((0, 0, sw, sh), |b| (b[0], b[1], b[3] - b[0], b[4] - b[1]));
    let (dx, dy) = (at.0, at.1);
    if !(fits(sx, w, sw) && fits(sy, h, sh) && fits(dx, w, dw) && fits(dy, h, dh)) {
        return Err(E_INVALIDARG);
    }
    let off = |x: u32, y: u32| Some(vk::Offset3D { x: i32::try_from(x).ok()?, y: i32::try_from(y).ok()?, z: 0 });
    let (Some(src_off), Some(dst_off)) = (off(sx, sy), off(dx, dy)) else { return Err(E_INVALIDARG) };
    let extent = vk::Extent3D { width: w, height: h, depth: 1 };
    let mut s = Scratch::new();
    match (&dloc, &sloc) {
        // A buffer footprint into a texture subresource, or back: the formats are the same.
        (Loc::Tex(tr, t, mip, _), Loc::Buf(br, fp, texel)) | (Loc::Buf(br, fp, texel), Loc::Tex(tr, t, mip, _)) => {
            let upload = matches!(dloc, Loc::Tex(..));
            if fp.format != tr.desc.format {
                return Err(E_INVALIDARG);
            }
            if w == 0 || h == 0 {
                return Ok(());
            }
            let (fp_at, img_off) = if upload { ((sx, sy), dst_off) } else { ((dx, dy), src_off) };
            let (va, len, host) = footprint_range(l, br, fp, *texel, fp_at, (w, h))?;
            copy_use(rec, &mut s, br, host, va, len, !upload)?;
            if !add_ext(&mut rec.ext, std::ptr::from_ref(*tr), upload) {
                return Err(E_OUTOFMEMORY);
            }
            record_uses(l, rec, &s.uses[..s.n])?;
            end_rendering(l, rec);
            let region = vk::BufferImageCopy {
                buffer_offset: host.offset,
                buffer_row_length: fp.row_pitch / texel,
                buffer_image_height: 0,
                image_subresource: layers(*mip),
                image_offset: img_off,
                image_extent: extent,
            };
            // SAFETY: recording outside rendering; images stay in `GENERAL`; the region lies in the subresource and
            // the buffer range lies in one live placement (both checked above).
            unsafe {
                if upload {
                    d.cmd_copy_buffer_to_image(rec.cb, host.buffer, t.image.image, vk::ImageLayout::GENERAL, &[region]);
                } else {
                    d.cmd_copy_image_to_buffer(rec.cb, t.image.image, vk::ImageLayout::GENERAL, host.buffer, &[region]);
                }
            }
        }
        (Loc::Tex(dr, td, dm, _), Loc::Tex(sr, ts, sm, _)) => {
            if dr.desc.format != sr.desc.format {
                return Err(E_INVALIDARG);
            }
            if w == 0 || h == 0 {
                return Ok(());
            }
            if !add_ext(&mut rec.ext, std::ptr::from_ref(*sr), false) || !add_ext(&mut rec.ext, std::ptr::from_ref(*dr), true) {
                return Err(E_OUTOFMEMORY);
            }
            record_uses(l, rec, &s.uses[..s.n])?;
            end_rendering(l, rec);
            let region =
                vk::ImageCopy { src_subresource: layers(*sm), src_offset: src_off, dst_subresource: layers(*dm), dst_offset: dst_off, extent };
            // SAFETY: recording outside rendering; both images live and in `GENERAL`; both regions checked in range.
            unsafe { d.cmd_copy_image(rec.cb, ts.image.image, vk::ImageLayout::GENERAL, td.image.image, vk::ImageLayout::GENERAL, &[region]) };
        }
        _ => return Err(E_INVALIDARG),
    }
    Ok(())
}

/// A clear of a whole image (rectangles refused), then a global barrier.
fn clear(l: &List, rec: &mut Rec, handle: u64, rects: u32, f: impl FnOnce(&ash::Device, vk::CommandBuffer, &Res) -> bool) {
    // SAFETY: a handle of a live heap (COM contract).
    let r = match unsafe { view(handle) } {
        Some(Desc::Rtv(r) | Desc::Dsv(r)) if rects == 0 => r,
        _ => return rec.fail(E_INVALIDARG),
    };
    // SAFETY: views point at live resources.
    let Some(res) = (unsafe { r.as_ref() }) else { return rec.fail(E_INVALIDARG) };
    if !add_ext(&mut rec.ext, r, true) {
        return rec.fail(E_OUTOFMEMORY);
    }
    end_rendering(l, rec);
    if !f(&l.rt.dev.device, rec.cb, res) {
        return rec.fail(E_INVALIDARG);
    }
    memory_barrier(l, rec.cb);
}

pub(super) unsafe extern "system" fn clear_color(this: *mut c_void, handle: u64, color: *const [f32; 4], rects: u32, _r: *const c_void) {
    let f = |l: &List, rec: &mut Rec| {
        // SAFETY: a readable color (COM contract).
        let Some(&c) = (unsafe { color.as_ref() }) else { return rec.fail(E_INVALIDARG) };
        clear(l, rec, handle, rects, |d, cb, r| {
            let Some(t) = r.texture() else { return false };
            let range = t.image.subresource_range(0, 1);
            // SAFETY: recording outside rendering; the image is in `GENERAL` with `TRANSFER_DST` usage.
            unsafe { d.cmd_clear_color_image(cb, t.image.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: c }, &[range]) };
            true
        });
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}

pub(super) unsafe extern "system" fn clear_depth(this: *mut c_void, handle: u64, flags: u32, depth: f32, stencil: u8, rects: u32, _r: *const c_void) {
    let f = |l: &List, rec: &mut Rec| {
        clear(l, rec, handle, rects, |d, cb, r| {
            let Some(t) = r.texture() else { return false };
            let mut aspect = vk::ImageAspectFlags::empty();
            if flags & 1 != 0 {
                aspect |= vk::ImageAspectFlags::DEPTH;
            }
            if aspect.is_empty() {
                return false;
            }
            let range = vk::ImageSubresourceRange { aspect_mask: aspect, ..t.image.subresource_range(0, 1) };
            let v = vk::ClearDepthStencilValue { depth, stencil: u32::from(stencil) };
            // SAFETY: recording outside rendering; a depth image in `GENERAL` with `TRANSFER_DST` usage.
            unsafe { d.cmd_clear_depth_stencil_image(cb, t.image.image, vk::ImageLayout::GENERAL, &v, &[range]) };
            true
        });
    };
    // SAFETY: COM contract.
    unsafe { with(this, f) };
}
