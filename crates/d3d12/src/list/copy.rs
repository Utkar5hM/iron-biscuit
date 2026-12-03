//! Transfer commands of a command list: buffer copies, texture subresources to and from placed footprints, and clears.
//! The recording calls append to the list's calls ([`super::ops`]); the functions the replay ([`super::bake`]) runs
//! check them and emit host ops.

use super::bake::{Rec, add_ext, end_rendering, memory_barrier, record_uses};
use super::ops::{C_CLEAR_COLOR, C_CLEAR_DEPTH, C_COPY_BUFFER, C_COPY_TEXTURE, OP_COPY_BUFFER, OP_COPY_FOOTPRINT, OP_COPY_IMAGE, hi, lo, pair};
use super::{List, front, log};
use crate::com::{Com, E_INVALIDARG, E_OUTOFMEMORY, Hresult};
use crate::descriptors::Heap;
use crate::resource::{HEAP_READBACK, Res, Texture};
use crate::rt::{HostRange, is_depth, texel_bytes};
use ash::vk::Handle;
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
    // SAFETY: COM contract.
    if let Some((l, f)) = unsafe { front(this) } {
        log(l, f, C_COPY_BUFFER, 0, &[dst as u64, dst_off, src as u64, src_off, n]);
    }
}

/// Replays `CopyBufferRegion` of `n` bytes.
pub(super) fn buffer(l: &List, rec: &mut Rec, (dst, dst_off): (u64, u64), (src, src_off): (u64, u64), n: u64) -> Result<(), Hresult> {
    // SAFETY: COM contract: resource pointers the guest keeps alive until the list completes (PC rule).
    let (Some(d), Some(sr)) = (unsafe { res(dst as *mut c_void) }, unsafe { res(src as *mut c_void) }) else { return Err(E_INVALIDARG) };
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
    end_rendering(rec);
    rec.ops.put(OP_COPY_BUFFER, 0, &[sh.buffer.as_raw(), dh.buffer.as_raw(), sh.offset, dh.offset, n]);
    Ok(())
}

/// `D3D12_TEXTURE_COPY_LOCATION` (48 bytes, x64).
#[repr(C)]
#[derive(Clone, Copy)]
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

impl CopyLocation {
    /// The location by value, as six words of a call.
    fn words(&self) -> [u64; 6] {
        [self.res as u64, u64::from(self.ty), self.offset, pair(self.format, self.width), pair(self.height, self.depth), u64::from(self.row_pitch)]
    }

    fn from_words(w: &[u64]) -> Option<Self> {
        let &[res, ty, offset, a, b, row_pitch] = w else { return None };
        Some(Self { res: res as *mut c_void, ty: ty as u32, offset, format: lo(a), width: hi(a), height: lo(b), depth: hi(b), row_pitch: row_pitch as u32 })
    }
}

pub(super) unsafe extern "system" fn copy_texture(this: *mut c_void, dst: *const CopyLocation, x: u32, y: u32, z: u32, src: *const CopyLocation, bx: *const [u32; 6]) {
    // SAFETY: COM contract.
    let Some((l, f)) = (unsafe { front(this) }) else { return };
    // SAFETY: COM contract: readable locations and an optional box, copied here (they are the caller's to reuse).
    let (Some(d), Some(s), bx) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }, unsafe { bx.as_ref() }) else { return f.fail(E_INVALIDARG) };
    let mut p = [0; 17];
    p[..6].copy_from_slice(&d.words());
    p[6..12].copy_from_slice(&s.words());
    (p[12], p[13]) = (pair(x, y), u64::from(z));
    if let Some(b) = bx {
        p[14..].copy_from_slice(&[pair(b[0], b[1]), pair(b[2], b[3]), pair(b[4], b[5])]);
    }
    log(l, f, C_COPY_TEXTURE, u32::from(bx.is_some()), &p[..if bx.is_some() { 17 } else { 14 }]);
}

/// Replays `CopyTextureRegion`.
pub(super) fn texture(l: &List, rec: &mut Rec, arg: u32, p: &[u64]) -> Result<(), Hresult> {
    if p.len() != if arg != 0 { 17 } else { 14 } {
        return Err(E_INVALIDARG);
    }
    let (dl, sl) = (CopyLocation::from_words(&p[..6]).ok_or(E_INVALIDARG)?, CopyLocation::from_words(&p[6..12]).ok_or(E_INVALIDARG)?);
    let bx = (arg != 0).then(|| [lo(p[14]), hi(p[14]), lo(p[15]), hi(p[15]), lo(p[16]), hi(p[16])]);
    // SAFETY: COM contract: resource pointers the guest keeps alive until the list completes (PC rule).
    let (Some(dr), Some(sr)) = (unsafe { res(dl.res) }, unsafe { res(sl.res) }) else { return Err(E_INVALIDARG) };
    copy_texture_region(l, rec, (&dl, dr), (lo(p[12]), hi(p[12]), p[13] as u32), (&sl, sr), bx.as_ref())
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
    // Offsets are signed in Vulkan: each must fit an `i32`.
    let off = |x: u32, y: u32| (i32::try_from(x).is_ok() && i32::try_from(y).is_ok()).then(|| pair(x, y));
    let (Some(src_off), Some(dst_off)) = (off(sx, sy), off(dx, dy)) else { return Err(E_INVALIDARG) };
    let extent = pair(w, h);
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
            end_rendering(rec);
            // Images stay in `GENERAL`; the region lies in the subresource and the buffer range lies in one live
            // placement (both checked above).
            let p = [host.buffer.as_raw(), t.image.image.as_raw(), host.offset, pair(fp.row_pitch / texel, *mip), img_off, extent];
            rec.ops.put(OP_COPY_FOOTPRINT, u32::from(!upload), &p);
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
            end_rendering(rec);
            // Both images live and in `GENERAL`; both regions checked in range.
            rec.ops.put(OP_COPY_IMAGE, 0, &[ts.image.image.as_raw(), td.image.image.as_raw(), pair(*sm, *dm), src_off, dst_off, extent]);
        }
        _ => return Err(E_INVALIDARG),
    }
    Ok(())
}

/// The resource behind the view at `handle` of a whole-image clear (rectangles refused), read when the clear is
/// called ([A] PC: the view is the caller's to rewrite afterwards).
///
/// # Safety
/// `handle` is a handle of a live heap (COM contract).
unsafe fn target(handle: u64, rects: u32) -> Option<*const Res> {
    // SAFETY: caller contract.
    unsafe { Heap::target(handle) }.filter(|_| rects == 0).map(|t| t.1)
}

pub(super) unsafe extern "system" fn clear_color(this: *mut c_void, handle: u64, color: *const [f32; 4], rects: u32, _r: *const c_void) {
    // SAFETY: COM contract.
    let Some((l, f)) = (unsafe { front(this) }) else { return };
    // SAFETY: a readable color and a handle of a live heap (COM contract).
    let (Some(c), Some(r)) = (unsafe { color.as_ref() }, unsafe { target(handle, rects) }) else { return f.fail(E_INVALIDARG) };
    let c = c.map(f32::to_bits);
    log(l, f, C_CLEAR_COLOR, 0, &[r as u64, pair(c[0], c[1]), pair(c[2], c[3])]);
}

pub(super) unsafe extern "system" fn clear_depth(this: *mut c_void, handle: u64, flags: u32, depth: f32, stencil: u8, rects: u32, _r: *const c_void) {
    // SAFETY: COM contract.
    let Some((l, f)) = (unsafe { front(this) }) else { return };
    // SAFETY: a handle of a live heap (COM contract).
    let Some(r) = (unsafe { target(handle, rects) }) else { return f.fail(E_INVALIDARG) };
    log(l, f, C_CLEAR_DEPTH, flags, &[r as u64, pair(depth.to_bits(), u32::from(stencil))]);
}

/// Replays a clear of the whole image of `r`, then a global barrier. `f` emits the clear of the texture.
pub(super) fn clear(rec: &mut Rec, r: *const Res, f: impl FnOnce(&mut Rec, &Texture) -> bool) -> Result<(), Hresult> {
    // SAFETY: views point at resources the guest keeps alive until the list completes (PC rule).
    let t = unsafe { r.as_ref() }.and_then(Res::texture).ok_or(E_INVALIDARG)?;
    if !add_ext(&mut rec.ext, r, true) {
        return Err(E_OUTOFMEMORY);
    }
    end_rendering(rec);
    if !f(rec, t) {
        return Err(E_INVALIDARG);
    }
    memory_barrier(rec);
    Ok(())
}
