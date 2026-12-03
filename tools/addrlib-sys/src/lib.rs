//! Safe wrapper over the AddrLib shim (`shim/biscuit_addr_shim.cpp`), used only as a tiling oracle for the detiler.
//!
//! Units: element = pixel, or a 4x4 block for BCn. A [`SurfaceIn`] with a BCn `format` gives `width`/`height` in pixels
//! and `bpp` 0 (spec 04 §B.5 convention (a), as Mesa `ac_surface`); [`AddrLib::addr_from_coords`] converts it to
//! convention (b) (element dims, bits per element) because AddrLib's coordinate call has no format. Otherwise dims are
//! in elements. Chip parameters are PC Navi21 values from Mesa; console values are out of bounds (`docs/specs/04` §B.7).

use std::ffi::c_void;

/// Mesa commit the linked AddrLib was built from (`unknown` if not a git checkout, `none` without AddrLib).
pub const ADDRLIB_COMMIT: &str = match option_env!("BISCUIT_ADDRLIB_COMMIT") {
    Some(c) => c,
    None => "none",
};

/// `ADDR_FMT_BC1`..`ADDR_FMT_BC7` (addrtypes.h).
pub const ADDR_FMT_BC1: u32 = 0x31;
/// `ADDR_FMT_BC2`.
pub const ADDR_FMT_BC2: u32 = 0x32;
/// `ADDR_FMT_BC3`.
pub const ADDR_FMT_BC3: u32 = 0x33;
/// `ADDR_FMT_BC4`.
pub const ADDR_FMT_BC4: u32 = 0x34;
/// `ADDR_FMT_BC5`.
pub const ADDR_FMT_BC5: u32 = 0x35;
/// `ADDR_FMT_BC6`.
pub const ADDR_FMT_BC6: u32 = 0x36;
/// `ADDR_FMT_BC7`.
pub const ADDR_FMT_BC7: u32 = 0x37;

/// Bits per 4x4 block for an `ADDR_FMT_BC1..BC7` format, `None` for any other format.
pub fn bc_bpp(format: u32) -> Option<u32> {
    match format {
        0x31 | 0x34 => Some(64),
        0x32 | 0x33 | 0x35..=0x37 => Some(128),
        _ => None,
    }
}

/// Chip identity passed to `AddrCreate`. The revision is pinned explicitly in every golden header.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chip {
    /// `chipFamily` (`FAMILY_NV` = 0x8F for RDNA1/RDNA2).
    pub family: u32,
    /// `chipRevision` (external revision; Navi21 is 0x28..0x32, Navi10 0x01..0x0A).
    pub revision: u32,
    /// `GB_ADDR_CONFIG` register value.
    pub gb_addr_config: u32,
}

impl Chip {
    /// PC Navi21 (RB+): `FAMILY_NV`, revision 0x28, `GB_ADDR_CONFIG` 0x444 (16 pipes, 256 B interleave, 16 packers).
    pub const NAVI21: Self = Self { family: 0x8F, revision: 0x28, gb_addr_config: 0x444 };
    /// PC Navi10 (non-RB+ control), same `GB_ADDR_CONFIG`.
    pub const NAVI10: Self = Self { family: 0x8F, revision: 0x01, gb_addr_config: 0x444 };
}

impl Default for Chip {
    fn default() -> Self {
        Self::NAVI21
    }
}

/// Surface description (mirrors `XbSurfaceIn`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceIn {
    /// `AddrSwizzleMode` value, e.g. 9 = `ADDR_SW_64KB_S`, 27 = `ADDR_SW_64KB_R_X` (addrtypes.h).
    pub swizzle_mode: u32,
    /// `AddrResourceType`: 0 = 1D, 1 = 2D, 2 = 3D.
    pub resource_type: u32,
    /// `AddrFormat`; 0 = `ADDR_FMT_INVALID` (dims and `bpp` in elements), BCn = convention (a).
    pub format: u32,
    /// Bits per element (0 with a BCn `format`).
    pub bpp: u32,
    /// Mip 0 width (pixels with a BCn `format`, else elements).
    pub width: u32,
    /// Mip 0 height (pixels with a BCn `format`, else elements).
    pub height: u32,
    /// Array slices, or the depth of a 3D surface.
    pub num_slices: u32,
    /// Mip levels (at most 16).
    pub num_mips: u32,
    /// Samples; the shim passes it as the fragment count too (no EQAA).
    pub num_samples: u32,
    /// Pipe/bank XOR, only meaningful for `_X` modes (ignored by surface info).
    pub pipe_bank_xor: u32,
}

impl SurfaceIn {
    /// Convention (b): format dropped, dims in elements, `bpp` per element.
    pub fn in_elements(&self) -> Self {
        match bc_bpp(self.format) {
            Some(bpp) => Self { format: 0, bpp, width: self.width.div_ceil(4), height: self.height.div_ceil(4), ..*self },
            None => Self { format: 0, ..*self },
        }
    }
}

/// Surface layout (mirrors `XbSurfaceOut`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceOut {
    /// Total size in bytes.
    pub surf_size: u64,
    /// Bytes per slice.
    pub slice_size: u64,
    /// Required base alignment.
    pub base_align: u64,
    /// Pitch of mip 0 in elements.
    pub pitch: u32,
    /// Padded height of mip 0 in elements.
    pub height: u32,
    /// Bits per element as AddrLib resolved it (64/128 for BCn under convention (a)).
    pub bpp: u32,
    /// Swizzle block width in elements.
    pub block_width: u32,
    /// Swizzle block height in elements.
    pub block_height: u32,
    /// Non-zero when the whole mip chain sits in the tail.
    pub mip_chain_in_tail: u32,
    /// First mip level stored in the tail.
    pub first_mip_in_tail: u32,
    /// Address-equation index.
    pub equation_index: u32,
    /// Swizzle block depth in slices (1 for thin layouts).
    pub block_slices: u32,
}

/// One mip level (mirrors `XbMip`). Byte offset of the level's origin = `macro_block_offset + mip_tail_offset`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mip {
    /// `macroBlockOffset`: offset of the level's first 64 KiB block (the tail block for tail levels).
    pub macro_block_offset: u64,
    /// `mipTailOffset`: byte offset inside the tail block (0 outside the tail).
    pub mip_tail_offset: u32,
    /// `mipTailCoordX`, in elements.
    pub tail_x: u32,
    /// `mipTailCoordY`, in elements.
    pub tail_y: u32,
    /// `mipTailCoordZ`.
    pub tail_z: u32,
    /// Pitch in elements.
    pub pitch: u32,
    /// Padded height in elements.
    pub height: u32,
    /// Depth.
    pub depth: u32,
    /// Address-equation index of this level.
    pub equation_index: u32,
}

/// One element coordinate for [`AddrLib::addr_from_coords`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Coord {
    /// X in elements.
    pub x: u32,
    /// Y in elements.
    pub y: u32,
    /// Array slice, or z of a 3D surface.
    pub slice: u32,
    /// Mip level.
    pub mip: u32,
    /// Sample (fragment) index.
    pub sample: u32,
}

#[cfg(biscuit_addrlib)]
unsafe extern "C" {
    fn biscuit_addr_create(chip: *const Chip) -> *mut c_void;
    fn biscuit_addr_destroy(lib: *mut c_void);
    fn biscuit_addr_surface_info(lib: *mut c_void, s: *const SurfaceIn, o: *mut SurfaceOut, mips: *mut Mip, cap: u32) -> i32;
    fn biscuit_addr_from_coords(lib: *mut c_void, s: *const SurfaceIn, c: *const Coord, addrs: *mut u64, n: u32) -> i32;
}

/// Error from the oracle: AddrLib missing, or a non-zero AddrLib return code.
pub type AddrResult<T> = Result<T, String>;

#[cfg(not(biscuit_addrlib))]
const UNAVAILABLE: &str = "AddrLib not built: set BISCUIT_ADDRLIB_DIR to mesa/src/amd/addrlib and rebuild";

/// One `ADDR_HANDLE` for one [`Chip`], created once and reused by every call. Not `Send`: one per thread.
pub struct AddrLib {
    raw: *mut c_void,
    chip: Chip,
}

impl AddrLib {
    /// `AddrCreate` for `chip`.
    pub fn new(chip: Chip) -> AddrResult<Self> {
        #[cfg(biscuit_addrlib)]
        {
            // SAFETY: `chip` is a live repr(C) value; the shim only reads it.
            let raw = unsafe { biscuit_addr_create(&chip) };
            if raw.is_null() { Err(format!("AddrCreate failed for {chip:?}")) } else { Ok(Self { raw, chip }) }
        }
        #[cfg(not(biscuit_addrlib))]
        {
            let _ = (chip, std::ptr::null_mut::<c_void>());
            Err(UNAVAILABLE.into())
        }
    }

    /// The chip this handle was created for.
    pub fn chip(&self) -> Chip {
        self.chip
    }

    /// `Addr2ComputeSurfaceInfo`: layout and per-mip info (`num_mips` entries).
    pub fn surface_info(&self, surface: &SurfaceIn) -> AddrResult<(SurfaceOut, Vec<Mip>)> {
        #[cfg(biscuit_addrlib)]
        {
            let mut out = SurfaceOut::default();
            let mut mips = vec![Mip::default(); 16];
            // SAFETY: `self.raw` is a live handle; all pointers reference live values; `mips` holds the 16 levels the
            // shim may write.
            let rc = unsafe { biscuit_addr_surface_info(self.raw, surface, &mut out, mips.as_mut_ptr(), 16) };
            mips.truncate(surface.num_mips.min(16) as usize);
            if rc == 0 { Ok((out, mips)) } else { Err(format!("Addr2ComputeSurfaceInfo returned {rc}")) }
        }
        #[cfg(not(biscuit_addrlib))]
        {
            let _ = (self.raw, surface);
            Err(UNAVAILABLE.into())
        }
    }

    /// `Addr2ComputeSurfaceAddrFromCoord` for each coordinate, in one call; `surface` is converted to convention (b).
    pub fn addr_from_coords(&self, surface: &SurfaceIn, coords: &[Coord]) -> AddrResult<Vec<u64>> {
        let n = u32::try_from(coords.len()).map_err(|_| "too many coordinates".to_string())?;
        let surface = surface.in_elements();
        #[cfg(biscuit_addrlib)]
        {
            let mut addrs = vec![0u64; coords.len()];
            // SAFETY: `self.raw` is a live handle; `coords` and `addrs` both hold `n` entries.
            let rc = unsafe { biscuit_addr_from_coords(self.raw, &surface, coords.as_ptr(), addrs.as_mut_ptr(), n) };
            if rc == 0 { Ok(addrs) } else { Err(format!("Addr2ComputeSurfaceAddrFromCoord returned {rc}")) }
        }
        #[cfg(not(biscuit_addrlib))]
        {
            let _ = (self.raw, surface, n);
            Err(UNAVAILABLE.into())
        }
    }

    /// Byte offset of one element.
    pub fn addr_from_coord(&self, surface: &SurfaceIn, coord: Coord) -> AddrResult<u64> {
        Ok(self.addr_from_coords(surface, &[coord])?[0])
    }
}

impl Drop for AddrLib {
    fn drop(&mut self) {
        #[cfg(biscuit_addrlib)]
        // SAFETY: `self.raw` came from `biscuit_addr_create` and is destroyed exactly once.
        unsafe {
            biscuit_addr_destroy(self.raw)
        };
    }
}
