//! Safe wrapper over the AddrLib shim (`shim/biscuit_addr_shim.cpp`), used only as a tiling oracle for the detiler.
//!
//! Units: `width`, `height`, `x`, `y` are in elements (4x4 blocks for BCn); `bpp` is bits per element.
//! Chip parameters default to a PC Navi21 (RDNA2) configuration taken from Mesa. Console values are retail/NDA
//! knowledge and out of bounds (`docs/specs/04` §B.7); the non-XOR swizzle modes do not depend on them.

/// Chip identity passed to `AddrCreate`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Chip {
    /// `chipFamily` (`FAMILY_NV` = 0x8F for RDNA1/RDNA2).
    pub family: u32,
    /// `chipRevision` (external revision; Navi21 is 0x28..0x32).
    pub revision: u32,
    /// `GB_ADDR_CONFIG` register value.
    pub gb_addr_config: u32,
}

impl Default for Chip {
    fn default() -> Self {
        Self { family: 0x8F, revision: 0x28, gb_addr_config: 0x444 }
    }
}

/// Surface description (mirrors `XbSurfaceIn`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfaceIn {
    /// `AddrSwizzleMode` value, e.g. 9 = `ADDR_SW_64KB_S`, 25 = `ADDR_SW_64KB_S_X` (addrtypes.h).
    pub swizzle_mode: u32,
    /// `AddrResourceType`: 0 = 1D, 1 = 2D, 2 = 3D.
    pub resource_type: u32,
    /// Bits per element (64 for BC1/BC4, 128 for BC2/3/5/6H/7).
    pub bpp: u32,
    /// Mip 0 width in elements.
    pub width: u32,
    /// Mip 0 height in elements.
    pub height: u32,
    /// Array slices or depth.
    pub num_slices: u32,
    /// Mip levels (at most 16).
    pub num_mips: u32,
    /// Samples (1 for textures).
    pub num_samples: u32,
    /// Pipe/bank XOR, only meaningful for `_X` modes.
    pub pipe_bank_xor: u32,
}

/// Surface layout (mirrors `XbSurfaceOut`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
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
}

/// One mip level (mirrors `XbMip`); `offset` already includes the mip-tail offset.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Mip {
    /// Byte offset from the surface base.
    pub offset: u64,
    /// Pitch in elements.
    pub pitch: u32,
    /// Height in elements.
    pub height: u32,
    /// Depth.
    pub depth: u32,
}

#[cfg(biscuit_addrlib)]
unsafe extern "C" {
    fn biscuit_addr_surface_info(chip: *const Chip, s: *const SurfaceIn, o: *mut SurfaceOut, mips: *mut Mip, cap: u32) -> i32;
    fn biscuit_addr_from_coord(chip: *const Chip, s: *const SurfaceIn, x: u32, y: u32, slice: u32, mip: u32, addr: *mut u64) -> i32;
}

/// Error from the oracle: AddrLib missing, or a non-zero AddrLib return code.
pub type AddrResult<T> = Result<T, String>;

/// Computes the surface layout and per-mip offsets.
pub fn surface_info(chip: &Chip, surface: &SurfaceIn) -> AddrResult<(SurfaceOut, Vec<Mip>)> {
    #[cfg(biscuit_addrlib)]
    {
        let mut out = SurfaceOut::default();
        let mut mips = vec![Mip::default(); 16];
        // SAFETY: all pointers reference live values; `mips` has room for the 16 levels the shim may write.
        let rc = unsafe { biscuit_addr_surface_info(chip, surface, &mut out, mips.as_mut_ptr(), 16) };
        mips.truncate(surface.num_mips.min(16) as usize);
        if rc == 0 { Ok((out, mips)) } else { Err(format!("Addr2ComputeSurfaceInfo returned {rc}")) }
    }
    #[cfg(not(biscuit_addrlib))]
    {
        let _ = (chip, surface);
        Err("AddrLib not built: set BISCUIT_ADDRLIB_DIR to mesa/src/amd/addrlib and rebuild".into())
    }
}

/// Byte offset of element (`x`, `y`) in `slice` of mip `mip`.
pub fn addr_from_coord(chip: &Chip, surface: &SurfaceIn, x: u32, y: u32, slice: u32, mip: u32) -> AddrResult<u64> {
    #[cfg(biscuit_addrlib)]
    {
        let mut addr = 0u64;
        // SAFETY: all pointers reference live values.
        let rc = unsafe { biscuit_addr_from_coord(chip, surface, x, y, slice, mip, &mut addr) };
        if rc == 0 { Ok(addr) } else { Err(format!("Addr2ComputeSurfaceAddrFromCoord returned {rc}")) }
    }
    #[cfg(not(biscuit_addrlib))]
    {
        let _ = (chip, surface, x, y, slice, mip);
        Err("AddrLib not built: set BISCUIT_ADDRLIB_DIR to mesa/src/amd/addrlib and rebuild".into())
    }
}
