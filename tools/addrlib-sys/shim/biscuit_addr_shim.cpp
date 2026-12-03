// SPDX-License-Identifier: MIT OR Apache-2.0
// Minimal C shim over AMD AddrLib (Mesa src/amd/addrlib, MIT). Written for this project; it only calls the public
// AddrLib interface (docs/specs/04-offline-gfx103-oracle-and-addrlib-abi.md section B.3).
// Surface info: a BCn `format` selects convention (a) of spec 04 B.5 (pixel dims, bpp 0); otherwise dims and bpp are
// in elements. Addr-from-coord always takes convention (b) (element dims, bpp per element); the Rust side converts.
// Fragments equal samples (no EQAA); `num_slices` is the depth of a 3D surface; `sample` is the fragment coordinate.

#include "addrinterface.h"
#include "amdgpu_asic_addr.h"

#include <cstdint>
#include <cstdlib>

#ifndef CIASICIDGFXENGINE_ARCTICISLAND
#define CIASICIDGFXENGINE_ARCTICISLAND 0x0000000D
#endif

extern "C" {

struct XbAddrChip { uint32_t family, revision, gb_addr_config; };
struct XbSurfaceIn {
    uint32_t swizzle_mode, resource_type, format, bpp, width, height, num_slices, num_mips, num_samples, pipe_bank_xor;
};
struct XbSurfaceOut {
    uint64_t surf_size, slice_size, base_align;
    uint32_t pitch, height, bpp, block_width, block_height, mip_chain_in_tail, first_mip_in_tail, equation_index;
    uint32_t block_slices;
};
struct XbMip {
    uint64_t macro_block_offset;
    uint32_t mip_tail_offset, tail_x, tail_y, tail_z, pitch, height, depth, equation_index;
};
struct XbCoord { uint32_t x, y, slice, mip, sample; };

static VOID* ADDR_API biscuit_alloc(const ADDR_ALLOCSYSMEM_INPUT* in) { return std::malloc(in->sizeInBytes); }
static ADDR_E_RETURNCODE ADDR_API biscuit_free(const ADDR_FREESYSMEM_INPUT* in) { std::free(in->pVirtAddr); return ADDR_OK; }

// Returns an AddrLib handle, or null. Released with biscuit_addr_destroy.
void* biscuit_addr_create(const XbAddrChip* chip) {
    ADDR_CREATE_INPUT in = {};
    ADDR_CREATE_OUTPUT out = {};
    in.size = sizeof(in);
    out.size = sizeof(out);
    in.chipEngine = CIASICIDGFXENGINE_ARCTICISLAND;
    in.chipFamily = chip->family;
    in.chipRevision = chip->revision;
    in.regValue.gbAddrConfig = chip->gb_addr_config;
    in.callbacks.allocSysMem = biscuit_alloc;
    in.callbacks.freeSysMem = biscuit_free;
    return AddrCreate(&in, &out) == ADDR_OK ? out.hLib : nullptr;
}

void biscuit_addr_destroy(void* lib) {
    if (lib) AddrDestroy(lib);
}

// Returns 0 on success, otherwise an ADDR_E_RETURNCODE.
int biscuit_addr_surface_info(void* lib, const XbSurfaceIn* s, XbSurfaceOut* o, XbMip* mips, uint32_t cap) {
    ADDR2_MIP_INFO mip_info[16] = {};
    ADDR2_COMPUTE_SURFACE_INFO_INPUT in = {};
    ADDR2_COMPUTE_SURFACE_INFO_OUTPUT out = {};
    in.size = sizeof(in);
    out.size = sizeof(out);
    out.pMipInfo = mip_info;
    in.flags.texture = 1;
    in.swizzleMode = static_cast<AddrSwizzleMode>(s->swizzle_mode);
    in.resourceType = static_cast<AddrResourceType>(s->resource_type);
    in.format = static_cast<AddrFormat>(s->format);
    in.bpp = s->bpp;
    in.width = s->width;
    in.height = s->height;
    in.numSlices = s->num_slices;
    in.numMipLevels = s->num_mips > 16 ? 16 : s->num_mips;
    in.numSamples = s->num_samples;
    in.numFrags = s->num_samples;
    ADDR_E_RETURNCODE rc = Addr2ComputeSurfaceInfo(lib, &in, &out);
    if (rc != ADDR_OK) return static_cast<int>(rc);
    o->surf_size = out.surfSize;
    o->slice_size = out.sliceSize;
    o->base_align = out.baseAlign;
    o->pitch = out.pitch;
    o->height = out.height;
    o->bpp = out.bpp;
    o->block_width = out.blockWidth;
    o->block_height = out.blockHeight;
    o->mip_chain_in_tail = out.mipChainInTail;
    o->first_mip_in_tail = out.firstMipIdInTail;
    o->equation_index = out.equationIndex;
    o->block_slices = out.blockSlices;
    for (uint32_t i = 0; i < in.numMipLevels && i < cap; i++) {
        const ADDR2_MIP_INFO& m = mip_info[i];
        mips[i].macro_block_offset = m.macroBlockOffset;
        mips[i].mip_tail_offset = m.mipTailOffset;
        mips[i].tail_x = m.mipTailCoordX;
        mips[i].tail_y = m.mipTailCoordY;
        mips[i].tail_z = m.mipTailCoordZ;
        mips[i].pitch = m.pitch;
        mips[i].height = m.height;
        mips[i].depth = m.depth;
        mips[i].equation_index = m.equationIndex;
    }
    return 0;
}

// Byte offsets of `n` elements of one surface. Returns 0, or the first non-OK ADDR_E_RETURNCODE (addrs[i] then stops).
int biscuit_addr_from_coords(void* lib, const XbSurfaceIn* s, const XbCoord* coords, uint64_t* addrs, uint32_t n) {
    ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT in = {};
    in.size = sizeof(in);
    in.flags.texture = 1;
    in.swizzleMode = static_cast<AddrSwizzleMode>(s->swizzle_mode);
    in.resourceType = static_cast<AddrResourceType>(s->resource_type);
    in.bpp = s->bpp;
    in.unalignedWidth = s->width;
    in.unalignedHeight = s->height;
    in.numSlices = s->num_slices;
    in.numMipLevels = s->num_mips;
    in.numSamples = s->num_samples;
    in.numFrags = s->num_samples;
    in.pipeBankXor = s->pipe_bank_xor;
    for (uint32_t i = 0; i < n; i++) {
        ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT out = {};
        out.size = sizeof(out);
        in.x = coords[i].x;
        in.y = coords[i].y;
        in.slice = coords[i].slice;
        in.mipId = coords[i].mip;
        in.sample = coords[i].sample;
        ADDR_E_RETURNCODE rc = Addr2ComputeSurfaceAddrFromCoord(lib, &in, &out);
        if (rc != ADDR_OK) return static_cast<int>(rc);
        addrs[i] = out.addr;
    }
    return 0;
}

}  // extern "C"
