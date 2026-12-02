// SPDX-License-Identifier: MIT OR Apache-2.0
// Minimal C shim over AMD AddrLib (Mesa src/amd/addrlib, MIT). Written for this project; it only calls the public
// AddrLib interface (docs/specs/04-offline-gfx103-oracle-and-addrlib-abi.md section B.3).
// Units: width, height, x and y are in elements (4x4 blocks for BCn) and bpp is bits per element.

#include "addrinterface.h"
#include "amdgpu_asic_addr.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifndef CIASICIDGFXENGINE_ARCTICISLAND
#define CIASICIDGFXENGINE_ARCTICISLAND 0x0000000D
#endif

extern "C" {

struct XbAddrChip { uint32_t family, revision, gb_addr_config; };
struct XbSurfaceIn {
    uint32_t swizzle_mode, resource_type, bpp, width, height, num_slices, num_mips, num_samples, pipe_bank_xor;
};
struct XbSurfaceOut {
    uint64_t surf_size, slice_size, base_align;
    uint32_t pitch, height, block_width, block_height, mip_chain_in_tail, first_mip_in_tail, equation_index;
};
struct XbMip { uint64_t offset; uint32_t pitch, height, depth; };

static VOID* ADDR_API biscuit_alloc(const ADDR_ALLOCSYSMEM_INPUT* in) { return std::malloc(in->sizeInBytes); }
static ADDR_E_RETURNCODE ADDR_API biscuit_free(const ADDR_FREESYSMEM_INPUT* in) { std::free(in->pVirtAddr); return ADDR_OK; }

static ADDR_HANDLE biscuit_create(const XbAddrChip* chip) {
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

static void biscuit_flags(ADDR2_SURFACE_FLAGS* flags) { flags->texture = 1; }

// Returns 0 on success, otherwise an ADDR_E_RETURNCODE (or -1 if AddrLib could not be created).
int biscuit_addr_surface_info(const XbAddrChip* chip, const XbSurfaceIn* s, XbSurfaceOut* o, XbMip* mips, uint32_t cap) {
    ADDR_HANDLE lib = biscuit_create(chip);
    if (!lib) return -1;
    ADDR2_MIP_INFO mip_info[16] = {};
    ADDR2_COMPUTE_SURFACE_INFO_INPUT in = {};
    ADDR2_COMPUTE_SURFACE_INFO_OUTPUT out = {};
    in.size = sizeof(in);
    out.size = sizeof(out);
    out.pMipInfo = mip_info;
    biscuit_flags(&in.flags);
    in.swizzleMode = static_cast<AddrSwizzleMode>(s->swizzle_mode);
    in.resourceType = static_cast<AddrResourceType>(s->resource_type);
    in.format = ADDR_FMT_INVALID;
    in.bpp = s->bpp;
    in.width = s->width;
    in.height = s->height;
    in.numSlices = s->num_slices;
    in.numMipLevels = s->num_mips > 16 ? 16 : s->num_mips;
    in.numSamples = s->num_samples;
    ADDR_E_RETURNCODE rc = Addr2ComputeSurfaceInfo(lib, &in, &out);
    if (rc == ADDR_OK) {
        *o = XbSurfaceOut{out.surfSize, out.sliceSize, out.baseAlign, out.pitch, out.height, out.blockWidth,
                          out.blockHeight, out.mipChainInTail, out.firstMipIdInTail, out.equationIndex};
        for (uint32_t i = 0; i < in.numMipLevels && i < cap; i++) {
            mips[i] = XbMip{mip_info[i].macroBlockOffset + mip_info[i].mipTailOffset, mip_info[i].pitch,
                            mip_info[i].height, mip_info[i].depth};
        }
    }
    AddrDestroy(lib);
    return static_cast<int>(rc);
}

int biscuit_addr_from_coord(const XbAddrChip* chip, const XbSurfaceIn* s, uint32_t x, uint32_t y, uint32_t slice,
                       uint32_t mip, uint64_t* addr) {
    ADDR_HANDLE lib = biscuit_create(chip);
    if (!lib) return -1;
    ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_INPUT in = {};
    ADDR2_COMPUTE_SURFACE_ADDRFROMCOORD_OUTPUT out = {};
    in.size = sizeof(in);
    out.size = sizeof(out);
    biscuit_flags(&in.flags);
    in.x = x;
    in.y = y;
    in.slice = slice;
    in.mipId = mip;
    in.swizzleMode = static_cast<AddrSwizzleMode>(s->swizzle_mode);
    in.resourceType = static_cast<AddrResourceType>(s->resource_type);
    in.bpp = s->bpp;
    in.unalignedWidth = s->width;
    in.unalignedHeight = s->height;
    in.numSlices = s->num_slices;
    in.numMipLevels = s->num_mips;
    in.numSamples = s->num_samples;
    in.pipeBankXor = s->pipe_bank_xor;
    ADDR_E_RETURNCODE rc = Addr2ComputeSurfaceAddrFromCoord(lib, &in, &out);
    if (rc == ADDR_OK) *addr = out.addr;
    AddrDestroy(lib);
    return static_cast<int>(rc);
}

}  // extern "C"
