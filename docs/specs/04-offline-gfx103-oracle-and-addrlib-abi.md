# 04 – Offline gfx1030 code-gen oracle & standalone AddrLib ABI (design research, nothing built or run)

Status: research note for Gate 2 inputs. Every command below is **proposed, not run**. Labels: **V** = VERIFIED by reading
the cited source at the recorded commit; **U** = UNVERIFIED (doc claim, memory, or inference).
Sources (all public, open source; read-only sparse clones, no build scripts executed):
`mesa` = gitlab mesa/mesa @ `7450d24e6b26` · `llpc` = GPUOpen-Drivers/llpc @ `40cb8d95ad8d` (2025-04-29) ·
`rga` = GPUOpen-Tools/radeon_gpu_analyzer @ `6699023a1881` · `llvm` = llvm-project @ `583cb682ab21`, file
`llvm/docs/AMDGPUUsage.md` (the former `.rst`, now Markdown; cited as `AU:<line>`).
Provenance tier for everything here: public spec / vendor-published open source. No retail or console material.

## A. Offline gfx1030 machine code without an AMD GPU

### A.1 Route matrix
| Route | Licence | Inputs | Stages | gfx1030 / wave | Output | Needs GPU/driver? | OS |
|---|---|---|---|---|---|---|---|
| LLVM `llc`/`clang`/`llvm-mc` | Apache-2.0 WITH LLVM-exception (llvm/LICENSE.TXT:2) **V** | LLVM IR; OpenCL/HIP via clang; hand ISA via llvm-mc | IR CCs `amdgpu_vs/gs/hs/ls/es/ps/cs` (AU:3621-3700) **V** | `-mcpu=gfx1030` (AU:847); wave32 native, `+wavefrontsize64` opt-in (AU:1499-1502) **V** | ELF code object (+PAL msgpack note for `amdpal`, AU:16586-16600) | No **V** (pure compiler) | Win+Linux **U** (Win installer may omit `llc`/`llvm-mc`; build from source if so) |
| AMD LLPC `amdllpc` | MIT (llpc LICENSE:1-3) **V**; bundles SPIRV-LLVM translator (NCSA) (llpc README.md:15) | GLSL (needs spvgen), SPIR-V bin/text, `.pipe` (llpc/docs/amdllpc.md:3,142-152) **V** | all graphics + compute (file kinds .vert…comp, amdllpc.md:126-141) **V** | `-gfxip=10.3.0` (amdllpc.md:71) **V**; wave via pipeline option `waveSize` (llpc include/vkgcDefs.h:845) **V**, `.pipe` key spelling **U** | ELF + PAL metadata; `-emit-llvm` IR (amdllpc.md:3,98-100) **V** | No (offline by design; only amber tests need a GPU, amdllpc.md:18) **V** | Linux+Win (RGA ships both binaries, see below) **V** |
| RGA CLI | Source MIT (rga LICENSE.txt:1-3) **V**; release bundles `amdvlk64` under AMD GPU-PRO EULA (rga EULA.txt, UTF-16, l.1) **V** | GLSL/SPIR-V, OpenCL, DX11/DX12, code-object binary | per mode | vk-offline lists **gfx1030 as unsupported** (be_program_builder_vk_offline.cpp:27-40) **V** | ISA text, stats | Offline modes: Vulkan-offline, OpenCL, OpenGL, DX11, binary-analysis (README.md:38-43) **V**; Vulkan "live" mode on non-AMD hosts uses the bundled driver (README.md:48-51) **V** | Win 11 + Ubuntu 24.04 (README.md:34-35) **V** |
| Mesa RADV/ACO + drm-shim | MIT (drm-shim/meson.build:1-2; common/amdgpu_devices.c:1-3) **V** | SPIR-V via any Vulkan app (GLSL/HLSL→SPIR-V via glslang/DXC) | all Vulkan stages | `AMDGPU_GPU_ID=navi21` (see A.5) **V**; wave per stage via `RADV_PERFTEST` | ACO disasm on stderr | No GPU; fake render node via libc interception | **Linux/glibc only** (src/drm-shim/README.md "Limitations") **V** |

### A.2 LLVM direct
- Proposed: `llc -mtriple=amdgcn-amd-amdpal -mcpu=gfx1030 [-mattr=+wavefrontsize64] -filetype=obj s.ll -o s.o`;
  `clang -x cl -target amdgcn-amd-amdhsa -mcpu=gfx1030 -nogpulib -c k.cl -o k.o` (compute only);
  `llvm-mc -triple=amdgcn-amd-amdpal -mcpu=gfx1030 -show-encoding x.s` (assemble);
  `llvm-objdump -d --mcpu=gfx1030 s.o` / `llvm-mc -disassemble -triple=amdgcn -mcpu=gfx1030 < hex.txt`.
- OS `amdpal` = "graphic shaders and compute kernels on AMD's PAL runtime" (AU:145-146); `mesa3d` likewise for Mesa (AU:147-148). **V**
- Graphics CCs are documented only as "Used for Mesa/AMDPAL pixel shaders. ..TODO:: Describe." (AU:3621-3700). **V** In practice
  (**U**, from LLVM backend behaviour, not doc): `inreg` arguments → user SGPRs, others → VGPRs; PS input VGPR enables follow
  the `InitialPSInputAddr` attribute (AU:3523-3525) and `amdgpu-color-export`/`amdgpu-depth-export` decide null exports on
  early kill (AU:3515-3522) **V**. Exports must be written as `llvm.amdgcn.exp*` intrinsics by hand.
- PAL ABI: user data = 128 virtual entries mapped to physical SPI `USER_DATA` registers through the `.registers`
  metadata map; registers 0/1 reserved (AU:16972-17000); optional per-shader table in `.data` (AU:17082-17092). **V**
- Verdict: real graphics-stage code from bare IR is possible but laborious (hand-written prologue args, exports,
  no NGG lowering – that lives in LLPC/ACO front ends). Best use: **llvm-mc/llvm-objdump as ISA encode/decode oracle**,
  and `llc` on IR emitted by LLPC (`-emit-llvm`) or RADV's LLVM path (`RADV_DEBUG=llvm`, radv_instance.c:63 **V**).

### A.3 LLPC `amdllpc`
- Proposed: `amdllpc -gfxip=10.3.0 -auto-layout-desc -v -o=s.elf s.frag` and `amdllpc -gfxip=10.3.0 -o=p.elf p.pipe`.
  `-auto-layout-desc` defaults true for single shaders, false for `.pipe` (amdllpc.md:80) **V**; `-v` disassembly text **U**.
- Build: needs a full LLVM source tree via `LLPC_LLVM_SRC_PATH` (llpc cmake/llvm.cmake:29-30,81), defaulting to
  `imported/llvm-project` or `XGL_LLVM_SRC_PATH` (cmake/findllvm.cmake:26-30) **V**. Whether upstream LLVM suffices or
  AMD's `GPUOpen-Drivers/llvm-project` fork is required: **U** (driver build uses the fork via repo manifest). GLSL input
  needs spvgen/glslang/SPIRV-Tools (amdllpc.md:23-32,148-152) **V**. "Standalone build … same requirements as an LLVM
  build" (amdllpc.md:41-51) **V**.
- Risk: last commit 2025-04-29 at clone time; AMDVLK reportedly discontinued in 2025 **U** → pin a tag, expect bit-rot.
- Pre-built `amdllpc` / `amdllpc.exe` exist in rga `external/vulkan_offline/{linux,windows}` (git ls-tree) **V**; their
  build provenance/licence file is not in that folder **U**.

### A.4 RGA
- `vk-offline` (wraps amdllpc: `--gfxip=… --auto-layout-desc`, be_program_builder_vk_offline.cpp:255-302) excludes gfx1030
  (:27-40) **V** → gfx1030 graphics only via Vulkan live mode with bundled `amdvlk64`. That binary's EULA grants use
  "solely in conjunction with systems that include or incorporate AMD processors" (EULA l.17), forbids distribution
  (l.23) and disassembly of the Software (l.24) **V**. → **Not acceptable for CI or redistribution; legal review before
  even local use on a non-AMD host.** OpenCL mode (LLVM "Lightning") ≡ route A.2 compute. Binary-analysis mode is a
  convenient second disassembler for our own code objects.

### A.5 Mesa RADV/ACO under drm-shim
- Build option `-Dtools=drm-shim` (meson.options:563-570) **V** plus `-Dvulkan-drivers=amd` **U**. Library
  `libamdgpu_noop_drm_shim.so` = shim + `common/amdgpu_devices.c` (drm-shim/meson.build:13-19) **V**.
- Selection: `debug_get_option("AMDGPU_GPU_ID", "renoir")` (amdgpu_noop_drm_shim.c:247), case-insensitive match on
  device name (:221-240) **V**. Table has `navi10`, `navi21`, `vangogh`, `rembrandt`, `navi31`, … (amdgpu_devices.c:1770,
  1899, 2028…) **V**. navi21: family NV, external_rev 0x29 (:1938-1940), GB_ADDR_CONFIG reg 0x263e = `0x00000444`
  (:1931-1934) served to `ac_linux_drm.c:730` **V**. `AMD_FORCE_FAMILY` now prints "has been removed. Please use AMDGPU
  drm-shim" (ac_gpu_info.c:234-238) **V**.
- Dump: `RADV_DEBUG=shaders` = OPT2 range VS…CS+NIR+ASM+BACKEND_IR (radv_instance.c:47; radv_instance.h:69-80) **V**.
  ACO text disassembly uses LLVM's MC disassembler when `AMD_LLVM_AVAILABLE`, else shells out to `clrxdisasm`
  (compiler/aco_print_asm.cpp:11,177-208,274-358) **V** → build Mesa with LLVM enabled.
- Proposed: `LD_PRELOAD=$P/libamdgpu_noop_drm_shim.so AMDGPU_GPU_ID=navi21 RADV_DEBUG=shaders RADV_PERFTEST=cswave32
  fossilize-replay pipelines.foz 2> dump.txt` (any Vulkan app works; fossilize interplay **U**).
- Linux only (glibc interception, src/drm-shim/README.md:10-16) **V**; WSL2 untested **U**.

### A.6 ABI caveats vs console-compiled shaders
- User-SGPR/descriptor layout is **runtime-defined**, differs per compiler: PAL user-data remap (AU:16972+), RADV
  `add_ud_arg`/`declare_global_input_sgprs` (radv_shader_args.c:64-145), LLPC user-data nodes (llpc docs/). The lifter must
  take initial SGPR/VGPR state as a declared input contract; the console's own layout is retail/NDA-derived → not harvested.
- Wave size: RADV defaults wave64 for CS/PS/GE on GFX10+, wave32 only via `cswave32/pswave32/gewave32`; RT wave32
  (radv_physical_device.c:2862-2886; radv_instance.c:132-134) **V**. LLVM defaults wave32 (AU:1502) **V**. Test both.
- Geometry path: RADV uses NGG on GFX10+ except Navi14 (radv_physical_device.c:2845-2847) **V** → VS/TES/GS appear as
  NGG primitive shaders (GS hw stage, `s_sendmsg` alloc + `exp pos/prim`); bare `llc amdgpu_vs` gives legacy VS **U**.
- Prologs/epilogs: RADV can compile separate PS epilogs (radv_shader_args.c:1066) and VS prologs **V**; LLPC may emit
  relocatable/partial ELFs (llpc docs/DdnRelocatableShaderElf.md) **V**; lifter must follow `s_setpc`/`s_swappc` joins.
- Idioms differ (exec save/restore, `s_and_saveexec` vs `s_cbranch_execz` layout, WQM/demote, waitcnt placement,
  scalarisation) – ACO EXEC catalogue in notes/vkd3d-mesa.md §H. Treat each compiler as a separate corpus.

### A.7 Recommendation
- **Primary (Linux CI, also WSL2 if it works):** Mesa RADV+ACO via drm-shim `navi21` – MIT, closest to a shipping RDNA2
  Vulkan driver, every stage, wave32/64 switchable, LLVM-backend comparison via `RADV_DEBUG=llvm`.
- **Secondary (native Windows on the RTX 5070 box):** LLVM `llvm-mc`/`llvm-objdump` as encode/decode oracle + `amdllpc`
  built from source (MIT) for full graphics pipelines. Avoid RGA's bundled amdvlk (EULA).
- Workflow (proposed): 1) Author HLSL/GLSL (own code or public samples, e.g. Vulkan/DirectX samples) → SPIR-V with
  DXC `-spirv`/glslang; `spirv-val`. 2) Compile on Linux CI via drm-shim RADV (wave32 and wave64) and amdllpc
  `-gfxip=10.3.0`. 3) Capture ISA text + raw code bytes (RADV dump / ELF `.text`). 4) Re-assemble the text with
  `llvm-mc -mcpu=gfx1030` and byte-compare to confirm the decode oracle. 5) Feed bytes + declared entry SGPR/VGPR contract
  (derived from the compiler's documented user-data map) to the lifter. 6) Lifter emits SPIR-V → `spirv-val`. 7) Run
  original SPIR-V and lifted SPIR-V on the RTX 5070 with identical inputs (compute: buffer diff; graphics: image diff,
  RenderDoc capture). 8) Archive corpus hash + tool commits for reproducibility.

## B. Standalone AddrLib (mesa `src/amd/addrlib`)

### B.1 Licence – `Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.` / `SPDX-License-Identifier:
MIT` (addrlib/inc/addrinterface.h:4-5; src/gfx10/gfx10addrlib.cpp:4-5) **V**. MIT is compatible with MIT OR Apache-2.0;
keep the notice in a third-party directory.

### B.2 Files & dependencies
- meson file list (addrlib/meson.build:4-47) **V**: inc/{addrinterface,addrtypes}.h; src/addrinterface.cpp; core/{addrcommon.h,
  addrelemlib, addrlib, addrlib1, addrlib2, addrlib3, addrobject, addrswizzler(+simd.h), coord}; gfx9/gfx10/gfx11/gfx12;
  r800/{ci,egb,si}addrlib; amdgpu_asic_addr.h; chip/*/…_gb_reg.h.
- No Mesa includes: only `addr*`/chip headers plus libc, `<intrin.h>`/`<immintrin.h>`/NEON in addrswizzlersimd.h
  (grep of all `#include`s) **V**. So it compiles without Mesa **V (static)**; the meson `inc_amd_common` include path is unused.
- GFX10-only trim: `Lib::Create` references Si/Ci/Gfx9/Gfx11/Gfx12 `HwlInit` (core/addrlib.cpp:196-245) and
  addrinterface.cpp includes addrlib1.h/addrlib3.h (:15-20) → either compile all files (simplest) or add tiny stubs
  returning NULL for the other HwlInit factories **U** (not tried).
- Required defines (meson.build:50-67): `-DADDR_FASTCALL=`, `-DLITTLEENDIAN_CPU` (else `#error`, gfx12_gb_reg.h:22-25),
  `-DDEBUG=0|1`, optional `-DADDR_ALLOW_SIMD=1` on x86/aarch64 **V**.

### B.3 C ABI (addrlib/inc/addrinterface.h) **V**
- `AddrCreate(const ADDR_CREATE_INPUT*, ADDR_CREATE_OUTPUT*)` (:456); `AddrDestroy(ADDR_HANDLE)` (:473).
  `ADDR_CREATE_INPUT` (:412-424): `size`; `chipEngine` (= `CIASICIDGFXENGINE_ARCTICISLAND` 0xD, core/addrlib.h:30-31, for
  GFX9+); `chipFamily` (`FAMILY_NV` 0x8F, amdgpu_asic_addr.h:27); `chipRevision` (external rev; Navi21 range 0x28-0x32,
  :95); `callbacks{allocSysMem,freeSysMem,debugPrint}` (:311-316, alloc/free mandatory, addrlib.cpp:187-189);
  `createFlags`; `regValue.gbAddrConfig` (:378); `hClient`; `minPitchAlignPixels`.
- `Addr2ComputeSurfaceInfo` (:2672). In (:2565-2582): `flags` (ADDR2_SURFACE_FLAGS, e.g. `color`,`texture`,`prt`),
  `swizzleMode`, `resourceType`, `format` (ADDR_FMT_*, may be INVALID), `bpp` (bits/element), `width/height` (mip0 pixels),
  `numSlices`, `numMipLevels`, `numSamples`, `numFrags`, `pitchInElement`, `sliceAlign`. Out (:2620-2662): `pitch`/`height`
  (elements), `numSlices`, `mipChainPitch/Height/Slice`, `sliceSize`, `surfSize`, `baseAlign`, `bpp`, `blockWidth/Height/
  Slices` (elements per swizzle block), `pMipInfo` (caller array of numMipLevels), `equationIndex`, `mipChainInTail`,
  `firstMipIdInTail`. `ADDR2_MIP_INFO` (:2593-2609): pitch, height, depth, `offset` (descriptor use only), `macroBlockOffset`,
  `mipTailOffset`, `mipTailCoordX/Y/Z`, `equationIndex`.
- `Addr2ComputeSurfaceAddrFromCoord` (:2740). In (:2689-2712): `x,y` (elements), `slice`, `sample`, `mipId`, `swizzleMode`,
  `flags`, `resourceType`, `bpp`, `unalignedWidth/Height` (mip0, elements), `numSlices`, `numMipLevels`, `numSamples`,
  `numFrags`, `pipeBankXor`, `pitchInElement`. Out: `addr` (byte offset), `bitPosition`, `prtBlockIndex` (:2724-2730).
- `Addr2GetPreferredSurfaceSetting` (:4173): in (:4111-4141) flags, resourceType, format, `forbiddenBlock`,
  `preferredSwSet`, `noXor`, bpp, dims, `useBlockBasedHeuristic`; out `swizzleMode`, `resourceType`, `validBlockSet` (:4155+).
- `Addr2ComputePipeBankXor` (:3827): in `surfIndex`, flags, swizzleMode, resourceType, format, samples (:3791-3803);
  out `pipeBankXor` (:3816).
- ac_surface.c usage: create (ac_surface.c:1106-1147: family_id, chip_external_rev, gb_addr_config, ARCTICISLAND if
  ≥FAMILY_AI); preferred mode (:2638); surface info + mip array (:2894-2975); pipe-bank xor (:3063, :3263); per-pixel
  address (:5265-5283).

### B.4 Enums – `AddrSwizzleMode` (addrtypes.h:225-276) **V**: LINEAR 0; 256B_S 1, 256B_D 2; 4KB_Z/S/D/R 4-7; 64KB_Z/S/D/R
8-11; 64KB_Z_T/S_T/D_T/R_T 16-19; 4KB_Z_X/S_X/D_X/R_X 20-23; 64KB_Z_X/S_X/D_X/R_X 24-27; VAR_Z_X = MISCDEF28, VAR_R_X =
MISCDEF31 (aliased with 256KB_*_X for GFX11); LINEAR_GENERAL 32. `AddrResourceType` TEX_1D 0, TEX_2D 1, TEX_3D 2
(:307-312). Valid modes per (gfx10, type, bpp) are decided inside gfx10addrlib – query, don't assume.

### B.5 Block-compressed – two equivalent conventions **V**: (a) `format=ADDR_FMT_BC1..BC7` (addrtypes.h:429-435), pixel
dims, `bpp` left 0 (ac_surface.c:3375-3379,3414-3415); AddrLib's ElemLib sets bpp 64/128 and expandX/Y=4 and divides
(addrelemlib.cpp:1451-1477; addrlib2.cpp:174-200). Outputs `pitch/height` are then in 4×4 blocks (addrinterface.h:2617-2626).
(b) For AddrFromCoord there is no format: ac_surface passes `bpp=bpe*8` (bytes per block) and dims `DIV_ROUND_UP(w, blk_w)`
(ac_surface.c:5268-5277). Detiler rule: work in element (=block) units everywhere.

### B.6 Mip tail – use `pMipInfo[i]`; for any level (incl. `i ≥ firstMipIdInTail`) byte offset from surface base =
`macroBlockOffset + mipTailOffset` (exactly how ac_surface fills `prt_level_offset`, ac_surface.c:2908) **V**; tail mips also
carry `mipTailCoordX/Y/Z` (element coords inside the tail block). `offset` is documented as descriptor-only (:2601-2603).
Cross-check every texel with Addr2ComputeSurfaceAddrFromCoord(mipId=i).

### B.7 Chip parameters
- `HwlInitGlobalParams` decodes `gbAddrConfig` (gfx10addrlib.cpp:834-960): NUM_PIPES, PIPE_INTERLEAVE_SIZE (asserted 256B,
  :902-905), MAX_COMPRESSED_FRAGS, NUM_PKRS (RB+ only, :943-947) **V**; field layout GB_ADDR_CONFIG_GFX10
  bits [2:0][5:3][7:6][10:8] (chip/gfx10/gfx10_gb_reg.h:28-37) **V**. RB+ (`supportRbPlus`) set per family/revision,
  Navi21 = 1 (gfx10addrlib.cpp:1024-1026) **V**, selecting *_RBPLUS_* pattern tables.
- PC values: Mesa reads GB_ADDR_CONFIG from the kernel (ac_linux_drm.c:730 reg 0x263e → ac_gpu_info.c:466). Public PC
  Navi21 (RX 6800/6900) dump in drm-shim: `0x00000444` (amdgpu_devices.c:1932) → 16 pipes, 256B interleave, 2 compressed
  frags, 16 PKRs (decoded from the bitfields above) **V**.
- **Warning:** console GB_ADDR_CONFIG / family / revision are retail- or NDA-derived and **out of bounds**; we may only
  validate against PC parameter sets. Non-XOR modes (LINEAR, 256B_*, 4KB_S/D, 64KB_S/D, *_T) do not depend on pipes/PKRs;
  `_X` modes do (pipe/bank XOR bits) – any console-specific value must come from a lawful public source or stay a parameter.

### B.8 Oracle workflow for the detiler (proposed)
1. Vendor addrlib sources (MIT) into a separate oracle tool outside the runtime; build with B.2 defines.
2. AddrCreate with PC Navi21 params (FAMILY_NV, rev 0x29, gbAddrConfig 0x444) and a non-RB+ PC set (navi10) as control.
3. For each (type, swizzleMode, bpp 8..128, BCn, dims incl. non-pow2, mips, slices, samples) call ComputeSurfaceInfo.
4. Dump a golden table: surfSize, pitch/height, block dims, per-mip macroBlockOffset+mipTailOffset, firstMipIdInTail.
5. Sample AddrFromCoord on a coordinate lattice (corners, block edges, tail mips, random) → `(x,y,z,s,mip)→addr` vectors.
6. Detiler (implemented from our own spec note, not from addrlib code) must match the vectors bit-exactly; run swizzle
   round-trip (tile→untile) on random payloads.
7. Pin mesa commit + golden hashes; regenerate only when the commit changes.

## Open questions
- Does `amdllpc` still build against current upstream LLVM, or only AMD's fork at a matching tag? Windows build effort?
- Exact `.pipe` key for wave size and whether `amdllpc -v` prints full disassembly at gfxip 10.3.
- Does drm-shim + RADV work under WSL2 (glibc LD_PRELOAD, `/dev/dri` faking)?
- Fossilize/vkrunner vs. a 100-line Vulkan harness as the RADV driver app (must stay out of the runtime repo).
- Which console swizzle modes/XOR parameters are documented publicly at all; until known, detiler takes them as inputs.
- Licence status of RGA's prebuilt `external/vulkan_offline/*/amdllpc*` binaries (no licence file found beside them).
