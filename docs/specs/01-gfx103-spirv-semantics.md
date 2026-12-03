# 01 – GFX10.3 ALU semantics vs SPIR-V 1.6 / Vulkan: mismatch matrix

Status: research note, design phase (no code). Applies to the GFX10.3 → SSA IR → SPIR-V 1.6 lifter.
Labels: **V** = VERIFIED (I read the cited text), **U** = UNVERIFIED (recalled from the AMD RDNA2 ISA guide or inferred;
needs the oracle fixtures in §4 before anything relies on it). Access date for all web sources: 2026-12-01.

## 0. Sources (keys used below)
| Key | Source |
|---|---|
| X | AMD machine-readable ISA, `amdgpu_isa_rdna2.xml` in `AMD_GPU_MR_ISA_XML_2026_08_06.zip` (from `gpuopen.com/download/machine-readable-isa/latest/`, sha256 `82404f11…c082e2`), `<Instruction><Description>`; 1153 instructions |
| A | Mesa ACO (MIT) `src/amd/compiler/…` at local harvest clone; `README-ISA.md`, `aco_ir.h`, `aco_optimizer.cpp`, `instruction_selection/aco_select_nir_alu.cpp`; RADV `src/amd/vulkan/radv_shader.c` |
| LU | LLVM `AMDGPUUsage` (llvm.org/docs): COMPUTE_PGM_RSRC1 table, "Floating Point Rounding/Denorm Mode Enumeration Values", `amdgpu-ieee`/`amdgpu-dx10-clamp` attrs |
| LF | llvm-project `main` `llvm/lib/Target/AMDGPU/SIFoldOperands.cpp` (fetched 2026-12-01; line numbers drift) |
| VK | Vulkan-Docs `main` `appendices/spirvenv.adoc` (raw GitHub) |
| G | **Not fetched**: AMD RDNA2 ISA guide PDF (docs.amd.com serves a JS-only portal), SPIR-V/GLSL.std.450 HTML (registry.khronos.org Cloudflare challenge; not on GitHub raw). Claims from these are **U** |

## 1. Task A – AMD machine-readable ISA licence (gates table generation)
- Fetched: page `https://gpuopen.com/machine-readable-isa/` → link `/download/machine-readable-isa/latest/` → 302 to
  `AMD_GPU_MR_ISA_XML_2026_08_06.zip` (2,294,639 B; 10 XMLs: cdna1–5, rdna1, rdna2, rdna3, rdna3_5, rdna4). **V**
- The zip has **no LICENSE/NOTICE file**. The licence is carried inside each XML header (`amdgpu_isa_rdna2.xml:2-8`): **V**
  `<Copyright>Copyright (c) 2026 Advanced Micro Devices, Inc., or its affiliates.</Copyright>`
  `<Sensitivity>AMD Public Use.</Sensitivity>` `<License>MIT</License>` (ReleaseDate 2026-02-20, SchemaVersion 1.1.1).
- Web page licence text: none found in the stripped page (only site-wide "Terms and Conditions" footer link). **V**
- Verdict: MIT data is compatible with an `MIT OR Apache-2.0` project; generated tables may be shipped under our
  dual licence provided the **AMD copyright line + MIT permission notice** is retained in the generated file(s) and
  in `THIRD_PARTY_NOTICES`. Because only the SPDX word "MIT" is given, reproduce the standard MIT text with AMD's
  copyright line. Record zip name + sha256 in the generator for provenance. Caveat (**V**, prior note): the XML has
  no encoding-modifier semantics (abs/neg/omod/clamp/SDWA/DPP) and its `<Description>` is prose only (no pseudocode),
  so it is a decoder source, not a semantics source. Cross-check/fallback: LLVM AMDGPU TableGen
  (Apache-2.0 WITH LLVM-exception) via `llvm-mc -mcpu=gfx1030` as an external oracle.
- Existence facts from X (**V**): gfx10.3 has `V_MUL_LEGACY_F32`, `V_FMAC_LEGACY_F32`, `V_FMA_LEGACY_F32`, and has
  **no** `V_MAD_F32`, `V_MAC_F32`, `V_MADAK/MADMK_F32`, `V_MAD_LEGACY_F32`, `V_MAC_LEGACY_F32`, `V_MAD_F16`,
  `V_LOG_CLAMP/RCP_CLAMP/LOG_LEGACY/EXP_LEGACY`, `V_MIN/MAX_LEGACY_F32`.

## 2. Task B – mismatch matrix
Host caps are `VkPhysicalDeviceVulkan12Properties` (float controls) unless noted. NVIDIA values: **U** – query at
runtime and gate; do not hard-code. Only aggregate data seen: vulkan.gpuinfo.org Windows distribution of
`shaderSignedZeroInfNanPreserveFloat32` = true 2867 / false 33 reports, all vendors (**V**, per-vendor split not read).

| # | Family | GFX10.3 behaviour (mode deps) | Naive SPIR-V → how it breaks | Correct lowering | Host cap | Evidence |
|---|---|---|---|---|---|---|
| 1 | `v_min/max_f32/f16`, `v_min3/max3` | qNaN operand loses (returns the other); with IEEE_MODE=1 an sNaN is quieted and returned; -0 < +0 ordered (**U**, G). IEEE_MODE from RSRC1 bit 23 ("min_dx10/max_dx10 become IEEE 754-2008 compliant") **V** LU | `FMin/FMax`: result undefined if either is NaN (**U**, G); and Vulkan assumes NotNaN/NSZ for GLSL.std.450 ops unless `SignedZeroInfNanPreserve` **V** VK spirvenv-precision-operation | `NMin/NMax` (non-NaN wins) + exec mode `SignedZeroInfNanPreserve` 32/16; if IEEE=1 and sNaN matters: bit-test sNaN, return quieted operand; explicit ±0 tie fix-up via select on sign bit | `shaderSignedZeroInfNanPreserveFloat32/16`; float_controls2 `shaderFloatControls2` (FPFastMathDefault) | X (desc only), LU, VK, U |
| 2 | `v_med3_f32/f16` | Median; NaN rule: if any NaN, result = min3-like (**U**, G). ACO forms med3 only from max-first-then-min when NaN-preserve (`aco_optimizer.cpp:4187`) **V** | `FClamp`/`NClamp`: NaN/lo>hi undefined → wrong for NaN and reversed bounds | Decompose `NMin(NMax(min(a,b)…))` per oracle-derived rule; never `FClamp` | as #1 | A, U |
| 3 | Clamp bit (VOP3 `clamp`) | Saturate [0,1] after op & omod (clamp after omod **V** LF:2591); DX10_CLAMP=1 (RSRC1 bit 21): NaN→0, else NaN passes **V** LU. RADV sets DX10_CLAMP=1 on <GFX11.7 (`radv_shader.c:1763`) **V** | `FClamp(x,0,1)` undefined for NaN | `NMax(0,NMin(x,1))` gives NaN→0 (DX10_CLAMP=1); if DX10_CLAMP=0 use select(isnan) passthrough | `shaderSignedZeroInfNanPreserveFloat32` | LU, LF, A |
| 4 | omod (×2/×4/÷2) | Applied after op, before clamp. **Ignored when output denorms enabled** (LF:2687) and **ignored when IEEE bit set**; turns -0 into +0 (LF:3365; `aco_optimizer.cpp:3263`, ACO uses omod only with denorm flush `:4008`) **V** | `FMul(r,2.0)` always → wrong when hardware ignored omod; -0 sign wrong | if (FP_DENORM out-preserve ∨ IEEE) → identity; else `r*k` then `r==0 ? +0 : r` (flush output denorm per mode) | none | LF, A |
| 5 | abs/neg (VOP3), opsel, SDWA sel/sext, DPP | abs/neg are sign-bit ops on inputs (no canonicalisation) (**U**); opsel picks 16-bit halves; SDWA selects byte/word with zero/sign-ext; DPP `bound_ctrl` (gfx10 BC=1 → invalid lane reads 0) (**U**); DPP on integer `*subrev`/shifts applies to **src1** (ACO `README-ISA.md:219-222`) **V** | `FAbs/FNegate` may canonicalise NaN payload/flush denorm; DPP via subgroup shuffle on wrong operand | abs/neg as integer bit ops (`OpBitwiseAnd/Xor` on bitcast); SDWA via `OpBitFieldU/SExtract`; DPP → `OpGroupNonUniformShuffle`/`QuadBroadcast` with explicit 0/old fallback | `subgroupSupportedOperations` (SHUFFLE, QUAD), `subgroupSize` | A, U |
| 6 | Shifts `v_lshlrev/lshrrev/ashrrev` b16/b32/b64, `s_lshl/lshr/ashr` | Count masked to low 4/5/6 bits (**U**, G). ACO lowers masked-count NIR shifts 1:1 to these ops (`aco_select_nir_alu.cpp:1083-1153`) – indirect **V**. "rev" = count in src0 **V** X | `OpShiftLeftLogical` etc.: result undefined if count ≥ width (**U**, G) | `OpBitwiseAnd(count, w-1)` then shift; scalar shifts also set SCC = result≠0 **V** X | `shaderInt64`, `shaderInt16` | X, A, U |
| 7 | `v_mul_i32_i24/u32_u24`, `mul_hi_*24`, `v_mad_*24` | Operands = low 24 bits sign/zero-extended; lo/hi of 48-bit product; mad adds 32-bit **V** X (desc) | `IMul` on full 32-bit regs → wrong when upper 8 bits ≠ sext | `BitFieldS/UExtract(x,0,24)` then `IMul` / `S/UMulExtended`.hi | none | X |
| 8 | `v_mul_hi_u32/i32`, `v_mad_u64_u32/i64_i32` | hi 32 of 64-bit product; mad64 writes 64-bit + carry-out **mask** **V** X | 64-bit `IMul` without carry; carry dropped | `U/SMulExtended` + `IAddCarry` on lo, add carry into hi; carry → lane-bool | `shaderInt64` optional | X |
| 9 | `v_bfe_u32/i32`, `v_bfm_b32`, `v_bfi_b32` | offset/width from low 5 bits, width 0 → 0 (**U**, G); bfm = `((1<<w)-1)<<o`; bfi = `(m&a)|(~m&b)` **V** X (operand roles) | `BitFieldUExtract` with offset+count > 32 undefined (**U**) | mask o,w to 5 bits; `w==0 ? 0 : (o+w>32 ? manual shift-pair : BitFieldExtract)`; bfm/bfi as plain shifts/ands | none | X, U |
| 10 | `v_ffbh_u32`, `v_ffbh_i32`, `v_ffbl_b32`, `s_ff1`, `s_flbit` | Return **leading-zero count from MSB** (ffbh) / trailing-zero count (ffbl); **-1 (0xFFFFFFFF) if no 1 bit**; ffbh_i32 counts bits equal to sign, -1 if all equal **V** X | `FindUMsb` returns bit index from LSB, not count from MSB → off by `31-x` | ffbh_u32 = `x==0 ? -1 : 31-FindUMsb(x)`; ffbh_i32 = `x∈{0,-1} ? -1 : 31-FindSMsb(x)`; ffbl = `FindILsb` (-1 for 0 **U**, G); ACO does the inverse map (`aco_select_nir_alu.cpp:1174-1215`) **V** | none | X, A |
| 11 | `v_bcnt_u32_b32`, `s_bcnt1` | `popcount(S0)+S1` (2 operands) **V** `README-ISA.md:40-45`; s_bcnt1 sets SCC **V** X | `OpBitCount` alone drops S1 | `IAdd(BitCount(a), b)` | none | A, X |
| 12 | `v_alignbit_b32`, `v_alignbyte_b32`, `v_perm_b32` | alignbit = `({S0,S1}>>S2[4:0])` low 32 (**U**); **alignbyte uses only S2[1:0]** (`README-ISA.md:47-57`) **V**; perm: per-byte selector incl. sign-replicate and 0x00/0xFF constants **V** X (codes **U**) | shift by 8*S2 unmasked → wrong | 64-bit funnel via two 32-bit shifts with masked count; perm via table-driven byte select | none | A, X, U |
| 13 | Carry chains `v_add_co/addc_co/sub_co/subb_co(_ci)` (VCC or SGPR pair), `s_add/addc_u32` (SCC) | Carry-out is a **per-lane mask** in VCC/SGPR pair; carry-in read from mask **V** X | Treating VCC as a scalar `uint` → cross-lane corruption | IR keeps carry as per-lane `bool`; `OpIAddCarry`/`OpISubBorrow`; materialise mask only when read as SGPR (`OpGroupNonUniformBallot`, wave-size aware) | `subgroupSupportedOperations` BALLOT | X |
| 14 | `v_cvt_i32/u32_f32`, `cvt_*_f64`, `cvt_flr/rpi` | Truncate (flr = round-down, rpi = round-nearest, ignore mode **V** X); NaN→0, out-of-range saturates (**U**, G) | `OpConvertFToS` undefined on overflow/NaN (**U**, G) | clamp to [INT_MIN, INT_MAX] in float first (`NClamp` with exact bounds), select(isnan,0); flr/rpi via `Floor`/`Floor(x+0.5)` then convert | none | X, U |
| 15 | `v_cvt_f16_f32`, `v_cvt_pkrtz_f16_f32`, `v_cvt_pk_u8_f32` | f16 cvt uses MODE round (**U**); pkrtz = RTZ ignoring mode **V** X; `cvt_pk_u8` saturates and uses f32 round mode (`README-ISA.md:59-64`) **V** | `OpFConvert` default rounding impl-defined; pkrtz needs RTZ | `OpFConvert` + `FPRoundingMode RTZ` decoration (Vulkan allows only RTE/RTZ, VUID-04675 VK:546 **V**) | `shaderRoundingModeRTZFloat16`; `shaderFloat16` | X, A, VK |
| 16 | `v_rcp/rsq/sqrt/exp/log_f32` | exp/log are **base 2** **V** X; rcp/rsq/sqrt/exp/log **always flush denormals** (`aco_ir.h:139-140`) **V**; ≈1 ULP (**U**) | `Exp`/`Log` (base e) wrong; `Sqrt`/`InverseSqrt` precision differs; GLSL exp2 allows 3+2\|x\| ULP (VK:4141 **V**) | `Exp2`/`Log2`; rcp = `1.0/x` with `FDiv` (2.5 ULP VK:4095) or exact-NR; add explicit input/output FTZ (select on exponent bits) | `shaderDenormFlushToZeroFloat32` | X, A, VK |
| 17 | `v_sin/cos_f32` | Input in **revolutions** (×2π internally) **V** X; domain/out-of-range behaviour (**U**) | `Sin(x)` treats x as radians; Vulkan sin error only bounded in [-π,π] (2^-11 abs, VK:4143 **V**) | `Sin(2π·Fract(x))` (range-reduce in turns first, then radians) | none | X, VK |
| 18 | `v_fract/ldexp/frexp_*` | fract = x-floor(x), result < 1.0 (**U**); ldexp scales by int power of 2 **V** X; frexp inf/NaN results (**U**) | `Fract` may return 1.0 for tiny negatives; `Ldexp`/`Frexp` undefined for huge exp/inf/NaN (**U**, G) | `NMin(x-Floor(x), 0x3F7FFFFF)`; clamp ldexp exponent; frexp special-case inf/NaN by bits | none | X, U |
| 19 | `v_div_scale/div_fmas/div_fixup_f32` | Correctly-rounded IEEE division macro; div_fmas scales by VCC; div_fixup handles 0/NaN/inf/overflow **V** X | per-op lowering needs VCC side channel; `OpFDiv` only 2.5 ULP (VK:4095 **V**) | pattern-match full macro → IR `fdiv_ieee` → `FDiv` + one `Fma` Newton correction + fixup by class; unmatched → per-op emulation | `shaderDenormPreserveFloat32` for denorm-exact | X, VK |
| 20 | `v_mul_legacy_f32`, `v_fmac_legacy_f32`, `v_fma_legacy_f32` | DX9 rule: 0 × anything (incl. inf/NaN) = 0 **V** X, `README-ISA.md:117-121`; sign of zero result (**U**; ACO treats as needing nsz `aco_optimizer.cpp:3270`) | `FMul` → 0×inf = NaN | `(a==0∨b==0) ? +0 : a*b`; fma_legacy: `(a==0∨b==0) ? (+0)+c : Fma(a,b,c)` (`NoContraction`) | none | X, A |
| 21 | Denorm/round modes | MODE: FP_ROUND[3:0] (r32,r16_64), FP_DENORM[7:4] (d32,d16_64) (`aco_ir.h:131-160`) **V**; initial from RSRC1 bits 12-19 FLOAT_MODE **V** LU; denorm 0=flush src+dst,1=flush dst,2=flush src,3=none **V** LU; changed by `s_round_mode`/`s_denorm_mode`/`s_setreg` **V** X | Ignoring mode → host default (impl-defined FTZ) | Per-shader constant mode → exec modes `DenormPreserve`/`DenormFlushToZero`, `RoundingModeRTE/RTZ` per width; RTP/RTN or mixed in/out flush or mid-shader `s_*_mode` → per-op emulation or reject | `denormBehaviorIndependence`, `roundingModeIndependence`, `shaderDenormPreserveFloat16/32/64`, `shaderDenormFlushToZeroFloat16/32/64`, `shaderRoundingModeRTE/RTZFloat16/32/64` | LU, A, VK |
| 22 | Contraction | gfx10.3 has no unfused `v_mad_f32` **V** X; `v_mul`+`v_add` round twice | Vulkan assumes `AllowContract`/`AllowReassoc` unless `NoContraction` **V** VK spirvenv-precision-operation → driver fuses to FMA | decorate every lifted FP op `NoContraction`, or float_controls2 `FPFastMathDefault` = None | `shaderFloatControls2` | X, VK |
| 23 | `v_cndmask_b32`, `v_cmp_class_f32`, `v_cmpx_*` | cndmask selects per-lane from VCC/SGPR mask **V** X; cmp_class 10-bit class mask **V** X (bit order sNaN,qNaN,-inf,-norm,-denorm,-0,+0,+denorm,+norm,+inf **U**); `v_cmpx` writes **EXEC** **V** X | `IsNan`/value compares can't tell sNaN/qNaN/denorm (FTZ may flush) | class test on **integer bits** of bitcast; cmpx → update IR exec predicate (structured CF), not a value | `shaderSignedZeroInfNanPreserveFloat32` | X, U |
| 24 | Wave-size-dependent: `v_mbcnt_lo/hi`, `s_bcnt1`/`s_ff1` on EXEC, `v_readfirstlane` | mbcnt_lo counts S0 bits below lane N for N<32, all bits for N≥32; mbcnt_hi counts bits below N-32 for N≥32, 0 for N<32 **V** X; readfirstlane = lowest active lane **V** X; EXEC=0 result (**U**) | `SubgroupLocalInvocationId` on 32-wide NVIDIA ≠ guest lane in wave64; ballot uvec4 vs 64-bit mask | Guest lane id/mask are IR values defined by the wave-size strategy; mbcnt = `BitCount(mask & lanemask_lt(guestLane)) + acc`; readfirstlane → `GroupNonUniformBroadcastFirst` only inside reached code | `subgroupSize`, `minSubgroupSize/maxSubgroupSize` (`VK_EXT_subgroup_size_control`), `shaderMaximalReconvergence` | X |

## 3. Lowering rules (normative)
1. Mode is input: the lifter reads RSRC1 FLOAT_MODE / IEEE_MODE / DX10_CLAMP and tracks MODE writes (`s_round_mode`,
   `s_denorm_mode`, `s_setreg` HW_REG_MODE) per block; every FP op carries `(round, denorm_in, denorm_out, ieee, dx10)`.
2. Emit `SignedZeroInfNanPreserve` for each used width (or `FPFastMathDefault` None with float_controls2). If the host
   lacks it, enable explicit NaN/±0 emulation paths; never silently rely on default NotNaN/NSZ.
3. Every lifted FP arithmetic op gets `NoContraction` (or FPFastMathMode None). Fusion only where the guest op is fused.
4. Never emit `FMin/FMax/FClamp`; use `NMin/NMax` plus explicit sNaN/±0 handling per rule #1 mode bits.
5. Shift counts are always masked (`& (w-1)`) before any SPIR-V shift; bitfield offset/width masked to 5 bits and the
   width==0 / offset+width>32 cases handled explicitly.
6. Find-bit ops are lowered with the -1-on-zero and MSB-count conventions of row 10; never pass `FindUMsb` through.
7. Float→int conversions clamp in float and map NaN→0 before `OpConvertFToS/U`; conversion rounding uses explicit
   `Floor/Round*`/`FPRoundingMode`, never the host default.
8. Output modifiers: apply abs/neg as bit ops on inputs; omod only when MODE says hardware honours it; clamp after omod,
   NaN→0 iff DX10_CLAMP.
9. Carries, compare results and VCC/SGPR masks are per-lane booleans in IR; ballots are materialised only at
   scalar reads, sized by the guest wave size.
10. Transcendentals use base-2 ops, `v_sin/cos` range-reduce in turns, and apply the guest's forced denorm flush.
11. Multi-instruction macros (`div_scale…div_fixup`) are pattern-matched to one IR op with a precise lowering; the
    unmatched path emulates each op exactly (no approximation shortcuts).
12. Legacy (DX9) multiplies use the zero-wins select; never plain `FMul`.
13. Host capability shortfall (missing float-controls bit, rounding RTP/RTN) → explicit emulation or pipeline reject
    with a diagnostic; never "best effort".
14. Any row marked **U** is resolved by an oracle fixture (RDNA2 hardware via RenderDoc/Tracy capture or public
    disassembler + spec text) before the lowering is relied upon in a vertical slice.

## 4. Fixtures to write (minimal; external-oracle checked, not a test framework)
| Op | Inputs that separate correct from naive |
|---|---|
| v_max/min_f32 | (qNaN,1), (1,qNaN), (sNaN,1) with IEEE 0/1, (+0,-0), (-0,+0) |
| v_med3_f32 | (NaN,0,1), (0,NaN,1), (2,1,0) reversed bounds |
| clamp | NaN with DX10_CLAMP 0/1; -0; 1+ulp |
| omod ×2 | -0, denorm input, with denorm-out on/off |
| shifts | count 32, 33, 63, 64 (b32/b64/b16: 16,17) |
| mul24 | 0x00FFFFFF×0x00FFFFFF, 0x01000001 upper-bit garbage, signed -1 (0x00FFFFFF) |
| mad_u64_u32 | 0xFFFFFFFF×0xFFFFFFFF + 0xFFFFFFFF_FFFFFFFF (carry) |
| bfe/bfm | width 0, offset 31 width 2, width 32, offset ≥ 32 |
| ffbh/ffbl | 0, 1, 0x80000000, ffbh_i32 of -1, 0, 0x7FFFFFFF |
| alignbyte | S2 = 4, 5 (only [1:0] used) |
| carry | 0xFFFFFFFF+1 chain; divergent EXEC with mask read by `s_and` |
| cvt_i32_f32 | NaN, ±inf, 2^31, -2^31-256, -0.5; cvt_u32 of -1.0 |
| cvt f16 | 65520.0 (overflow boundary) RTE vs RTZ; pkrtz of 1+2^-11 |
| sin/cos | 0.25, 1e6 turns, -0.75 |
| rcp/rsq/log | denorm input, 0, -0, inf; log(-1) |
| fract | -1e-8, inf, NaN |
| div macro | 1/3, x/denorm, 0/0, inf/inf, max/min_normal |
| mul_legacy | 0×inf, 0×NaN, -0×5, (fma_legacy) 0×inf + -0 |
| cmp_class | sNaN vs qNaN, ±denorm under FTZ host |
| mbcnt/readfirstlane | wave64 lanes 31/32/63 with partial EXEC; EXEC=0 |
