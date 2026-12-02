# Spec 11: Slice 3 handoff, real-silicon amendments, and Slice 4 entry state

Amends spec 10 for real AMD Windows driver gfx1030 code (Wave32/Wave64) and records Stage 3D gate results. Where spec 10
and this note disagree, this note wins. Provenance: **[A]** RDNA2 ISA guide (Dec 2020) / MR-ISA XML (MIT), **[M]** measured
via `oracle diff`, `vkprobe`, `slice1-load`, `slice2-load` (AMD RDNA2 iGPU `00000000130000000000000000000000`, RTX 5070 `cab05e3803d3f2ee3d8ecb0d8d8a3adf`).

## 1. Decode scope (`biscuit-isa`, `#![forbid(unsafe_code)]`, zero deps)
- All Slice 3 formats populated from MIT `amdgpu_isa_rdna2.xml` (SHA256 `82404f11...c082e2`, notice in `THIRD_PARTY_NOTICES`):
  SOP1/2/C/K/P, VOP1/2/C/3A/3B, SMEM, FLAT/GLOBAL/SCRATCH, MUBUF/MTBUF, MIMG+NSA, DS; `Implicit::READS_DST` for accumulators/RMW.
- **SDWA** (`src0`=249) and **DPP16** (`src0`=250) decode and print matching `VK_AMD_shader_info` disassembly [A §13.3]. Refused:
  64-bit/literal base ops, literal `src0`, reserved bits (SDWA 22/30, DPP 17), invalid `dpp_ctrl`, DPP8, VOP3P, VINTRP, EXP.

## 2. Lift scope (`biscuit-lift`, `#![forbid(unsafe_code)]`, depends on `biscuit-isa` only)
- **SDWA / DPP16**: `src_sel`/`dst_sel` (`UNUSED_PAD`/`SEXT`/`PRESERVE`), `dpp_ctrl` via per-half lane shuffle with FI/BOUND_CTRL/row+bank masks; refused on VOPC/mask dsts. `v_permlane16/x16_b32` `op_sel[0]=FI`, `op_sel[1]=BOUND_CTRL`.
- **EXEC & scalar**: `s_andn1/andn2_wrexec_*`, `s_andn1/orn1/nand/nor/xnor_saveexec_*`. `s_getpc_b64` + offset -> `IrOp::CodeLoad` from `Private` program table (0 past end; block-local; other reads refused).
- **ALU / no-ops**: `v_div_scale/fmas/fixup_f32` (`fmas` scales 2^+-64 [M]), `v_med3_i32/u32`, `v_xor3_b32`, `v_lshl_or_b32`, `v_bcnt_u32_b32`, `v_add/sub/subrev_co_ci_u32`, 64-bit shifts. No-ops: `s_version`, `s_nop`, `s_waitcnt_depctr`, `buffer_gl0/1_inv`.

## 3. Emission & driver workarounds
- **LDS out-of-range** [A §3.6.1]: Workgroup array allocates `lds_dwords + 1`; out-of-bounds indices redirect to the spare dword (writes dropped, reads select 0; provably OOB constant indices crash AMD's compiler [M]).
- **LDS atomics**: emitted as relaxed Workgroup `OpAtomicOr p, 0` / `OpAtomicExchange` (AMD Windows driver fails/faults on Workgroup `OpAtomicLoad`/`OpAtomicStore` [M]).
- **FMA**: emits `OpFmaKHR` (op 4427, cap `FMAKHR` 6030, `SPV_KHR_fma`) when `shader_fma_f32` is true (RTX 5070 [M]); else GLSL.std.450 `Fma` with `NoContraction` (AMD RDNA2 compiles to `v_fma_f32` [M]).

## 4. FP32 denormals (amends spec 10 §6)
- Static d32=0 without `shaderDenormFlushToZeroFloat32` (RTX 5070 [M]) uses **software FTZ** (explicit flushes on FP32 inputs/outputs; not host-divergent). Static d32=3 without `shaderDenormPreserveFloat32` stays `host_divergent`.
- Whenever guest d32 flushes inputs (0 or 2), FP32 inputs are flushed explicitly even on an FTZ host (covers `FCmp`/`MulLegacy` zero-wins test); `FConvert` checks F32 input and F32 output independently.
- **NaN payloads** are implementation-defined in Vulkan (AMD `0x7FC00000`/`0xFFC00000` vs RTX `0x7FFFFFFF` [M]); `oracle diff` reports NaN-only differences as `nan-payload`.

## 5. Oracle (`tools/oracle`)
- `oracle diff --wave both [--bench] [--validate]`: compiles 9 BDA-push GLSL kernels on AMD RDNA2 iGPU via `VK_AMD_shader_info`, extracts `.text` ELF + PAL `.note` entry ABI (`s2..s9` push, `s11` wgid.x, `v0` lid.x), lifts & validates (`spirv-val` vulkan1.3 & 1.4), runs sequentially on AMD iGPU (`Native32`/`Native64`) and RTX 5070 (`Native32`/`Paired64`).
- Plus 3 hand-encoded Wave64 kernels (`isa_w64_cross_half`, `isa_irreducible_cfg`, `isa_fp32_legacy_ftz`) and Fragment-stage `Paired64` fail-closed test (`UnsupportedGraphicsWaveOp`).

## 6. Layer 3 gate amendments
- **`ds_bpermute_b32`**: wraps `(addr >> 2) & 31` within reader's own 32-lane half on gfx1030 [A/M].
- **Barriers**: `s_barrier` must post-dominate entry and sit only in single-entry workgroup-uniform loops (`DivergentBarrier` / `PairedBarrier`); `OpControlBarrier` uses `AcquireRelease|UniformMemory|WorkgroupMemory` (0x148).
- **Memory & reconvergence**: BDA loads/stores use `Aligned|NonPrivatePointer` (0x22); SSBO uses `NonPrivatePointer`. Multi-block compute shaders with subgroup ops emit `SPV_KHR_subgroup_uniform_control_flow` + `SubgroupUniformControlFlowKHR` (4421), refused if unsupported (both dev GPUs support it [M]).
- **Readlane & graphics EXEC**: constant readlane folds to literal `OpGroupNonUniformBroadcast` id; dynamic id uses `subgroupBroadcastDynamicId` (true on both GPUs [M]) or `OpGroupNonUniformShuffle`. Graphics `InitialExec`: `Ballot(true)` in Native32/64; observable mask use refused in Single mode.
- **Safety**: fixed-point `Undef` taint rejects undefined branch selectors (direct EXEC-inactive lane `Undef` arm exempt); fail-closed BDA provenance across all non-`Undef` select/phi arms & matched `(o, o+4)` pairs (depth <= 64 / 256 nodes; EXEC-matched single-arm write allowed); `read_lane_elimination` masks lane by `lanes - 1`; R3 verifies continue back-edge & strict header->merge dominance; crossing exits stay pending; Private code table capped at 65,532 words.

## 7. Stage 3D gate, benchmarks [M], review stack & Slice 4 entry
| Check | Result |
|---|---|
| `cargo test --workspace` / clippy `-D warnings` / `xtask check` | 77 passed (14 `frame`, 19 `isa`, 31 `lift`, 9 `mem`, 4 `oracle`), 0 failed / 0 warnings / 0 errors |
| `oracle diff --wave both --validate` (VVL + SyncVal, both GPUs) | 21 cases, 0 failed; AMD iGPU 21/21 bit-exact; RTX 5070 16 bit-exact, 3 `nan-payload`, 2 `divergent` (`fp32_denorm_preserve`); 0 VUID, 0 `SYNC-HAZARD` |
| `spirv-val` (`vulkan1.3` and `vulkan1.4`) | 100% pass across all unit/fixture modules and all 42 lifted corpus/ISA pipelines |
| Regressions (`slice1-load --frames 10`, `slice2-load --frames 10`, VVL + SyncVal) | PASS on both RTX 5070 and AMD RDNA2 iGPU (0 VUID, 0 `SYNC-HAZARD`, 0 wrong reads) |
| `crates/bind` | Strictly empty, zero dependencies, zero diff |

Representative Stage 3D timings (layers off, release, `oracle diff --wave both --bench`):
| Kernel | Wave | `.text` dw | AMD Native/Lifted GPU (µs) | RTX 5070 GPU (µs) | Lift p50/p99 (µs) AMD / RTX | SPIR-V words AMD / RTX |
|---|---|---|---|---|---|---|
| `alu_int` | w32 / w64 | 126 / 126 | 0.6/2.8 · 2.2/2.9 | 1.0 · 1.0 (Paired64) | 182/327 · 196/250 / 316/548 | 1986/2179 / 1980/4047 |
| `alu_fp32` | w32 / w64 | 140 / 140 | 2.2/3.5 · 2.1/3.6 | 1.0 · 1.0 (Paired64) | 274/359 · 288/350 / 536/893 | 3789/4065 / 4306/8563 |
| `cfg_branch` | w32 / w64 | 145 / 145 | 2.3/3.1 · 2.3/3.2 | 1.2 · 1.0 (Paired64) | 303/413 · 329/423 / 506/818 | 2475/2801 / 2469/5178 |
| `cfg_loop` | w32 / w64 | 136 / 136 | 13.0/20.8 · 13.2/26.3 | 1.0 · 1.1 (Paired64) | 314/413 · 344/442 / 446/582 | 1891/2188 / 1885/3465 |
| `mem_ssbo_push` | w32 / w64 | 135 / 136 | 2.3/0.9 · 2.4/0.8 | 0.9 · 0.9 (Paired64) | 247/578 · 245/392 / 392/565 | 2571/2834 / 2652/5310 |
| `mem_lds_atomic` | w32 / w64 | 182 / 191 | 3.0/4.6 · 3.1/5.1 | 0.9 · 0.9 (Paired64) | 374/652 · 438/631 / 687/930 | 3693/4306 / 3687/7992 |
| `wave_ballot_shuffle` | w32 / w64 | 122 / 140 | 2.1/2.8 · 6.6/4.9 | 1.0 · 1.0 (Paired64) | 196/292 · 307/642 / 438/602 | 1991/2696 / 1985/4651 |
| `fp32_denorm_ftz` | w32 / w64 | 108 / 108 | 0.5/2.4 · 0.5/2.5 | 0.9 · 0.9 (Paired64) | 149/235 · 163/373 / 255/482 | 2297/2421 / 2466/4388 |
| `isa_w64_cross_half` | w64 | 83 | - / 6.7 | 0.9 (Paired64) | 265/411 / 378/665 | 2536 / 4478 |
| `isa_irreducible_cfg` | w64 | 19 | - / 0.8 | 0.9 (Paired64) | 118/265 / 145/272 | 913 / 1360 |
| `isa_fp32_legacy_ftz` | w64 | 30 | - / 2.3 | 1.0 (Paired64) | 135/281 / 212/364 | 1878 / 3587 |

Three-Layer Review Stack: Layer 1 Cold Opus 12/12 fixed (5 `isa`, 7 `gpu`/`oracle`); Layer 2 Neon milestone audit 3/3 fixed (`readlane` wrap, multi-arm BDA discovery, ascending irreducible entries); Layer 3 Codex gate 15/15 fixed (`handle` crossing exits, strict BDA provenance, `SubgroupUniformControlFlowKHR`, workgroup-uniform barriers, gfx1030 half-local `ds_bpermute`, masked read-lane elim, constant broadcast id, graphics `InitialExec`, VulkanMemoryModel `NonPrivatePointer`+`UniformMemory`, `Undef` taint, `OpFmaKHR`, input FTZ + `FConvert`, R3 back-edge/dominance, 16-bit code-table guard).

**Slice 4 entry state**: `biscuit-isa`, `biscuit-lift`, `biscuit-frame`, `biscuit-mem`, `biscuit-gpu` complete and verified; `biscuit-stream` remains a stub; `biscuit-bind` stays empty. Carry-over: Slice 4 command-stream/graphics pipeline execution consumes `LiftOutput` (`spirv` + `BindingDesc` + `Launch` + `FloatModes`) while preserving I3/I9/I10 and `ShaderCaps` gating (`subgroupBroadcastDynamicId`, `subgroupUniformControlFlow`, `shaderFmaFloat32`, `computeRequiredSize`).
