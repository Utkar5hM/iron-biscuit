# Spec 16: Slice 5 (graphics, swapchain, two-level cache) sign-off handoff

Records what Slice 5 delivered against the Spec 15 contract (baseline `5b1cc13`, head `effa182`) and the discoveries that
amended it. Where specs 10-15 and this note disagree, this note wins. Gate 5 numbers live in Spec 15 §7 and are copied in §6.
Provenance: **[A]** AMD MR-ISA XML (MIT), RDNA2 ISA guide, SPIR-V 1.6, Vulkan 1.4 spec (VUIDs cited inline), FNV draft;
**[B]** LLVM 23.1.5 (`llvm-mc` / `llvm-objdump -mcpu=gfx1030`) and Mesa (MIT) as oracles only; **[M]** our harnesses
(`oracle roundtrip`, `oracle gfx-diff`, `oracle l1`, `slice5-load`, `vkprobe`). No proprietary SDK, header, binary or
retail title is an input; `crates/bind` is strictly empty (zero diff).
Gate: RFC §14 row 5. Status: technical checks PASS on RTX 5070 and AMD RDNA2 iGPU; awaiting owner sign-off before Slice 6.

## 1. Baseline and scope
Commits `5b1cc13..effa182` (12): `852cf8b` 5A probes; `a9217e3` Spec 15; `9cfa136` gpu WSI / L2 / compiler; `7217413` isa;
`be985fc` ISA docs; `b2ae9fe` lift + L1; `0bba416` `EntryAbi` literals; `6ca8efa` `slice5-load`; `1537e11` graphics parity
oracle; `b978c38` swapchain retire / stopped-queue fixes; `26e2416` Codex Gate fixes; `effa182` Cold Fable fixes + §7.
Scope: VS + PS lifting, FP16, cube / fetch / bindless / TCS LDS (the Spec 14 §6 Slice 5 list), windowed swapchain, L1 SPIR-V
disk cache, L2 `VkPipelineCache` persistence, async pipeline compiles. Zero new crates.

## 2. `biscuit-isa` (`SCHEMA_VERSION = 2`)
- `Encoding::{Vintrp, Exp, Vop3p, Dpp8}` decode and print: `Vintrp` (P1 / P2 / mov, attr 0-31), `Exp` (pos / param / mrt /
  mrtz / null / prim targets, `compr`, `done`, `vm`), `Vop3p` (29 XML ops: `v_pk_*`, `v_dot*`, `v_fma_mix*`), `Dpp8`
  (VOP1 and VOP2 only, VOPC refused), `mimg::A16` on every `ImgOp` with packed-dword counts.
- BVH `image_bvh_intersect_ray` / `image_bvh64_intersect_ray` (`0xe6` / `0xe7`): decode and print only, lifter answers
  `UnsupportedOp` until Slice 9.
- Scoped exception: `s_getpc_b64` accepts inline constant 0 on its source operand, only for the PAL table-pointer idiom
  (§3). `s_endpgm` carries its `imm16` through decode and print.
- Oracle: `oracle roundtrip` 2,783 / 2,783 lines match LLVM 23.1.5 (0 mismatches), one fixture per Spec 15 §2 row and
  bullet including BVH and `a16` in NSA and non-NSA forms. Every `[A]*` layout was confirmed there before Lift used it.

## 3. `biscuit-lift` (`SCHEMA_VERSION = 4`; `forbid(unsafe_code)`, depends on `biscuit-isa` only)
- **Wave model**: graphics is `Mode::Single` at both widths (one guest lane per invocation); wave-info SGPRs are `Const`.
- **VS / PS I/O**: `VINTRP` P1+P2 pair = one interpolated input (`Bary` modes set `NoPerspective` / `Centroid` / `Sample`),
  P0 only on flat links. `EXP` pos / param / mrt / mrtz / null; stores under a narrowed EXEC are predicated, and an export
  whose `vm` changes along a path is rejected. Kill is `OpDemoteToHelperInvocation` (never `OpKill`); the symmetric
  dead-wave exit fold (`any(E)` early-out, PAL idiom (b)) and the waterfall fold (idiom (c)) keep helper lanes feeding
  derivatives. Fine and coarse derivatives (`OpDPdx*` / `OpDPdy*`) are recognised from quad-uniform DPP / DPP8 pairs.
- **FP16**: `Float16` capability only; ops lifted per Spec 15 §3. `round16` implements RTE (`OpFConvert`) and RTZ (RTE
  stepped one ulp toward zero). Scalar 16-bit results preserve `dst[31:16]` [B LLVM]. Inline float constants on 16-bit
  integer ops are refused (`UnsupportedOp`); without `float16` the stage fails with `MissingCap`.
- **Cube**: face-relative `(s, t, f)` becomes a direction via `(a, b) = (2s - 3, 2t - 3)` (see §5 for the measured fix).
  `image_load` / `store` / `resinfo` on cube use a `D2Array` binding.
- **Fetch**: a location only loaded is `ImageKind::Sampled` and reads with `OpImageFetch` (BCn, sRGB, depth work).
- **Bindless**: `DescTable` (bank, offset, stride, len); array binding `T[len]` with `NonUniformEXT` on the index, access
  chain, load, `OpSampledImage`, and on stores and atomics; invalid element reads 0 and drops writes.
- **TCS LDS**: `Patch Output uvec4 lds[]`; `s_barrier` must separate each `ds_read` from every earlier `ds_write`, with
  forward and backward `may_alias` analysis, and an exemption when the read uses the same SSA address this invocation
  wrote (invocation-unique). LDS atomics and unbarriered cross-lane reads are `UnsupportedOp`.
- **`TargetCaps::geometry_shader`**: gates fragment `PrimitiveId` (needs `geometryShader` on the host); else `MissingCap`.
- **L1 cache** (`biscuit_lift::cache`, std only): key bytes `IBK1` + every `LiftConfig` field + code; FNV-1a 64 names and
  checksums files; every hit compares the full key (collision = miss). Exclusive temp file then rename. Load rejects in
  the fixed order of Spec 15 §4 (`L1Reject`), each counted, then cold lift rewrites. Determinism: `oracle l1 --check`
  32 / 32 cross-process byte-identical, SPIR-V hashes pinned against a committed `(schema, hash)` list.

## 4. `biscuit-gpu` (`wsi.rs`, `swapchain.rs`, `pipeline.rs`, `l2.rs`, `caps.rs`, `device.rs`, `submit.rs`, `texture.rs`)
- **`Device::new_presenting`**: creates the Win32 surface first; `VK_KHR_swapchain` is gated on presenting devices only
  (headless `Device::new` never requests it). Enables `independentBlend`, `geometryShader`, and
  `VK_EXT_swapchain_maintenance1` when present. `Choice::Uuid` of a non-presenting device is `Error::NoDevice`.
- **`Swapchain`**: binary semaphores only; present semaphore per image, `image_count + 1` acquire slots reusable once
  `Completed` reaches the submit `Point` (VUID-vkAcquireNextImageKHR-semaphore-01779). Present-safe retirement: present
  fences when `swapchain_maintenance1` exists; otherwise, and after any `OUT_OF_DATE` present, retired generations park
  non-blocking until `destroy`. `oldSwapchain` is retired on every create outcome (VUID 01933). A slot is held until the
  image is presented and its submit has retired. `Acquire::{Frame, Minimized, Busy}`, never a wait in `acquire`.
- **`Submitter::submit_frame`** adds one binary wait and one binary signal. `fault-injection` adds
  `--plant-wsi-semaphore` (submit omits the acquire wait).
- **`ResidentImage`**: cube images get a `2D_ARRAY` `layer_view` for cube `load` / `store` / `resinfo` bindings.
- **L2** (`l2.rs`): 56-byte header, `IBL2PCH\0`, FNV-1a 64 over the payload, identity check on vendor, device, driver
  version and `pipelineCacheUUID`, plus a `VkPipelineCacheHeaderVersionOne` match; exclusive temp file then rename.
  A rejection (`L2Reject`) makes an empty cache. Never saved on the submit thread.
- **`PipelineCompiler`** (`pipeline.rs`): worker threads, dedup by full-word / full-desc compare, lock-free atomic `poll`
  (no lock, no Vulkan call), 0 ms compiles on the submit thread. A stopped-queue guard fails queued requests instead of
  hanging after `shutdown`. L2 saves are monotonic and fire every 64 new pipelines (modulo-64 counter).

## 5. Review and hardware discoveries (all resolved and verified)
- **AMD cube face**: hardware face coordinates span `[1, 2]`, not `[0, 1]` (M, `oracle gfx-diff` cube_sample on the iGPU);
  Spec 15 §3 now says `2s - 3`, fixed in lift and fixtures.
- **AMD iGPU limits**: `requiredSubgroupSize` is compute-only, no `MAILBOX`, no `VK_EXT_swapchain_maintenance1`, no
  descriptor heap (descriptor-set fallback). Code paths branch on the reported capability, never on vendor.
- **Headless `VUID-01387`**: `VK_KHR_swapchain` requested on a headless device; fixed by the presenting-only gate (§4).
- **Present retirement**: `VUID-vkDestroySemaphore-05149` and `VUID-vkDestroySwapchainKHR-01282` (destroying a swapchain /
  semaphore a present may still use) closed by the fence / parked-retirement scheme (§4).
- **Reviews**: all 13 Codex Gate and all 7 Cold Fable findings are resolved (`26e2416`, `effa182`) and re-verified by the
  dual-GPU runs in §6. No finding is deferred.

## 6. Gate 5 dual-GPU results (Spec 15 §7; release, VVL + SyncVal, implicit layers off, sequential)
| Check | RTX 5070 | AMD iGPU |
|---|---|---|
| test / `REQUIRE_SPIRV_VAL=1` / clippy / `xtask check` / `bind` diff | PASS (0 warnings, 0 DAG errors) | PASS (host CPU) |
| `oracle roundtrip` (ISA) | PASS (2,783/2,783, 0 mismatches) | PASS (host CPU) |
| `spirv-val` 1.3 + 1.4 on lifted VS / PS | PASS (0 errors, 9 pairs + 80 lift tests) | PASS (0 errors) |
| `gfx-diff` VS + PS parity | PASS (5 exact; 4 <=1 LSB: smooth_persp, kill_deriv, demote_deriv, fetch_srgb) | PASS (9/9 bit-exact) |
| VVL + SyncVal on all runs | PASS (0 VUID, 0 SYNC-HAZARD) | PASS (0 VUID, 0 SYNC-HAZARD) |
| Cold lift p99 (budget 2 ms) | PASS (VS 601.8 us, PS 555.2 us) | PASS (VS 492 us, PS 555 us) |
| Warm lookup p99 (budget 50 us) | PASS (0.30 us) | PASS (0.20 us) |
| 256-pipeline storm | PASS (256/256 Ready, 0 submit compiles) | PASS (256/256 Ready, 0 submit compiles) |
| `slice5-load --frames 2000` | PASS (gen 11, 8/8 resizes, 2/2 min) | PASS (gen 11, 8/8 resizes, 2/2 min) |
| L1 / L2 fault injection | PASS (all rejected, VUID=0) | PASS (all rejected, VUID=0) |
| Warm second run | PASS (0 lifts, 23.93 -> 1.23 ms, 19.4x) | PASS (0 lifts, 6.08 -> 0.65 ms, 9.4x) |
| `--plant-swapped-export` | PASS (2/2 detected) | PASS (2/2 detected) |
| `--plant-wsi-semaphore` | PASS (22 VUID, 9 SYNC-HAZARD) | PASS (20 VUID, 9 SYNC-HAZARD) |
| Regressions s1 / s2 / s4 / oracle diff; instgen p50 / p99 | PASS (614 / 866 us) | PASS (25/25 exact; 622 / 1055 us) |

Sign-off: Gate 5 technical checks PASS on RTX 5070 and AMD RDNA2 iGPU; awaiting owner sign-off before Slice 6.

## 7. Deferred (only these)
- **Slice 6:** PE32+ loader and `kernelx` OS / memory layer.
- **Slice 7:** thread-direct `d3d12_xs`; dedicated compute / transfer queue submits with QFOT (spec 14 §6); `PointSize`
  extras (edge flag, layer, viewport) and provoking-vertex pipeline state.
- **Slice 8:** AddrLib swizzle for 1 B / 2 B, 3D and MSAA surfaces (spec 14 §6).
- **Slice 9:** BVH4 / ray-tracing R1 lowering of `0xe6` / `0xe7`; NGG / GS via `Stage::Mesh`.
