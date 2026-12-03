# 02: Architecture RFC (Gate 2)

Status: **approved 2026-12-02** (Gate 2 record in §13). Phase 3 starts with Slice 1; E9, E10 and the ring check
are recorded in `specs/05-slice1-memory-measurements.md`.

iron-biscuit is an independent, modular RDNA2-to-Vulkan translation and runtime architecture built from public specifications.

Slices 1-8 are signed off. The active milestone is [v0.1.0 hardening](specs/24-v0.1-hardening-plan.md) as defined by Spec 24. It covers the task-engine wait fix, the `biscuit inspect` and `biscuit run --overlay` CLI commands, host recording, binding and submission performance with 10,000-draw lists, and shader lift latency measurement. [Spec 24 §5](specs/24-v0.1-hardening-plan.md#5-exit-criteria-for-v010-all-required-steady-state) defines the exit criteria. Slice 9 (BVH4 ray tracing) is deferred until after v0.1.0.

Inputs: `CLAUDE.md`, the Gate 1 decisions D1–D8 (recorded in §1),
`specs/01–04`, and measurements taken on the target machine on 2026-12-02 (`vulkaninfo.txt`, git-ignored, plus
`tools/vkprobe e1` and `e4`). Measured values are tagged **[M]**; everything else keeps the provenance tiers of
`CLAUDE.md`.

**What changes the plan.** Two gating experiments came back negative on the RTX 5070: a sparse buffer with a
device address cannot be backed by CPU-mappable VRAM (E1), and the driver maps memory above 2^40 (E4). D3 = M1
was approved *gated on E1*, so the memory design in §5 is a revised proposal that needs a fresh decision (§13, item 1).
Everything else in Gate 1 holds.

---

## 1. Gate 1 record

| ID | Owner's pick | Consequence in this RFC |
|---|---|---|
| D1 | **A**: clean core, `bind` empty | Constants have documented public or measured provenance; slices are driven by load generators and oracles (§11) |
| D2 | **V-any**: Vulkan; Win11 + RTX 5070 primary, Linux portable | Every feature is gated individually by query; no vendor branch outside `gpu` |
| D3 | **M1**, gated on E1 | **E1 failed.** Revised host-split design in §5, pending re-approval |
| D4 | **Recommended** | GFX10.1/10.3 decoder, typed SSA, ReadLaneElimination, checked Erosa–Hendren, paired Wave64 for compute only, graphics stages fail closed (§8) |
| D5 | **Recommended** | `IoRing`/`io_uring`, CPU SIMD BCPack behind a codec plug-in, detile on write, Mesa AddrLib oracle (§9) |
| D6 | **R1** | Emulate the BVH node test in lifted SPIR-V (§10) |
| D7 | **Round-trip oracle + one small load generator per slice** | Generators live in `tools/`, never in `crates/` (§11) |
| D8 | **L1** | Rust workspace, `MIT OR Apache-2.0`, six modules plus empty `bind` (already scaffolded) |

## 2. Host profile [M]

| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26200 |
| CPU / RAM | Ryzen 5 9600X (Zen 5, AVX-512) / 31.1 GiB visible to the OS |
| Board / BIOS | MSI B650M Gaming WiFi (MS-7E30), BIOS 1.D4 (2025-10-23) |
| dGPU | GeForce RTX 5070, PCI `10de:2f04`, 12,227 MiB; driver **617.14**; Vulkan **1.4.351** |
| PCIe link | Gen 4 ×16 (current = max), per `nvidia-smi`. The card supports Gen 5; the board caps it |
| BAR1 | **16,384 MiB**: Resizable BAR is on |
| iGPU | AMD Radeon Graphics (RDNA2, PCI `1002:13c0`), AMD driver 25.10.30.02, Vulkan 1.4.315, **also enumerated** |
| Toolchain | rustc/cargo 1.100.1 (stable, MSVC target); MSVC from Visual Studio 18 Community + Build Tools; Vulkan SDK 1.4.363.0; SPIRV-Tools v2026.4 |

## 3. E1–E8 on the RTX 5070 [M]

| ID | Fields | Value | Verdict |
|---|---|---|---|
| E1 | `sparseBinding` / `sparseResidencyBuffer` / `sparseResidencyAliased` | true / true / true | ok |
| | `residencyNonResidentStrict` | true: unbound pages read as zero | ok, and it gives wild-pointer safety for free |
| | `sparseAddressSpaceSize`, `maxBufferSize` | 0x100_0000_0000 (1 TiB) both | one window covers the guest's 2^40 space |
| | Sparse BDA buffer (`SPARSE_BINDING\|RESIDENCY\|ALIASED`) `memoryTypeBits` | **type 1 only (DEVICE_LOCAL)**; 64 KiB alignment | **FAIL**: the sparse window cannot be CPU-mapped |
| E2 | `VK_EXT_descriptor_heap` / `descriptorHeap` | present / true (`descriptorHeapCaptureReplay` true) | the rank-1 binding path is available |
| | `maxPushDataSize` | 256 B | 32 push addresses per draw |
| | buffer / image / sampler descriptor size | 16 / 32 / 32 B (buffer alignment 8) | |
| | `maxResourceHeapSize` / `maxSamplerHeapSize` | 32 MiB / 128 KiB; reserved ranges 0x17A00 / 0x200 B | |
| | 16-byte-base constant-bank microbenchmark | not run (needs Slice 2) | **open** |
| E3 | `VK_EXT_map_memory_placed` | **absent** | expected: no placed mapping on Windows |
| | `VK_EXT_external_memory_host`, `minImportedHostPointerAlignment` | present, 4 KiB | the M2 path exists |
| E4 | `vkMapMemory` address for 8 × 1 GiB in types 2, 3, 4 | 0x1C8_1370_0000 … 0x1C9_D370_0000 (~1.78 TiB) | **FAIL**: every mapping lands above 2^40 |
| E5 | heap 0 (device-local) | 11.66 GiB, budget 10.91 GiB at idle | 7/8 guard ≈ **9.55 GiB** |
| | heap 1 (system) | 15.55 GiB, budget 14.80 GiB | |
| | types | 0: none (h1) · 1: DL (h0) · 2: HV\|HC (h1) · 3: HV\|HC\|HCached (h1) · **4: DL\|HV\|HC on heap 0** | full ReBAR: the whole of VRAM is CPU-mappable |
| | `VK_EXT_memory_budget` | present | |
| E6 | `minUniformBufferOffsetAlignment` / `minStorageBufferOffsetAlignment` | 64 / **16** | a UBO cannot sit at a 16-byte guest base; an SSBO can |
| | `maxPushConstantsSize`, `nonCoherentAtomSize`, `minMemoryMapAlignment` | 256, 64, 64 | |
| | `maxUniformBufferRange` / `maxStorageBufferRange` | 64 KiB / 4 GiB − 1 | |
| | `bufferImageGranularity` | 1 KiB | |
| E7 | subgroup size min / max | **32 / 32** | Wave64 must be emulated (paired, compute only) |
| | `requiredSubgroupSizeStages`, `computeFullSubgroups`, `subgroupSizeControl` | all 14 stages, true, true | |
| | `shaderMaximalReconvergence`, `shaderSubgroupRotate` (+clustered) | true, true | |
| | `shaderSignedZeroInfNanPreserveFloat16/32/64` | true / true / true | |
| | `shaderDenormPreserveFloat32` / `shaderDenormFlushToZeroFloat32` | **false / false** | fp32 denormal behaviour cannot be pinned (S3) |
| | RTE / RTZ fp32, independence | true / true, `INDEPENDENCE_ALL`; `shaderFloatControls2` true | |
| E8 | `VK_KHR_unified_image_layouts`, `VK_EXT_memory_priority`, `VK_EXT_pageable_device_local_memory` | present | |
| | `VK_KHR_ray_query`, `VK_KHR_acceleration_structure` (rev 13), `VK_KHR_ray_tracing_pipeline` | present | |
| | `VK_EXT_mesh_shader`, `VK_EXT_device_generated_commands` | present (deferred by D4) | |
| | `VK_EXT_descriptor_buffer` | present but deprecated in favour of the descriptor heap | last-resort path only |

## 4. Driver, BIOS and machine surprises

| # | Finding | Impact | Action |
|---|---|---|---|
| S1 | **E1 fails**: sparse BDA buffers accept only DEVICE_LOCAL (type 1) | The central M1 idea (one physical page, CPU and GPU both touching it) is unavailable on this driver | §5 revised design; follow-up **E1b**: rerun with `SPARSE_BINDING` alone and without BDA, to confirm it is not caused by the flag combination |
| S2 | **E4 fails**: driver mappings sit at ~1.78 TiB | The "hand the guest the driver's address" option breaks the below-2^40 rule | Row rejected on this host. Follow-up **E4b**: see whether a size or allocation order puts the mapping lower (low expectations) |
| S3 | fp32 denormals: neither preserve nor flush-to-zero is guaranteed | Spec 01's denormal rules cannot be honoured exactly on NVIDIA | The lifter emits no fp32 `DenormPreserve`/`DenormFlushToZero` mode on this host; denormal cases are marked host-divergent in differential runs and checked on the iGPU (S6) |
| S4 | ReBAR is **on**, BAR1 16 GiB, heap 0 ≥ 9 GB | Positive. vkd3d-proton's ≥ ~9 GB ReBAR heuristic is met; no BIOS change needed | ReBAR types are used for write-mostly staging and rings, never for data the CPU reads (0.09 GB/s) |
| S5 | PCIe Gen 4 ×16, not Gen 5 | ~32 GB/s each way in theory; imported-page (M2) and staging bandwidth are bounded by this | Slice 1 measures what the link actually delivers; nothing assumes Gen 5 |
| S6 | **Two Vulkan devices**; the iGPU is RDNA2 with subgroup **32–64**, fp32 denormal preserve, ray query | Device order is not stable (the AMD switchable-graphics layer can reorder). It is also an opportunity: a native Wave64, RDNA2-family executor in the same box | `gpu` selects by `deviceUUID`/vendor, never by index. The iGPU becomes a **secondary differential executor** for Slice 3 (native Wave64, denormals); it is never a performance target. Its UMA carve-out (~5.3 GiB heap) is taken from system RAM |
| S7 | Third-party implicit layers load into every Vulkan process: RTSS (API 1.3, prints a loader warning), Rockstar Social Club (API 1.0.70), Steam overlay, Steam Fossilize, NV Optimus/present, AMD switchable graphics | They hook submission and present, which distorts timings, Validation Layer runs and RenderDoc captures | All measurement, VVL and capture runs set `VK_LOADER_LAYERS_DISABLE=~implicit~` in the *harness* (the E1/E4 runs did). The runtime's own config keeps the no-env-switch rule |
| S8 | `vulkaninfo` on `PATH` is the driver's (`System32`), not the SDK's 1.4.363 | Minor: the dump comes from the loader that ships with the driver | Use `%VULKAN_SDK%\Bin\vulkaninfoSDK.exe` when newer struct coverage matters |
| S9 | VS 2022 Build Tools were not installed; VS 18 (2026) Build Tools with the VC tools already were | None: the MSVC linker works (vkprobe built) | Nothing |

## 5. Memory and coherency (`mem`): Option A, first-class on Windows (approved)

What survives from D3 unchanged: the four identities (guest CPU VA, guest GPU VA, logical 64 KiB
page, host device address); one backing record per logical page (generation, pool slot, alias set, last writer,
per-queue retire value); remap as a transaction with mapping epochs on a timeline semaphore; the 7/8 budget guard;
sparse mips from the page pool; the 2 MiB radix map used only at view and build time; no write-watch, no page
protection, no hashing.

What E1 + E4 remove: CPU and GPU sharing one physical VRAM page *inside the window*. The proposal is to
**split by direction of traffic** and keep the constant-add property for everything the GPU touches at volume.

```
 GPU window  W   one sparse BDA buffer (≤ 1 TiB) bound to DEVICE_LOCAL (type 1) 64 KiB pages
                 gpu(g) = B_W + (g − W0)                          exact aliasing; unbound reads = 0
 Shared region H one contiguous range of guest section views, committed, imported once
                 (VK_EXT_external_memory_host) as one buffer:   gpu(g) = B_H + (g − H0)
 Shader rule     gpu(g) = (g − H0 < |H|) ? B_H + (g − H0) : B_W + (g − W0)   one compare+select per pointer root
```

| Class (D3) | Placement here | CPU→GPU visibility | GPU→CPU visibility |
|---|---|---|---|
| Page pools (RTs, streamed textures, transient aliases) | W, type 1 | GPU-only; `stream` writes through copies | not needed |
| GPU-writable scratch (skinning out, GPU scratch) | W, type 1 | Initial contents copied at the first publish | not needed |
| Coherent (small; CPU reads GPU results) | **H**: system pages, imported | Immediate (same physical page) | Immediate; CPU reads at system-RAM speed |
| GPU-read-only, CPU-written (constants, upload rings) | **H** if it fits the H budget, else W + publish | Immediate in H; in W, a copy at the publish boundary | not needed |
| Runtime staging (publish sources, stream uploads) | **R**: non-sparse device-local host-visible ring, sized from the BAR heap and budget | CPU writes only; GPU reads by device address; chunks retire by timeline value | never read by the CPU |
| Non-coherent (CPU reads after an explicit flush) | W | Copy at publish | Copy back on the guest's flush call only, rounded to `nonCoherentAtomSize` |
| CPU-only | Ordinary sections | n/a | n/a |

- **Publish** is the single API boundary through which a CPU-written W range becomes GPU-visible. Under D1 = A
  only the load generator calls it; whether a real guest reaches it is a `bind` question this RFC does not answer.
- **Cost moved, stated plainly:** shader traffic to H crosses PCIe Gen 4 (imported pages measured 8–22× slower on
  NVIDIA), and W ranges written by the CPU cost a copy per publish. Requirement 2 of D3 ("no
  per-submission work") now holds only for H and GPU-only classes.
- **Gates before Slice 1 code:** **E9**: can a *section view* (not `VirtualAlloc` memory) be imported, and does
  aliasing two views of one section survive the import? **E10**: GPU read and atomic bandwidth on H against W
  on this link. If E9 fails, H becomes plain `VirtualAlloc` memory and loses aliasing (aliased shared ranges then
  fall to M3, as D3 already allows).
- **Capability selection, no hardware assumptions:** M1 vs Option A (sparse type bits after E1), ring size (BAR heap
  vs largest device-local heap, `VK_EXT_memory_budget`), UMA (no ring), constant path (descriptor heap vs rebased
  push descriptor) and Wave64 (native vs paired, subgroup size range) are chosen once at device creation from
  queries. `VkDeviceMemory` pool slabs are 256 MiB-1 GiB on every GPU.
- **Windows-first:** `IoRing` and the Win32 section/placeholder primitives are called directly behind thin
  compile-time `#[cfg(windows)]` modules; no runtime indirection exists for portability. Where E1 passes
  (e.g. RADV with placed mapping), H collapses into W at device creation.

## 6. GPU, submission and binding (`gpu`, `frame`)

- **Submission:** no CPU wait in the submit path; retire by timeline value; guest memory-value waits split command
  lists and never hold whole submissions; sparse binds are ordered against work only through epoch semaphores
  (spec 03: binds are not ordered against command buffers, even on one queue).
- **Device choice:** by UUID; the dGPU is the runtime device, and the iGPU is opened only by oracle tools.
- **Constant path, now that `descriptorHeap` is confirmed:** rank 1 = descriptor heap with the per-draw
  address pushed via `PUSH_ADDRESS` (8 B each, ≤ 32 per draw within 256 B); rank 2 = push descriptor at
  the base rounded down to 64 B with the remainder added in the shader; rank 3 = raw BDA; rank 4 = descriptor
  buffer. Slice 2's microbenchmark (10k draws at +16/+32/+48 B, timestamp queries, Nsight shader inspection)
  decides between ranks 1 and 2; because `minStorageBufferOffsetAlignment` = 16, an SSBO variant of rank 2 is added
  to the benchmark.
- **Images and samplers:** descriptor heap (32 B image/sampler descriptors, 2,032 embedded samplers);
  `VK_KHR_unified_image_layouts` used; `VK_EXT_memory_priority` + `pageable_device_local_memory` feed the budget guard.
- **Pipelines:** compiled off the submit thread; a missing pipeline is a skipped draw plus a counter, never a stall.

## 7. Module tree (D8, unchanged)

`bind` (empty) → `frame` → {`gpu`, `mem`, `stream`}; `lift` and `isa` are below and independent of the runtime.
Ownership rules, the 1,500-line cap, no globals outside `frame`'s queue and `mem`'s pool, no env switches in
the runtime, and no title constants outside `bind` stay as in D8. `tools/` holds probes, oracles and the per-slice
load generators; nothing in `crates/` depends on `tools/`.

## 8. Shader lifter (`lift`, `isa`)

- `isa` tables generated from AMD's MIT ISA XML for **GFX10.1 and GFX10.3**, target as a parameter; encodings
  cross-checked against `llvm-mc`/`llvm-objdump` with `--mcpu gfx1013` and `gfx1030` (`tools/oracle`).
- Pipeline: decode → CFG → typed SSA → ReadLaneElimination (typed refusal when the lane is not constant) →
  resource discovery → checked Erosa–Hendren structuriser (the post-condition runs every time) → SPIR-V with
  `PhysicalStorageBuffer64` → `spirv-val`.
- Wave64: E7 confirms a fixed 32-wide subgroup, so **paired Wave64 (lanes n, n+32) for compute only**; vertex and
  pixel cross-half ops, barriers in paired loops, odd group sizes and over-budget register twins fail closed (spec 02 C1).
  `requiredSubgroupSize = 32` with `computeFullSubgroups` is set on every paired compute pipeline.
- Float: spec 01's 14 lowering rules are normative; signed-zero/Inf/NaN preservation is requested
  (supported); fp32 denormal mode is left unset on NVIDIA (S3).
- Unknown opcodes, modifiers or idioms are a typed compile error, never a guess.

## 9. Streaming (`stream`)

`IoRing` on Windows, `io_uring` on Linux, behind one queue trait. Codex's request state machine (accepted → read →
decoded → GPU-ready → ordered completion), with buffers kept until every owner retires. Codecs: stored, zlib,
and the BCPack entropy layer from Microsoft's MIT `silicon-rans`, CPU SIMD (the 9600X has AVX-512), with
table providers as a plug-in and no tables in the repository. Detile on write against the Mesa AddrLib oracle
(`tools/addrlib-sys`). Destinations are W pages (§5); uploads stage through ReBAR (type 4) rings, which the CPU writes only.

## 10. Ray tracing (R1)

Emulate the RDNA2 BVH node test (the ray–box/triangle intersect instruction) as a SPIR-V function in the lifter,
checked against a CPU reference written from the public ISA document. `VK_KHR_ray_query` and acceleration
structures are present, but they are used only in the optional generic Slice 5 exercise (Codex's rules), never on
the R1 path.

## 11. Vertical slices (Phase 3), one at a time

Each slice has one load generator in `tools/` and passes only on external evidence. Every run disables the implicit layers (S7).

| Slice | Delivers | External check (pass condition) | Load generator |
|---|---|---|---|
| **1 Memory + timeline** | `mem` W + H, transactional remap, epochs, publish, budget guard; `frame` retire-by-value; minimal `gpu` | VVL with synchronisation validation clean; Tracy: zero CPU waits in the submit path; coalesced bind batch < 1 ms (D3 E2); E9/E10 numbers recorded | Random reserve/alias/remap/publish traffic with a GPU checksum compute pass, compared against the CPU's expected contents |
| **2 Binding** | Descriptor-heap constant path + fallbacks, image/sampler heap | VVL clean; RenderDoc capture; the microbenchmark decides rank 1 vs 2, with numbers in the slice note | 10k-draw constant-offset generator |
| **3 Lifter** | `isa` + `lift` to SPIR-V, paired Wave64 compute | `llvm-mc` encoding agreement; `spirv-val` clean; **round-trip oracle**: open-source shaders compiled to gfx1013/gfx1030 code objects by LLVM, lifted, run on the RTX 5070, outputs bit-compared with the same source compiled straight to SPIR-V; native Wave64 cross-check on the iGPU | The round-trip corpus driver |
| **4 Streaming** | `stream` queue, zlib + BCPack entropy, detile on write | Byte equality with the AddrLib oracle; zlib output equal to the reference library; Tracy: no guest-thread blocking | Synthetic request storm over a generated file set |
| **5 RT (R1)** | Node-test emulation in `lift` | Bit agreement with the CPU reference over generated rays/boxes/triangles; VVL clean | Generated BVH node + ray batches |

Tools needed later and not installed now: LLVM (`llc`, `llvm-mc`, `llvm-objdump`) for Slice 3, Tracy and RenderDoc
for Slices 1–2, and WSL2 only if the Mesa ACO oracle of spec 04 is wanted alongside LLVM.

## 12. Mentorship touchpoints (hot paths)

Before each of these is implemented I walk you through memory layout, barriers and hardware behaviour, and ask
whether you want to write the core yourself with review: the page record and remap transaction (S1); the
submit and retire path (S1); the per-draw push path (S2); paired-Wave64 lowering and the structuriser
(S3); the BCPack entropy decoder and SIMD detile (S4); and the node-test function (S5).

## 13. Gate 2 record (2026-12-02)

1. **Memory:** Option A (W + R + H) is the first-class Windows architecture, not a fallback; every fast path is
   selected by runtime capability probes; slabs 256 MiB-1 GiB. E9 and E10 ran first (spec 05).
2. **iGPU:** yes, as a Windows shader oracle only; the primary GPU is chosen by capability and preference, never index.
3. **Slice order and checks:** accepted.
4. **fp32 denormals:** host-divergent on GPUs without float-control support, accepted.
5. **Gate 2:** approved; Phase 3 Slice 1 starts after the mentorship walk-through of `mem` and the timeline path.

## 14. Gate 3 amendment: slice order from Slice 4.5 on

This amendment was proposed on 2026-12-02 for owner approval at Gate 3 before Slice 5 implementation. Source:
`specs/13-slice4-handoff.md` §5 (Slice 5 entry state) and the Slices 1-4 audit roadmap. Where this section and §10 or
§11 disagree, this section wins once approved.

**Why.** §11 placed RT (R1) in Slice 5. Spec 13 §5 shows the next blockers are graphics-stage lifting and
presentation, not ray tracing: no guest frame can reach the screen before vertex/pixel stages, a swapchain and a
pipeline cache exist. R1 moves to Slice 9, after the loader and the command path that first exercise it.

| Slice | Delivers | External check (pass condition) |
|---|---|---|
| **4.5 Audit Zero hardening** | Every audit item: P0-1..P0-5 with regressions; P1-1..P1-5 lift surface (Wave64 graphics scalarized EXEC/VCC, uniform barriers, FTZ dedup, `allow_unrooted_bda` roots with the whole-window I3 wait, MIMG sample / gather / resinfo, LDS `read2/write2/swizzle`, implicit-LOD samples outside the EXEC predicate); P1-6 thread-local recording with execute-time merge; P1-7 slab suballocator and general image specs; P1-8 sampling stages; P1-9 `MAX_QUEUES` 8, per-wait stage `Submitter`, chained `SparseBinder`; P1-10 placeholder coalescing; P1-11 8192 px, 13 formats, chunked regions, `Streamer::cancel`, detile 1 B / 2 B; P1-12 guest-indexed heaps, thread-safe heaps, root push words; P1-13 `spirv-val` gating; P2-1..P2-5; `xtask check` crate-DAG guardrail. Note: `specs/14-slice4.5-hardening-handoff.md` | `cargo test --workspace` on a clean clone, and with `BISCUIT_REQUIRE_SPIRV_VAL=1`; `cargo xtask check` 0 errors; AddrLib sweep 0 mismatches; `slice1-load`, `slice2-load`, `slice4-load` (incl. `--mode alloc`) and `oracle diff` (incl. `isa_ds_read2_swizzle`) stay 0 VUID / 0 SyncVal hazard on the RTX 5070 and the RDNA2 iGPU |
| **5 Graphics lifting, swapchain, two-level cache** | `isa`: `Vintrp`, `Exp`, `Vop3p`, `Dpp8`, `mimg::A16`; `image_bvh*` decode and print only. `lift`: vertex/pixel stage I/O, cube sampling, `OpImageFetch` on sampled-only formats, bindless image / sampler dynamic indexing, FP16 ALU lowering, tessellation-control LDS (all deferred from Slice 4.5, spec 14 §6), deterministic L1 SPIR-V cache. `gpu`: surface-aware selection, `VK_KHR_swapchain`, L2 `VkPipelineCache` with off-thread compiles | VS + PS oracle on the iGPU against lifted SPIR-V on both GPUs (pixel parity, 0 VUID, 0 SyncVal hazard, `spirv-val` 1.3 + 1.4); 2,000-frame windowed present with resize and minimize |
| **6 Loader and OS** | In-process PE32+ loader (relocations, import registry, TLS, unwind); `os` memory aliasing, threads, sync, time | Source-built guest load generator #1 boots 100/100 under forced relocation |
| **7 Thread-direct `d3d12_xs`** | D3D12 command lists on the Slice 4.5 recording merge and guest-indexed heaps; dedicated compute / transfer queue submissions with queue-family ownership transfers; minimum D3D12 COM surface | Guest #2: 4 recording threads, 2,000 presented frames byte-exact against a native Vulkan twin |
| **8 Services and DirectStorage** | Runtime services (async queue, input, audio null sink); `IoRing` + zlib + BCPack plug-in into the Slice 4 detiler; AddrLib-derived 1 B / 2 B, 3D and MSAA swizzle tables | Guest #3: streamed texture visibly changes the presented frame; byte-exact inflate; 0 leaked pages or slots |
| **9 Advanced graphics, Wave64 classifier, compute RT (R1)** | Four-pattern Wave64 graphics classifier; mesh/amplification and tessellation stages; full `ExecuteIndirect`; R1 `IMAGE_BVH*_INTERSECT_RAY` software node test (the §10 R1 work, moved here) | Guest #4: exact agreement with a CPU BVH4 reference and the native RDNA2 oracle over generated rays, boxes and triangles; planted child-order flip detected |
| **10 Optional `VK_KHR_ray_query` acceleration** | Hardware ray queries only for recognized whole-traversal loops whose geometry the frontend tracks; R1 stays the universal fallback | 0 mismatches against Slice 9 R1 and the CPU reference, and at least 20% end-to-end speedup including AS builds, before any workload class is switched |

Unchanged: one slice at a time, each verified externally before the next (§11 rule); implicit layers off in every
run (S7); mentorship walk-throughs before each hot path (§12): graphics lowering and the pipeline cache (Slice 5),
thread-direct recording and the execute-time merge (Slice 7), `IoRing` and the codecs (Slice 8), BVH4 node-test
lowering (Slice 9). Every upper crate depends downward only; `cargo xtask check` enforces the core crate DAG.
