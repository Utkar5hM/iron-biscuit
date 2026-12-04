# iron-biscuit

iron-biscuit is an independent, modular RDNA2-to-Vulkan translation and runtime architecture built from public specifications. The Rust runtime supports source-built x64 PE32+ guests and RDNA2 (gfx1030) graphics on Vulkan 1.4. The implementation uses public AMD ISA, SPIR-V, Vulkan, PE/COFF and Windows specifications, with open-source references and synthetic inputs for verification.

The loader maps guest images and resolves imports through a registry populated by the OS shim and services. Guest writes become GPU-visible through explicit `Xmem::publish`, which drains dirty alias pages through `AliasBitmap::take_dirty` into the staging ring. The graphics stack lifts RDNA2 shaders to SPIR-V and handles texture detiling, Vulkan submission and presentation. The `biscuit-d3d12` frontend records into preallocated command lists and submits across DIRECT, COMPUTE and COPY queues with queue-family ownership transfers. The submission owner encodes short lists, and the recording threads encode longer lists.

## Workspace

- `biscuit-mem`: Virtual memory manager, sparse page remapping, and coherency tracking. `win.rs` calls the Win32 placeholder APIs (`VirtualAlloc2`, `MapViewOfFile3`) through FFI; the bookkeeping modules (`page`, `policy`, `pool`, `remap`, `ring`, `timeline`) use no `unsafe`.
- `biscuit-frame`: Constant-bank rebasing, epoch-gated descriptor slot table (`GuestSlotTable`), lock-free `RecordList`/`AliasBitmap` recording, and cross-queue/window alias write-hazard tracking (`#![forbid(unsafe_code)]`).
- `biscuit-gpu`: Vulkan 1.4 backend (sparse bind with bind-timeline chaining, thread-safe descriptor heaps / push UBO / BDA paths, timeline submission on any queue with per-wait stage masks, GPU compute detiler `detile.comp`, staging ring backing, sparse textures and slab-suballocated plain images via `ImageAllocator`, surface-aware `Device::new_presenting` + `VK_KHR_swapchain` with binary WSI semaphores and `VK_EXT_swapchain_maintenance1` present-fence retirement, L2 `VkPipelineCache` persistence, async off-submit-thread `PipelineCompiler`, and Sync2 upload/barrier helpers).
- `biscuit-isa`: Pure-Rust RDNA2 (gfx1030) instruction decoder and formatter backed by AMD's MIT MR-ISA XML, including `Vintrp`, `Exp`, `Vop3p`, `Dpp8`, `mimg::A16`, and BVH decode/print (`#![forbid(unsafe_code)]`).
- `biscuit-lift`: RDNA2 to SPIR-V 1.6 compiler with typed SSA IR, checked CFG structurizer (reducible + irreducible `OpSwitch` dispatch, R1-R7 verifier, control-dependence workgroup-uniform barriers), compute Paired64 (2x32 twinned VGPRs), graphics `Mode::Single` VS/PS stage I/O (`VINTRP`, `EXP`, `OpDemoteToHelperInvocation`, quad-uniform derivatives), FP16 ALU/converts, cube sampling, sampled-only `OpImageFetch`, bindless `NonUniformEXT` indexing, tessellation-control LDS, selective FP32 denormals, and deterministic L1 SPIR-V disk cache (`#![forbid(unsafe_code)]`).
- `biscuit-stream`: Pure-Rust GFX10.3 texture swizzle/detiler (`SW_LINEAR`, `SW_64KB_S`, `SW_64KB_D`, `SW_64KB_R_X`, `SW_64KB_Z_X`; 1 to 16 B elements up to 8192 px, thin 3D and 2/4/8-sample `Z_X` surfaces, chunked 2D mip-chains & mip-tails) and staging-ring request state machine (`#![forbid(unsafe_code)]`, zero Vulkan deps).
- `biscuit-loader`: In-process PE32+ mapping with base relocation, registry-first imports and delay imports, `GetProcAddress` interposition, counting trap stubs, TLS and x64 unwind registration.
- `biscuit-os`: `kernelx` OS shim with 64 KiB / 4 MiB VA and PA aliasing, explicit publish, threads, fences, clocks, task queues and async operations.
- `biscuit-svc`: Guest service registry with runtime and system queries, local-directory saves, and input/audio creation stubs.
- `biscuit-d3d12`: `d3d12_xs` COM frontend with three guest queues, command allocators and lists, placed and committed resources, descriptor heap and push-descriptor backends, root signatures, graphics and compute PSOs, fences and presentation. A single submission owner pairs queue-family ownership transfers through timeline waits. Unimplemented COM slots reach a counting trap.
- `biscuit-storage`: PC-shaped DirectStorage queues behind a project export, with Windows IoRing (overlapped `ReadFile` fallback), a staging ring, stored streams, a clean-room CPU zlib inflate, a generic GPU entropy hook (synthetic run-time tables, not BCPack-compatible), and memory, buffer and texture destinations including tiled uploads.
- `biscuit-bind`: Strictly empty ABI placeholder with zero dependencies and zero dependents.

`cargo xtask check` enforces the [core crate dependency graph](xtask/src/dag.rs). Core crates cannot depend on tools or `xtask`.

### Tools

- `tools/guests`: Source-built `no_std` PE32+ guests with `raw-dylib` imports for loader, OS and service coverage; `guest2` drives `biscuit-d3d12` with four recording threads and three queues; `guest3` drives `biscuit-storage` and `biscuit-d3d12` through streaming, ordering, entropy, tiled upload and shutdown scenarios.
- `tools/slice7-load`: Gate 7 harness for `guest2`: presenting and offscreen runs on the `heap` and `push` backends, native Vulkan parity, two-pass warm cache, GPU timestamps and six planted faults.
- `tools/slice8-load`: Gate 8 harness for `guest3`, covering async storage, staging-ring reuse, streamed texture sampling, shutdown with pending requests, four planted faults and recording performance.
- `tools/slice6-load`: Forced-relocation boot, alias publish and windowed presentation harness with tile readback and planted faults.
- `biscuit-inspect`: Inspects PE32+ guest imports and can reject trap-bound imports with `--deny-trap`.
- `tools/vkprobe`: Vulkan device capability, WSI surface/swapchain, transfer/format, and constant-path microbenchmark probe.
- `tools/addrlib-sys`: Offline Mesa AddrLib (MIT) equation emitter and GFX10.3 layout parity sweep (`--emit-equations`, `--sweep-slice4`, `--sweep-slice8`).
- `tools/slice1-load`, `tools/slice2-load`, `tools/slice4-load`, `tools/slice5-load`: Hardware stress, slab-allocator (`--mode alloc`), detile parity (including `--mode parity8` for the Slice 8 rows), end-to-end rendered frame (Slices 1-4), live windowed swapchain + resize/minimize + 256-pipeline storm + L1/L2 cache fault (`slice5-load`), planted-fault, and benchmark harnesses with Vulkan Validation Layers and SyncVal.
- `tools/oracle`: Real-silicon AMD RDNA2 iGPU oracle (`VK_AMD_shader_info` ELF/ISA extractor), dual-GPU compute (`diff`) and paired VS+PS graphics (`gfx-diff`) differential verifier, and cross-process L1 determinism checker (`l1 --check`).

## Status

v0.1.0 hardening complete ([Spec 25](docs/specs/25-v0.1-handoff.md)); two stated E6 timing misses accepted by the owner.

| v0.1.0 exit gate | RTX 5070 | AMD RDNA2 iGPU |
|---|---|---|
| E3 Slice 8 record p50 / p99 at 1k, ns/draw | 138 / 333 | 146 / 445 |
| E4 10k/1k p50 ratio, Slice 7 / Slice 8 | 1.03 heap, 1.02 push / 0.93 | 0.89 push / 0.92 |
| E5 Record-to-submit p50 at 1k, us | 366.4 heap, 368.3 push | 523.7 push |
| E6 Cold create-to-first-frame, ms | 9.79, pass | 13.09, missed |
| E7 Steady-state Vulkan allocation calls at 1k and 10k | 0 | 0 |
| E8 GPU p50, us (change vs H0) | 111.4 (+1.0%) | 236.2 (+1.9%) |
| E9 Fence event minus blocking p99, us | 12.2 | 14.6 |

| Slice | Scope | Verification |
|---|---|---|
| Slice 1 | Sparse virtual memory & remap core | VVL + SyncVal PASS on RTX 5070 and AMD RDNA2 iGPU |
| Slice 2 | Descriptor heap, constant paths, I3/I10 tracking | 2,000-frame VVL + SyncVal PASS on both GPUs |
| Slice 3 | `biscuit-isa`, `biscuit-lift`, Paired64, dual-GPU oracle | 21/21 bit-exact on AMD iGPU; RTX 5070 Paired64 bit-exact (except expected FP32 denorm preserve / NaN payloads); 0 VUID, 0 SYNC-HAZARD |
| Slice 4 | `biscuit-stream` GFX10.3 detiler, GPU compute detile, sparse textures, first end-to-end rendered frames (Slices 1-4) | 34,848 layouts / 1.31B addresses 0 mismatches; 14,580 GPU detile dispatches 0 mismatches; 2,000-frame VVL + SyncVal `RT_A == RT_B` PASS on RTX 5070 (+ `--async-queue`) and AMD iGPU; 0 VUID, 0 SYNC-HAZARD, 0 leaks; all 3 planted faults detected |
| Slice 5 | Graphics lifting (`VINTRP`/`EXP`/`Vop3p`/`Dpp8`/`mimg::A16`/BVH decode, VS/PS I/O, FP16, cube, sampled-only fetch, bindless, TCS LDS), `VK_KHR_swapchain` + present-fence retirement, deterministic L1 SPIR-V cache + L2 `VkPipelineCache` + async `PipelineCompiler` (`docs/specs/15-slice5-graphics-swapchain-cache-contract.md`, `docs/specs/16-slice5-handoff.md`) | Dual-GPU VVL + SyncVal PASS on RTX 5070 and AMD iGPU: 2,783/2,783 LLVM 23.1.5 ISA oracle lines (0 mismatches), 9/9 `oracle gfx-diff` bit-exact on AMD iGPU (RTX 5 exact / 4 <=1 LSB), cold lift p99 <=602 us/stage, warm lookup p99 <=0.30 us, 256-pipeline storm 0 ms submit compile, 2,000-frame windowed present + 8 resizes + 2 minimize/restore PASS (0 VUID, 0 SYNC-HAZARD, 0 leaks), warm L1+L2 speedup 19.4x (RTX) / 9.4x (AMD), 32/32 `oracle l1 --check`, all L1/L2 and planted faults detected |
| Slice 6 | PE32+ loader, `kernelx` memory and OS shim, async task engine, service registry and source-built guest harness | Gate 6 passed on RTX 5070 and AMD RDNA2 iGPU and was signed off by the owner. |
| Slice 7 | `biscuit-d3d12` thread-direct frontend, descriptor heap and push backends, multi-queue QFOT, 3+-queue write tracking, `H` upload/readback placement, first guest 3D frame (`docs/specs/19-slice7-d3d12xs-multiqueue-contract.md`, `docs/specs/20-slice7-handoff.md`) | Gate 7 passed on RTX 5070 and AMD RDNA2 iGPU (40/40 matrix cases on the first attempt) and was signed off by the owner. |
| Slice 8 | `biscuit-storage` async queues, GPU entropy hook, remaining GFX10.3 swizzles and recording performance ([contract](docs/specs/21-slice8-storage-bcpack-swizzle-contract.md), [handoff](docs/specs/22-slice8-handoff.md)) | Gate 8 passed on RTX 5070 and AMD RDNA2 iGPU (66 checks) and is signed off. 1,000-draw record p50, limit 250 ns/draw: `slice7-load` 170 / 184, `slice8-load` 161 / 236 (RTX / AMD). |

[Slice 8 handoff](docs/specs/22-slice8-handoff.md) records the final Gate 8 matrix at `b0718f4` (release, run sequentially; validation runs use VVL + SyncVal with implicit layers off, timing runs use no layers): 66 checks PASS in 67 attempts.

| Gate 8 GPU check | RTX 5070 | AMD RDNA2 iGPU |
|---|---|---|
| `slice8-load` and `parity8`, validated | PASS, 0 VUID / 0 SYNC-HAZARD | PASS, 0 VUID / 0 SYNC-HAZARD |
| Planted faults | `slice8-load` 4/4, `parity8` 2/2, `slice7-load` 6/6 detected | same |
| Regression runs | Slices 1/2/4/5/6/7 and graphics oracle PASS | same |
| Record ns/draw p50 / p99, 1,000 draws, `slice7-load` (p50 limit 250) | 170 / 216 | 184 / 367 |
| Record ns/draw p50 / p99, 1,000 draws, `slice8-load` | 161 / 361 | 236 / 841 |
| Record ns/draw p50 / p99, 3 draws, `slice7-load`; `slice8-load` (reported only) | 233 / 467; 200 / 967 | 267 / 500; 400 / 1167 |
| Submit us p50 / p99, 1,000 draws (reported only) | 21.5 / 251.5 | 26.5 / 389.2 |

The AMD `slice8-load` margin is thin: one of four gate attempts measured p50 259 ns/draw and passed on rerun. BCPack decoding is open, the entropy hook is not BCPack-compatible, and guest-visible MSAA storage uploads are deferred.

[Slice 7 handoff](docs/specs/20-slice7-handoff.md) records the Gate 7 measurements (release, VVL + SyncVal, implicit layers off, run sequentially).

| Gate 7 GPU check | RTX 5070 | AMD RDNA2 iGPU |
|---|---|---|
| `guest2` presented frames (2,000-frame run) | 2,000/2,000 on `heap` and `push`, 0 differ from the offscreen twin | 2,000/2,000 on `push`, 0 differ |
| Hot path | 0 allocations in 21,915 armed recording regions, 0 record locks, 0 submit waits | same |
| Warm pipeline run | creation feedback hit 2 / miss 0 | hit 2 / miss 0 |
| Vulkan validation | 0 VUID / 0 SYNC-HAZARD / 0 leaks | 0 VUID / 0 SYNC-HAZARD / 0 leaks |
| Planted faults | 6/6 detected | 6/6 detected |
| Regression runs | Slices 1/2/4/5/6 clean, graphics oracle 9/9 | Slices 1/2/4/5/6 clean, graphics oracle 9/9 |
| Record ns/draw p50 / submit us p50 (layers off, reported only) | 1,967 / 18.0 | 1,467 / 15.4 |

[Slice 6 handoff](docs/specs/18-slice6-handoff.md) records the Gate 6 host measurements: **100/100 deterministic boots**, load latency **p50 81 us / p99 108 us**, **0 traps** and **0 probes**.

## Roadmap

Slices 1-8 are signed off. v0.1.0 supports source-built PE32+ guests, RDNA2 graphics on Vulkan 1.4, overlay-backed writes and validated 10,000-draw lists. Slice 9 (BVH4 ray tracing, mesh and indirect work), BCPack and GDeflate decoding, input and audio are deferred. [Spec 25](docs/specs/25-v0.1-handoff.md) records the full boundaries and gate results.

Open items and deferred scope are recorded in the [Slice 7 handoff](docs/specs/20-slice7-handoff.md) and the [Slice 8 handoff](docs/specs/22-slice8-handoff.md).

| Slice | Target Scope | Primary Gate |
|---|---|---|
| **Slice 9** | **Ray Tracing R1 & Mesh Shaders** (`biscuit-lift`, `biscuit-gpu`): software BVH4 node-test lowering (`image_bvh_intersect_ray` / `image_bvh64_intersect_ray` from MIT GPURT / RADV `bvh.h` specs), NGG / GS via `Stage::Mesh`, plus `Stage::Amplification` with dynamic output-memory pruning against `VkPhysicalDeviceMeshShaderPropertiesEXT` | Synthetic PE64 guest #4 + dual-GPU RT/mesh parity oracle, 0 VUID, 0 SYNC-HAZARD |
| **Slice 10** | **Optional `VK_KHR_ray_query` Acceleration**: whole-traversal recognition behind a verified speedup gate | End-to-end synthetic guest suite + verified speedup gate on RT workloads |

## Quick start

Build the CLI with `cargo build --release -p biscuit`, then run the binary from `target/release` or add it to your PATH.

```text
biscuit inspect <guest-dir|exe>
biscuit run <guest-dir> --overlay <dir> [--device <sel>]
```

Keep the guest and overlay directories separate and outside the checkout. The overlay receives guest file writes, caches, scratch and saves.

## Verification

Requires Rust 1.85+ and the Vulkan SDK (`glslc`, `spirv-val`, `glslangValidator`).

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo xtask check   # file caps, binary/quarantine guard, shader rebuild diff, crate dependency DAG
cargo run --release -p biscuit-oracle -- diff --wave both --validate
cargo run --release -p biscuit-oracle -- gfx-diff --validate
cargo run --release -p biscuit-oracle -- l1 --check
cargo run --release -p biscuit-slice4-load -- --device rtx --mode parity --validate
cargo run --release -p biscuit-slice5-load -- --device nvidia --mode present --frames 2000 --validate
cargo run --release -p biscuit-slice6-load -- --boots 100
cargo run --release -p biscuit-slice7-load -- --device nvidia --backend heap --validate --frames 2000
cargo run --release -p biscuit-slice8-load -- --device rtx --validate
cargo run --release -p biscuit-slice7-load -- --device nvidia --gate-r1   # spec 21 R1a, layers off
cargo run --release -p biscuit-slice8-load -- --device rtx --gate-r1
```

## License

Dual-licensed under MIT OR Apache-2.0. See `THIRD_PARTY.md` and `THIRD_PARTY_NOTICES` for third-party notices.
