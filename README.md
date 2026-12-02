# iron-biscuit

Clean-room RDNA2 (gfx1030) to Vulkan 1.4 memory, descriptor binding, and shader translation runtime in Rust. Built strictly from public AMD ISA, Vulkan, SPIR-V, and Windows specifications.

## Workspace

- `crates/mem`: Virtual memory manager, sparse page remapping, and coherency tracking. Not `forbid(unsafe_code)`: `win.rs` calls the Win32 placeholder APIs (`VirtualAlloc2`, `MapViewOfFile3`) through FFI; the bookkeeping modules (`page`, `policy`, `pool`, `remap`, `ring`, `timeline`) use no `unsafe`.
- `crates/frame`: Constant-bank rebasing, epoch-gated descriptor slot table (`GuestSlotTable`), lock-free `RecordList`/`AliasBitmap` recording, and cross-queue/window alias write-hazard tracking (`#![forbid(unsafe_code)]`).
- `crates/gpu`: Vulkan 1.4 backend (sparse bind with bind-timeline chaining, thread-safe descriptor heaps / push UBO / BDA paths, timeline submission on any queue with per-wait stage masks, GPU compute detiler `detile.comp`, staging ring backing, sparse textures and slab-suballocated plain images via `ImageAllocator`, surface-aware `Device::new_presenting` + `VK_KHR_swapchain` with binary WSI semaphores and `VK_EXT_swapchain_maintenance1` present-fence retirement, L2 `VkPipelineCache` persistence, async off-submit-thread `PipelineCompiler`, and Sync2 upload/barrier helpers).
- `crates/isa`: Pure-Rust RDNA2 (gfx1030) instruction decoder and formatter backed by AMD's MIT MR-ISA XML, including `Vintrp`, `Exp`, `Vop3p`, `Dpp8`, `mimg::A16`, and BVH decode/print (`#![forbid(unsafe_code)]`).
- `crates/lift`: RDNA2 to SPIR-V 1.6 compiler with typed SSA IR, checked CFG structurizer (reducible + irreducible `OpSwitch` dispatch, R1-R7 verifier, control-dependence workgroup-uniform barriers), compute Paired64 (2x32 twinned VGPRs), graphics `Mode::Single` VS/PS stage I/O (`VINTRP`, `EXP`, `OpDemoteToHelperInvocation`, quad-uniform derivatives), FP16 ALU/converts, cube sampling, sampled-only `OpImageFetch`, bindless `NonUniformEXT` indexing, tessellation-control LDS, selective FP32 denormals, and deterministic L1 SPIR-V disk cache (`#![forbid(unsafe_code)]`).
- `crates/stream`: Pure-Rust GFX10.3 texture swizzle/detiler (`SW_LINEAR`, `SW_64KB_S`, `SW_64KB_D`, `SW_64KB_R_X`, 13 4/8/16 B formats up to 8192 px, chunked mip-chains & mip-tails) and staging-ring request state machine (`#![forbid(unsafe_code)]`, zero Vulkan deps).
- `crates/bind`: Intentionally empty guest ABI placeholder.
- `tools/vkprobe`: Vulkan device capability, WSI surface/swapchain, transfer/format, and constant-path microbenchmark probe.
- `tools/addrlib-sys`: Offline Mesa AddrLib (MIT) equation emitter and GFX10.3 layout parity sweep (`--emit-equations`, `--sweep-slice4`).
- `tools/slice1-load`, `tools/slice2-load`, `tools/slice4-load`, `tools/slice5-load`: Hardware stress, slab-allocator (`--mode alloc`), detile parity, end-to-end rendered frame (Slices 1-4), live windowed swapchain + resize/minimize + 256-pipeline storm + L1/L2 cache fault (`slice5-load`), planted-fault, and benchmark harnesses with Vulkan Validation Layers and SyncVal.
- `tools/oracle`: Real-silicon AMD RDNA2 iGPU oracle (`VK_AMD_shader_info` ELF/ISA extractor), dual-GPU compute (`diff`) and paired VS+PS graphics (`gfx-diff`) differential verifier, and cross-process L1 determinism checker (`l1 --check`).

## Status

| Slice | Scope | Verification |
|---|---|---|
| Slice 1 | Sparse virtual memory & remap core | VVL + SyncVal PASS on RTX 5070 and AMD RDNA2 iGPU |
| Slice 2 | Descriptor heap, constant paths, I3/I10 tracking | 2,000-frame VVL + SyncVal PASS on both GPUs |
| Slice 3 | `biscuit-isa`, `biscuit-lift`, Paired64, dual-GPU oracle | 21/21 bit-exact on AMD iGPU; RTX 5070 Paired64 bit-exact (except expected FP32 denorm preserve / NaN payloads); 0 VUID, 0 SYNC-HAZARD |
| Slice 4 | `biscuit-stream` GFX10.3 detiler, GPU compute detile, sparse textures, first end-to-end rendered frames (Slices 1-4) | 34,848 layouts / 1.31B addresses 0 mismatches; 14,580 GPU detile dispatches 0 mismatches; 2,000-frame VVL + SyncVal `RT_A == RT_B` PASS on RTX 5070 (+ `--async-queue`) and AMD iGPU; 0 VUID, 0 SYNC-HAZARD, 0 leaks; all 3 planted faults detected |
| Slice 4.5 | Complete Audit Zero hardening (all P0/P1/P2 findings), slab `ImageAllocator`, `RecordList`/`AliasBitmap`/`GuestSlotTable`, Wave64 scalarization & MIMG/LDS, 8192 px / 13 formats, `xtask check` crate-DAG guardrail, Gate 3 RFC amendment (`docs/specs/14-slice4.5-hardening-handoff.md`) | Dual-GPU VVL + SyncVal PASS on RTX 5070 and AMD iGPU: 25/25 `oracle diff` (0 fail, 0 VUID, 0 SYNC-HAZARD), 97,500 layouts / 4.68B AddrLib addresses 0 mismatches, `--mode alloc` 4,200 textures in 1 memory object, 2,000-frame render sync + async PASS, 3/3 planted faults detected |
| Slice 5 | Graphics lifting (`VINTRP`/`EXP`/`Vop3p`/`Dpp8`/`mimg::A16`/BVH decode, VS/PS I/O, FP16, cube, sampled-only fetch, bindless, TCS LDS), `VK_KHR_swapchain` + present-fence retirement, deterministic L1 SPIR-V cache + L2 `VkPipelineCache` + async `PipelineCompiler` (`docs/specs/15-slice5-graphics-swapchain-cache-contract.md`, `docs/specs/16-slice5-handoff.md`) | Dual-GPU VVL + SyncVal PASS on RTX 5070 and AMD iGPU: 2,783/2,783 LLVM 23.1.5 ISA oracle lines (0 mismatches), 9/9 `oracle gfx-diff` bit-exact on AMD iGPU (RTX 5 exact / 4 <=1 LSB), cold lift p99 <=602 us/stage, warm lookup p99 <=0.30 us, 256-pipeline storm 0 ms submit compile, 2,000-frame windowed present + 8 resizes + 2 minimize/restore PASS (0 VUID, 0 SYNC-HAZARD, 0 leaks), warm L1+L2 speedup 19.4x (RTX) / 9.4x (AMD), 32/32 `oracle l1 --check`, all L1/L2 and planted faults detected |

## Roadmap (Future Planning)

Full architectural plan and exit gates live in `docs/architecture/roadmap-and-slice1-4-audit.md` (Section 4). Core crates (`isa`, `mem`, `lift`, `frame`, `stream`, `gpu`) remain strictly title-agnostic and downward-only, enforced by `cargo xtask check`:

| Slice | Target Scope | Primary Gate |
|---|---|---|
| **Slice 6** | **PE32+ Loader & `kernelx` Memory/OS Shim** (`biscuit-loader`, `biscuit-os`): in-process PE32+ mapping, forced base relocations, registry-first `(DLL, symbol/ordinal)` IAT + delay-import + `GetProcAddress` interposition, counting trap stubs, TLS, x64 unwind tables, 64 KiB / 4 MiB VA/PA aliasing, threads/fences/clocks | Synthetic `no_std` + `raw-dylib` PE64 guest #1: 100/100 deterministic boots under forced relocation, zero host DLL shadowing, multi-alias readback + partial-alloc rollback |
| **Slice 7** | **Thread-Direct `d3d12_xs` First Guest Frame** (`biscuit-d3d12`): minimum evidenced COM surface (device, queues, command allocator, thread-direct command list, resources/heaps, root signatures, graphics/compute PSOs, fences, swapchain present), dedicated compute/transfer QFOT, upload/readback in `H` + default in `W` with submission-boundary publish | Synthetic PE64 guest #2: 4 parallel recording threads, reversed submission + list reuse, depth-tested interpolated geometry + compute pass, 2,000 presented frames with offscreen byte-exact pixel parity, 0 VUID, 0 SYNC-HAZARD, <=250 ns/draw warm recording |
| **Slice 8** | **Storage, Codecs & Full Surface Matrix** (`biscuit-storage`, `biscuit-stream`): DirectStorage + `IoRing`, zlib + MIT rANS entropy core (BCPack runtime plug-in interface), AddrLib-derived swizzle tables for 1 B / 2 B elements, 3D and MSAA surfaces, oversized `>65,535` compute dispatch splitting | Synthetic PE64 guest #3: async streaming + decompression + detile + render with 0 frames stream-to-sample latency and full AddrLib parity |
| **Slice 9** | **Ray Tracing R1 & Mesh Shaders** (`biscuit-lift`, `biscuit-gpu`): software BVH4 node-test lowering (`image_bvh_intersect_ray` / `image_bvh64_intersect_ray` from MIT GPURT / RADV `bvh.h` specs), `Stage::Mesh` / `Stage::Amplification` with dynamic output-memory pruning against `VkPhysicalDeviceMeshShaderPropertiesEXT` | Synthetic PE64 guest #4 + dual-GPU RT/mesh parity oracle, 0 VUID, 0 SYNC-HAZARD |
| **Slice 10** | **Optional `VK_KHR_ray_query` Acceleration & Runtime Services** (`biscuit-svc`, `biscuit-run`): whole-traversal recognition behind verified speedup, `XGameRuntime` / `GameInput` / audio null-sink clock, and thin CLI runner | End-to-end synthetic guest suite + verified speedup gate on RT workloads |

## Quick start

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
```

## License

Dual-licensed under MIT OR Apache-2.0. See `THIRD_PARTY.md` and `THIRD_PARTY_NOTICES` for third-party notices.
