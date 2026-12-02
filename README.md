# iron-biscuit

Clean-room RDNA2 (gfx1030) to Vulkan 1.4 memory, descriptor binding, and shader translation runtime in Rust. Built strictly from public AMD ISA, Vulkan, SPIR-V, and Windows specifications.

## Workspace

- `crates/mem`: Virtual memory manager, sparse page remapping, and coherency tracking. Not `forbid(unsafe_code)`: `win.rs` calls the Win32 placeholder APIs (`VirtualAlloc2`, `MapViewOfFile3`) through FFI; the bookkeeping modules (`page`, `policy`, `pool`, `remap`, `ring`, `timeline`) use no `unsafe`.
- `crates/frame`: Constant-bank rebasing, epoch-gated descriptor slot table (`GuestSlotTable`), lock-free `RecordList`/`AliasBitmap` recording, and cross-queue/window alias write-hazard tracking (`#![forbid(unsafe_code)]`).
- `crates/gpu`: Vulkan 1.4 backend (sparse bind with bind-timeline chaining, thread-safe descriptor heaps / push UBO / BDA paths, timeline submission on any queue with per-wait stage masks, GPU compute detiler `detile.comp`, staging ring backing, sparse textures and slab-suballocated plain images via `ImageAllocator`, image/queue capability probes, and Sync2 upload/barrier helpers).
- `crates/isa`: Pure-Rust RDNA2 (gfx1030) instruction decoder and formatter backed by AMD's MIT MR-ISA XML (`#![forbid(unsafe_code)]`).
- `crates/lift`: RDNA2 to SPIR-V 1.6 compiler with typed SSA IR, checked CFG structurizer (reducible + irreducible `OpSwitch` dispatch, R1-R7 verifier, control-dependence workgroup-uniform barriers), compute Paired64 (2x32 twinned VGPRs), Wave64 graphics scalarization, MIMG/LDS lowering, and selective FP32 denormals (`#![forbid(unsafe_code)]`).
- `crates/stream`: Pure-Rust GFX10.3 texture swizzle/detiler (`SW_LINEAR`, `SW_64KB_S`, `SW_64KB_D`, `SW_64KB_R_X`, 13 4/8/16 B formats up to 8192 px, chunked mip-chains & mip-tails) and staging-ring request state machine (`#![forbid(unsafe_code)]`, zero Vulkan deps).
- `crates/bind`: Intentionally empty guest ABI placeholder.
- `tools/vkprobe`: Vulkan device capability, transfer/format, and constant-path microbenchmark probe.
- `tools/addrlib-sys`: Offline Mesa AddrLib (MIT) equation emitter and GFX10.3 layout parity sweep (`--emit-equations`, `--sweep-slice4`).
- `tools/slice1-load`, `tools/slice2-load`, `tools/slice4-load`: Hardware stress, slab-allocator (`--mode alloc`), detile parity, end-to-end rendered frame (Slices 1-4), planted-fault, and benchmark harnesses with Vulkan Validation Layers and SyncVal.
- `tools/oracle`: Real-silicon AMD RDNA2 iGPU oracle (`VK_AMD_shader_info` ELF/ISA extractor) and dual-GPU differential verifier.

## Status

| Slice | Scope | Verification |
|---|---|---|
| Slice 1 | Sparse virtual memory & remap core | VVL + SyncVal PASS on RTX 5070 and AMD RDNA2 iGPU |
| Slice 2 | Descriptor heap, constant paths, I3/I10 tracking | 2,000-frame VVL + SyncVal PASS on both GPUs |
| Slice 3 | `biscuit-isa`, `biscuit-lift`, Paired64, dual-GPU oracle | 21/21 bit-exact on AMD iGPU; RTX 5070 Paired64 bit-exact (except expected FP32 denorm preserve / NaN payloads); 0 VUID, 0 SYNC-HAZARD |
| Slice 4 | `biscuit-stream` GFX10.3 detiler, GPU compute detile, sparse textures, first end-to-end rendered frames (Slices 1-4) | 34,848 layouts / 1.31B addresses 0 mismatches; 14,580 GPU detile dispatches 0 mismatches; 2,000-frame VVL + SyncVal `RT_A == RT_B` PASS on RTX 5070 (+ `--async-queue`) and AMD iGPU; 0 VUID, 0 SYNC-HAZARD, 0 leaks; all 3 planted faults detected |
| Slice 4.5 | Complete Audit Zero hardening (all P0/P1/P2 findings), slab `ImageAllocator`, `RecordList`/`AliasBitmap`/`GuestSlotTable`, Wave64 scalarization & MIMG/LDS, 8192 px / 13 formats, `xtask check` crate-DAG guardrail, Gate 3 RFC amendment (`docs/specs/14-slice4.5-hardening-handoff.md`) | Dual-GPU VVL + SyncVal PASS on RTX 5070 and AMD iGPU: 25/25 `oracle diff` (0 fail, 0 VUID, 0 SYNC-HAZARD), 97,500 layouts / 4.68B AddrLib addresses 0 mismatches, `--mode alloc` 4,200 textures in 1 memory object, 2,000-frame render sync + async PASS, 3/3 planted faults detected |

## Quick start

Requires Rust 1.85+ and the Vulkan SDK (`glslc`, `spirv-val`, `glslangValidator`).

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo xtask check   # file caps, binary/quarantine guard, shader rebuild diff, crate dependency DAG
cargo run --release -p biscuit-oracle -- diff --wave both --validate
cargo run --release -p biscuit-slice4-load -- --device rtx --mode alloc --validate
cargo run --release -p biscuit-slice4-load -- --device rtx --mode parity --validate
cargo run --release -p biscuit-slice4-load -- --device rtx --mode render --frames 2000 --validate
```

## License

Dual-licensed under MIT OR Apache-2.0. See `THIRD_PARTY.md` and `THIRD_PARTY_NOTICES` for third-party notices.
