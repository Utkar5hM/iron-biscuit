# Spec 09: Slice 2 handoff and Slice 3 entry state

Provenance: **[M]** = measured by our rerunnable harnesses (`tools/vkprobe`, `tools/slice2-load`, `tools/slice1-load`); **[A]** = public spec.
Contract details live in spec 08 (binding contract, Stage 2A–2C) and spec 06 (mem invariants); this note records results and carry-overs.

## 1. Slice 2 summary and module layout
- `biscuit-bind`: strictly empty leaf crate, zero diff; nothing depends on it.
- `biscuit-frame` (`#![forbid(unsafe_code)]`, zero Vulkan types): `cbv.rs` (constant-bank bindings, rebase), `slots.rs`
  (heap-slot table, epoch-gated recycling, generation-tagged `DescSlot`), `track.rs` (I3 `required_epoch` merge, I10 slot-level write tracking).
- `biscuit-gpu`: `ext.rs` (raw structs newer than `ash` 0.38), `caps.rs` (`BindingCaps::select`), `device.rs`, `constants.rs`
  (push layout), `heap.rs` (descriptor heap backend), `submit.rs` (`Submitter`, per-queue timeline).
- Tools: `vkprobe` (`cbv-bench` + extended `report`), `slice2-load` (randomised constants/images/aliases with readback).

## 2. Locked constant path and Stage 2B data [M]
Selection order (`BindingCaps::select`):
1. `HeapPushAddress`: `VK_EXT_descriptor_heap` + `maxPushDataSize >= 32`; 64 B rebase + 4 B block index in a 12 B push, 16 B stride.
2. `PushUbo`: `VK_KHR_push_descriptor` when `minUniformBufferOffsetAlignment <= 16`; no rebase.
3. `Bda`: 8 B push-constant address fallback, always available.

Push-data layout contract for the Slice 3 shader translator: bytes `0..16` image/sampler indices (`IMAGE_PUSH_OFFSET`/`IMAGE_PUSH_BYTES`);
constant banks start at byte `16` (`CONSTANT_PUSH_OFFSET`), 16 B stride on the heap path, 8 B stride on BDA.

Stage 2B (ns/draw, GPU / CPU, 10k draws): RTX 5070 P1 10.0 / 25.4, P4 BDA 10.0 / 21.5, P2 rebased 11.2 / 32.9;
AMD iGPU P2 18.3 / 38.0, P4 18.3 / 25.8. 0 wrong across 10k draws on every path.

## 3. Stage 2D gate results [M]
| Check | Result |
|---|---|
| `cargo test --workspace` / clippy `-D warnings` | 23 passed (14 `biscuit-frame`, 9 `biscuit-mem`), 0 failed / 0 warnings |
| RTX 5070, VVL + SyncVal, 2,000 frames, `HeapPushAddress` + `Bda` | PASS, 0 VUID, 0 `SYNC-HAZARD`, 0 wrong reads (40M constant draws, 576k image draws; 32 B heap + embedded samplers + `VK_KHR_unified_image_layouts`; epoch-gated slot recycling) |
| AMD RDNA2 iGPU, VVL + SyncVal, 2,000 frames, `PushUbo` + `Bda`, `PushImages` fallback | PASS, 0 VUID, 0 `SYNC-HAZARD`, 0 wrong reads |
| `--plant-hazard` | 11 `SYNC-HAZARD` on each GPU (80 wrong I10 reads RTX, 40 iGPU) |
| RTX `--plant-stale` | 297,673 stale reads (0 with the I3 wait) |
| RTX `--plant-slot-rewrite` | 720/720 in-flight slots refused (17,280 wrong draws when forced) |
| Bind-encode CPU per 1,000 draws (layers off) | RTX `HeapPushAddress` p50 72.8 µs / p99 123.8 µs, `Bda` 71.4 / 122.1; iGPU `PushUbo` 85.2 / 127.8, `Bda` 73.6 / 113.8 |
| Slice 1 regression (`slice1-load --frames 10`, VVL + SyncVal) | PASS, 0 VUID, 0 `SYNC-HAZARD` on both GPUs |

Three-Layer Review Stack: Layer 1 cold Opus 6/6 fixed; Layer 2 Neon milestone audit 4/4 fixed; Layer 3 Codex audit 8/8 fixed
(foreign-queue signal guard, cross-submission WAR, Vulkan memory-model visibility on writes, multi-queue cross-alias waits and scoped
barrier clearing, non-overlapping `&mut SlotWriters` batches, generation-tagged `DescSlot`, `Arc<DeviceOwner>` drop-order soundness,
nondominated `Exhausted` conditions).

## 4. Slice 3 entry state and carry-over invariants
Entry state (one-file stubs, no Slice 3 logic yet):
- `biscuit-isa`, `biscuit-lift`, `biscuit-stream`: single `src/lib.rs` stubs (under 500 B each).
- `tools/oracle`: `src/main.rs` (~5 KB) external ISA oracle driver. `tools/addrlib-sys`: FFI shim (`shim/`, `build.rs`, `lib.rs`, `main.rs`).

Carry-over invariants:
- Push-data layout: `0..16` image/sampler indices, `16+` constant banks (section 2).
- `ConstantPath` shader expectations: P1 reads rebased `u.v[block]` (block index from the push); P2 reads a direct UBO; P4 uses a
  `PhysicalStorageBuffer` load with `buffer_reference_align = 16`.
- **I3**: merge `required_epoch` for every page a draw/dispatch can touch, including pages behind constant bases. **I10**: writes tracked
  per physical slot; cross-alias write pairs without a barrier are rejected. **I9**: nothing in the submit path waits.
- `biscuit-bind` stays empty.
- AMD separate-queue caveat: see spec 06 section 6 (unchanged; bind-timeline work on a separate queue must be waited via the merged point).
