# Spec 08 – Slice 2 binding contract (Stages 2A–2B)

Provenance: **[M]** = `vkprobe report --device N` (rerunnable; RTX 5070 driver 621.47, AMD RDNA2 iGPU 25.10.30.02, Windows 11,
Vulkan 1.4 instance), `vkprobe cbv-bench` (section 4) and `slice1-load` (`binding:` line); **[A]** = Khronos registry/spec and the
SDK 1.4.363 `vulkan_core.h` / `validusage.json`. The constant-path order is locked (section 4).

## 1. Measured caps [M]

| Field | RTX 5070 | AMD RDNA2 iGPU |
|---|---|---|
| API (device) | 1.4.357 | 1.4.315 |
| `VK_EXT_descriptor_heap` / `descriptorHeap` | yes / true (capture-replay true) | **no** / n.a. |
| buffer / image / sampler descriptor size | 16 / 32 / 32 B | n.a. |
| buffer / image / sampler descriptor alignment | 8 / 32 / 32 B | n.a. |
| resource / sampler heap base alignment | 64 / 32 B | n.a. |
| `maxResourceHeapSize` / `maxSamplerHeapSize` | 32 MiB / 128 KiB | n.a. |
| `minResourceHeapReservedRange` | 0x17A00 (96,768 B) | n.a. |
| `minSamplerHeapReservedRange` / `...WithEmbedded` | 0x200 / 0x10000 (64 KiB) | n.a. |
| `maxDescriptorHeapEmbeddedSamplers` | 2,032 | n.a. |
| `maxPushDataSize` | 256 B (32 addresses) | n.a. |
| `VK_KHR_push_descriptor` / `maxPushDescriptors` | yes / 32 | yes / 32 |
| `VK_KHR_unified_image_layouts` / `unifiedImageLayouts` | yes / true | **no** / n.a. |
| `minUniformBufferOffsetAlignment` | **64** | **16** |
| `minStorageBufferOffsetAlignment` | 16 | 4 |
| `maxUniformBufferRange` | 65,536 | 4,294,967,295 |
| `maxPushConstantsSize` | 256 | 256 |
| `bufferDeviceAddress` (required by `qualify`) | true | true |
| `timestampPeriod` / `timestampComputeAndGraphics` / valid bits (family 0) | 1 ns / true / 64 | 10 ns / true / 64 |
| Locked `ConstantPath` (section 4) | `HeapPushAddress` | `PushUbo` (no rebase: 16 B base is a legal UBO offset) |

No `maxResourceHeapCount`/`maxSamplerHeapCount` exists in the spec; capacity = `max*HeapSize` − reserved range.
RTX 5070: usable resource heap 33,457,664 B = 1,045,552 image descriptors; sampler heap 65,536 B above the embedded reserve
(2,048 samplers of 32 B; embedded 2,032 × 32 = 65,024 B fits the 64 KiB reserve). Device creation with the heap, push-descriptor
and unified-layout features: 0 validation errors on both GPUs (section 7).

## 2. Module layout (locked)

| Crate | Holds | Rule |
|---|---|---|
| `biscuit-bind` | nothing | stays an empty stub; nothing depends on it |
| `biscuit-frame` | pure-Rust binding state machine: constant-bank bindings, heap-slot table, epoch-gated recycling, `required_epoch` merge | `#![forbid(unsafe_code)]`, no Vulkan types |
| `biscuit-gpu` | `ext.rs` (raw structs for extensions newer than `ash` 0.38), `caps.rs` (`BindingCaps`, `ConstantPath`, `HeapCaps`), Vulkan backends: heap (`vkCmdBindResourceHeapEXT`, `vkCmdPushDataEXT`, `vkWriteResourceDescriptorsEXT`) and fallback (push descriptors + descriptor indexing) | selects once at device creation; no per-draw capability branching beyond one `match` on the path |

`frame` returns plain values (rebased bases, slot offsets, merged waits, barrier flags) that the encoder passes to `gpu`;
`gpu` uses `frame`'s `rebase` and `SpaceLayout`; `frame` never calls `gpu` (no trait needed: it issues no commands).

## 3. Constant-buffer paths (guest base is 16-byte aligned; the guest may bind any 16 B-aligned VA)

| Path | Mechanism | Base expressible | Notes |
|---|---|---|---|
| P1 `HeapPushAddress` | descriptor heap, UBO mapped to `PUSH_ADDRESS`; one `vkCmdPushDataEXT` of 12 B per base: address `floor(va, min_ubo_align)` + block index `(va mod min_ubo_align)/16`, shader reads `u.v[idx]` | after rebase ([A] VUID-vkCmdDraw-None-11441: UBO push address aligned to `minUniformBufferOffsetAlignment`; 11442: SSBO to `minStorageBufferOffsetAlignment`) | no robustness on push addresses ([A]); no `OpArrayLength` (11378) |
| P2 `PushUbo` | push-descriptor UBO at `floor(va, min_ubo_align)`, remainder index via push constant | after rebase; none needed when `min_ubo_align` ≤ 16 | `bind` checks 0 < range ≤ `maxUniformBufferRange`, offset + range ≤ buffer (00332, 00340–00342) |
| P3 (measured, dropped) | push-descriptor SSBO at `floor(va, min_ssbo_align)` | 16 B on RTX 5070; 4 B on iGPU | never wins (section 4); removed from `ConstantPath` |
| P4 `Bda` | 64-bit address in push constants, `PhysicalStorageBuffer` load, `buffer_reference_align = 16` | any 16 B VA | always available; 8 B per base |
Push layout (`constants.rs`): bytes 0..16 image/sampler indices (`IMAGE_PUSH_OFFSET/BYTES`), banks from 16 (`CONSTANT_PUSH_OFFSET`).

## 4. Stage 2B benchmark and locked order [M]
Harness: `vkprobe cbv-bench [--device N] [--draws 10000] [--iters 20] [--invalid]`, `VK_LOADER_LAYERS_DISABLE=~implicit~`. Per
iteration 10,000 one-point draws (dynamic rendering, `R32G32B32A32_UINT` 128×79 target); draw *i* rebinds its constant base at
`16 i` (bases cycle +0/+16/+32/+48 mod 64) and its fragment writes the 16 B block it read to pixel *i*; every iteration is read
back and compared. GPU = timestamps around the render pass; CPU = the bind + draw recording loop. Each run: median of 20 after 3
warm-up; table: median of 4 (RTX) / 5 (iGPU) runs, spread GPU ±2%, CPU ±3% (one first-run P2/64 outlier, 84 ns, dropped).
Shaders: `glslc` + `spirv-val` (vulkan1.3) at run time. Heap paths also bind a resource heap.

| Path | RTX GPU ms | RTX GPU ns/draw | RTX CPU ns/draw | iGPU GPU ms | iGPU GPU ns/draw | iGPU CPU ns/draw | Wrong draws |
|---|---|---|---|---|---|---|---|
| P1 heap `PUSH_ADDRESS` UBO, 64 B rebase + index | 0.1004 | 10.0 | 25.4 | n.a. | n.a. | n.a. | 0 |
| P1s heap `PUSH_ADDRESS` SSBO, exact base | 0.1004 | 10.0 | 24.9 | n.a. | n.a. | n.a. | 0 |
| P2 push-descriptor UBO (RTX: 64 B rebase + push constant; iGPU: exact) | 0.1117 | 11.2 | 32.9 | 0.183 | 18.3 | 38.0 | 0 |
| P2/64 push-descriptor UBO, forced 64 B rebase | = P2 | = P2 | = P2 | 0.183 | 18.3 | 45.3 | 0 |
| P3 push-descriptor SSBO, exact base | 0.1127 | 11.3 | 22.9 | 0.183 | 18.3 | 35.9 | 0 |
| P4 BDA push constant | 0.1000 | 10.0 | 21.5 | 0.183 | 18.3 | 25.8 | 0 |

Wrong draws: 0 per path in every base class (+0/+16/+32/+48), both GPUs: 230,000 draws per layers-off run, 130,000 under VVL.
VVL 1.4.363 + SyncVal (`VK_LAYER_VALIDATE_SYNC=1`), 10 iterations, every path incl. P1x: **0 VUID, 0 `SYNC-HAZARD`** on both GPUs.

Findings:
- RTX 5070: P1, P1s and P4 tie on GPU (10.0 ns/draw, the draw floor); push descriptors add 1.2 ns/draw (+12%). The 64 B rebase
  costs P1 nothing (index rides in the same 12 B push) but costs P2 a second command (32.9 vs 22.9 ns CPU for P3).
- iGPU: every path sits at the 18.3 ns/draw draw floor; CPU cost decides: BDA 26 < SSBO 36 < UBO 38 < rebased UBO 45 ns.
- P1x (`--invalid`, UBO push address at +16/+32/+48, violates 11441): correct readback on RTX 5070 and **not reported** by core VVL
  or GPU-AV (1.4.363). Undefined behaviour: the runtime always rebases.
- Pre-registered rule (GPU within 3% of best, CPU ≤ 0.2 µs/draw over best, ties P1 > P2 > P4 > P3): the CPU margin hides the
  4–20 ns/draw differences, so the tie order decides, amended once: a *rebased* P2 ranks below P4.

**Locked order** (`BindingCaps::select`, `crates/gpu/src/caps.rs`):
1. `HeapPushAddress` when `VK_EXT_descriptor_heap` + `descriptorHeap` + API 1.4 and `maxPushDataSize ≥ 32` (image region + one 16 B bank).
   RTX 5070: ties BDA on GPU at 4 ns CPU more and keeps UBO (constant-cache) semantics plus the heap the image path needs.
2. else `PushUbo` when `VK_KHR_push_descriptor` and `minUniformBufferOffsetAlignment ≤ 16` (no rebase). iGPU: GPU within 1% of
   best, UBO semantics win the tie (spec order P2 > P4) at 12 ns CPU more than BDA.
3. else `Bda` (always available). Amendment: a rebased push UBO fails the 3% GPU rule against BDA on RTX (+12%) and costs
   1.8× BDA's CPU on the iGPU (P2/64), so it is never selected; P3 never wins.

## 5. Image and sampler descriptor contract

- **Slots:** one resource-slot space (images, 32 B) and one sampler-slot space. A slot is an index; the heap offset is
  `reserved + slot × size`, never below `min_resource_reserved`/`min_sampler_reserved_embedded`, never above `max*Heap`.
  Slot count is the capacity in section 1 on RTX 5070.
- **Embedded samplers:** up to `max_embedded_samplers` (2,032) static samplers are baked into pipeline mappings, deduplicated
  by sampler state. Beyond the cap, or when a guest state is not static, samplers use the dynamic sampler heap above the
  embedded reserve. Heap bases are aligned to `resource_heap_align`/`sampler_heap_align`.
- **Lifetime:** `Free → Written(epoch) → Live(submit point) → Retiring(point) → Free`. A slot is rewritten only from `Free`.
  `Retiring` ends when `Timeline::completed()` ≥ the last submission that could read it (the `users` merge, as in `PagePool::release`);
  nothing waits (I9): a full space returns `Exhausted(Vec<RetireAt>)`, the nondominated conditions (queues are incomparable; `[NOW]`
  dominates). `DescSlot` carries a generation bumped on free: a stale handle is refused by `is_writable`/`used_at`/`retire`/`offset`.
  A descriptor write is a CPU write into the heap memory published before the submit that uses it; slots in flight are never written.
- **Layouts:** `BindingCaps::unified_layouts` → every image stays in `GENERAL` and barriers carry only execution/memory
  dependencies. Without it (iGPU) the frame state tracks a layout per image subresource and emits the usual layout transitions.
  The state machine has one `layout_for(use)` that returns `GENERAL` when unified.
- **Fallback without `VK_EXT_descriptor_heap` (iGPU, any device on API < 1.4), as built in 2C:** `PushImages`, push descriptors
  (≤ `maxPushDescriptors` = 32 per set), one `VkSampler` per interned state, no heap slots; constants use P2/P4. Descriptor indexing
  (`UPDATE_AFTER_BIND | PARTIALLY_BOUND`, iGPU limits 2^32−1 per vulkaninfo) stays the plan if a draw needs > 32 bindings.
  `VK_EXT_descriptor_buffer` is not used (deprecated by the heap; RFC rank 4).

## 6. Carry-over invariants enforced in Slice 2

- **I3** (`required_epoch` merge): the encoder, per draw or dispatch, merges `Remap::required_epoch(page)` for **every** page
  the command can touch: pages behind each constant-buffer base (base page through base+size), each bound buffer/image range,
  vertex/index/indirect ranges. The merged value is the submission's wait set; there is one merge per submission, built from a
  deduplicated page set. A page range the command cannot bound (raw pointer reached through a constant) is rejected at
  `bind` time unless the guest declared it. Check: `slice2-load --plant-stale` (gated binds, separate bind queue, wait skipped): stale readback.
- **I10** (cross-alias writes): writes are tracked per **physical backing slot** (`PageRecord::slot`), not per guest page. Within a
  submission, two writes to the same slot through different alias pages without an intervening guest barrier (`Batch::barrier`) are rejected
  (`AliasWriteHazard`), the draw/dispatch is skipped and counted; a read after a write through another alias inserts the barrier. The
  slot's `last_writer` is updated at slot granularity and fed to `seal`/`publish` as today. 2C also barriers a cross-alias write
  after read, and rejects a write plus any other access to one slot through two aliases inside one command. Across submissions,
  per (slot, queue), `SlotWriters` keeps the write no barrier synchronised (kept past completion: a polled timeline proves execution,
  not availability/visibility) and the reads until they complete (WAR needs execution order only); `Batch::new(queue, &mut writers)`
  seeds its queue's, so cross-alias RAW/WAR asks for the barrier and WAW is rejected. Another queue's entry becomes a GPU wait on its
  point merged into `Batch::wait`; after a barrier, `finish` drops only this queue's entries and those at or below a waited point.
  `Submitter::new(dev, queue)` refuses to signal any other timeline (work never signals the bind timeline).
- **I9:** no state-machine call may wait on a fence or semaphore.
## 7. Stage 2A–2B results [M]

- 2A: `cargo test` 9 passed, clippy `-D warnings` clean; `slice1-load --frames 10`, VVL + SyncVal (implicit layers off), both GPUs: PASS,
  0 VUID, 0 `SYNC-HAZARD` (RTX: heap + push descriptor + unified layouts; iGPU: push descriptor); `--plant-hazard`: detector live (10).
- `ash` 0.38 (Vulkan 1.3.281) lacks the heap/unified-layout types and `API_VERSION_1_4`: `ext.rs` holds the structs (layouts const-asserted),
  `DescriptorHeapFns` loads the heap commands with `vkGetDeviceProcAddr`. 2B: `slice1-load` picks `HeapPushAddress` / `PushUbo`, 0 messages.
- 2C: `frame::{cbv,slots,track}` + `gpu::{constants,heap,submit}`; window usage gains `UNIFORM_BUFFER` (VUID-vkCmdDraw-None-11438), 0 messages.
## 8. Gate criteria for Stage 2D

1. Done in 2B: section 4 table filled and the order locked in `caps.rs` on both GPUs.
2. `frame` binding state machine: `forbid(unsafe_code)`, no Vulkan types, `biscuit-bind` still empty, `cargo test` and `clippy -D warnings` clean.
3. A load generator (`tools/`) with random constant bases (16 B grid), image/sampler slots and aliased pages: readback of every
   draw's constants and sampled texels **0 wrong** on RTX 5070 (heap path) and iGPU (fallback path), 2,000 frames.
4. VVL + SyncVal: 0 VUID, 0 `SYNC-HAZARD` on both GPUs; `--plant-stale` (skip I3 constant-page wait) and a planted slot overwrite
   while in flight both detected (stale readback / VVL message); a planted cross-alias write pair is rejected by I10.
5. Slot recycling: no leak at shutdown, no rewrite of an in-flight slot over the run, `Exhausted` returns its conditions and never waits.
6. CPU cost recorded: p50/p99 of the binding encode path per 1,000 draws on both GPUs; reported, not gated, unless > 0.5 ms/frame.
