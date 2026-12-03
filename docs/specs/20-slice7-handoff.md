# Spec 20: Slice 7 (thread-direct `d3d12_xs`, multi-queue QFOT, first guest 3D frame) sign-off handoff

Records what Slice 7 delivered against the Spec 19 contract (baseline `7d5980d`, head `b9a1de7`) and what the reviews
changed. Where specs 10-19 and this note disagree, this note wins. Gate 7 numbers are in §6.
Provenance: **[A]** Vulkan 1.4 specification, Microsoft Direct3D 12 documentation and `DirectX-Specs` (PC contract), MIT
`DirectX-Headers` vtable order and IIDs, MIT `Xbox-GDK-Samples @ b1e77b6` (source-level call names only), AMD RDNA2 ISA
guide; **[M]** our harnesses (`slice7-load`, `guest2`, `oracle gfx-diff`). No proprietary SDK, header, binary or retail
title is an input; `crates/bind` is strictly empty (zero diff).
Gate: RFC §14 row 7. Status: technical checks PASS on RTX 5070 and AMD RDNA2 iGPU; awaiting owner sign-off before Slice 8.

## 1. Baseline and scope
Commits `7d5980d..b9a1de7` (41): Stage 7A Spec 19 (`e828301`..`42c9009`); Stage 7B workers A (frontend, F1-F3, G1-G3, X6),
B (F4-F5, G4-G5) and C (DAG, diagnostics, notices) (`85263a1`..`23c9250`); Stage 7C `guest2` and `tools/slice7-load`
(`d65280f`); Stage 7D gate repairs and review fixes (`eacc509`..`b9a1de7`).
Scope: one new crate, `biscuit-d3d12`, plus targeted additions to `biscuit-frame`, `biscuit-gpu` and `biscuit-os`;
a second source-built guest and its gate harness.

## 2. Architecture and DAG
- **`biscuit-d3d12`** (level 3): COM device, three guest queues (DIRECT, COMPUTE, COPY), command allocators, thread-direct
  command lists, heaps and placed/committed resources, descriptor heaps, root signatures, graphics and compute PSOs,
  fences, swapchain present. Unimplemented slots reach the counting trap (`diagnostics.rs`), never a pretended success.
- **DAG**: `dag.rs` gains row 11, `biscuit-d3d12 -> mem, frame, gpu, lift, os`; `xtask check` reports 0 DAG errors.
- **`biscuit-frame`**: F1 preallocated `RecordList`; F2 lock-free `GuestSlotTable` with the I9 claim/rename handshake;
  F4 per-queue waiter masks in `SlotWriters` (3+ queues); F5 queue-family map with transaction-safe merge.
- **`biscuit-gpu`**: G1 deferred compiles on `PipelineCompiler` with creation feedback; G2 descriptor backends
  (`VK_EXT_descriptor_heap` fast path, push-descriptor fallback planned per backend); G3 `HostBuffer` imports;
  G4 `qfot.rs` release/acquire pairs; G5 guest queues and segmented submit.
- **`biscuit-os`**: X6 `Xmem::map_device`, X7 `map_host` (`H` placement, CPU-only, no binds), X8 shared page-pool
  admission for every `W` allocation.

## 3. Hot path and synchronization (as built)
- Recording threads write into preallocated lists and resolve atomic descriptor slots: 0 Rust allocations in every armed
  recording and descriptor region, 0 record locks (§6).
- One submission owner (`Owner`, behind `Runtime::owner`) merges list uses, pairs source-family releases with
  destination-family acquires through timeline waits, and retires work by polling timelines: 0 CPU waits and 0 compiles
  in the submission path.
- `ExecuteCommandLists` claims each list's busy flag for the whole submission, so a racing `Reset`, `Close` or record
  call is refused and counted instead of aliasing the recording.
- `W` (DEFAULT heaps) lives in the sparse window; `H` (UPLOAD, READBACK) is imported `HOST_COHERENT` host memory,
  never shader-writable through a table or root view. Every guest-view publish is a staged copy on every device.
- Teardown order: pool detach, placement release and queue shutdown are serialized (`5098047`); released `H` records
  outlive lock-free readers until the runtime drops (`b9a1de7`).

## 4. Key discoveries
- **Coherency [M]**: guest views are CPU sections separate from the window's GPU pages, so `Coherency::Direct` was
  withdrawn (Spec 19 §9 D4); `--coherency staged` is the only accepted value.
- **SyncVal limits [A]**: SyncVal does not see aliased-memory hazards, so the alias plant uses a driver-call barrier
  counter plus readback parity (Spec 19 §9).
- **QFOT detection [M]**: only the unmatched-acquire VUID (`VUID-vkQueueSubmit2-commandBuffer-03879`) counts as the
  validator detecting a dropped release; both drivers report it.
- **Upload memory [M]**: device-local coherent upload memory is preferred, with a coherent fallback (`6a69b41`, `39d95d2`).
- **Teardown race [M]**: one `slice5-load` run on RTX 5070 hung at teardown on `a953585`; `5098047` serialized pool and
  placement teardown, and every later run passed on the first attempt.

## 5. Review resolutions
- **Stage 7D review rounds** (`eacc509`..`5098047`): frontend ABI hardening; transactional submission and list reuse
  checks; fence visibility and QFOT roll-forward on failed submits; same-family ordering after window acquires;
  resumed-rendering dependencies; preallocated segments; owner rollback and window page reclamation; failed-reset
  preservation and atomic fence polling; X8 pool admission; heap address reservations across guest unmaps.
- **Final Layer 3 cold review** (Gemini, run in place of Codex while Codex was rate-limited; 11 findings, fixed in
  `b9a1de7`, 10 fixed and 1 resolved by contract):
  - Fixed: `H` record use-after-free against lock-free `Runtime::host`; execute vs `Reset` aliasing; tables from an
    unbound or non-shader-visible heap; root UAV writes to `H`; cross-stage descriptor kind mismatch; UAV/RTV/DSV
    creation without the `ALLOW_*` flag; negative or overflowing scissors; blocking `SetEventOnCompletion` spinning on
    device loss; present after the owner broke during acquire; D24S8 pipelines with no stencil attachment (format 45
    left the Slice 7 subset, see §7).
  - By contract: a PSO released while bound to a recording list. D3D12 command lists hold no references, so the guest
    keeps bound PSOs alive (PC rule); the `VkPipeline` itself belongs to the compiler cache.
- Every resolved finding was re-verified by the full Gate 7 matrix (§6).

## 6. Gate 7 dual-GPU results (Spec 19 §8; release, VVL + SyncVal, implicit layers off, sequential, head `b9a1de7`)
| Check | Result |
|---|---|
| Workspace tests (`BISCUIT_REQUIRE_SPIRV_VAL=1`) / clippy `-D warnings` / `xtask check` / `bind` diff | PASS (283 tests, 0 warnings, 0 DAG errors, 0 bind diff) |
| Matrix | 40/40 cases PASS on the first attempt, 0 retries |

| Check | RTX 5070 | AMD RDNA2 iGPU |
|---|---|---|
| `slice7-load --validate --frames 2000` (present + offscreen twin) | PASS `heap` and `push`: 2,000/2,000 presented, 0 differ, 0 lists refused, 0 traps, 0 leaks | PASS `push` (no descriptor heap extension): same counts |
| Structure | 0 allocations in 21,915 armed regions; 0 record locks; 0 submit waits; runtime readbacks 0 | same |
| Warm PSO run (`--two-pass`) | creation feedback warm hit 2 / miss 0; 0 warm L1 lifts; 0 L2 save errors | same |
| Six plants (`drop-publish`, `skip-alias-barrier`, `qfot-drop-release`, `third-queue`, `desc-inplace`, `com-slot`) | all `PLANT DETECTED` | all `PLANT DETECTED` |
| Regressions: `slice1-load`, `slice2-load`, `slice4-load --mode render`, `slice5-load`, `slice6-load --validate` | PASS, VUID=0 SYNC-HAZARD=0 | PASS, VUID=0 SYNC-HAZARD=0 |
| `oracle gfx-diff --validate` | PASS (9/9) | PASS (9/9) |

Reported only (no threshold; Spec 19 §8):
| Metric | RTX 5070 | AMD iGPU |
|---|---|---|
| Record ns/draw p50 / p99, layers off | 1,967 / 20,433 | 1,467 / 88,800 |
| Submit us p50 / p99, layers off | 18.0 / 102.6 | 15.4 / 83.9 |
| Guest DIRECT GPU time per submit p50 / p99 (us) | 42.2 / 113.6 | 59.9 / 246.8 |
| Pipeline create to first frame | 6.2 ms | 5.8 ms |

The roadmap's aspirational `<=250 ns/draw` warm recording figure is not met; Spec 19 §8 made recording latency
report-only, and record cost is the first optimization target for Slice 8.

Sign-off: Gate 7 technical checks PASS on RTX 5070 and AMD RDNA2 iGPU; awaiting owner sign-off before Slice 8.

## 7. Open items and deferred
- **Open**: the event form of `SetEventOnCompletion` treats a failed timeline read as "not reached", so after device
  loss its event never fires. Needs an owner decision on device-removed fence semantics (complete to `u64::MAX` or fail).
- **Open**: warm two-pass runs report `record_pso_waits 5` while the L2-backed compile finishes; creation feedback
  still reports 0 misses.
- **Narrowed**: `D24_UNORM_S8_UINT` is outside the Slice 7 format subset until a stencil attachment path exists.
- **Deferred (Spec 19 §8)**: console profile data for the E1 names and container parts; multi-plane and HDR present,
  frame events; tiled, 3D and MSAA surfaces and `biscuit-stream` in the frontend (Slice 8); mesh, indirect and bindless
  (Slice 9); optional `VK_KHR_ray_query` (Slice 10).
