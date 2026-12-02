# Spec 18: Slice 6 (PE32+ loader, memory / OS layer, services) sign-off handoff

Records what Slice 6 delivered against the Spec 17 contract (baseline `e927fda`, head `09ede4e`) and the discoveries that
amended it. Where specs 10-17 and this note disagree, this note wins. Gate 6 numbers live in Spec 17 §8 and are copied in §6.
Provenance: **[A]** public PE/COFF, Windows API and Vulkan 1.4 specifications, AMD RDNA2 ISA guide; **[B]** independent open
source with synthetic inputs; **[M]** our harnesses (`slice6-load`, `biscuit-inspect`, `oracle gfx-diff`, `vkprobe`). No
proprietary SDK, header, binary or retail title is an input; `crates/bind` is strictly empty (zero diff).
Gate: RFC §14 row 6. Status: technical checks PASS on RTX 5070 and AMD RDNA2 iGPU; awaiting owner sign-off before Slice 7.

## 1. Baseline and scope
Commits `e927fda..09ede4e` (8) across Stages 6A-6D: `b54c06c` Spec 17; `c29d81f` `biscuit-loader`; `fae74b0`
`biscuit-mem` alias planes + `biscuit-os`; `9f1e23b` `biscuit-svc`, `xtask/src/dag.rs`, notices; `fe163da` task wiring and
the Spec 17 T1 amendment; `7c368d8` `tools/guests` + `tools/slice6-load`; `3a54d18` Layer 1 / 2 (Cold Fable + Neon) fixes;
`aa80632` + `09ede4e` Layer 3 Codex Gate fixes, Pass A and Pass B.
Scope: PE32+ loader, guest memory and visibility boundary, kernelx task / async engine, services registry, and a
source-built guest harness. Three new crates (`biscuit-loader`, `biscuit-os`, `biscuit-svc`); `crates/bind` untouched.

## 2. Architecture and DAG
- **Level 0 `biscuit-mem`**: `AliasBitmap` (3-level dirty / aliased planes, `SeqCst` atomics, `#![forbid(unsafe_code)]`);
  W3 placeholder-coalescing regressions; W4 `GPU_VA_CEILING`, `Section::reserve`, `Window::reserve_aligned` and `commit`.
- **Level 2**: `biscuit-loader` (0 workspace dependencies); `biscuit-os` -> `biscuit-mem` + `biscuit-loader`;
  `biscuit-svc` -> `biscuit-os` only.
- **Enforcement**: `xtask/src/dag.rs` checks all 10 rows (0 DAG errors). Slice 1-5 core crates have zero console deps.
  `crates/bind` stays strictly empty (0 diff).

## 3. Clean-room and the explicit visibility boundary
- **No write tracking**: `GetWriteWatch`, `MEM_WRITE_WATCH`, guard pages and VEH write-watch appear nowhere. Guest-written
  memory reaches the GPU only through an explicit publish: `Xmem::publish` -> `AliasBitmap::take_dirty` -> `StagingRing`.
- **Third-party runtimes** (`TomBox`, `OpenScarlett <= 7b84921`) are listed in `THIRD_PARTY.md` as architectural
  and behavioral reference only; nothing was copied.
- **Notices**: `THIRD_PARTY_NOTICES` carries the verbatim MIT notices for Microsoft `libHttpClient @ a91d459` and
  `Xbox-GDK-Samples @ b1e77b6`.

## 4. Key discoveries
- **TLS donor DLL [M]**: Windows 11 only assigns a TLS index when the donor has an empty zero-terminated import directory;
  `SizeOfZeroFill` is materialized inline (`SizeOfZeroFill = 0`) and the index is seeded to the `u32::MAX` sentinel.
- **Probe separation**: `MODE_PROBE` is split out so clean boots report `probes == 0`.
- **Panic strategy**: the root `Cargo.toml` keeps the Gate 5 `panic = "unwind"`; guest binaries live in the nested
  `tools/guests/bins` workspace.
- **System32 imports**: `Registry::forward_target` blocks wholesale forwards to `kernel32`, `kernelbase` and `ntdll`.

## 5. Review resolutions (all resolved, 0 deferred)
- **Layer 1 Cold Fable (13 findings, `3a54d18`)**: probe-mode separation, `panic = "unwind"` restore via the nested
  workspace, forward-target blocking (§4), and a tightened `--validate` plant exit-code check; the remainder are
  correctness and hygiene fixes verified by the runs in §6.
- **Layer 3 Codex Gate (17 findings, `aa80632` + `09ede4e`)**:
  - Memory: `Window::unmap` coalescing follow-up; `Xmem::reserve_in` bounded gap search; `publish` scoped to live
    mappings (`NotView`).
  - Task engine: `XTaskQueueTerminate` in-flight submit / timer / waiter accounting with per-queue composite termination;
    `XAsyncGetResult` single-entry state lock and `XAsyncCancel` gating; `SerializedThreadPool` explicit `Dispatch` gate;
    `task::shutdown` delayed-timer drain; per-thread idempotent `Process::thread_attach`.
  - Loader: `.pdata` / `UNWIND_INFO` 4-byte alignment and final-protection checks; bounded import walks and empty-reloc
    rejection; trap-slot reclaim on unload.
  - Harness and ABI: post-manifest sweep resilience; post-submit upload ack; `--plant-drop-epoch` `overtook && !matched`
    check; `XGameSaveReadBlobDataResult` `usize` ABI fix.

## 6. Gate 6 dual-GPU results (Spec 17 §8; release, VVL + SyncVal, implicit layers off, sequential)
| Check | Result |
|---|---|
| Workspace tests (`BISCUIT_REQUIRE_SPIRV_VAL=1`) / clippy `-D warnings` / `xtask check` / `bind` diff | PASS (0 warnings, 0 DAG errors, 0 bind diff) |
| Test counts | PASS (14/14 `slice6_e2e`, 19/19 `biscuit-mem`, 3/3 `biscuit-os`, 2/2 `biscuit-loader`, 6/6 `xtask`) |
| `biscuit-inspect --deny-trap` | PASS (exit 0 on `guest1.exe`: 62 imports, 0 traps; exit 1 on `guest1-trap.exe`) |
| 100-boot determinism (`slice6-load --boots 100`) | PASS (100/100 digest `54d95a5a0cb7a0e4`, 0 traps, 0 probes) |
| Load latency (budget 10 ms) | PASS (p50 81 us, p99 108 us); TLS donor p50 2.082 ms, p99 3.914 ms |

| Check | RTX 5070 | AMD iGPU |
|---|---|---|
| `slice6-load --validate` | PASS (120/120 frames, 0/960 tiles wrong, 0 alias A/B diffs, 0 leaks, VUID=0 SYNC-HAZARD=0) | PASS (same counts, VUID=0 SYNC-HAZARD=0) |
| `--plant-drop-publish` | PASS (exit 1 `PLANT DETECTED`, VUID=0 SYNC-HAZARD=0) | PASS (exit 1 `PLANT DETECTED`, VUID=0 SYNC-HAZARD=0) |
| `--plant-drop-epoch` | PASS (exit 1 `PLANT DETECTED`, VUID=0 SYNC-HAZARD=0) | PASS (exit 1 `PLANT DETECTED`, VUID=0 SYNC-HAZARD=0) |
| `slice1-load` / `slice2-load` (10 frames), `slice4-load --mode render` (50), `slice5-load` (100) | PASS (VUID=0 SYNC-HAZARD=0) | PASS (VUID=0 SYNC-HAZARD=0) |
| `oracle gfx-diff --validate` | PASS (9/9 cases) | PASS (9/9 cases) |

Sign-off: Gate 6 technical checks PASS on RTX 5070 and AMD RDNA2 iGPU; awaiting owner sign-off before Slice 7.

## 7. Deferred (only these; match Spec 17 §8)
- **Slice 7:** thread-direct `d3d12_xs`; H placement; `Coherency::Direct`.
- **Slice 8:** object-level `GameInput`; audio sinks and DirectStorage; `IoRing`; AddrLib 1 B / 2 B, 3D and MSAA surfaces.
- **Slice 9:** BVH4 R1 lowering; NGG / GS via `Stage::Mesh`.
- **Slice 10:** optional `VK_KHR_ray_query`.
