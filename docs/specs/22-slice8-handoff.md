# Spec 22: Slice 8 (`biscuit-storage`, remaining swizzles, recording carry-over) sign-off handoff

Records what Slice 8 delivered against the Spec 21 contract (baseline `160af63`, head `b0718f4`) and what the reviews changed. Where specs 10-21 and this note
disagree, this note wins. Gate 8 numbers are in §5.
Provenance: **[A]** Vulkan 1.4 specification, Microsoft Learn (DirectStorage, IoRing, Win32, D3D12), the public DirectStorage 1.2.3 headers, RFC 1950, RFC 1951 and
RFC 8878; **[B]** Mesa AddrLib (MIT) through `tools/addrlib-sys`; **[M]** our harnesses. No proprietary SDK, header, binary or retail title is an input;
`crates/bind` stays empty.
Gate: RFC §14 row 8. Status: PASS on RTX 5070 and AMD RDNA2 iGPU; signed off.

## 1. Baseline and scope
Commits `160af63..b0718f4` (42). Stage 8A Spec 21 (`d90c3d4`). Stage 8B workers: A storage and the GPU entropy hook (`05f30f3`, `bc3f478`, `ddc7d20`), B swizzles
(`e3614de`), C recording (`4936c32`), D asset mount and source-tree guard (`9ac99f2`). Stage 8C `guest3` and `tools/slice8-load` (`b8089cf`), then the recording
escalation (`0915175`, `77aeb9a`). Stage 8D reviews and gate (`bdaa75a`..`b0718f4`).

## 2. Architecture and DAG
- **DAG**: one new row, `biscuit-storage -> mem, stream, gpu, os`. `biscuit-d3d12` gains no `biscuit-stream` edge.
- **`biscuit-storage`**: PC-shaped `IDStorageFactory`, queue, status array and file behind one project export, `BiscuitStorageGetFactory`;
  `IBiscuitStorageQueue::EnqueueTiled` is ours. One dispatcher thread, two lanes (transfer and async compute), host read buffers copied into one staging ring (A6).
- **`StreamSink`** (`biscuit_gpu::sink`): the trait between storage and the frontend; implemented by `biscuit_d3d12::stream_sink()`. Storage never touches slot
  writers, family maps or a submitter.
- **File I/O and codecs**: Windows IoRing (A1, owner decision), else overlapped `ReadFile` on a completion port. Codecs: stored; CPU zlib on a bounded pool,
  rewritten clean-room from RFC 1950/1951 per Spec 23 (`d2e81fd`) after a review found the first decoder too close to zlib `puff.c`; a generic table-driven GPU
  entropy hook (`IBE0` project framing). Tables are synthetic and uploaded at run time, with zero tables in git. The hook is explicitly **NOT BCPack-compatible**;
  BCPack decoding is open.
- **Swizzles**: 1 B and 2 B 2D rows, `64KB_Z_X`, thin 3D `R_X` and `Z_X`, 2/4/8-fragment `Z_X`; 37 generated equation rows; `detile.comp` gains the ext (z or sample)
  path.
- **Mount**: read-only asset root under a write overlay, four `kernelx` file shims, and the source-tree guardrail that refuses asset, overlay and pipeline cache
  directories inside a repository or workspace.
- **Recording** (`biscuit-d3d12`): list claim held from `Reset` to `Close`, dirty-bit state flush, bump `RecordList`, blocking PSO creation (R2-R5). R6: calls are
  recorded by value; lists under 256 call words are replayed and encoded by the submission owner (deferred), larger lists by their own recording thread (direct).
- **Terminal states** (T1): requests, markers and submissions each have exactly one terminal transition. Loss is exactly `VK_ERROR_DEVICE_LOST`, global and
  permanent, and reserves fence value `u64::MAX`; any other failure is a local refusal. One exception to bounded shutdown: waiting for the OS to complete a cancelled
  read (S8).

## 3. Key discoveries
- **DirectStorage ABI [A]**: layouts, IIDs and vtable orders checked against the public 1.2.3 headers (A2); the error record's request name field is 64 B (fixed in
  `ddc7d20`).
- **`add_ext` duplicate window [M]**: only the last 8 entries were searched, so a list cycling more textures added one duplicate per bind and failed `Close` with
  `E_OUTOFMEMORY` near draw 510 of the 1,000-draw run (`b0718f4`).
- **Driver-call floor [M]**: thread-direct recording cost 7,733 ns/draw on a 3-draw list (about 22 us of cold fixed cost per list) against 182 at 1,000 draws. 250 ns
  was infeasible on the recording thread until owner-side encode (R6).
- **Clock granularity [M]**: QPC ticks in 100 ns, so a 3-draw list is only a few ticks. R1a gates R1 on the 1,000-draw changing-CBV workload only.
- **`QueryThreadCycleTime` [A]**: its cycles are not convertible to time; harnesses report raw cycles, and time comes from `GetThreadTimes` at its coarse tick.
- **Test race**: the pipeline shutdown test did not await both cancelled jobs (fixed in `bdaa75a`).

## 4. Review resolutions
- **Layer 1 cold review** (11 findings; `bdaa75a`, `b8158a0`, `c6d1ead`): completion-port reuse, IoRing resubmission, cancel watermark, fence lifetime and uninstall,
  lost-device signal, cache path guard, plant verdicts.
- **Layer 3 and re-checks** (13, 10, 6, 8 findings; `12c7ec1`..`db9c8ba`): deferred replay budget and enforced record gate; zlib provenance; storage ordering,
  cancellation, final release, device loss, refused signals, IoRing recovery and admission-closed uninstall (T1); harness temp and cache ownership, CPU time
  reporting, `HDIST` 31 and 32; no guest unload after a thread join timeout. Most later findings were in storage shutdown and device loss, and many were introduced
  by earlier fixes.
- Worker B (8B) edited `tools/slice4-load` outside its ownership row (`parity8`). Both review layers audited those edits; the existing Slice 4 modes are unchanged.

## 5. Gate 8 dual-GPU results (head `b0718f4`; release, sequential, RTX first)
The final run was executed by Claude Sonnet because Codex was rate-limited. **PASS**: 66 checks (RTX 33, AMD 31, CPU 2), 67 attempts, 0 persistent failures, 1 passed
on rerun. The final report counts 2 report-only 3-draw runs; its command matrix marks four rows `REPORT` (slice7 and slice8 on each GPU).

| Check | RTX 5070 | AMD RDNA2 iGPU |
|---|---|---|
| `slice8-load --validate` and `parity8 --validate` | PASS, 0 VUID, 0 SYNC-HAZARD | same |
| Slice 8 plants (`corrupt-stream`, `source-tree-path`, `qfot-drop-release`, `swizzle-eq`) | all detected | all detected |
| `parity8` plants (`sample-swap`, `bad-swizzle`) | detected | detected |
| `slice7-load` clean (2,000 frames, warm `--two-pass`) and six plants | PASS (`heap`, `push`), plants detected | PASS (`push`), plants detected |
| Regressions: slices 1, 2, 4 render, 5, 6 and `oracle gfx-diff` | PASS | PASS |

CPU: `addrlib-oracle --sweep-slice8 --quick` 2,676 surfaces, 26,907,513 addresses, 0 mismatches; planted run 26,184,639 mismatches, detected. Warm two-pass: creation
hit 2 / miss 0, `record_pso_waits` 0.

Pairs are p50 / p99, layers off. 1,000-draw values are medians of three gate runs; 3-draw values are one report-only run.

| Metric | RTX 5070 | AMD iGPU |
|---|---|---|
| **R1** slice7, 1,000 draws, ns/draw (p50 limit 250) | 170 / 216 | 184 / 367 |
| **R1** slice8, 1,000 draws, ns/draw | 161 / 361 | 236 / 841 |
| R1 slice8 p50 per run | 163, 161, 147 | 226, 236, 237 (first attempt 259) |
| 3-draw ns/draw, slice7; slice8 (report only) | 233 / 467; 200 / 967 | 267 / 500; 400 / 1167 |
| Submit us, 1,000 draws; 3 draws (slice7) | 21.5 / 251.5; 21.8 / 91.2 | 26.5 / 389.2; 27.2 / 136.3 |
| Record-to-submit us, 1,000 draws; 3 draws | 421.1 / 686.3; 95.1 / 189.8 | 573.4 / 856.3; 116.8 / 216.7 |
| Frame ms, 1,000 draws; 3 draws | 10.01 / 10.33; 10.01 / 10.34 | 10.01 / 10.24; 10.01 / 10.23 |
| Cold PSO, create to first frame ms (1,000 / 3 draws) | 10.4 / 9.5 | 12.2 / 11.2 |
| Cold PSO, guest prewarm ms (1,000 / 3 draws) | 5.78 / 5.05 | 2.95 / 2.99 |
| CPU cycles per frame, 1,000 draws; 3 draws | 3277560 / 4529850; 368550 / 680940 | 4401930 / 6267690; 429390 / 708630 |

- **AMD R1 margin is thin.** The third AMD slice8 gate run failed its first attempt at p50 259 ns (p99 1079) and passed on rerun at 237. The median is 236 against
  250 either way; one of four attempts exceeded the limit.
- **Cold PSO is higher** than in the escalation run (~10 ms against ~5 ms, Spec 21 R6) and was not investigated. R6 does not name its metric, and the final guest
  prewarm row is close to its 5.4 / 3.0, so they may not be like for like.

## 6. Coverage, exact
- 3D tiled streaming is sampled live at the first, middle and last depth slice of every mip, not every slice.
- MSAA is `parity8` detiled-buffer parity only. Guest-visible MSAA storage uploads are deferred.
- 3D and MSAA surfaces above the staging span limit are refused `TooLarge`; there is no chunking for them (B2).
- 1 B and 2 B rows are covered by `parity8`; `guest3` samples `R8` and `R8G8` live.
- Full W2 CPU sweep (B3): 140,844 layouts, 0 mismatches. The final gate reran only the `--quick` subset.

## 7. Reconciliation: roadmap row 8 against what shipped
| Roadmap item | Status | Note |
|---|---|---|
| Spec note `18-slice8-services-directstorage-contract.md` | changed | Spec 21 |
| `biscuit-svc` `XGameRuntime` task queue and dispatcher | deferred | flat `XTaskQueue*` / `XAsync*` exports predate Slice 8; `svc` unchanged |
| Deterministic `GameInput` (scripted and live); real-time audio null sink | deferred | absent-device `GameInputCreate` and `XAudio2Create` only |
| Video completion and unsupported-format contracts | deferred | not built |
| Async `IoRing` queue (Windows) | delivered | owner decision A1; overlapped `ReadFile` fallback |
| `io_uring` (Linux) | deferred | not built |
| Bounded worker pool, cached RAM, staging ring, GPU detiler; linear bypass | changed | per-request host read buffers (A6) |
| Stored and zlib | delivered | zlib is our CPU inflate (Spec 23) |
| MIT `silicon-rans` BCPack plug-in | changed | generic entropy hook delivered; BCPack **not** delivered |
| GDeflate (not named in row 8) | deferred | id 1 is `Unsupported` |
| `Streamer::cancel` open-span trap | delivered | fix and regression date to `abdf37a` (Slice 4.5), before this range |
| `tile.rs` 8K, HDR formats, BC2 / BC4 / BC6H | delivered | already in `abdf37a`; BC6H is `UFLOAT` only |
| `tile.rs` 1 B / 2 B, 3D, MSAA | delivered | this slice; limits in §6 |
| Chunked staging for large mips | changed | 2D chunking predates Slice 8; 3D and MSAA refused (§6) |
| `detile.comp` 1 B / 2 B | delivered | subword path, `parity8` |
| `guest3` stored, zlib, zlib + synthetic entropy, scatter, cancellation | delivered | entropy in place of BCPack |
| `guest3` streams a texture into a live scene, visibly changing the frame | changed | sampled on DIRECT and compared; no swapchain scene (C3) |
| `guest3` scripted input; audio callback drain | deferred | no input device, no audio |
| `guest3` exits with 0 leaked pages and slots | delivered | `slice8-load` fails on leaks |
| Byte-exact inflate, AddrLib sweep, corrupt-stream plant | delivered | §5, §6 |
| Stream-to-sample latency budget (<=1 frame p99) | changed | report-only (Spec 21 §9); measurement unverified, no figure in the final report |
| `ring_full` 0 per 1,000 frames | unverified | scenario 3 forces a full ring; no such assertion found in `slice8-load` |
| 0 guest submit waits | delivered | `slice8-load` fails on any submit wait |
| I/O, decode and GPU detile latency reported separately | delivered | storage report counters |
| Oversized (>65,535 group) dispatch splitting (**row 9**) | deferred | Slice 9 scope; no chunking in Slice 8, over-limit behaviour unverified |

## 8. Console-facing compatibility checkpoint
`guest2` and `guest3` create their device through a project-defined factory (`BiscuitD3D12CreateDevice`) and ship shaders in project-defined container metadata
(`IBS0`). `guest3` passing proves PC-shaped DirectStorage queue semantics, ordering, cancellation, shutdown, streaming and swizzles under our own ABI. It does
**not** prove the console device-creation path, DXIL or console shader containers, or any `IDStorageQueueX` delta. Each still needs independent public evidence.

## 9. External Guest Gap Audit (`Lanes`)
The `Lanes` guest was built out of tree with `python -I build.py lanes` (`_CL_=/wd4459 /Zc:lambda`,
`DXC` from the Windows SDK). Static `biscuit-inspect` (CPU only): 119 imports, 6 shim, 0 forward, **113 trap**. Shortlist, in suggested order:
1. **Device creation (first device gap)**: `d3d12_xs.dll` ordinal 13 `D3D12XboxCreateDevice` takes a null adapter, an 18-DWORD profile, the `ID3D12Device` IID and an
   out pointer; ours takes only IID and out pointer.
2. **Shader containers (first shader gap)**: gameplay passes SM 6.0 compute DXIL in DXBC with `PSV0` at Xbox compute PSO slot 62; self-tests also use a `DXIL` part
   wrapping `XDAT` and compressed `FSSM` RDNA2 code. We accept only version-1 `IBS0` and return `E_INVALIDARG` otherwise.
3. **Platform imports (12)**: `xmem` 7, `d3d12_xs` 3 (including both root signature serializers), `xg_xs` 1, `gameinput` 1.
4. **Win32 API-set imports (101)**: synchronization and handles 16; process, thread, threadpool, fiber and SList 16; locale and strings 14; file 12; memory and heap
   11; exceptions and unwind 11; environment and loader 8; time 6; console 4; pointer utilities 2; debugger 1. File calls we shim under `kernelx` still trap under
   their API-set names.

## 10. Open items and deferred
- **Open**: BCPack decoding; the thin AMD R1 margin; the cold PSO difference; `ring_full` and stream-to-sample evidence (§7); T1 device-loss and refusal paths are
  checked by CPU tests only; `slice7-load --plant-qfot-drop-release` is caught only by the validator (readback line: not detected).
- **Deferred**: `biscuit-svc` runtime services; `io_uring`; console profile data (queue deltas, compression selectors); GDeflate, later queue interfaces, `TILES`;
  guest-visible MSAA and `D16_UNORM`; the `guest3` swapchain scene and `--two-pass`; swizzle modes outside Spec 21 §6; mesh, indirect, bindless and dispatch
  splitting (Slice 9). Slice 9 stays paused.

Sign-off: Gate 8 PASS on RTX 5070 and AMD RDNA2 iGPU; signed off.
