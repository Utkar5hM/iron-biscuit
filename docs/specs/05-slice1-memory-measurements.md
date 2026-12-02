# Spec 05 — Slice 1 memory measurements (E9, E10, write ring)

Measured 2026-12-02 with `tools/vkprobe` (`e9`, `e10`, `ring`), `VK_LOADER_LAYERS_DISABLE=~implicit~`, Windows 11
26200. **[M]** = measured here. Re-run all three after every driver change; record the driver version beside the run.

| Device | Driver | Link |
|---|---|---|
| dGPU (primary, chosen as first discrete GPU) | NVIDIA 617.14, Vulkan 1.4.351 | PCIe Gen 4 x16 |
| iGPU (shader oracle only) | AMD 25.10.30.02, Vulkan 1.4.315 | UMA |

## E9 — section-view host import with aliasing [M]

Setup: one pagefile-backed section (`CreateFileMappingW`, `SEC_COMMIT`), a `VirtualAlloc2` placeholder reservation
with `MEM_ADDRESS_REQUIREMENTS.HighestEndingAddress = 2^40 - 1`, split, and two `MapViewOfFile3` views
(`MEM_REPLACE_PLACEHOLDER`). Each view imported with `VK_EXT_external_memory_host` as its own BDA buffer.

| Check | dGPU | iGPU |
|---|---|---|
| `minImportedHostPointerAlignment` | 4 KiB | 4 KiB |
| Control: `VirtualAlloc` import | ok (type 3) | ok |
| View addresses | 0x1BBA0000, 0x1FBA0000 (below 4 GiB) | below 2^40 |
| Both views import | ok, type 3 HV\|HC\|HCached | ok |
| CPU write view 0 → GPU read import 1 | ok | ok |
| GPU write import 0 → GPU read import 1, same submission (one barrier) | ok | ok |
| GPU write import 0 → CPU read view 1 | 0 mismatches | 0 mismatches |

**Result: PASS on both.** Aliased section views can back the shared region H at guest-legal addresses; aliasing
survives import, so H keeps exact physical aliasing. Imported memory lands in the driver's cached system type.

Contract taken from this:
- H is built from section views in a placeholder reservation that honours the guest address limit; one import per
  view; imports are released before views are unmapped.
- Two imports of one section are two device addresses for one physical page set: GPU-side aliasing needs only the
  usual write→read barrier between them (checked within one submission).
- The import size is a multiple of `minImportedHostPointerAlignment`; views use 64 KiB granularity, which covers it.

## E10 — bandwidth by memory kind, 256 MiB regions [M]

GB/s, best of 5 GPU runs (timestamps around one dispatch or copy) and 3 CPU runs. "GPU rd" = shader XOR-read via
device address; "copy>VR" counts bytes once. Every read result was checked against the CPU's expected XOR.

| Memory (dGPU) | Type | GPU rd | GPU wr | copy>VRAM | CPU wr | CPU rd |
|---|---|---|---|---|---|---|
| VRAM | 1 DL | 649.6 | 692.2 | 307.3 | — | — |
| ReBAR | 4 DL\|HV\|HC | 646.9 | 689.7 | 309.9 | 22.3 | **0.08** |
| System, uncached | 2 HV\|HC | 25.5 | 25.1 | 25.2 | 26.0 | 0.58 |
| System, cached | 3 HV\|HC\|HCached | 25.6 | 25.3 | 25.4 | 25.5 | 25.95 |
| **Imported section view (H)** | 3 | **25.4** | **25.3** | 25.6 | 26.0 | 26.03 |

iGPU (64 MiB regions, UMA): every driver type reads at ~61 GB/s from shaders; the imported view reads at 38.2 and
writes at 28.5 GB/s, and copies at 9.6 GB/s.

Findings:
- On the dGPU, H streams at the PCIe Gen 4 x16 ceiling (~25 GB/s), **~25x below VRAM**. Imported memory performs
  the same as driver-allocated system memory for streaming reads. Atomics on H were not measured (an open item for Slice 1).
- GPU *writes* to system memory reach ~25 GB/s here.
- ReBAR is VRAM-speed for the GPU and write-speed for the CPU (22.3 GB/s), but CPU reads run at 0.08 GB/s: the
  CPU must never read R or any ReBAR page.
- Budget rule for H: shader traffic to H costs ~25x VRAM per byte. H holds only small shared classes (coherent
  results, per-frame constants); bulk CPU-written data goes through R into W.

## Write ring R [M]

Policy (capability-driven): find a DEVICE_LOCAL|HOST_VISIBLE type. If its heap is at least 90% of the largest
device-local heap → full BAR: slab = clamp(power of two ≤ budget/16, 256 MiB, 1 GiB). Otherwise (small BAR window):
slab = power of two ≤ BAR/2. No such type → staging in system memory.

| | dGPU | iGPU |
|---|---|---|
| BAR heap / budget | 11,943 / 11,175 MiB (full ReBAR) | 10,787 / 10,247 MiB (classified "full", actually UMA) |
| Slab | 512 MiB, type 4 | 512 MiB, type 2 |
| Mapping | 0x319_2D30_0000 (above 2^40; fine, R is runtime-owned) | above 2^40 |
| 240 frames x 16 MiB, 32 chunks, 4 in flight | 0 mismatches, 0 blocked CPU waits | 64 frames: 0 / 0 |
| CPU write incl. pattern generation | 10.1 GB/s | 10.4 GB/s |

**Result: PASS.** Non-sparse BDA addressing at ring base + offset works; chunk reuse gated on the timeline value of
its last reader never blocked at 4 frames in flight.

Policy correction for Slice 1: **detect UMA** (every device-local type is host-visible, or the device type is
integrated) **before** sizing R. On UMA, R is unnecessary: W pages are directly writable, so publish is a no-op.

## Re-run on NVIDIA 621.47 (same machine, layers disabled) [M]

| Check | Result |
|---|---|
| E1, E4 | Unchanged: sparse BDA buffer accepts only type 1; mappings still above 2^40 |
| E9 | PASS, same contract |
| Ring | PASS; 512 MiB slab, 0 blocked waits, CPU write 10.2 GB/s |
| E10 GPU read / write, GB/s | VRAM 1097 / 1224 (was 650 / 692); ReBAR 1123 / 1179; system cached 45 / 32; imported view 45 / 32 |
| CPU read of ReBAR | 0.09 GB/s (unchanged: never read it) |

Anomaly, unexplained: shader reads from system memory (45 GB/s) exceed PCIe Gen 4 x16's ~31.5 GB/s, and `nvidia-smi`
still reports Gen 4 x16 (sampled after the run). Plan on the earlier ~25 GB/s until the link state is read *during*
a run. The 617.14 rows above stay as the baseline.

## Random access and atomics (`vkprobe rand`, 256 MiB, G accesses/s, 621.47) [M]

| Memory | Random 4 B read | Atomic add | Atomics counted correctly |
|---|---|---|---|
| VRAM | 11.85 | 3.74 | yes |
| ReBAR | 11.86 | 3.68 | yes |
| System, cached | 0.67 | 0.45 | yes |
| Imported section view (H) | 0.63 | 0.52 | yes |

**The slowdown is real for random access**: H is 18x slower than VRAM on random reads and 7x on atomics
(streaming reads are only ~25x on bandwidth, where it hides behind the bus). Consequence: H may hold constants and
small CPU-read results, but **any structure shaders gather or atomically update (counters, dirty bits, visibility
lists) must live in W**, never H. On the iGPU (UMA): VRAM, ReBAR and cached system all 0.47 / 0.33; the imported view
0.09 / 0.09.

## Sparse bind cost

See spec 06 §4: CPU call under 1 ms up to 4,096 pages; completion 3.5 ms per 1,000 scattered pages, 0.65 coalesced.

## Open for Slice 1

1. Link state during a run (the anomaly above); a second machine, if one is available.
2. Part B's remap phase and its planted-stale check (spec 06 §5).
