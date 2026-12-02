# Spec 13: Slice 4 handoff, real-silicon amendments, and Slice 5 entry state

Amends spec 12 for real-silicon findings and records Stage 4D gate results. Where spec 12 and this note disagree, this note wins.
Provenance: **[A]** Vulkan 1.4 / AMD AddrLib public interface; **[B]** Mesa AddrLib (MIT, not vendored) commit `027a31ca1897`, rev `0x28`,
synthetic surfaces via `tools/addrlib-sys`; **[M]** measured by our harnesses (`vkprobe`, `slice4-load`, `addrlib-oracle`, `oracle diff`).
Devices: RTX 5070 driver `621.47`; AMD RDNA2 iGPU (gfx1036) driver `25.10.30.02`; Vulkan SDK / glslc / VVL `1.4.363`.

## 1. Deliverables & crate hygiene
- **`biscuit-stream`** (`#![forbid(unsafe_code)]`, depends only on `biscuit-mem`, zero Vulkan types):
  `tile` (E1-E5, generated `eq_gfx1030.rs`, `push_words`, `detile_mip`, `tile_mip`) + `stream` (`StagingRing`, `Streamer` R1-R3).
- **`biscuit-gpu`**: `slice4`, `detile` (+ `shaders/detile.comp`, committed `detile.comp.spv` rebuilt and diffed by `cargo xtask check`),
  `staging`, `texture`, `transfer`, `SparseBinder::bind_image`, `Device::async_queue`; `vulkanMemoryModel` enabled; W window usage adds `VERTEX|INDEX|INDIRECT`.
- **`tools/addrlib-sys`**: batched per-`Chip` handle cache; separate `mipTailOffset`/`mipTailCoordX/Y`; format-aware surface info;
  `--emit-equations`; `--sweep-slice4`: **34,848 layouts / 1.31B addresses, 0 mismatches** [B].
- **`tools/slice4-load`**: T1 parity, 2,000-frame end-to-end Slices 1+2+3+4 frame graph with lifted RDNA2 `instgen`, `--async-queue`, all 3 planted faults, benchmarks.
- `THIRD_PARTY_NOTICES` updated (Mesa AddrLib MIT attribution). `crates/bind` strictly empty, zero diff.

## 2. Real-silicon & tooling amendments [B]/[M]
**GFX10.3 AddrLib [B] (confirmed by the sweep):**
- `R_X` `pbx` is masked `(pbx & 0xCF) << 8`; slice XOR maps bits `[0..3] -> [15,11,10,9]` (bpe 4/8) and `[0..2] -> [11,10,9]` (bpe 16).
- `SW_64KB_D` bpe 4 depends on `rb_plus`; `mips == 1` never uses the tail; at most 12 tail levels; `R_X` `mipTailOffset` is pre-XOR;
  linear mip base is aligned to 256 B.

**AMD RDNA2 iGPU `25.10.30.02` [M]:**
- `vkGetDeviceImageSparseMemoryRequirements` segfaults: query a transient image with `vkGetImageSparseMemoryRequirements2` instead.
- Transfer-only family granularity is `16x16x8`. `D32_SFLOAT` is non-sparse, so it is plain on both GPUs (spec 12 §8).

**RTX 5070 `621.47` [M]:**
- Sparse BC5/BC7 textures with a non-tail mip whose texel extent is under the sparse block (e.g. height 255 vs 256) corrupt sampled reads;
  any image with a non-tail sub-block mip falls back to plain.
- Classic + heap detile dispatches mix in one command buffer: 7,290 + 7,290 dispatches, 0 VUID / 0 hazard, T1 exact.

**VVL SyncVal `1.4.363` [M]:**
- Draw-time texture reads need `syncval_shader_accesses_heuristic` (enabled by the harness; 0 false positives).
- `VK_EXT_descriptor_heap` and sparse-resident image reads are not tracked, so `--plant-transfer-hazard` runs push descriptors + plain images
  on heap devices: 32/32 planted frames reported, 157 RAW, on both RTX and AMD. Production RTX frames stay outside SyncVal's reach.

## 3. Stage 4D gate & benchmarks [M] (release; benchmarks with layers off, 2,000 frames)
| Check | Result |
|---|---|
| `cargo test --workspace` / clippy `-D warnings` / `xtask check` (incl. `.spv` rebuild) | 113 passed / 0 warnings / 0 errors |
| T1 (GPU detile == `tile::detile` == oracle linear) | 14,580 dispatches, 0 mismatches, both GPUs |
| `slice4-load` 2,000 frames, VVL + SyncVal: RTX / RTX `--async-queue` / AMD | each 0 VUID, 0 `SYNC-HAZARD`, 0 leaks, RT_A == RT_B every frame |
| Planted faults (hazard, staging-reuse, bad-swizzle) | all 3 detected on both GPUs (spec 12 §10) |
| Regressions `slice1-load`, `slice2-load`, `oracle diff --wave both --validate` | pass on RTX 5070 and AMD iGPU |
| `crates/bind` / sweep | zero diff / 0 mismatches over 34,848 layouts, 1.31B addresses |

| Metric | RTX 5070 | AMD iGPU |
|---|---|---|
| GPU detile GB/s p50, 4096² chain, bpe 4/8/16, linear | 290 / 802 / 1233 | 14.5 / 33.9 / 27.8 |
| GPU detile GB/s p50, modes 9/10/27, bpe 4/8/16 | 228-229 / 458-459 / 906-907 | 4.03-4.12 / 8.6-9.0 / 14.3-15.0 |
| CPU `detile_mip` GB/s, 1 thread, linear / 64KB modes (bpe 4 .. 16) | 2.24-5.08 / 0.32-1.28 | 2.38-5.83 / 0.37-1.29 |
| frame GPU ms p50 / p99; CPU submit ms p50 / p99 | 0.41 / 0.92; 1.8 / 48 | 2.9 / 8.4; 2.4 / 48 |
| stream-to-sample frames p50 / p99; latency ms p50 / p99 | 0 / 0; 5.1 / 78 | 0 / 0; 8.0 / 81 |
| `ring_full` per 1,000 frames; staging MiB/frame; instgen lift p50 / p99 µs | 0; 2.04; 606 / 786 | 0; 2.04; 591 / 931 |

## 4. Three-Layer Review Stack
- **Layer 1 Cold Opus**: 9/9 Stage 4A probe findings fixed; 9/9 Stage 4B `slice4-load` findings fixed.
- **Layer 2 Neon milestone audits (4B + 4C)**: 4/4 fixed: `push_words` alignment, O(1) `staged` tracking in `Streamer`,
  B4 `VERTEX_SHADER/SHADER_STORAGE_READ`, `ring_b` rollback/shutdown close.
- **Layer 3 Codex gate** (`gpt-6.2-sol`, `reasoningEffort: "high"`): 9/9 fixed:
  1. `IBIND` waits on image `last_use`. 2. `AUX` gate released unconditionally; destroy is drain-checked.
  3. Sparse `METADATA` fallback. 4. `ctx::read` is `unsafe`. 5. Push-only SyncVal hazard checkability.
  6. `HOST_WRITE -> SHADER_STORAGE_READ` staging plant barrier. 7. Planted `WCHECK` budget error.
  8. Checked alignment overflow at `u64::MAX`. 9. Plain `D32_SFLOAT`.

## 5. Slice 5 entry state
`biscuit-isa`, `biscuit-lift`, `biscuit-frame`, `biscuit-mem`, `biscuit-gpu` and `biscuit-stream` are complete and verified through `Decoded`;
`biscuit-bind` stays empty. **Ready for Slice 5**: guest command processor / PM4 packet decoding; graphics shader `VINTRP`/`EXP` lifting
(spec 11 §1 refusals; NGG export lowering) and swapchain presentation; `IoRing` + BCPack/zlib streaming codecs above `Decoded` (spec 12 §1);
full multi-pass frame workloads. Carry-over: keep I3/I9/I10, `ShaderCaps` gating, and the "no host-queried guest chip" rule
(`ChipCfg { gb_addr_config: 0x444, rb_plus: true }` stays a guest-surface property); the mentorship waiver covered Slice 4 only.
