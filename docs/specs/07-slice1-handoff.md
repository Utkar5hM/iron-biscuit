# Spec 07: Slice 1 handoff and Slice 2 entry state

Provenance: **[M]** = measured by our rerunnable harnesses (`tools/slice1-load`, `tools/vkprobe`); **[A]** = public spec.
Contract details live in spec 05 (measurements) and spec 06 (mem contract); this note only records state and carry-overs.

## 1. Identity and repo state
- Project `iron-biscuit`, crates `biscuit-*` (`mem`, `gpu`, `frame`, `bind`, `isa`, `lift`, `stream`), tools `addrlib-sys`,
  `oracle`, `slice1-load`, `vkprobe`.
- Fresh orphan history: one commit on `main`, `7e2b8d3`. `git gc --prune=now --aggressive` already run.
- Scrub verified: 0 matches of the scrub pattern across 62 tracked files; 0 matches in history (`git log --all -S`);
  `docs/01*` and `docs/decisions/` removed.
- Known dangling text: `crates/bind/src/lib.rs` and `Cargo.toml` still cite the removed `docs/decisions/D1`
  and say "intentionally empty". Reword when Slice 2 decides where binding code lives.

## 2. Pre-push checklist (owner actions)
1. `git remote set-url origin <new-iron-biscuit-url>`: `.git/config` still points at the old repository URL.
2. Confirm `refs/` stays git-ignored and untracked (third-party, untrusted text).
3. Fresh orphan history and gc are done; do not rewrite again.

## 3. Slice 1 gate results [M]
| Check | Result |
|---|---|
| `cargo test --workspace` | 9 passed, 0 failed; 0 clippy warnings |
| `slice1-load --frames 2000 --seed 1` (RTX 5070, driver 621.47) | 1,886 tx, 66,807 ops, 186,316 reads, 0 wrong, 0 pool errors; `Remap::enqueue` p50 56 µs, p99 297 µs |
| VVL + SyncVal | 0 VUID, 0 `SYNC-HAZARD` on the work queue, on a separate queue, and on the AMD iGPU |
| `--plant-hazard` | detector live: 10 `SYNC-HAZARD-WRITE-AFTER-WRITE` at the VVL default cap, 2,252 uncapped |
| `--plant-stale` (`--separate-queue --gate 8`, 2000 frames) | 0 stale with the epoch wait; 7,788 GPU-readback stale mismatches without it |
| `vkprobe binds` (layers off), 64 / 512 / 4096 pages | scattered 0.40 / 1.93 / 14.96 ms; coalesced x16 0.19 / 0.44 / 2.53 ms |
| AMD RDNA2 iGPU (`00000000130000000000000000000000`) | 1,781 tx, 182,211 reads, 0 wrong |

Codex review: all 5 P1/P2 synchronisation findings fixed and tested: dedicated bind timeline with monotonic bind
chaining; alias-source in-flight lock with a fresh `last_writer`; slab-bounds and empty-range validation;
`TxId(u64)`; atomic `publish`.

## 4. Slice 2 entry state
- **`biscuit-bind`**: 9-line stub (`#![forbid(unsafe_code)]`, no items, no dependencies). RFC section 7 still lists
  `bind` as empty and "nothing may depend on it", so Slice 2 must either live in `gpu`/`frame` or the RFC module tree is amended.
- **`biscuit-gpu`**: `bind.rs` (sparse binder), `caps.rs`, `device.rs`, `memory.rs`. `caps.rs` selects memory
  capabilities only (UMA, direct window, ring, slab size, sparse aliasing, import alignment); it has **no** descriptor-heap,
  push-descriptor or `minUniformBufferOffsetAlignment` selection, and `device.rs` enables no descriptor extension.
  The RFC section 5 rule "constant path chosen once at device creation" is unimplemented.
- **`vkprobe`** is the only place these are probed: `report`/`parse` print `VK_EXT_descriptor_heap`, `descriptorHeap`,
  `maxPushDataSize`, descriptor sizes, `VK_NV_push_constant_bank`, `VK_KHR_push_descriptor`, and the E6 limits.
  No constant-offset microbenchmark exists.
- **Measured RTX 5070 caps** (RFC section 3, E2/E6 [M]): `VK_EXT_descriptor_heap` present, `descriptorHeap` true;
  `maxPushDataSize` 256 B (32 push addresses); buffer/image/sampler descriptor 16/32/32 B; heap limits 32 MiB resource,
  128 KiB sampler; `minUniformBufferOffsetAlignment` 64, `minStorageBufferOffsetAlignment` 16. A 16-byte guest
  base is not expressible as a UBO and is expressible as an SSBO. The 16-byte-base microbenchmark is still open. Not yet
  recorded: `VK_KHR_push_descriptor`/`maxPushDescriptors` value and iGPU descriptor caps (rerun `vkprobe report --device N`).

## 5. Carry-over invariants (spec 06)
- **I3**: every later submission waits for `required_epoch(page)`. The Slice 2 encoder must merge `required_epoch` for
  **every page a draw or dispatch touches**, including pages reached through constant-buffer bases.
- **I10**: after `publish`, alias records are independent; a write through one alias page is not seen on the others.
  The encoder must either synchronise cross-alias writes at slot level or reject unsynchronised writes through two
  aliases of one slot.
- Nothing in the submit path may wait (I9); the bind timeline is signalled only by `SparseBinder`.
