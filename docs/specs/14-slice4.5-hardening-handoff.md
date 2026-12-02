# Spec 14: Slice 4.5 (Audit Zero) hardening handoff

Records the Slice 4.5 hardening pass over the Slices 1-4 audit (baseline `46eb475`) and the API contracts it changes.
Zero new features. Where specs 06-13 and this note disagree on an API below, this note wins.
Provenance: **[A]** Vulkan 1.4 specification (VUIDs cited inline), AMD RDNA2 ISA; **[B]** Mesa AddrLib (MIT, commit
`027a31c`) as the tiling oracle only; **[M]** our harnesses (`slice1-load`, `slice2-load`, `slice4-load`, `oracle diff`,
`vkprobe`).
Gate: RFC §14 (Gate 3 amendment, proposed). Results of the sequential dual-GPU runs go in §7.

## 1. Scope: every audit item is closed, the §6 sub-items excepted
Slice 4.5 closes **all** of P0-1..P0-5, P1-1..P1-13 and P2-1..P2-5, adds the `xtask check` crate-DAG guardrail and
proposes the RFC §14 Gate 3 amendment. Not closed (deferred to Slice 5, §6): bindless image / sampler dynamic
indexing, FP16 ALU lowering and tessellation-control LDS. §2-§5 give the gpu, xtask and docs contracts; the core
items are:
- **P0** (`mem`, `frame`, `lift`): `PagePool` holds the union of every release (`None` = never released, so a
  `release(NOW)` then `cancel` still parks and is reported by `reclaim_with`); sub-dword GLOBAL refused;
  `v_cvt_*_f32(NaN)` = 0; `setreg` u64 mask; `SlotWriters::forget_slot` fed by `reclaim_with` (`slice2-load` poll).
- **P1-1..P1-5** (`lift`, `isa`): Wave64 graphics scalarized EXEC/VCC; workgroup-uniform barriers; FTZ flush dedup;
  `allow_unrooted_bda` (`WindowRelative`, `DynamicBank` roots, multi-dword V#s); MIMG sample / gather / resinfo,
  float `OpTypeImage`, LDS `read2/write2/swizzle`, `v_fmaak/fmamk`. Implicit-LOD and bias samples are emitted
  outside the EXEC predicate (quad-uniform derivatives) and masked with `OpSelect`; one under a lane-varying branch
  is refused. Unrooted / `DynamicBank` addresses are rebased through the push window record
  (`PushLayout::window_offset`: guest base, host base, bytes, `u64` each; the runtime fills it) with a 4-byte
  alignment and whole-access range check, and refused without one; dynamic V#s honour `OOB_SELECT` 2 / 3 only.
- **P1-6** (`frame`): `RecordList` + `AliasBitmap` recording, `merge_recorded(.., &AliasBitmap)` re-checks each
  run's tag at merge time, `WawPolicy::Barrier`; un-aliased writes and in-flight reads are kept aside and promoted to
  hazards by `SlotWriters::mark_aliased` (called by `refresh`) when their slot gains an alias; un-aliased runs and
  window accesses order each other both ways. `SlotWriters` keeps **own** entries (cleared by the queue's barrier)
  and **exposed** ones (cleared only by another queue's wait then barrier): a barrier never orders another queue.
- **I3 window** (P1-4 consumer): `Batch::draw_window` (a shader that may reach any window page) is refused while a
  remap is open, waits every pending bind epoch (`Remap::max_pending_epoch`), is recorded as a user of every page
  (`PageTable::window_used_at`, merged into every later `Remap::seal`, so no unbind frees a slot under it) and counts
  as an access to every slot through an unknown alias for I10 (`SlotWriters` window entries, per queue).
- **Barrier uniformity**: a variable stored in the region of a non-workgroup-uniform branch (flag or loop counter set
  under a VCC / EXEC / `readfirstlane` branch) is not workgroup-uniform, so `s_barrier` under it is refused.
- **P1-10** placeholder coalescing (`mem::win`); **P1-11** stream part: 8192 px, 4 / 8 / 16 B formats (13),
  chunked regions (a mip tail is one whole chunk), `Streamer::cancel`; **P1-12** frame part: `GuestSlotTable`
  (a slot whose readers all completed is rewritten in place); **P1-9** core `MAX_QUEUES` 8;
  **P1-13** `spirv-val` gating (`BISCUIT_REQUIRE_SPIRV_VAL`).
- **P2-2** `NonPrivatePointer` on bank loads; **P2-3** inline `OperandVec`; **P2-4** heap-ordered `reclaim`,
  non-dominated `next_release`; **P2-5** planted-fault hooks behind the `fault-injection` feature.
`crates/gpu` never hardcodes the queue count: every array is `MAX_QUEUES` long.

## 2. Memory and images (P1-7, P2-1)
- **`alloc::ImageAllocator`**: device-local slab suballocator for plain images. Slabs of `DEFAULT_SLAB` (128 MiB,
  at least `MIN_SLAB` 16 MiB), one list per memory type; the type is the image's `memoryTypeBits` intersected with
  device-local types, host-visible last. Ranges start on `max(alignment, bufferImageGranularity)` and their size is
  rounded to the granularity, so no two resources share a granularity page whatever their tiling [A §12.7].
  First fit over an offset-sorted free list; frees coalesce with both neighbours; a double or foreign free is
  refused. Dedicated allocation when the image is over half a slab or `requiresDedicatedAllocation` is set.
  An emptied slab is freed unless it is the last of its type. 4,096 16 KiB textures fit one slab (unit test);
  `slice4-load --mode alloc` binds 4,200 textures in at most 8 memory objects and checks release under VVL.
- **`ResidentImage`**: `new(dev, desc, sparse)` unchanged (dedicated plain fallback). `new_in(dev, alloc, desc,
  sparse)` places the plain image in a slab; `destroy_in(self, dev, alloc)` returns the range (`destroy` on a
  slab-backed image leaves its range reserved until the allocator is destroyed, never frees slab memory).
- **`TextureSpec`** (`From<TextureDesc>` keeps spec 12 defaults): `usage`, `samples`, `image_type` (2D / 3D via
  `volume(depth)`), `cube`, `mutable_format`. `ResidentImage::new_with_spec(dev, Option<&mut ImageAllocator>, spec)`
  checks the `VkImageCreateInfo` shape rules (3D: one layer, one sample; cube: square, layers % 6; MSAA: one mip,
  no cube; samples exactly one count bit) and the exact shape with `vkGetPhysicalDeviceImageFormatProperties2`, plus
  the enabled features `ImageCaps::image_cube_array` (`CUBE_ARRAY` views) and `shader_storage_image_multisample`
  (MSAA storage); never sparse. `ImageAllocator::bind_image` is `unsafe` (a live, unbound image of `dev`). View type
  follows the shape (`3D`, `CUBE`, `CUBE_ARRAY`, `2D_ARRAY`, `2D`); depth/stencil formats barrier on every aspect
  and view the depth aspect.
- **`BoundBuffer`**: `with_usage` refuses `memory_type >= memoryTypeCount`, usage without `SHADER_DEVICE_ADDRESS`
  and zero size. New fields `coherent`, `atom` (`nonCoherentAtomSize`). `flush(dev, offset, len)` widens to the atom
  and uses `VK_WHOLE_SIZE` when the widened end passes the buffer (VUID-VkMappedMemoryRange-size-01390); no-op on
  coherent memory. **`write` and `flush` are `unsafe fn`**: no pending GPU access and no concurrent host access to
  the range, which for non-coherent memory is the range widened to the atom (the flush covers it whole).
  `StagingBuffer::write_span` / `flush_span` are `unsafe` alike; spans aligned to `span_align` own their widening.

## 3. Barriers, queues and binds (P1-8, P1-9)
- **Sampling stages**: `transfer::SAMPLE_STAGES = VERTEX_SHADER | FRAGMENT_SHADER | COMPUTE_SHADER` is the default
  consumer of `barrier_image_init`, `barrier_image_prep` (after sampling) and `barrier_copy_to_sample`. These stages
  exist on every main-family queue and need no mesh or tessellation feature. `*_for` variants take the stages
  (`COMPUTE_SHADER` alone on a compute-only queue; add `MESH_SHADER_EXT` for mesh pipelines); empty stages mean
  `NONE / NONE`.
- **`Submitter`**: `with_queue(dev, queue, queue_id)` (any queue; `new` = work queue), `queue()`,
  `submit_with_stages(cbs, waits, &[(QueueId, PipelineStageFlags2)], signal)` (unlisted timelines wait at
  `ALL_COMMANDS`). `submit` now takes `&mut self`. Zero heap allocation per submit after warm-up: waits in a
  `[_; MAX_QUEUES]` array, command-buffer infos in a reused scratch vector. `slice4-load` now submits through two
  `Submitter`s (`MAIN` on the work queue, `AUX` on the async queue) instead of its own `vkQueueSubmit2`.
- **`SparseBinder` chaining**: the binder tracks `last_bind` and every bind (`BindQueue::enqueue` and `bind_image`)
  waits `Point { bind_timeline, last_bind }` merged into the caller's waits; a signal not above `last_bind` is
  refused, and so is a wait on the bind timeline at or above the signal (a self-deadlock of the chain). One binder
  per bind timeline. `slice4-load` dropped its manual `IBIND` chaining.
- **`Device`**: `dedicated_compute` / `dedicated_transfer: Option<(family, queue)>` open queue 0 of the first
  compute-only / transfer-only family when one exists. `queue`, `bind_queue` and `async_queue` stay on the main
  family. Nothing submits on the dedicated queues yet: exclusive resources used there need queue-family ownership
  transfers (Slice 7 contract).

## 4. Detile, heaps and push data (P1-11 gpu part, P1-12 gpu part)
- **`detile.comp`**: explicit dispatch on `bpe_log2`: 4/3/2 copy 16/8/4 B; 1 and 0 (2 B / 1 B) read the source dword
  and replace only the element's bits of the destination dword with `atomicAnd` + `atomicOr` (core 32-bit storage
  atomics, so no `storageBuffer8/16BitAccess` dependency); any other value writes nothing (fail closed, was a 4 B
  write). Elements are naturally aligned (the swizzle starts at bit `bpe_log2`), so none straddles a dword.
  `detile.comp.spv` rebuilt by `cargo xtask shaders`; `spirv-val` vulkan1.3 + vulkan1.4 clean. Widening the stream
  formats to 1 B / 2 B (`tile.rs`) stays in Slice 8. 1 B / 2 B dispatches go through `record_dispatch_subdword`
  only, which refuses spans that are not dword-padded or miss the padded footprint (`subdword_footprint`).
- **`DescriptorHeaps`** is `Send + Sync`: `write_*` take `&self` and touch only one descriptor-sized range;
  concurrent writes to disjoint slots are allowed, the same slot from two threads is excluded by each method's
  `unsafe` contract. `set_embedded` refuses an info with a `p_next` chain.
- **`ConstantBinder`**: `set_bank_base(dev, base)` moves the constant banks above a larger root region (multiple of 8,
  at least `CONSTANT_PUSH_OFFSET`); `push_raw(cb, offset, data, target)` writes root words on the path's mechanism
  (`vkCmdPushDataEXT` or `vkCmdPushConstants`), 4-byte aligned, inside the budget, never overlapping the banks.
  `bank_base()` and `push_budget()` report the layout. Defaults are unchanged.

## 5. Naming, docs and guardrails (P2-5 gpu/docs part, xtask DAG)
- `crates/gpu/src/slice4.rs` -> `image_caps.rs`, `Slice4Caps` -> `ImageCaps`, `Device::slice4` -> `Device::image_caps`.
  Clean rename (no alias): `tools/oracle` never imported it; `vkprobe` and `biscuit-gpu` updated.
- `README.md`: `biscuit-mem` is not `forbid(unsafe_code)`: `win.rs` calls Win32 placeholder APIs; its bookkeeping
  modules (`page`, `policy`, `pool`, `remap`, `ring`, `timeline`) use no `unsafe`.
- `cargo xtask check` parses every `crates/*/Cargo.toml` (all dependency tables, target-specific and
  `[dependencies.<name>]` forms; `package` renames and `workspace = true` entries resolved through the root
  `[workspace.dependencies]`) and errors on a forbidden edge: `isa`, `mem` none; `lift` -> `isa`;
  `frame`, `stream` -> `mem`; `gpu` -> `mem`, `frame`; `bind` no dependency at all; no crate depends on `bind`,
  `tools/*` or `xtask`. Each error names the manifest, the edge (`a` -> `b`) and the rule it breaks.

## 6. Deferred sub-items (only these)
- **Slice 5:** `VINTRP`, `EXP`, `Vop3p`, `Dpp8`, MIMG `A16`, cube sampling (face-relative coordinates),
  `OpImageFetch` on sampled-only formats, bindless image / sampler dynamic indexing (non-uniform descriptor indices
  into the heaps), FP16 ALU lowering, and tessellation-control LDS (patch-shared memory).
- **Slice 7:** submissions on the dedicated compute / transfer queues with queue-family ownership transfers (QFOT).
- **Slice 8:** AddrLib-derived swizzle tables for 1 B / 2 B elements, 3D and MSAA surfaces.

## 7. Dual-GPU gate results
Runs: release, `VK_LOADER_LAYERS_DISABLE=~implicit~`, VVL + SyncVal, RTX 5070 then AMD RDNA2 iGPU (sequential).

| Check | RTX 5070 | AMD iGPU |
|---|---|---|
| `cargo test --workspace` (no `spirv-val`, unset require) | PASS (`audit` 7/7; fails with `REQUIRE=1`) | PASS (host CPU) |
| `cargo test --workspace` with `BISCUIT_REQUIRE_SPIRV_VAL=1` | PASS (29 suites, 0 failed) | PASS (host CPU) |
| `cargo clippy --all-targets -- -D warnings` / `cargo xtask check` | PASS (0 warnings, 0 DAG/lint errors) | PASS (host CPU) |
| `slice1-load --frames 10` (VVL) | PASS (0 wrong reads, leak false) | PASS (0 wrong reads, leak false) |
| `slice2-load --frames 10` (VVL) | PASS (pool/heap drained, no leak) | PASS (pool/heap drained, no leak) |
| `slice4-load --mode parity --validate` | PASS (756 surf, 0 mismatch, VUID=0/SYNC=0) | PASS (756 surf, 0 mismatch, VUID=0/SYNC=0) |
| `slice4-load --mode alloc --validate` | PASS (4200 tex in 1 mem obj, VUID=0/SYNC=0) | PASS (4200 tex in 1 mem obj, VUID=0/SYNC=0) |
| `slice4-load --mode render --frames 2000 --validate` (+ async RTX) | PASS (sync+async, 0 bad, VUID=0/SYNC=0) | PASS (2000 fr, 0 bad, VUID=0/SYNC=0) |
| Planted faults (transfer-hazard, staging-reuse, bad-swizzle) | PASS (3/3 tripped/detected) | PASS (3/3 tripped/detected) |
| `oracle diff --wave both --validate` (25 cases incl. 4 new) | PASS (20 exact, 3 nan, 2 host-div, 0 fail) | PASS (25/25 bit-exact, VUID=0/SYNC=0) |
| Slices 1-4 timing baselines (instgen lift p50/p99, n=200) | 543.5 / 673.7 us (no regression) | 544.0 / 884.9 us (no regression) |

AddrLib sweep (CPU, [B] Mesa `027a31c`, Navi21 rev 0x28, `addrlib-oracle --sweep-slice4`, 13 formats, dims up to
8192): 97,500 layout surfaces, 46,638 address surfaces, 4,683,073,838 addresses, 0 mismatches: PASS.

Sign-off: Gate 4.5 technical checks PASS; awaiting owner sign-off before Slice 5.
