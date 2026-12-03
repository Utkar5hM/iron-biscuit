# Spec 19: Slice 7 contract: thread-direct `d3d12_xs`, descriptors, placement and multi-queue submission (Stage 7A, frozen for 7B)

Locks the Slice 7 surface (RFC §14 row 7; roadmap §4.2 and §4.3 row 7; spec 18 §7) so three 7B workers build disjoint files against matching interfaces. Baseline `7d5980d`. Gate 6 owner approval was relayed by the Stage 7A orchestrator on 2026-12-03; spec 18 and the README still read "awaiting sign-off" and need the owner's record. Where the roadmap and this note disagree, this note wins. Nothing here is implemented; every number is a budget.
Provenance: **[A]** Vulkan 1.4 specification and `VK_EXT_descriptor_heap`; Microsoft MIT `DirectX-Headers` (vtable order, structs, IIDs, HRESULTs), `DirectX-Specs` (resource binding, tight alignment) and Learn pages; `DirectXShaderCompiler` open source (`DxilContainer.h` framing, `RTS0` serialized root signature); MSVC x64 calling convention; Microsoft MIT `Xbox-GDK-Samples` @ `b1e77b6` as source-level evidence only. **[B]** none new. **[M]** our harnesses. Recon input: `%TEMP%\iron-biscuit-slice7-recon.md` (Codex, read 2026-12-03, incorporated in §2, §3, §4, §6).

## 1. Ownership, DAG and rules (Stage 7B)
| Worker | Owns | Never touches |
|---|---|---|
| A Frontend / descriptor | `crates/d3d12/src/{com, device, queue, list, resource, heap, pso, rts0, dxbc}.rs`; `crates/frame/src/slots.rs`; `crates/gpu/src/{heap, pipeline, l2}.rs`, new `crates/gpu/src/compute.rs`; new `docs/specs/20-d3d12-abi-table.md` | B and C files |
| B Frame / QFOT | `crates/frame/src/{record, track, lib}.rs`, `track/tests.rs`; `crates/mem/src/{alias, timeline}.rs`; `crates/gpu/src/{lib, submit, transfer, device, memory, staging, caps, image_caps}.rs`, new `crates/gpu/src/{exec, qfot}.rs` | A and C files, `crates/os` |
| C DAG / inspect / diagnostics | `crates/d3d12/{Cargo.toml, src/lib.rs, src/diag.rs, src/trap.rs}`; `xtask/src/dag.rs`; `tools/biscuit-inspect` (moved out of `crates/svc/src/bin`), `crates/svc/Cargo.toml`; `THIRD_PARTY.md`, `THIRD_PARTY_NOTICES` | everything else |
- Merge order C (crate skeleton, DAG row, module list), B, A. `lib.rs` module lists are fixed here: `biscuit-d3d12` declares exactly the modules above; `biscuit-gpu` gains `compute`, `exec`, `qfot` (B adds all three `pub mod` lines). A signature change is an amendment to this note first.
- **DAG.** New Level 2 crate `biscuit-d3d12` -> `biscuit-mem`, `biscuit-frame`, `biscuit-gpu`, `biscuit-lift`, `biscuit-os` (`biscuit-stream` joins in Slice 8, not now). `dag.rs` `ALLOWED` gains that row (11 rows). `biscuit-svc` and `biscuit-d3d12` never depend on each other; `biscuit-gpu` never names an `os` type; `biscuit-lift` never sees a container; `crates/bind` stays empty (0 diff). No `biscuit-run` yet.
- **Inspect.** `biscuit-inspect` becomes `tools/biscuit-inspect` (same bin name and exit codes) and composes `biscuit_svc::registry` with `biscuit_d3d12::register(&mut Registry)`.
- No new third-party crate. Workspace lints apply; `unsafe` only with `// SAFETY:`. Test hooks sit behind `fault-injection`. Fail closed: a typed error, an `HRESULT` or a counted trap, never a guess or a pretended success. Unit tests: regressions only (§8 Q5, §5 R4).
- **Mentorship gate.** No 7B code before the owner walk-through of: record arena and segment cuts (§5), execute-time merge and the observer mask (§8), QFOT pairing (§8), descriptor identity writes (§6); the owner chooses who writes each core.

## 2. Clean-room lock
- **L1** Binary layouts come only from MIT `DirectX-Headers` (pin recorded by C in `THIRD_PARTY.md`). A's first deliverable is spec 20: slot indices, struct layouts and IIDs of the §3 surface, distilled from that pin; code is written from spec 20.
- **L2** Console-only names seen in the MIT samples (`D3D12XboxCreateDevice`, `PresentX`, frame tokens) are source-level evidence. Their slot indices, struct layouts, IIDs, ordinals, plane limits and composition rules are unverified and are not harvested. Slice 7 makes no binary claim for them; such deltas may only arrive later as `crates/bind` profile data from a public [A] source.
- **L3** Unverified and therefore unclaimed: a 16-byte console CBV minimum, console partial-dispatch entry points or lane masks, a console pipeline with no root signature object or blob, the console native-code container part. GDK headers, retail binaries and NDA material are never read or requested.
- **L4** The third-party runtimes of spec 18 §3 stay architectural reference only; nothing is copied.

## 3. COM ABI (C1 to C6)
- **C1 Entry.** Flat export `d3d12_xs.dll!D3D12CreateDevice(adapter, level, riid, out)` with the PC signature [A]; `adapter` must be null. No other flat export.
- **C2 Objects.** `#[repr(C)]`: vtable pointer first, then an atomic reference count. Vtables are `static`, in header declaration order, parent interfaces first [A]. `QueryInterface` answers only the IIDs of the object's own chain, else `E_NOINTERFACE`. `Release` to zero defers destruction of GPU state until the `RetireAt` of its last use completes (a poll, never a wait).
- **C3 Evidenced surface** (implemented; each is needed by guest2 and used in the MIT samples):
  - `ID3D12Object::SetName` (accepted, ignored).
  - `ID3D12Device`: `CreateCommandQueue`, `CreateCommandAllocator`, `CreateCommandList`, `CreateGraphicsPipelineState`, `CreateComputePipelineState`, `CreateRootSignature`, `CreateDescriptorHeap`, `GetDescriptorHandleIncrementSize`, `CreateConstantBufferView`, `CreateShaderResourceView`, `CreateUnorderedAccessView`, `CreateRenderTargetView`, `CreateDepthStencilView`, `CreateSampler`, `CopyDescriptorsSimple`, `CreateCommittedResource`, `CreateFence`.
  - `ID3D12CommandQueue`: `ExecuteCommandLists`, `Signal`, `Wait`. `ID3D12CommandAllocator`: `Reset`. `ID3D12Fence`: `GetCompletedValue`, `SetEventOnCompletion`, `Signal`. `ID3D12Resource`: `Map`, `Unmap`, `GetGPUVirtualAddress`. `ID3D12DescriptorHeap`: `GetCPUDescriptorHandleForHeapStart`, `GetGPUDescriptorHandleForHeapStart`.
  - `ID3D12GraphicsCommandList`: `Close`, `Reset`, `SetPipelineState`, `ResourceBarrier`, `SetDescriptorHeaps`, `Set{Graphics,Compute}RootSignature`, `Set{Graphics,Compute}RootDescriptorTable`, `Set{Graphics,Compute}Root32BitConstants`, `Set{Graphics,Compute}RootConstantBufferView`, `Set{Graphics,Compute}RootShaderResourceView`, `Set{Graphics,Compute}RootUnorderedAccessView`, `IASetPrimitiveTopology`, `IASetIndexBuffer`, `IASetVertexBuffers`, `RSSetViewports`, `RSSetScissorRects`, `OMSetRenderTargets`, `ClearRenderTargetView`, `ClearDepthStencilView`, `DrawInstanced`, `DrawIndexedInstanced`, `Dispatch`, `CopyBufferRegion`, `CopyTextureRegion`.
- **C4 Every other slot** of those interfaces points to its own counting trap thunk (`trap.rs`): it records `(interface, slot)` in a `TrapRecord` and ends the process with `TRAP_EXIT`, as spec 17 §4.4. Never a silent `E_NOTIMPL`.
- **C5 Aggregate returns.** Methods returning a struct by value take the hidden return pointer after `this` [A MSVC member-function rule]; spec 20 confirms each against the pinned C vtable declarations before any is coded.
- **C6 Present** is not a COM slot in Slice 7 (L2). The frontend exposes `biscuit_d3d12::present(queue, planes: &[Plane])`; guest2 reaches it through one `HostTable` function pointer. `planes` holds 1 or 2 entries with one resource each [A sample shape]: plane 0 is copied to the swapchain image (8-bit RGBA or BGRA UNORM / sRGB of equal extent, else a typed refusal); plane 1 is validated, dropped and counted (`planes_dropped`). No HDR conversion, no overlay.
- Fences: `Signal(fence, v)` binds `v` to the queue's last submitted `Point`; `GetCompletedValue` polls timelines; `SetEventOnCompletion` waits on a `biscuit-os` helper thread, never under the execute lock; `Queue::Wait(fence, v)` adds a GPU wait to that queue's next submission and needs `v` already bound, else `E_INVALIDARG` (wait-before-signal is deferred).

## 4. Shader container and root signature (S1 to S6)
- **S1 Framing [A].** `DXBC` container: 4-byte tag, 16-byte digest, `u16` major, `u16` minor, `u32` total size, `u32` part count, `u32` part offsets; each part is a 4-byte tag and a `u32` size. Every read is bounds-checked with checked arithmetic; offsets must be ascending and inside `total size`; at most 64 parts. The digest is not verified and never trusted.
- **S2 Parts.** `RTS0` (root signature 1.0 and 1.1) and exactly one code part `IBS7` are consumed. `DXIL`, `SHEX` and `SHDR` are `Unsupported(tag)`: no PC bytecode translation. No `IBS7`: `NoCode`. Unknown tags are skipped.
- **S3 `IBS7`** is our fixture part (L3: not a console format): `u32` version 1, stage, wave size (32 or 64), binding-map length, code word count; then the binding map; then GFX1030 code words authored as text in `tools/guests` and assembled with `llvm-mc` like the oracle corpus. Each binding-map entry: set-0 binding, `DescKind`, root parameter index, offset in that parameter's range, and `declared_bytes` for root views. Vertex buffer slots are entries of kind buffer address.
- **S4 Root signature source [A PC].** The explicit `pRootSignature`, else the `RTS0` part of a stage blob; neither: `E_INVALIDARG`. Mesh and amplification pipeline streams are refused typed until Slice 9. A stage naming a root parameter the signature lacks: `E_INVALIDARG`.
- **S5 Root layout.** Fixed at `CreateRootSignature`: root constants take `4 * n` bytes, a table 4 bytes (heap index), a root view `HEAP_PUSH_BYTES` (address plus block index) or 8 (BDA path). The total must fit `max_push_data` (heap path) or `max_push_constants`; else a typed failure. Static samplers intern into `EmbeddedSamplers`.
- **S6 Sizes.** Root CBV / SRV / UAV carry a GPU VA and no size [A PC]: the recorded range is `[va, va + declared_bytes)`, clipped to the mapped view. Root CBV bases need only `CBV_ALIGN` (16, spec 08; `cbv::rebase`). Table CBVs require the PC rule: VA and size multiples of 256 [A PC], else `E_INVALIDARG`. guest2 uses 256-byte strides plus one 16-aligned root base.

## 5. Thread-direct recording (R1 to R6)
- **R1 Arena.** A command allocator owns one `VkCommandPool` (its queue's family) and a preallocated arena: `RecordList` item and run storage, segment table, table-reference log, image-touch log. Capacities are fixed at `CreateCommandAllocator` (defaults 16,384 items, 65,536 runs). `RecordList::with_capacity` replaces growth: between `Reset` and `Close` the warm path performs no heap allocation, takes no lock and writes no shared state. Overflow poisons the list: `Close` returns `E_OUTOFMEMORY`, counted `record_overflow`.
- **R2 Direct.** Each call records its Vulkan command into the list's current `VkCommandBuffer` at call time; there is no intermediate command stream and no replay. One allocator is used by one thread at a time [A PC rule]; the runtime adds no lock.
- **R3 Shared reads only**, all lock-free: `biscuit_mem::AliasBitmap::any_aliased` (new range read of `ALIASED`), `biscuit_frame::record::AliasBitmap::any_in` (hazard bits, owner-fed at boundaries), `PipelineCompiler::poll`, immutable resource and heap fields. A run is tagged aliased when either bitmap says so.
- **R4 Segments.** A list is a sequence of segments (one command buffer each). A command whose runs are tagged aliased cuts a segment before it (dynamic rendering ends with store and resumes with load). The execute-time merge may place its barrier, publish and QFOT glue only between segments. A barrier the merge asks for at a command that is not a segment head (an alias published after recording) is hoisted to the segment head when the earlier access lies outside the segment; otherwise the command list is refused and counted (`late_alias_refused`, gate value 0). One unit regression covers hoist and refusal.
- **R5 Guest barriers.** `ResourceBarrier` records `RecordList::barrier()` and, without `unified_layouts`, the layout change from the guest's own `StateBefore` / `StateAfter`. No layout is guessed at record time.
- **R6 Execute lock.** `ExecuteCommandLists`, `present`, `Signal` and `Wait` serialize on one mutex that owns `SlotWriters`, the page table, `Remap` and the `Submitter`s. Recording threads never take it. It is never held across a pipeline compile, a CPU fence wait or a guest callback. Lock order: execute lock, then `Xmem`.

## 6. Descriptors (D1 to D6)
- **D1 Identity.** A shader-visible guest heap maps index `i` to host slot `i` for its whole life: new `GuestSlotTable::identity(guest_len, layout)`, `Sync`, per-index atomic generation, no rename (`renamed` is always `None`). Binding a table pushes its base index: O(1), no table read, any table size, bindless included.
- **D2 Writes** (`Create*View`, `CreateSampler`, `CopyDescriptorsSimple`) translate and store in place, free-threaded for distinct indices [A PC]. A guest write to an index that submitted, uncompleted work dynamically uses is outside the D3D12 contract [A PC]; the runtime neither waits (I9) nor detects it. The rename mode stays for per-descriptor callers and is not used by guest heaps.
- **D3 Fast path** (`BindingCaps::heap` present): tables map with `HEAP_WITH_PUSH_INDEX` (new `DescSource::HeapPushIndex { push_offset, stride }`), root views with `PUSH_ADDRESS` and `cbv::rebase`, root constants as push data. No descriptor set, no pool, no per-draw descriptor write.
- **D4 Fallback** (no heap, or `--no-descriptor-heap`): one set per guest heap with `UPDATE_AFTER_BIND | UPDATE_UNUSED_WHILE_PENDING | PARTIALLY_BOUND` arrays of `guest_len`, written at D2 time; the base index travels in push constants (new `DescSource::SetPushIndex`); root views follow `BindingCaps::path`. A device lacking the indexing features for a requested heap size fails `CreateDescriptorHeap` typed.
- **D5** Both paths give identical pixels (§12). Non-shader-visible heaps (RTV, DSV, staging) are CPU tables of translated records with no host slot.
- **D6 Compute tails [A PC].** `Dispatch(x, y, z)` maps 1:1 to `vkCmdDispatch`; full groups always run; there is no tail-mask entry point. A zero dimension is a no-op; a dimension above 65,535 is `E_INVALIDARG` until Slice 9. guest2 ceil-divides its counts and predicates memory effects on logical bounds with convergent barriers.

## 7. Placement, publish and coherency (P1 to P7)
- **P1 Classes.** `UPLOAD` and `READBACK` committed resources go to **H**; `DEFAULT` goes to **W**. H is one contiguous range of guest section views reserved at open and imported once (`VK_EXT_external_memory_host`); its physical pages are frontend-owned and never mapped anywhere else. H budget: 256 MiB, provisional, [M] at the gate.
- **P2 Direct.** When `MemCaps::direct`, H is not created: everything is W, `Coherency::Direct`, publish is `Nothing`, boundaries carry zero uploads.
- **P3 Staged without H** (no host import, or the budget is spent): `UPLOAD` falls back to W, and every recorded read range of such a resource is published at the execute boundary that submits the reading list (page granular; the bytes are snapshotted at `Execute`). `READBACK` is H only: without H its creation fails `E_OUTOFMEMORY`. Production paths perform zero GPU-to-CPU readbacks.
- **P4 No write tracking.** `GetWriteWatch`, `MEM_WRITE_WATCH`, guard pages and fault handlers stay absent. Raw guest views used directly as GPU VAs keep spec 17 V2: only an explicit `Xmem::publish` makes CPU bytes GPU-visible on a Staged device.
- **P5 Boundary.** Every `ExecuteCommandLists` and `present` opens `Xmem::boundary`: bind batches are staged, sealed and published first, then uploads are copied in glue ahead of the first list. Acks follow spec 17 V1: only after the submit is accepted.
- **P6 Aliased publish.** A publish is per physical page and visible through every alias. Its copy is a write to the slot through the published alias in the submitting batch: later cross-alias uses on the same queue get a barrier, on other queues a wait (§8).
- **P7 GPU address.** `GetGPUVirtualAddress` returns the guest VA. `exec::Core::gpu_addr` translates it lock-free: window rule in W, import base plus offset in H. H accesses bypass `RecordList` (no slot, no epoch, no alias).

## 8. Queues, QFOT and SlotWriters (Q1 to Q6)
- **Q1 Roles.** `DIRECT` uses the main queue; `COMPUTE` uses `dedicated_compute`; `COPY` uses `dedicated_transfer` only when its `min_image_transfer_granularity` is (1, 1, 1). A role with no eligible dedicated family uses `async_queue`, else the main queue. Each role has one `Submitter`, one timeline and one `QueueId` (existing work and bind ids keep their values; at most `MAX_QUEUES` = 8). Guest queues of one type share their role.
- **Q2 Buffers.** When more than one family is in use, the W window, the H import and the staging buffers are created `CONCURRENT` over those families [A]; buffers never take a QFOT. With one family the baseline `EXCLUSIVE` path is unchanged.
- **Q3 Images** stay `EXCLUSIVE` with a tracked owner family. A list on family G touching an image owned by F != G gets a pair: a release barrier in a glue buffer submitted on F's queue (signalling F's timeline) and an acquire barrier in G's glue before the list, with G waiting on that point. Both halves carry the same image, subresource range, `oldLayout`, `newLayout`, `srcQueueFamilyIndex` and `dstQueueFamilyIndex` [A]; `oldLayout == newLayout` (layout changes happen on a queue that supports them, before release or after acquire). Stage masks are ones each queue supports. Swapchain images belong to the main family.
- **Q4 Order.** Cross-queue order is only ever a timeline wait merged into the submission (`Batch::wait`, `submit_with_stages`), never a CPU wait (I9).
- **Q5 Observer mask (baseline defect).** `Batch::finish` deletes another queue's exposed entries (every slot at or below the waited value) once any one queue has waited for them, so with three queues a third queue can use the slot through another alias with no wait. Fix: each exposed entry carries a `waited` bit per `QueueId`; a waiting queue sets only its own bit, and only on entries of slots its submission touched; `foreign_wait(q)` skips entries whose bit `q` is set; an entry leaves when every registered queue has waited, a newer access of its queue replaces it (mask reset), `forget_slot` runs, or (reads only) completion prunes it. `SlotWriters::with_queues(mask)` registers the live queues; with two it behaves as the baseline. One unit regression: A writes, B reads and waits, C reads through a third alias and must wait on A.
- **Q6** `merge_recorded` keeps `WawPolicy::Barrier`; a refused command (`InFlight`, `AliasWriteHazard`) is skipped, counted and fails the gate.

## 9. Pipeline compiles (K1 to K4)
- **K1** `Create{Graphics,Compute}PipelineState` parses (§4), lifts on the calling guest thread (L1 cache), calls `PipelineCompiler::request` and returns without waiting. `compute.rs` adds `ComputeDesc` and `request_compute` on the same engine, slab and L2 file.
- **K2** `SetPipelineState` polls; on `Pending` the recording thread parks in `wait` (`pso_record_waits`). A `Failed` pipeline poisons the list (`Close` fails).
- **K3** The execute path calls only `poll`: no lift, no `vkCreate*`, no `wait`, no L2 save (`execute_compiles` = 0 by construction and by counter).
- **K4** A second run with warm L1 and L2 reports `pso_record_waits` = 0.

## 10. Coordination interfaces (frozen; B exports from `biscuit_gpu::exec`, A consumes)
```rust
pub enum Role { Direct, Compute, Copy }
pub struct CoreDesc { pub h: Option<HRange>, pub roles: [bool; 3], pub descriptor_heap: bool, pub staged: bool }
pub struct HRange { pub guest_va: u64, pub host: *mut u8, pub bytes: u64 }
pub struct Segment { pub cb: vk::CommandBuffer, pub first_item: u32 }
pub struct ImageTouch { pub image: vk::Image, pub range: vk::ImageSubresourceRange, pub layout: vk::ImageLayout, pub stages: vk::PipelineStageFlags2, pub write: bool }
pub struct Recorded<'a> { pub list: &'a RecordList, pub segments: &'a [Segment], pub images: &'a [ImageTouch] }
pub struct Visibility<'a> { pub binds: &'a [Vec<RemapOp>], pub uploads: &'a [UploadRun] }   // UploadRun: page, pages, src
pub struct Executed { pub point: Point, pub binds_acked: usize, pub uploads_acked: usize }
impl Core {
    pub fn open(dev: &Device, desc: CoreDesc) -> Result<Self>;
    pub fn pool(&self, role: Role) -> Result<vk::CommandPool>;            // one per command allocator
    pub fn gpu_addr(&self, guest_va: u64) -> u64;                         // lock-free (P7)
    pub fn hazard_bits(&self) -> &biscuit_frame::record::AliasBitmap;     // lock-free (R3)
    pub fn execute(&self, role: Role, lists: &[Recorded<'_>], vis: Visibility<'_>) -> Result<Executed>;
    pub fn present(&self, plane0: ImageTouch, extent: vk::Extent2D, vis: Visibility<'_>) -> Result<Executed>;
    pub fn completed(&self) -> Result<Completed>;                         // poll
    pub fn stats(&self) -> ExecStats;
}
```
- A never names `SlotWriters`, `Batch`, `Submitter` or a queue family; B never names a COM type. `Core` owns the execute lock (R6).
- C exports `biscuit_d3d12::diag::Stats` (atomics, snapshot by value) and `trap::{thunk_table, TrapRecord}`. Counters: `draws`, `dispatches`, `lists`, `segments`, `glue_barriers`, `foreign_waits`, `qfot_pairs`, `uploads`, `upload_bytes`, `planes_dropped`, `pso_record_waits`, `execute_compiles`, `execute_cpu_waits`, `skipped`, `late_alias_refused`, `record_overflow`, `traps`, `live_objects`.

## 11. Stage 7C: guest harness (separate stage, after 7B merges; zero committed binaries)
- Owns `tools/guests` (new `bins/src/guest2`, fixture ABI additions, `tests/slice7_e2e.rs`) and new `tools/slice7-load`. Touches no crate under `crates/`.
- **guest2** (`no_std`, `raw-dylib`, PE64): imports only `d3d12_xs.dll!D3D12CreateDevice` and `kernelx` names (`biscuit-inspect --deny-trap` clean). Per frame: 4 threads record 4 lists in parallel, each on its own allocator, submitted in reversed order and reused next frame; a `COPY` queue upload of a texture; a `COMPUTE` queue pass writing a root UAV through alias A of a twice-mapped page; a `DIRECT` queue pass drawing depth-tested interpolated indexed geometry that samples the texture and reads the compute result through alias B; a mid-frame upload-heap overwrite between two submissions; one two-plane `present`.
- **slice7-load** modes: `--live` (windowed swapchain, 2,000 frames, zero readbacks); `--offscreen` (120 frames; each read back and compared byte for byte with a twin rendered by plain `biscuit-gpu` calls on one queue from the same lifted SPIR-V); `--validate`; `--no-descriptor-heap`; `--coherency staged`; plants `--plant-slot`, `--plant-drop-publish`, `--plant-alias`. A detected plant prints `PLANT DETECTED` and exits 1.

## 12. Gate 7 exit criteria
| Gate | Requirement |
|---|---|
| Clean room | §2 holds on review: only public [A] ABI, spec 20 traces every slot, struct and IID to the pinned header; no console layout claim; notices and pins updated; `crates/bind` 0 diff |
| Hygiene | `cargo test --workspace` (also with `BISCUIT_REQUIRE_SPIRV_VAL=1`), every lifted module `spirv-val` clean under `vulkan1.3` and `vulkan1.4`, clippy `-D warnings` 0 warnings, `cargo xtask check` 0 errors (11 DAG rows, caps, zero binaries), `biscuit-inspect --deny-trap` clean on `guest2` |
| Vulkan, in order | RTX 5070 first, then the AMD RDNA2 iGPU; release, VVL + SyncVal, implicit layers off, sequential: VUID = 0, SYNC-HAZARD = 0, 0 leaked Vulkan objects, views, placeholders, sections, slots, COM objects (`live_objects` = 0) |
| Pixel parity | `--offscreen`: 120 / 120 frames byte-exact on both machines, on the heap fast path where the device has it and with `--no-descriptor-heap` on both |
| Live present | `--live`: 2,000 / 2,000 frames presented on both machines; `skipped`, `late_alias_refused`, `record_overflow`, `traps`, `execute_compiles`, `execute_cpu_waits` all 0; 0 readbacks |
| Multi-queue | three roles on distinct `QueueId`s; `foreign_waits` > 0 and `glue_barriers` > 0; `qfot_pairs` > 0 wherever a dedicated family is in use, and every pair validates; the Q5 regression passes |
| Coherency | a `--coherency staged` run on both machines; a Direct run with `uploads` = 0 on each machine that selects `MemCaps::direct`; if neither selects it, reported to the owner as a gate gap |
| Planted faults | `--plant-slot`: one trap with the planted `(interface, slot)`, `TRAP_EXIT`; `--plant-drop-publish` (staged): pixel mismatch; `--plant-alias` (omitted cross-alias barrier): SyncVal hazard. Each detected on both machines; each has a clean twin run |
| Regressions | `slice1-load`, `slice2-load` (10 frames), `slice4-load --mode render` (50), `slice5-load` (100), `slice6-load --validate` and its plants, `oracle gfx-diff --validate` 9 / 9: unchanged and clean on both machines |
| Rates | measured and reported per machine with layers off, no frame-rate target: record ns per draw, execute p50 / p99, frames per second, uploads and bytes per frame, every §10 counter. Roadmap row 7 timings are advisory; `pso_record_waits` = 0 on the warm second run |
| Review | three layers, all findings resolved, 0 deferred: Layer 1 Cold Fable, Layer 2 Neon, Layer 3 Codex Gate; then spec 21 handoff and owner sign-off |

## 13. Deferred (only these)
Console profile data for L2 and L3 names; wait-before-signal fences; placed and reserved resources; bundles; `ExecuteIndirect`, mesh and amplification stages, dispatch above 65,535 (Slice 9); `biscuit-stream` in the frontend, `IoRing`, DirectStorage (Slice 8); `biscuit-run`; HDR and multi-plane composition; shader traffic cost of H against the RFC §5 measurements (reported, not gated).
