# 03 – NVIDIA / Vulkan 1.4 binding & sparse-memory rules (research note, pre-Gate-2)

Sources (read-only, nothing executed): **VD** = KhronosGroup/Vulkan-Docs @d4e43a0 (2026-11-25; CC-BY-4.0);
**MESA** = Mesa @7450d24 (MIT); **VKD** = vkd3d-proton @020fc94 `libs/vkd3d/` (LGPL-2.1, ideas only).
**V** = VERIFIED: read in the source named. **U** = UNVERIFIED: inferred, or a number I could not get from a primary source.
vulkan.gpuinfo.org report tables are drawn by JavaScript and did not load through WebFetch, so **every NVIDIA-Windows
number below marked U must be confirmed with `vulkaninfo` on the RTX 5070** (see the list at the end).

## A. Why vkd3d-proton keeps raw-address constant buffers (CBVs) off on NVIDIA
- V: VKD `state.c:7803-7811`: "CBV's really require push descriptors on NVIDIA and Qualcomm to get maximum performance.
  The difference in performance is profound (~15% in some cases). On ACO, BDA with NonWritable can be promoted directly
  to scalar loads". `RAW_VA_ROOT_DESCRIPTOR_CBV` is set unless vendorID is NVIDIA or Qualcomm, or `FORCE_RAW_VA_CBV` is set.
  On NVIDIA it also moves static-table CBVs into push descriptors (`HOIST_STATIC_TABLE_CBV`, `state.c:7813-7820`).
  The 15% figure is a code comment. The clone is shallow, so the originating commit was not found (U).
- V: **Exception: the descriptor-heap path.** When VK_EXT_descriptor_heap is active, VKD sets `RAW_VA_ROOT_DESCRIPTOR_CBV`
  for *every* vendor (`state.c:8122-8123`). Root CBVs then stay UBO-typed bindings mapped to
  `VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT`, filled per draw with `vkCmdPushDataEXT`
  (`state.c:1330-1348`; `command.c:8176-8185`). The driver knows the binding is a uniform buffer and only the base
  address is late-bound.
- How NVIDIA hardware serves the two cases, per the open-source NVIDIA driver (NVK) and its compiler (NAK):
  - V: UBO loads go to **constant banks**. NVK lowers `load_ubo` to `ldc_nv`, which addresses a bound cbuf slot by index,
    or to `ldcx_nv`, which uses a 64-bit bindless cbuf handle (`MESA src/nouveau/vulkan/nvk_shader.c:265-288`).
    NAK turns `ldc_nv` with a constant offset into a direct `c[bank][off]` source operand, and otherwise emits `OpLdc`
    (`compiler/nak/from_nir.rs:3596-3650`; `CBuf::{Binding,BindlessSSA,BindlessUGPR}` at `nak/ir.rs:525-529`).
    Bound slots are limited to 16 per graphics stage and 8 per compute stage (`nvk_nir_lower_descriptors.c:444-450`).
    Each cbuf is at most 64 KiB (`nvk_private.h:39`). The bindless handle must be uniform; non-uniform `ldcx` is lowered
    to global loads (`compiler/nak_nir_lower_non_uniform_ldcx.c:17-30`).
  - V: BDA loads (`load_global[_constant]`) become `load_global_nv` and then a global `OpLd` (LDG), with
    `MemOrder::Constant` when the load can be reordered (`compiler/nak_nir.c:1247-1252,1329-1331`;
    `nak/from_nir.rs:3362-3383`). I found no pass that promotes a global or BDA load to `ldc`
    (grep for promote/global→ldc in `src/nouveau/compiler` returned nothing).
  - V: NVIDIA's own VK_NV_push_constant_bank (vk.xml:31120, vendor extension, not Khronos-ratified) lets the application
    choose the "hardware bank into which data is pushed" (VD `chapters/descriptorheaps.adoc:1121-1160`). This is
    public, vendor-authored confirmation that the constant-bank model exists.
  - U: proprietary-driver behaviour such as "c[] reads use a dedicated constant cache and the uniform datapath, while LDG
    goes through L1/tex" comes from community knowledge. I found no public NVIDIA document that states it.
- V: AMD contrast. RADV runs `ac_nir_flag_smem_for_loads` (`MESA src/amd/vulkan/radv_shader.c:2890`). It tags
  `load_global[_constant]`/`load_ssbo` as SMEM when the result is **non-divergent** and either reorderable or
  `NON_WRITEABLE && !VOLATILE` (`src/amd/common/nir/ac_nir_lower_mem_access_bit_sizes.c:~55-89`). ACO then emits
  `s_load` (`compiler/instruction_selection/aco_select_nir_intrinsics.cpp:2437-2444`).
- **Consequence for us (inference, U until measured):** on NVIDIA, a guest constant buffer read through a
  PhysicalStorageBuffer pointer runs as LDG per access. It does not get c[] operands folded into ALU instructions.
  Per-draw constants should reach the shader as a *UBO-typed binding*: a push descriptor, or a descriptor-heap
  PUSH_ADDRESS UBO mapping. A raw BDA pointer is fine on AMD.

## B. Binding a 16-byte-aligned guest constant buffer (guest guarantees only 16 B)
| Path | How the CB is expressed | Alignment rule | Per-draw CPU | NVIDIA notes |
|---|---|---|---|---|
| a) BDA in push constants | `uint64` in push constants → `PhysicalStorageBuffer` block | V: every physical-pointer load needs an `Aligned` operand that is a multiple of the largest scalar (`VUID-StandaloneSpirv-PhysicalStorageBuffer64-04708/06314`). The pointer "must be at least as aligned as … Aligned" (`VUID-RuntimeSpirv-PhysicalStorageBuffer64-06315`, VD `appendices/spirvenv.adoc:756-772,1611-1614`). `Aligned 16` + 16-B base is legal | Lowest: one `vkCmdPushConstants` of 8·N bytes | LDG path (see A) |
| b) Push descriptor UBO (KHR_push_descriptor, core 1.4: vk.xml:23049 `promotedto=VK_VERSION_1_4`) | `VkDescriptorBufferInfo{buffer, offset, range}` | `offset` must be a multiple of `minUniformBufferOffsetAlignment` (spec max 256, VD `limits.adoc:7031`). `range` ≤ `maxUniformBufferRange` (≥65536 for 1.4/roadmap-2022, `limits.adoc:6887-6888`) | VA→(buffer, offset) lookup plus a `vkCmdPushDescriptorSet` per dirty set | U: NVIDIA proprietary driver reports 64 (NVK: 64 for Turing+, `nvk_physical_device.h:63-66`; gpuinfo-Windows histogram: 64 is the most common value, 2119 reports). Max range 65536 (NVK `nvk_physical_device.c:906`). **A 16-B guest base is not expressible** |
| b') Push descriptor SSBO | Same, `STORAGE_BUFFER` | `minStorageBufferOffsetAlignment` (NVK 16, `nvk_instance.h:29-31`; VKD enables raw SSBO only when ≤16, `state.c:7771`) | Same as b | Expressible at 16 B, but the shader reads an SSBO → LDG, so no constant-bank benefit (U) |
| c) VK_EXT_descriptor_buffer (vk.xml:27041, **deprecatedby="VK_EXT_descriptor_heap"**) | `VkDescriptorAddressInfoEXT` → `vkGetDescriptorEXT` | UBO address "must be aligned to minUniformBufferOffsetAlignment" (`VUID-VkDescriptorGetInfoEXT-type-12265`). Buffer binding address must be a multiple of `descriptorBufferOffsetAlignment` (`VUID-VkDescriptorBufferBindingInfoEXT-address-08057`, max 256) | Write descriptor bytes into a ring, then `vkCmdSetDescriptorBufferOffsetsEXT` | Same 64-B UBO wall. NVK's `uniformBufferDescriptorSize` = 16 B (`nvk_physical_device.c:1207`). NVIDIA proprietary sizes are U |
| d) VK_EXT_descriptor_heap (vk.xml:23864, `ratified="vulkan"`, **not provisional**, requires 1.4 or KHR deps) | UBO binding mapped to `PUSH_ADDRESS` (8-B VA in push data) or `PUSH_DATA` (inline, ≤`maxPushDataSize` ≥256, `limits.adoc:7564`), or a heap descriptor | Push-data offset/size multiple of 4 (`VUID-VkPushDataInfoEXT-offset-11418`, `-data-11419`). `pushAddressOffset` multiple of 8 (`VUID-VkDescriptorSetAndBindingMappingEXT-source-11247`). **No address-alignment VUID found for PUSH_ADDRESS** (grep "align" in `descriptorheaps.adoc`). Heap UBO descriptors still need `minUniformBufferOffsetAlignment` (`VUID-VkResourceDescriptorInfoEXT-type-12350`, `VUID-VkDescriptorMappingSourceHeapDataEXT-heapOffset-11263`) | One `vkCmdPushDataEXT` of 8·N B: same cost as (a) | V: NVIDIA developer driver page lists EXT_descriptor_heap and NV_push_constant_bank as added 2026-01-23 (Win 582.30). The NVIDIA blog (2026-06-25) says "Driver 610 or later". U: whether a 16-B-aligned PUSH_ADDRESS UBO stays on the c[] path. NVK's Hopper+ bindless cbuf handle stores `addr>>6` (`nvk_descriptor_types.h:150-171`), which suggests 64-B hardware granularity and a possible driver fallback |
- Notes on (a) and (d). Push-address mappings get no robustness: "must not be accessed out of bounds" (VD
  `descriptorheaps.adoc:1356-1361`). vkd3d uses descriptor heaps (VKD `device.c:145`, opt-out `no_descriptor_heap`).
  D3D12 CBVs are 256-B placed, so vkd3d never had to handle 16-B bases.
- V: VK_KHR_unified_image_layouts (vk.xml:30347, ratified) "remov[es] the need for image layout transitions in most cases…
  `VK_IMAGE_LAYOUT_GENERAL` everywhere possible is just as efficient" (VD `appendices/VK_KHR_unified_image_layouts.adoc:42-45`).
  NVIDIA lists it from Win 573.38 (developer driver page). VKD enables it (`device.c:94`).
- **Ranked recommendation for the RTX 5070** (U until the benchmark below is run):
  1. **(d) descriptor heap, PUSH_ADDRESS UBO.** CPU cost matches raw BDA, and the driver still sees a UBO. 16-B bases are
     spec-legal.
  2. **(b) with re-basing.** Bind a 64-B-aligned base `floor64(va)` and pass `va & 48` as a push-constant offset that
     the recompiler adds to every c[] index. Legal everywhere, and the data stays in constant banks.
  3. **(a) raw BDA.** Use it on AMD/RADV (SMEM), and as the fallback everywhere.
  4. **(c) descriptor buffer.** Deprecated, and has the same 64-B wall as (b).
- **Deciding microbenchmark (zero game files):** one vertex+pixel pipeline in which each shader does K∈{4,16,64}
  `vec4` reads from a CB at dynamic indices plus constant indices. Run 10k draws/frame (small triangles, and also
  full-screen quads), each draw with a fresh CB at a 16-B-aligned base `va = 64·i + {0,16,32,48}`. Variants: a, b(rebased),
  b'(SSBO), d(PUSH_ADDRESS), d(PUSH_DATA inline ≤256 B). Measure GPU ms (timestamp queries) and CPU record µs/draw
  (Tracy), and inspect SASS for LDC vs LDG in Nsight Graphics shader view. Pick the winner on GPU ms at K=16. The
  `va & 63 ≠ 0` cases decide whether (d) is safe without re-basing.

## C. Sparse buffer + mapped device-local memory + BDA: normative rules
1. **HOST_VISIBLE memory on a sparse buffer.** V: the guarantee that `memoryTypeBits` contains a HOST_VISIBLE|COHERENT
   type applies only to buffers "not created with … SPARSE_BINDING_BIT" (VD `resources.adoc:10618-10631`). No rule
   forbids host-visible types either. The bind rules are `VUID-VkSparseMemoryBind-memory-01096` (memory and offset
   "must match the memory requirements", i.e. the type bit must be in `memoryTypeBits`), `-01097` (no
   LAZILY_ALLOCATED), and `-resourceOffset-09491` (resourceOffset/memoryOffset/size are multiples of
   `VkMemoryRequirements::alignment`) (`sparsemem.adoc:1453-1483`). Mapping: `vkMapMemory` requires only a HOST_VISIBLE
   type and that the memory is not already mapped (`VUID-vkMapMemory-memory-00682/00678`, `memory.adoc:5129-5141`).
   Nothing forbids mapping memory that is bound to a sparse resource. **So DL|HV is legal if and only if the driver puts
   that type in the sparse buffer's `memoryTypeBits`. Query this at runtime.** U: whether NVIDIA-Windows does. A dedicated
   allocation cannot target a sparse buffer (`VUID-VkMemoryDedicatedAllocateInfo-buffer-01436`).
2. **Sparse buffer + SHADER_DEVICE_ADDRESS.** V: `vkGetBufferDeviceAddress` is valid when "buffer is sparse", even if it is
   not contiguously bound (`resources.adoc:1567-1579`, `VUID-vkGetBufferDeviceAddress-bufferDeviceAddress-03324`). It
   needs `VUID-VkBufferDeviceAddressInfo-buffer-02601` (the usage bit). Capture/replay requires the
   `bufferDeviceAddressCaptureReplay` feature (`VUID-VkBufferCreateInfo-flags-03338`). Flag/feature pairs:
   SPARSE_BINDING↔`sparseBinding`, SPARSE_RESIDENCY↔`sparseResidencyBuffer`, SPARSE_ALIASED↔`sparseResidencyAliased`
   (`VUID-VkBufferCreateInfo-flags-00915/00916/00917`). RESIDENCY and ALIASED require BINDING (`-00918`). Total sparse
   size ≤ `sparseAddressSpaceSize` (`VUID-vkCreateBuffer-flags-00911` text at `resources.adoc:104-112`; spec minimum
   2^31, `limits.adoc:6896`). That limit can be lifted by `VK_NV_extended_sparse_address_space`, which the NVIDIA
   driver page tags [Linux]. NVK reports 2^39 (`nvk_private.h:34`). NVIDIA-Windows value U.
   **Unbound regions:** with `residencyNonResidentStrict`, reads return zeros and writes are discarded. Without it,
   access is "safe" but reads return poison (`sparsemem.adoc:110-118`).
3. **Aliasing.** V: binding the same memory into multiple ranges is data-consistent only with SPARSE_ALIASED on every
   resource, the same interpretation, and buffers only (no buffer/image mixing). "Memory dependencies must be used to
   separate writes to one alias from reads or writes to another alias", otherwise everything returns poison
   (`sparsemem.adoc:543-586`). The spec notes it "may reduce performance on some implementations" (`:590-595`).
4. **vkQueueBindSparse sync.** V: it runs on a queue with `VK_QUEUE_SPARSE_BINDING_BIT`. Binds "are not automatically
   ordered against command buffer execution, even within a single queue" (`sparsemem.adoc:1350-1374`). Batches
   "begin execution in order … may complete out of order". Re-binding a range needs app ordering, "usually using
   semaphores" (`:1734-1743`). The bind only defines execution dependencies (`:1745-1747`). → **Rule: signal a timeline
   semaphore from the bind, and have the first submit that touches the new range wait on it.** Do not rebind a range
   while any queue may still access it (`:1352-1354`).
5. **Host visibility.** V: for HOST_COHERENT memory, host writes are automatically available. For non-coherent memory,
   call `vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges` (`synchronization.adoc:1740-1756`). Flush ranges:
   offset is a multiple of `nonCoherentAtomSize` (`VUID-VkMappedMemoryRange-offset-00687`); size is a multiple of it or
   reaches the end of the memory (`-size-01390`, `-01389`) (`memory.adoc:5562-5584`). Queue submission performs a
   host→device domain operation for prior host writes (`synchronization.adoc:8402-8425`, "Host Write Ordering
   Guarantees"). Non-temporal x86 stores need `_mm_sfence()` first (same section, NOTE). Readback: a device barrier with
   dst `HOST` stage/`HOST_READ` access, then a fence/semaphore wait, then invalidate if the memory is non-coherent
   (`synchronization.adoc:7646-7650,7862-7873`).
6. **Windows/NVIDIA practicalities.**
   - V, from the NVIDIA developer driver page (developer.nvidia.com/vulkan-driver, latest Win 597.33 on 2026-10-22):
     - descriptor_buffer: Win 517.83.
     - unified_image_layouts: Win 573.38.
     - descriptor_heap and NV_push_constant_bank: Win 582.30.
     - pageable_device_local_memory: Win 472.02.
     - memory_priority: listed with Win 531.98 but tagged [Linux].
     - map_memory_placed and external_memory_host: tagged [Linux]. Windows availability is U.
   - V: vkd3d **7/8 guard** (VKD `memory.c:1075-1093`). When a sysmem fallback exists, it refuses device-local
     allocations larger than `heap.size - heap.size/8`. Cited reason: "On Nvidia, creating a device-local allocation
     larger than VRAM may succeed, but causes various problems and will end up in system memory anyway."
   - V: **ReBAR budget** (`resource.c:11155-11172`). A DL|HV type on the largest device-local heap gets a shared budget of
     heap/16. The upload heap uses DL|HV only if the largest DL heap is ≥9e9 bytes (prior note, `resource.c:11047-11120`).
     For a 12 GB card, U: ReBAR heap size and whether DL|HV types exist at all depend on the BIOS ReBAR setting.

## Normative rules for our M1 memory core
1. Create one buffer with SPARSE_BINDING|SPARSE_RESIDENCY (plus ALIASED only if needed) and usage SHADER_DEVICE_ADDRESS
   (plus UNIFORM|STORAGE). Its size must be ≤ `sparseAddressSpaceSize`. Read the guest base VA once with
   `vkGetBufferDeviceAddress` (C2).
2. Page = lcm(64 KiB, `VkMemoryRequirements.alignment`). Every bind must have resourceOffset, memoryOffset and size on
   that page (09491).
3. Accept a pool memory type only if its bit is in the sparse buffer's `memoryTypeBits`. If no DL|HV type qualifies,
   fall back to DL pages plus a separate HOST_VISIBLE staging ring (C1).
4. Persistently map every HV pool block once (00678). Never unmap while it is bound.
5. Bind with `vkQueueBindSparse` signalling a timeline semaphore. Every submit that first touches the new or changed
   pages waits on it. Unbinding or rebinding waits for GPU completion of all prior users (C4).
6. Do not read or write unbound pages unless `residencyNonResidentStrict` is reported. Otherwise treat them as poison
   (C2).
7. Two guest VAs on one physical page require SPARSE_ALIASED plus a full memory dependency between write-alias and
   read-alias (C3).
8. Coherent HV: CPU writes become visible at the next `vkQueueSubmit[2]`. Use sfence after non-temporal stores.
   Non-coherent: flush ranges rounded to `nonCoherentAtomSize` (C5).
9. GPU→CPU reads require a HOST_READ barrier, a semaphore/fence wait, then invalidate (if non-coherent) (C5).
10. Per-draw CB on NVIDIA uses a UBO-typed binding (descriptor-heap PUSH_ADDRESS, or a 64-B-rebased push descriptor).
    Raw BDA is for AMD and the fallback (A, B).
11. Keep DL allocations ≤ 7/8 of the heap, track `VK_EXT_memory_budget`, and cap DL|HV use to a budget (C6).
12. Nothing here may be benchmarked with game assets. All checks use the microbenchmark in B, plus VVL and `spirv-val`.

## vulkaninfo fields to check (RTX 5070, Windows 11 and Linux)
- Features: `sparseBinding`, `sparseResidencyBuffer`, `sparseResidencyAliased`, `bufferDeviceAddress`,
  `bufferDeviceAddressCaptureReplay`, `descriptorHeap`, `descriptorBuffer`, `pushConstantBank`, `unifiedImageLayouts`,
  `pageableDeviceLocalMemory`, `memoryPriority`, `memoryMapPlaced`, `extendedSparseAddressSpace`.
- Limits: `minUniformBufferOffsetAlignment`, `minStorageBufferOffsetAlignment`, `maxUniformBufferRange`,
  `maxPushConstantsSize`, `maxPushDataSize`, `nonCoherentAtomSize`, `sparseAddressSpaceSize`, `minMemoryMapAlignment`,
  `maxMemoryAllocationSize`, `bufferDescriptorSize`/`bufferDescriptorAlignment` (heap),
  `uniformBufferDescriptorSize`/`descriptorBufferOffsetAlignment` (descriptor buffer), `maxGraphicsPushDataBanks`,
  `minImportedHostPointerAlignment`.
- Sparse properties: `residencyNonResidentStrict`, `residencyAlignedMipSize`. Queue families: `VK_QUEUE_SPARSE_BINDING_BIT`.
- Memory: every `memoryTypes[i].propertyFlags`/`heapIndex`, `memoryHeaps[].size`, `VK_EXT_memory_budget` heapBudget,
  plus a runtime dump of the sparse buffer's `memoryTypeBits` and `alignment`.
- Extensions: `VK_EXT_descriptor_heap`, `VK_NV_push_constant_bank`, `VK_KHR_unified_image_layouts`,
  `VK_EXT_descriptor_buffer`, `VK_EXT_memory_priority`, `VK_EXT_pageable_device_local_memory`,
  `VK_EXT_map_memory_placed`, `VK_EXT_external_memory_host`, `VK_EXT_memory_budget`,
  `VK_NV_extended_sparse_address_space`.
