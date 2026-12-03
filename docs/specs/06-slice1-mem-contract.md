# Spec 06 – Slice 1 memory contract and Part B (remap transaction)

Part A (page record, radix table, page pool), Part B (remap), Part C (write ring) and the `biscuit-gpu` objects are
implemented: `crates/mem/src/{timeline,page,pool,remap,ring,policy,win}.rs`, `crates/gpu/src/{caps,device,memory,bind}.rs`.
This note is the contract they keep, and the evidence. **[M]** = measured here (RTX 5070 on 621.47, AMD RDNA2 iGPU
on 25.10.30.02, Windows 11, implicit layers disabled).

## 1. What Part A gives B

| Item | Contract |
|---|---|
| `PageTable::entry/get/get_mut(GuestPage)` | `PageRecord { slot, generation, last_writer, users }`; `users` = last use of the *current binding* per queue. Single mutator thread |
| `PageRecord::used_at(Point)` / `written_at(Point)` | Called by the encoder when a submission reads or writes the page |
| `PagePool::alloc / share / cancel / release(slot, RetireAt) / reclaim(&Completed) / next_release` | refs per slot; `release` merges every release's condition, so a slot aliased at several pages retires after the last use through any of them; `cancel` undoes a never-published alloc/share; `next_release` = what frees pages when full |
| `Timeline::peek_next() / next_value() / completed()` | Peek, claim only after the signalling submission was accepted; `completed` is a query, never a wait |
| `biscuit_mem::win::{Section, Window}` | CPU views over placeholders (E9); reserved before `vkCreateDevice` |

## 2. Part B as built (`remap.rs`, no Vulkan types)

```rust
pub enum Target { Unbind, Alloc, Bind(Slot), AliasOf(GuestPage) }     // Remap owns every ref it takes
pub struct BindBatch { pub ranges: Vec<BindRange> }                   // sorted, coalesced
pub trait BindQueue { fn enqueue(&mut self, &BindBatch, waits: &RetireAt, signal: Point) -> Result<(), BindError>; }
Remap::{ stage(ops,&mut pool,&table), seal(tx,&mut table), enqueue(tx,&mut q,signal), publish(tx,&mut table,&mut pool),
         abort(tx,&mut pool,&mut table), required_epoch(page), prune(&Completed), is_in_flight(page) }
```

`biscuit_gpu::SparseBinder` implements `BindQueue` over `vkQueueBindSparse` with timeline waits and one timeline signal.

## 3. Invariants and how each edge case is handled

```
Staged --seal--> Sealed --enqueue--> Enqueued --publish--> done        abort: Staged or Sealed only
```

- **I1** slot/generation change only in `publish`, after `enqueue` succeeded. `Bind(OutOfMemory)` leaves the tx Sealed: `abort`.
- **I2** the bind waits for every old use (`seal` freezes `users`; later `used_at` counts toward the new binding), for
  the page's earlier epoch **and** for the previous bind. `vkQueueBindSparse` is ordered neither against `vkQueueSubmit`
  nor against other binds, even on one `VkQueue`, so binds signal a **dedicated bind timeline** (`Remap::new(bind)`,
  `SparseBinder::set_bind_timeline`; no submit signals it, `enqueue` rejects any other queue with `WrongQueue`) and each
  bind waits for the last one, so bind values complete in order.
- **I3** every later submission waits for `required_epoch(page)`; `prune` drops epochs once completed.
- **I4** old slot released behind its old users and the bind's epoch. **I5** generations bump on publish.
- **I6** `stage` resolves in ascending page order (so `Alloc` runs take consecutive slots); `coalesce` merges bound runs
  (same slab, consecutive offsets) and unbind runs into one `BindRange`.
- **I7** aliases share the slot; its refcount and release-union keep it live until the last alias retires.
- **I9** nothing waits. Full pool = `PoolExhausted(Option<RetireAt>)`, `None` = add a slab.
- **I10** an `AliasOf` source is pinned from `stage` to `publish`/`abort` (staging it is `InFlight`); `seal` adds its
  current `last_writer` to the bind's waits; `publish` copies its `last_writer` fresh, not a `stage` snapshot. After
  publish the alias records are independent: a write through one page is not seen on the others, so the Slice 2
  encoder must track writes per slot across aliases, or forbid unsynchronised writes through two aliases of a slot.
- `publish` checks every old slot is live before changing anything, so its errors leave all state unchanged.
  `SparseBinder` rejects empty ranges and runs beyond the window or the registered slab size (`Invalid`) before Vulkan.
- Edge cases: **duplicate pages**, a page or alias source **in flight** (including one changed by the same tx) and empty
  `ops` are rejected before any state changes; **no-ops** (`Unbind` of an unbound page, `Bind` of the current slot,
  `AliasOf` the same slot) are dropped and an all-no-op batch is `NoChange`, so no timeline value is ever claimed for
  nothing; a failed `stage` or `abort` gives back every taken ref (`cancel`); `abort` of an Enqueued tx is `BadState`;
  `signal` must exceed the last signalled value; the value is claimed from the timeline only after `enqueue` returns `Ok`.
- CPU views (I8): unmap/map is the owner thread's job; an imported view is destroyed first and recreated after (E9).

## 4. Measured bind cost [M]

`vkprobe binds`, 1 GiB window, 512 MiB pool, best of 5; before Part B and after (three runs, same machine):

| Batch | Pages | CPU call ms | To completion ms (before / after) |
|---|---|---|---|
| scattered | 64 / 512 / 4096 | 0.02 / 0.07 / 0.56-0.71 | 0.37 / 1.87 / 14.4 -> 0.36 / 1.88 / 14.6 (14.35 on rerun) |
| coalesced x16 | 64 / 512 / 4096 | 0.01 / 0.02 / 0.04 | 0.17 / 0.44 / 2.65 -> 0.17 / 0.43 / 2.63 |

Unchanged within noise (Part B does not touch the probe). Real path, `slice1-load`: **`Remap::enqueue` (coalesce +
`vkQueueBindSparse`) for ~36 ops per transaction: p50 56 us, p99 297 us on the RTX 5070**; the load generator's full submit path
(poll, retire, remap, ring copy, record, submit) is p50 0.46 ms, p99 1.1 ms. Completion is 3.5 ms per 1,000 scattered
pages and 0.65 per 1,000 coalesced, so the < 1 ms completion target holds only for ~250 scattered or ~1,500 coalesced
pages: enqueue binds a frame ahead and rely on I3 for correctness. In the load run, bind ranges average 1.6 pages.

## 5. External checks (spec 06 as approved) and results [M]

| # | Check | Result |
|---|---|---|
| 1 | `slice1-load`: random `RemapOp`s (scattered and runs; Alloc, Unbind, Bind, AliasOf), GPU fills a unique tag per slot, sampled pages read back through the sparse window every frame | dGPU 2,000 frames: 1,845 tx, 65,774 ops, **186,316 reads, 0 wrong**; 7,380 rejections correct, 267 aborts clean, 0 pool-model errors, no leaks |
| 2 | Validation layers + synchronization validation | correct runs (dGPU work and separate queue, iGPU): **0 validation errors, 0 SYNC-HAZARD (VVL + SyncVal)**; `--plant-hazard`: 10 SYNC-HAZARD (one message id, `WRITE-AFTER-WRITE`) |
| 3 | `--plant-stale`: skip the I3 wait; **GPU readback must fail** | see below |
| 4 | `vkprobe binds` before/after | section 4 |
| 5 | Same check on the iGPU by UUID | 2,000 frames, 1,447+ tx: **182,211 reads, 0 wrong**; no ring, publish no-op |

**Check 3.** Validation says nothing about a skipped sparse-bind wait (0 messages), and with binds on the work queue
both drivers run the bind before later submissions, so the skip is invisible (dGPU: command buffer held behind the
gated bind 50/50, 0 wrong reads, *BLIND*). The check is therefore run with binds on a **second queue** and each 8th bind
gated on a host-signalled timeline value for 100 ms: with the wait, the command buffer is held 50/50 and reads 0 wrong;
without it the command buffer finishes first 50/50 and the readback shows **7,788 stale reads (dGPU)**.
This also proves I2: the bind waited for the gate recorded as an old use of the page.

## 6. Known issue: AMD, binds on a second queue

On the iGPU (25.10.30.02), correctly synchronised code with `--separate-queue` reads wrong data in ~0.1% of page reads
(98-124 per 1,000 frames, no layer messages): zero for a page that should hold a tag, or another slot's tag, on pages
remapped this frame **and** pages untouched for 4+ frames (rate equal near and far from a remap in the same 2 MiB
block, so not a neighbour effect). With binds on the work queue: 0 in 150k+ reads. `--serialize 1` (host waits for each
bind to complete before submitting anything) also gives 0. The dGPU is clean in both configurations. Cause unknown
(driver or an ordering rule not yet identified). Consequence: `SparseBinder` binds on the work queue by default; a
separate bind queue is opt-in and must be re-validated per driver. `Device::bind_queue` exists for that.

## 7. Out of scope for B

Guest layouts (`bind`), placement policy per class, sparse mips, shared-region imports, per-draw encoding.
