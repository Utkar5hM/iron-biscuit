# 02 — Structurizer and Wave64 invariants for the lifter

Status: design note. First-principles invariants derived from the public RDNA ISA documents and the Vulkan/SPIR-V specifications; no code reuse.

## Summary

### 1. Fail-closed list (reject until a proven lowering + external check exists)
1. Wave width not provable from ISA/metadata (mixed `_b32`/`_b64` EXEC ops, odd-SGPR VOP3 compare dst in a "wave64" program).
2. Wave64 **VS/PS/GS/MS** containing any op whose result depends on the other 32-lane half: 64-bit ballot/mask-as-number,
   `s_bcnt1/s_ff1` of EXEC/VCC, `v_mbcnt_hi`, `v_readlane` lane ≥ 32 or non-constant, `v_readfirstlane` of a lane-varying value,
   wave reductions/scans, `permlane`, non-quad DPP, `ds_bpermute/ds_permute/ds_swizzle` (non-quad), `ds_append/consume/ordered`.
3. PS quad ops or implicit derivatives (`image_sample` w/o LOD, `v_interp` derivatives) under a guard not proven quad-uniform;
   any derivative after a demote/kill unless the helper semantics (WQM vs exact) are modelled explicitly.
4. EXEC written by an opcode outside our recognised table (incl. GFX10 `s_*_wrexec`, `s_andn1/orn1_saveexec`) or EXEC read as a
   VALU data operand.
5. Compute wave64 folded to 32-wide with `s_barrier` inside a loop, branched over, or in irreducible flow; groups not a multiple
   of 64 except one 32..63 group; < 32 threads with full-wave reductions.
6. LDS producer/consumer pairs between lanes of one wave with no barrier/waitcnt fence (lockstep reliance).
7. `s_setpc/swappc/call/rfe`, fork/join, `s_subvector_loop_*`, register-relative VGPR moves (`v_movrel*`) unless bounds proven.
8. Shadow-VGPR budget exceeded (paired compute) — emit a diagnostic, not a spilled shader.
9. Loops with no proven bound must not get a silent watchdog: either trap with a diagnostic counter or reject.

### 2. Invariants we adopt
1. **Wave width is a per-program typed fact** (32 or 64), proven from the ISA; every wave op carries it.
2. **EXEC/VCC/SGPRs are wave-uniform values in the IR**; per-lane activity is a derived predicate, never the reverse. Scalar
   code inside a divergent region executes for the whole wave.
3. Host control flow is **always subgroup-uniform**: branches test whole-wave masks (`any`), never per-invocation bits, so every
   host subgroup op is in uniform control flow. VALU side effects are predicated per lane.
4. Wave64 compute on 32-wide hosts = **twinned VGPRs** (lanes n, n+32) + uniform scalars; masks rebuilt by two 32-bit ballots;
   cross-half reads read *both* halves and select. Requires required-subgroup-size 32 with full subgroups (VK_EXT_subgroup_size_control).
5. Wave64 graphics stays one lane per invocation; cross-half ops there are rejected (rule 1.2), not approximated with LDS.
6. **SSA twice**: optimise/track resources on the raw CFG; lower phis; structurize; rebuild SSA before SPIR-V.
7. Structurizer = goto elimination with flag variables (Erosa–Hendren class) so irreducible input never fails; post-condition
   (single-entry regions, merges present, loop = header/continue/merge triple for `OpLoopMerge`) is **checked**, not commented out.
8. Discard → `OpDemoteToHelperInvocation`; helper lanes stay alive for quad ops; WQM/exact transitions are explicit IR ops.
9. Spill-through-lane patterns (`v_writelane`→`v_readlane`, constant lane) are folded **before** resource discovery; resource
   discovery fails closed (diagnostic), never asserts.
10. Every lowering either matches a recognised pattern exactly or returns a typed refusal; no "warn and leave a 32-bit op".
11. Any lockstep assumption (LDS without barrier) becomes an explicit subgroup memory barrier + control barrier in the IR.
