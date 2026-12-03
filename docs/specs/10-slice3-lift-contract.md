# Spec 10 – Slice 3 lift contract (Stage 3A, frozen for 3B)

Provenance: **[A]** = public spec: RDNA2 ISA guide "Microcode formats" / AMD MR-ISA XML `amdgpu_isa_rdna2.xml` (MIT, spec 01 §1),
SPIR-V 1.6 §2.11–2.16, Vulkan 1.4 (subgroup size control, float controls), public CFG papers (Cooper–Harvey–Kennedy, Erosa–Hendren,
Braun et al.). **[A]\*** = recalled from the public guide, confirmed in 3B by `oracle roundtrip`/`disasm` before use. **[B]** =
llvm-mc/LLVM (`-mcpu=gfx1030`) as external oracle. **[M]** = our harness (RFC §3, specs 08/09). Inputs: RFC §8, specs 01/02/04/08/09.

## 1. ISA scope (gfx1030, Wave32 and Wave64)
| Format | Slice 3 | Notes |
|---|---|---|
| SOP1/SOP2/SOPC/SOPK | all scalar ALU in the XML | SCC/EXEC/VCC effects explicit via `Implicit`; `s_setpc/swappc/call/rfe`, `s_movrel*`, `s_*_wrexec`, `s_andn1/orn1_saveexec` lift per spec 11 §2 (spec 02 §1.4, §1.7) |
| SOPP | branches, `s_endpgm`, `s_barrier`, `s_waitcnt*`, `s_nop`, `s_*_mode` | branch target = `offset + 4 + 4·sext(simm16)` bytes [A]\*, range-checked by the decoder |
| VOP1/VOP2/VOPC | all 32/64-bit VALU in the XML | VOPC writes VCC (`vcc_lo` Wave32, `vcc` Wave64); `v_cmpx_*` writes EXEC |
| VOP3 (A and B) | VOP3-only ops + VOP1/2/C promoted forms, literal allowed | `abs`/`neg` (3 bits), `clamp`, `omod`; `op_sel ≠ 0` refused; VOP3B = carry/compare SGPR dst sized by wave |
| SMEM | `s_load_*`, `s_buffer_load_*` | constant banks (§4.3); `s_store_*`, `s_atc_probe*`, `s_dcache_*` refused except `s_dcache_inv` (no-op) |
| FLAT | Flat, Global, Scratch loads/stores/atomics | Global/Scratch only in Slice 3 lowering; generic Flat refused unless aperture provably global |
| MUBUF/MTBUF | `buffer_*`, `tbuffer_*` loads/stores/atomics | `lds`, `tfe` refused; MTBUF format must map to a Vulkan format exactly |
| MIMG | `image_load*`, `image_store*`, `image_sample*` (explicit LOD), `image_atomic_*` | NSA allowed; `tfe`/`lwe`/`a16`/`d16` refused; implicit-derivative samples refused in compute |
| DS | `ds_read/write*`, `ds_add/min/max*` atomics, `ds_bpermute_b32` | `gds`, `ds_append/consume/ordered`, `ds_swizzle`, `ds_permute` refused (spec 02 §1.2) |
| Out of scope | VOP3P, VINTRP, EXP, DPP8, TTMP/aperture/`lds_direct` operands (DPP16/SDWA: spec 11 §1) | `DecodeError::UnsupportedEncoding` / `UnsupportedOperand` |

Mask semantics [A]: Wave32 EXEC/VCC = `exec_lo`/`vcc_lo` (32-bit; `vcc_hi` is plain SGPR storage [A]\*); Wave64 = 64-bit pairs.
SCC is one wave-uniform bit. VALU writes only EXEC=1 lanes; VOPC/VOP3B mask bits of EXEC=0 lanes are written 0 [A]\* (fixture
first). `vccz`/`execz` are derived reads. Mixing `_b32` and `_b64` EXEC ops is refused (spec 02 §1.1).

## 2. Frozen `biscuit-isa` boundary (`crates/isa`, `#![forbid(unsafe_code)]`, no deps)
- `Decoder` trait: `wave() -> MaskWidth`; `decode_one(code: &[u32], offset_bytes) -> Result<Inst, DecodeError>` (whole program
  passed so branch targets are checked). `InstStream` (fused iterator, stops after first error) and `decode_all` (linear sweep).
  The lifter decodes reachable offsets only (worklist from 0), so padding (`s_code_end`) is never touched.
- `Gfx1030 { wave }` is the only decoder. `bits.rs`: `Field::new(hi, lo)` (asserted in `const`), `classify(word0)` (prefix table,
  carved-out spaces first, DPP/SDWA `src0` markers 233/234/249/250), `base_dwords`, field layouts `sop1/sop2/sopc/sopk/sopp/vop/vop3`.
- `Inst { offset, dwords, encoding: Encoding, op: Opcode, dst: Vec<DstOperand>, src: Vec<SrcOperand>, mods: Modifiers,
  implicit: Implicit, flow: ControlFlow }`. `Opcode` = per-format enums (`Sop1Op … DsOp`, `BufOp` covers MUBUF+MTBUF). A VOP3-promoted
  VOP1/2/C op keeps its base enum (`Opcode::Vop2(..)` with `Encoding::Vop3`); `Vop3Op` holds VOP3-only ops. Each table is declared
  with `opcodes!` (`from_raw`, `raw`, llvm-mc `mnemonic`).
- Operands: `Reg = Sgpr(u8) | Vgpr(u8) | Special(SpecialReg)`; `RegRange { reg, dwords }` (= `DstOperand`); `SrcOperand = Reg |
  InlineInt(-16..=64) | InlineFloat | Literal32`. `SpecialReg`: `VccLo/VccHi/Vcc, M0, Null, ExecLo/ExecHi/Exec, Vccz, Execz, Scc`;
  `Exec`/`Vcc` only for 2-dword operands. No `FlatScratch*`: gfx10 has no operand code for it (hwreg only) [A]\*.
  `decode_src(code, dwords, literal)` / `decode_sdst` implement the operand-code table; SGPR ranges must be aligned (2→even, ≥4→×4).
- Explicit operand order (3B must follow): SOP*/VOP*: `dst=[sdst|vdst(,sdst for VOP3B)]`, `src=[src0, src1, src2]` in field order.
  SMEM: `dst=[sdata]`, `src=[sbase, soffset?]`. MUBUF/MTBUF: `src=[vaddr?, srsrc, soffset, vdata(stores/atomics)]`, `dst=[vdata]`.
  FLAT: `src=[vaddr, saddr?, data(stores/atomics)]`, `dst=[vdst]`. MIMG: `src=[vaddr…, srsrc, ssamp?, vdata(stores)]`, `dst=[vdata]`.
  DS: `src=[addr, data0?, data1?]`, `dst=[vdst?]`. Implicit SCC/VCC/EXEC/M0 never appear in `dst`/`src`; they are `Implicit` flags (`READS_DST`: old `dst` is also an input, e.g. `v_fmac`; `v_fmamk` src=[src0,vsrc1,K]).
- `Modifiers = None | Simm16 | Vop(VopModifiers) | Smem | Flat | Buffer | Image | Ds`. `ControlFlow = Next | Jump{target} |
  CondJump{cond, target} | End | Indirect`.
- `DecodeError` (fail closed, `Copy`, `Display`): `Misaligned, Truncated, UnknownEncoding, UnsupportedEncoding, UnsupportedOpcode,
  UnsupportedOperand, ReservedField, BranchOutOfRange`. Must-be-zero bits set → `ReservedField`, never ignored.
- 3B (`biscuit-isa`): fills opcode tables from the XML (MIT notice kept in the table file), adds memory-format field layouts in
  `bits.rs` and the per-format `decode_*` bodies in `decode.rs`, op-specific literals (`v_fmaak/fmamk`, `s_setreg_imm32`). Public
  type names, variants of non-table enums and operand order above are frozen; changes need a spec 10 amendment.

## 3. Lifter (`crates/lift`, `#![forbid(unsafe_code)]`, depends on `biscuit-isa` only)
- No Vulkan, `ash`, `gpu`, `frame` or `bind` types. Output = SPIR-V words + `BindingDesc` (push-data use, buffers, images, LDS size,
  local size, required subgroup size, float modes). `biscuit-gpu` builds pipelines from that; `lift` never queries a device.
- `LiftConfig { stage, wave: MaskWidth, strategy: WaveStrategy, float: FloatMode, host: HostFloatCaps, push: PushLayout,
  abi: EntryAbi, local_size }`. `WaveStrategy = Native32 | Native64 | Paired64` (caller picks from caps, §5).
- `LiftError` (typed, never panics): `Decode(DecodeError)`, `UnsupportedOp{offset, op}`, `IndirectBranch`, `MixedWaveWidth`,
  `NonConstantReadlane`, `ResourceUnresolved`, `IrreducibleCfg{entries, blocks}`, `StructureCheck{rule, block}`,
  `UnsupportedGraphicsWaveOp{offset, op}`, `PairedBarrier{offset}`, `DivergentBarrier{offset}`, `ShadowBudget`,
  `FloatMode{reason}`, `UnboundedLoop` (spec 11 §6).
- IR types: `Bool, U32, I32, F32, U64, I64, F64, Vec2/Vec3/Vec4(scalar), Mask32, Mask64`. Registers are untyped dwords; ops bitcast.
  SGPRs, SCC, VCC, EXEC, M0 = wave-uniform IR values (spec 02 inv 2); VGPRs per lane; carries/compares are lane `Bool`s,
  materialised as `Mask32/64` only when read as SGPRs (spec 01 rule 9). Pipeline: decode → CFG → SSA → ReadLaneElimination →
  resource discovery → structurize (§4) → re-SSA → SPIR-V 1.6 (`PhysicalStorageBuffer64`, `VulkanMemoryModel`) → `spirv-val`.
- **ABI (spec 04 A.6):** initial SGPR/VGPR state is a declared `EntryAbi` (user SGPR → push offset / bank address / workgroup id;
  VGPR → local id axis); unknown initial reads are `ResourceUnresolved`.
- **Push data (specs 08/09):** bytes `0..4` image index, `4..8` sampler index, `8..16` translator-reserved (unused in Slice 3);
  constant banks from byte 16: heap path stride 16 (8 B address rebased to 64 B + 4 B block index, reads `u.v[block + i]`),
  BDA stride 8 (`PhysicalStorageBuffer` load, `buffer_reference_align = 16`), push-UBO path = UBO binding. `PushLayout` mirrors
  `biscuit-gpu::constants` by value; `lift` does not import it. Every address a shader can touch is in `BindingDesc` (I3).

## 4. Checked structurizer
- CFG: blocks split at branch targets and after `Jump/CondJump/End`; `Indirect` → `IndirectBranch`. Guest branches are scalar, so
  the CFG is wave-uniform; lane divergence (`s_and_saveexec` + `s_cbranch_execz`) stays EXEC predication, not host branches.
- Analyses: dominators and post-dominators (CHK iterative, virtual exit joins every `End`), DFS order by ascending offset.
  Reducible ⇔ every DFS retreating edge targets a dominator of its source.
- Reducible recovery: natural loop per back-edge header; multiple latches → one new continue block; multiple exits → one merge
  block with a `u32` exit selector; if/else merge = immediate post-dominator; a branch leaving its construct other than to the
  innermost merge/continue becomes a break/continue flag (Erosa–Hendren). No `OpSwitch` except dispatchers below.
- **Irreducible = state-machine dispatch (chosen; matches spec 02 inv 7).** Each multi-entry SCC becomes one loop: header holds
  `OpSwitch` on a Function `u32 next`; entries ordered by ascending offset = case ordinal; edges into an entry set `next` and branch
  to the header (from inside: to the continue block). No node splitting (exponential, order-dependent). Budget per program:
  ≤ 32 entries per SCC, total blocks ≤ 2 × input blocks, no `s_barrier` in the SCC under `Paired64`; else `IrreducibleCfg`.
  Output is a pure function of the input bytes and `LiftConfig` (byte-identical SPIR-V on rerun).
- **Post-condition (always runs, `StructureCheck{rule}` on failure), SPIR-V §2.11 [A]:** R1 every header has exactly one merge
  instruction before its terminator; R2 a block is the merge of at most one header and a merge/continue is never the header's own
  block; R3 each loop: header dominates continue target, continue target is the only back-edge source, merge ≠ continue; R4 every
  block of a construct is dominated by its header and is entered only through it; R5 edges leaving a construct go only to its merge,
  the innermost loop's merge (break) or continue; R6 a conditional branch with two distinct targets is preceded by a selection merge
  unless it is a loop break/continue; R7 every back edge in the output targets a loop header. `spirv-val` re-checks after emission.

## 5. Wave64
Selection (caller, from caps): guest Wave32 → `Native32` (`requiredSubgroupSize = 32`, full subgroups). Guest Wave64 compute →
`Native64` when `minSubgroupSize ≤ 64 ≤ maxSubgroupSize`, COMPUTE ∈ `requiredSubgroupSizeStages`, `computeFullSubgroups`
(RDNA2 iGPU, [M] RFC S6), else `Paired64` (RTX 5070: 32/32, [M] RFC E7). Graphics Wave64 is never paired.
- **Native64:** `requiredSubgroupSize = 64` + `REQUIRE_FULL_SUBGROUPS`; guest lane = `SubgroupInvocationId`, wave = `SubgroupId`;
  `Mask64 = Ballot(p).x | Ballot(p).y << 32`.
- **Paired64 mapping (spec 02 inv 4, twinned VGPRs):** `requiredSubgroupSize = 32` + `REQUIRE_FULL_SUBGROUPS`; host local size
  `(32·W, 1, 1)` for guest group size `N = x·y·z`, `W = ceil(N/64)` guest waves (X multiple of 32 as full subgroups require [A]).
  Host invocation (`w = SubgroupId`, `s = SubgroupInvocationId`) runs guest lanes `s` (half 0) and `32+s` (half 1) of wave `w`.
  Guest flat id `g = 64w + 32h + s`; guest `LocalInvocationId` = `g` decomposed by `(x, y)`; `WorkgroupId` unchanged. Mapping uses
  `SubgroupId`, not `LocalInvocationIndex`, so it is a bijection however the driver packs subgroups. Lanes with `g ≥ N` start
  with EXEC=0; `N mod 64 ∈ 1..=31` plus any cross-lane op → refused (spec 02 §1.5).
- Each guest VGPR = two host Private `u32` (h0, h1); SGPRs/EXEC/VCC/SCC are single uniform values; a VALU op runs for h0 then h1,
  each predicated by `(exec >> (32h + s)) & 1`. All state of one guest lane pair lives in one invocation, so pairing adds no
  cross-invocation communication: no shared-memory scratch, no extra barrier, nothing to race.
- Cross-half ops (all in subgroup-uniform control flow, spec 02 inv 3):
  mask write (VOPC/VOP3B/`v_cmpx`) `lo = Ballot(p_h0 ∧ a_h0).x`, `hi = Ballot(p_h1 ∧ a_h1).x`; `v_readlane(v, l)`, `l` uniform:
  `GroupNonUniformBroadcast(v.h[l>>5], l & 31)` (dynamically uniform id, SPIR-V ≥ 1.5); `v_readfirstlane` = readlane at
  `ctz(exec)` (EXEC=0 [A]\* fixture); `v_writelane` = uniform select on lane id; `v_mbcnt_lo/hi` = `popcount(mask & lanemask_lt(32h+s))`
  per half (pure ALU); `s_bcnt1/s_ff1` on masks = scalar ALU on `Mask64`; `ds_bpermute_b32` reads inside the reader's own
  half on gfx1030 (spec 11 §6): `Shuffle(v.h, (addr_h >> 2) & 31)` per half (inactive-source value [A]\* fixture);
  `v_permlane16/x16` stay inside each 32-lane half [A]\* → per-half `Shuffle`.
- LDS: `Workgroup` array of the guest LDS size; all DS accesses are relaxed `Workgroup`-scope atomics (Vulkan memory model), so
  same-address lanes of one instruction are well-defined, not a data race; h0 then h1 order within an instruction. `s_barrier` →
  `OpControlBarrier(Workgroup, Workgroup, AcquireRelease|WorkgroupMemory)`, refused (`PairedBarrier`) inside a loop, under a
  branch or in a dispatcher SCC. Lockstep LDS (write, `s_waitcnt lgkmcnt`, cross-lane read, no `s_barrier`) gets
  `OpControlBarrier(Subgroup, Subgroup, AcquireRelease|WorkgroupMemory)` at the wait (spec 02 inv 11). Shadow budget: ≤ 128 live
  twinned VGPRs per program, else `ShadowBudget`.
- **Graphics stages (VS/PS/GS/HS/DS/MS):** one guest lane per invocation. Any op of spec 02 §1.2 (64-bit ballot as data,
  mask popcount/ff1, `v_mbcnt_hi`, readlane ≥ 32 or non-constant, `readfirstlane` of a varying value, `permlane`, `ds_bpermute`)
  under guest Wave64 without `Native64` for that stage → `UnsupportedGraphicsWaveOp{offset, op}`. Never approximated.

## 6. FP32 denormals (selective)
- Guest mode comes from RSRC1 `FLOAT_MODE` (FP_DENORM d32 bits [5:4] of the field, IEEE_MODE, DX10_CLAMP) in `FloatMode` [A] (LLVM
  AMDGPUUsage, spec 01 row 21); `LiftConfig::default` = d32 `3` (no flush), IEEE=1, DX10_CLAMP=1.
- d32 = 3 → `DenormPreserve 32` iff host `shaderDenormPreserveFloat32` (iGPU [M]). d32 = 0 → `DenormFlushToZero 32` iff
  `shaderDenormFlushToZeroFloat32`. Mixed (d32 = 1 or 2), mid-shader `s_denorm_mode`/`s_setreg MODE` changes → per-op explicit
  flush (exponent-bits select) on the affected inputs/outputs. Host lacking the cap (RTX 5070 [M], RFC S3) → no fp32 denorm
  execution mode; results marked host-divergent for denormal fixtures (Gate 2 item 4). Never emit a mode the host does not
  report (VVL `VUID-RuntimeSpirv-shaderDenorm*`).
- Op-forced flush regardless of mode: `v_rcp/rsq/sqrt/exp/log_f32` flush in and out (spec 01 row 16) via explicit selects.
  Legacy multiplies (`v_mul/fma/fmac_legacy_f32`) use the zero-wins select (spec 01 row 20), not an FTZ mode. omod honoured only
  when d32 flushes output and IEEE=0 (spec 01 row 4). Always `SignedZeroInfNanPreserve 32` and `NoContraction` (spec 01 rules 2–3).

## 7. Verification and Slice 3 gate (Stage 3D)
1. `cargo test --workspace`, `clippy --all-targets -D warnings`, `cargo xtask check` clean; `isa`/`lift` `forbid(unsafe_code)`.
2. Decoder: every instruction of the corpus code objects (LLVM `-mcpu=gfx1030`, wave32 and `+wavefrontsize64`) decoded and printed
   = `oracle objdump` text, 0 mismatches; `oracle roundtrip` clean for the 3B per-format `.s` fixtures; out-of-scope ops → typed errors.
3. `spirv-val --target-env vulkan1.3` (and 1.4 env) clean for every lifted shader; structurizer post-condition never skipped.
4. Differential oracle: corpus compute kernels (public sources) → (a) native gfx1030 code object on the RDNA2 iGPU, (b) lifted
   SPIR-V on the iGPU (`Native64`/`Native32`), (c) lifted SPIR-V on RTX 5070 (`Paired64`/`Native32`); outputs bit-equal except
   fixtures tagged host-divergent (fp32 denormals on RTX). Spec 01 §4 and §5 fixtures each have one kernel.
5. VVL + SyncVal (implicit layers off, RFC S7): 0 VUID, 0 `SYNC-HAZARD` on both GPUs for every dispatch.
6. Timing [M] (layers off, release, 21 cases; full table in spec 11 §7): lift p50 118–687 µs / p99 235–930 µs (Native32/64 118–438 µs, Paired64 145–687 µs), 913–8,563 SPIR-V words; GPU: AMD native 0.5–13.2 µs / lifted 0.6–26.3 µs, RTX 5070 0.9–1.2 µs.

## 8. Stage 3B–3D ownership & status
`biscuit-isa` tables + decode (§2) · `biscuit-lift` §3–6 · `tools/oracle` corpus + dual-GPU diff (§7); `bind` strictly empty. Slice 3 gate passed (spec 11 §7).
