# Third-party material

The repository is `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`). `cargo deny check` enforces the licence policy
for Rust dependencies (`deny.toml`); copyleft licences are rejected.

| Component | Licence | How it is used |
|---|---|---|
| `ash` (Rust Vulkan bindings) | MIT OR Apache-2.0 | Dependency of `tools/vkprobe` only |
| `cc` (Rust build helper) | MIT OR Apache-2.0 | Build dependency of `tools/addrlib-sys` only |
| `miniz_oxide`, `adler2` | MIT OR Zlib OR Apache-2.0 | Dependency of `tools/slice8-load` only: the reference deflate compressor and inflate. Notice in `THIRD_PARTY_NOTICES` |
| AMD AddrLib (`mesa/src/amd/addrlib`) | MIT, Copyright Advanced Micro Devices, Inc. | Not vendored. Compiled from a path the user supplies (`BISCUIT_ADDRLIB_DIR`) into the `addrlib-oracle` test tool |
| LLVM `llvm-mc`, `llvm-objdump` | Apache-2.0 WITH LLVM-exception | External tools run by `tools/oracle`; not distributed |
| SPIRV-Tools `spirv-val` | Apache-2.0 | External tool run by `tools/oracle`; not distributed |
| AMD machine-readable ISA XML | MIT, Copyright Advanced Micro Devices, Inc. | Source of the `crates/isa` opcode tables and operand signatures (`crates/isa/src/tables/{mod,alu,mem}.rs`, generated); bit layouts and operand codes verified against it. Notice and archive SHA-256 in `THIRD_PARTY_NOTICES` (`docs/specs/01` §1) |
| `libHttpClient` (Microsoft, https://github.com/microsoft/libHttpClient @ `a91d4592d0c8708ffc73fa08f4eb25601971dbe9`) | MIT, Copyright (c) 2017 Microsoft Corporation | Tier [A]. `Include/XTaskQueue.h`, `Include/XAsync.h`, `Include/XAsyncProvider.h` and `Source/Task/*` are the source of the `XTaskQueue*` / `XAsync*` ABI in `crates/svc` and the task engine semantics in `crates/os` (spec 17 §2 R2, §5.3). Not vendored, no line copied. Notice in `THIRD_PARTY_NOTICES` |
| `Xbox-GDK-Samples` (Microsoft, https://github.com/microsoft/Xbox-GDK-Samples @ `b1e77b6ac10f95b07296025fda171ca2ddc42dbe`) | MIT, Copyright (c) Microsoft Corporation | Tier [A]. `Samples/System/*` call sequences for `XSystem`, `XUser` and `XGameSave` in `crates/svc` (spec 17 §2 R2). Slice 7 uses sample call names and sequences as source-level evidence (spec 19 §2). Not vendored, no line copied. Notice in `THIRD_PARTY_NOTICES` |
| `DirectX-Headers` (Microsoft, https://github.com/microsoft/DirectX-Headers @ `ee479f0bd5f7b884f202bcf0c3f076cc050dd256`, tag `v1.619.5`) | MIT, Copyright (c) Microsoft Corporation | Tier [A]. `include/directx/d3d12.h` supplies the PC COM vtable order and interface IIDs for `crates/d3d12` (spec 19 §2). Declarations restated in Rust. Notice in `THIRD_PARTY_NOTICES` |
| [DirectXShaderCompiler](https://github.com/microsoft/DirectXShaderCompiler/tree/4488d1caffcd10dc9400378a2552317b00122632) (Microsoft, `4488d1caffcd10dc9400378a2552317b00122632`) | [University of Illinois/NCSA](https://github.com/microsoft/DirectXShaderCompiler/blob/4488d1caffcd10dc9400378a2552317b00122632/LICENSE.TXT) | Tier [A]. The public `DxilContainer.h` declarations and `DxilRootSignature` serializer document the PC `DXBC` and `RTS0` layouts implemented independently in `crates/d3d12` |

Tables generated from AMD's ISA XML carry AMD's copyright line and the MIT notice in their file header.

## Behavioural references (read, nothing copied)

Spec 17 §2 R1 and R5. These third-party runtimes were read as architectural and behavioural references only. No
line, struct, vtable or class-slot layout, table or constant is taken from them, and nothing in this repository
depends on them.

| Repository | Commit | Licence | Use |
|---|---|---|---|
| `TomBox` | `4f66ea98423e02e1cbb1d6d068e55e3a98d408fd` | MIT OR Apache-2.0 | Read as architectural and behavioural reference only, nothing copied |
| `OpenScarlett` | `7b849215b19c2223b8ff6c073bd52262a4b27d6d` | MIT | Read as architectural and behavioural reference only, nothing copied; read strictly at or before `7b84921` (later commits are GPL and are never read) |
