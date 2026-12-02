# Third-party material

The repository is `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`). `cargo deny check` enforces the licence policy
for Rust dependencies (`deny.toml`); copyleft licences are rejected.

| Component | Licence | How it is used |
|---|---|---|
| `ash` (Rust Vulkan bindings) | MIT OR Apache-2.0 | Dependency of `tools/vkprobe` only |
| `cc` (Rust build helper) | MIT OR Apache-2.0 | Build dependency of `tools/addrlib-sys` only |
| AMD AddrLib (`mesa/src/amd/addrlib`) | MIT, Copyright Advanced Micro Devices, Inc. | Not vendored. Compiled from a path the user supplies (`BISCUIT_ADDRLIB_DIR`) into the `addrlib-oracle` test tool |
| LLVM `llvm-mc`, `llvm-objdump` | Apache-2.0 WITH LLVM-exception | External tools run by `tools/oracle`; not distributed |
| SPIRV-Tools `spirv-val` | Apache-2.0 | External tool run by `tools/oracle`; not distributed |
| AMD machine-readable ISA XML | MIT, Copyright Advanced Micro Devices, Inc. | Source of the `crates/isa` opcode tables and operand signatures (`crates/isa/src/tables/{mod,alu,mem}.rs`, generated); bit layouts and operand codes verified against it. Notice and archive SHA-256 in `THIRD_PARTY_NOTICES` (`docs/specs/01` §1) |

Tables generated from AMD's ISA XML carry AMD's copyright line and the MIT notice in their file header.
