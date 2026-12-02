//! Streaming (Slice 4): guest texture layout and the staging path that feeds the GPU detile.
//!
//! - [`tile`]: pure GFX10.3 address model (spec 12 §3 E1–E5) for the Navi21 guest chip: layout, per-element
//!   addresses, a CPU tile/detile reference and the 128 B push words of the GPU detile (§5).
//! - [`stream`]: the request state machine over the Slice 1 staging ring (§6, R1–R3). Never waits.
//!
//! No Vulkan types and no unsafe code: `biscuit-gpu` records the dispatch from the plain words returned here.
//! Contract: `docs/specs/12-slice4-stream-detile-contract.md`. File I/O and codecs are out of scope (own note).

#![forbid(unsafe_code)]

pub mod stream;
pub mod tile;
