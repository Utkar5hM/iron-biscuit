//! Asynchronous storage queue (Slice 4).
//!
//! Owns request sequencing, the staging ring, codec plug-ins (zlib, BCPack entropy stage) and detile-on-write.
//!
//! Must never block a guest thread and must never contain BCPack rebuild tables. Design: `docs/decisions/D5`.
//!
//! Status: stub. No implementation until Gate 2 (`docs/02-architecture-rfc.md`) and Phase 3 are approved.
