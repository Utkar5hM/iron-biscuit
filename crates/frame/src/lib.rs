//! Frame ordering and the binding state machine (Slice 2, spec 08).
//!
//! Pure bookkeeping: no Vulkan types and nothing here waits (I9). `biscuit-gpu` turns the values this crate returns
//! (rebased constant bases, slot offsets, merged waits, barrier flags) into commands; neither crate calls the other.
//!
//! - [`cbv`]: constant-buffer base rebasing and the guest pages a constant range touches.
//! - [`slots`]: epoch-gated descriptor-heap slot spaces, the guest-indexed descriptor table over them, and the
//!   embedded-sampler intern table.
//! - [`track`]: per-submission page set (I3 `required_epoch` merge) and per-slot alias hazards (I10).
//! - [`record`]: lock-free thread-local recording summaries and the page alias bitmap, merged by `track`.
//! - [`family`]: queue family ownership of guest pages and images, and the ownership transfers a merge needs.
//! - `fault` (feature `fault-injection`): the Slice 7 planted-fault switches for F2 and F4.

#![forbid(unsafe_code)]

pub mod cbv;
pub mod family;
#[cfg(feature = "fault-injection")]
pub mod fault;
pub mod record;
pub mod slots;
pub mod track;
