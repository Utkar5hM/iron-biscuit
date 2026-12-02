//! Guest memory engine (Slice 1).
//!
//! Owns the guest address windows, page records, the physical page pool and the write ring's allocator. It does
//! bookkeeping only: Vulkan objects belong to `biscuit-gpu`, and nothing here waits on the GPU.
//!
//! - [`timeline`]: queue timeline values and retire conditions (shared by everything below).
//! - [`page`] + [`pool`] (Part A): page records in a radix table; 64 KiB slots with alias counts and deferred free.
//! - [`remap`] (Part B): the remap transaction (stage, seal, enqueue, publish) over a `BindQueue`.
//! - [`ring`] (Part C): write-ring spans retired by timeline value.
//! - [`policy`]: what publish means under each coherency mode (`Direct` makes it a no-op).
//! - `win` (Windows): placeholder windows reserved at process start, and section views (Part B maps them).
//! - [`alias`] (Slice 6): the `ALIASED` and `DIRTY` page planes behind explicit visibility-boundary publishes.
//!
//! Part B follows `docs/specs/06-slice1-mem-contract.md`.
//! Must not know about draws, pipelines or shaders. Design: RFC §5, specs 05 and 06.

pub mod alias;
pub mod page;
pub mod policy;
pub mod pool;
pub mod remap;
pub mod ring;
pub mod timeline;
#[cfg(windows)]
pub mod win;

pub use alias::{AliasBitmap, DirtyRun};
#[cfg(windows)]
pub use win::GPU_VA_CEILING;
