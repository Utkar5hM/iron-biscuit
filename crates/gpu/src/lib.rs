//! Vulkan device core.
//!
//! Owns device selection, capability selection, queues and the Vulkan objects behind `biscuit-mem`'s bookkeeping
//! (timeline, write-ring memory, page-pool slabs, sparse window, the sparse-bind submitter), and the Slice 2 binding
//! backends: constant-buffer paths (`constants`), image/sampler descriptors (`heap`: descriptor heap or push-descriptor
//! fallback) and submission with I3 waits and the I10 barrier (`submit`). Later slices add the pipeline cache.
//!
//! Must not track guest memory and must never wait on a fence in the submit path. Design: RFC §5–6, specs 03, 05.

pub mod bind;
pub mod caps;
pub mod constants;
pub mod device;
pub mod ext;
pub mod heap;
pub mod memory;
pub mod slice4;
pub mod submit;

pub use bind::SparseBinder;
pub use caps::{BindingCaps, ConstantPath, HEAP_PUSH_BYTES, HeapCaps, MemCaps, RingKind, RingPlan, ShaderCaps};
pub use constants::{CONSTANT_PUSH_OFFSET, ConstantBinder, ConstantSource, IMAGE_PUSH_BYTES, IMAGE_PUSH_OFFSET, PushTarget};
pub use device::{Candidate, Choice, Device, Error, Result, list};
pub use heap::{DescriptorHeaps, ImageBackend, ImageUse, PushImage, PushImages, layout_for};
pub use memory::{BoundBuffer, Slab, SparseWindow, Timeline, WINDOW_PAGE};
pub use slice4::{FORMATS, FormatCaps, ImageMemory, QueueRole, Slice4Caps};
pub use submit::{Submitter, alias_barrier};
