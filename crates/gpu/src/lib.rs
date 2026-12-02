//! Vulkan device core.
//!
//! Owns device selection, capability selection, queues and the Vulkan objects behind `biscuit-mem`'s bookkeeping
//! (timeline, write-ring memory, page-pool slabs, sparse window, the sparse-bind submitter), and the Slice 2 binding
//! backends: constant-buffer paths (`constants`), image/sampler descriptors (`heap`: descriptor heap or push-descriptor
//! fallback) and submission with I3 waits and the I10 barrier (`submit`). Slice 4 adds the GPU detile pipeline
//! (`detile`), the stream staging buffer (`staging`), sparse / plain texture slots (`texture`) and the sync2 copy and
//! barrier helpers (`transfer`). Later slices add the pipeline cache.
//!
//! Must not track guest memory and must never wait on a fence in the submit path. Design: RFC §5–6, specs 03, 05.

pub mod bind;
pub mod caps;
pub mod constants;
pub mod detile;
pub mod device;
pub mod ext;
pub mod heap;
pub mod memory;
pub mod slice4;
pub mod staging;
pub mod submit;
pub mod texture;
pub mod transfer;

pub use bind::SparseBinder;
pub use caps::{BindingCaps, ConstantPath, HEAP_PUSH_BYTES, HeapCaps, MemCaps, RingKind, RingPlan, ShaderCaps};
pub use constants::{CONSTANT_PUSH_OFFSET, ConstantBinder, ConstantSource, IMAGE_PUSH_BYTES, IMAGE_PUSH_OFFSET, PushTarget};
pub use detile::{DETILE_GROUP, DETILE_PUSH_BYTES, DetileMode, DetilePipeline};
pub use device::{Candidate, Choice, Device, Error, Result, list};
pub use heap::{DescriptorHeaps, ImageBackend, ImageUse, PushImage, PushImages, layout_for};
pub use memory::{BoundBuffer, Slab, SparseWindow, Timeline, WINDOW_PAGE};
pub use slice4::{FORMATS, FormatCaps, ImageMemory, QueueRole, Slice4Caps, TEXTURE_USAGE};
pub use staging::StagingBuffer;
pub use submit::{Submitter, alias_barrier};
pub use texture::{ImageTile, ResidentImage, SparseLayout, TailPage, TextureDesc, texel_block};
pub use transfer::{
    CopyRegion, barrier_compute_to_draw, barrier_copy_to_sample, barrier_detile_to_copy, barrier_image_init, barrier_image_prep, barrier_readback_to_host,
    barrier_rt_to_readback, copy_buffer_to_image, copy_dst_layout, copy_src_layout,
};
