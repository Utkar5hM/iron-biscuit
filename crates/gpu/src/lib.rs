//! Vulkan device core.
//!
//! Owns device selection, capability selection, queues and the Vulkan objects behind `biscuit-mem`'s bookkeeping
//! (timeline, write-ring memory, page-pool slabs, sparse window, the sparse-bind submitter), and the Slice 2 binding
//! backends: constant-buffer paths (`constants`), image/sampler descriptors (`heap`: descriptor heap or push-descriptor
//! fallback) and submission with I3 waits and the I10 barrier (`submit`). Slice 4 adds the GPU detile pipeline
//! (`detile`), the stream staging buffer (`staging`), sparse / plain texture slots (`texture`) and the sync2 copy and
//! barrier helpers (`transfer`), with image / queue capability probes in `image_caps`. Slice 4.5 adds the plain-image
//! slab suballocator (`alloc`). Slice 5 adds presentation (`wsi`, `swapchain`, `Submitter::submit_frame`) and the L2
//! pipeline cache (`l2`) with asynchronous graphics-pipeline compiles (`pipeline`). Slice 7 adds guest queue picks
//! (`Device::guest_queue`), queue family ownership transfers (`qfot`) and segmented list submission
//! (`Submitter::submit_segments`). Slice 8 adds the storage stream sink trait (`sink`) and the generic GPU entropy
//! decoder hook (`entropy`, spec 21 §5).
//!
//! Must not track guest memory and must never wait on a fence in the submit path. Design: RFC §5–6, specs 03, 05, 15.

pub mod alloc;
pub mod bind;
pub mod caps;
pub mod constants;
pub mod detile;
pub mod device;
pub mod entropy;
pub mod ext;
pub mod heap;
pub mod host;
pub mod image_caps;
pub mod l2;
pub mod memory;
pub mod pipeline;
pub mod qfot;
pub mod sink;
pub mod staging;
pub mod submit;
pub mod swapchain;
pub mod texture;
pub mod transfer;
pub mod wsi;

pub use alloc::{ImageAlloc, ImageAllocator};
pub use bind::SparseBinder;
pub use caps::{
    BindingCaps, ConstantPath, DeviceIdentity, GraphicsCaps, HEAP_PUSH_BYTES, HeapCaps, IndexingCaps, MemCaps, RingKind, RingPlan, ShaderCaps, SurfaceCaps,
};
pub use constants::{CONSTANT_PUSH_OFFSET, ConstantBinder, ConstantSource, IMAGE_PUSH_BYTES, IMAGE_PUSH_OFFSET, PushTarget};
pub use detile::{DETILE_GROUP, DETILE_PUSH_BYTES, DetileMode, DetilePipeline};
pub use device::{Candidate, Choice, Device, Error, GuestQueue, QueuePick, Result, list};
pub use heap::{DescriptorHeaps, ImageBackend, ImageUse, PushImage, PushImages, layout_for};
pub use image_caps::{FORMATS, FormatCaps, ImageCaps, ImageMemory, QueueRole, TEXTURE_USAGE};
pub use l2::{L2Reject, L2Status};
pub use memory::{BoundBuffer, Slab, SparseWindow, Timeline, WINDOW_PAGE};
pub use pipeline::{
    BlendState, CacheFeedback, CompileStats, DescBinding, DescKind, DescSource, GraphicsDesc, PipelineCompiler, PipelineId, PipelineState, ShaderId,
    StageBindings,
};
pub use entropy::EntropyHook;
pub use sink::{Lane, Place, SinkError, SinkWrite, StreamSink};
pub use staging::StagingBuffer;
pub use qfot::{Qfot, QfotRange};
pub use submit::{Submitter, alias_barrier};
pub use swapchain::{Acquire, Frame, Swapchain};
pub use texture::{ImageTile, ResidentImage, SparseLayout, TailPage, TextureDesc, TextureSpec, texel_block};
pub use transfer::{
    CopyRegion, SAMPLE_STAGES, barrier_compute_to_draw, barrier_copy_to_sample, barrier_copy_to_sample_for, barrier_detile_to_copy, barrier_image_init,
    barrier_image_init_for, barrier_image_prep, barrier_image_prep_for, barrier_readback_to_host, barrier_rt_to_readback, copy_buffer_to_image,
    copy_dst_layout, copy_src_layout,
};
pub use wsi::{Window, Wsi, WsiSync};
