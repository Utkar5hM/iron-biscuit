//! The storage stream sink (spec 21 S7): how `biscuit-storage` places a request's destination, submits the lane
//! command buffers it recorded and signals guest fences, without naming any frontend type. Handles are opaque `u64`s
//! (the frontend's resource and fence pointers); `biscuit-d3d12` implements the trait for its runtime and the composer
//! hands storage an `Arc<dyn StreamSink>`.
//!
//! Storage never touches the frontend's slot writers, family map or submitter: [`StreamSink::submit`] is where the
//! frontend merges the lane's [`SinkWrite`]s, submits the release halves of any ownership transfer on the source
//! family and the lane's command buffers after the acquire halves (spec 21 L4). Every wait is a timeline wait.

use crate::device::{Device, GuestQueue};
use ash::vk;
use biscuit_mem::timeline::{Completed, Point, RetireAt};

/// The two storage lanes (spec 21 L3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane {
    /// Lane T: buffer and whole-subresource image copies, on the guest COPY queue pick.
    Transfer,
    /// Lane C: entropy decode, detile and their copies, on the guest COMPUTE queue pick.
    Compute,
}

impl Lane {
    /// The guest queue type whose host queue the lane submits on.
    pub fn guest_queue(self) -> GuestQueue {
        match self {
            Self::Transfer => GuestQueue::Copy,
            Self::Compute => GuestQueue::Compute,
        }
    }

    /// The lane's queue family on `dev`.
    pub fn family(self, dev: &Device) -> u32 {
        dev.guest_queue(self.guest_queue()).family
    }
}

/// Where a destination resource lives, as of [`StreamSink::place`]. The resource is in the guest's `COMMON` state and
/// is returned in it (spec 21 S3).
#[derive(Clone, Copy, Debug)]
pub enum Place {
    /// A device buffer: the resource is `[offset, offset + bytes)` of `buffer`, whose byte `offset` is at `bda`.
    Buffer {
        /// The Vulkan buffer holding the resource.
        buffer: vk::Buffer,
        /// Offset of the resource in `buffer`.
        offset: u64,
        /// Device address of the resource's byte 0.
        bda: u64,
        /// Resource size in bytes.
        bytes: u64,
    },
    /// An image with tracked id `id`, currently in `layout` (the layout the frontend uses for `COMMON`).
    Image {
        /// The frontend's tracked image id.
        id: u32,
        /// The image.
        image: vk::Image,
        /// Its format.
        format: vk::Format,
        /// Mip 0 extent.
        extent: vk::Extent3D,
        /// Mip levels.
        mips: u32,
        /// Array layers.
        layers: u32,
        /// A 3D image (its depth is `extent.depth`, which may be 1).
        volume: bool,
        /// Current layout; storage returns the image in it.
        layout: vk::ImageLayout,
    },
    /// A host-visible resource (an upload or readback heap buffer) mapped at `ptr`; storage copies on the CPU.
    Host {
        /// Mapping of byte 0.
        ptr: *mut u8,
        /// Resource size in bytes.
        bytes: u64,
    },
}

/// One destination range a lane batch writes, for the frontend's tracking and ownership transfers.
#[derive(Clone, Copy, Debug)]
pub enum SinkWrite {
    /// Bytes `[offset, offset + len)` of a buffer resource (relative to the resource).
    Buffer {
        /// The resource handle given to [`StreamSink::place`].
        resource: u64,
        /// First byte, relative to the resource.
        offset: u64,
        /// Bytes.
        len: u64,
    },
    /// Subresources of an image resource.
    Image {
        /// The resource handle given to [`StreamSink::place`].
        resource: u64,
        /// The subresources written.
        range: vk::ImageSubresourceRange,
    },
}

/// Why the sink refused a call. Storage fails the request with `StorageError::Sink`, `Vulkan` or `DeviceLost`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SinkError {
    /// The handle is not a live resource or fence of this frontend, or not usable as a storage destination.
    Refused(&'static str),
    /// A Vulkan call failed with exactly this result, which is not `ERROR_DEVICE_LOST` (spec 21 T1): the call
    /// submitted nothing and work submitted earlier still completes.
    Vulkan(vk::Result),
    /// A Vulkan call returned `ERROR_DEVICE_LOST`, now or earlier.
    DeviceLost,
}

impl SinkError {
    /// The error of a failed Vulkan call. Only `ERROR_DEVICE_LOST` is device loss; every other result is kept as it is.
    pub fn vk(r: vk::Result) -> Self {
        if r == vk::Result::ERROR_DEVICE_LOST { Self::DeviceLost } else { Self::Vulkan(r) }
    }
}

impl From<crate::Error> for SinkError {
    fn from(e: crate::Error) -> Self {
        match e {
            crate::Error::Vk(r) => Self::vk(r),
            crate::Error::Invalid(why) => Self::Refused(why),
            _ => Self::Refused("device error"),
        }
    }
}

impl std::fmt::Display for SinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(why) => write!(f, "sink refused: {why}"),
            Self::Vulkan(r) => write!(f, "Vulkan: {r}"),
            Self::DeviceLost => write!(f, "device lost"),
        }
    }
}

impl std::error::Error for SinkError {}

/// The frontend side of storage streaming (spec 21 S7).
pub trait StreamSink: Send + Sync {
    /// The device storage records on (its lane pools, staging ring and pipelines are created on it).
    fn device(&self) -> &Device;
    /// Where `resource` lives.
    fn place(&self, resource: u64) -> Result<Place, SinkError>;
    /// Submits `cbs` (recorded by storage for `lane`'s family) on the lane, after any ownership transfer `writes`
    /// need, and returns the lane timeline point that signals once they completed. Never waits on the CPU.
    fn submit(&self, lane: Lane, cbs: &[vk::CommandBuffer], writes: &[SinkWrite]) -> Result<Point, SinkError>;
    /// Sets guest fence `fence` to `value` once every point in `after` completed (immediately when it already has).
    fn fence(&self, fence: u64, value: u64, after: RetireAt) -> Result<(), SinkError>;
    /// Completed timeline values, polled (never a wait).
    fn completed(&self) -> Completed;
    /// The device was lost (a Vulkan call returned `ERROR_DEVICE_LOST`, never any other failure): no point submitted
    /// from now on, and none outstanding, will complete. Latched before the observing call returns. Default `false`.
    fn lost(&self) -> bool {
        false
    }
}
