//! Queue family ownership transfers (spec 19 G4) for `VK_SHARING_MODE_EXCLUSIVE` resources: the sparse `W` buffer
//! and guest images stay exclusive, so a range another family wrote keeps its contents on this one only through a
//! transfer. One [`Qfot`] describes both halves, so the release and the acquire always name the same families, range
//! and layouts (the acquire's parameters must match the release's: VUID-vkQueueSubmit2-commandBuffer-03879) **[A]**.
//!
//! - **Release** ([`Qfot::release`]): recorded on a queue of `src_family` after the last access there. Its second
//!   synchronization scope does not apply, so destination stage and access are `NONE`.
//! - **Acquire** ([`Qfot::acquire`]): recorded on a queue of `dst_family` before the first access there. Its first
//!   synchronization scope does not apply, so source stage and access are `NONE`. It must happen after the release:
//!   submit it waiting on the release submission's timeline point (a GPU wait, never a CPU one).
//! - An image layout transition named by both halves runs once, between them.
//!
//! First use of a range on a family needs no transfer (taking ownership that way leaves the contents undefined, which
//! is what a first use expects); queues of one family never transfer (`biscuit_frame::family`).
//! Every function records into `cb`, which must be a recording command buffer of `dev` allocated for the named
//! family, outside any render pass instance, and is `unsafe` for that reason alone.

use crate::device::{Device, Error, Result};
use ash::vk;

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

/// What changes family.
#[derive(Clone, Copy, Debug)]
pub enum QfotRange {
    /// `[offset, offset + size)` of `buffer` (`size` may be `VK_WHOLE_SIZE`).
    Buffer {
        /// The buffer (the `W` window, a ring, ...).
        buffer: vk::Buffer,
        /// First byte.
        offset: u64,
        /// Bytes.
        size: u64,
    },
    /// Subresources of `image`, moved from `old` to `new` layout between the halves (`old == new`: no transition).
    Image {
        /// The image.
        image: vk::Image,
        /// The subresources.
        range: vk::ImageSubresourceRange,
        /// Layout at the release.
        old: vk::ImageLayout,
        /// Layout after the acquire.
        new: vk::ImageLayout,
    },
}

/// Both halves of one queue family ownership transfer.
#[derive(Clone, Copy, Debug)]
pub struct Qfot {
    what: QfotRange,
    src_family: u32,
    dst_family: u32,
}

impl Qfot {
    /// A transfer of `what` from `src_family` to `dst_family`. Refused (`Invalid`) when the families are equal or a
    /// special index (`IGNORED`, `EXTERNAL`, `FOREIGN_EXT`): those are not ownership transfers between our queues.
    pub fn new(what: QfotRange, src_family: u32, dst_family: u32) -> Result<Self> {
        let special = |f: u32| f == vk::QUEUE_FAMILY_IGNORED || f == vk::QUEUE_FAMILY_EXTERNAL || f == vk::QUEUE_FAMILY_FOREIGN_EXT;
        if src_family == dst_family || special(src_family) || special(dst_family) {
            return Err(Error::Invalid("ownership transfer needs two distinct queue families"));
        }
        if let QfotRange::Image { new, .. } = what {
            if new == vk::ImageLayout::UNDEFINED || new == vk::ImageLayout::PREINITIALIZED {
                return Err(Error::Invalid("ownership transfer cannot move an image to UNDEFINED or PREINITIALIZED"));
            }
        }
        Ok(Self { what, src_family, dst_family })
    }

    /// The range.
    pub fn range(&self) -> QfotRange {
        self.what
    }

    /// The releasing family.
    pub fn src_family(&self) -> u32 {
        self.src_family
    }

    /// The acquiring family.
    pub fn dst_family(&self) -> u32 {
        self.dst_family
    }

    /// Records the release half: everything at `src` (stages, accesses of the last use on the source family) is
    /// made available before ownership leaves.
    ///
    /// # Safety
    /// See the module notes; `cb` is for a queue of `src_family`; the resource is live and owned by `src_family`;
    /// every stage of `src` is supported by that queue.
    pub unsafe fn release(&self, dev: &Device, cb: vk::CommandBuffer, src: (S, A)) {
        // SAFETY: caller contract.
        unsafe { self.record(dev, cb, src, (S::NONE, A::NONE)) };
    }

    /// Records the acquire half: ownership arrives before everything at `dst` (stages, accesses of the first use on
    /// the destination family). Submit it waiting on the release submission.
    ///
    /// # Safety
    /// See the module notes; `cb` is for a queue of `dst_family`; the release half was submitted and this
    /// submission waits on it; every stage of `dst` is supported by that queue.
    pub unsafe fn acquire(&self, dev: &Device, cb: vk::CommandBuffer, dst: (S, A)) {
        // SAFETY: caller contract.
        unsafe { self.record(dev, cb, (S::NONE, A::NONE), dst) };
    }

    /// One barrier with this transfer's families, range and layouts.
    ///
    /// # Safety
    /// As [`Qfot::release`] or [`Qfot::acquire`].
    unsafe fn record(&self, dev: &Device, cb: vk::CommandBuffer, src: (S, A), dst: (S, A)) {
        let (sf, df) = (self.src_family, self.dst_family);
        match self.what {
            QfotRange::Buffer { buffer, offset, size } => {
                let b = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(src.0)
                    .src_access_mask(src.1)
                    .dst_stage_mask(dst.0)
                    .dst_access_mask(dst.1)
                    .src_queue_family_index(sf)
                    .dst_queue_family_index(df)
                    .buffer(buffer)
                    .offset(offset)
                    .size(size)];
                // SAFETY: caller contract; synchronization2 is enabled at device creation.
                unsafe { dev.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().buffer_memory_barriers(&b)) };
            }
            QfotRange::Image { image, range, old, new } => {
                let b = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src.0)
                    .src_access_mask(src.1)
                    .dst_stage_mask(dst.0)
                    .dst_access_mask(dst.1)
                    .old_layout(old)
                    .new_layout(new)
                    .src_queue_family_index(sf)
                    .dst_queue_family_index(df)
                    .image(image)
                    .subresource_range(range)];
                // SAFETY: caller contract; synchronization2 is enabled at device creation.
                unsafe { dev.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
            }
        }
    }
}
