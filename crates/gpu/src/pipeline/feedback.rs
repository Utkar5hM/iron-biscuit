//! Driver pipeline creation feedback (`VkPipelineCreationFeedbackCreateInfo`, Vulkan 1.3 core, promoted from
//! `VK_EXT_pipeline_creation_feedback`; no feature bit [A] Vulkan 1.3 "Pipeline Creation Feedback").
//!
//! Every graphics and compute creation chains one pipeline-level feedback (`pipelineStageCreationFeedbackCount` 0 [A]).
//! Classification, by the specification's words:
//! - `VALID` and `APPLICATION_PIPELINE_CACHE_HIT`: hit, "a readily usable pipeline [...] was found in the
//!   `pipelineCache` specified by the application" [A], that is our L2-backed `VkPipelineCache`.
//! - `VALID` without the hit bit: miss. The bit is a "should" [A], and a driver that skipped the work through an
//!   internal cache of its own is discouraged from setting it, so a miss means "not reported as an application-cache
//!   hit", never proof of a full compile.
//! - no `VALID`: unknown. Every other member is then poison [A], so its duration is not used.
//!
//! `duration` is the driver's own time creating the pipeline, in nanoseconds [A], summed and maxed over valid
//! creations. A failed creation records nothing (it is counted as `failed`).

use super::Core;
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering};

/// Creation feedback over the pipelines one compiler built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheFeedback {
    /// `VALID` with `APPLICATION_PIPELINE_CACHE_HIT`.
    pub hits: u64,
    /// `VALID` without the hit bit.
    pub misses: u64,
    /// No `VALID` bit: the driver gave no feedback.
    pub unknown: u64,
    /// Sum of the driver-reported `duration` of valid creations, nanoseconds.
    pub driver_ns: u64,
    /// Longest driver-reported `duration`, nanoseconds.
    pub max_driver_ns: u64,
}

/// The atomic counters behind [`CacheFeedback`].
#[derive(Default)]
pub(super) struct FeedbackCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    unknown: AtomicU64,
    driver_ns: AtomicU64,
    max_driver_ns: AtomicU64,
}

impl FeedbackCounters {
    /// Records the pipeline-level feedback of one successful creation.
    fn record(&self, f: &vk::PipelineCreationFeedback) {
        let valid = f.flags.contains(vk::PipelineCreationFeedbackFlags::VALID);
        let counter = match (valid, f.flags.contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT)) {
            (false, _) => &self.unknown,
            (true, true) => &self.hits,
            (true, false) => &self.misses,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        if valid {
            self.driver_ns.fetch_add(f.duration, Ordering::Relaxed);
            self.max_driver_ns.fetch_max(f.duration, Ordering::Relaxed);
        }
    }

    pub(super) fn snapshot(&self) -> CacheFeedback {
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        CacheFeedback { hits: l(&self.hits), misses: l(&self.misses), unknown: l(&self.unknown), driver_ns: l(&self.driver_ns), max_driver_ns: l(&self.max_driver_ns) }
    }
}

impl Core {
    /// Records the feedback of a creation that returned a pipeline. Worker threads only.
    pub(super) fn record_feedback(&self, f: &vk::PipelineCreationFeedback) {
        self.stats.feedback.record(f);
    }
}
