//! Asynchronous graphics-pipeline compiles over one `VkPipelineCache` with L2 persistence (Slice 5, spec 15 §6).
//!
//! **L2**: the file format and its validation live in [`crate::l2`]. A rejected file ([`L2Reject`], reported in
//! [`CompileStats::l2`]) starts an empty cache: unverified bytes never reach the driver. Save:
//! `vkGetPipelineCacheData` (ash retries `INCOMPLETE`), then [`crate::l2::store_l2`]; on [`PipelineCompiler::save`], on
//! shutdown, and by a worker after each [`SAVE_EVERY`] new pipelines. Never on the submit thread.
//!
//! **Compiler**: `workers` std threads pull [`PipelineId`]s from a `Mutex<VecDeque>` + `Condvar` queue. Every state
//! lives in a fixed slab of `OnceLock`s ([`MAX_PIPELINES`]; full: `Error::Invalid`), so [`PipelineCompiler::poll`] is
//! one atomic load: no lock, no Vulkan call. `shader` and `request` take one short lock for their dedup map, never held
//! across a Vulkan call. Only workers call `vkCreateShaderModule`, `vkCreate{DescriptorSet,Pipeline}Layout` and
//! `vkCreateGraphicsPipelines`, sharing one cache created without `EXTERNALLY_SYNCHRONIZED` (internally synchronized
//! [A]). The submit thread calls only `request` and `poll`.
//!
//! **Pipelines**: dynamic rendering (Vulkan 1.3 core), dynamic viewport and scissor, no vertex input (a lifted VS
//! fetches through V# loads). Descriptors per [`StageBindings`]: on the descriptor-heap path every binding is mapped
//! into the heaps (`VkShaderDescriptorSetAndBindingMappingInfoEXT`, `DESCRIPTOR_HEAP_BIT`, no layout); otherwise set 0
//! is a push-descriptor layout when the descriptor total fits `maxPushDescriptors`, else a plain set layout whose
//! sampled-image / sampler arrays are `UPDATE_AFTER_BIND` (with `UPDATE_AFTER_BIND_POOL`); arrays are `PARTIALLY_BOUND`
//! when the feature is enabled. A required subgroup size is attached only to a stage listed in
//! `requiredSubgroupSizeStages` (the AMD RDNA2 iGPU lists `COMPUTE` only), else dropped: graphics stages lower one guest
//! lane per invocation (spec 15 §3), so they never depend on it. Every creation chains the core creation feedback
//! ([`CacheFeedback`]).

use crate::caps::{DeviceIdentity, ShaderCaps};
use crate::device::{Device, DeviceOwner, Error, Result};
use crate::ext;
use crate::l2::{L2Reject, L2Status, l2_path, load_l2, store_l2};
use ash::vk;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

// ---------------------------------------------------------------------------------------------------------------------
// Descriptions
// ---------------------------------------------------------------------------------------------------------------------

/// Pipelines a worker compiles between two L2 saves.
pub const SAVE_EVERY: u64 = 64;
/// Most pipelines one compiler tracks.
pub const MAX_PIPELINES: usize = 4096;
/// Most distinct shaders one compiler tracks.
pub const MAX_SHADERS: usize = 4096;
/// `Failed` code of a request still queued at shutdown (never compiled).
pub const CANCELLED: vk::Result = vk::Result::NOT_READY;
const SPIRV_MAGIC: u32 = 0x0723_0203;

/// A deduplicated SPIR-V module of one compiler. `Default` (index 0) is only a placeholder in the
/// [`DeferredDesc::Graphics`] state, whose shader ids the job's stages replace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ShaderId(u32);

impl ShaderId {
    /// Index in the compiler's shader table.
    pub fn index(self) -> u32 {
        self.0
    }
}

/// A deduplicated pipeline request of one compiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PipelineId(u32);

impl PipelineId {
    /// Index in the compiler's state slab.
    pub fn index(self) -> u32 {
        self.0
    }
}

/// State of a pipeline request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineState {
    /// Queued or compiling.
    Pending,
    /// Built: bind it with [`PipelineCompiler::layout`].
    Ready(vk::Pipeline),
    /// The module or pipeline creation failed with this code ([`CANCELLED`]: still queued at shutdown).
    Failed(vk::Result),
}

/// What a descriptor binding holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescKind {
    /// Uniform buffer (constant bank).
    UniformBuffer,
    /// Storage buffer.
    StorageBuffer,
    /// Sampled image (also `OpImageFetch` on sampled-only formats).
    SampledImage,
    /// Storage image.
    StorageImage,
    /// Sampler.
    Sampler,
}

/// Where a binding's descriptors come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescSource {
    /// Set 0 of the pipeline layout (push-descriptor or descriptor-set fallback).
    Set,
    /// Descriptor heap at a constant byte offset; element `k` at `offset + k * stride` (images in the resource heap,
    /// samplers in the sampler heap).
    Heap {
        /// Byte offset of element 0.
        offset: u32,
        /// Bytes between elements.
        stride: u32,
    },
    /// A buffer read through the 8-byte device address at this push-data offset (`PUSH_ADDRESS`).
    PushAddress {
        /// Push-data byte offset.
        push_offset: u32,
    },
    /// Descriptor heap at `heap_offset + index * stride`, `index` being the 4-byte value at push-data `push_offset`
    /// (`HEAP_WITH_PUSH_INDEX`, spec 19 G2: one independently resolved host slot per count-one range).
    PushIndex {
        /// Byte offset of slot 0 in the heap.
        heap_offset: u32,
        /// Push-data byte offset of the index.
        push_offset: u32,
        /// Bytes between slots.
        stride: u32,
    },
}

/// One descriptor binding of set 0 as a lifted shader declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DescBinding {
    /// Binding number in set 0.
    pub binding: u32,
    /// Descriptor type.
    pub kind: DescKind,
    /// Array length (1 for a single descriptor; a bindless table's `len`).
    pub count: u32,
    /// Source.
    pub source: DescSource,
}

/// One stage's binding mapping, by value.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct StageBindings {
    /// Set-0 bindings.
    pub bindings: Vec<DescBinding>,
    /// Push-constant (or push-data) bytes the stage reads from offset 0.
    pub push_bytes: u32,
    /// `requiredSubgroupSize`; honoured only where `requiredSubgroupSizeStages` lists the stage.
    pub required_subgroup_size: Option<u32>,
}

/// Blend state of one color target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendState {
    /// Blending enabled.
    pub enable: bool,
    /// Source color factor.
    pub src_color: vk::BlendFactor,
    /// Destination color factor.
    pub dst_color: vk::BlendFactor,
    /// Color op.
    pub color_op: vk::BlendOp,
    /// Source alpha factor.
    pub src_alpha: vk::BlendFactor,
    /// Destination alpha factor.
    pub dst_alpha: vk::BlendFactor,
    /// Alpha op.
    pub alpha_op: vk::BlendOp,
    /// Channels written.
    pub write_mask: vk::ColorComponentFlags,
}

impl BlendState {
    /// No blending, every channel written.
    pub const REPLACE: Self = Self {
        enable: false,
        src_color: vk::BlendFactor::ONE,
        dst_color: vk::BlendFactor::ZERO,
        color_op: vk::BlendOp::ADD,
        src_alpha: vk::BlendFactor::ONE,
        dst_alpha: vk::BlendFactor::ZERO,
        alpha_op: vk::BlendOp::ADD,
        write_mask: vk::ColorComponentFlags::RGBA,
    };
}

/// A graphics pipeline: plain data, deduplicated by full equality.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GraphicsDesc {
    /// Vertex shader.
    pub vs: ShaderId,
    /// Fragment shader.
    pub fs: ShaderId,
    /// Vertex-stage bindings.
    pub vs_bindings: StageBindings,
    /// Fragment-stage bindings.
    pub fs_bindings: StageBindings,
    /// Primitive topology.
    pub topology: vk::PrimitiveTopology,
    /// Cull mode.
    pub cull: vk::CullModeFlags,
    /// Front face.
    pub front_face: vk::FrontFace,
    /// Depth test.
    pub depth_test: bool,
    /// Depth write.
    pub depth_write: bool,
    /// Depth compare op.
    pub depth_compare: vk::CompareOp,
    /// Per color target, same length as `color_formats`.
    pub blend: Vec<BlendState>,
    /// Rasterization samples (one bit).
    pub samples: vk::SampleCountFlags,
    /// Up to 8 color attachment formats (dynamic rendering).
    pub color_formats: Vec<vk::Format>,
    /// Depth / stencil attachment format, `UNDEFINED` for none.
    pub depth_format: vk::Format,
}

impl GraphicsDesc {
    /// `vs` + `fs` with no bindings, triangle lists, no culling, counter-clockwise front faces, no depth, one sample and
    /// no color target.
    pub fn new(vs: ShaderId, fs: ShaderId) -> Self {
        Self {
            vs,
            fs,
            vs_bindings: StageBindings::default(),
            fs_bindings: StageBindings::default(),
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            depth_test: false,
            depth_write: false,
            depth_compare: vk::CompareOp::ALWAYS,
            blend: Vec::new(),
            samples: vk::SampleCountFlags::TYPE_1,
            color_formats: Vec::new(),
            depth_format: vk::Format::UNDEFINED,
        }
    }

    /// Adds a color target.
    #[must_use]
    pub fn color(mut self, format: vk::Format, blend: BlendState) -> Self {
        self.color_formats.push(format);
        self.blend.push(blend);
        self
    }
}

/// Counters of one compiler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileStats {
    /// `request` calls.
    pub requests: u64,
    /// `request` calls answered by an existing id.
    pub dedup_hits: u64,
    /// `shader` calls.
    pub shaders: u64,
    /// `shader` calls answered by an existing id.
    pub shader_dedup_hits: u64,
    /// Pipelines built.
    pub compiled: u64,
    /// Pipelines failed (cancelled ones included).
    pub failed: u64,
    /// Longest worker build, nanoseconds: shader modules, layout and `vkCreate*Pipelines` (a deferred job's lift runs
    /// before and is excluded).
    pub max_compile_ns: u64,
    /// Sum of worker build times, nanoseconds (as `max_compile_ns`).
    pub total_compile_ns: u64,
    /// Driver creation feedback of the pipelines built.
    pub feedback: CacheFeedback,
    /// L2 load outcome.
    pub l2: L2Status,
    /// L2 files written.
    pub l2_saves: u64,
    /// L2 saves that failed (best effort: only counted).
    pub l2_save_errors: u64,
}

// ---------------------------------------------------------------------------------------------------------------------
// Layout planning (pure)
// ---------------------------------------------------------------------------------------------------------------------

/// Subgroup-size control facts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SubgroupCtx {
    control: bool,
    stages: vk::ShaderStageFlags,
    min: u32,
    max: u32,
}

impl SubgroupCtx {
    fn from_caps(s: &ShaderCaps) -> Self {
        Self { control: s.subgroup_size_control, stages: s.required_subgroup_size_stages, min: s.min_subgroup_size, max: s.max_subgroup_size }
    }

    /// The size to attach to `stage`, or `None` (not requested, or not supported there).
    fn required(&self, stage: vk::ShaderStageFlags, want: Option<u32>) -> Option<u32> {
        want.filter(|&n| self.control && self.stages.contains(stage) && (self.min..=self.max).contains(&n) && n.is_power_of_two())
    }
}

/// Device facts the planner and backend need, copied once at `new`.
#[derive(Clone, Copy, Debug, Default)]
struct Ctx {
    /// `maxPushDataSize` on the descriptor-heap path.
    heap_push: Option<u64>,
    /// `maxPushDescriptors` with `VK_KHR_push_descriptor`.
    push_descriptors: Option<u32>,
    partially_bound: bool,
    sampled_update_after_bind: bool,
    max_update_after_bind_sampled_per_stage: u32,
    max_push_constants: u32,
    independent_blend: bool,
    subgroup: SubgroupCtx,
}

/// How set 0 is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SetMode {
    /// Descriptor heap: no layout.
    Heap,
    /// `PUSH_DESCRIPTOR_KHR` set layout.
    Push,
    /// Plain set layout; `UPDATE_AFTER_BIND_POOL` when any binding is update-after-bind.
    Sets,
}

/// One merged set-0 binding: (binding, kind, count, stages, `VkDescriptorBindingFlags`).
type PlannedBinding = (u32, DescKind, u32, vk::ShaderStageFlags, vk::DescriptorBindingFlags);

/// The pipeline layout a description needs (the layout cache key).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LayoutPlan {
    mode: SetMode,
    bindings: Vec<PlannedBinding>,
    /// Push-constant range: (stages, bytes); bytes 0 = none.
    push: (vk::ShaderStageFlags, u32),
}

impl LayoutPlan {
    fn update_after_bind(&self) -> bool {
        self.bindings.iter().any(|b| b.4.contains(vk::DescriptorBindingFlags::UPDATE_AFTER_BIND))
    }
}

/// Validates `desc` and plans its layout. `Error::Invalid` for anything outside the documented surface.
fn plan(desc: &GraphicsDesc, ctx: &Ctx) -> Result<LayoutPlan> {
    if desc.color_formats.len() > 8 || desc.blend.len() != desc.color_formats.len() {
        return Err(Error::Invalid("up to 8 color targets, one blend state each"));
    }
    if !ctx.independent_blend && desc.blend.windows(2).any(|w| w[0] != w[1]) {
        return Err(Error::Invalid("distinct per-target blend states need independentBlend"));
    }
    if desc.samples.as_raw().count_ones() != 1 {
        return Err(Error::Invalid("sample count must be exactly one bit"));
    }
    let stages = [(vk::ShaderStageFlags::VERTEX, &desc.vs_bindings), (vk::ShaderStageFlags::FRAGMENT, &desc.fs_bindings)];
    plan_stages(&stages, ctx)
}

/// Plans the set-0 layout and push range of `stages` (any stage set: graphics or one compute stage).
fn plan_stages(stages: &[(vk::ShaderStageFlags, &StageBindings)], ctx: &Ctx) -> Result<LayoutPlan> {
    if stages.iter().any(|(_, s)| s.bindings.iter().any(|b| b.count == 0)) {
        return Err(Error::Invalid("a descriptor binding has count 0"));
    }
    if let Some(max) = ctx.heap_push {
        for (_, s) in stages {
            for b in &s.bindings {
                let ok = matches!(
                    (b.kind, b.source),
                    (DescKind::SampledImage | DescKind::StorageImage | DescKind::Sampler, DescSource::Heap { .. })
                        | (DescKind::UniformBuffer | DescKind::StorageBuffer, DescSource::PushAddress { .. })
                        | (_, DescSource::PushIndex { .. })
                ) && (b.count == 1 || !matches!(b.source, DescSource::PushIndex { .. }));
                if !ok {
                    return Err(Error::Invalid("descriptor-heap path: images and samplers map to the heap, buffers to a push address"));
                }
            }
            if u64::from(s.push_bytes) > max {
                return Err(Error::Invalid("push data above maxPushDataSize"));
            }
        }
        return Ok(LayoutPlan { mode: SetMode::Heap, bindings: Vec::new(), push: (vk::ShaderStageFlags::empty(), 0) });
    }
    let mut merged: Vec<PlannedBinding> = Vec::new();
    for (stage, s) in stages {
        for b in &s.bindings {
            if b.source != DescSource::Set {
                return Err(Error::Invalid("descriptor-set path: every binding has source Set"));
            }
            match merged.iter_mut().find(|m| m.0 == b.binding) {
                Some(m) if m.1 == b.kind && m.2 == b.count => m.3 |= *stage,
                Some(_) => return Err(Error::Invalid("one binding number with two kinds or counts")),
                None => merged.push((b.binding, b.kind, b.count, *stage, vk::DescriptorBindingFlags::empty())),
            }
        }
    }
    merged.sort_by_key(|m| m.0);
    let total = merged.iter().try_fold(0u32, |t, m| t.checked_add(m.2)).ok_or(Error::Invalid("descriptor count overflow"))?;
    let mode = if ctx.push_descriptors.is_some_and(|max| total <= max) { SetMode::Push } else { SetMode::Sets };
    let mut sampled_uab = [0u32; 2];
    for m in &mut merged {
        if m.2 > 1 && ctx.partially_bound {
            m.4 |= vk::DescriptorBindingFlags::PARTIALLY_BOUND;
        }
        let sampling = matches!(m.1, DescKind::SampledImage | DescKind::Sampler);
        if mode == SetMode::Sets && m.2 > 1 && sampling && ctx.sampled_update_after_bind {
            m.4 |= vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
            for (i, (stage, _)) in stages.iter().enumerate().take(2) {
                if m.3.contains(*stage) && m.1 == DescKind::SampledImage {
                    sampled_uab[i] = sampled_uab[i].saturating_add(m.2);
                }
            }
        }
    }
    if sampled_uab.iter().any(|&n| n > ctx.max_update_after_bind_sampled_per_stage) {
        return Err(Error::Invalid("update-after-bind sampled images above the per-stage limit"));
    }
    let mut push = (vk::ShaderStageFlags::empty(), 0u32);
    for (stage, s) in stages {
        if s.push_bytes > 0 {
            push = (push.0 | *stage, push.1.max(s.push_bytes));
        }
    }
    if push.1 % 4 != 0 || push.1 > ctx.max_push_constants {
        return Err(Error::Invalid("push constants must be a multiple of 4 within maxPushConstantsSize"));
    }
    Ok(LayoutPlan { mode, bindings: merged, push })
}

// ---------------------------------------------------------------------------------------------------------------------
// Engine: dedup tables, the state slab, the queue and the workers (backend-independent)
// ---------------------------------------------------------------------------------------------------------------------

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A built (or failed) pipeline and the layout to bind it with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Built {
    state: PipelineState,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
}

impl Built {
    fn failed(e: vk::Result) -> Self {
        Self { state: PipelineState::Failed(e), layout: vk::PipelineLayout::null(), set_layout: vk::DescriptorSetLayout::null() }
    }
}

/// What one request builds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Graphics(GraphicsDesc),
    Compute(ComputeDesc),
}

/// One accepted request.
struct Request {
    kind: Kind,
    plan: LayoutPlan,
}

#[cfg(test)]
impl Request {
    /// The graphics description, if any.
    fn graphics(&self) -> Option<&GraphicsDesc> {
        match &self.kind {
            Kind::Graphics(d) => Some(d),
            Kind::Compute(_) => None,
        }
    }
}

/// Validates a compute description and plans its layout.
fn plan_compute(desc: &ComputeDesc, ctx: &Ctx) -> Result<LayoutPlan> {
    plan_stages(&[(vk::ShaderStageFlags::COMPUTE, &desc.bindings)], ctx)
}

#[derive(Default)]
struct Shaders {
    map: HashMap<Arc<[u32]>, u32>,
    words: Vec<Arc<[u32]>>,
}

#[derive(Default)]
struct Requests {
    map: HashMap<Kind, u32>,
    /// `None` while a deferred request's job has not run.
    list: Vec<Option<Arc<Request>>>,
    jobs: HashMap<u32, (DeferredJob, DeferredDesc)>,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<u32>,
    stop: bool,
}

#[derive(Default)]
struct Counters {
    requests: AtomicU64,
    dedup_hits: AtomicU64,
    shaders: AtomicU64,
    shader_dedup_hits: AtomicU64,
    compiled: AtomicU64,
    failed: AtomicU64,
    max_compile_ns: AtomicU64,
    total_compile_ns: AtomicU64,
    l2_saves: AtomicU64,
    l2_save_errors: AtomicU64,
    since_save: AtomicU64,
    feedback: FeedbackCounters,
}

/// What builds pipelines and persists the cache (Vulkan in production; a stand-in in the unit tests).
trait Backend: Send + Sync + 'static {
    /// Builds one pipeline. Worker threads only.
    fn compile(&self, core: &Core, req: &Request) -> Built;
    /// Persists the cache. Never the submit thread.
    fn save(&self) -> Result<()>;
}

/// Backend-independent state shared with the workers.
struct Core {
    ctx: Ctx,
    shaders: Mutex<Shaders>,
    requests: Mutex<Requests>,
    slots: Box<[OnceLock<Built>]>,
    queue: Mutex<Queue>,
    work: Condvar,
    done_lock: Mutex<()>,
    done: Condvar,
    stats: Counters,
    l2: L2Status,
}

impl Core {
    fn new(ctx: Ctx, l2: L2Status) -> Self {
        Self {
            ctx,
            shaders: Mutex::default(),
            requests: Mutex::default(),
            slots: (0..MAX_PIPELINES).map(|_| OnceLock::new()).collect(),
            queue: Mutex::default(),
            work: Condvar::new(),
            done_lock: Mutex::new(()),
            done: Condvar::new(),
            stats: Counters::default(),
            l2,
        }
    }

    /// Registers a SPIR-V module, deduplicated by full word compare.
    fn shader(&self, spirv: &[u32]) -> Result<ShaderId> {
        if spirv.first() != Some(&SPIRV_MAGIC) {
            return Err(Error::Invalid("not a SPIR-V module"));
        }
        self.stats.shaders.fetch_add(1, Ordering::Relaxed);
        let mut t = lock(&self.shaders);
        if let Some(&id) = t.map.get(spirv) {
            self.stats.shader_dedup_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(ShaderId(id));
        }
        if t.words.len() >= MAX_SHADERS {
            return Err(Error::Invalid("shader table full"));
        }
        let id = t.words.len() as u32;
        let words: Arc<[u32]> = Arc::from(spirv);
        t.words.push(words.clone());
        t.map.insert(words, id);
        Ok(ShaderId(id))
    }

    /// Checks the shader ids of `kind` and plans its layout.
    fn plan_kind(&self, kind: &Kind) -> Result<LayoutPlan> {
        let shaders = lock(&self.shaders).words.len();
        let known = |s: ShaderId| (s.0 as usize) < shaders;
        match kind {
            Kind::Graphics(d) if known(d.vs) && known(d.fs) => plan(d, &self.ctx),
            Kind::Compute(d) if known(d.cs) => plan_compute(d, &self.ctx),
            _ => Err(Error::Invalid("unknown shader id")),
        }
    }

    /// Runs a deferred job on a worker: registers its modules, completes the description and plans it.
    fn resolve_deferred(&self, job: DeferredJob, desc: DeferredDesc) -> Result<Request> {
        let kind = match (job()?, desc) {
            (Stages::Graphics { vs, fs, vs_bindings, fs_bindings }, DeferredDesc::Graphics(mut d)) => {
                (d.vs, d.fs) = (self.shader(&vs)?, self.shader(&fs)?);
                (d.vs_bindings, d.fs_bindings) = (vs_bindings, fs_bindings);
                Kind::Graphics(d)
            }
            (Stages::Compute { cs, bindings }, DeferredDesc::Compute) => Kind::Compute(ComputeDesc { cs: self.shader(&cs)?, bindings }),
            _ => return Err(Error::Invalid("deferred job stages do not match the request")),
        };
        let plan = self.plan_kind(&kind)?;
        Ok(Request { kind, plan })
    }

    /// The words of `id`.
    fn shader_words(&self, id: ShaderId) -> Option<Arc<[u32]>> {
        lock(&self.shaders).words.get(id.0 as usize).cloned()
    }

    /// Publishes `built` for `id` and wakes every `wait`.
    fn finish(&self, id: u32, built: Built) {
        let counter = if matches!(built.state, PipelineState::Ready(_)) { &self.stats.compiled } else { &self.stats.failed };
        if self.slots.get(id as usize).is_some_and(|s| s.set(built).is_ok()) {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        let _g = lock(&self.done_lock);
        self.done.notify_all();
    }
}

struct Shared<B: Backend> {
    core: Core,
    backend: B,
}

impl<B: Backend> Shared<B> {
    fn save_counted(&self) -> Result<()> {
        let r = self.backend.save();
        let c = if r.is_ok() { &self.core.stats.l2_saves } else { &self.core.stats.l2_save_errors };
        c.fetch_add(1, Ordering::Relaxed);
        r
    }
}

/// The compiler machinery over a backend.
struct Engine<B: Backend> {
    shared: Arc<Shared<B>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl<B: Backend> Engine<B> {
    fn start(backend: B, ctx: Ctx, l2: L2Status, workers: u32) -> Result<Self> {
        if workers == 0 {
            return Err(Error::Invalid("a pipeline compiler needs at least one worker"));
        }
        let shared = Arc::new(Shared { core: Core::new(ctx, l2), backend });
        let mut handles = Vec::with_capacity(workers as usize);
        for i in 0..workers {
            let s = shared.clone();
            match std::thread::Builder::new().name(format!("biscuit-pso-{i}")).spawn(move || worker(&s)) {
                Ok(h) => handles.push(h),
                Err(_) => {
                    let this = Self { shared, workers: Mutex::new(handles) };
                    this.stop();
                    return Err(Error::Invalid("could not spawn a pipeline compiler worker"));
                }
            }
        }
        Ok(Self { shared, workers: Mutex::new(handles) })
    }

    fn core(&self) -> &Core {
        &self.shared.core
    }

    fn shader(&self, spirv: &[u32]) -> Result<ShaderId> {
        self.core().shader(spirv)
    }

    /// Validates and enqueues `kind` once (deduplicated by full equality).
    fn request_kind(&self, kind: Kind) -> Result<PipelineId> {
        let c = self.core();
        c.stats.requests.fetch_add(1, Ordering::Relaxed);
        if let Some(&id) = lock(&c.requests).map.get(&kind) {
            c.stats.dedup_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(PipelineId(id));
        }
        let plan = c.plan_kind(&kind)?;
        let id = {
            let mut r = lock(&c.requests);
            if let Some(&id) = r.map.get(&kind) {
                c.stats.dedup_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(PipelineId(id));
            }
            if r.list.len() >= MAX_PIPELINES {
                return Err(Error::Invalid("pipeline slab full"));
            }
            let id = r.list.len() as u32;
            r.list.push(Some(Arc::new(Request { kind: kind.clone(), plan })));
            r.map.insert(kind, id);
            id
        };
        self.enqueue(id);
        Ok(PipelineId(id))
    }

    fn request(&self, desc: &GraphicsDesc) -> Result<PipelineId> {
        self.request_kind(Kind::Graphics(desc.clone()))
    }

    fn request_compute(&self, desc: &ComputeDesc) -> Result<PipelineId> {
        self.request_kind(Kind::Compute(desc.clone()))
    }

    /// Enqueues `job` (never deduplicated: the caller keys its own requests); returns at once in `Pending`.
    fn request_deferred(&self, job: DeferredJob, desc: DeferredDesc) -> Result<PipelineId> {
        let c = self.core();
        c.stats.requests.fetch_add(1, Ordering::Relaxed);
        let id = {
            let mut r = lock(&c.requests);
            if r.list.len() >= MAX_PIPELINES {
                return Err(Error::Invalid("pipeline slab full"));
            }
            let id = r.list.len() as u32;
            r.list.push(None);
            r.jobs.insert(id, (job, desc));
            id
        };
        self.enqueue(id);
        Ok(PipelineId(id))
    }

    fn enqueue(&self, id: u32) {
        let c = self.core();
        let stopped = {
            let mut q = lock(&c.queue);
            if q.stop {
                true
            } else {
                q.jobs.push_back(id);
                false
            }
        };
        if stopped {
            lock(&c.requests).jobs.remove(&id);
            c.finish(id, Built::failed(CANCELLED));
        } else {
            c.work.notify_one();
        }
    }

    fn get(&self, id: PipelineId) -> Option<Built> {
        self.core().slots.get(id.0 as usize).and_then(OnceLock::get).copied()
    }

    fn poll(&self, id: PipelineId) -> PipelineState {
        match self.core().slots.get(id.0 as usize) {
            Some(s) => s.get().map_or(PipelineState::Pending, |b| b.state),
            None => PipelineState::Failed(vk::Result::ERROR_UNKNOWN),
        }
    }

    fn wait(&self, id: PipelineId) -> PipelineState {
        let c = self.core();
        let Some(slot) = c.slots.get(id.0 as usize) else { return PipelineState::Failed(vk::Result::ERROR_UNKNOWN) };
        if id.0 as usize >= lock(&c.requests).list.len() {
            return PipelineState::Failed(vk::Result::ERROR_UNKNOWN);
        }
        let mut g = lock(&c.done_lock);
        loop {
            if let Some(b) = slot.get() {
                return b.state;
            }
            g = c.done.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn stats(&self) -> CompileStats {
        let s = &self.core().stats;
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        CompileStats {
            requests: l(&s.requests),
            dedup_hits: l(&s.dedup_hits),
            shaders: l(&s.shaders),
            shader_dedup_hits: l(&s.shader_dedup_hits),
            compiled: l(&s.compiled),
            failed: l(&s.failed),
            max_compile_ns: l(&s.max_compile_ns),
            total_compile_ns: l(&s.total_compile_ns),
            feedback: s.feedback.snapshot(),
            l2: self.core().l2,
            l2_saves: l(&s.l2_saves),
            l2_save_errors: l(&s.l2_save_errors),
        }
    }

    /// Stops accepting work, lets in-flight compiles finish, marks the queued requests `Failed(CANCELLED)` and joins
    /// the workers. Idempotent.
    fn stop(&self) {
        let c = self.core();
        let queued: Vec<u32> = {
            let mut q = lock(&c.queue);
            q.stop = true;
            q.jobs.drain(..).collect()
        };
        c.work.notify_all();
        lock(&c.requests).jobs.clear();
        for id in queued {
            c.finish(id, Built::failed(CANCELLED));
        }
        let handles: Vec<JoinHandle<()>> = lock(&self.workers).drain(..).collect();
        for h in handles {
            let _ = h.join();
        }
    }
}

impl<B: Backend> Drop for Engine<B> {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Worker loop: take a job, build it, publish it; save the L2 cache after each `SAVE_EVERY` new pipelines.
fn worker<B: Backend>(s: &Shared<B>) {
    let c = &s.core;
    loop {
        let id = {
            let mut q = lock(&c.queue);
            loop {
                if q.stop {
                    return;
                }
                if let Some(id) = q.jobs.pop_front() {
                    break id;
                }
                q = c.work.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let (ready, job) = {
            let mut r = lock(&c.requests);
            let ready = r.list.get(id as usize).cloned().flatten();
            (ready, r.jobs.remove(&id))
        };
        let req = match (ready, job) {
            (Some(req), _) => req,
            (None, Some((job, desc))) => match c.resolve_deferred(job, desc) {
                Ok(req) => {
                    let req = Arc::new(req);
                    if let Some(slot) = lock(&c.requests).list.get_mut(id as usize) {
                        *slot = Some(req.clone());
                    }
                    req
                }
                Err(_) => {
                    c.finish(id, Built::failed(vk::Result::ERROR_INITIALIZATION_FAILED));
                    continue;
                }
            },
            (None, None) => {
                c.finish(id, Built::failed(vk::Result::ERROR_UNKNOWN));
                continue;
            }
        };
        let t = Instant::now();
        let built = s.backend.compile(c, &req);
        let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
        c.stats.max_compile_ns.fetch_max(ns, Ordering::Relaxed);
        c.stats.total_compile_ns.fetch_add(ns, Ordering::Relaxed);
        let ready = matches!(built.state, PipelineState::Ready(_));
        c.finish(id, built);
        if ready && (c.stats.since_save.fetch_add(1, Ordering::Relaxed) + 1) % SAVE_EVERY == 0 {
            let _ = s.save_counted();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Vulkan backend
// ---------------------------------------------------------------------------------------------------------------------

type ModuleSlot = OnceLock<std::result::Result<vk::ShaderModule, vk::Result>>;

struct VkBackend {
    _owner: Arc<DeviceOwner>,
    device: ash::Device,
    cache: vk::PipelineCache,
    identity: DeviceIdentity,
    l2_path: Option<PathBuf>,
    modules: Box<[ModuleSlot]>,
    layouts: Mutex<HashMap<LayoutPlan, (vk::DescriptorSetLayout, vk::PipelineLayout)>>,
    save_lock: Mutex<()>,
    tmp_counter: AtomicU64,
}

fn descriptor_type(k: DescKind) -> vk::DescriptorType {
    match k {
        DescKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        DescKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        DescKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        DescKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        DescKind::Sampler => vk::DescriptorType::SAMPLER,
    }
}

/// Has a depth aspect / a stencil aspect.
fn depth_stencil(f: vk::Format) -> (bool, bool) {
    type F = vk::Format;
    match f {
        F::D16_UNORM | F::X8_D24_UNORM_PACK32 | F::D32_SFLOAT => (true, false),
        F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => (true, true),
        F::S8_UINT => (false, true),
        _ => (false, false),
    }
}

impl VkBackend {
    fn module(&self, core: &Core, id: ShaderId) -> std::result::Result<vk::ShaderModule, vk::Result> {
        let slot = self.modules.get(id.0 as usize).ok_or(vk::Result::ERROR_UNKNOWN)?;
        *slot.get_or_init(|| {
            let words = core.shader_words(id).ok_or(vk::Result::ERROR_UNKNOWN)?;
            // SAFETY: the words start with the SPIR-V magic (checked by `shader`); destroyed at shutdown.
            unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
        })
    }

    fn layout(&self, plan: &LayoutPlan) -> std::result::Result<(vk::DescriptorSetLayout, vk::PipelineLayout), vk::Result> {
        if plan.mode == SetMode::Heap {
            return Ok((vk::DescriptorSetLayout::null(), vk::PipelineLayout::null()));
        }
        if let Some(&l) = lock(&self.layouts).get(plan) {
            return Ok(l);
        }
        let d = &self.device;
        let mut set = vk::DescriptorSetLayout::null();
        if !plan.bindings.is_empty() {
            let bindings: Vec<_> = plan
                .bindings
                .iter()
                .map(|&(b, k, n, st, _)| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(descriptor_type(k)).descriptor_count(n).stage_flags(st))
                .collect();
            let flags: Vec<_> = plan.bindings.iter().map(|b| b.4).collect();
            let mut flag_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let layout_flags = match plan.mode {
                SetMode::Push => vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR,
                _ if plan.update_after_bind() => vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL,
                _ => vk::DescriptorSetLayoutCreateFlags::empty(),
            };
            let mut info = vk::DescriptorSetLayoutCreateInfo::default().flags(layout_flags).bindings(&bindings);
            if flags.iter().any(|f| !f.is_empty()) {
                info = info.push_next(&mut flag_info);
            }
            // SAFETY: valid create info (push layouts carry no update-after-bind flag, `plan`); destroyed at shutdown.
            set = unsafe { d.create_descriptor_set_layout(&info, None)? };
        }
        let sets = [set];
        let ranges = [vk::PushConstantRange { stage_flags: plan.push.0, offset: 0, size: plan.push.1 }];
        let mut info = vk::PipelineLayoutCreateInfo::default();
        if set != vk::DescriptorSetLayout::null() {
            info = info.set_layouts(&sets);
        }
        if plan.push.1 > 0 {
            info = info.push_constant_ranges(&ranges);
        }
        // SAFETY: valid create info; destroyed at shutdown (with `set` on failure here).
        let layout = match unsafe { d.create_pipeline_layout(&info, None) } {
            Ok(l) => l,
            Err(e) => {
                // SAFETY: unused set layout created above.
                unsafe { d.destroy_descriptor_set_layout(set, None) };
                return Err(e);
            }
        };
        let mut map = lock(&self.layouts);
        if let Some(&existing) = map.get(plan) {
            drop(map);
            // SAFETY: another worker raced us to the same plan; ours is unused.
            unsafe {
                d.destroy_pipeline_layout(layout, None);
                d.destroy_descriptor_set_layout(set, None);
            }
            return Ok(existing);
        }
        map.insert(plan.clone(), (set, layout));
        Ok((set, layout))
    }

    fn build(&self, core: &Core, req: &Request) -> std::result::Result<Built, vk::Result> {
        let desc = match &req.kind {
            Kind::Graphics(d) => d,
            Kind::Compute(d) => return self.build_compute(core, d, &req.plan),
        };
        let (vs, fs) = (self.module(core, desc.vs)?, self.module(core, desc.fs)?);
        let (set_layout, layout) = self.layout(&req.plan)?;
        let heap = req.plan.mode == SetMode::Heap;
        let (vmap, fmap) = if heap { (heap_mappings(&desc.vs_bindings), heap_mappings(&desc.fs_bindings)) } else { (Vec::new(), Vec::new()) };
        let map_info = |m: &[ext::DescriptorSetAndBindingMapping]| ext::ShaderDescriptorSetAndBindingMappingInfo {
            s_type: ext::STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO,
            p_next: std::ptr::null(),
            mapping_count: m.len() as u32,
            p_mappings: m.as_ptr(),
        };
        let (mut vinfo, mut finfo) = (map_info(&vmap), map_info(&fmap));
        let (vstage, fstage) = (vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT);
        let sg = core.ctx.subgroup;
        let mut vsize = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(sg.required(vstage, desc.vs_bindings.required_subgroup_size).unwrap_or(0));
        let mut fsize = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(sg.required(fstage, desc.fs_bindings.required_subgroup_size).unwrap_or(0));
        let mut v = vk::PipelineShaderStageCreateInfo::default().stage(vstage).module(vs).name(c"main");
        let mut f = vk::PipelineShaderStageCreateInfo::default().stage(fstage).module(fs).name(c"main");
        if heap {
            v = v.push_next(&mut vinfo);
            f = f.push_next(&mut finfo);
        }
        if vsize.required_subgroup_size != 0 {
            v = v.push_next(&mut vsize);
        }
        if fsize.required_subgroup_size != 0 {
            f = f.push_next(&mut fsize);
        }
        let stages = [v, f];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(desc.topology);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(desc.cull).front_face(desc.front_face).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(desc.samples);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(desc.depth_test).depth_write_enable(desc.depth_write).depth_compare_op(desc.depth_compare);
        let att: Vec<_> = desc
            .blend
            .iter()
            .map(|b| {
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(b.enable)
                    .src_color_blend_factor(b.src_color)
                    .dst_color_blend_factor(b.dst_color)
                    .color_blend_op(b.color_op)
                    .src_alpha_blend_factor(b.src_alpha)
                    .dst_alpha_blend_factor(b.dst_alpha)
                    .alpha_blend_op(b.alpha_op)
                    .color_write_mask(b.write_mask)
            })
            .collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let (has_depth, has_stencil) = depth_stencil(desc.depth_format);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&desc.color_formats)
            .depth_attachment_format(if has_depth { desc.depth_format } else { vk::Format::UNDEFINED })
            .stencil_attachment_format(if has_stencil { desc.depth_format } else { vk::Format::UNDEFINED });
        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(ext::PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT);
        let mut feedback = vk::PipelineCreationFeedback::default();
        let mut fb = vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layout)
            .push_next(&mut rendering)
            .push_next(&mut fb);
        if heap {
            info = info.push_next(&mut flags2);
        }
        // SAFETY: every create-info struct outlives the call; the cache is internally synchronized; the pipeline is
        // destroyed at shutdown.
        let pipes = unsafe { self.device.create_graphics_pipelines(self.cache, &[info], None) }.map_err(|(_, e)| e)?;
        let pipe = pipes.first().copied().ok_or(vk::Result::ERROR_UNKNOWN)?;
        core.record_feedback(&feedback);
        Ok(Built { state: PipelineState::Ready(pipe), layout, set_layout })
    }

    /// Destroys every object.
    ///
    /// # Safety
    /// Workers joined; no pending GPU work uses the pipelines.
    unsafe fn destroy(&self, core: &Core) {
        let d = &self.device;
        // SAFETY: caller contract; each handle was created from `d` and is destroyed once.
        unsafe {
            for slot in core.slots.iter() {
                if let Some(Built { state: PipelineState::Ready(p), .. }) = slot.get() {
                    d.destroy_pipeline(*p, None);
                }
            }
            for (set, layout) in lock(&self.layouts).drain().map(|(_, v)| v) {
                d.destroy_pipeline_layout(layout, None);
                d.destroy_descriptor_set_layout(set, None);
            }
            for m in self.modules.iter() {
                if let Some(Ok(m)) = m.get() {
                    d.destroy_shader_module(*m, None);
                }
            }
            d.destroy_pipeline_cache(self.cache, None);
        }
    }
}

impl Backend for VkBackend {
    fn compile(&self, core: &Core, req: &Request) -> Built {
        self.build(core, req).unwrap_or_else(Built::failed)
    }

    fn save(&self) -> Result<()> {
        let Some(path) = &self.l2_path else { return Ok(()) };
        let _g = lock(&self.save_lock);
        // SAFETY: live cache; `vkGetPipelineCacheData` is safe concurrently with pipeline creation (internally
        // synchronized cache [A]).
        let data = unsafe { self.device.get_pipeline_cache_data(self.cache)? };
        let n = self.tmp_counter.fetch_add(1, Ordering::Relaxed);
        store_l2(path, &self.identity, &data, n).map_err(|_| Error::Invalid("L2 cache write failed"))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Public compiler
// ---------------------------------------------------------------------------------------------------------------------

/// Asynchronous graphics-pipeline compiler over one shared `VkPipelineCache` with L2 persistence (spec 15 §6).
/// `Send + Sync`: share it by reference between the submit thread (`request`, `poll`) and loaders (`wait`, `save`).
/// End it with [`PipelineCompiler::shutdown`]; a plain drop joins the workers but leaks its Vulkan objects (it cannot
/// know the GPU is done with them).
pub struct PipelineCompiler {
    engine: Engine<VkBackend>,
}

impl PipelineCompiler {
    /// Loads (or starts) the L2 cache of `dev` under `dir` (`None`: memory only) and starts `workers` threads.
    /// Layouts use the descriptor heap whenever the device has it.
    pub fn new(dev: &Device, dir: Option<&Path>, workers: u32) -> Result<Self> {
        Self::with_heap(dev, dir, workers, dev.binding.heap.is_some())
    }

    /// As [`PipelineCompiler::new`], with the descriptor backend chosen by the caller: `heap` false plans push or
    /// set layouts even on a device with `VK_EXT_descriptor_heap` (spec 19 G2 push fallback); `heap` true without the
    /// extension is `Invalid`.
    pub fn with_heap(dev: &Device, dir: Option<&Path>, workers: u32, heap: bool) -> Result<Self> {
        if heap && dev.binding.heap.is_none() {
            return Err(Error::Invalid("descriptor heap not enabled"));
        }
        if workers == 0 {
            return Err(Error::Invalid("a pipeline compiler needs at least one worker"));
        }
        let identity = dev.identity;
        let l2_path = dir.map(|d| l2_path(d, &identity));
        let (initial, mut status) = match &l2_path {
            Some(p) => load_l2(p, &identity),
            None => (None, L2Status::Disabled),
        };
        let create = |data: &[u8]| {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
            // SAFETY: `data` is empty or a payload whose driver header matches this device (`decode_l2`); destroyed at
            // shutdown.
            unsafe { dev.device.create_pipeline_cache(&info, None) }
        };
        let cache = match initial.as_deref().map(create) {
            Some(Ok(c)) => c,
            Some(Err(_)) => {
                status = L2Status::Rejected(L2Reject::DriverHeader);
                create(&[])?
            }
            None => create(&[])?,
        };
        let b = &dev.binding;
        let ctx = Ctx {
            heap_push: b.heap.filter(|_| heap).map(|h| h.max_push_data),
            push_descriptors: dev.push_descriptor.as_ref().and(b.max_push_descriptors),
            partially_bound: b.indexing.partially_bound,
            sampled_update_after_bind: b.indexing.sampled_image_update_after_bind,
            max_update_after_bind_sampled_per_stage: b.indexing.max_per_stage_update_after_bind_sampled_images,
            max_push_constants: b.max_push_constants,
            independent_blend: dev.graphics.independent_blend,
            subgroup: SubgroupCtx::from_caps(&dev.shader),
        };
        let backend = VkBackend {
            _owner: dev.owner.clone(),
            device: dev.device.clone(),
            cache,
            identity,
            l2_path,
            modules: (0..MAX_SHADERS).map(|_| OnceLock::new()).collect(),
            layouts: Mutex::default(),
            save_lock: Mutex::new(()),
            tmp_counter: AtomicU64::new(0),
        };
        match Engine::start(backend, ctx, status, workers) {
            Ok(engine) => Ok(Self { engine }),
            Err(e) => {
                // SAFETY: no worker ran; the cache is unused.
                unsafe { dev.device.destroy_pipeline_cache(cache, None) };
                Err(e)
            }
        }
    }

    /// Registers a SPIR-V module, deduplicated by full word compare; the module is built on a worker when a pipeline
    /// first needs it. `Invalid` for words without the SPIR-V magic or a full table.
    pub fn shader(&self, spirv: &[u32]) -> Result<ShaderId> {
        self.engine.shader(spirv)
    }

    /// Requests a pipeline, deduplicated by full `GraphicsDesc` equality: a new description is validated and enqueued
    /// once. `Invalid` for a description outside the documented surface, an unknown shader or a full slab.
    pub fn request(&self, desc: &GraphicsDesc) -> Result<PipelineId> {
        self.engine.request(desc)
    }

    /// Requests a compute pipeline, deduplicated by full `ComputeDesc` equality (spec 19 G1). Returns at once in
    /// `Pending`.
    pub fn request_compute(&self, desc: &ComputeDesc) -> Result<PipelineId> {
        self.engine.request_compute(desc)
    }

    /// Requests a pipeline whose stages `job` produces on a compiler worker before the Vulkan compile (spec 19 G1):
    /// lifting runs off the caller. Never deduplicated. Returns at once in `Pending`; a failing job, or stages that do
    /// not fit `desc`, end in `Failed(ERROR_INITIALIZATION_FAILED)`.
    pub fn request_deferred(&self, job: DeferredJob, desc: DeferredDesc) -> Result<PipelineId> {
        self.engine.request_deferred(job, desc)
    }

    /// The state of `id`: one atomic load, no lock, no Vulkan call. What to do with `Pending` is the caller's policy.
    pub fn poll(&self, id: PipelineId) -> PipelineState {
        self.engine.poll(id)
    }

    /// Blocks until `id` is built or failed. Load screens, harness warm-up and recording threads (spec 19 C5) only,
    /// never the submit thread.
    pub fn wait(&self, id: PipelineId) -> PipelineState {
        self.engine.wait(id)
    }

    /// The pipeline layout and set-0 layout of a finished `id` (both null on the descriptor-heap path; the set layout
    /// null when the pipeline has no set-0 binding). `None` while pending or after a failure.
    pub fn layout(&self, id: PipelineId) -> Option<(vk::PipelineLayout, vk::DescriptorSetLayout)> {
        self.engine.get(id).filter(|b| matches!(b.state, PipelineState::Ready(_))).map(|b| (b.layout, b.set_layout))
    }

    /// Counters and the L2 load outcome.
    pub fn stats(&self) -> CompileStats {
        self.engine.stats()
    }

    /// Writes the L2 file now (no-op without a directory). Never call it on the submit thread.
    pub fn save(&self) -> Result<()> {
        self.engine.shared.save_counted()
    }

    /// Stops accepting, finishes in-flight compiles, marks the queued ones `Failed(CANCELLED)`, joins the workers,
    /// saves the L2 file, then destroys pipelines, layouts, modules and the cache. Returns the save result.
    ///
    /// # Safety
    /// No pending GPU work uses a pipeline or layout of this compiler.
    pub unsafe fn shutdown(self) -> Result<()> {
        self.engine.stop();
        let saved = self.engine.shared.save_counted();
        // SAFETY: workers joined; caller contract.
        unsafe { self.engine.shared.backend.destroy(&self.engine.shared.core) };
        saved
    }
}

const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<PipelineCompiler>();
};

mod compute;
mod feedback;

pub use compute::{ComputeDesc, DeferredDesc, DeferredJob, Stages};
use compute::heap_mappings;
pub use feedback::CacheFeedback;
use feedback::FeedbackCounters;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;


    fn ctx() -> Ctx {
        Ctx {
            push_descriptors: Some(32),
            partially_bound: true,
            sampled_update_after_bind: true,
            max_update_after_bind_sampled_per_stage: 1 << 20,
            max_push_constants: 256,
            subgroup: SubgroupCtx { control: true, stages: vk::ShaderStageFlags::COMPUTE, min: 32, max: 64 },
            ..Ctx::default()
        }
    }

    fn sampled(binding: u32, count: u32, source: DescSource) -> DescBinding {
        DescBinding { binding, kind: DescKind::SampledImage, count, source }
    }

    #[test]
    fn layout_plans() -> Result<()> {
        let mut d = GraphicsDesc::new(ShaderId(0), ShaderId(1)).color(vk::Format::R8G8B8A8_UNORM, BlendState::REPLACE);
        d.vs_bindings.bindings.push(DescBinding { binding: 0, kind: DescKind::UniformBuffer, count: 1, source: DescSource::Set });
        d.fs_bindings.bindings.push(sampled(1, 8, DescSource::Set));
        d.fs_bindings.push_bytes = 16;
        let p = plan(&d, &ctx())?;
        assert_eq!(p.mode, SetMode::Push, "9 descriptors fit 32 push descriptors");
        assert_eq!(p.bindings[1].4, vk::DescriptorBindingFlags::PARTIALLY_BOUND, "no update-after-bind on a push layout");
        assert_eq!(p.push, (vk::ShaderStageFlags::FRAGMENT, 16));
        d.fs_bindings.bindings[0].count = 1024;
        let p = plan(&d, &ctx())?;
        assert_eq!(p.mode, SetMode::Sets, "bindless table above maxPushDescriptors");
        assert!(p.update_after_bind() && p.bindings[1].4.contains(vk::DescriptorBindingFlags::PARTIALLY_BOUND));
        d.vs_bindings.bindings.push(sampled(1, 1024, DescSource::Set));
        assert_eq!(plan(&d, &ctx())?.bindings[1].3, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, "stages merged");
        d.vs_bindings.bindings[1].count = 4;
        assert!(plan(&d, &ctx()).is_err(), "one binding, two counts");
        d.vs_bindings.bindings.pop();
        assert!(plan(&d, &Ctx { max_update_after_bind_sampled_per_stage: 512, ..ctx() }).is_err(), "per-stage limit");
        d.fs_bindings.bindings[0].source = DescSource::Heap { offset: 0, stride: 32 };
        assert!(plan(&d, &ctx()).is_err(), "heap source on the set path");
        let heap = Ctx { heap_push: Some(256), ..ctx() };
        assert!(plan(&d, &heap).is_err(), "set-sourced UBO on the heap path");
        d.vs_bindings.bindings[0].source = DescSource::PushAddress { push_offset: 16 };
        assert_eq!(plan(&d, &heap)?.mode, SetMode::Heap);
        let mut bad = d.clone();
        bad.blend.clear();
        assert!(plan(&bad, &heap).is_err(), "blend per target");
        bad = d.clone();
        bad.samples = vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
        assert!(plan(&bad, &heap).is_err(), "one sample bit");
        Ok(())
    }

    /// The iGPU lists `COMPUTE` only: VS / FS never get a required subgroup size there.
    #[test]
    fn subgroup_size_only_where_listed() {
        let amd = SubgroupCtx { control: true, stages: vk::ShaderStageFlags::COMPUTE, min: 32, max: 64 };
        assert_eq!(amd.required(vk::ShaderStageFlags::VERTEX, Some(64)), None);
        assert_eq!(amd.required(vk::ShaderStageFlags::FRAGMENT, Some(32)), None);
        assert_eq!(amd.required(vk::ShaderStageFlags::COMPUTE, Some(64)), Some(64));
        let all = SubgroupCtx { stages: vk::ShaderStageFlags::ALL, ..amd };
        assert_eq!(all.required(vk::ShaderStageFlags::FRAGMENT, Some(32)), Some(32));
        assert_eq!(all.required(vk::ShaderStageFlags::FRAGMENT, Some(128)), None, "outside min..max");
        assert_eq!(all.required(vk::ShaderStageFlags::FRAGMENT, None), None);
    }

    /// Stand-in backend: reports each compile start, blocks until the gate opens, fails descriptions without targets.
    struct Gate {
        started: Mutex<mpsc::Sender<u32>>,
        open: Mutex<bool>,
        cv: Condvar,
        saves: AtomicU64,
    }

    impl Gate {
        fn new() -> (Self, mpsc::Receiver<u32>) {
            let (tx, rx) = mpsc::channel();
            (Self { started: Mutex::new(tx), open: Mutex::new(false), cv: Condvar::new(), saves: AtomicU64::new(0) }, rx)
        }

        fn release(&self) {
            *lock(&self.open) = true;
            self.cv.notify_all();
        }
    }

    impl Backend for Gate {
        fn compile(&self, _: &Core, req: &Request) -> Built {
            let Some(desc) = req.graphics() else { return Built::failed(vk::Result::ERROR_UNKNOWN) };
            let _ = lock(&self.started).send(desc.vs.0);
            let mut g = lock(&self.open);
            while !*g {
                g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
            if desc.color_formats.is_empty() {
                return Built::failed(vk::Result::ERROR_UNKNOWN);
            }
            let raw = 0x1000 + u64::from(desc.vs.0);
            Built { state: PipelineState::Ready(ash::vk::Handle::from_raw(raw)), layout: vk::PipelineLayout::null(), set_layout: vk::DescriptorSetLayout::null() }
        }

        fn save(&self) -> Result<()> {
            self.saves.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    fn spirv(tag: u32) -> [u32; 5] {
        [SPIRV_MAGIC, 0x0001_0600, 0, tag, 0]
    }

    #[test]
    fn dedup_and_async_states() -> Result<()> {
        let (gate, started) = Gate::new();
        let e = Engine::start(gate, ctx(), L2Status::Disabled, 2)?;
        let (a, b) = (e.shader(&spirv(1))?, e.shader(&spirv(2))?);
        assert_eq!(e.shader(&spirv(1))?, a, "full word compare dedup");
        assert_ne!(a, b);
        assert!(e.shader(&[1, 2, 3]).is_err(), "no SPIR-V magic");
        let desc = GraphicsDesc::new(a, b).color(vk::Format::B8G8R8A8_UNORM, BlendState::REPLACE);
        let p = e.request(&desc)?;
        assert_eq!(e.request(&desc.clone())?, p, "full description dedup");
        assert!(e.request(&GraphicsDesc::new(a, ShaderId(99))).is_err(), "unknown shader");
        assert_eq!(started.recv().ok(), Some(a.0), "enqueued once and picked up by a worker");
        assert_eq!(e.poll(p), PipelineState::Pending);
        let failing = e.request(&GraphicsDesc::new(b, a))?;
        e.shared.backend.release();
        assert_eq!(e.wait(p), PipelineState::Ready(ash::vk::Handle::from_raw(0x1000 + u64::from(a.0))));
        assert_eq!(e.poll(p), e.wait(p));
        assert_eq!(e.wait(failing), PipelineState::Failed(vk::Result::ERROR_UNKNOWN));
        assert_eq!(e.poll(PipelineId(MAX_PIPELINES as u32)), PipelineState::Failed(vk::Result::ERROR_UNKNOWN));
        let s = e.stats();
        assert_eq!((s.requests, s.dedup_hits, s.compiled, s.failed), (4, 1, 1, 1));
        assert_eq!((s.shaders, s.shader_dedup_hits), (3, 1));
        assert!(started.try_recv().ok() == Some(b.0) && started.try_recv().is_err(), "each description compiled once");
        Ok(())
    }

    /// Shutdown: the in-flight compile finishes, the queued ones become `Failed(CANCELLED)`, workers join.
    #[test]
    fn shutdown_finishes_in_flight_and_cancels_queued() -> Result<()> {
        let (gate, started) = Gate::new();
        let e = Arc::new(Engine::start(gate, ctx(), L2Status::Cold, 1)?);
        let ids: Vec<ShaderId> = (0..3).map(|t| e.shader(&spirv(t))).collect::<Result<_>>()?;
        let desc = |s: ShaderId| GraphicsDesc::new(s, s).color(vk::Format::R8G8B8A8_UNORM, BlendState::REPLACE);
        let first = e.request(&desc(ids[0]))?;
        assert_eq!(started.recv().ok(), Some(ids[0].0), "the only worker is busy with the first");
        let queued = [e.request(&desc(ids[1]))?, e.request(&desc(ids[2]))?];
        let stopper = {
            let e = e.clone();
            std::thread::spawn(move || e.stop())
        };
        assert_eq!(e.wait(queued[0]), PipelineState::Failed(CANCELLED), "queued work is cancelled before the join");
        // `stop` cancels queued jobs one by one, so the second is awaited too (polling it raced under load).
        assert_eq!(e.wait(queued[1]), PipelineState::Failed(CANCELLED));
        assert_eq!(e.poll(first), PipelineState::Pending, "in flight");
        e.shared.backend.release();
        assert!(stopper.join().is_ok());
        assert!(matches!(e.poll(first), PipelineState::Ready(_)), "in-flight compile finished");
        assert!(lock(&e.workers).is_empty(), "workers joined");
        assert!(started.try_recv().is_err(), "cancelled work never reached the backend");
        assert_eq!((e.stats().compiled, e.stats().failed, e.stats().l2), (1, 2, L2Status::Cold));
        e.stop();
        Ok(())
    }

    /// A worker saves the L2 cache after each `SAVE_EVERY` new pipelines.
    #[test]
    fn periodic_save() -> Result<()> {
        let (gate, _started) = Gate::new();
        gate.release();
        let e = Engine::start(gate, ctx(), L2Status::Disabled, 2)?;
        let s = e.shader(&spirv(7))?;
        let desc = |n: u32| {
            let mut d = GraphicsDesc::new(s, s).color(vk::Format::R8G8B8A8_UNORM, BlendState { write_mask: vk::ColorComponentFlags::from_raw(n & 0xf), ..BlendState::REPLACE });
            d.depth_compare = vk::CompareOp::from_raw((n >> 4) as i32);
            d
        };
        let ids: Vec<PipelineId> = (0..SAVE_EVERY as u32 + 1).map(|n| e.request(&desc(n))).collect::<Result<_>>()?;
        for &id in &ids {
            assert!(matches!(e.wait(id), PipelineState::Ready(_)));
        }
        e.stop();
        assert_eq!(e.stats().compiled, SAVE_EVERY + 1, "65 distinct descriptions");
        assert_eq!(e.shared.backend.saves.load(Ordering::Relaxed), 1, "one save after the 64th new pipeline");
        assert_eq!(e.stats().l2_saves, 1);
        Ok(())
    }
}
