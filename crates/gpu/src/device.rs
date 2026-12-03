//! Device selection and creation.
//!
//! A device qualifies when it has Vulkan 1.3, buffer device address, timeline semaphores, synchronization2, dynamic
//! rendering, sparse binding with sparse buffer residency, and one queue family with graphics, compute and sparse binding. Among those, the
//! preference is discrete over integrated, then the largest device-local heap. Never an index. Tools that need a
//! specific device (the iGPU shader oracle) pass its UUID.
//!
//! Validation layers are enabled from the environment (`VK_INSTANCE_LAYERS`), never by this code.
//!
//! Queues: up to three on the main family (work, binds, async stream), plus queue 0 of the first compute-only and
//! the first transfer-only family when the device has them (`dedicated_compute`, `dedicated_transfer`, Slice 4.5),
//! plus up to two further main-family queues (`main_extra`) when the family has them. Slice 7 (spec 19 G5): guest
//! DIRECT / COMPUTE / COPY queues map onto these ([`Device::guest_queue`], [`Device::guest_submitter`]); work on a
//! different family needs queue family ownership transfers for exclusive resources (`qfot`).
//!
//! Presentation (Slice 5, spec 15 §5): [`Device::new_presenting`] enables the surface instance extensions, creates the
//! surface from the caller's window first, and qualifies only devices whose main family can present to it. The surface
//! is owned by the device owner and destroyed after the device, before the instance. [`Device::new`] stays headless.

use crate::caps::{BindFacts, BindingCaps, DeviceIdentity, Facts, GraphicsCaps, HeapCaps, IndexingCaps, MemCaps, ShaderCaps};
use crate::ext;
use crate::image_caps::{self, ImageCaps};
use crate::memory::Timeline;
use crate::submit::Submitter;
use crate::wsi::{Window, Wsi};
use ash::vk;
use biscuit_mem::policy::Coherency;
use biscuit_mem::timeline::QueueId;
use std::ffi::{CStr, c_char};
use std::sync::Arc;

/// Which device to open.
#[derive(Clone, Copy, Debug)]
pub enum Choice {
    /// The best qualifying device by the preference above.
    Best,
    /// The qualifying device with this `deviceUUID`.
    Uuid([u8; vk::UUID_SIZE]),
}

/// Errors from device creation and GPU-side helpers.
#[derive(Debug)]
pub enum Error {
    /// The Vulkan loader could not be loaded.
    Loader(String),
    /// No device meets the requirements (or matches the UUID).
    NoDevice,
    /// The sparse window has no usable memory type.
    NoWindowType,
    /// A Vulkan call failed.
    Vk(vk::Result),
    /// A request outside the documented limits.
    Invalid(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Loader(e) => write!(f, "Vulkan loader: {e}"),
            Self::NoDevice => write!(f, "no Vulkan device meets the requirements"),
            Self::NoWindowType => write!(f, "no memory type is accepted by a sparse device-address buffer"),
            Self::Vk(e) => write!(f, "Vulkan: {e}"),
            Self::Invalid(what) => write!(f, "invalid request: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<vk::Result> for Error {
    fn from(e: vk::Result) -> Self {
        Self::Vk(e)
    }
}

/// Result type of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Owns the `VkDevice` and `VkInstance`: destroys them when the last [`Device`] or device child holding it is dropped,
/// so a safe drop order can never destroy the device before an object that frees handles of it in its own `Drop`.
pub(crate) struct DeviceOwner {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    /// The presentation surface of [`Device::new_presenting`]; destroyed after the device, before the instance.
    surface: Option<(ash::khr::surface::Instance, vk::SurfaceKHR)>,
}

impl Drop for DeviceOwner {
    /// Runs after every holder is gone. Objects created from the device that hold no owner (the `destroy(self, dev)`
    /// types, tool-created objects) must have been destroyed by then; every swapchain of the surface too.
    fn drop(&mut self) {
        // SAFETY: last holder; idle device, children destroyed (holders' `Drop` ran first), device, then surface (no
        // swapchain left), then instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            if let Some((fns, surface)) = self.surface.take() {
                fns.destroy_surface(surface, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Everything [`Device::open`] selected, handed to [`Device::assemble`].
struct Opened {
    physical: vk::PhysicalDevice,
    family: u32,
    device: ash::Device,
    props: vk::PhysicalDeviceProperties,
    caps: MemCaps,
    binding: BindingCaps,
    shader: ShaderCaps,
    graphics: GraphicsCaps,
    import: bool,
    queue_count: u32,
    /// Main-family queues requested beyond `queue_count` (0..=2; only when `queue_count` is 3).
    extra: u32,
    image_caps: ImageCaps,
    swapchain: bool,
    swapchain_maintenance1: bool,
}

/// The surface a presenting device must reach (spec 15 §5 qualification).
struct PresentTarget<'a> {
    fns: &'a ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    surface_maint1: bool,
}

impl PresentTarget<'_> {
    /// `VK_KHR_swapchain` listed, the main family presents to the surface, and it has at least one format and present
    /// mode. A failed query counts as "cannot present".
    fn qualifies(&self, inst: &ash::Instance, pd: vk::PhysicalDevice, family: u32) -> bool {
        // SAFETY: `pd` came from `inst`; the surface was created from the same instance and is live.
        unsafe {
            let swapchain = inst
                .enumerate_device_extension_properties(pd)
                .is_ok_and(|e| e.iter().any(|x| x.extension_name_as_c_str().is_ok_and(|n| n == ash::khr::swapchain::NAME)));
            swapchain
                && self.fns.get_physical_device_surface_support(pd, family, self.surface).unwrap_or(false)
                && self.fns.get_physical_device_surface_formats(pd, self.surface).is_ok_and(|f| !f.is_empty())
                && self.fns.get_physical_device_surface_present_modes(pd, self.surface).is_ok_and(|m| !m.is_empty())
        }
    }
}

/// One opened device with its graphics + compute + sparse queues (all on one family).
pub struct Device {
    pub(crate) owner: Arc<DeviceOwner>,
    /// The instance.
    pub instance: ash::Instance,
    /// The physical device.
    pub physical: vk::PhysicalDevice,
    /// The logical device.
    pub device: ash::Device,
    /// The queue (graphics, compute, transfer, sparse binding).
    pub queue: vk::Queue,
    /// A second queue of the same family for sparse binds, or `queue` itself when the family has only one.
    /// On either queue, binds are ordered against work and each other only by timeline semaphores (spec 06 I2, I3).
    pub bind_queue: vk::Queue,
    /// `bind_queue` is a different queue from `queue`.
    pub separate_bind_queue: bool,
    /// Its family.
    pub family: u32,
    /// Device name, for logs.
    pub name: String,
    /// Driver name and version string, for logs.
    pub driver: String,
    /// Memory types and heaps.
    pub memory: vk::PhysicalDeviceMemoryProperties,
    /// Memory capabilities selected from queries.
    pub caps: MemCaps,
    /// Binding capabilities selected from queries (Slice 2).
    pub binding: BindingCaps,
    /// Subgroup and fp32 float-control capabilities (Slice 3).
    pub shader: ShaderCaps,
    /// Image capabilities: queue families, texture formats, sparse images, copy alignment.
    pub image_caps: ImageCaps,
    /// Queue 2 of `family`, free for async detile + copies (spec 12 §7), when the family has three or more queues.
    pub async_queue: Option<vk::Queue>,
    /// (family, queue 0) of the first compute family without graphics, when the device has one.
    pub dedicated_compute: Option<(u32, vk::Queue)>,
    /// (family, queue 0) of the first transfer family without graphics or compute, when the device has one.
    pub dedicated_transfer: Option<(u32, vk::Queue)>,
    /// Queues 3 and 4 of `family`, when it has them: guest COMPUTE / COPY queues on devices without dedicated
    /// families (spec 19 G5).
    pub main_extra: [Option<vk::Queue>; 2],
    /// `VK_EXT_external_memory_host` functions, when enabled.
    pub host_import: Option<ash::ext::external_memory_host::Device>,
    /// `VK_KHR_swapchain` is enabled on the device (Slice 5). Always true for a [`Device::new_presenting`] device; a
    /// headless device's instance has no surface extensions.
    pub swapchain: bool,
    /// Surface and swapchain functions of a [`Device::new_presenting`] device; `None` when headless.
    pub wsi: Option<Wsi>,
    /// Graphics-stage features and limits (Slice 5).
    pub graphics: GraphicsCaps,
    /// Vendor, device, driver version and pipeline-cache UUID (L2 cache identity).
    pub identity: DeviceIdentity,
    /// `VK_KHR_push_descriptor` functions, when enabled (`binding.max_push_descriptors` is `Some`).
    pub push_descriptor: Option<ash::khr::push_descriptor::Device>,
    /// `VK_EXT_descriptor_heap` functions, when enabled (`binding.heap` is `Some`).
    pub heap_fns: Option<ext::DescriptorHeapFns>,
}

/// A guest D3D12 queue type (spec 19 G5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestQueue {
    /// DIRECT: graphics, compute and copy.
    Direct,
    /// COMPUTE: compute and copy.
    Compute,
    /// COPY: copy only.
    Copy,
}

/// The host queue a guest queue submits on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueuePick {
    /// The queue.
    pub queue: vk::Queue,
    /// Its family.
    pub family: u32,
    /// Shared with DIRECT (`Device::queue`): every submit on it must be serialized with DIRECT's by the caller (the
    /// submission owner's lock, spec 19 D5), since a `VkQueue` is externally synchronized.
    pub shared: bool,
}

impl Device {
    /// The host queue of a guest queue of type `kind` (spec 19 G5): DIRECT on the work queue; COMPUTE on
    /// `dedicated_compute`, else a further main-family queue, else shared with DIRECT; COPY on `dedicated_transfer`,
    /// else a further main-family queue COMPUTE does not use, else shared with DIRECT. Every guest queue of one
    /// type shares its host queue.
    pub fn guest_queue(&self, kind: GuestQueue) -> QueuePick {
        let direct = QueuePick { queue: self.queue, family: self.family, shared: false };
        let main = |q: Option<vk::Queue>| q.map(|queue| QueuePick { queue, family: self.family, shared: false });
        let own = |d: Option<(u32, vk::Queue)>| d.map(|(family, queue)| QueuePick { queue, family, shared: false });
        let shared = QueuePick { shared: true, ..direct };
        let compute_extra = usize::from(self.dedicated_compute.is_none());
        match kind {
            GuestQueue::Direct => direct,
            GuestQueue::Compute => own(self.dedicated_compute).or(main(self.main_extra[0])).unwrap_or(shared),
            GuestQueue::Copy => own(self.dedicated_transfer).or(main(self.main_extra.get(compute_extra).copied().flatten())).unwrap_or(shared),
        }
    }

    /// The distinct families of the DIRECT, COMPUTE and COPY guest queues (DIRECT's first), and how many there are.
    /// A buffer every guest queue uses with no ownership transfer (the `H` imports, the staging ring) is `CONCURRENT`
    /// over them when there are several ([A] Vulkan 1.4: an `EXCLUSIVE` range used by a second family without a
    /// transfer has undefined contents).
    pub fn guest_families(&self) -> ([u32; 3], usize) {
        let mut out = [self.family; 3];
        let mut n = 1;
        for kind in [GuestQueue::Compute, GuestQueue::Copy] {
            let f = self.guest_queue(kind).family;
            if !out[..n].contains(&f) {
                out[n] = f;
                n += 1;
            }
        }
        (out, n)
    }

    /// One [`Submitter`] plus its timeline for a guest queue of type `kind` signalling `id` (spec 19 G5): the
    /// submitter's segment barrier is prepared and the timeline registered under `id`. Register the other timelines it
    /// waits on with [`Submitter::set_timeline`]. Destroy the timeline after the submitter's last submission completed.
    pub fn guest_submitter(&self, kind: GuestQueue, id: QueueId) -> Result<(Submitter, Timeline)> {
        let mut sub = Submitter::with_queue(self, self.guest_queue(kind).queue, id);
        sub.prepare_segments()?;
        let timeline = Timeline::new(self)?;
        sub.set_timeline(id, timeline.semaphore());
        Ok((sub, timeline))
    }

    /// The family of `queue` when it is one of this device's queues.
    pub fn family_of(&self, queue: vk::Queue) -> Option<u32> {
        let main = [Some(self.queue), Some(self.bind_queue), self.async_queue, self.main_extra[0], self.main_extra[1]];
        if main.contains(&Some(queue)) {
            return Some(self.family);
        }
        [self.dedicated_compute, self.dedicated_transfer].into_iter().flatten().find(|&(_, q)| q == queue).map(|(f, _)| f)
    }

    /// How CPU-written guest data reaches the GPU window (spec 05, spec 06): `Direct` when the sparse window takes a
    /// host-visible memory type ([`MemCaps::direct`]), else `Staged`.
    pub fn coherency(&self) -> Coherency {
        if self.caps.direct { Coherency::Direct } else { Coherency::Staged }
    }
}

/// Requirements and preference score of one physical device; `None` when it does not qualify.
fn qualify(inst: &ash::Instance, pd: vk::PhysicalDevice) -> Option<(u32, (u8, u64))> {
    // SAFETY: `pd` came from this instance.
    let props = unsafe { inst.get_physical_device_properties(pd) };
    if props.api_version < vk::API_VERSION_1_3 {
        return None;
    }
    let (mut f12, mut f13) = (vk::PhysicalDeviceVulkan12Features::default(), vk::PhysicalDeviceVulkan13Features::default());
    let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
    // SAFETY: as above; the chained structs outlive the call.
    unsafe { inst.get_physical_device_features2(pd, &mut feats) };
    let core = feats.features;
    if f12.buffer_device_address == 0 || f12.timeline_semaphore == 0 || core.sparse_binding == 0 || core.sparse_residency_buffer == 0 {
        return None;
    }
    if f13.synchronization2 == 0 || f13.dynamic_rendering == 0 {
        return None;
    }
    // SAFETY: as above.
    let family = image_caps::main_family(&unsafe { inst.get_physical_device_queue_family_properties(pd) })?;
    // SAFETY: as above.
    let mem = unsafe { inst.get_physical_device_memory_properties(pd) };
    let vram = mem.memory_heaps_as_slice().iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0);
    let kind = match props.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 2,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        _ => 0,
    };
    Some((family, (kind, vram)))
}

/// A device that meets the requirements, as listed by [`list`].
#[derive(Clone, Debug)]
pub struct Candidate {
    /// Device name.
    pub name: String,
    /// `deviceUUID`, for [`Choice::Uuid`].
    pub uuid: [u8; vk::UUID_SIZE],
    /// Discrete GPU.
    pub discrete: bool,
}

/// Every qualifying device, in no particular order (selection never depends on this order).
pub fn list() -> Result<Vec<Candidate>> {
    // SAFETY: loads the system Vulkan loader.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| Error::Loader(e.to_string()))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    // SAFETY: valid create info; destroyed below.
    let inst = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)? };
    let mut out = Vec::new();
    // SAFETY: valid instance.
    for pd in unsafe { inst.enumerate_physical_devices() }.unwrap_or_default() {
        if qualify(&inst, pd).is_none() {
            continue;
        }
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        // SAFETY: `pd` came from this instance.
        unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
        let p = p2.properties;
        let name = p.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        out.push(Candidate { name, uuid: id.device_uuid, discrete: p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU });
    }
    // SAFETY: no child objects.
    unsafe { inst.destroy_instance(None) };
    Ok(out)
}

impl Device {
    /// Opens the device chosen by `choice`.
    pub fn new(choice: Choice) -> Result<Self> {
        let (entry, api) = Self::loader()?;
        let app = vk::ApplicationInfo::default().application_name(c"iron-biscuit").api_version(api);
        // SAFETY: valid create info; destroyed in `Drop` (or below on failure).
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)? };
        match Self::open(&instance, choice, api, None) {
            Ok(parts) => Ok(Self::assemble(entry, instance, parts, None)),
            Err(e) => {
                // SAFETY: no child objects survive a failed `open`.
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    /// Opens the device chosen by `choice` for presenting to `window` (spec 15 §5). Enables `VK_KHR_surface` and
    /// `VK_KHR_win32_surface`, creates the surface first, and qualifies only devices that also list `VK_KHR_swapchain`,
    /// whose main family presents to the surface (`Device::queue` presents) and that report at least one surface
    /// format and present mode. Ranking is unchanged. `Choice::Uuid` naming a device that cannot present is
    /// `Error::NoDevice`, never a silent switch. This crate creates no window.
    ///
    /// # Safety
    /// `window` names a live window of this process that outlives the device (and every swapchain made from it).
    pub unsafe fn new_presenting(choice: Choice, window: Window) -> Result<Self> {
        let (entry, api) = Self::loader()?;
        // SAFETY: `entry` is loaded.
        let have = unsafe { entry.enumerate_instance_extension_properties(None)? };
        let has_inst = |w: &CStr| have.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == w));
        let wanted = [ash::khr::surface::NAME, ash::khr::win32_surface::NAME];
        if !wanted.iter().all(|w| has_inst(w)) {
            return Err(Error::NoDevice);
        }
        let surface_maint1 = has_inst(ash::khr::get_surface_capabilities2::NAME) && has_inst(ash::ext::surface_maintenance1::NAME);
        let mut names = vec![ash::khr::surface::NAME.as_ptr(), ash::khr::win32_surface::NAME.as_ptr()];
        if surface_maint1 {
            names.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
            names.push(ash::ext::surface_maintenance1::NAME.as_ptr());
        }
        let app = vk::ApplicationInfo::default().application_name(c"iron-biscuit").api_version(api);
        let info = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&names);
        // SAFETY: valid create info; every requested extension is listed by the loader; destroyed in `Drop` or below.
        let instance = unsafe { entry.create_instance(&info, None)? };
        let fns = ash::khr::surface::Instance::new(&entry, &instance);
        // SAFETY: caller contract on `window`; the instance enables `VK_KHR_win32_surface`.
        let surface = match unsafe { window.create_surface(&entry, &instance) } {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: no child objects exist.
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };
        match Self::open(&instance, choice, api, Some(&PresentTarget { fns: &fns, surface, surface_maint1 })) {
            Ok(parts) => Ok(Self::assemble(entry, instance, parts, Some((fns, surface)))),
            Err(e) => {
                // SAFETY: no child objects survive a failed `open`; the surface goes before its instance.
                unsafe {
                    fns.destroy_surface(surface, None);
                    instance.destroy_instance(None);
                }
                Err(e)
            }
        }
    }

    /// Loads the system loader and picks the instance API version: Vulkan 1.4 when the loader has it
    /// (`VK_EXT_descriptor_heap` then needs no further extension dependencies), else 1.3.
    fn loader() -> Result<(ash::Entry, u32)> {
        // SAFETY: loads the system Vulkan loader; no other Vulkan state exists yet.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| Error::Loader(e.to_string()))?;
        // SAFETY: `entry` is loaded.
        let loader = unsafe { entry.try_enumerate_instance_version()? }.unwrap_or(vk::API_VERSION_1_0);
        Ok((entry, loader.clamp(vk::API_VERSION_1_3, ext::API_VERSION_1_4)))
    }

    fn open(inst: &ash::Instance, choice: Choice, api: u32, present: Option<&PresentTarget<'_>>) -> Result<Opened> {
        // SAFETY: the instance is valid.
        let devices = unsafe { inst.enumerate_physical_devices()? };
        let mut best: Option<(vk::PhysicalDevice, u32, (u8, u64))> = None;
        for pd in devices {
            let Some((family, score)) = qualify(inst, pd) else { continue };
            if let Choice::Uuid(uuid) = choice {
                let mut id = vk::PhysicalDeviceIDProperties::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
                // SAFETY: `pd` came from this instance; the chained struct outlives the call.
                unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
                if id.device_uuid != uuid {
                    continue;
                }
            }
            if present.is_some_and(|p| !p.qualifies(inst, pd, family)) {
                continue;
            }
            if best.is_none_or(|(_, _, s)| score > s) {
                best = Some((pd, family, score));
            }
        }
        let (pd, family, _) = best.ok_or(Error::NoDevice)?;
        // SAFETY: `pd` came from this instance.
        let props = unsafe { inst.get_physical_device_properties(pd) };
        // SAFETY: as above.
        let exts = unsafe { inst.enumerate_device_extension_properties(pd)? };
        let has = |name: &CStr| exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name));
        let import = has(ash::ext::external_memory_host::NAME);
        let budget = has(ash::ext::memory_budget::NAME);
        // `VK_KHR_swapchain` requires `VK_KHR_surface` (VUID-vkCreateDevice-ppEnabledExtensionNames-01387): enable only when presenting.
        let swapchain = present.is_some() && has(ash::khr::swapchain::NAME);
        let sc_maint1_ext = present.is_some_and(|p| p.surface_maint1) && swapchain && has(ash::ext::swapchain_maintenance1::NAME);
        let mut enabled: Vec<*const c_char> = Vec::new();
        if import {
            enabled.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        if budget {
            enabled.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        if swapchain {
            enabled.push(ash::khr::swapchain::NAME.as_ptr());
        }
        // Slice 5: `FragStencilRefEXT` (spec 15 §3 `exp mrtz` bit 1).
        let stencil_export = has(ash::ext::shader_stencil_export::NAME);
        if stencil_export {
            enabled.push(ash::ext::shader_stencil_export::NAME.as_ptr());
        }
        // Binding extensions: structs are chained only for extensions the device lists. The descriptor heap also needs
        // Vulkan 1.4 on both instance and device (its extension dependencies are then core).
        let push = has(ash::khr::push_descriptor::NAME);
        let heap_ext = has(ext::DESCRIPTOR_HEAP) && api >= ext::API_VERSION_1_4 && props.api_version >= ext::API_VERSION_1_4;
        let unified_ext = has(ext::UNIFIED_IMAGE_LAYOUTS);
        // Slice 3 shader extensions: subgroup-uniform control flow and `OpFmaKHR`.
        let (ucf_ext, fma_ext) = (has(ash::khr::shader_subgroup_uniform_control_flow::NAME), has(ext::SHADER_FMA));
        let (mut have_ucf, mut have_fma) = (vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default(), ext::ShaderFmaFeatures::default());
        let (mut have_heap, mut have_unified) = (ext::DescriptorHeapFeatures::default(), ext::UnifiedImageLayoutsFeatures::default());
        let mut have_sc_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
        let (mut have12, mut have13) = (vk::PhysicalDeviceVulkan12Features::default(), vk::PhysicalDeviceVulkan13Features::default());
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut have12).push_next(&mut have13);
        if heap_ext {
            f2 = f2.push_next(&mut have_heap);
        }
        if unified_ext {
            f2 = f2.push_next(&mut have_unified);
        }
        if ucf_ext {
            f2 = f2.push_next(&mut have_ucf);
        }
        if fma_ext {
            f2 = f2.push_next(&mut have_fma);
        }
        if sc_maint1_ext {
            f2 = f2.push_next(&mut have_sc_maint1);
        }
        // SAFETY: as above; the chained structs outlive the call.
        unsafe { inst.get_physical_device_features2(pd, &mut f2) };
        let (aliased, int64, int16) = (f2.features.sparse_residency_aliased != 0, f2.features.shader_int64 != 0, f2.features.shader_int16 != 0);
        // Slice 5 graphics features (spec 15 §7), each enabled when reported.
        let fc = f2.features;
        let limits = &props.limits;
        let graphics = GraphicsCaps {
            clip_distance: fc.shader_clip_distance != 0,
            cull_distance: fc.shader_cull_distance != 0,
            sample_rate_shading: fc.sample_rate_shading != 0,
            independent_blend: fc.independent_blend != 0,
            geometry_shader: fc.geometry_shader != 0,
            sampled_image_dynamic_indexing: fc.shader_sampled_image_array_dynamic_indexing != 0,
            storage_image_dynamic_indexing: fc.shader_storage_image_array_dynamic_indexing != 0,
            image_cube_array: fc.image_cube_array != 0,
            stencil_export,
            max_patch_components: limits.max_tessellation_control_per_patch_output_components,
            max_clip_distances: limits.max_clip_distances,
            max_cull_distances: limits.max_cull_distances,
            max_combined_clip_cull_distances: limits.max_combined_clip_and_cull_distances,
        };
        let (ucf, fma) = (ucf_ext && have_ucf.shader_subgroup_uniform_control_flow != 0, fma_ext && have_fma.shader_fma_float32 != 0);
        let (size_control, full_subgroups, extended_types, broadcast_dyn) = (
            have13.subgroup_size_control != 0,
            have13.compute_full_subgroups != 0,
            have12.shader_subgroup_extended_types != 0,
            have12.subgroup_broadcast_dynamic_id != 0,
        );
        // Lifted SPIR-V (Slice 3) declares the `VulkanMemoryModel` capability (VUID-VkShaderModuleCreateInfo-pCode-08740).
        let mm = have12.vulkan_memory_model != 0;
        let mm_device = mm && have12.vulkan_memory_model_device_scope != 0;
        // Slice 5: half-precision / 16-bit ALU, helper-lane demotion, and the descriptor indexing members bindless sampling needs.
        let (fp16, demote) = (have12.shader_float16 != 0, have13.shader_demote_to_helper_invocation != 0);
        let indexing = IndexingCaps {
            descriptor_indexing: have12.descriptor_indexing != 0,
            sampled_image_nonuniform: have12.shader_sampled_image_array_non_uniform_indexing != 0,
            storage_image_nonuniform: have12.shader_storage_image_array_non_uniform_indexing != 0,
            partially_bound: have12.descriptor_binding_partially_bound != 0,
            runtime_array: have12.runtime_descriptor_array != 0,
            variable_count: have12.descriptor_binding_variable_descriptor_count != 0,
            sampled_image_update_after_bind: have12.descriptor_binding_sampled_image_update_after_bind != 0,
            ..Default::default()
        };
        let heap = heap_ext && have_heap.descriptor_heap != 0;
        let unified = unified_ext && have_unified.unified_image_layouts != 0;
        let swapchain_maintenance1 = sc_maint1_ext && have_sc_maint1.swapchain_maintenance1 != 0;
        if swapchain_maintenance1 {
            enabled.push(ash::ext::swapchain_maintenance1::NAME.as_ptr());
        }
        if push {
            enabled.push(ash::khr::push_descriptor::NAME.as_ptr());
        }
        if heap {
            enabled.push(ext::DESCRIPTOR_HEAP.as_ptr());
        }
        if unified {
            enabled.push(ext::UNIFIED_IMAGE_LAYOUTS.as_ptr());
        }
        if ucf {
            enabled.push(ash::khr::shader_subgroup_uniform_control_flow::NAME.as_ptr());
        }
        if fma {
            enabled.push(ext::SHADER_FMA.as_ptr());
        }
        // Same `main_family` predicate as `qualify`, so `s4.main.family == family`.
        let s4 = image_caps::probe(inst, pd).ok_or(Error::NoDevice)?;
        // Sparse-resident texture images need `sparseResidencyImage2D` enabled (VUID-VkImageCreateInfo-flags-00987).
        let core = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(true)
            .sparse_residency_buffer(true)
            .sparse_residency_aliased(aliased)
            .sparse_residency_image2_d(s4.sparse_residency_image2d)
            .image_cube_array(s4.image_cube_array)
            .shader_storage_image_multisample(s4.shader_storage_image_multisample)
            .shader_int64(int64)
            .shader_int16(int16)
            .texture_compression_bc(s4.texture_compression_bc)
            .shader_clip_distance(graphics.clip_distance)
            .shader_cull_distance(graphics.cull_distance)
            .sample_rate_shading(graphics.sample_rate_shading)
            .independent_blend(graphics.independent_blend)
            .geometry_shader(graphics.geometry_shader)
            .shader_sampled_image_array_dynamic_indexing(graphics.sampled_image_dynamic_indexing)
            .shader_storage_image_array_dynamic_indexing(graphics.storage_image_dynamic_indexing);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .timeline_semaphore(true)
            .shader_subgroup_extended_types(extended_types)
            .subgroup_broadcast_dynamic_id(broadcast_dyn)
            .vulkan_memory_model(mm)
            .vulkan_memory_model_device_scope(mm_device)
            .shader_float16(fp16)
            .shader_sampled_image_array_non_uniform_indexing(indexing.sampled_image_nonuniform)
            .shader_storage_image_array_non_uniform_indexing(indexing.storage_image_nonuniform)
            .descriptor_binding_partially_bound(indexing.partially_bound)
            .runtime_descriptor_array(indexing.runtime_array)
            .descriptor_binding_variable_descriptor_count(indexing.variable_count)
            .descriptor_binding_sampled_image_update_after_bind(indexing.sampled_image_update_after_bind);
        // Required by `qualify`: every Slice 2 draw records into `vkCmdBeginRendering`
        // (VUID-vkCmdBeginRendering-dynamicRendering-06446); every Slice 4 barrier and submit is sync2 (spec 12 §7).
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .dynamic_rendering(true)
            .subgroup_size_control(size_control)
            .compute_full_subgroups(full_subgroups)
            .shader_demote_to_helper_invocation(demote);
        let mut on_heap = ext::DescriptorHeapFeatures { descriptor_heap: vk::TRUE, ..Default::default() };
        let mut on_unified = ext::UnifiedImageLayoutsFeatures { unified_image_layouts: vk::TRUE, ..Default::default() };
        let mut feats = vk::PhysicalDeviceFeatures2::default().features(core).push_next(&mut f12).push_next(&mut f13);
        if heap {
            feats = feats.push_next(&mut on_heap);
        }
        if unified {
            feats = feats.push_next(&mut on_unified);
        }
        let mut on_ucf = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default().shader_subgroup_uniform_control_flow(true);
        let mut on_fma = ext::ShaderFmaFeatures { shader_fma_float32: vk::TRUE, ..Default::default() };
        let mut on_sc_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default().swapchain_maintenance1(true);
        if ucf {
            feats = feats.push_next(&mut on_ucf);
        }
        if fma {
            feats = feats.push_next(&mut on_fma);
        }
        if swapchain_maintenance1 {
            feats = feats.push_next(&mut on_sc_maint1);
        }
        // Main family: 0 = work, 1 = binds, 2 = async stream (`image_caps::main_queue_count`). Dedicated compute and
        // transfer families (never the main family: it has graphics): queue 0 each.
        // Up to two more main-family queues for guest COMPUTE / COPY (spec 19 G5).
        let count = image_caps::main_queue_count(s4.main.count);
        let extra = s4.main.count.saturating_sub(count).min(2);
        let prio = [1.0f32; 5];
        let mut queues = [vk::DeviceQueueCreateInfo::default(); 3];
        queues[0] = vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio[..(count + extra) as usize]);
        let mut nq = 1;
        for role in [s4.compute, s4.transfer].into_iter().flatten().filter(|r| r.count > 0 && r.family != family) {
            queues[nq] = vk::DeviceQueueCreateInfo::default().queue_family_index(role.family).queue_priorities(&prio[..1]);
            nq += 1;
        }
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues[..nq]).enabled_extension_names(&enabled).push_next(&mut feats);
        // SAFETY: every create-info struct outlives the call; the device is destroyed in `Drop`.
        let device = unsafe { inst.create_device(pd, &info, None)? };
        match Self::caps(inst, pd, &device, &props, budget, import, aliased) {
            Ok(caps) => {
                // A driver listing the extension but not its commands is treated as not having it.
                // SAFETY: `device` was created from `inst`.
                let heap = heap && unsafe { ext::DescriptorHeapFns::load(inst, &device) }.is_some();
                let binding = Self::binding(inst, pd, &props, family, push, heap, unified, indexing);
                let shader = ShaderCaps {
                    subgroup_uniform_control_flow: ucf,
                    shader_fma_f32: fma,
                    shader_float16: fp16,
                    shader_int16: int16,
                    demote_to_helper: demote,
                    ..Self::shader(inst, pd, size_control, full_subgroups, extended_types, broadcast_dyn)
                };
                // `imageCubeArray` is enabled by the image probe's decision (same feature bit).
                let graphics = GraphicsCaps { image_cube_array: s4.image_cube_array, ..graphics };
                Ok(Opened { physical: pd, family, device, props, caps, binding, shader, graphics, import, queue_count: count, extra, image_caps: s4, swapchain, swapchain_maintenance1 })
            }
            Err(e) => {
                // SAFETY: no child objects exist.
                unsafe { device.destroy_device(None) };
                Err(e)
            }
        }
    }

    /// Reads subgroup and fp32 float-control properties (Vulkan 1.1 / 1.2 / 1.3 core structs); the feature flags are the enabled ones.
    fn shader(inst: &ash::Instance, pd: vk::PhysicalDevice, size_control: bool, full_subgroups: bool, extended_types: bool, broadcast_dyn: bool) -> ShaderCaps {
        let (mut p11, mut p12, mut p13) = (vk::PhysicalDeviceVulkan11Properties::default(), vk::PhysicalDeviceVulkan12Properties::default(), vk::PhysicalDeviceVulkan13Properties::default());
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p12).push_next(&mut p13);
        // SAFETY: `pd` came from this instance (API >= 1.3, checked by `qualify`); the chained structs outlive the call.
        unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
        ShaderCaps {
            subgroup_size: p11.subgroup_size,
            min_subgroup_size: p13.min_subgroup_size,
            max_subgroup_size: p13.max_subgroup_size,
            required_subgroup_size_stages: p13.required_subgroup_size_stages,
            max_compute_workgroup_subgroups: p13.max_compute_workgroup_subgroups,
            subgroup_stages: p11.subgroup_supported_stages,
            subgroup_ops: p11.subgroup_supported_operations,
            subgroup_size_control: size_control,
            compute_full_subgroups: full_subgroups,
            subgroup_extended_types: extended_types,
            subgroup_broadcast_dynamic_id: broadcast_dyn,
            subgroup_uniform_control_flow: false,
            shader_fma_f32: false,
            denorm_independence: p12.denorm_behavior_independence,
            rounding_independence: p12.rounding_mode_independence,
            signed_zero_inf_nan_preserve_f32: p12.shader_signed_zero_inf_nan_preserve_float32 != 0,
            denorm_preserve_f32: p12.shader_denorm_preserve_float32 != 0,
            denorm_flush_f32: p12.shader_denorm_flush_to_zero_float32 != 0,
            rte_f32: p12.shader_rounding_mode_rte_float32 != 0,
            rtz_f32: p12.shader_rounding_mode_rtz_float32 != 0,
            subgroup_quad_all_stages: p11.subgroup_quad_operations_in_all_stages != 0,
            shader_float16: false,
            shader_int16: false,
            demote_to_helper: false,
            signed_zero_inf_nan_preserve_f16: p12.shader_signed_zero_inf_nan_preserve_float16 != 0,
            denorm_preserve_f16: p12.shader_denorm_preserve_float16 != 0,
        }
    }

    /// Reads the binding limits of the extensions that were enabled and applies the selection rules.
    #[allow(clippy::too_many_arguments)]
    fn binding(inst: &ash::Instance, pd: vk::PhysicalDevice, props: &vk::PhysicalDeviceProperties, family: u32, push: bool, heap: bool, unified: bool, indexing: IndexingCaps) -> BindingCaps {
        let (mut h, mut pd_props) = (ext::DescriptorHeapProperties::default(), vk::PhysicalDevicePushDescriptorPropertiesKHR::default());
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
        if heap {
            p2 = p2.push_next(&mut h);
        }
        if push {
            p2 = p2.push_next(&mut pd_props);
        }
        // SAFETY: `pd` came from this instance; the chained structs outlive the call.
        unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
        let heap = heap.then_some(HeapCaps {
            buffer_size: h.buffer_descriptor_size,
            image_size: h.image_descriptor_size,
            sampler_size: h.sampler_descriptor_size,
            buffer_align: h.buffer_descriptor_alignment,
            image_align: h.image_descriptor_alignment,
            sampler_align: h.sampler_descriptor_alignment,
            resource_heap_align: h.resource_heap_alignment,
            sampler_heap_align: h.sampler_heap_alignment,
            min_resource_reserved: h.min_resource_heap_reserved_range,
            min_sampler_reserved: h.min_sampler_heap_reserved_range,
            min_sampler_reserved_embedded: h.min_sampler_heap_reserved_range_with_embedded,
            max_resource_heap: h.max_resource_heap_size,
            max_sampler_heap: h.max_sampler_heap_size,
            max_push_data: h.max_push_data_size,
            max_embedded_samplers: h.max_descriptor_heap_embedded_samplers,
        });
        // SAFETY: as above.
        let timestamp_bits = unsafe { inst.get_physical_device_queue_family_properties(pd) }.get(family as usize).map_or(0, |q| q.timestamp_valid_bits);
        let indexing = IndexingCaps {
            max_per_stage_update_after_bind_sampled_images: p12.max_per_stage_descriptor_update_after_bind_sampled_images,
            max_set_update_after_bind_sampled_images: p12.max_descriptor_set_update_after_bind_sampled_images,
            max_per_stage_update_after_bind_resources: p12.max_per_stage_update_after_bind_resources,
            ..indexing
        };
        BindingCaps::select(&BindFacts { limits: &props.limits, heap, max_push_descriptors: push.then_some(pd_props.max_push_descriptors), unified_layouts: unified, timestamp_bits, indexing })
    }

    fn caps(inst: &ash::Instance, pd: vk::PhysicalDevice, dev: &ash::Device, props: &vk::PhysicalDeviceProperties, budget: bool, import: bool, aliased: bool) -> Result<MemCaps> {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let (mem, sizes) = {
            let mut p2 = vk::PhysicalDeviceMemoryProperties2::default();
            if budget {
                p2 = p2.push_next(&mut b);
            }
            // SAFETY: `pd` came from this instance; the chained struct outlives the call.
            unsafe { inst.get_physical_device_memory_properties2(pd, &mut p2) };
            let m = p2.memory_properties;
            (m, m.memory_heaps_as_slice().iter().map(|h| h.size).collect::<Vec<_>>())
        };
        let budgets = if budget { b.heap_budget[..sizes.len()].to_vec() } else { sizes };
        let mut import_alignment = None;
        if import {
            let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
            // SAFETY: as above.
            unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
            import_alignment = Some(host.min_imported_host_pointer_alignment);
        }
        let mut flags = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
        if aliased {
            flags |= vk::BufferCreateFlags::SPARSE_ALIASED;
        }
        let info = vk::BufferCreateInfo::default().size(crate::memory::WINDOW_PAGE).usage(crate::memory::usage()).flags(flags);
        // SAFETY: valid create info; destroyed right after the query.
        let probe = unsafe { dev.create_buffer(&info, None)? };
        // SAFETY: live buffer.
        let bits = unsafe { dev.get_buffer_memory_requirements(probe) }.memory_type_bits;
        // SAFETY: unused buffer.
        unsafe { dev.destroy_buffer(probe, None) };
        let facts = Facts { props, mem: &mem, budgets: &budgets, sparse_bits: bits, sparse_aliased: aliased, import_alignment };
        MemCaps::select(&facts).ok_or(Error::NoWindowType)
    }

    fn assemble(entry: ash::Entry, instance: ash::Instance, parts: Opened, surface: Option<(ash::khr::surface::Instance, vk::SurfaceKHR)>) -> Self {
        let Opened { physical, family, device, props, caps, binding, shader, graphics, import, queue_count, extra, image_caps, swapchain, swapchain_maintenance1 } = parts;
        // SAFETY: queue 0 of `family` was requested at device creation.
        let queue = unsafe { device.get_device_queue(family, 0) };
        // SAFETY: queue 1 of `family` was requested when `queue_count` ≥ 2.
        let bind_queue = if queue_count > 1 { unsafe { device.get_device_queue(family, 1) } } else { queue };
        // SAFETY: queue 2 of `family` was requested when `queue_count` is 3.
        let async_queue = (queue_count > 2).then(|| unsafe { device.get_device_queue(family, 2) });
        // SAFETY: queue 0 of each dedicated family was requested at device creation (same filter as `open`).
        let dedicated = |r: Option<image_caps::QueueRole>| r.filter(|r| r.count > 0 && r.family != family).map(|r| (r.family, unsafe { device.get_device_queue(r.family, 0) }));
        let (dedicated_compute, dedicated_transfer) = (dedicated(image_caps.compute), dedicated(image_caps.transfer));
        // SAFETY: queues 3 .. 3 + `extra` of `family` were requested at device creation.
        let main_extra = [0, 1].map(|i| (i < extra).then(|| unsafe { device.get_device_queue(family, queue_count + i) }));
        // SAFETY: `physical` came from `instance`.
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver_props);
        // SAFETY: as above.
        unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
        let text = |s: Option<&CStr>| s.map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let driver = format!("{} {}", text(driver_props.driver_name_as_c_str().ok()), text(driver_props.driver_info_as_c_str().ok()));
        let name = text(props.device_name_as_c_str().ok());
        let host_import = import.then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
        let push_descriptor = binding.max_push_descriptors.map(|_| ash::khr::push_descriptor::Device::new(&instance, &device));
        // SAFETY: `device` was created from `instance`.
        let heap_fns = if binding.heap.is_some() { unsafe { ext::DescriptorHeapFns::load(&instance, &device) } } else { None };
        // A presenting device always has `VK_KHR_swapchain` (required by `PresentTarget::qualifies`).
        let wsi = surface.as_ref().map(|(fns, surface)| Wsi {
            surface: *surface,
            surface_fns: fns.clone(),
            swapchain_fns: ash::khr::swapchain::Device::new(&instance, &device),
            swapchain_maintenance1,
        });
        let owner = Arc::new(DeviceOwner { _entry: entry, instance: instance.clone(), device: device.clone(), surface });
        Self {
            owner,
            instance,
            physical,
            device,
            queue,
            bind_queue,
            separate_bind_queue: queue_count > 1,
            family,
            name,
            driver,
            memory,
            caps,
            binding,
            shader,
            image_caps,
            async_queue,
            dedicated_compute,
            dedicated_transfer,
            main_extra,
            host_import,
            swapchain,
            wsi,
            graphics,
            identity: DeviceIdentity::from_props(&props),
            push_descriptor,
            heap_fns,
        }
    }
}
