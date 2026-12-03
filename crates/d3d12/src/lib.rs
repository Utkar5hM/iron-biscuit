//! `biscuit-d3d12`: the thread-direct D3D12 frontend of Slice 7 (spec 19).
//!
//! A guest reaches it through the project-named flat exports of `biscuit_d3d12.dll` ([`register`]):
//! `BiscuitD3D12CreateDevice(riid, ppv)` hands out an `ID3D12Device` laid out as PC `d3d12.h` **[A]\*** (MIT
//! `DirectX-Headers` v1.619.5, `ee479f0`), and `BiscuitD3D12Shutdown()` drains the GPU. No console DLL name, export,
//! vtable or struct layout is used (spec 19 §2 E1).
//!
//! The harness installs one [`Runtime`] per process with [`install`] (after the Slice 6 `Xmem` engine) and removes it
//! with [`uninstall`], which returns the counters of [`rt::Report`].
#![cfg(windows)]

pub mod com;
pub mod container;
pub mod descriptors;
pub mod device;
pub mod diagnostics;
pub mod list;
pub mod pso;
pub mod queue;
pub mod resource;
pub mod rootsig;
pub mod rt;
pub mod sync;

use crate::com::{E_FAIL, Guid, Hresult, hand_out};
use crate::queue::Owner;
use crate::rt::{Config, Descriptors, Report, Runtime, Teardown, lock};
use crate::sync::Watch;
use biscuit_gpu::heap::root::RootBackend;
use biscuit_gpu::{DescriptorHeaps, Device, L2Status, PipelineCompiler, PushImages, SparseWindow, StreamSink};
use biscuit_lift::{HostFloatCaps, L1Cache, TargetCaps};
use biscuit_mem::timeline::RetireAt;
use biscuit_os::mount::{MountError, PathRole, outside_source_tree};
use biscuit_os::{ExportKey, Registry, RegistryError, Xmem};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

/// The frontend's DLL name in the Slice 6 registry.
pub const DLL: &str = "biscuit_d3d12.dll";

static RT: RwLock<Option<Arc<Runtime>>> = RwLock::new(None);
static LIFECYCLE: Mutex<()> = Mutex::new(());

/// Why [`install`] failed. Nothing stays installed.
#[derive(Debug)]
pub enum InstallError {
    /// A runtime is already installed.
    Installed,
    /// A device object could not be created.
    Gpu(biscuit_gpu::Error),
    /// The lift cache directory could not be opened.
    Cache(std::io::Error),
    /// A cache directory was refused by the source-tree guard (spec 21 X10); nothing was created.
    Refused(MountError),
}

impl From<biscuit_gpu::Error> for InstallError {
    fn from(e: biscuit_gpu::Error) -> Self {
        Self::Gpu(e)
    }
}

fn current() -> Option<Arc<Runtime>> {
    RT.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// Lift host caps of the opened device.
fn host_caps(dev: &Device) -> HostFloatCaps {
    let s = &dev.shader;
    HostFloatCaps {
        denorm_preserve_f32: s.denorm_preserve_f32,
        denorm_flush_to_zero_f32: s.denorm_flush_f32,
        signed_zero_inf_nan_preserve_f32: s.signed_zero_inf_nan_preserve_f32,
        subgroup_uniform_control_flow: s.subgroup_uniform_control_flow,
        subgroup_broadcast_dynamic_id: s.subgroup_broadcast_dynamic_id,
        shader_fma_f32: s.shader_fma_f32,
    }
}

/// Lift target caps of the opened device.
fn target_caps(dev: &Device) -> TargetCaps {
    let (s, g) = (&dev.shader, &dev.graphics);
    TargetCaps {
        float16: s.shader_float16,
        float16_controls: s.signed_zero_inf_nan_preserve_f16 && s.denorm_preserve_f16,
        nonuniform_indexing: g.nonuniform_indexing(&dev.binding.indexing),
        cube_array: g.image_cube_array,
        sample_rate_shading: g.sample_rate_shading,
        clip_cull_distance: g.clip_distance && g.cull_distance,
        stencil_export: g.stencil_export,
        geometry_shader: g.geometry_shader,
        max_patch_components: g.max_patch_components,
    }
}

/// Installs the runtime over `dev` and the guest window of `xmem`.
pub fn install(dev: Device, xmem: Arc<Xmem>, mut cfg: Config) -> Result<(), InstallError> {
    let _lifecycle = LIFECYCLE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut slot = RT.write().unwrap_or_else(PoisonError::into_inner);
    if slot.is_some() {
        return Err(InstallError::Installed);
    }
    // A Slice 6 alias view binds one pool page at two window pages: the window needs sparse aliasing [A].
    if !dev.caps.sparse_aliased {
        return Err(InstallError::Gpu(biscuit_gpu::Error::Invalid("sparseResidencyAliased is not supported")));
    }
    // Checked before anything is created (spec 21 X10); the checked, resolved paths are the ones used.
    cfg.l1_dir = outside_source_tree(&cfg.l1_dir, PathRole::Cache).map_err(InstallError::Refused)?;
    if let Some(dir) = &cfg.l2_dir {
        cfg.l2_dir = Some(outside_source_tree(dir, PathRole::Cache).map_err(InstallError::Refused)?);
    }
    let l1 = Arc::new(L1Cache::open(&cfg.l1_dir).map_err(InstallError::Cache)?);
    // Built in order, each undone on a later failure: descriptor objects drop themselves, the compiler is shut down,
    // the window is destroyed. The owner (timelines, slab, ring, surface) comes last, so no failure leaves it behind.
    let desc = match cfg.backend {
        RootBackend::Heap => Descriptors::Heap(Box::new(DescriptorHeaps::new(&dev, cfg.resource_heap_bytes, cfg.sampler_heap_bytes)?)),
        RootBackend::Push => Descriptors::Push(Box::new(PushImages::new(&dev)?)),
    };
    // The configured backend, not the device's capability: `Push` on a heap-capable device plans push layouts.
    let compiler = PipelineCompiler::with_heap(&dev, cfg.l2_dir.as_deref(), cfg.workers, cfg.backend == RootBackend::Heap)?;
    let built = SparseWindow::new(&dev, xmem.bytes()).map_err(InstallError::from).and_then(|window| match Owner::new(&dev, &window, &xmem, &cfg) {
        // From here on the engine admits a bind only when the owner's pool can take it (spec 19 X8). The last step
        // that can fail: nothing below needs to detach it.
        Ok(owner) => match xmem.attach_pool(owner.pool_free()) {
            Ok(()) => Ok((window, owner)),
            Err(_) => {
                // SAFETY: nothing was bound or submitted; the window goes before the slab.
                unsafe {
                    window.destroy(&dev);
                    owner.destroy(&dev);
                }
                Err(InstallError::Gpu(biscuit_gpu::Error::Invalid("the guest binds already queued exceed the page pool")))
            }
        },
        Err(e) => {
            // SAFETY: nothing was bound or submitted.
            unsafe { window.destroy(&dev) };
            Err(e.into())
        }
    });
    let (window, owner) = match built {
        Ok(b) => b,
        Err(e) => {
            // SAFETY: no pipeline was requested.
            let _ = unsafe { compiler.shutdown() };
            return Err(e);
        }
    };
    let partitions = match &desc {
        Descriptors::Heap(h) => {
            let (r, s) = (h.resource_layout(), h.sampler_layout());
            [vec![(r.reserved, r.heap_bytes - r.reserved)], vec![(s.reserved, s.heap_bytes - s.reserved)]]
        }
        Descriptors::Push(_) => [Vec::new(), Vec::new()],
    };
    let max_push = match (&desc, dev.binding.heap) {
        (Descriptors::Heap(_), Some(h)) => h.max_push_data.min(256) as u32,
        _ => dev.binding.max_push_constants.min(256),
    };
    let watch = Arc::new(Watch::default());
    watch.start(dev.device.clone());
    let rt = Runtime {
        host_caps: host_caps(&dev),
        target_caps: target_caps(&dev),
        pages: Runtime::page_map(&xmem),
        aliases: Runtime::alias_view(),
        timelines: Default::default(),
        seen: Default::default(),
        stats: Default::default(),
        owner: Mutex::new(owner),
        samplers: descriptors::SamplerCache::new(if matches!(desc, Descriptors::Push(_)) { descriptors::SAMPLER_CACHE } else { 0 }),
        partitions: Mutex::new(partitions),
        morgue: Mutex::new(Vec::new()),
        retired_hosts: Mutex::new(Vec::new()),
        watch,
        dev,
        xmem,
        cfg,
        compiler,
        l1,
        max_push,
        desc,
        window,
    };
    *slot = Some(Arc::new(rt));
    Ok(())
}

type FencePublisher = Box<dyn Fn(u64, u64, RetireAt, Option<&mut dyn FnMut(biscuit_gpu::SinkError)>) + Send + Sync>;
type LossSubscription = Box<dyn FnOnce(Arc<dyn Fn() + Send + Sync>)>;

/// The lane sink, fence publisher and loss subscription passed to storage registration (spec 21 T1).
pub type StorageFrontend = (Arc<dyn StreamSink>, FencePublisher, LossSubscription);

/// The storage frontend side of the installed runtime (spec 21 S7): creates the two lane queues on first use. Drop
/// every clone (uninstall storage) before [`uninstall`]: each holds the runtime. `None` when no runtime is installed or
/// a lane queue could not be created.
pub fn stream_sink() -> Option<StorageFrontend> {
    let rt = current()?;
    lock(&rt.owner).ensure_lanes(&rt).ok()?;
    let sink = Arc::new(queue::Lanes::new(rt.clone()));
    let publish = sink.clone();
    let watch = rt.watch.clone();
    Some((sink, Box::new(move |f, v, after, report| publish.publish_fence(f, v, after, report)), Box::new(move |wake| watch.on_loss(wake))))
}

#[cfg(feature = "fault-injection")]
pub use queue::{arm_drop_storage_release, dropped_storage_releases};

/// Drains the GPU, frees every released object and removes the runtime; `None` when none was installed. The report
/// carries the final counters, the cache counters and [`Teardown`]: every host object is destroyed, or, when the guest
/// still holds objects, nothing is (their host objects stay for process exit) and the leaks are counted per class.
pub fn uninstall() -> Option<Report> {
    let _lifecycle = LIFECYCLE.lock().unwrap_or_else(PoisonError::into_inner);
    let rt = RT.write().unwrap_or_else(PoisonError::into_inner).take()?;
    rt.watch.stop();
    let mut teardown = Teardown::default();
    let encode = {
        let mut o = lock(&rt.owner);
        // SAFETY: every queue submit happens under the owner lock, held here.
        let _ = unsafe { rt.dev.device.device_wait_idle() };
        o.poll(&rt);
        o.drain(&rt);
        o.leaks(&mut teardown);
        o.encode_report()
    };
    // No owner applies binds any more: the engine is the Slice 6 one again.
    rt.xmem.detach_pool();
    let mut report = rt.stats.report();
    let [r50, r99, r, e50, e99, e, n, merged, buffers] = encode;
    (report.replay_ns, report.encode_ns, report.encodes, report.renders_merged, report.encode_buffers) = ([r50, r99, r], [e50, e99, e], n, merged, buffers);
    let (l1, c) = (rt.l1.stats(), rt.compiler.stats());
    (report.l1_memory, report.l1_disk, report.l1_lifted, report.pipelines_compiled) = (l1.memory, l1.disk, l1.lifted, c.compiled);
    report.l2_loaded_bytes = if let L2Status::Loaded(n) = c.l2 { n } else { 0 };
    (report.l2_status, report.l2_saves, report.l2_save_errors, report.feedback) = (c.l2, c.l2_saves, c.l2_save_errors, c.feedback);
    (report.build_ns, report.max_build_ns) = (c.total_compile_ns, c.max_compile_ns);
    let persists = rt.cfg.l2_dir.is_some();
    teardown.objects = Arc::strong_count(&rt) as u64 - 1;
    if let Ok(rt) = Arc::try_unwrap(rt) {
        // SAFETY: the device is idle and the runtime has no other holder.
        let saved = unsafe { destroy(rt) };
        if persists {
            *if saved { &mut report.l2_saves } else { &mut report.l2_save_errors } += 1;
        }
        teardown.destroyed = true;
    }
    report.teardown = teardown;
    Some(report)
}

/// Destroys every host object of an idle runtime; true when the compiler's final L2 save succeeded.
///
/// # Safety
/// The device is idle; nothing references the runtime.
unsafe fn destroy(rt: Runtime) -> bool {
    let Runtime { dev, compiler, desc, window, owner, samplers, .. } = rt;
    let owner = owner.into_inner().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: caller contract: no pending work; the window goes before the slab it was bound to.
    unsafe {
        let saved = compiler.shutdown().is_ok();
        samplers.destroy(&dev.device);
        drop(desc);
        window.destroy(&dev);
        owner.destroy(&dev);
        saved
    }
}

/// `BiscuitD3D12CreateDevice(riid, ppv)`.
unsafe extern "system" fn create_device_export(riid: *const Guid, ppv: *mut *mut c_void) -> Hresult {
    let Some(rt) = current() else { return E_FAIL };
    let obj = device::create_device(&rt);
    // SAFETY: guest contract: `riid` is a GUID and `ppv` writable (or null).
    unsafe { hand_out::<device::Device>(obj, riid, ppv) }
}

/// `BiscuitD3D12Shutdown()`: waits for the GPU and frees released objects (the runtime stays installed).
unsafe extern "system" fn shutdown_export() {
    let Some(rt) = current() else { return };
    let mut o = lock(&rt.owner);
    // SAFETY: every queue submit happens under the owner lock, held here.
    let _ = unsafe { rt.dev.device.device_wait_idle() };
    o.poll(&rt);
}

/// Adds `biscuit_d3d12.dll` with its two flat exports to the Slice 6 registry (spec 19 C1).
pub fn register(reg: &mut Registry) -> Result<(), RegistryError> {
    reg.shim(DLL)?;
    reg.export(DLL, ExportKey::Name("BiscuitD3D12CreateDevice".into()), create_device_export as *const () as usize)?;
    reg.export(DLL, ExportKey::Name("BiscuitD3D12Shutdown".into()), shutdown_export as *const () as usize)
}
