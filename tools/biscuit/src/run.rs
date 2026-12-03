//! `biscuit run <guest-dir> --overlay <dir> [--device <sel>]`: the Slice 8 boot sequence (spec 24 §2) without a
//! fixture host table. The guest directory is the read-only asset root and every write lands under the overlay: guest
//! files in `<overlay>/guest` (the guest's only write root), the lift and pipeline caches and the loader's TLS donors
//! in `<overlay>/host`, out of the guest's reach. Every root is refused inside a source tree or overlapping the guest
//! directory before anything is created.
//!
//! Prints one ladder line per host step as it completes: `parsed`, `mapped`, `bound shim=N forward=N trap=N`,
//! `mounted`, `entered`, `exited code=N`, then on a clean exit the counters of the frontend `Report`. The guest's
//! entry is called with one null argument. A trap is the first blocker: the loader's `biscuit-trap` line (or the
//! frontend's `biscuit-com-trap` line) goes to stderr unchanged and the process ends with `TRAP_EXIT`; an import
//! trap also prints the last stage reached.

use crate::{Res, guest_exe, parse, registry};
use biscuit_d3d12::rt::Config;
use biscuit_gpu::heap::root::RootBackend;
use biscuit_gpu::{Choice, Device};
use biscuit_os::loader::inspect;
use biscuit_os::mount::{Mount, MountError, PathRole, clear_mount, install_mount, outside_source_tree};
use biscuit_os::{BasePolicy, LoadOptions, ProcessOptions, TrapRecord, Xmem, XmemConfig, clear_xmem, install_xmem};
use std::ffi::c_void;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

/// The guest window (as the Slice 8 harness).
const WINDOW_BYTES: u64 = 256 << 20;

const STAGES: [&str; 7] = ["none", "parsed", "mapped", "bound", "mounted", "entered", "exited"];
const PARSED: usize = 1;
const MAPPED: usize = 2;
const BOUND: usize = 3;
const MOUNTED: usize = 4;
const ENTERED: usize = 5;
const EXITED: usize = 6;
static STAGE: AtomicUsize = AtomicUsize::new(0);

/// The guest entry: one pointer argument (null here), a 32-bit result.
type Entry = unsafe extern "system" fn(*const c_void) -> u32;

fn stage(at: usize, detail: &str) {
    STAGE.store(at, SeqCst);
    println!("stage {}{detail}", STAGES[at]);
}

/// `on_trap`: the loader already wrote the trap line; add where the boot stood.
fn blocked(_: &TrapRecord) {
    println!("blocked at stage {}", STAGES[STAGE.load(SeqCst)]);
    let _ = std::io::stdout().flush();
}

fn mount_err(e: MountError) -> String {
    format!("{e:?}: {e}")
}

struct Args {
    dir: PathBuf,
    overlay: PathBuf,
    device: Option<String>,
}

fn args(raw: &[String]) -> Res<Args> {
    let (mut dir, mut overlay, mut device) = (None, None, None);
    let mut it = raw.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--overlay" => overlay = it.next().map(PathBuf::from),
            "--device" => device = it.next().map(|d| d.to_ascii_lowercase()),
            _ if a.starts_with('-') || dir.is_some() => return Err(format!("unexpected argument `{a}`\n{}", crate::USAGE).into()),
            _ => dir = Some(PathBuf::from(a)),
        }
    }
    match (dir, overlay) {
        (Some(dir), Some(overlay)) => Ok(Args { dir, overlay, device }),
        _ => Err(crate::USAGE.into()),
    }
}

/// The device `sel` names: `rtx`/`nvidia`, `amd`, a position, a 32-digit UUID or part of a name; none is the best.
fn device(sel: Option<&str>) -> Res<Device> {
    let Some(sel) = sel else { return Ok(Device::new(Choice::Best)?) };
    let words: &[&str] = match sel {
        "rtx" | "nvidia" => &["nvidia", "rtx", "geforce"],
        "amd" => &["amd", "radeon"],
        _ => &[],
    };
    let all = biscuit_gpu::list()?;
    // UUID, then position, then name, each over every device: a position never matches a name holding that digit.
    let named = |name: String| if words.is_empty() { name.contains(sel) } else { words.iter().any(|w| name.contains(w)) };
    let found = (all.iter().find(|c| c.uuid.iter().map(|b| format!("{b:02x}")).collect::<String>() == sel))
        .or_else(|| sel.parse().ok().and_then(|i: usize| all.get(i)))
        .or_else(|| all.iter().find(|c| named(c.name.to_ascii_lowercase())));
    let c = found.ok_or_else(|| format!("no device matches `{sel}`"))?;
    Ok(Device::new(Choice::Uuid(c.uuid))?)
}

/// The frontend configuration of the Slice 8 harness, caches in `caches`.
fn config(dev: &Device, caches: &Path) -> Config {
    let heap = dev.binding.heap;
    let (mut resource, mut sampler) = (0, 0);
    if let Some(c) = heap {
        resource = (c.min_resource_reserved + (1 << 20)).min(c.max_resource_heap);
        sampler = (c.min_sampler_reserved_embedded.max(c.min_sampler_reserved) + (64 << 10)).min(c.max_sampler_heap);
    }
    let backend = if heap.is_some() { RootBackend::Heap } else { RootBackend::Push };
    let dir = caches.to_path_buf();
    Config { backend, l1_dir: dir.clone(), l2_dir: Some(dir), workers: 2, resource_heap_bytes: resource, sampler_heap_bytes: sampler, present: None, max_images: 64 }
}

/// Runs the command.
pub fn run(raw: &[String]) -> Res<()> {
    let a = args(raw)?;
    // Every root first: a refusal creates nothing. The mount (which creates the guest overlay) follows the read-only
    // parse and precedes every other side effect.
    let dir = outside_source_tree(&a.dir, PathRole::Assets).map_err(mount_err)?;
    let overlay = outside_source_tree(&a.overlay, PathRole::Overlay).map_err(mount_err)?;
    let guest = outside_source_tree(overlay.join("guest"), PathRole::Overlay).map_err(mount_err)?;
    let host = outside_source_tree(overlay.join("host"), PathRole::Overlay).map_err(mount_err)?;
    if [&overlay, &guest, &host].iter().any(|p| dir.starts_with(p) || p.starts_with(&dir)) {
        return Err(mount_err(MountError::Overlap).into());
    }
    if !dir.is_dir() {
        return Err(format!("{}: not a guest directory", dir.display()).into());
    }
    let exe = guest_exe(&dir)?;
    let (bytes, report) = parse(&exe)?;
    stage(PARSED, &format!(" size={:#x} imports={}", report.image_size, report.entries.len()));
    let mount = Arc::new(Mount::new(&dir, &guest).map_err(mount_err)?);

    // The guest window is reserved before any Vulkan device exists (spec 17 §5.1).
    let xmem = Arc::new(Xmem::new(XmemConfig { window_bytes: WINDOW_BYTES, lowest: 0, phys_budget: WINDOW_BYTES })?);
    install_xmem(xmem.clone())?;
    let dev = device(a.device.as_deref())?;
    println!("device: {} ({})", dev.name, dev.driver);
    let cfg = config(&dev, &host.join("cache"));
    biscuit_d3d12::install(dev, xmem, cfg).map_err(|e| format!("install: {e:?}"))?;
    let mut reg = registry()?;
    let storage = match biscuit_d3d12::stream_sink() {
        Some(sink) => biscuit_storage::register(&mut reg, sink, mount.clone()).map_err(|e| format!("storage: {e:?}")).map(|()| true)?,
        None => false,
    };
    let audit = inspect::audit(&report, &reg);
    let options = ProcessOptions { scratch: host.join("scratch"), trap_log: None, on_trap: Some(blocked) };
    let process = biscuit_os::loader::install(reg, options).map_err(|e| format!("loader: {e}"))?;
    let name = exe.file_name().and_then(|n| n.to_str()).unwrap_or("guest.exe");
    let image = process.load(&bytes, name, &LoadOptions { base: BasePolicy::Preferred })?;
    stage(MAPPED, &format!(" base={:#x}", image.base()));
    stage(BOUND, &format!(" shim={} forward={} trap={}", audit.shim, audit.forward, audit.trap));
    install_mount(mount).map_err(mount_err)?;
    stage(MOUNTED, "");

    // SAFETY: the image was loaded for this purpose and is attached once.
    unsafe { image.process_attach() };
    stage(ENTERED, "");
    // SAFETY: the PE entry of the loaded image, called once with one null argument; a guest that needs a host table
    // refuses null.
    let code = unsafe { std::mem::transmute::<usize, Entry>(image.entry())(std::ptr::null()) };
    stage(EXITED, &format!(" code={code}"));

    if storage {
        let _ = biscuit_storage::uninstall();
    }
    let r = biscuit_d3d12::uninstall().ok_or("no runtime to uninstall")?;
    // SAFETY: the entry returned; the image is detached and unloaded once.
    unsafe { image.process_detach() };
    // SAFETY: as above.
    unsafe { image.unload() }?;
    drop(clear_mount());
    drop(clear_xmem());
    println!("report submits={} presents={} lists_refused={} refused_calls={}", r.submits, r.presents, r.lists_refused, r.refused_calls);
    Ok(())
}
