//! `biscuit run <guest-dir> --overlay <dir> [--device <sel>]`: the Slice 8 boot sequence (spec 24 §2) without a
//! fixture host table. The guest directory is the read-only asset root and every write lands under the overlay: guest
//! files in `<overlay>/guest` (the guest's only write root); the lift and pipeline caches, the loader's TLS donors and
//! the `XGameSave` store in `<overlay>/host` (`cache`, `scratch`, `save`), out of the guest's reach. Before anything
//! is created, both roots are refused inside a source tree or overlapping, and every existing entry on the way to a
//! write root must be a plain directory (a junction, symbolic link or other reparse point is refused). Each write
//! root is then created and its canonical path confirmed: directly under its canonical parent, outside any source tree.
//!
//! Prints one ladder line per host step as it completes: `parsed`, `mapped`, `bound shim=N forward=N trap=N`,
//! `mounted`, `entered`, `exited code=N`, then on a clean exit the counters of the frontend `Report`. The guest's
//! entry is called with one null argument. A trap is the first blocker: the loader's `biscuit-trap` line (or the
//! frontend's `biscuit-com-trap` line) goes to stderr unchanged and the process ends with `TRAP_EXIT`; an import
//! trap also prints the last stage reached.
//!
//! After the entry returns, guest threads or task callbacks may still run guest code, and nothing here can prove they
//! stopped. So the guest image is never detached or unmapped: the runtime report is printed and the process ends
//! (`std::process::exit`), which stops every thread before any guest memory goes. TLS donors stay in `host/scratch`.

use crate::{Res, guest_exe, parse, registry};
use biscuit_d3d12::rt::Config;
use biscuit_gpu::heap::root::RootBackend;
use biscuit_gpu::{Choice, Device};
use biscuit_os::loader::inspect;
use biscuit_os::mount::{Mount, MountError, PathRole, install_mount, outside_source_tree};
use biscuit_os::{BasePolicy, LoadOptions, ProcessOptions, TrapRecord, Xmem, XmemConfig, install_xmem};
use std::ffi::c_void;
use std::io::{ErrorKind, Write};
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

/// The guest window (as the Slice 8 harness).
const WINDOW_BYTES: u64 = 256 << 20;
/// `FILE_ATTRIBUTE_REPARSE_POINT` [A Win32 file attribute constants].
const REPARSE_POINT: u32 = 0x400;
/// The host write roots under `<overlay>/host`: pipeline caches, loader TLS donors, the save store.
const HOST_ROOTS: [&str; 3] = ["cache", "scratch", "save"];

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

/// Fallible output: a closed stdout must not panic (and unwind) while guest code may run.
fn stage(at: usize, detail: &str) {
    STAGE.store(at, SeqCst);
    let _ = writeln!(std::io::stdout().lock(), "stage {}{detail}", STAGES[at]);
}

/// `on_trap`: the loader already wrote the trap line; add where the boot stood.
fn blocked(_: &TrapRecord) {
    let _ = writeln!(std::io::stdout().lock(), "blocked at stage {}", STAGES[STAGE.load(SeqCst)]);
    let _ = std::io::stdout().flush();
}

fn mount_err(e: MountError) -> String {
    format!("{e:?}: {e}")
}

fn escape(path: &Path) -> String {
    format!("{}: {}", path.display(), mount_err(MountError::Escape))
}

/// Whether `path` exists; an existing entry that is not a plain directory (a reparse point or a file) is refused.
fn plain_dir(path: &Path) -> Res<bool> {
    match path.symlink_metadata() {
        Ok(m) if m.is_dir() && m.file_attributes() & REPARSE_POINT == 0 => Ok(true),
        Ok(_) => Err(escape(path).into()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("{}: {e}", path.display()).into()),
    }
}

/// Creates the write root `parent/name` (`parent` canonical and checked) and returns its canonical path, refused unless
/// it is still a plain directory directly under `parent` and outside any source tree.
fn write_root(parent: &Path, name: &str) -> Res<PathBuf> {
    let path = parent.join(name);
    if !plain_dir(&path)? {
        std::fs::create_dir(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let canon = path.canonicalize().map_err(|e| format!("{}: {e}", path.display()))?;
    if canon.parent() != Some(parent) || !plain_dir(&canon)? {
        return Err(escape(&path).into());
    }
    outside_source_tree(canon, PathRole::Overlay).map_err(|e| mount_err(e).into())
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
    // Every root first: a refusal creates nothing. With the canonical overlay disjoint from the assets and no reparse
    // point on the way to any write root, every root lands inside the overlay; `write_root` confirms it after creating.
    let dir = outside_source_tree(&a.dir, PathRole::Assets).map_err(mount_err)?;
    let overlay = outside_source_tree(&a.overlay, PathRole::Overlay).map_err(mount_err)?;
    if dir.starts_with(&overlay) || overlay.starts_with(&dir) {
        return Err(mount_err(MountError::Overlap).into());
    }
    let host_roots = HOST_ROOTS.map(|r| overlay.join("host").join(r));
    for p in [overlay.clone(), overlay.join("guest"), overlay.join("host")].iter().chain(&host_roots) {
        plain_dir(p)?;
    }
    if !dir.is_dir() {
        return Err(format!("{}: not a guest directory", dir.display()).into());
    }
    let exe = guest_exe(&dir)?;
    let (bytes, report) = parse(&exe)?;
    stage(PARSED, &format!(" size={:#x} imports={}", report.image_size, report.entries.len()));
    // The write roots, then the mount (over the guest root), precede every other side effect.
    std::fs::create_dir_all(&overlay).map_err(|e| format!("{}: {e}", overlay.display()))?;
    let guest = write_root(&overlay, "guest")?;
    let host = write_root(&overlay, "host")?;
    let [cache, scratch, save] = HOST_ROOTS;
    let (cache, scratch, save) = (write_root(&host, cache)?, write_root(&host, scratch)?, write_root(&host, save)?);
    let mount = Arc::new(Mount::new(&dir, &guest).map_err(mount_err)?);

    // The guest window is reserved before any Vulkan device exists (spec 17 §5.1).
    let xmem = Arc::new(Xmem::new(XmemConfig { window_bytes: WINDOW_BYTES, lowest: 0, phys_budget: WINDOW_BYTES })?);
    install_xmem(xmem.clone())?;
    let dev = device(a.device.as_deref())?;
    let _ = writeln!(std::io::stdout().lock(), "device: {} ({})", dev.name, dev.driver);
    let cfg = config(&dev, &cache);
    biscuit_d3d12::install(dev, xmem, cfg).map_err(|e| format!("install: {e:?}"))?;
    let mut reg = registry(&biscuit_svc::SvcConfig::with_save_root(save))?;
    let storage = match biscuit_d3d12::stream_sink() {
        Some(sink) => biscuit_storage::register(&mut reg, sink, mount.clone()).map_err(|e| format!("storage: {e:?}")).map(|()| true)?,
        None => false,
    };
    let audit = inspect::audit(&report, &reg);
    let options = ProcessOptions { scratch, trap_log: None, on_trap: Some(blocked) };
    let process = biscuit_os::loader::install(reg, options).map_err(|e| format!("loader: {e}"))?;
    let name = exe.file_name().and_then(|n| n.to_str()).unwrap_or("guest.exe");
    let image = process.load(&bytes, name, &LoadOptions { base: BasePolicy::Preferred })?;
    if image.entry() == 0 {
        return Err(format!("{}: no entry point (AddressOfEntryPoint is 0)", exe.display()).into());
    }
    stage(MAPPED, &format!(" base={:#x}", image.base()));
    stage(BOUND, &format!(" shim={} forward={} trap={}", audit.shim, audit.forward, audit.trap));
    install_mount(mount).map_err(mount_err)?;
    stage(MOUNTED, "");

    // Process lifetime from here: guest code may run on other threads until `exit`, so no unwind may unmap the image.
    let image: &'static _ = Box::leak(Box::new(image));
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
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "report submits={} presents={} lists_refused={} refused_calls={}", r.submits, r.presents, r.lists_refused, r.refused_calls);
    let _ = out.flush();
    // Guest code may still run on other threads: end the process with the image, the mount and the window in place
    // (`exit` runs no destructor, so nothing is detached or unmapped first).
    std::process::exit(0)
}
