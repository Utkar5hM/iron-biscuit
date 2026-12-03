//! `biscuit-storage`: the Slice 8 storage queue (spec 21 §3 to §5).
//!
//! A guest reaches it through the one project-named export of `biscuit_storage.dll` ([`register`]):
//! `BiscuitStorageGetFactory(riid, ppv)` hands out an `IDStorageFactory` laid out as the public PC DirectStorage SDK
//! [A]\* (`abi`). No `dstorage.dll` or console name is registered.
//!
//! - `queue`: factory, queues, status arrays and `IBiscuitStorageQueue::EnqueueTiled`; `order`: the completion order
//!   (status entries and fence signals released by terminal predecessors, never by success).
//! - `engine`: the dispatcher thread: file reads (`io`: IoRing, else overlapped `ReadFile`), CPU codecs on a pool of
//!   at most four workers (`zlib`, the `IBE0` frame check), and the GPU lanes (`lanes`): lane T copies, lane C entropy
//!   decode, detile and their copies, submitted through the [`StreamSink`] with no CPU wait.
//! - No-hang (S8, T1): every request has exactly one terminal transition (done, failed, cancelled) in bounded time,
//!   and every marker one publication. Device loss is only `VK_ERROR_DEVICE_LOST`: it is published once for the whole
//!   runtime and ends every request on every queue. Any other failure ends the requests of the call that met it, and
//!   work already submitted is drained before anything it uses is destroyed.
//!
//! The entropy hook is a generic, project-framed table decoder; it is not compatible with any proprietary texture
//! codec and no such compatibility is claimed. Tables are uploaded at run time with [`set_table`].
#![cfg(windows)]

mod abi;
mod com;
mod engine;
mod file;
mod io;
mod lanes;
mod order;
#[cfg(feature = "fault-injection")]
mod plant;
mod queue;
mod zlib;

pub use abi::{
    BiscuitTile, CODEC_ENTROPY, CODEC_NONE, CODEC_ZLIB, CODEC_ZLIB_ENTROPY, ErrorRecord, Guid, Hresult, IID_BISCUIT_QUEUE, IID_FACTORY, IID_FILE,
    IID_QUEUE, IID_STATUS_ARRAY, QueueDesc, QueueInfo, RawRequest,
};
pub use biscuit_gpu::entropy::{Frame, MAGIC as ENTROPY_MAGIC, table_id};
pub use engine::{ENTROPY_MODES, MODES, Percentiles, Report, TableUse};
pub use file::Mount;

use abi::{E_FAIL, hresult_from_win32};
use biscuit_gpu::{SinkError, StreamSink};
use biscuit_mem::timeline::RetireAt;
use biscuit_os::{ExportKey, Registry, RegistryError};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, PoisonError};

/// The DLL name in the Slice 6 registry.
pub const DLL: &str = "biscuit_storage.dll";

/// Which data check failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corrupt {
    /// The zlib stream (RFC 1950 / 1951).
    Zlib,
    /// A GPU chunk status word.
    Entropy,
    /// The `IBE0` frame.
    Frame,
}

/// Why a request failed (spec 21 S8). Counted per kind in [`Report::errors`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageError {
    /// Data failed a check.
    Corrupt(Corrupt),
    /// The file ended before the request's range.
    Truncated,
    /// A size or range does not match its destination.
    SizeMismatch,
    /// Not supported (GDEFLATE, `TILES`, reserved bits, the hook into memory, a preset dictionary...).
    Unsupported,
    /// The entropy frame names an empty slot or a table of another log.
    NoTables,
    /// Larger than a staging span or the decode bound.
    TooLarge,
    /// Cancelled by tag or by `Close`.
    Cancelled,
    /// A Win32 I/O error code.
    Io(u32),
    /// The mount refused the path (a Win32 error code).
    Mount(u32),
    /// The sink refused a destination or fence.
    Sink(&'static str),
    /// The device was lost (`VK_ERROR_DEVICE_LOST`, and nothing else).
    DeviceLost,
    /// A Vulkan call of the sink failed with exactly this `VkResult`, which is not device loss.
    Vulkan(i32),
}

/// Names of the error kinds, indexed by [`StorageError::kind`].
pub const ERROR_KINDS: [&str; 14] = [
    "corrupt_zlib", "corrupt_entropy", "corrupt_frame", "truncated", "size_mismatch", "unsupported", "no_tables", "too_large", "cancelled", "io", "mount", "sink", "device_lost",
    "vulkan",
];

impl StorageError {
    /// Index into [`ERROR_KINDS`].
    pub fn kind(self) -> usize {
        match self {
            Self::Corrupt(Corrupt::Zlib) => 0,
            Self::Corrupt(Corrupt::Entropy) => 1,
            Self::Corrupt(Corrupt::Frame) => 2,
            Self::Truncated => 3,
            Self::SizeMismatch => 4,
            Self::Unsupported => 5,
            Self::NoTables => 6,
            Self::TooLarge => 7,
            Self::Cancelled => 8,
            Self::Io(_) => 9,
            Self::Mount(_) => 10,
            Self::Sink(_) => 11,
            Self::DeviceLost => 12,
            Self::Vulkan(_) => 13,
        }
    }

    /// The public HRESULT reported to the guest (spec 21 S8).
    pub fn hresult(self) -> Hresult {
        match self {
            Self::Corrupt(_) => hresult_from_win32(abi::ERROR_INVALID_DATA),
            Self::Truncated => abi::E_DSTORAGE_END_OF_FILE,
            Self::SizeMismatch => abi::E_DSTORAGE_INVALID_DESTINATION_SIZE,
            Self::Unsupported | Self::Sink(_) => abi::E_INVALIDARG,
            Self::NoTables | Self::DeviceLost | Self::Vulkan(_) => E_FAIL,
            Self::TooLarge => abi::E_DSTORAGE_REQUEST_TOO_LARGE,
            Self::Cancelled => abi::E_ABORT,
            Self::Io(c) | Self::Mount(c) => hresult_from_win32(c),
        }
    }
}

impl From<SinkError> for StorageError {
    fn from(e: SinkError) -> Self {
        match e {
            SinkError::Refused(why) => Self::Sink(why),
            SinkError::Vulkan(r) => Self::Vulkan(r.as_raw()),
            SinkError::DeviceLost => Self::DeviceLost,
        }
    }
}

impl std::fmt::Display for StorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({self:?})", ERROR_KINDS[self.kind()])
    }
}

impl std::error::Error for StorageError {}

/// Why [`register`] or [`set_table`] failed.
#[derive(Debug)]
pub enum InstallError {
    /// A runtime is already installed (or, for [`set_table`], none is).
    Installed,
    /// The registry refused the DLL or export.
    Registry(RegistryError),
    /// Neither IoRing nor a completion port could be created.
    Io,
    /// A GPU object could not be created.
    Gpu(biscuit_gpu::Error),
    /// [`set_table`]: bad slot, log or length, a slot in use by a decode in flight, or no entropy hook.
    Table(&'static str),
}

struct Installed {
    shared: Arc<engine::Shared>,
    thread: std::thread::JoinHandle<()>,
}

static RT: Mutex<Option<Installed>> = Mutex::new(None);

/// Publishes a fence, calling the error recorder before any fallback. With no recorder, the refusal has already
/// been recorded and publication binds the value directly to `after` without submitting work.
pub type FencePublisher = Box<dyn Fn(u64, u64, RetireAt, Option<&mut dyn FnMut(SinkError)>) + Send + Sync>;

/// Installs a one-shot wakeup for the frontend's device-loss latch, including a loss already observed.
pub type LossSubscription = Box<dyn FnOnce(Arc<dyn Fn() + Send + Sync>)>;

/// The lane sink and its storage-specific hooks (spec 21 T1), supplied by the frontend at registration.
pub type Frontend = (Arc<dyn StreamSink>, FencePublisher, LossSubscription);

/// Starts the storage runtime over `frontend` and `mount` (guest paths), and adds `biscuit_storage.dll`
/// with its one export, `BiscuitStorageGetFactory`, to `reg`. Uninstall it with [`uninstall`] before the frontend.
pub fn register(reg: &mut Registry, frontend: Frontend, mount: Arc<dyn Mount>) -> Result<(), InstallError> {
    let mut slot = RT.lock().unwrap_or_else(PoisonError::into_inner);
    if slot.is_some() {
        return Err(InstallError::Installed);
    }
    reg.shim(DLL).map_err(InstallError::Registry)?;
    reg.export(DLL, ExportKey::Name("BiscuitStorageGetFactory".into()), get_factory as *const () as usize).map_err(InstallError::Registry)?;
    let (shared, thread) = engine::start(frontend, mount)?;
    *slot = Some(Installed { shared, thread });
    Ok(())
}

/// Stops the dispatcher (cancelling what has not reached the GPU, waiting for what has), frees its objects and
/// returns the final report; `None` when nothing was installed. Entries a queue holds unsubmitted are submitted then
/// (spec 21 C3): each request ends `E_ABORT`, each status entry and fence signal fires in enqueue order (a signal
/// through the sink, still installed). Admission closes for every queue at once before that drain (spec 21 T1), so
/// when this returns every admitted marker has been published. Later enqueues are refused with `E_ABORT`; a refused
/// signal publishes its value on the CPU after its queue's admitted entries retire.
pub fn uninstall() -> Option<Report> {
    let Installed { shared, thread } = RT.lock().unwrap_or_else(PoisonError::into_inner).take()?;
    shared.stop();
    let _ = thread.join();
    shared.shutdown();
    Some(shared.report())
}

/// The counters so far.
pub fn report() -> Option<Report> {
    RT.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map(|i| i.shared.report())
}

/// Loads a synthetic entropy table (`1 << log` entries of `symbol | bits << 8 | base << 16`) into `slot`; returns its
/// [`table_id`]. Refused while a decode using the slot is in flight.
pub fn set_table(slot: u32, log: u32, entries: &[u32]) -> Result<u64, InstallError> {
    let shared = RT.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map(|i| i.shared.clone()).ok_or(InstallError::Installed)?;
    shared.set_table(slot, log, entries.to_vec())
}

/// `--fault-injection` only (owner amendment, §10): requests whose `CancellationTag & mask == value` are held before
/// their first read until `after` other requests reached a terminal state (or nothing else is live), so a delayed
/// first request finishes after later ones, deterministically and without sleeping.
#[cfg(feature = "fault-injection")]
pub fn delay_tag(mask: u64, value: u64, after: u32) -> Result<(), InstallError> {
    let shared = RT.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map(|i| i.shared.clone()).ok_or(InstallError::Installed)?;
    shared.set_delay(mask, value, after);
    Ok(())
}

#[cfg(feature = "fault-injection")]
pub use plant::{arm_swizzle, swizzle_hits};

/// `BiscuitStorageGetFactory(riid, ppv)`.
unsafe extern "system" fn get_factory(riid: *const Guid, ppv: *mut *mut c_void) -> Hresult {
    let Some(shared) = RT.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map(|i| i.shared.clone()) else { return E_FAIL };
    // SAFETY: guest contract: `riid` is a GUID and `ppv` writable (or null).
    unsafe { com::hand_out::<queue::Factory>(com::Obj::create(queue::Factory(shared)), riid, ppv) }
}
