//! `biscuit-svc`: the runtime services a guest image imports by name (spec 17 §6).
//!
//! [`registry`] is the one export table the harness, the runner and `biscuit-inspect` use. It calls
//! `biscuit_os::register_kernelx`, then declares three shim modules:
//! - `xgameruntime.dll` (in `SHIM_ONLY`, never looked up on the host): the 23 flat `XTaskQueue*` / `XAsync*` exports
//!   forwarded to `biscuit_os::task` [A `libHttpClient`], three `XSystem` getters, nine offline `XUser` calls and
//!   thirteen local-directory `XGameSave` calls [A public GDK reference];
//! - `gameinput.dll` and `xaudio2_9.dll`: one absent-device entry point each, which writes NULL and returns a
//!   documented failure.
//!
//! Everything else imported from these modules is left unregistered on purpose, so the loader binds it to a
//! fail-loud trampoline (spec 17 §4.4): no stub here returns `S_OK` for work it did not do.

mod abi;
mod job;
mod save;
mod sinks;
mod store;
mod system;
mod task;
mod user;

pub use abi::{XGameSaveBlob, XGameSaveBlobInfo, XGameSaveContainerInfo, XSystemAnalyticsInfo, XSystemRuntimeInfo, XVersion};

use biscuit_os::{ExportKey, Registry, RegistryError};
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

/// The services module every runtime export below is declared in.
pub const XGAMERUNTIME: &str = "xgameruntime.dll";
/// The input module: one absent-device entry point.
pub const GAMEINPUT: &str = "gameinput.dll";
/// The audio module: one absent-device entry point.
pub const XAUDIO2: &str = "xaudio2_9.dll";

/// Host-side answers of the services layer. One value is active at a time; [`registry`] installs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SvcConfig {
    /// `XSystemGetDeviceType` (`XSystemDeviceType`: 1 = `Pc`).
    pub device_type: u32,
    /// `XSystemAnalyticsInfo::osVersion`, as the raw `XVersion` value.
    pub os_version: u64,
    /// `XSystemAnalyticsInfo::hostingOsVersion`, as the raw `XVersion` value.
    pub hosting_os_version: u64,
    /// `XSystemAnalyticsInfo::family` (at most 63 bytes are returned).
    pub family: String,
    /// `XSystemAnalyticsInfo::form` (at most 63 bytes are returned).
    pub form: String,
    /// `XSystemRuntimeInfo::runtimeVersion`, as the raw `XVersion` value.
    pub runtime_version: u64,
    /// `XSystemRuntimeInfo::availableVersion`, as the raw `XVersion` value.
    pub available_version: u64,
    /// `XUserGetId` of the one offline user.
    pub user_id: u64,
    /// `XUserGetLocalId` of the one offline user.
    pub local_user_id: u64,
    /// Gamertag of the one offline user; each component is cut at a character boundary to its documented maximum.
    pub gamertag: String,
    /// Root of the local save store: `<save_root>/<configurationId>/<user id>/<container>/`.
    pub save_root: PathBuf,
}

impl Default for SvcConfig {
    fn default() -> Self {
        Self {
            device_type: 1,
            os_version: 0,
            hosting_os_version: 0,
            family: "Windows".to_owned(),
            form: "Desktop".to_owned(),
            runtime_version: 0,
            available_version: 0,
            user_id: 1,
            local_user_id: 1,
            gamertag: "Player".to_owned(),
            save_root: std::env::temp_dir().join("biscuit-save"),
        }
    }
}

impl SvcConfig {
    /// The default configuration with its save store under `save_root`.
    pub fn with_save_root(save_root: impl Into<PathBuf>) -> Self {
        Self { save_root: save_root.into(), ..Self::default() }
    }
}

static CONFIG: RwLock<Option<Arc<SvcConfig>>> = RwLock::new(None);

/// The active configuration (the default until [`registry`] installs one).
fn config() -> Arc<SvcConfig> {
    let cur = CONFIG.read().unwrap_or_else(PoisonError::into_inner).clone();
    cur.unwrap_or_else(|| Arc::new(SvcConfig::default()))
}

/// Installs `cfg` as the active configuration and builds the full export table.
///
/// May be called again (a new boot or a test reconfiguring the store): the new values apply to every later call.
/// Live handles are kept, so a leaked handle from an earlier boot still shows in [`live_counts`]; save handles keep
/// the directory they were opened on.
pub fn registry(cfg: &SvcConfig) -> Result<Registry, RegistryError> {
    *CONFIG.write().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(cfg.clone()));
    let mut reg = Registry::new();
    biscuit_os::register_kernelx(&mut reg)?;
    for dll in [XGAMERUNTIME, GAMEINPUT, XAUDIO2] {
        reg.shim(dll)?;
    }
    let groups: [&[(&str, usize)]; 4] = [&task::exports(), &system::exports(), &user::exports(), &save::exports()];
    for (name, f) in groups.into_iter().flatten() {
        reg.export(XGAMERUNTIME, ExportKey::Name((*name).into()), *f)?;
    }
    let (gi, xa) = sinks::exports();
    reg.export(GAMEINPUT, ExportKey::Name(gi.0.into()), gi.1)?;
    reg.export(XAUDIO2, ExportKey::Name(xa.0.into()), xa.1)?;
    Ok(reg)
}

/// Live handles, for the Gate 6 zero-leak check: `(users, save providers, save containers + save updates)`.
pub fn live_counts() -> (usize, usize, usize) {
    let (providers, rest) = save::live();
    (user::live(), providers, rest)
}

// ---- shared helpers ----------------------------------------------------------------------------------------------

pub(crate) type Hresult = i32;
pub(crate) const S_OK: Hresult = 0;
pub(crate) const E_NOTIMPL: Hresult = 0x8000_4001_u32 as i32;
pub(crate) const E_UNEXPECTED: Hresult = 0x8000_FFFF_u32 as i32;
pub(crate) const E_FAIL: Hresult = 0x8000_4005_u32 as i32;
pub(crate) const E_INVALIDARG: Hresult = 0x8007_0057_u32 as i32;
pub(crate) const E_ILLEGAL_METHOD_CALL: Hresult = 0x8000_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)`.
pub(crate) const E_NOT_SUFFICIENT_BUFFER: Hresult = 0x8007_007A_u32 as i32;

/// `HRESULT_FROM_WIN32(code)`.
pub(crate) const fn hresult_from_win32(code: u32) -> Hresult {
    if code == 0 { S_OK } else { (0x8007_0000 | (code & 0xFFFF)) as i32 }
}

/// Address of an export, as the registry stores it.
macro_rules! addr {
    ($f:expr) => {
        $f as *const () as usize
    };
}
pub(crate) use addr;

/// Locks `m`, ignoring poisoning (a panic across `extern "system"` aborts the process anyway).
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A NUL-terminated UTF-8 string from the guest; `None` for NULL or invalid UTF-8.
///
/// # Safety
/// `p` is NULL or points to a NUL-terminated string that stays valid for `'a`.
pub(crate) unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    // SAFETY: non-NULL and NUL-terminated per the caller's contract.
    unsafe { CStr::from_ptr(p) }.to_str().ok()
}

/// Reference-counted opaque handles of one kind. Values are tagged with `base`, so a handle of another kind (or a
/// stale one) is rejected instead of dereferenced: the guest only ever sees a number.
pub(crate) struct Table<T> {
    base: usize,
    next: usize,
    live: BTreeMap<usize, (u32, T)>,
}

impl<T> Table<T> {
    pub(crate) const fn new(base: usize) -> Self {
        Self { base, next: 0, live: BTreeMap::new() }
    }

    pub(crate) fn insert(&mut self, value: T) -> usize {
        self.next += 1;
        let h = self.base | self.next;
        self.live.insert(h, (1, value));
        h
    }

    pub(crate) fn get(&self, h: usize) -> Option<&T> {
        self.live.get(&h).map(|(_, v)| v)
    }

    pub(crate) fn get_mut(&mut self, h: usize) -> Option<&mut T> {
        self.live.get_mut(&h).map(|(_, v)| v)
    }

    /// One more reference; `false` for an unknown handle.
    pub(crate) fn dup(&mut self, h: usize) -> bool {
        self.live.get_mut(&h).map(|(n, _)| *n += 1).is_some()
    }

    /// Drops one reference; the value once the last one is gone.
    pub(crate) fn close(&mut self, h: usize) -> Option<T> {
        let (n, _) = self.live.get_mut(&h)?;
        *n -= 1;
        if *n == 0 { self.live.remove(&h).map(|(_, v)| v) } else { None }
    }

    pub(crate) fn len(&self) -> usize {
        self.live.len()
    }
}
