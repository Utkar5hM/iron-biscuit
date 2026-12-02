//! `MODE_SERVICES` (spec 17 §7.1): the loader, thread and exception checks, the task engine, `XSystem`, offline
//! `XUser`, `XGameSave`, the absent-device sinks and dynamic lookup hits; `MODE_PROBE` is the one planted
//! `GetProcAddress` miss ([`probe`]), kept out of the services boot so a clean boot counts 0 probes.

use crate::api::*;
use crate::{Shared, check, tasks, tls, wide};
use biscuit_guests::*;
use core::ffi::{c_char, c_void};
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicU32, Ordering::SeqCst};

const E_NOTIMPL: i32 = 0x8000_4001_u32 as i32;
const E_NOT_SUFFICIENT_BUFFER: i32 = 0x8007_007A_u32 as i32;
const E_NOT_FOUND_1168: i32 = 0x8007_0490_u32 as i32;
const E_GS_INVALID_CONTAINER_NAME: i32 = 0x8083_0001_u32 as i32;
const E_GS_BLOB_NOT_FOUND: i32 = 0x8083_0008_u32 as i32;
const ERROR_PROC_NOT_FOUND: u32 = 127;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const INFINITE: u32 = u32::MAX;
const IDS: u32 = 20_000;

pub fn run(h: &HostTable) {
    tls::primary_checks();
    workers();
    crate::seh::run();
    tasks::run();
    system();
    users_and_saves(h.save_mode);
    sinks();
    dynamic_lookup();
}

// ---- threads and TLS ----------------------------------------------------------------------------------------------

static WORKER_TID: AtomicU32 = AtomicU32::new(0);
static WORKER_OK: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn worker(_param: *mut c_void) -> u32 {
    let tid = GetCurrentThreadId();
    WORKER_TID.store(tid, SeqCst);
    // The attach callback ran on this thread before this routine, and the block holds the template, not the
    // primary thread's scribbles.
    let fresh = tls::attached(tid) && tls::pristine();
    tls::scribble(0xDEAD, u64::from(tid));
    let mine = tls::read_back() == (0xDEAD, u64::from(tid));
    WORKER_OK.store(u32::from(fresh && mine), SeqCst);
    7
}

/// A `CreateThread` worker gets its own TLS block (template values, zeroed tail), the attach callback before its
/// routine and the detach callback after it; the primary thread's block is untouched.
fn workers() {
    let mut tid = 0u32;
    let handle = CreateThread(null(), 0, worker, null_mut(), 0, &mut tid);
    check!(!handle.is_null());
    check!(WaitForSingleObject(handle, INFINITE) == 0);
    let mut code = 0u32;
    check!(GetExitCodeThread(handle, &mut code) != 0 && code == 7);
    CloseHandle(handle);
    check!(WORKER_OK.load(SeqCst) == 1);
    check!(WORKER_TID.load(SeqCst) == tid && tid != GetCurrentThreadId());
    check!(tls::detached(tid));
    check!(tls::DAMAGED.load(SeqCst) == 0);
    check!(tls::read_back() == (0xA11CE, 0xB0B));
    crate::note(KEY_TLS_WORKER, u64::from(tls::attached(tid)), u64::from(tls::detached(tid)));
    crate::note(KEY_TLS_PRIMARY, u64::from(tls::PROCESS_ATTACH.load(SeqCst)), u64::from(tls::PROCESS_ATTACH_INTACT.load(SeqCst)));
}

// ---- XSystem ------------------------------------------------------------------------------------------------------

fn text_is(field: &[u8; 64], want: &str) -> bool {
    let w = want.as_bytes();
    field[..w.len()] == *w && field[w.len()..].iter().all(|&b| b == 0)
}

fn system() {
    check!(XSystemGetDeviceType() == EXPECT_DEVICE_TYPE);
    let info = XSystemGetAnalyticsInfo();
    check!(size_of::<AnalyticsInfo>() == 144);
    check!(info.os_version == EXPECT_OS_VERSION);
    check!(info.hosting_os_version == EXPECT_HOSTING_VERSION);
    check!(text_is(&info.family, EXPECT_FAMILY));
    check!(text_is(&info.form, EXPECT_FORM));
    let rt = XSystemGetRuntimeInfo();
    check!(size_of::<RuntimeInfo>() == 16);
    check!(rt.runtime_version == EXPECT_RUNTIME_VERSION && rt.available_version == EXPECT_AVAILABLE_VERSION);
}

// ---- XUser and XGameSave ------------------------------------------------------------------------------------------

static BLOCK: Shared<AsyncBlock> = Shared::new(AsyncBlock::new(None));

/// A fresh block on the process queue with no callback: the call is over when `XAsyncGetStatus(wait)` returns.
fn block() -> *mut AsyncBlock {
    // SAFETY: the shared block is used by the primary thread only, one call at a time (each caller waits first).
    unsafe { BLOCK.get().write(AsyncBlock::new(None)) };
    BLOCK.get()
}

fn gamertag(user: usize, component: u32, want: &str) {
    let mut buf = [0xAAu8; 128];
    let mut used = 0usize;
    check!(XUserGetGamertag(user, component, buf.len(), buf.as_mut_ptr().cast(), &mut used) == 0);
    check!(used == want.len() + 1 && buf[..want.len()] == *want.as_bytes() && buf[want.len()] == 0);
    if !want.is_empty() {
        check!(XUserGetGamertag(user, component, want.len(), buf.as_mut_ptr().cast(), &mut used) == E_NOT_SUFFICIENT_BUFFER);
    }
}

fn users_and_saves(save_mode: u32) {
    let b = block();
    check!(XUserAddAsync(1, b) == 0);
    check!(XAsyncGetStatus(b, 1) == 0);
    let mut user = 0usize;
    check!(XUserAddResult(b, &mut user) == 0 && user != 0);

    let (mut id, mut local, mut state, mut max) = (0u64, 0u64, 9u32, 0u32);
    check!(XUserGetId(user, &mut id) == 0 && id == EXPECT_USER_ID);
    check!(XUserGetLocalId(user, &mut local) == 0 && local == EXPECT_LOCAL_ID);
    check!(XUserGetState(user, &mut state) == 0 && state == 0);
    check!(XUserGetMaxUsers(&mut max) == 0 && max == 1);
    gamertag(user, 0, EXPECT_GAMERTAG);
    gamertag(user, 1, EXPECT_GAMERTAG);
    gamertag(user, 2, "");
    gamertag(user, 3, EXPECT_GAMERTAG);
    check!(XUserGetGamertag(user, 4, 64, null_mut(), null_mut()) != 0);

    let mut dup = 0usize;
    check!(XUserDuplicateHandle(user, &mut dup) == 0 && dup == user);
    XUserCloseHandle(dup);
    check!(XUserGetId(user, &mut id) == 0);
    saves(user, save_mode);
    XUserCloseHandle(user);
}

static BLOB: Shared<[u8; 1000]> = Shared::new([0; 1000]);
static RESULT: Shared<[u64; 640]> = Shared::new([0; 640]);
const META: &[u8] = b"biscuit-save-meta";

fn fill_blob() {
    let p = BLOB.get().cast::<u8>();
    for i in 0..1000usize {
        let word = pattern((i / 8) as u64, SEED_SMALL);
        // SAFETY: `i < 1000`, inside the static blob.
        unsafe { p.add(i).write((word >> ((i % 8) * 8)) as u8) };
    }
}

fn blob_matches(data: *const u8, len: usize) -> bool {
    let p = BLOB.get().cast::<u8>();
    // SAFETY: the static blob holds 1000 bytes and `data` is checked for `len == 1000` first.
    len == 1000 && (0..len).all(|i| unsafe { data.add(i).read() == p.add(i).read() })
}

fn same_name(p: *const c_char, want: &[u8]) -> bool {
    // SAFETY: the engine returns NUL-terminated names inside the result buffer.
    (0..=want.len()).all(|i| unsafe { p.cast::<u8>().add(i).read() } == want.get(i).copied().unwrap_or(0))
}

/// Reads `names` back through `XGameSaveReadBlobDataAsync`; returns the status and, on success, the blob count.
fn read(container: usize, names: &[*const c_char]) -> (i32, u32) {
    let b = block();
    check!(XGameSaveReadBlobDataAsync(container, names.as_ptr(), names.len() as u32, b) == 0);
    let status = XAsyncGetStatus(b, 1);
    if status != 0 {
        return (status, 0);
    }
    let mut size = 0usize;
    check!(XAsyncGetResultSize(b, &mut size) == 0 && size <= size_of::<[u64; 640]>());
    let mut count = 0u32;
    check!(XGameSaveReadBlobDataResult(b, size as u32, RESULT.get().cast(), &mut count) == 0);
    (0, count)
}

fn check_blobs(count: u32, with_meta: bool) {
    let blobs = RESULT.get().cast::<SaveBlob>();
    check!(count == if with_meta { 2 } else { 1 });
    let (mut got_profile, mut got_meta) = (false, false);
    for i in 0..count as usize {
        // SAFETY: the engine wrote `count` blob records at the start of the result buffer.
        let blob = unsafe { &*blobs.add(i) };
        if same_name(blob.name, b"profile.bin") {
            got_profile = blob_matches(blob.data, blob.size as usize);
        } else if same_name(blob.name, b"meta") {
            // SAFETY: `data` points at `size` bytes inside the result buffer.
            got_meta = blob.size as usize == META.len() && (0..META.len()).all(|j| unsafe { blob.data.add(j).read() } == META[j]);
        }
    }
    check!(got_profile && got_meta == with_meta);
}

fn saves(user: usize, mode: u32) {
    fill_blob();
    let b = block();
    check!(XGameSaveInitializeProviderAsync(user, c"CFG-0001".as_ptr(), 0, b) == 0);
    check!(XAsyncGetStatus(b, 1) == 0);
    let mut provider = 0usize;
    check!(XGameSaveInitializeProviderResult(b, &mut provider) == 0 && provider != 0);

    let mut bad = 0usize;
    check!(XGameSaveCreateContainer(provider, c"..\\escape".as_ptr(), &mut bad) == E_GS_INVALID_CONTAINER_NAME);
    check!(XGameSaveCreateContainer(provider, c"a/b".as_ptr(), &mut bad) == E_GS_INVALID_CONTAINER_NAME);
    check!(XGameSaveCreateContainer(provider, c"slot1".as_ptr(), &mut bad) == 0);
    let container = bad;

    let names = [c"profile.bin".as_ptr(), c"meta".as_ptr()];
    if mode != SAVE_READ_ONLY {
        let mut update = 0usize;
        check!(XGameSaveCreateUpdate(container, c"Slot One".as_ptr(), &mut update) == 0);
        check!(XGameSaveSubmitBlobWrite(update, c"profile.bin".as_ptr(), BLOB.get().cast(), 1000) == 0);
        check!(XGameSaveSubmitBlobWrite(update, c"meta".as_ptr(), META.as_ptr(), META.len()) == 0);
        check!(XGameSaveSubmitUpdate(update) == 0);
        XGameSaveCloseUpdate(update);
    }
    // Written now, or committed by the previous boot: either way the blobs come back byte-exact.
    let (status, count) = read(container, &names);
    check!(status == 0);
    check_blobs(count, true);
    check!(read(container, &[c"nope".as_ptr()]).0 == E_GS_BLOB_NOT_FOUND);

    match mode {
        SAVE_NORMAL => {
            let mut update = 0usize;
            check!(XGameSaveCreateUpdate(container, c"Slot One".as_ptr(), &mut update) == 0);
            check!(XGameSaveSubmitBlobDelete(update, c"meta".as_ptr()) == 0);
            check!(XGameSaveSubmitUpdate(update) == 0);
            XGameSaveCloseUpdate(update);
            check!(read(container, &[c"meta".as_ptr()]).0 == E_GS_BLOB_NOT_FOUND);
            let (status, count) = read(container, &[c"profile.bin".as_ptr()]);
            check!(status == 0);
            check_blobs(count, false);
            check!(XGameSaveDeleteContainer(provider, c"slot1".as_ptr()) == 0);
        }
        SAVE_READ_ONLY => check!(XGameSaveDeleteContainer(provider, c"slot1".as_ptr()) == 0),
        _ => {}
    }
    XGameSaveCloseContainer(container);
    XGameSaveCloseProvider(provider);
}

// ---- absent devices and dynamic lookup ----------------------------------------------------------------------------

fn sinks() {
    let mut p = core::ptr::dangling_mut::<c_void>();
    check!(GameInputCreate(&mut p) == E_NOTIMPL && p.is_null());
    let mut p = core::ptr::dangling_mut::<c_void>();
    check!(XAudio2Create(&mut p, 0, 1) == E_NOT_FOUND_1168 && p.is_null());
}

fn dynamic_lookup() {
    static RUNTIME: [u16; 17] = wide("xgameruntime.dll");
    static MISSING_DLL: [u16; 11] = wide("nosuch.dll");
    let module = GetModuleHandleW(RUNTIME.as_ptr());
    check!(!module.is_null());
    let f = GetProcAddress(module, c"XSystemGetDeviceType".as_ptr());
    check!(!f.is_null());
    if !f.is_null() {
        // SAFETY: the export `XSystemGetDeviceType` is `extern "system" fn() -> u32`.
        let device: extern "system" fn() -> u32 = unsafe { core::mem::transmute(f) };
        check!(device() == EXPECT_DEVICE_TYPE);
    }
    SetLastError(0);
    check!(GetModuleHandleW(MISSING_DLL.as_ptr()).is_null() && GetLastError() == ERROR_MOD_NOT_FOUND);
}

/// `MODE_PROBE`: the planted dynamic miss. `GetProcAddress` of an export `xgameruntime.dll` does not have returns NULL
/// with `ERROR_PROC_NOT_FOUND` and counts one loader probe.
pub fn probe() {
    static RUNTIME: [u16; 17] = wide("xgameruntime.dll");
    let module = GetModuleHandleW(RUNTIME.as_ptr());
    check!(!module.is_null());
    SetLastError(0);
    let missing = GetProcAddress(module, c"NonExistentExport".as_ptr());
    check!(missing.is_null() && GetLastError() == ERROR_PROC_NOT_FOUND);
}
