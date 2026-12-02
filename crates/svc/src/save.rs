//! Local `XGameSave` [A public GDK reference]: provider, container and update handles over the directory store of
//! `store`. Container names (and configuration ids) that are not a safe single path component are refused with
//! `E_GS_INVALID_CONTAINER_NAME` before any path is built; bad blob names are `E_INVALIDARG`. Calls not listed in
//! `exports` (container and blob enumeration, quotas, sync UI) are not registered and bind to the trampoline.

#![allow(non_snake_case)]

use crate::abi::XGameSaveBlob;
use crate::job::{self, Payload};
use crate::store::{self, E_GS_INVALID_CONTAINER_NAME, E_GS_PROVIDED_BUFFER_TOO_SMALL, Op, hr_io, valid_name};
use crate::{E_ILLEGAL_METHOD_CALL, E_INVALIDARG, Hresult, S_OK, Table, addr, config, cstr, lock, user};
use biscuit_os::task::{self as t, XAsyncBlock};
use std::ffi::{c_char, c_void};
use std::mem::size_of;
use std::path::PathBuf;
use std::sync::Mutex;

struct Provider {
    root: PathBuf,
}

struct Container {
    dir: PathBuf,
}

struct Update {
    dir: PathBuf,
    display: Option<String>,
    ops: Vec<Op>,
    submitted: bool,
}

static PROVIDERS: Mutex<Table<Provider>> = Mutex::new(Table::new(0x4753_5000_0000));
static CONTAINERS: Mutex<Table<Container>> = Mutex::new(Table::new(0x4753_4300_0000));
static UPDATES: Mutex<Table<Update>> = Mutex::new(Table::new(0x4753_5500_0000));
static ID_INIT: u8 = 0;
static ID_READ: u8 = 0;

/// `(providers, containers + updates)` still open.
pub(crate) fn live() -> (usize, usize) {
    (lock(&PROVIDERS).len(), lock(&CONTAINERS).len() + lock(&UPDATES).len())
}

/// Writes `h` to the guest's out pointer.
///
/// # Safety
/// `out` is non-NULL and writable for one handle.
unsafe fn put(out: *mut usize, h: usize) -> Hresult {
    // SAFETY: per the caller's contract.
    unsafe { out.write_unaligned(h) };
    S_OK
}

fn close_provider(h: usize) {
    lock(&PROVIDERS).close(h);
}

unsafe extern "system" fn XGameSaveInitializeProviderAsync(
    user: usize,
    configuration_id: *const c_char,
    _sync_on_demand: u8,
    block: *mut XAsyncBlock,
) -> Hresult {
    let Some(uid) = user::user_id(user) else { return E_INVALIDARG };
    // SAFETY: guest string, NULL-checked inside.
    let Some(cfg) = (unsafe { cstr(configuration_id) }) else { return E_INVALIDARG };
    if !valid_name(cfg) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    let root = config().save_root.join(cfg).join(uid.to_string());
    let work = Box::new(move || {
        std::fs::create_dir_all(&root).map_err(|e| hr_io(&e))?;
        Ok(Payload::handle(lock(&PROVIDERS).insert(Provider { root }), close_provider))
    });
    // SAFETY: `block` is the guest's async block, forwarded.
    unsafe { job::begin(block, &ID_INIT, work) }
}

unsafe extern "system" fn XGameSaveInitializeProviderResult(block: *mut XAsyncBlock, provider: *mut usize) -> Hresult {
    // SAFETY: guest arguments forwarded; checked inside.
    unsafe { job::handle_result(block, &ID_INIT, provider) }
}

extern "system" fn XGameSaveCloseProvider(provider: usize) {
    close_provider(provider);
}

/// The directory of container `name` under `provider`.
///
/// # Safety
/// `name` is NULL or a NUL-terminated guest string.
unsafe fn container_dir(provider: usize, name: *const c_char) -> Result<PathBuf, Hresult> {
    // SAFETY: per the caller's contract.
    let name = unsafe { cstr(name) }.ok_or(E_GS_INVALID_CONTAINER_NAME)?;
    if !valid_name(name) {
        return Err(E_GS_INVALID_CONTAINER_NAME);
    }
    let root = lock(&PROVIDERS).get(provider).map(|p| p.root.clone()).ok_or(E_INVALIDARG)?;
    Ok(root.join(name))
}

unsafe extern "system" fn XGameSaveCreateContainer(provider: usize, name: *const c_char, out: *mut usize) -> Hresult {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: guest string, NULL-checked inside.
    let dir = match unsafe { container_dir(provider, name) } {
        Ok(d) => d,
        Err(hr) => return hr,
    };
    if let Err(e) = store::open(&dir) {
        return hr_io(&e);
    }
    let h = lock(&CONTAINERS).insert(Container { dir });
    // SAFETY: `out` is non-NULL.
    unsafe { put(out, h) }
}

extern "system" fn XGameSaveCloseContainer(container: usize) {
    lock(&CONTAINERS).close(container);
}

unsafe extern "system" fn XGameSaveCreateUpdate(container: usize, display: *const c_char, out: *mut usize) -> Hresult {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let Some(dir) = lock(&CONTAINERS).get(container).map(|c| c.dir.clone()) else { return E_INVALIDARG };
    let display = if display.is_null() {
        None
    } else {
        // SAFETY: non-NULL guest string.
        match unsafe { cstr(display) } {
            Some(s) => Some(s.to_owned()),
            None => return E_INVALIDARG,
        }
    };
    let h = lock(&UPDATES).insert(Update { dir, display, ops: Vec::new(), submitted: false });
    // SAFETY: `out` is non-NULL.
    unsafe { put(out, h) }
}

extern "system" fn XGameSaveCloseUpdate(update: usize) {
    lock(&UPDATES).close(update);
}

/// Queues one operation on a live, unsubmitted update.
fn queue(update: usize, name: &str, data: Option<Vec<u8>>) -> Hresult {
    if !valid_name(name) {
        return E_INVALIDARG;
    }
    let mut updates = lock(&UPDATES);
    let Some(u) = updates.get_mut(update) else { return E_INVALIDARG };
    if u.submitted {
        return E_ILLEGAL_METHOD_CALL;
    }
    u.ops.push((name.to_owned(), data));
    S_OK
}

unsafe extern "system" fn XGameSaveSubmitBlobWrite(
    update: usize,
    name: *const c_char,
    data: *const u8,
    byte_count: usize,
) -> Hresult {
    // SAFETY: guest string, NULL-checked inside.
    let Some(name) = (unsafe { cstr(name) }) else { return E_INVALIDARG };
    // `byteCount` is a `size_t` [A]; a blob's recorded size (`XGameSaveBlobInfo::size`) is a `u32`, so larger is refused.
    if (data.is_null() && byte_count != 0) || u32::try_from(byte_count).is_err() {
        return E_INVALIDARG;
    }
    let bytes = if byte_count == 0 {
        Vec::new()
    } else {
        // SAFETY: `data` is non-NULL and readable for `byte_count` bytes per the guest's contract; copied before returning.
        unsafe { std::slice::from_raw_parts(data, byte_count) }.to_vec()
    };
    queue(update, name, Some(bytes))
}

unsafe extern "system" fn XGameSaveSubmitBlobDelete(update: usize, name: *const c_char) -> Hresult {
    // SAFETY: guest string, NULL-checked inside.
    let Some(name) = (unsafe { cstr(name) }) else { return E_INVALIDARG };
    queue(update, name, None)
}

extern "system" fn XGameSaveSubmitUpdate(update: usize) -> Hresult {
    let (dir, display, ops) = {
        let mut updates = lock(&UPDATES);
        let Some(u) = updates.get_mut(update) else { return E_INVALIDARG };
        if u.submitted {
            return E_ILLEGAL_METHOD_CALL;
        }
        u.submitted = true;
        (u.dir.clone(), u.display.take(), std::mem::take(&mut u.ops))
    };
    match store::commit(&dir, display.as_deref(), &ops) {
        Ok(()) => S_OK,
        Err(e) => hr_io(&e),
    }
}

unsafe extern "system" fn XGameSaveReadBlobDataAsync(
    container: usize,
    names: *const *const c_char,
    count: u32,
    block: *mut XAsyncBlock,
) -> Hresult {
    let Some(dir) = lock(&CONTAINERS).get(container).map(|c| c.dir.clone()) else { return E_INVALIDARG };
    // Names are copied now: the guest's array need not outlive this call.
    let wanted = if names.is_null() || count == 0 {
        None
    } else {
        let mut v = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            // SAFETY: `names` holds `count` string pointers per the guest's contract.
            let Some(n) = (unsafe { cstr(*names.add(i)) }) else { return E_INVALIDARG };
            if !valid_name(n) {
                return E_INVALIDARG;
            }
            v.push(n.to_owned());
        }
        Some(v)
    };
    let work = Box::new(move || store::read(&dir, wanted.as_deref()).map(Payload::Blobs));
    // SAFETY: `block` is the guest's async block, forwarded.
    unsafe { job::begin(block, &ID_READ, work) }
}

unsafe extern "system" fn XGameSaveReadBlobDataResult(
    block: *mut XAsyncBlock,
    size: u32,
    blobs: *mut XGameSaveBlob,
    count: *mut u32,
) -> Hresult {
    if block.is_null() || blobs.is_null() || count.is_null() {
        return E_INVALIDARG;
    }
    let mut need = 0usize;
    // SAFETY: `block` is the guest's async block; `need` is a local.
    let hr = unsafe { t::XAsyncGetResultSize(block, &mut need) };
    if hr < 0 {
        return hr;
    }
    if need > size as usize {
        return E_GS_PROVIDED_BUFFER_TOO_SMALL;
    }
    let mut used = 0usize;
    let id = std::ptr::from_ref(&ID_READ).cast::<c_void>();
    // SAFETY: `blobs` is writable for `size >= need` bytes per the guest's contract; the engine checks the identity.
    let hr = unsafe { t::XAsyncGetResult(block, id, size as usize, blobs.cast(), &mut used) };
    if hr < 0 {
        return hr;
    }
    let n = if need == 0 || used == 0 {
        0
    } else {
        // The packed buffer starts with the `XGameSaveBlob` array and the first name follows it directly, so the
        // first name pointer gives the element count.
        // SAFETY: a non-empty result wrote at least one blob at `blobs`.
        let first = unsafe { blobs.read_unaligned() }.info.name as usize;
        (first.saturating_sub(blobs as usize) / size_of::<XGameSaveBlob>()) as u32
    };
    // SAFETY: `count` is non-NULL.
    unsafe { count.write_unaligned(n) };
    S_OK
}

unsafe extern "system" fn XGameSaveDeleteContainer(provider: usize, name: *const c_char) -> Hresult {
    // SAFETY: guest string, NULL-checked inside.
    match unsafe { container_dir(provider, name) } {
        Ok(dir) => store::delete(&dir).map_or_else(|e| hr_io(&e), |()| S_OK),
        Err(hr) => hr,
    }
}

pub(crate) fn exports() -> [(&'static str, usize); 13] {
    [
        ("XGameSaveInitializeProviderAsync", addr!(XGameSaveInitializeProviderAsync)),
        ("XGameSaveInitializeProviderResult", addr!(XGameSaveInitializeProviderResult)),
        ("XGameSaveCloseProvider", addr!(XGameSaveCloseProvider)),
        ("XGameSaveCreateContainer", addr!(XGameSaveCreateContainer)),
        ("XGameSaveCloseContainer", addr!(XGameSaveCloseContainer)),
        ("XGameSaveCreateUpdate", addr!(XGameSaveCreateUpdate)),
        ("XGameSaveCloseUpdate", addr!(XGameSaveCloseUpdate)),
        ("XGameSaveSubmitBlobWrite", addr!(XGameSaveSubmitBlobWrite)),
        ("XGameSaveSubmitBlobDelete", addr!(XGameSaveSubmitBlobDelete)),
        ("XGameSaveSubmitUpdate", addr!(XGameSaveSubmitUpdate)),
        ("XGameSaveReadBlobDataAsync", addr!(XGameSaveReadBlobDataAsync)),
        ("XGameSaveReadBlobDataResult", addr!(XGameSaveReadBlobDataResult)),
        ("XGameSaveDeleteContainer", addr!(XGameSaveDeleteContainer)),
    ]
}
