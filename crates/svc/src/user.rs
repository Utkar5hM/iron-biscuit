//! Offline `XUser` [A public GDK reference]: one local, signed-in user from the active `SvcConfig`, behind
//! reference-counted opaque handles. Online calls (tokens, privileges, profile, sign-out events) are not registered
//! and bind to the trampoline.

#![allow(non_snake_case)]

use crate::job::{self, Payload};
use crate::{E_INVALIDARG, E_NOT_SUFFICIENT_BUFFER, Hresult, S_OK, Table, addr, config, lock};
use biscuit_os::task::XAsyncBlock;
use std::ffi::c_char;
use std::sync::Mutex;

/// `XUserAddOptions` bits: `AddDefaultUserSilently 1`, `AllowGuests 2`, `AddDefaultUserAllowingUI 4` (`None 0`).
const ADD_OPTIONS: u32 = 1 | 2 | 4;
/// `XUserGetGamertag` buffer maxima, terminator included, by `XUserGamertagComponent`:
/// `Classic 0`, `Modern 1`, `ModernSuffix 2`, `UniqueModern 3`.
const GAMERTAG_MAX: [usize; 4] = [16, 97, 15, 101];
/// `XUserState::SignedIn`.
const SIGNED_IN: u32 = 0;

struct User {
    id: u64,
    local_id: u64,
    gamertag: String,
}

static USERS: Mutex<Table<User>> = Mutex::new(Table::new(0x5553_0000_0000));
static ID_ADD: u8 = 0;

pub(crate) fn live() -> usize {
    lock(&USERS).len()
}

fn open_user() -> usize {
    let c = config();
    lock(&USERS).insert(User { id: c.user_id, local_id: c.local_user_id, gamertag: c.gamertag.clone() })
}

fn close_user(h: usize) {
    lock(&USERS).close(h);
}

/// Reads one field of a live user and writes it to `out`.
///
/// # Safety
/// `out` is NULL or writable for one `T`.
unsafe fn read<T>(h: usize, out: *mut T, f: impl FnOnce(&User) -> T) -> Hresult {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let Some(v) = lock(&USERS).get(h).map(f) else { return E_INVALIDARG };
    // SAFETY: `out` is non-NULL and writable per the caller's contract.
    unsafe { out.write_unaligned(v) };
    S_OK
}

unsafe extern "system" fn XUserAddAsync(options: u32, block: *mut XAsyncBlock) -> Hresult {
    if options & !ADD_OPTIONS != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `block` is the guest's async block, forwarded.
    unsafe { job::begin(block, &ID_ADD, Box::new(|| Ok(Payload::handle(open_user(), close_user)))) }
}

unsafe extern "system" fn XUserAddResult(block: *mut XAsyncBlock, user: *mut usize) -> Hresult {
    // SAFETY: guest arguments forwarded; checked inside.
    unsafe { job::handle_result(block, &ID_ADD, user) }
}

unsafe extern "system" fn XUserGetId(h: usize, out: *mut u64) -> Hresult {
    // SAFETY: `out` is the guest's out pointer, checked for NULL inside.
    unsafe { read(h, out, |u| u.id) }
}

unsafe extern "system" fn XUserGetLocalId(h: usize, out: *mut u64) -> Hresult {
    // SAFETY: `XUserLocalId` is `{ u64 value }`; `out` is checked for NULL inside.
    unsafe { read(h, out, |u| u.local_id) }
}

unsafe extern "system" fn XUserGetGamertag(
    h: usize,
    component: u32,
    size: usize,
    buf: *mut c_char,
    used: *mut usize,
) -> Hresult {
    let Some(&max) = GAMERTAG_MAX.get(component as usize) else { return E_INVALIDARG };
    if buf.is_null() {
        return E_INVALIDARG;
    }
    let Some(tag) = lock(&USERS).get(h).map(|u| u.gamertag.clone()) else { return E_INVALIDARG };
    // Offline there is no numeric suffix; every other component is the configured tag.
    let tag = if component == 2 { "" } else { tag.as_str() };
    let mut n = tag.len().min(max - 1);
    while !tag.is_char_boundary(n) {
        n -= 1;
    }
    if size < n + 1 {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    // SAFETY: `buf` is writable for `size >= n + 1` bytes per the guest's contract.
    unsafe {
        std::ptr::copy_nonoverlapping(tag.as_ptr(), buf.cast::<u8>(), n);
        buf.add(n).write(0);
        if !used.is_null() {
            used.write_unaligned(n + 1);
        }
    }
    S_OK
}

unsafe extern "system" fn XUserGetState(h: usize, out: *mut u32) -> Hresult {
    // SAFETY: `out` is the guest's out pointer, checked for NULL inside.
    unsafe { read(h, out, |_| SIGNED_IN) }
}

unsafe extern "system" fn XUserDuplicateHandle(h: usize, out: *mut usize) -> Hresult {
    if out.is_null() || !lock(&USERS).dup(h) {
        return E_INVALIDARG;
    }
    // SAFETY: `out` is non-NULL and writable for one handle.
    unsafe { out.write_unaligned(h) };
    S_OK
}

extern "system" fn XUserCloseHandle(h: usize) {
    close_user(h);
}

unsafe extern "system" fn XUserGetMaxUsers(out: *mut u32) -> Hresult {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `out` is non-NULL and writable for one `u32`.
    unsafe { out.write_unaligned(1) };
    S_OK
}

/// A live user handle's id, for the save store; `None` for an unknown handle.
pub(crate) fn user_id(h: usize) -> Option<u64> {
    lock(&USERS).get(h).map(|u| u.id)
}

pub(crate) fn exports() -> [(&'static str, usize); 9] {
    [
        ("XUserAddAsync", addr!(XUserAddAsync)),
        ("XUserAddResult", addr!(XUserAddResult)),
        ("XUserGetId", addr!(XUserGetId)),
        ("XUserGetLocalId", addr!(XUserGetLocalId)),
        ("XUserGetGamertag", addr!(XUserGetGamertag)),
        ("XUserGetState", addr!(XUserGetState)),
        ("XUserDuplicateHandle", addr!(XUserDuplicateHandle)),
        ("XUserCloseHandle", addr!(XUserCloseHandle)),
        ("XUserGetMaxUsers", addr!(XUserGetMaxUsers)),
    ]
}
