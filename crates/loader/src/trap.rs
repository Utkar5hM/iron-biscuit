//! Fail-loud trampolines (spec 17 §4.4) [A x64 calling convention].
//!
//! One page run per image, filled while `PAGE_READWRITE`, then sealed `PAGE_EXECUTE_READ` and flushed before any
//! slot address reaches an IAT. Offset 0 holds the common stub; slot `i` is the 16 bytes at `COMMON + 16 * i`:
//!
//! ```text
//! slot:   41 BB <id:u32>        mov r11d, id
//!         E9 <rel32>            jmp common
//!         CC x5                 int3 padding
//! common: 48 89 4C 24 08        mov [rsp+8], rcx      ; the caller's home slots (the caller always reserves them)
//!         48 89 54 24 10        mov [rsp+16], rdx
//!         4C 89 44 24 18        mov [rsp+24], r8
//!         4C 89 4C 24 20        mov [rsp+32], r9
//!         4C 8B 04 24           mov r8, [rsp]         ; ret: the caller's return address
//!         48 8D 54 24 08        lea rdx, [rsp+8]      ; homes
//!         44 89 D9              mov ecx, r11d         ; slot
//!         48 83 E4 F0           and rsp, -16          ; 16-byte aligned before the call
//!         48 83 EC 20           sub rsp, 32           ; shadow space
//!         48 B8 <handler:u64>   mov rax, handler
//!         FF D0                 call rax              ; never returns
//!         CC                    int3
//! ```

use crate::image::Region;
use crate::process::installed;
use crate::registry::ExportKey;
use crate::{LoadError, TRAP_EXIT, TrapRecord};
use std::ffi::c_void;
use windows_sys::Win32::Foundation::GetLastError;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_PROTECTION_FLAGS, VirtualProtect};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId, TerminateProcess};

/// Bytes reserved for the common stub at the start of the page run.
pub(crate) const COMMON: usize = 64;
/// Bytes per slot.
pub(crate) const SLOT: usize = 16;

fn common_stub() -> Vec<u8> {
    let mut c = vec![
        0x48, 0x89, 0x4C, 0x24, 0x08, 0x48, 0x89, 0x54, 0x24, 0x10, 0x4C, 0x89, 0x44, 0x24, 0x18, 0x4C, 0x89, 0x4C, 0x24, 0x20,
        0x4C, 0x8B, 0x04, 0x24, 0x48, 0x8D, 0x54, 0x24, 0x08, 0x44, 0x89, 0xD9, 0x48, 0x83, 0xE4, 0xF0, 0x48, 0x83, 0xEC, 0x20,
        0x48, 0xB8,
    ];
    let handler: unsafe extern "system" fn(u32, *const [u64; 4], u64) -> ! = handler;
    c.extend_from_slice(&(handler as *const () as usize as u64).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xD0, 0xCC]);
    c.resize(COMMON, 0xCC);
    c
}

/// Emits `count` slots with ids `first..first + count`, seals the page run and flushes it. `None` when `count == 0`.
pub(crate) fn emit(first: u32, count: usize) -> Result<Option<Region>, LoadError> {
    if count == 0 {
        return Ok(None);
    }
    let bytes = COMMON + SLOT * count;
    let region = Region::alloc(0, bytes).map_err(LoadError::Thunks)?;
    let mut code = common_stub();
    for i in 0..count {
        let id = first + i as u32;
        let next = COMMON + SLOT * i + 11;
        let rel = -(next as i64) as i32; // jmp to offset 0 of the same run: well inside rel32
        code.extend_from_slice(&[0x41, 0xBB]);
        code.extend_from_slice(&id.to_le_bytes());
        code.push(0xE9);
        code.extend_from_slice(&rel.to_le_bytes());
        code.extend_from_slice(&[0xCC; 5]);
    }
    // SAFETY: `region` is a fresh read-write allocation of at least `bytes == code.len()` bytes, owned here.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), region.ptr() as *mut u8, code.len()) };
    let mut old: PAGE_PROTECTION_FLAGS = 0;
    // SAFETY: our own allocation; after this call it is never writable again.
    if unsafe { VirtualProtect(region.ptr() as *const c_void, region.len(), PAGE_EXECUTE_READ, &mut old) } == 0 {
        // SAFETY: plain thread-local error query.
        return Err(LoadError::Thunks(unsafe { GetLastError() }));
    }
    // SAFETY: flushes our own code range in the current process.
    unsafe { FlushInstructionCache(GetCurrentProcess(), region.ptr() as *const c_void, region.len()) };
    Ok(Some(region))
}

/// The address of slot `i` of a run starting at `base`.
pub(crate) fn slot_address(base: usize, i: usize) -> usize {
    base + COMMON + SLOT * i
}

/// The one line written for each trap.
pub(crate) fn trap_line(r: &TrapRecord) -> String {
    let [rcx, rdx, r8, r9] = r.args;
    format!(
        "biscuit-trap n={} {}!{} rcx={rcx:016x} rdx={rdx:016x} r8={r8:016x} r9={r9:016x} ret={:016x} tid={}",
        r.seq, r.dll, r.key, r.ret, r.tid
    )
}

/// Reached from the common stub with the slot id, the caller's spilled `RCX, RDX, R8, R9` and its return address.
/// Records, logs, calls `on_trap`, then ends the process with [`TRAP_EXIT`]. It never returns to the guest.
unsafe extern "system" fn handler(slot: u32, homes: *const [u64; 4], ret: u64) -> ! {
    // SAFETY: the common stub passes the address of the four home slots it just wrote on the caller's stack.
    let args = unsafe { homes.read_unaligned() };
    // SAFETY: plain thread id query.
    let tid = unsafe { GetCurrentThreadId() };
    if let Some(p) = installed() {
        let (dll, key) = p.slot(slot).unwrap_or_else(|| ("<unknown>".into(), ExportKey::Ordinal(0)));
        let rec = TrapRecord { seq: p.next_trap(), dll, key, args, ret, tid };
        p.log_line(&trap_line(&rec));
        p.set_last_trap(rec.clone());
        if let Some(f) = p.on_trap() {
            f(&rec);
        }
    } else {
        eprintln!("biscuit-trap slot={slot} ret={ret:016x} tid={tid} (loader not installed)");
    }
    // SAFETY: ends this process; `GetCurrentProcess` is a pseudo-handle that needs no close.
    unsafe { TerminateProcess(GetCurrentProcess(), TRAP_EXIT) };
    std::process::abort()
}
