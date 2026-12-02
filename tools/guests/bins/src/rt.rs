//! What a `no_std` PE needs when no C runtime is linked: a panic handler and the four memory routines the compiler
//! may call. Shared by both guests (`#[path]`).

use core::arch::asm;
use core::ffi::c_void;

/// A panic is a failed fixture: end the process through the fast-fail interrupt (`FAST_FAIL_FATAL_APP_EXIT`).
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: the Windows fast-fail interrupt: ends the process immediately, touches no memory.
    unsafe { asm!("int 0x29", in("ecx") 7u32, options(noreturn, nostack)) }
}

/// # Safety
/// The C contract of `memcpy`: both ranges are valid for `n` bytes and do not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    // SAFETY: `rep movsb` copies `n` bytes forward (the direction flag is clear on entry per the x64 ABI).
    unsafe { asm!("rep movsb", inout("rcx") n => _, inout("rdi") dst => _, inout("rsi") src => _, options(nostack, preserves_flags)) };
    dst
}

/// # Safety
/// The C contract of `memmove`: both ranges are valid for `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    if (dst as usize).wrapping_sub(src as usize) >= n {
        // SAFETY: the ranges do not overlap in a way that a forward copy breaks.
        return unsafe { memcpy(dst, src, n) };
    }
    // SAFETY: the destination starts inside the source: copy backward from the last byte, then clear the direction flag.
    unsafe {
        asm!(
            "std", "rep movsb", "cld",
            inout("rcx") n => _, inout("rdi") dst.cast::<u8>().wrapping_add(n).wrapping_sub(1) => _, inout("rsi") src.cast::<u8>().wrapping_add(n).wrapping_sub(1) => _,
            options(nostack)
        );
    }
    dst
}

/// # Safety
/// The C contract of `memset`: `dst` is valid for `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memset(dst: *mut c_void, byte: i32, n: usize) -> *mut c_void {
    // SAFETY: `rep stosb` stores `n` copies of `al` forward.
    unsafe { asm!("rep stosb", inout("rcx") n => _, inout("rdi") dst => _, in("al") byte as u8, options(nostack, preserves_flags)) };
    dst
}

/// # Safety
/// The C contract of `memcmp`: both ranges are valid for `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
    for i in 0..n {
        // SAFETY: in range per the contract; volatile so the loop is never turned back into a call to `memcmp`.
        let (x, y) = unsafe { (a.cast::<u8>().add(i).read_volatile(), b.cast::<u8>().add(i).read_volatile()) };
        if x != y {
            return i32::from(x) - i32::from(y);
        }
    }
    0
}

/// # Safety
/// The C contract of `bcmp`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
    // SAFETY: the same contract as `memcmp`.
    unsafe { memcmp(a, b, n) }
}

/// The linker wants this marker when floating point is in the image (the precompiled `core` mentions it).
#[unsafe(no_mangle)]
pub static _fltused: i32 = 0;

/// The precompiled `core` names the C++ frame handler in its cleanup tables. This image panics with `abort` and
/// raises no C++ exception, so the handler is never called: if it ever is, it refuses to handle (`ContinueSearch`).
#[unsafe(no_mangle)]
pub extern "C" fn __CxxFrameHandler3() -> i32 {
    1
}
