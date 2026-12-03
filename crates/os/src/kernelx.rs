//! `kernelx.dll`: the guest's kernel import module (spec 17 §5.2). Documented Win32 names only (R3).
//!
//! - **K1** memory shims (`mem`): the placeholder calls drive the installed [`crate::xmem::Xmem`]; requests that
//!   touch its window or one of its pseudo-handles in any other way fail with `ERROR_NOT_SUPPORTED`, counted and
//!   logged ([`unsupported`]); everything else reaches the host unchanged and is never GPU-visible.
//! - **K2** `CreateThread` and `ExitThread` wrap the loader's thread attach and detach (T2); `ExitProcess` flushes
//!   diagnostics and forwards; the rest of the list is forwarded 1:1 to System32 through `Registry::forward`.
//!
//! The exact surface is [`register_kernelx`]. A name that is not registered here binds to the loader's fail-loud
//! trampoline.

mod file;
mod mem;

use biscuit_loader::{ExportKey, Registry, RegistryError};
use std::cell::Cell;
use std::ffi::c_void;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use windows_sys::Win32::Foundation::{GetLastError, HANDLE, SetLastError};
use windows_sys::Win32::System::Threading as host;

/// The shim module's import name.
pub const KERNELX: &str = "kernelx.dll";
const KERNEL32: &str = "kernel32.dll";
const KERNELBASE: &str = "kernelbase.dll";
const NTDLL: &str = "ntdll.dll";

/// K2: names forwarded 1:1 to the System32 DLL that implements them.
const FORWARDS: &[(&str, &[&str])] = &[
    (
        KERNEL32,
        &[
            // Threads, priority, affinity and CPU sets.
            "GetCurrentThread", "GetCurrentThreadId", "GetCurrentProcess", "GetCurrentProcessId", "GetThreadId",
            "GetExitCodeThread", "ResumeThread", "SuspendThread", "SwitchToThread", "Sleep", "SleepEx",
            "SetThreadDescription", "GetCurrentProcessorNumber", "SetThreadPriority", "GetThreadPriority",
            "SetThreadPriorityBoost", "GetThreadPriorityBoost", "SetThreadAffinityMask", "SetThreadIdealProcessor",
            "GetProcessAffinityMask", "SetThreadGroupAffinity", "GetThreadGroupAffinity", "SetThreadSelectedCpuSets",
            "GetThreadSelectedCpuSets", "GetSystemCpuSetInformation",
            // Events and waits.
            "CreateEventW", "CreateEventExW", "SetEvent", "ResetEvent", "WaitForSingleObject", "WaitForSingleObjectEx",
            "WaitForMultipleObjects", "WaitForMultipleObjectsEx",
            // Critical sections, SRW locks and condition variables.
            "InitializeCriticalSection", "InitializeCriticalSectionEx", "InitializeCriticalSectionAndSpinCount",
            "EnterCriticalSection", "TryEnterCriticalSection", "LeaveCriticalSection", "DeleteCriticalSection",
            "InitializeSRWLock", "AcquireSRWLockExclusive", "AcquireSRWLockShared", "ReleaseSRWLockExclusive",
            "ReleaseSRWLockShared", "TryAcquireSRWLockExclusive", "TryAcquireSRWLockShared",
            "InitializeConditionVariable", "SleepConditionVariableCS", "SleepConditionVariableSRW", "WakeConditionVariable",
            "WakeAllConditionVariable",
            // TLS and FLS slots.
            "TlsAlloc", "TlsFree", "TlsGetValue", "TlsSetValue", "FlsAlloc", "FlsFree", "FlsGetValue", "FlsSetValue",
            // Clocks.
            "QueryPerformanceCounter", "QueryPerformanceFrequency", "GetTickCount", "GetTickCount64",
            "GetSystemTimeAsFileTime", "GetSystemTimePreciseAsFileTime", "QueryUnbiasedInterruptTime",
            // Last error, debug output, exceptions.
            "GetLastError", "SetLastError", "OutputDebugStringA", "OutputDebugStringW", "IsDebuggerPresent", "RaiseException",
            // Private memory: never inside the window, never GPU-visible.
            "GetProcessHeap", "HeapAlloc", "HeapReAlloc", "HeapFree", "HeapSize",
        ],
    ),
    (KERNELBASE, &["WaitOnAddress", "WakeByAddressSingle", "WakeByAddressAll"]),
    (
        NTDLL,
        &[
            "RtlCaptureContext", "RtlLookupFunctionEntry", "RtlVirtualUnwind", "RtlUnwind", "RtlUnwindEx", "RtlRestoreContext",
            "RtlPcToFileHeader",
        ],
    ),
];

/// Declares `kernelx.dll` as a shim module, the three System32 DLLs it forwards to as forward targets (a guest
/// import of them traps; only the K2 forwards reach them), and registers the K1 and K2 shims and every K2 forward.
/// Also registers the mounted file shims (spec 21 X9). This call is the exact `kernelx` surface.
pub fn register_kernelx(reg: &mut Registry) -> Result<(), RegistryError> {
    reg.shim(KERNELX)?;
    for dll in [KERNEL32, KERNELBASE, NTDLL] {
        reg.forward_target(dll)?;
    }
    let shims: [(&str, usize); 14] = [
        ("VirtualAlloc2", mem::VirtualAlloc2 as *const () as usize),
        ("VirtualAlloc", mem::VirtualAlloc as *const () as usize),
        ("VirtualFree", mem::VirtualFree as *const () as usize),
        ("CreateFileMappingW", mem::CreateFileMappingW as *const () as usize),
        ("CloseHandle", mem::CloseHandle as *const () as usize),
        ("CreateFileW", file::CreateFileW as *const () as usize),
        ("ReadFile", file::ReadFile as *const () as usize),
        ("WriteFile", file::WriteFile as *const () as usize),
        ("GetFileSizeEx", file::GetFileSizeEx as *const () as usize),
        ("MapViewOfFile3", mem::MapViewOfFile3 as *const () as usize),
        ("UnmapViewOfFile2", mem::UnmapViewOfFile2 as *const () as usize),
        ("CreateThread", CreateThread as *const () as usize),
        ("ExitThread", ExitThread as *const () as usize),
        ("ExitProcess", ExitProcess as *const () as usize),
    ];
    for (name, f) in shims {
        reg.export(KERNELX, ExportKey::Name(name.into()), f)?;
    }
    for &(dll, names) in FORWARDS {
        for &name in names {
            reg.forward(KERNELX, name, dll, name)?;
        }
    }
    Ok(())
}

static UNSUPPORTED: AtomicU64 = AtomicU64::new(0);

/// Number of requests refused with `ERROR_NOT_SUPPORTED` since process start (each also logged to stderr).
pub fn unsupported() -> u64 {
    UNSUPPORTED.load(Relaxed)
}

/// Counts and logs one refused request and sets `ERROR_NOT_SUPPORTED` for the caller.
fn refuse(api: &str, addr: u64, size: u64, flags: u32) {
    let n = UNSUPPORTED.fetch_add(1, Relaxed) + 1;
    eprintln!("biscuit-kernelx unsupported n={n} {api} addr={addr:016x} size={size:016x} flags={flags:08x}");
    // SAFETY: sets the calling thread's last-error value; no other effect.
    unsafe { SetLastError(windows_sys::Win32::Foundation::ERROR_NOT_SUPPORTED) };
}

thread_local! {
    /// This thread ran the loader's thread attach in [`guest_thread`] and owes the detach.
    static ATTACHED: Cell<bool> = const { Cell::new(false) };
}

fn thread_detach() {
    if ATTACHED.replace(false)
        && let Some(process) = biscuit_loader::installed()
    {
        process.thread_detach();
    }
}

struct Start {
    entry: unsafe extern "system" fn(*mut c_void) -> u32,
    param: *mut c_void,
}

/// The host entry of every guest thread: thread attach (TLS callbacks), the guest's routine, thread detach.
unsafe extern "system" fn guest_thread(ctx: *mut c_void) -> u32 {
    // SAFETY: `ctx` is the `Box<Start>` leaked by `CreateThread` below for exactly this thread.
    let Start { entry, param } = *unsafe { Box::from_raw(ctx.cast::<Start>()) };
    if let Some(process) = biscuit_loader::installed() {
        process.thread_attach();
        ATTACHED.set(true);
    }
    // SAFETY: the guest's thread routine with the parameter the guest gave for it.
    let code = unsafe { entry(param) };
    thread_detach();
    code
}

/// `CreateThread`: the new thread runs the loader's thread attach before the guest's routine and the detach after it.
///
/// # Safety
/// The Win32 contract of `CreateThread`: valid attribute and id pointers (or null), a callable start routine.
#[allow(non_snake_case)]
unsafe extern "system" fn CreateThread(
    attributes: *const c_void,
    stack_size: usize,
    start: Option<unsafe extern "system" fn(*mut c_void) -> u32>,
    param: *mut c_void,
    flags: u32,
    thread_id: *mut u32,
) -> HANDLE {
    let Some(entry) = start else {
        // SAFETY: forwards the guest's own arguments; the host refuses the null routine.
        return unsafe { host::CreateThread(attributes.cast(), stack_size, None, param, flags, thread_id) };
    };
    let ctx = Box::into_raw(Box::new(Start { entry, param }));
    // SAFETY: the guest's arguments, with our routine and its context in place of the guest's.
    let handle = unsafe { host::CreateThread(attributes.cast(), stack_size, Some(guest_thread), ctx.cast(), flags, thread_id) };
    if handle.is_null() {
        // SAFETY: reads the calling thread's last-error value.
        let err = unsafe { GetLastError() };
        // SAFETY: no thread was created, so the context is still ours alone.
        drop(unsafe { Box::from_raw(ctx) });
        // SAFETY: restores the error the guest must see.
        unsafe { SetLastError(err) };
    }
    handle
}

/// `ExitThread`: the loader's thread detach (when this thread was attached by [`CreateThread`]), then the host call.
///
/// # Safety
/// The Win32 contract of `ExitThread`: the thread ends without unwinding its frames.
#[allow(non_snake_case)]
unsafe extern "system" fn ExitThread(code: u32) -> ! {
    thread_detach();
    // SAFETY: the guest asked for it; nothing of ours is live on this stack.
    unsafe { host::ExitThread(code) }
}

/// `ExitProcess`: flushes our diagnostics, then the host call (one guest boot per host process).
///
/// # Safety
/// The Win32 contract of `ExitProcess`.
#[allow(non_snake_case)]
unsafe extern "system" fn ExitProcess(code: u32) -> ! {
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
    // SAFETY: the guest asked for it.
    unsafe { host::ExitProcess(code) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use biscuit_loader::Coverage;

    /// The System32 DLLs behind the K2 forwards are forward targets: a guest import of them is a trap, never a
    /// wholesale System32 export, while the `kernelx` forwards still reach them.
    #[test]
    fn system32_modules_are_forward_targets_only() {
        let mut reg = Registry::new();
        assert_eq!(register_kernelx(&mut reg), Ok(()));
        let cov = |dll: &str, name: &str| reg.coverage(dll, &ExportKey::Name(name.into()));
        assert_eq!(cov(KERNEL32, "MapViewOfFile3"), Coverage::Trap);
        assert_eq!(cov(KERNEL32, "CreateThread"), Coverage::Trap);
        assert_eq!(cov(NTDLL, "LdrLoadDll"), Coverage::Trap);
        assert_eq!(cov(KERNELX, "QueryPerformanceCounter"), Coverage::Forward);
    }
}
