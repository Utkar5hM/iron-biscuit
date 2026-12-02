//! A real, visible Win32 top-level window for the swapchain (documented Win32 API [A]; the library creates none, spec 15
//! §5). Resize and minimize / restore are driven synchronously from the owning thread (`SetWindowPos`, `ShowWindow`);
//! `pump` dispatches the resulting messages. Nothing here sleeps or waits on a timer.

use crate::Res;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Foundation::{GetLastError, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetClientRect, MSG, PM_REMOVE, PeekMessageW,
    PostQuitMessage, RegisterClassW, SW_MINIMIZE, SW_RESTORE, SW_SHOWNORMAL, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOZORDER, SetWindowPos,
    ShowWindow, TranslateMessage, UnregisterClassW, WM_DESTROY, WM_QUIT, WNDCLASSW, WS_OVERLAPPEDWINDOW,
};

/// Window class name (NUL-terminated UTF-16).
fn class_name() -> Vec<u16> {
    "iron_biscuit_slice5_load\0".encode_utf16().collect()
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if msg == WM_DESTROY {
        // SAFETY: called on the window's own thread from its message dispatch.
        unsafe { PostQuitMessage(0) };
        return 0;
    }
    // SAFETY: forwards the arguments the system passed to this procedure.
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

/// The harness window; destroyed on drop. Create it before the Vulkan device and drop it after the device and every
/// swapchain made from it.
pub struct AppWindow {
    hwnd: HWND,
    hinstance: isize,
    class: Vec<u16>,
}

impl AppWindow {
    /// Registers the class and shows a `width x height` (outer size) window.
    pub fn new(width: i32, height: i32) -> Res<Self> {
        let class = class_name();
        // SAFETY: a null module name means the process image.
        let hinstance = unsafe { GetModuleHandleW(null()) };
        // SAFETY: an all-zero WNDCLASSW is valid (null handles, no styles); the used fields are set below.
        let mut wc: WNDCLASSW = unsafe { std::mem::zeroed() };
        wc.lpfnWndProc = Some(wnd_proc);
        wc.hInstance = hinstance;
        wc.lpszClassName = class.as_ptr();
        // SAFETY: `wc` is fully initialised and `class` outlives the registration (kept in `Self`).
        if unsafe { RegisterClassW(&wc) } == 0 {
            // SAFETY: no preconditions.
            return Err(format!("RegisterClassW failed (Win32 error {})", unsafe { GetLastError() }).into());
        }
        let title: Vec<u16> = "iron-biscuit slice5-load\0".encode_utf16().collect();
        // SAFETY: both strings are NUL-terminated and outlive the call; null parent, menu and parameter are valid.
        let hwnd = unsafe {
            CreateWindowExW(0, class.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW, 100, 100, width, height, null_mut(), null_mut(), hinstance, null())
        };
        if hwnd.is_null() {
            // SAFETY: no preconditions.
            let code = unsafe { GetLastError() };
            // SAFETY: the class was registered above by this module instance.
            unsafe { UnregisterClassW(class.as_ptr(), hinstance) };
            return Err(format!("CreateWindowExW failed (Win32 error {code})").into());
        }
        // SAFETY: `hwnd` is the live window created above.
        unsafe { ShowWindow(hwnd, SW_SHOWNORMAL) };
        Ok(Self { hwnd, hinstance: hinstance as isize, class })
    }

    /// `HINSTANCE` as an integer, for `Window::Win32`.
    pub fn hinstance(&self) -> isize {
        self.hinstance
    }

    /// `HWND` as an integer, for `Window::Win32`.
    pub fn hwnd(&self) -> isize {
        self.hwnd as isize
    }

    /// Dispatches every pending message. `false` once the window was closed (`WM_QUIT`).
    pub fn pump(&self) -> bool {
        // SAFETY: an all-zero MSG is valid; `PeekMessageW` fills it before it is read.
        let mut msg: MSG = unsafe { std::mem::zeroed() };
        // SAFETY: `msg` is a valid out parameter; a null `hwnd` takes this thread's messages.
        while unsafe { PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) } != 0 {
            if msg.message == WM_QUIT {
                return false;
            }
            // SAFETY: `msg` was filled by `PeekMessageW`.
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        true
    }

    /// Sets the outer size (position and z-order kept). Synchronous: the size messages are handled before it returns.
    pub fn set_size(&self, width: i32, height: i32) {
        // SAFETY: live window of this thread.
        unsafe { SetWindowPos(self.hwnd, null_mut(), 0, 0, width, height, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE) };
    }

    /// `ShowWindow(SW_MINIMIZE)`.
    pub fn minimize(&self) {
        // SAFETY: live window of this thread.
        unsafe { ShowWindow(self.hwnd, SW_MINIMIZE) };
    }

    /// `ShowWindow(SW_RESTORE)`.
    pub fn restore(&self) {
        // SAFETY: live window of this thread.
        unsafe { ShowWindow(self.hwnd, SW_RESTORE) };
    }

    /// Client area `(width, height)` in pixels (`0 x 0`-ish while minimized).
    pub fn client(&self) -> (u32, u32) {
        let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
        // SAFETY: live window; `r` is a valid out parameter.
        unsafe { GetClientRect(self.hwnd, &mut r) };
        (u32::try_from(r.right - r.left).unwrap_or(0), u32::try_from(r.bottom - r.top).unwrap_or(0))
    }
}

impl Drop for AppWindow {
    fn drop(&mut self) {
        // SAFETY: the window belongs to this thread and is destroyed once; the class goes after it.
        unsafe {
            DestroyWindow(self.hwnd);
            UnregisterClassW(self.class.as_ptr(), self.hinstance as _);
        }
    }
}
