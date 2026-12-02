//! Surface probe on a hidden Win32 window (documented Win32 and `VK_KHR_win32_surface` API [A]). The window is a system
//! `STATIC` control that is never shown, so no window class is registered and nothing is painted or pumped.

use crate::Res;
use crate::vk::Vk;
use ash::vk;
use biscuit_gpu::SurfaceCaps;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Foundation::{GetLastError, HWND};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WS_POPUP};

/// A hidden window, destroyed on drop.
struct Hidden(HWND);

impl Hidden {
    fn new() -> Res<Self> {
        let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
        // SAFETY: `class` is NUL-terminated and outlives the call; a null parent, menu and parameter are valid for a popup.
        let hwnd = unsafe { CreateWindowExW(0, class.as_ptr(), class.as_ptr(), WS_POPUP, 0, 0, 64, 64, null_mut(), null_mut(), GetModuleHandleW(null()), null()) };
        if hwnd.is_null() {
            // SAFETY: no preconditions.
            return Err(format!("CreateWindowExW failed (Win32 error {})", unsafe { GetLastError() }).into());
        }
        Ok(Self(hwnd))
    }
}

impl Drop for Hidden {
    fn drop(&mut self) {
        // SAFETY: the window was created by this thread and is destroyed once.
        unsafe { DestroyWindow(self.0) };
    }
}

/// Prints the surface formats, present modes and capabilities of `pd` for a hidden window, and whether `family` can present.
pub fn run(vk: &Vk, pd: vk::PhysicalDevice, family: u32) -> Res<()> {
    if !vk.wsi {
        return Err("the loader lacks VK_KHR_surface / VK_KHR_win32_surface".into());
    }
    let window = Hidden::new()?;
    let loader = ash::khr::win32_surface::Instance::new(&vk.entry, &vk.instance);
    // SAFETY: a null module name means the process image.
    let hinstance = unsafe { GetModuleHandleW(null()) };
    let info = vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance as isize).hwnd(window.0 as isize);
    // SAFETY: `info` names a live window and module of this process; the surface is destroyed below.
    let surface = unsafe { loader.create_win32_surface(&info, None)? };
    let surf = ash::khr::surface::Instance::new(&vk.entry, &vk.instance);
    // SAFETY: `pd` and `surface` come from this instance and `surface` is live.
    let caps = unsafe { SurfaceCaps::query(&surf, pd, surface, family) };
    // SAFETY: nothing else uses the surface.
    unsafe { surf.destroy_surface(surface, None) };
    let caps = caps?;
    let c = &caps.caps;
    println!("  main family {family} can present: {}", caps.family_presents);
    println!("  surface formats ({}):", caps.formats.len());
    for f in &caps.formats {
        println!("    {:?} / {:?}", f.format, f.color_space);
    }
    println!("  present modes: {:?}", caps.present_modes);
    println!("  imageCount min={} max={} (0 = unbounded); image_count(3) = {}", c.min_image_count, c.max_image_count, caps.image_count(3));
    println!("  extent current={}x{} min={}x{} max={}x{} maxImageArrayLayers={}", c.current_extent.width, c.current_extent.height,
        c.min_image_extent.width, c.min_image_extent.height, c.max_image_extent.width, c.max_image_extent.height, c.max_image_array_layers);
    println!("  supportedTransforms={:?} currentTransform={:?}", c.supported_transforms, c.current_transform);
    println!("  supportedCompositeAlpha={:?}", c.supported_composite_alpha);
    println!("  supportedUsageFlags={:?}", c.supported_usage_flags);
    Ok(())
}
