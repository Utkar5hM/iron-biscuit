//! Instance creation, device selection and shared helpers.

use crate::Res;
use ash::vk;

/// Loaded Vulkan entry points and one instance.
pub struct Vk {
    /// Kept alive for the instance's lifetime; also builds the surface loaders.
    pub entry: ash::Entry,
    /// The probe's instance.
    pub instance: ash::Instance,
    /// `VK_KHR_surface` and `VK_KHR_win32_surface` were enabled on the instance (Windows only; the WSI probe needs them).
    pub wsi: bool,
}

impl Vk {
    /// Loads the system Vulkan loader and creates an instance at the highest version it supports (1.3 minimum).
    pub fn new() -> Res<Self> {
        // SAFETY: loading the system Vulkan loader library; no other Vulkan state exists yet.
        let entry = unsafe { ash::Entry::load()? };
        // SAFETY: `entry` is a valid loaded entry; the query has no other preconditions.
        let loader = unsafe { entry.try_enumerate_instance_version()? }.unwrap_or(vk::API_VERSION_1_0);
        if loader < vk::API_VERSION_1_3 {
            return Err(format!("Vulkan loader is {}, need 1.3+", version(loader)).into());
        }
        let api = loader.min(vk::make_api_version(0, 1, 4, 0));
        let app = vk::ApplicationInfo::default().application_name(c"iron-biscuit-vkprobe").api_version(api);
        // SAFETY: `entry` is a valid loaded entry.
        let listed = unsafe { entry.enumerate_instance_extension_properties(None)? };
        let has = |name: &std::ffi::CStr| listed.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name));
        let wsi = cfg!(windows) && has(ash::khr::surface::NAME) && has(ash::khr::win32_surface::NAME);
        let names = [ash::khr::surface::NAME.as_ptr(), ash::khr::win32_surface::NAME.as_ptr()];
        let info = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(if wsi { &names } else { &[] });
        // SAFETY: `info` and `app` outlive the call; the instance is destroyed in `Drop`.
        let instance = unsafe { entry.create_instance(&info, None)? };
        Ok(Self { entry, instance, wsi })
    }

    /// Returns device `index`, or the first discrete GPU, or the first device.
    pub fn pick(&self, index: Option<usize>) -> Res<vk::PhysicalDevice> {
        // SAFETY: the instance is valid for the lifetime of `self`.
        let devices = unsafe { self.instance.enumerate_physical_devices()? };
        if let Some(i) = index {
            return devices.get(i).copied().ok_or_else(|| format!("no device {i}").into());
        }
        let discrete = devices.iter().copied().find(|&pd| {
            // SAFETY: `pd` came from this instance.
            let props = unsafe { self.instance.get_physical_device_properties(pd) };
            props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
        });
        discrete.or_else(|| devices.first().copied()).ok_or_else(|| "no Vulkan devices".into())
    }

    /// Names of the device extensions `pd` supports.
    pub fn extensions(&self, pd: vk::PhysicalDevice) -> Res<Vec<String>> {
        // SAFETY: `pd` came from this instance.
        let props = unsafe { self.instance.enumerate_device_extension_properties(pd)? };
        Ok(props.iter().filter_map(|p| p.extension_name_as_c_str().ok()).map(|n| n.to_string_lossy().into_owned()).collect())
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        // SAFETY: every child object is destroyed before `Vk` goes out of scope.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// `major.minor.patch` of a Vulkan API version.
pub fn version(v: u32) -> String {
    format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
}

/// Driver version, decoded with NVIDIA's packing when the vendor is NVIDIA.
pub fn driver_version(vendor: u32, v: u32) -> String {
    if vendor == 0x10de {
        format!("{}.{}.{}", v >> 22, (v >> 14) & 0xff, (v >> 6) & 0xff)
    } else {
        version(v)
    }
}

/// Where a CPU address sits relative to the guest's address-range rules (E4).
pub fn address_class(addr: u64) -> &'static str {
    if addr < 1 << 32 {
        "below 4 GiB"
    } else if addr < 1 << 40 {
        "below 2^40"
    } else {
        "ABOVE 2^40"
    }
}
