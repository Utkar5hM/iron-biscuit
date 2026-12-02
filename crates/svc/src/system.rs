//! `XSystem` getters [A public GDK reference]. Values come from the active `SvcConfig`.
//!
//! Both struct getters return an aggregate that is neither 1, 2, 4 nor 8 bytes, so under the Win64 calling convention
//! [A] the caller passes the result address in `RCX` and receives it back in `RAX`; `extern "system"` with a
//! `#[repr(C)]` return type emits exactly that on `x86_64-pc-windows-msvc`. The three `XSystemGet*Id` calls are not
//! registered and bind to the trampoline.

#![allow(non_snake_case)]

use crate::abi::{XSystemAnalyticsInfo, XSystemRuntimeInfo, XVersion};
use crate::{addr, config};
use std::ffi::c_char;

extern "system" fn XSystemGetDeviceType() -> u32 {
    config().device_type
}

/// `s` as a NUL-terminated `char[64]`, cut to 63 bytes.
fn chars64(s: &str) -> [c_char; 64] {
    let mut out = [0 as c_char; 64];
    for (d, b) in out.iter_mut().zip(s.bytes().take(63)) {
        *d = b as c_char;
    }
    out
}

extern "system" fn XSystemGetAnalyticsInfo() -> XSystemAnalyticsInfo {
    let c = config();
    XSystemAnalyticsInfo {
        os_version: XVersion { value: c.os_version },
        hosting_os_version: XVersion { value: c.hosting_os_version },
        family: chars64(&c.family),
        form: chars64(&c.form),
    }
}

extern "system" fn XSystemGetRuntimeInfo() -> XSystemRuntimeInfo {
    let c = config();
    XSystemRuntimeInfo {
        runtime_version: XVersion { value: c.runtime_version },
        available_version: XVersion { value: c.available_version },
    }
}

pub(crate) fn exports() -> [(&'static str, usize); 3] {
    [
        ("XSystemGetDeviceType", addr!(XSystemGetDeviceType)),
        ("XSystemGetAnalyticsInfo", addr!(XSystemGetAnalyticsInfo)),
        ("XSystemGetRuntimeInfo", addr!(XSystemGetRuntimeInfo)),
    ]
}
