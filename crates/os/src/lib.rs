//! Guest OS layer (Slice 6, spec 17 §5): what a guest image binds to below the game runtime.
//!
//! - [`xmem`]: the aliasing engine. One guest window below the GPU ceiling, guest placeholders, 64 KiB and 4 MiB
//!   views of physical allocations, the `ALIASED` plane, queued binds, and the explicit visibility boundary
//!   ([`Xmem::publish`], [`Xmem::boundary`]). It never calls Vulkan.
//! - [`kernelx`]: the `kernelx.dll` shim module. Documented Win32 names only: the placeholder memory calls drive
//!   `xmem`, thread creation wraps the loader's TLS callbacks, everything else forwards 1:1 to System32.
//! - [`task`]: the task queue and async engine behind the `XTaskQueue*` and `XAsync*` exports.
//!
//! `biscuit-svc` names loader types only through this crate (the re-exports below).
//! Must not know about draws, pipelines, shaders or Vulkan objects. Design: spec 17.

#![cfg(windows)]

pub mod kernelx;
pub mod mount;
pub mod task;
pub mod xmem;

pub use biscuit_loader as loader;
pub use biscuit_loader::{
    BasePolicy, Coverage, ExportKey, Image, LoadError, LoadOptions, LoadStats, Process, ProcessOptions, Registry, RegistryError,
    SHIM_ONLY, TRAP_EXIT, TrapRecord,
};
pub use kernelx::register_kernelx;
pub use xmem::{Boundary, MapReq, Phys, Upload, Xmem, XmemConfig, XmemError, XmemStats, active_xmem, clear_xmem, install_xmem};
