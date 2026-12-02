//! How CPU-written guest data reaches the GPU window: chosen once at device creation from capability queries
//! (`biscuit-gpu` decides; this module only states what each mode means).

/// The coherency mode of the GPU window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coherency {
    /// The window's pages are CPU-writable memory (the sparse window accepts a host-visible type: UMA devices, or
    /// E1 passing on a discrete GPU). CPU writes are seen by the GPU with no copy; there is no write ring.
    Direct,
    /// The window is device-local only (E1 fails, e.g. NVIDIA on Windows). CPU-written ranges reach it through a
    /// publish copy, staged through the write ring where the device has one.
    Staged,
}

/// What publishing a CPU-written guest range requires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Publish {
    /// Nothing: the GPU already sees the CPU's writes.
    Nothing,
    /// A copy into the window, recorded before the first GPU use in the same submission order.
    Copy,
}

impl Coherency {
    /// The publish rule for this mode. `Direct` is a no-op by construction.
    pub const fn publish(self) -> Publish {
        match self {
            Self::Direct => Publish::Nothing,
            Self::Staged => Publish::Copy,
        }
    }
}
