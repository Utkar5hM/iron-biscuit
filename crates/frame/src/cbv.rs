//! Constant-buffer bases (spec 08 section 3). A guest constant buffer starts at any 16-byte-aligned address; the
//! device may need its base rounded down to `minUniformBufferOffsetAlignment`, with the remainder carried as a
//! 16-byte block index the shader adds to every load.

use biscuit_mem::page::{GUEST_PAGES, GuestPage, PAGE_SHIFT};

/// Alignment of every guest constant-buffer base (one vec4).
pub const CBV_ALIGN: u64 = 16;

/// Why a constant base or range was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbvError {
    /// The base is not a multiple of [`CBV_ALIGN`].
    Misaligned,
    /// The device alignment is zero or not a power of two.
    BadAlign,
    /// The range is empty.
    Empty,
    /// The range overflows or leaves the guest address space.
    OutOfRange,
}

/// A base the device accepts: `base` is aligned to the device alignment and the guest's data starts `block` 16-byte
/// blocks after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rebased {
    /// `floor(addr, align)`.
    pub base: u64,
    /// `(addr - base) / 16`.
    pub block: u32,
}

/// Rounds the 16-byte-aligned `addr` down to `align` (a power of two, e.g. `minUniformBufferOffsetAlignment`).
pub fn rebase(addr: u64, align: u64) -> Result<Rebased, CbvError> {
    if addr % CBV_ALIGN != 0 {
        return Err(CbvError::Misaligned);
    }
    if !align.is_power_of_two() {
        return Err(CbvError::BadAlign);
    }
    let base = addr & !(align - 1);
    let block = u32::try_from((addr - base) / CBV_ALIGN).map_err(|_| CbvError::BadAlign)?;
    Ok(Rebased { base, block })
}

/// The guest pages `[first, first + count)` that a byte range touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageSpan {
    /// First page number.
    pub first: u32,
    /// Number of pages (at least 1).
    pub count: u32,
}

impl PageSpan {
    /// Every page of `[addr, addr + len)` (guest addresses).
    pub fn of(addr: u64, len: u64) -> Result<Self, CbvError> {
        if len == 0 {
            return Err(CbvError::Empty);
        }
        let last = addr.checked_add(len - 1).ok_or(CbvError::OutOfRange)? >> PAGE_SHIFT;
        if last >= GUEST_PAGES {
            return Err(CbvError::OutOfRange);
        }
        let first = addr >> PAGE_SHIFT;
        // Both are below GUEST_PAGES (2^24).
        Ok(Self { first: first as u32, count: (last - first + 1) as u32 })
    }

    /// The pages, ascending.
    pub fn pages(self) -> impl Iterator<Item = GuestPage> {
        (self.first..self.first + self.count).filter_map(GuestPage::new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebase_math() {
        assert_eq!(rebase(0x1_0030, 64), Ok(Rebased { base: 0x1_0000, block: 3 }));
        assert_eq!(rebase(0x1_0040, 64), Ok(Rebased { base: 0x1_0040, block: 0 }));
        assert_eq!(rebase(0x1_0030, 16), Ok(Rebased { base: 0x1_0030, block: 0 }));
        assert_eq!(rebase(0x1_0030, 256), Ok(Rebased { base: 0x1_0000, block: 3 }));
        assert_eq!(rebase(u64::MAX - 15, 64), Ok(Rebased { base: u64::MAX - 63, block: 3 }));
        assert_eq!(rebase(0x1_0038, 64), Err(CbvError::Misaligned));
        assert_eq!(rebase(0x40, 48), Err(CbvError::BadAlign));
        assert_eq!(rebase(0x40, 0), Err(CbvError::BadAlign));
    }

    #[test]
    fn page_span() {
        assert_eq!(PageSpan::of(0x1_FFF0, 16), Ok(PageSpan { first: 1, count: 1 }));
        assert_eq!(PageSpan::of(0x1_FFF0, 32), Ok(PageSpan { first: 1, count: 2 }));
        assert_eq!(PageSpan::of(0x2_0000, 0x2_0001).map(|s| s.pages().count()), Ok(3));
        assert_eq!(PageSpan::of(0x10, 0), Err(CbvError::Empty));
        assert_eq!(PageSpan::of(u64::MAX, 2), Err(CbvError::OutOfRange));
        assert_eq!(PageSpan::of((1 << 40) - 16, 32), Err(CbvError::OutOfRange));
    }
}
