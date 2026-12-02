//! Part A, first half: guest pages, page records and the radix page table.
//!
//! The guest's GPU-visible space is 2^40 bytes of 64 KiB pages (2^24 pages). Each page that has ever been touched
//! has one [`PageRecord`], found through a three-level radix table whose leaves cover 2 MiB (32 pages). Records
//! are CPU-side bookkeeping: shaders never read them (a guest pointer resolves on the GPU with an add).
//!
//! Ownership: one thread (the memory owner) mutates the table through `&mut`; lookups take `&`.

use crate::timeline::{Point, RetireAt};

/// log2 of the guest page size.
pub const PAGE_SHIFT: u32 = 16;
/// Guest page size: 64 KiB, the console's graphics page and the Windows allocation granularity.
pub const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;
/// Bits of guest GPU-visible address (guest graphics memory lies below 2^40).
pub const GUEST_ADDRESS_BITS: u32 = 40;
/// Number of guest pages in the address space.
pub const GUEST_PAGES: u64 = 1 << (GUEST_ADDRESS_BITS - PAGE_SHIFT);

const LEAF_BITS: u32 = 5; // 32 pages = 2 MiB
const MID_BITS: u32 = 10;
const TOP_BITS: u32 = GUEST_ADDRESS_BITS - PAGE_SHIFT - LEAF_BITS - MID_BITS; // 9
const LEAF_LEN: usize = 1 << LEAF_BITS;
const MID_LEN: usize = 1 << MID_BITS;
const TOP_LEN: usize = 1 << TOP_BITS;

/// A 64 KiB guest page, by number (`address >> 16`). Always below [`GUEST_PAGES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GuestPage(u32);

impl GuestPage {
    /// The page containing guest address `addr`; `None` at or above 2^40.
    pub const fn containing(addr: u64) -> Option<Self> {
        let n = addr >> PAGE_SHIFT;
        if n < GUEST_PAGES { Some(Self(n as u32)) } else { None }
    }

    /// The page with number `n`; `None` at or above [`GUEST_PAGES`].
    pub const fn new(n: u32) -> Option<Self> {
        if (n as u64) < GUEST_PAGES { Some(Self(n)) } else { None }
    }

    /// The page number.
    pub const fn number(self) -> u32 {
        self.0
    }

    /// The page's first guest address.
    pub const fn addr(self) -> u64 {
        (self.0 as u64) << PAGE_SHIFT
    }
}

/// A physical page in the page pool: slab number and page index within the slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Slot(u32);

impl Slot {
    /// Slot `page` of slab `slab`.
    pub const fn new(slab: u16, page: u16) -> Self {
        Self(((slab as u32) << 16) | page as u32)
    }

    /// The slab (one `VkDeviceMemory` block, owned by the GPU layer).
    pub const fn slab(self) -> u16 {
        (self.0 >> 16) as u16
    }

    /// The page index inside the slab.
    pub const fn page(self) -> u16 {
        self.0 as u16
    }

    /// Byte offset of the page inside its slab: the `memoryOffset` of a sparse bind.
    pub const fn offset(self) -> u64 {
        (self.page() as u64) << PAGE_SHIFT
    }
}

/// Version of a page's binding. Part B increments it each time a remap is published.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Generation(pub u32);

impl Generation {
    /// The following generation (wraps after 2^32 remaps of one page).
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

/// What the runtime knows about one guest page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageRecord {
    /// Physical page bound at this guest page in the GPU window; `None` = unbound (GPU reads return zero).
    pub slot: Option<Slot>,
    /// Binding version; bumped by every published remap.
    pub generation: Generation,
    /// The last submission that wrote the page through the current binding.
    pub last_writer: Option<Point>,
    /// Last use of the current binding on each queue. The slot may be released only behind this.
    pub users: RetireAt,
}

impl PageRecord {
    /// Records a use (read or write) at `point`.
    pub fn used_at(&mut self, point: Point) {
        self.users = self.users.after(point);
    }

    /// Records a write at `point` (also a use).
    pub fn written_at(&mut self, point: Point) {
        self.used_at(point);
        self.last_writer = Some(point);
    }
}

type Leaf = [PageRecord; LEAF_LEN];
type Mid = Box<[Option<Box<Leaf>>]>;

/// Radix map from guest page to page record. Leaves (2 MiB) are created on first write access.
pub struct PageTable {
    top: Box<[Option<Mid>]>,
    leaves: usize,
    /// Uses by submissions that may reach any page of the window without listing it (unrooted BDA): a use of every
    /// page's current binding, so every `seal` adds it to the frozen old users (bind wait and slot release).
    window: RetireAt,
}

impl Default for PageTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Splits a page number into (top, mid, leaf) indices. Each is masked to its level's length.
const fn split(p: GuestPage) -> (usize, usize, usize) {
    let n = p.0 as usize;
    (n >> (MID_BITS + LEAF_BITS), (n >> LEAF_BITS) & (MID_LEN - 1), n & (LEAF_LEN - 1))
}

impl PageTable {
    /// An empty table (4 KiB for the top level; nothing else is allocated until used).
    pub fn new() -> Self {
        Self { top: std::iter::repeat_with(|| None).take(TOP_LEN).collect(), leaves: 0, window: RetireAt::NOW }
    }

    /// The record of `page`, or `None` if its 2 MiB leaf was never created.
    pub fn get(&self, page: GuestPage) -> Option<&PageRecord> {
        let (t, m, l) = split(page);
        self.top[t].as_ref()?[m].as_ref().map(|leaf| &leaf[l])
    }

    /// Mutable record of `page`, or `None` if its leaf was never created.
    pub fn get_mut(&mut self, page: GuestPage) -> Option<&mut PageRecord> {
        let (t, m, l) = split(page);
        self.top[t].as_mut()?[m].as_mut().map(|leaf| &mut leaf[l])
    }

    /// Mutable record of `page`, creating its leaf (all records default: unbound, generation 0) if needed.
    pub fn entry(&mut self, page: GuestPage) -> &mut PageRecord {
        let (t, m, l) = split(page);
        let mid = self.top[t].get_or_insert_with(|| std::iter::repeat_with(|| None).take(MID_LEN).collect());
        let leaves = &mut self.leaves;
        let leaf = mid[m].get_or_insert_with(|| {
            *leaves += 1;
            Box::new([PageRecord::default(); LEAF_LEN])
        });
        &mut leaf[l]
    }

    /// Records a submission at `point` that may read or write any page of the window (a use of every page).
    pub fn window_used_at(&mut self, point: Point) {
        self.window = self.window.after(point);
    }

    /// Every use recorded by [`PageTable::window_used_at`]: part of the users of every page's current binding.
    pub fn window_users(&self) -> RetireAt {
        self.window
    }

    /// Number of 2 MiB leaves allocated (memory cost ≈ leaves × 32 records).
    pub fn leaves(&self) -> usize {
        self.leaves
    }
}
