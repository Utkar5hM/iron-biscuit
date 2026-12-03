//! The aliasing engine (spec 17 §5.1, X1 to X5 and V1 to V2).
//!
//! One reserved window below [`GPU_VA_CEILING`], so every address in it is a [`GuestPage`]. Inside it the engine
//! keeps three kinds of record, all in 64 KiB units (X1):
//! - guest placeholders ([`Xmem::reserve`], [`Xmem::split`], [`Xmem::coalesce`], [`Xmem::release`]): engine records
//!   only. Host placeholders are [`Window`]'s business (W1 to W3);
//! - views ([`Xmem::map`], [`Xmem::unmap`]): a range of a physical allocation mapped read-write over exactly one
//!   guest placeholder (the Win32 rule, X2); [`Xmem::map_device`] (GPU-only) and [`Xmem::map_host`] (CPU-only, the
//!   owner imports the pages itself) are the two narrow spec 19 variants;
//! - physical allocations ([`Xmem::alloc_phys`]): committed pagefile sections, bounded by `phys_budget`.
//!
//! Aliasing (X3). A physical page may be mapped at any number of guest pages: the views are the same host pages, so
//! a CPU write through one is read through the other with no copy. The engine keeps the guest pages of every
//! physical page and maintains `ALIASED` on all of them while there are two or more.
//!
//! GPU half (X5). `map` and `unmap` only queue [`RemapOp`]s, grouped into batches that are each valid for
//! `Remap::stage`. The engine never calls Vulkan or `Remap`: the owner drains the queue at a visibility boundary
//! ([`Xmem::boundary`], V1).
//!
//! Visibility (V2). GPU contents are defined only by [`Xmem::publish`], which is a range check, a lock-free test
//! that every page of the range is inside a mapped view, and a wait-free bitmap mark: no lock, no system call, no
//! write tracking by the OS, no page protection and no fault handler.
//!
//! Mark lifetime. A `DIRTY` mark belongs to one mapping of its page. `map` drops whatever mark the range still
//! carries and only then sets the pages mapped; `unmap` clears them mapped first and only then moves or drops their
//! marks. So a publish of a placeholder is refused, and a mark left by a publish that raced an unmap is gone
//! before the page can be published again.
//!
//! Pool admission (spec 19 X8). Every queued `Target::Alloc` takes one page of the owner's pool when its batch is
//! applied. Once the owner attaches the pool ([`Xmem::attach_pool`]), a request is admitted only when its allocs fit
//! in the pool's free pages beside every alloc still queued: `queued allocs <= free pages` always holds, so an
//! admitted bind never finds the pool empty. An alias (`Target::AliasOf`) takes nothing. An unbind gives nothing back
//! by itself: the page counts again only when the owner reports it free ([`Xmem::set_pool_free`]). With no pool
//! attached (Slice 6 alone) every request is admitted.
//!
//! Locking. One mutex covers the window and every table; the [`AliasBitmap`] and the mapped plane sit outside it.
//! A [`Boundary`] holds the mutex until it is dropped, so no view moves while its upload pointers are in use.

use biscuit_mem::alias::{AliasBitmap, DirtyRun};
use biscuit_mem::page::{GuestPage, PAGE_SHIFT, PAGE_SIZE};
use biscuit_mem::remap::{RemapOp, Target};
use biscuit_mem::win::{GPU_VA_CEILING, Section, Window};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

/// What an [`Xmem`] reserves and may commit.
#[derive(Clone, Copy, Debug)]
pub struct XmemConfig {
    /// Size of the guest window (a non-zero multiple of 64 KiB).
    pub window_bytes: u64,
    /// Lowest address the window may start at (a multiple of 64 KiB).
    pub lowest: u64,
    /// Upper bound on the bytes of all physical allocations together.
    pub phys_budget: u64,
}

/// Our id for one physical allocation. Never a console token: it means nothing outside this engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Phys(u32);

impl Phys {
    /// The raw id (for the tagged pseudo-handle of the `kernelx` shims).
    pub const fn id(self) -> u32 {
        self.0
    }

    /// The allocation with raw id `id`; unknown ids are refused by every call that takes one.
    pub const fn from_id(id: u32) -> Self {
        Self(id)
    }
}

/// One view to map: `bytes` of `phys` from `offset`, at window address `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapReq {
    /// The physical allocation.
    pub phys: Phys,
    /// Offset into it.
    pub offset: u64,
    /// Window address: the start of a guest placeholder of exactly `bytes`.
    pub at: u64,
    /// View size.
    pub bytes: u64,
}

/// A run of published pages to copy to the GPU at a visibility boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Upload {
    /// First guest page: where the ring-to-window copy lands.
    pub page: GuestPage,
    /// Number of pages.
    pub pages: u32,
    /// The CPU bytes: `pages` x 64 KiB, readable while the [`Boundary`] that returned this lives.
    pub src: *const u8,
}

/// Why the engine refused a request. Every error leaves the engine exactly as it was (X4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XmemError {
    /// The configuration is not in 64 KiB units, is empty, or the window does not fit below the GPU ceiling.
    BadConfig,
    /// A size, offset, address or alignment is zero where it may not be, or not a multiple of 64 KiB.
    Unaligned,
    /// The range does not lie inside the window (for a bounded reserve: the bounds lie wholly outside it).
    OutOfWindow,
    /// No free window range of that size and alignment (inside the bounds, for a bounded reserve).
    NoSpace,
    /// The range is not exactly one guest placeholder (or, for a split, not a strict part of one; for a
    /// coalesce, not two or more whole placeholders).
    NotPlaceholder,
    /// No view starts at this address (for a publish: a page of the range is not inside a mapped view).
    NotView,
    /// Unknown or already freed physical allocation.
    BadPhys,
    /// The range passes the end of the physical allocation.
    PhysRange,
    /// The allocation would pass `phys_budget`.
    OutOfPhys,
    /// The attached page pool has no free page for a bind the request would queue (spec 19 X8).
    OutOfPool,
    /// An engine is already installed ([`install_xmem`]).
    AlreadyInstalled,
    /// The host refused (the Win32 error code).
    Host(u32),
    /// A planted failure (`fault-injection` builds only).
    Injected,
}

impl std::fmt::Display for XmemError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "xmem: {self:?}")
    }
}

impl std::error::Error for XmemError {}

fn host(e: std::io::Error) -> XmemError {
    XmemError::Host(e.raw_os_error().map_or(0, |c| c as u32))
}

/// Live records of one engine: all zero (but `committed` of live allocations) means nothing leaked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XmemStats {
    /// Mapped views.
    pub views: u64,
    /// Guest placeholders.
    pub placeholders: u64,
    /// Physical allocations not yet freed, or freed but still mapped.
    pub sections: u64,
    /// Bytes of those allocations.
    pub committed: u64,
    /// Bind batches queued for the next boundary.
    pub pending_binds: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Placeholder,
    View { phys: u32, offset: u64 },
    /// A device-only view (spec 19 X6): no section, no CPU bytes; the window keeps its host placeholder.
    Device,
    /// A CPU-only view over a private, never-aliased allocation (spec 19 X7): no binds, and a publish over it marks
    /// nothing. The allocation lives exactly as long as the view.
    Host { phys: u32 },
}

struct Region {
    bytes: u64,
    kind: Kind,
    placement: bool,
}

struct PhysRec {
    section: Section,
    /// Freed by its owner; dropped when the last view goes.
    closed: bool,
    views: u32,
    /// Guest pages of each physical page, in mapping order (the first is the alias source).
    pages: Vec<Vec<GuestPage>>,
}

/// Queued bind batches. A page is a target at most once per batch, and never a target in a batch that also uses it
/// as an alias source: each batch is valid for `Remap::stage`, and staging them in order gives the queued order.
#[derive(Default)]
struct Pending {
    batches: Vec<Vec<RemapOp>>,
    /// Last batch that changes each page.
    target: HashMap<GuestPage, usize>,
    /// Last batch that reads each page as an alias source.
    source: HashMap<GuestPage, usize>,
    /// `Target::Alloc` ops in `batches`: the pool pages the queue takes when it is applied (X8).
    allocs: u64,
}

/// The pool's free page count while no pool is attached.
const NO_POOL: u64 = u64::MAX;

impl Pending {
    fn push(&mut self, op: RemapOp) {
        let after = |m: &HashMap<GuestPage, usize>, p: GuestPage| m.get(&p).map_or(0, |&i| i + 1);
        let mut at = after(&self.target, op.page).max(after(&self.source, op.page));
        if let Target::AliasOf(src) = op.to {
            at = at.max(after(&self.target, src));
            let last = self.source.entry(src).or_insert(at);
            *last = (*last).max(at);
        }
        if self.batches.len() <= at {
            self.batches.resize_with(at + 1, Vec::new);
        }
        self.batches[at].push(op);
        self.target.insert(op.page, at);
        self.allocs += u64::from(op.to == Target::Alloc);
    }

    /// X8: `need` more allocs fit in the `free` pool pages beside the queued ones. An alias-only request needs none.
    fn admit(&self, need: u64, free: u64) -> Result<(), XmemError> {
        if need == 0 || free == NO_POOL || self.allocs.checked_add(need).is_some_and(|n| n <= free) { Ok(()) } else { Err(XmemError::OutOfPool) }
    }

    fn rebuild(batches: Vec<Vec<RemapOp>>) -> Self {
        let (mut target, mut source, mut allocs) = (HashMap::new(), HashMap::new(), 0);
        for (i, op) in batches.iter().enumerate().flat_map(|(i, b)| b.iter().map(move |op| (i, op))) {
            target.insert(op.page, i);
            allocs += u64::from(op.to == Target::Alloc);
            if let Target::AliasOf(src) = op.to {
                source.insert(src, i);
            }
        }
        Self { batches, target, source, allocs }
    }
}

struct Inner {
    window: Window,
    /// Guest placeholders and views by start address; disjoint. The gaps are free window space.
    regions: BTreeMap<u64, Region>,
    phys: HashMap<u32, PhysRec>,
    next_phys: u32,
    committed: u64,
    pending: Pending,
    /// Host maps left before one fails.
    #[cfg(feature = "fault-injection")]
    fail_map_in: Option<u32>,
}

/// The planted host-map failure: counts `fail_map_in` down and fails once at zero.
#[cfg(feature = "fault-injection")]
fn injected(fail_map_in: &mut Option<u32>) -> Result<(), XmemError> {
    match *fail_map_in {
        Some(0) => {
            *fail_map_in = None;
            Err(XmemError::Injected)
        }
        Some(n) => {
            *fail_map_in = Some(n - 1);
            Ok(())
        }
        None => Ok(()),
    }
}

fn aligned(v: u64) -> bool {
    v % PAGE_SIZE == 0
}

fn page_at(addr: u64) -> Result<GuestPage, XmemError> {
    GuestPage::containing(addr).ok_or(XmemError::OutOfWindow)
}

/// One bit per window page: the page is inside a mapped view. Written under the engine mutex, read lock-free by
/// [`Xmem::publish`].
struct MappedPlane(Box<[AtomicU64]>);

impl MappedPlane {
    fn new(pages: u32) -> Self {
        Self(std::iter::repeat_with(|| AtomicU64::new(0)).take((pages as usize).div_ceil(64)).collect())
    }

    /// The words of the page range `[i0, i1)` (not empty), each with the mask of its bits in the range.
    fn words(&self, i0: usize, i1: usize) -> impl Iterator<Item = (&AtomicU64, u64)> {
        (i0 / 64..=(i1 - 1) / 64).filter_map(move |w| {
            let (lo, hi) = (i0.max(w * 64) - w * 64, i1.min(w * 64 + 64) - w * 64);
            self.0.get(w).map(|word| (word, (u64::MAX >> (64 - (hi - lo))) << lo))
        })
    }

    fn set(&self, i0: usize, i1: usize, on: bool) {
        for (word, m) in self.words(i0, i1) {
            if on {
                word.fetch_or(m, SeqCst);
            } else {
                word.fetch_and(!m, SeqCst);
            }
        }
    }

}

impl Inner {
    fn in_window(&self, at: u64, bytes: u64) -> Result<(), XmemError> {
        if bytes == 0 || !aligned(at) || !aligned(bytes) {
            return Err(XmemError::Unaligned);
        }
        let end = at.checked_add(bytes).ok_or(XmemError::OutOfWindow)?;
        if at >= self.window.base() && end <= self.window.base() + self.window.bytes() { Ok(()) } else { Err(XmemError::OutOfWindow) }
    }

    /// The region containing `addr`.
    fn containing(&self, addr: u64) -> Option<(u64, &Region)> {
        self.regions.range(..=addr).next_back().filter(|&(&s, r)| addr < s + r.bytes).map(|(&s, r)| (s, r))
    }

    /// The physical pages of `r` that no view maps yet and no earlier request of the batch (`seen`) takes: each one
    /// queues a `Target::Alloc` in [`Inner::commit`], every other page an alias (X3). A request `host_map` refuses
    /// may count here; the batch fails either way.
    fn fresh(&self, r: &MapReq, seen: &mut HashSet<(u32, u64)>) -> u64 {
        let Some(phys) = self.phys.get(&r.phys.0) else { return 0 };
        let first = r.offset >> PAGE_SHIFT;
        let end = first.saturating_add(r.bytes >> PAGE_SHIFT).min(phys.pages.len() as u64);
        (first..end).filter(|&i| phys.pages[i as usize].is_empty() && seen.insert((r.phys.0, i))).count() as u64
    }

    /// Validates `r` and maps it on the host. Records only that the region is now a view (so later requests of a
    /// batch see it); pages, `ALIASED` and binds follow in [`Inner::commit`] once nothing can fail any more.
    fn host_map(&mut self, r: &MapReq) -> Result<(), XmemError> {
        self.in_window(r.at, r.bytes)?;
        if !aligned(r.offset) {
            return Err(XmemError::Unaligned);
        }
        let region = self.regions.get_mut(&r.at).filter(|g| g.kind == Kind::Placeholder && g.bytes == r.bytes).ok_or(XmemError::NotPlaceholder)?;
        let phys = self.phys.get_mut(&r.phys.0).filter(|p| !p.closed).ok_or(XmemError::BadPhys)?;
        if r.offset.checked_add(r.bytes).is_none_or(|end| end > phys.section.bytes()) {
            return Err(XmemError::PhysRange);
        }
        #[cfg(feature = "fault-injection")]
        injected(&mut self.fail_map_in)?;
        // SAFETY: the range is one guest placeholder, so no view covers it and no reference points into it; every
        // map and unmap of this window runs under the engine mutex, which the caller holds.
        unsafe { self.window.map(&phys.section, r.offset, r.at, r.bytes) }.map_err(host)?;
        region.kind = Kind::View { phys: r.phys.0, offset: r.offset };
        phys.views += 1;
        Ok(())
    }

    /// Undoes a [`Inner::host_map`] that was not committed. `false`: the host refused, the view is still mapped.
    fn host_unmap(&mut self, r: &MapReq) -> bool {
        // SAFETY: a view this engine mapped under the same lock hold; nothing refers to it yet.
        if unsafe { self.window.unmap(r.at) }.is_err() {
            return false;
        }
        if let Some(region) = self.regions.get_mut(&r.at) {
            region.kind = Kind::Placeholder;
        }
        if let Some(phys) = self.phys.get_mut(&r.phys.0) {
            phys.views -= 1;
        }
        true
    }

    /// The infallible half of a map: the mapped plane, page lists, `ALIASED` and the queued binds (X3, X5).
    fn commit(&mut self, r: &MapReq, x: &Xmem) {
        let bitmap = &x.bitmap;
        // A new mapping starts clean: whatever mark the range still carries belongs to an earlier one. Cleared
        // before the pages are publishable again.
        if let (Some(first), Ok(pages)) = (GuestPage::containing(r.at), u32::try_from(r.bytes >> PAGE_SHIFT)) {
            bitmap.clear_dirty(first, pages);
        }
        x.set_plane(&x.mapped, r.at, r.bytes, true);
        let Some(phys) = self.phys.get_mut(&r.phys.0) else { return };
        for i in 0..r.bytes >> PAGE_SHIFT {
            let Some(page) = GuestPage::containing(r.at + (i << PAGE_SHIFT)) else { continue };
            let Some(list) = phys.pages.get_mut(((r.offset >> PAGE_SHIFT) + i) as usize) else { continue };
            let to = list.first().map_or(Target::Alloc, |&first| Target::AliasOf(first));
            list.push(page);
            if let [first, _] = list[..] {
                bitmap.set_aliased(first, 1, true);
            }
            if list.len() >= 2 {
                bitmap.set_aliased(page, 1, true);
            }
            self.pending.push(RemapOp { page, to });
        }
    }

    /// One upload per published physical page (V2). Marks on pages with no view are dropped: nothing to read.
    fn uploads(&self, bitmap: &AliasBitmap, runs: &[DirtyRun], max_run: u32) -> Vec<Upload> {
        let mut out: Vec<Upload> = Vec::new();
        let mut seen = HashSet::new();
        for run in runs {
            let (mut addr, end) = (run.page.addr(), run.page.addr() + (u64::from(run.pages) << PAGE_SHIFT));
            while addr < end {
                let Some((start, region)) = self.containing(addr) else {
                    addr = self.regions.range(addr..).next().map_or(end, |(&s, _)| s.min(end));
                    continue;
                };
                let stop = end.min(start + region.bytes);
                if let Kind::View { phys, offset } = region.kind {
                    for a in (addr..stop).step_by(PAGE_SIZE as usize) {
                        let Some(page) = GuestPage::containing(a) else { continue };
                        // Only aliased pages can repeat a physical page.
                        if bitmap.is_aliased(page) && !seen.insert((phys, offset + (a - start))) {
                            continue;
                        }
                        match out.last_mut() {
                            Some(u) if u.pages < max_run && u.page.addr() + (u64::from(u.pages) << PAGE_SHIFT) == a => u.pages += 1,
                            _ => out.push(Upload { page, pages: 1, src: a as *const u8 }),
                        }
                    }
                }
                addr = stop;
            }
        }
        out
    }
}

/// The aliasing engine: one guest window, its placeholders, views and physical allocations.
pub struct Xmem {
    base: u64,
    bytes: u64,
    budget: u64,
    bitmap: AliasBitmap,
    mapped: MappedPlane,
    /// The pages inside a CPU-only view ([`Xmem::map_host`]): publishable, with nothing to upload.
    host: MappedPlane,
    /// Free pages of the attached pool as the owner last reported them, or [`NO_POOL`] (X8). Read under the engine
    /// mutex; the owner lowers it only while a [`Boundary`] holds that mutex.
    pool_free: AtomicU64,
    inner: Mutex<Inner>,
}

impl Xmem {
    /// Reserves the window below [`GPU_VA_CEILING`]. Call before `vkCreateDevice`, so the driver cannot take the
    /// address space.
    pub fn new(cfg: XmemConfig) -> Result<Self, XmemError> {
        let pages = u32::try_from(cfg.window_bytes >> PAGE_SHIFT).map_err(|_| XmemError::BadConfig)?;
        if pages == 0 || !aligned(cfg.window_bytes) || !aligned(cfg.lowest) || !aligned(cfg.phys_budget) {
            return Err(XmemError::BadConfig);
        }
        let window = Window::reserve_aligned(cfg.window_bytes, cfg.lowest, GPU_VA_CEILING, 0).map_err(host)?;
        let bitmap = GuestPage::containing(window.base()).and_then(|first| AliasBitmap::new(first, pages)).ok_or(XmemError::BadConfig)?;
        let inner = Inner {
            window,
            regions: BTreeMap::new(),
            phys: HashMap::new(),
            next_phys: 1,
            committed: 0,
            pending: Pending::default(),
            #[cfg(feature = "fault-injection")]
            fail_map_in: None,
        };
        let (base, mapped, host) = (inner.window.base(), MappedPlane::new(pages), MappedPlane::new(pages));
        let pool_free = AtomicU64::new(NO_POOL);
        Ok(Self { base, bytes: cfg.window_bytes, budget: cfg.phys_budget, bitmap, mapped, host, pool_free, inner: Mutex::new(inner) })
    }

    /// Sets or clears the bits of a 64 KiB-aligned range inside the window in `plane` (engine mutex held).
    fn set_plane(&self, plane: &MappedPlane, at: u64, bytes: u64, on: bool) {
        let i0 = ((at - self.base) >> PAGE_SHIFT) as usize;
        plane.set(i0, i0 + (bytes >> PAGE_SHIFT) as usize, on);
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// First address of the window.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Size of the window in bytes.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Whether `[addr, addr + bytes)` touches the window (the `kernelx` shims route on this).
    pub fn touches(&self, addr: u64, bytes: u64) -> bool {
        addr < self.base + self.bytes && addr.saturating_add(bytes.max(1)) > self.base
    }

    /// The `ALIASED` and `DIRTY` planes of the window. `is_aliased` is the lock-free "page has aliases" bit.
    pub fn bitmap(&self) -> &AliasBitmap {
        &self.bitmap
    }

    /// Live record counts (the Gate 6 leak check).
    pub fn stats(&self) -> XmemStats {
        let inner = self.lock();
        let views = inner.regions.values().filter(|r| r.kind != Kind::Placeholder).count() as u64;
        XmemStats {
            views,
            placeholders: inner.regions.len() as u64 - views,
            sections: inner.phys.len() as u64,
            committed: inner.committed,
            pending_binds: inner.pending.batches.len() as u64,
        }
    }

    /// Attaches the owner's page pool with `free_pages` free (spec 19 X8): from here on [`Xmem::map`],
    /// [`Xmem::map_batch`] and [`Xmem::map_device`] refuse with `OutOfPool` what the pool could not bind.
    /// `OutOfPool`, with nothing attached, when the allocs already queued do not fit.
    pub fn attach_pool(&self, free_pages: u64) -> Result<(), XmemError> {
        let inner = self.lock();
        if free_pages == NO_POOL || inner.pending.allocs > free_pages {
            return Err(XmemError::OutOfPool);
        }
        self.pool_free.store(free_pages, SeqCst);
        Ok(())
    }

    /// Owner only: the attached pool has `free_pages` free now. Call after every bind batch applied at a boundary,
    /// while the [`Boundary`] is alive (so admission sees the pages taken together with the acks), and after every
    /// reclaim. A page whose unbind is queued, or which waits behind the GPU, is not free and is not reported.
    pub fn set_pool_free(&self, free_pages: u64) {
        self.pool_free.store(free_pages, SeqCst);
    }

    /// Detaches the pool: every request is admitted again.
    pub fn detach_pool(&self) {
        self.pool_free.store(NO_POOL, SeqCst);
    }

    /// Allocates `bytes` (a non-zero multiple of 64 KiB) of committed, zeroed physical pages.
    pub fn alloc_phys(&self, bytes: u64) -> Result<Phys, XmemError> {
        if bytes == 0 || !aligned(bytes) {
            return Err(XmemError::Unaligned);
        }
        let mut inner = self.lock();
        if inner.committed.checked_add(bytes).is_none_or(|total| total > self.budget) {
            return Err(XmemError::OutOfPhys);
        }
        let id = inner.next_phys;
        let next = id.checked_add(1).ok_or(XmemError::OutOfPhys)?;
        let section = Section::new(bytes).map_err(host)?;
        let pages = std::iter::repeat_with(Vec::new).take((bytes >> PAGE_SHIFT) as usize).collect();
        inner.phys.insert(id, PhysRec { section, closed: false, views: 0, pages });
        inner.next_phys = next;
        inner.committed += bytes;
        Ok(Phys(id))
    }

    /// Frees a physical allocation. The id is dead at once; the pages go when the last view of them is unmapped
    /// (Win32 section semantics), and count against the budget until then.
    pub fn free_phys(&self, p: Phys) -> Result<(), XmemError> {
        let mut inner = self.lock();
        let rec = inner.phys.get_mut(&p.0).filter(|r| !r.closed).ok_or(XmemError::BadPhys)?;
        if rec.views != 0 {
            rec.closed = true;
            return Ok(());
        }
        let bytes = rec.section.bytes();
        inner.phys.remove(&p.0);
        inner.committed -= bytes;
        Ok(())
    }

    /// Reserves a guest placeholder of `bytes` at an address that is a multiple of `align` (0: 64 KiB; else a power
    /// of two of at least 64 KiB). Returns its address.
    pub fn reserve(&self, bytes: u64, align: u64) -> Result<u64, XmemError> {
        self.reserve_in(bytes, align, 0, u64::MAX)
    }

    /// As [`Xmem::reserve`], with the placeholder lying inside `[lowest, highest]` (the first and the last address
    /// it may use, as `MEM_ADDRESS_REQUIREMENTS` gives them). Every free gap is searched, lowest address first.
    /// `OutOfWindow`: the bounds lie wholly outside the window; `NoSpace`: no free gap inside them fits.
    pub fn reserve_in(&self, bytes: u64, align: u64, lowest: u64, highest: u64) -> Result<u64, XmemError> {
        self.reserve_region(bytes, align, lowest, highest, false)
    }

    /// Reserves a heap's range until the frontend releases it. Guest mappings may replace the whole view.
    pub fn reserve_placement(&self, bytes: u64) -> Result<u64, XmemError> {
        self.reserve_region(bytes, PAGE_SIZE, 0, u64::MAX, true)
    }

    fn reserve_region(&self, bytes: u64, align: u64, lowest: u64, highest: u64, placement: bool) -> Result<u64, XmemError> {
        let align = match align {
            0 => PAGE_SIZE,
            a if a.is_power_of_two() && a >= PAGE_SIZE => a,
            _ => return Err(XmemError::Unaligned),
        };
        if bytes == 0 || !aligned(bytes) {
            return Err(XmemError::Unaligned);
        }
        let end = self.base + self.bytes;
        // Where the placeholder would start in a gap that begins at `from`, when the bounds and `limit` allow it.
        let fit = |from: u64, limit: u64| {
            let at = from.max(lowest).checked_next_multiple_of(align)?;
            at.checked_add(bytes - 1).is_some_and(|last| last < limit && last <= highest).then_some(at)
        };
        if lowest >= end || highest < self.base {
            return Err(XmemError::OutOfWindow);
        }
        let mut inner = self.lock();
        let mut cursor = self.base;
        let mut found = None;
        for (start, len) in inner.regions.iter().map(|(&s, r)| (s, r.bytes)).chain([(end, 0)]) {
            found = fit(cursor, start);
            if found.is_some() {
                break;
            }
            cursor = start + len;
        }
        let at = found.ok_or(XmemError::NoSpace)?;
        inner.regions.insert(at, Region { bytes, kind: Kind::Placeholder, placement });
        Ok(at)
    }

    /// Releases a guest-owned placeholder that starts at `at`.
    pub fn release(&self, at: u64) -> Result<(), XmemError> {
        let mut inner = self.lock();
        inner.in_window(at, PAGE_SIZE)?;
        if inner.regions.get(&at).is_none_or(|r| r.kind != Kind::Placeholder || r.placement) {
            return Err(XmemError::NotPlaceholder);
        }
        inner.regions.remove(&at);
        Ok(())
    }

    /// Unmaps and releases a frontend heap's reservation in one engine transaction.
    pub fn release_placement(&self, at: u64) -> Result<(), XmemError> {
        let mut inner = self.lock();
        inner.in_window(at, PAGE_SIZE)?;
        let region = inner.regions.get(&at).filter(|r| r.placement).ok_or(XmemError::NotPlaceholder)?;
        if region.kind != Kind::Placeholder {
            self.unmap_locked(&mut inner, at, true)?;
        }
        inner.regions.remove(&at);
        Ok(())
    }

    /// Splits `[at, at + bytes)` out of the guest placeholder that contains it, leaving two or three placeholders.
    /// A range that is already a whole placeholder is refused, as the host refuses it.
    pub fn split(&self, at: u64, bytes: u64) -> Result<(), XmemError> {
        let mut inner = self.lock();
        inner.in_window(at, bytes)?;
        let whole = inner.containing(at).filter(|(_, r)| r.kind == Kind::Placeholder && !r.placement).map(|(s, r)| (s, r.bytes));
        let (start, len) = whole.ok_or(XmemError::NotPlaceholder)?;
        if at + bytes > start + len || (at == start && bytes == len) {
            return Err(XmemError::NotPlaceholder);
        }
        inner.regions.remove(&start);
        for (s, e) in [(start, at), (at, at + bytes), (at + bytes, start + len)] {
            if s < e {
                inner.regions.insert(s, Region { bytes: e - s, kind: Kind::Placeholder, placement: false });
            }
        }
        Ok(())
    }

    /// Merges the two or more adjacent guest placeholders that tile `[at, at + bytes)` exactly into one.
    pub fn coalesce(&self, at: u64, bytes: u64) -> Result<(), XmemError> {
        let mut inner = self.lock();
        inner.in_window(at, bytes)?;
        let (mut cursor, mut parts) = (at, Vec::new());
        for (&s, r) in inner.regions.range(at..at + bytes) {
            if s != cursor || r.kind != Kind::Placeholder || r.placement {
                return Err(XmemError::NotPlaceholder);
            }
            cursor = s + r.bytes;
            parts.push(s);
        }
        if cursor != at + bytes || parts.len() < 2 {
            return Err(XmemError::NotPlaceholder);
        }
        for s in parts {
            inner.regions.remove(&s);
        }
        inner.regions.insert(at, Region { bytes, kind: Kind::Placeholder, placement: false });
        Ok(())
    }

    /// Maps one view over the guest placeholder `[at, at + bytes)` and queues its binds. All or nothing (X4).
    pub fn map(&self, r: MapReq) -> Result<(), XmemError> {
        self.map_batch(&[r]).map_err(|(_, e)| e)
    }

    /// Maps every view of `reqs` in order, or none: on a failure the views already mapped are unmapped in reverse
    /// and the failing index is reported. Placeholders, bitmap, reference counts and queued binds are untouched by
    /// a failed batch (X4). With a pool attached the batch's allocs are admitted before any host map (X8).
    pub fn map_batch(&self, reqs: &[MapReq]) -> Result<(), (usize, XmemError)> {
        let mut inner = self.lock();
        let free = self.pool_free.load(SeqCst);
        if free != NO_POOL {
            let (mut seen, mut need) = (HashSet::new(), 0);
            for (i, r) in reqs.iter().enumerate() {
                need += inner.fresh(r, &mut seen);
                inner.pending.admit(need, free).map_err(|e| (i, e))?;
            }
        }
        let failed = reqs.iter().enumerate().find_map(|(i, r)| inner.host_map(r).err().map(|e| (i, e)));
        let Some((at, err)) = failed else {
            for r in reqs {
                inner.commit(r, self);
            }
            return Ok(());
        };
        for r in reqs[..at].iter().rev() {
            if !inner.host_unmap(r) {
                // The host kept the view: record it truthfully instead of pretending the rollback worked.
                inner.commit(r, self);
            }
        }
        Err((at, err))
    }

    /// Maps a device-only view over the guest placeholder `[at, at + bytes)` (spec 19 X6): no section and no CPU
    /// bytes (the host keeps its placeholder), and one `Target::Alloc` bind queued per page for the next boundary.
    /// [`Xmem::publish`] over it is `NotView` (it is never in the mapped plane); [`Xmem::unmap`] works as for any view.
    /// With a pool attached, `OutOfPool` (nothing mapped or queued) unless every page fits in it (X8).
    pub fn map_device(&self, at: u64, bytes: u64) -> Result<(), XmemError> {
        let mut inner = self.lock();
        let inner = &mut *inner;
        inner.in_window(at, bytes)?;
        let region = inner.regions.get_mut(&at).filter(|g| g.kind == Kind::Placeholder && g.bytes == bytes).ok_or(XmemError::NotPlaceholder)?;
        inner.pending.admit(bytes >> PAGE_SHIFT, self.pool_free.load(SeqCst))?;
        region.kind = Kind::Device;
        if let (Some(first), Ok(pages)) = (GuestPage::containing(at), u32::try_from(bytes >> PAGE_SHIFT)) {
            self.bitmap.clear_dirty(first, pages);
        }
        for i in 0..bytes >> PAGE_SHIFT {
            if let Some(page) = GuestPage::containing(at + (i << PAGE_SHIFT)) {
                inner.pending.push(RemapOp { page, to: Target::Alloc });
            }
        }
        Ok(())
    }

    /// Maps a CPU-only view over the guest placeholder `[at, at + bytes)` (spec 19 X7): a fresh committed, zeroed
    /// allocation of `bytes`, private to the view (no [`Phys`] id is handed out, so nothing else maps or frees it),
    /// mapped read-write at `at`. No bind is queued: the owner imports the view itself, so the window's GPU pages
    /// stay unbound. [`Xmem::publish`] over it is accepted and marks nothing; [`Xmem::unmap`] queues no unbind and
    /// frees the allocation. All or nothing: a refusal leaves no allocation, budget charge or view behind.
    pub fn map_host(&self, at: u64, bytes: u64) -> Result<(), XmemError> {
        let mut inner = self.lock();
        let inner = &mut *inner;
        inner.in_window(at, bytes)?;
        let region = inner.regions.get_mut(&at).filter(|g| g.kind == Kind::Placeholder && g.bytes == bytes).ok_or(XmemError::NotPlaceholder)?;
        if inner.committed.checked_add(bytes).is_none_or(|total| total > self.budget) {
            return Err(XmemError::OutOfPhys);
        }
        let id = inner.next_phys;
        let next = id.checked_add(1).ok_or(XmemError::OutOfPhys)?;
        #[cfg(feature = "fault-injection")]
        injected(&mut inner.fail_map_in)?;
        let section = Section::new(bytes).map_err(host)?;
        // SAFETY: the range is one guest placeholder, so no view covers it and no reference points into it; under
        // the engine mutex. On a refusal the section drops here, unmapped: nothing to roll back.
        unsafe { inner.window.map(&section, 0, at, bytes) }.map_err(host)?;
        region.kind = Kind::Host { phys: id };
        // Closed from the start: `map` and `free_phys` refuse the id, and `unmap` drops the record.
        inner.phys.insert(id, PhysRec { section, closed: true, views: 1, pages: Vec::new() });
        inner.next_phys = next;
        inner.committed += bytes;
        if let (Some(first), Ok(pages)) = (GuestPage::containing(at), u32::try_from(bytes >> PAGE_SHIFT)) {
            self.bitmap.clear_dirty(first, pages);
        }
        self.set_plane(&self.host, at, bytes, true);
        Ok(())
    }

    /// Unmaps the view that starts at `at`, leaving one guest placeholder of its size, and queues the unbinds. A
    /// `DIRTY` page hands its mark to a surviving alias of its physical page, else the mark is dropped (X4).
    pub fn unmap(&self, at: u64) -> Result<(), XmemError> {
        self.unmap_view(at, true)
    }

    /// Unmaps a guest view while leaving the frontend's imported host memory mapped for Vulkan.
    pub(crate) fn unmap_guest(&self, at: u64) -> Result<(), XmemError> {
        self.unmap_view(at, false)
    }

    fn unmap_view(&self, at: u64, allow_host: bool) -> Result<(), XmemError> {
        let mut inner = self.lock();
        self.unmap_locked(&mut inner, at, allow_host)
    }

    fn unmap_locked(&self, inner: &mut Inner, at: u64, allow_host: bool) -> Result<(), XmemError> {
        inner.in_window(at, PAGE_SIZE)?;
        let region = inner.regions.get_mut(&at).ok_or(XmemError::NotView)?;
        if let Kind::Host { phys: id } = region.kind {
            if !allow_host {
                return Err(XmemError::NotView);
            }
            // SAFETY: a view this engine mapped, under the engine mutex (as below).
            unsafe { inner.window.unmap(at) }.map_err(host)?;
            region.kind = Kind::Placeholder;
            let bytes = region.bytes;
            self.set_plane(&self.host, at, bytes, false);
            // Only a publish over a mixed range marks these pages; no upload reads them.
            if let (Some(first), Ok(pages)) = (GuestPage::containing(at), u32::try_from(bytes >> PAGE_SHIFT)) {
                self.bitmap.clear_dirty(first, pages);
            }
            if let Some(rec) = inner.phys.remove(&id) {
                inner.committed -= rec.section.bytes();
            }
            return Ok(());
        }
        if region.kind == Kind::Device {
            region.kind = Kind::Placeholder;
            let bytes = region.bytes;
            for i in 0..bytes >> PAGE_SHIFT {
                if let Some(page) = GuestPage::containing(at + (i << PAGE_SHIFT)) {
                    inner.pending.push(RemapOp { page, to: Target::Unbind });
                }
            }
            return Ok(());
        }
        let Kind::View { phys: id, offset } = region.kind else { return Err(XmemError::NotView) };
        // SAFETY: a view this engine mapped; map and unmap run under the engine mutex, and no boundary (which
        // hands out pointers into views) is alive while we hold it.
        unsafe { inner.window.unmap(at) }.map_err(host)?;
        region.kind = Kind::Placeholder;
        let bytes = region.bytes;
        // Not publishable from here on, before any mark is moved or dropped: a publish that still got in leaves
        // a mark on a page with no view, which the next map of that page drops.
        self.set_plane(&self.mapped, at, bytes, false);
        let Some(phys) = inner.phys.get_mut(&id) else { return Ok(()) };
        for i in 0..bytes >> PAGE_SHIFT {
            let Some(page) = GuestPage::containing(at + (i << PAGE_SHIFT)) else { continue };
            let Some(list) = phys.pages.get_mut(((offset >> PAGE_SHIFT) + i) as usize) else { continue };
            list.retain(|&p| p != page);
            self.bitmap.set_aliased(page, 1, false);
            if let [last] = list[..] {
                self.bitmap.set_aliased(last, 1, false);
            }
            if self.bitmap.clear_dirty(page, 1) != 0
                && let Some(&alias) = list.first()
            {
                self.bitmap.mark_dirty_range(alias, 1);
            }
            inner.pending.push(RemapOp { page, to: Target::Unbind });
        }
        phys.views -= 1;
        if phys.closed && phys.views == 0 {
            inner.committed -= phys.section.bytes();
            inner.phys.remove(&id);
        }
        Ok(())
    }

    /// Declares that the CPU bytes of `[addr, addr + bytes)` must become GPU-visible at the next boundary. Every
    /// page of the range must be inside a mapped view ([`Xmem::map`] or [`Xmem::map_host`]), else `NotView` and
    /// nothing is marked. Pages of a CPU-only view need no upload: a range of only those is accepted and marks
    /// nothing. Any thread; a range check, a lock-free test of the two planes and a wait-free mark: no lock, no
    /// system call.
    ///
    /// A publish must not race an unmap of its own range. If it does, its mark may land on a page that is no longer
    /// mapped (dropped at the next boundary or map); only when that page is also mapped again before the mark lands
    /// does the new view get one upload it did not ask for, of its own bytes.
    pub fn publish(&self, addr: u64, bytes: u64) -> Result<(), XmemError> {
        if bytes == 0 || !aligned(addr) || !aligned(bytes) {
            return Err(XmemError::Unaligned);
        }
        let off = addr.checked_sub(self.base).ok_or(XmemError::OutOfWindow)?;
        if off.checked_add(bytes).is_none_or(|end| end > self.bytes) {
            return Err(XmemError::OutOfWindow);
        }
        let (i0, i1) = ((off >> PAGE_SHIFT) as usize, ((off + bytes) >> PAGE_SHIFT) as usize);
        let mut uploads = false;
        for ((mapped, m), (host, _)) in self.mapped.words(i0, i1).zip(self.host.words(i0, i1)) {
            let (mapped, host) = (mapped.load(SeqCst) & m, host.load(SeqCst) & m);
            if mapped | host != m {
                return Err(XmemError::NotView);
            }
            uploads |= mapped != 0;
        }
        if !uploads {
            return Ok(());
        }
        self.bitmap.mark_dirty_range(page_at(addr)?, (bytes >> PAGE_SHIFT) as u32).map(drop).ok_or(XmemError::OutOfWindow)
    }

    /// Opens a visibility boundary (owner thread): takes the queued bind batches and the published pages, cut
    /// into uploads of at most `max_run_pages` pages. The engine mutex is held until the [`Boundary`] is dropped.
    pub fn boundary(&self, max_run_pages: u32) -> Boundary<'_> {
        let mut inner = self.lock();
        let binds = std::mem::take(&mut inner.pending).batches;
        let mut runs = Vec::new();
        self.bitmap.take_dirty(max_run_pages, &mut runs);
        let uploads = inner.uploads(&self.bitmap, &runs, max_run_pages.max(1));
        Boundary { xmem: self, inner, binds, uploads, binds_acked: 0, uploads_acked: 0 }
    }

    /// Makes the host map that follows `n` successful ones fail with [`XmemError::Injected`], once.
    #[cfg(feature = "fault-injection")]
    pub fn fail_map_after(&self, n: u32) {
        self.lock().fail_map_in = Some(n);
    }
}

/// One visibility boundary (V1): the bind batches and uploads the owner must carry out, in order. What is not
/// acknowledged when this is dropped is kept: un-acked binds stay queued and un-acked uploads are marked again
/// (V2), so a full ring or a refused bind loses nothing.
pub struct Boundary<'a> {
    xmem: &'a Xmem,
    inner: MutexGuard<'a, Inner>,
    binds: Vec<Vec<RemapOp>>,
    uploads: Vec<Upload>,
    binds_acked: usize,
    uploads_acked: usize,
}

impl Boundary<'_> {
    /// Every bind batch taken at this boundary, in order; each is valid for `Remap::stage`. Stage, seal, enqueue
    /// and publish batch `i` before batch `i + 1`.
    pub fn binds(&self) -> &[Vec<RemapOp>] {
        &self.binds
    }

    /// Every upload taken at this boundary, ascending, one per published physical page.
    pub fn uploads(&self) -> &[Upload] {
        &self.uploads
    }

    /// Acknowledges the next `n` bind batches (published by the owner), in order.
    pub fn ack_binds(&mut self, n: usize) {
        self.binds_acked = self.binds_acked.saturating_add(n).min(self.binds.len());
    }

    /// Acknowledges the next `n` uploads (copied into the ring and recorded by the owner), in order.
    pub fn ack_uploads(&mut self, n: usize) {
        self.uploads_acked = self.uploads_acked.saturating_add(n).min(self.uploads.len());
    }
}

impl Drop for Boundary<'_> {
    fn drop(&mut self) {
        for u in &self.uploads[self.uploads_acked..] {
            self.xmem.bitmap.mark_dirty_range(u.page, u.pages);
        }
        let rest = self.binds.split_off(self.binds_acked);
        if !rest.is_empty() {
            // Nothing was queued meanwhile: the mutex was held for the whole boundary.
            self.inner.pending = Pending::rebuild(rest);
        }
    }
}

static ACTIVE: RwLock<Option<Arc<Xmem>>> = RwLock::new(None);

/// Makes `xmem` the engine the `kernelx` memory shims drive. One at a time.
pub fn install_xmem(xmem: Arc<Xmem>) -> Result<(), XmemError> {
    let mut active = ACTIVE.write().unwrap_or_else(PoisonError::into_inner);
    if active.is_some() {
        return Err(XmemError::AlreadyInstalled);
    }
    *active = Some(xmem);
    Ok(())
}

/// The installed engine, if any.
pub fn active_xmem() -> Option<Arc<Xmem>> {
    ACTIVE.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// Uninstalls the engine and returns it, so the caller can check [`Xmem::stats`] and drop it.
pub fn clear_xmem() -> Option<Arc<Xmem>> {
    ACTIVE.write().unwrap_or_else(PoisonError::into_inner).take()
}

/// Live record counts of the installed engine; `None` when none is installed.
pub fn stats() -> Option<XmemStats> {
    active_xmem().map(|x| x.stats())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmapped_placement_stays_reserved_until_heap_release() -> Result<(), XmemError> {
        const P: u64 = PAGE_SIZE;
        let x = Xmem::new(XmemConfig { window_bytes: 8 * P, lowest: 1 << 32, phys_budget: 4 * P })?;
        let placement = x.reserve_placement(2 * P)?;
        x.map_device(placement, 2 * P)?;
        x.unmap_guest(placement)?;
        assert_eq!(x.release(placement), Err(XmemError::NotPlaceholder));
        assert_eq!(x.split(placement, P), Err(XmemError::NotPlaceholder));
        assert_eq!(x.reserve(P, 0)?, placement + 2 * P);
        assert_eq!(x.coalesce(placement, 3 * P), Err(XmemError::NotPlaceholder));
        x.map_device(placement, 2 * P)?;
        x.release_placement(placement)?;
        assert_eq!(x.reserve(2 * P, 0)?, placement);
        Ok(())
    }

    /// Gate findings 9 and 10 of Stage 6D: a bounded reserve skips a free gap that starts below its lower bound and
    /// uses a later one; a publish is refused outside mapped views; and a mark never crosses from one mapping of a
    /// page into the next.
    #[test]
    fn bounded_reserve_and_publish_follow_mapped_views() -> Result<(), XmemError> {
        const P: u64 = PAGE_SIZE;
        let x = Xmem::new(XmemConfig { window_bytes: 16 * P, lowest: 1 << 32, phys_budget: 4 * P })?;
        let base = x.base();
        let (a, b) = (x.reserve(2 * P, 0)?, x.reserve(2 * P, 0)?);
        assert_eq!((a, b), (base, base + 2 * P));
        x.release(a)?;
        // The first free gap, [base, base + 2P), starts below the bound and is too short above it.
        let at = x.reserve_in(2 * P, 0, base + P, u64::MAX)?;
        assert_eq!(at, base + 4 * P);
        assert_eq!(x.reserve_in(2 * P, 0, base + P, base + 7 * P), Err(XmemError::NoSpace));
        assert_eq!(x.reserve_in(P, 0, base + 16 * P, u64::MAX), Err(XmemError::OutOfWindow));

        let phys = x.alloc_phys(2 * P)?;
        let view = MapReq { phys, offset: 0, at, bytes: 2 * P };
        assert_eq!(x.publish(at, P), Err(XmemError::NotView), "a placeholder is not publishable");
        x.map(view)?;
        x.publish(at + P, P)?;
        assert_eq!(x.publish(at + P, 2 * P), Err(XmemError::NotView), "the range runs past the view");
        x.unmap(at)?;
        assert_eq!(x.publish(at, P), Err(XmemError::NotView));
        // What a publish racing that unmap leaves behind: a mark on a page with no view.
        assert_eq!(x.bitmap().mark_dirty_range(page_at(at)?, 1), Some(false));
        x.map(view)?;
        assert!(x.boundary(64).uploads().is_empty(), "no mark crossed into the new mapping");
        x.publish(at, P)?;
        let pages: Vec<_> = x.boundary(64).uploads().iter().map(|u| (u.page, u.pages)).collect();
        assert_eq!(pages, [(page_at(at)?, 1)]);
        Ok(())
    }

    /// Spec 19 X8, the two Layer 3 findings: a DEFAULT heap (`map_device`) is admitted against the pool pages Slice 6
    /// views already took, and a heap range the guest unmapped and mapped again keeps no charge of its own: its page
    /// counts until the owner has it back, and not a boundary longer.
    #[test]
    fn pool_admission_counts_every_queued_alloc_until_the_owner_reclaims() -> Result<(), XmemError> {
        const P: u64 = PAGE_SIZE;
        let x = Xmem::new(XmemConfig { window_bytes: 16 * P, lowest: 1 << 32, phys_budget: 8 * P })?;
        // The owner applied every queued batch and now has `free` pool pages.
        let applied = |free: u64| {
            let mut b = x.boundary(64);
            b.ack_binds(b.binds().len());
            x.set_pool_free(free);
        };
        let (view, alias, heap, big) = (x.reserve(2 * P, 0)?, x.reserve(2 * P, 0)?, x.reserve(2 * P, 0)?, x.reserve(3 * P, 0)?);
        let (phys, other) = (x.alloc_phys(2 * P)?, x.alloc_phys(P)?);
        x.attach_pool(4)?;
        x.map(MapReq { phys, offset: 0, at: view, bytes: 2 * P })?;
        assert_eq!(x.map_device(big, 3 * P), Err(XmemError::OutOfPool), "the view's two queued allocs count");
        x.map_device(heap, 2 * P)?;
        x.map(MapReq { phys, offset: 0, at: alias, bytes: 2 * P })?;
        x.split(big, P)?;
        let fresh = MapReq { phys: other, offset: 0, at: big, bytes: P };
        assert_eq!(x.map_batch(&[fresh]), Err((0, XmemError::OutOfPool)), "an alias takes no pool page, a new page does");
        assert_eq!(x.stats().views, 3, "the refusals mapped nothing");
        applied(0);
        // The guest swaps the heap's device view for its own section (guest2's adopt).
        x.unmap_guest(heap)?;
        x.split(heap, P)?;
        let adopt = MapReq { phys: other, offset: 0, at: heap, bytes: P };
        assert_eq!(x.map(adopt), Err(XmemError::OutOfPool), "a queued unbind frees nothing");
        applied(0);
        assert_eq!(x.map(adopt), Err(XmemError::OutOfPool), "nor does a page still retiring behind the GPU");
        x.set_pool_free(2);
        x.map(adopt)?;
        // The heap goes: its drop unmaps whatever view is at its address. Once the owner has the pages back, a heap
        // of the whole free pool fits again.
        x.unmap(heap)?;
        applied(1);
        assert_eq!(x.map_device(big + P, 2 * P), Err(XmemError::OutOfPool));
        x.set_pool_free(2);
        x.map_device(big + P, 2 * P)?;
        x.detach_pool();
        x.map(MapReq { phys: other, offset: 0, at: big, bytes: P })
    }
}
