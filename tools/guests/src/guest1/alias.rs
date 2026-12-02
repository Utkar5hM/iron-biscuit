//! `MODE_ALIAS` (spec 17 §7.2): aliasing through the documented Win32 placeholder calls of `kernelx` (K1) only.
//!
//! Phase 0 (`PHASE_SETUP`): one 4 MiB and one 64 KiB physical allocation, each mapped at two guest addresses
//! (alias A and alias B); a deterministic pattern written through A and read back through B byte for byte; a
//! subrange of B remapped onto a second allocation and proved isolated from A; B coalesced and mapped as one 4 MiB view
//! again; then `host.publish` of chosen pages of A. Phase 1 (`PHASE_MUTATE`): pages written through B, some
//! published through B (one page twice, one page never). Phase 2 (`PHASE_TEARDOWN`): everything unmapped, released
//! and closed. The mappings stay alive between the phases so the harness can drive the GPU half meanwhile.

use crate::api::*;
use crate::{check, publish};
use biscuit_guests::*;
use core::ffi::c_void;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst};

const IDS: u32 = 40_000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READWRITE: u32 = 0x04;
const SEC_COMMIT: u32 = 0x800_0000;
const INVALID_HANDLE_VALUE: isize = -1;
const ADDRESS_REQUIREMENTS: u64 = 1;

/// Alias A and B of the big view, a and b of the small one; the three physical allocations.
static A: AtomicU64 = AtomicU64::new(0);
static B: AtomicU64 = AtomicU64::new(0);
static SA: AtomicU64 = AtomicU64::new(0);
static SB: AtomicU64 = AtomicU64::new(0);
static P_BIG: AtomicUsize = AtomicUsize::new(0);
static P_SMALL: AtomicUsize = AtomicUsize::new(0);
static P_REMAP: AtomicUsize = AtomicUsize::new(0);

fn ptr(addr: u64) -> *mut c_void {
    addr as usize as *mut c_void
}

fn section(bytes: u64) -> *mut c_void {
    let h = CreateFileMappingW(INVALID_HANDLE_VALUE, core::ptr::null(), PAGE_READWRITE | SEC_COMMIT, (bytes >> 32) as u32, bytes as u32, core::ptr::null());
    check!(!h.is_null());
    h
}

/// A placeholder of `bytes` at a multiple of `align` (0: the default 64 KiB), through `VirtualAlloc2`.
fn placeholder(bytes: u64, align: u64) -> u64 {
    let mut req = AddressRequirements { lowest: null_mut(), highest: null_mut(), alignment: align as usize };
    let mut param = ExtParam { kind: ADDRESS_REQUIREMENTS, pointer: core::ptr::from_mut(&mut req).cast() };
    let (params, count) = if align == 0 { (null_mut(), 0) } else { (&raw mut param, 1) };
    let at = VirtualAlloc2(null_mut(), null_mut(), bytes as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, params, count);
    check!(!at.is_null() && (align == 0 || at as u64 % align == 0));
    at as u64
}

/// Maps `bytes` of `phys` from `offset` over the placeholder that starts at `at`.
fn map(phys: *mut c_void, offset: u64, at: u64, bytes: u64) -> bool {
    let got = MapViewOfFile3(phys, null_mut(), ptr(at), offset, bytes as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, null_mut(), 0);
    let ok = got as u64 == at;
    check!(ok);
    ok
}

fn unmap(at: u64) {
    check!(UnmapViewOfFile2(null_mut(), ptr(at), MEM_PRESERVE_PLACEHOLDER) != 0);
}

/// Writes `words` pattern words (`pattern(first + i, seed)`) at `at`.
fn fill(at: u64, words: u64, first: u64, seed: u64) {
    let p = at as usize as *mut u64;
    for i in 0..words {
        // SAFETY: `at` is inside a mapped read-write view of at least `words` words (callers pass their own view).
        unsafe { p.add(i as usize).write(pattern(first + i, seed)) };
    }
}

/// Whether `words` words at `at` hold `pattern(first + i, seed)`.
fn holds(at: u64, words: u64, first: u64, seed: u64) -> bool {
    let p = at as usize as *const u64;
    // SAFETY: `at` is inside a mapped view of at least `words` words.
    (0..words).all(|i| unsafe { p.add(i as usize).read() } == pattern(first + i, seed))
}

fn all_zero(at: u64, words: u64) -> bool {
    let p = at as usize as *const u64;
    // SAFETY: `at` is inside a mapped view of at least `words` words.
    (0..words).all(|i| unsafe { p.add(i as usize).read() } == 0)
}

/// Whether two mapped ranges hold the same bytes.
fn same(x: u64, y: u64, words: u64) -> bool {
    let (p, q) = (x as usize as *const u64, y as usize as *const u64);
    // SAFETY: both ranges are inside mapped views of at least `words` words.
    (0..words).all(|i| unsafe { p.add(i as usize).read() == q.add(i as usize).read() })
}

const BIG_WORDS: u64 = BIG / 8;
const PAGE_WORDS: u64 = PAGE / 8;
const REMAP_WORDS: u64 = REMAP / 8;

fn setup() {
    let (p_big, p_small, p_remap) = (section(BIG), section(SMALL), section(REMAP));
    P_BIG.store(p_big as usize, SeqCst);
    P_SMALL.store(p_small as usize, SeqCst);
    P_REMAP.store(p_remap as usize, SeqCst);
    let (a, b) = (placeholder(BIG, BIG), placeholder(BIG, BIG));
    let (sa, sb) = (placeholder(SMALL, 0), placeholder(SMALL, 0));
    check!(a != b && sa != sb && a != sa && b != sb);
    A.store(a, SeqCst);
    B.store(b, SeqCst);
    SA.store(sa, SeqCst);
    SB.store(sb, SeqCst);
    if !(map(p_big, 0, a, BIG) && map(p_big, 0, b, BIG) && map(p_small, 0, sa, SMALL) && map(p_small, 0, sb, SMALL)) {
        return;
    }
    crate::note(KEY_BIG, a, b);
    crate::note(KEY_SMALL, sa, sb);

    // 64 KiB and 4 MiB: a write through the first alias is read through the second, byte for byte.
    check!(all_zero(a, BIG_WORDS) && all_zero(b, BIG_WORDS));
    fill(a, BIG_WORDS, 0, SEED_A);
    check!(holds(b, BIG_WORDS, 0, SEED_A) && same(a, b, BIG_WORDS));
    fill(sa, PAGE_WORDS, 0, SEED_SMALL);
    check!(holds(sb, PAGE_WORDS, 0, SEED_SMALL));

    remap_subrange(p_big, p_remap, a, b);

    // Everything the harness will see through the GPU half is published here: runs of pages of A, one page of the
    // small view. Every other written page stays unpublished.
    for (first, pages) in PUBLISH_A {
        check!(publish(a + u64::from(first) * PAGE, u64::from(pages) * PAGE));
    }
    check!(publish(sa, SMALL));
}

/// Unmaps B, splits a 1 MiB subrange out of it and maps that subrange (and nothing else) onto the second
/// allocation: B differs from A only there, and a write there never reaches A. Then B is coalesced and mapped as one
/// 4 MiB view of the first allocation again.
fn remap_subrange(p_big: *mut c_void, p_remap: *mut c_void, a: u64, b: u64) {
    unmap(b);
    check!(VirtualFree(ptr(b + REMAP_AT), REMAP as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0);
    let tail = REMAP_AT + REMAP;
    let mapped = map(p_big, 0, b, REMAP_AT) && map(p_remap, 0, b + REMAP_AT, REMAP) && map(p_big, tail, b + tail, BIG - tail);
    if !mapped {
        return;
    }
    let at_words = REMAP_AT / 8;
    check!(same(a, b, at_words));
    check!(same(a + tail, b + tail, (BIG - tail) / 8));
    check!(all_zero(b + REMAP_AT, REMAP_WORDS));
    fill(b + REMAP_AT, REMAP_WORDS, at_words, SEED_REMAP);
    check!(holds(b + REMAP_AT, REMAP_WORDS, at_words, SEED_REMAP));
    check!(holds(a + REMAP_AT, REMAP_WORDS, at_words, SEED_A)); // isolated: A still holds its own bytes

    unmap(b);
    unmap(b + REMAP_AT);
    unmap(b + tail);
    check!(VirtualFree(ptr(b), BIG as usize, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0);
    if map(p_big, 0, b, BIG) {
        check!(same(a, b, BIG_WORDS) && holds(b, BIG_WORDS, 0, SEED_A));
    }
}

fn mutate() {
    let (a, b) = (A.load(SeqCst), B.load(SeqCst));
    let pages = PUBLISH_B.iter().flat_map(|&(first, n)| first..first + n).chain([UNPUBLISHED_PAGE]);
    for page in pages {
        fill(b + u64::from(page) * PAGE, PAGE_WORDS, u64::from(page) * PAGE_WORDS, SEED_B);
    }
    for (first, pages) in PUBLISH_B {
        check!(publish(b + u64::from(first) * PAGE, u64::from(pages) * PAGE));
    }
    // The same physical pages are visible through A.
    let seen = |page: u32| holds(a + u64::from(page) * PAGE, PAGE_WORDS, u64::from(page) * PAGE_WORDS, SEED_B);
    check!(seen(3) && seen(4) && seen(40) && seen(UNPUBLISHED_PAGE));
    check!(holds(a + 5 * PAGE, PAGE_WORDS, 5 * PAGE_WORDS, SEED_A));
}

fn teardown() {
    let (a, b, sa, sb) = (A.load(SeqCst), B.load(SeqCst), SA.load(SeqCst), SB.load(SeqCst));
    for at in [a, b, sa, sb] {
        unmap(at);
        check!(VirtualFree(ptr(at), 0, MEM_RELEASE) != 0);
    }
    for h in [&P_BIG, &P_SMALL, &P_REMAP] {
        check!(CloseHandle(h.swap(0, SeqCst) as *mut c_void) != 0);
    }
}

pub fn run(h: &HostTable) {
    match h.phase {
        PHASE_SETUP => setup(),
        PHASE_MUTATE => mutate(),
        PHASE_TEARDOWN => teardown(),
        _ => check!(false),
    }
}
