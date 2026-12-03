//! The fixture ABI between the guest executables and their harnesses (spec 17 §7).
//!
//! The harness passes the guest one [`HostTable`] as the only argument of its entry point, so a guest needs no
//! harness-only import: every import of `guest1` is a real `kernelx`, `xgameruntime`, `gameinput` or `xaudio2_9` name
//! and `biscuit-inspect --deny-trap` passes on it. Plain data only: `no_std`, no unsafe.
//!
//! The executables themselves are built from `bins/` (a nested workspace with `panic = "abort"`) by `build.rs`;
//! [`GUEST1_EXE`] and [`GUEST1_TRAP_EXE`] are their paths (empty inside that nested build and off Windows MSVC).

#![no_std]

pub mod slice7;
pub mod slice8;

/// Path of the built `guest3.exe` (Slice 8, spec 21 §8).
pub const GUEST3_EXE: &str = env!("BISCUIT_GUEST3_EXE");

/// Path of the built `guest2.exe` (Slice 7, spec 19 §7).
pub const GUEST2_EXE: &str = env!("BISCUIT_GUEST2_EXE");

/// Path of the built `guest1.exe`.
pub const GUEST1_EXE: &str = env!("BISCUIT_GUEST1_EXE");
/// Path of the built `guest1-trap.exe`.
pub const GUEST1_TRAP_EXE: &str = env!("BISCUIT_GUEST1_TRAP_EXE");

/// `HostTable::mode`: boot every service of spec 17 §7.1.
pub const MODE_SERVICES: u32 = 0;
/// `HostTable::mode`: the aliasing scenario of spec 17 §7.2, in the phases below.
pub const MODE_ALIAS: u32 = 1;
/// `HostTable::mode`: the one planted dynamic miss (`GetProcAddress` of `xgameruntime.dll!NonExistentExport`), which
/// counts exactly one loader probe. Never part of a clean boot, so clean boots report 0 probes (spec 17 §8).
pub const MODE_PROBE: u32 = 2;

/// Aliasing phase 0: allocate, map both aliases, write through A, verify through B, remap, publish set 1.
pub const PHASE_SETUP: u32 = 0;
/// Aliasing phase 1: write through B, publish set 2 (one written page stays unpublished).
pub const PHASE_MUTATE: u32 = 1;
/// Aliasing phase 2: unmap, release and close everything.
pub const PHASE_TEARDOWN: u32 = 2;

/// `HostTable::save_mode`: write, read back, delete the blob and the container.
pub const SAVE_NORMAL: u32 = 0;
/// `HostTable::save_mode`: write and commit, leave the container on disk (first boot of the persistence check).
pub const SAVE_WRITE_ONLY: u32 = 1;
/// `HostTable::save_mode`: read the blobs a previous boot committed, then delete the container.
pub const SAVE_READ_ONLY: u32 = 2;

/// Size of one guest page of the aliasing engine.
pub const PAGE: u64 = 0x1_0000;
/// The big view: 4 MiB, 64 pages.
pub const BIG: u64 = 4 << 20;
/// The small view: one page.
pub const SMALL: u64 = PAGE;
/// The second physical allocation (the remap target) and the size of the remapped subrange.
pub const REMAP: u64 = 1 << 20;
/// Offset of the remapped subrange inside the big view.
pub const REMAP_AT: u64 = 1 << 20;

/// Pages of the big view published in phase 0 (through alias A): runs `[2, 4)`, `[17]` and `[63]`.
pub const PUBLISH_A: [(u32, u32); 3] = [(2, 2), (17, 1), (63, 1)];
/// Pages of the big view published in phase 1 (through alias B): runs `[3, 5)` and `[40]`. Page 3 is published twice.
pub const PUBLISH_B: [(u32, u32); 2] = [(3, 2), (40, 1)];
/// A page the guest writes in phase 1 and never publishes.
pub const UNPUBLISHED_PAGE: u32 = 50;
/// Seed of the pattern written through A (phase 0, whole big view).
pub const SEED_A: u64 = 0x0A11_A500_0000_0001;
/// Seed of the pattern written through the small alias.
pub const SEED_SMALL: u64 = 0x5A11_0000_0000_0002;
/// Seed of the pattern written into the remapped subrange.
pub const SEED_REMAP: u64 = 0x2E3A_9000_0000_0003;
/// Seed of the pattern written through B in phase 1.
pub const SEED_B: u64 = 0x0B22_B000_0000_0004;

/// `HostTable::note` keys below this value are deterministic across boots (they enter the digest); addresses are not.
pub const KEY_ADDRESS_BASE: u32 = 0x1000;
/// Result of a phase: `a` = first failing check (a source line, 0 = none), `b` = checks run.
pub const KEY_RESULT: u32 = 1;
/// TLS callbacks seen on the primary thread: `a` = process attach count, `b` = attach saw the template intact.
pub const KEY_TLS_PRIMARY: u32 = 2;
/// The `CreateThread` worker: `a` = thread attach callbacks run for it, `b` = detach callbacks run for it.
pub const KEY_TLS_WORKER: u32 = 3;
/// `DLL_PROCESS_DETACH` reached the guest: `a` = 1.
pub const KEY_TLS_PROCESS_DETACH: u32 = 4;
/// Exception raised three frames deep and caught: `a` = handler hits, `b` = exception code seen.
pub const KEY_SEH: u32 = 5;
/// Address of a guest function (`a`): the host checks `RtlLookupFunctionEntry` after unload.
pub const KEY_CODE_ADDR: u32 = KEY_ADDRESS_BASE;
/// The image base the guest saw in its TLS process-attach callback (`a`).
pub const KEY_IMAGE_BASE: u32 = KEY_ADDRESS_BASE + 1;
/// Alias A and alias B of the big view (`a`, `b`).
pub const KEY_BIG: u32 = KEY_ADDRESS_BASE + 2;
/// Alias a and alias b of the small view (`a`, `b`).
pub const KEY_SMALL: u32 = KEY_ADDRESS_BASE + 3;

/// `XSystemGetDeviceType` (`Pc`).
pub const EXPECT_DEVICE_TYPE: u32 = 1;
/// `XSystemAnalyticsInfo::osVersion`.
pub const EXPECT_OS_VERSION: u64 = 0x0001_0002_0003_0004;
/// `XSystemAnalyticsInfo::hostingOsVersion`.
pub const EXPECT_HOSTING_VERSION: u64 = 0x0005_0006_0007_0008;
/// `XSystemRuntimeInfo::runtimeVersion`.
pub const EXPECT_RUNTIME_VERSION: u64 = 0x0010_0011_0012_0013;
/// `XSystemRuntimeInfo::availableVersion`.
pub const EXPECT_AVAILABLE_VERSION: u64 = 0x0020_0021_0022_0023;
/// `XUserGetId`.
pub const EXPECT_USER_ID: u64 = 0x0123_4567_89AB_CDEF;
/// `XUserGetLocalId`.
pub const EXPECT_LOCAL_ID: u64 = 0x1111_2222_3333_4444;
/// `XUserGetGamertag`.
pub const EXPECT_GAMERTAG: &str = "BiscuitTag";
/// `XSystemAnalyticsInfo::family`.
pub const EXPECT_FAMILY: &str = "Windows";
/// `XSystemAnalyticsInfo::form`.
pub const EXPECT_FORM: &str = "Desktop";

/// The four raw arguments `guest1-trap` passes to the import nobody implements.
pub const TRAP_ARGS: [u64; 4] = [0x1111_2222_3333_4444, 0x5555_6666_7777_8888, 0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0001];
/// Import name of `guest1-trap` (the DLL is `xgameruntime.dll`).
pub const TRAP_EXPORT: &str = "XSystemGetConsoleId";

/// The pattern word `i` of a seeded buffer (a SplitMix64 finalizer: every word differs, nothing is guessable).
pub const fn pattern(i: u64, seed: u64) -> u64 {
    let mut x = i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// What the guest passes to its entry point. Layout is the fixture ABI; both sides are built from this file.
#[repr(C)]
pub struct HostTable {
    /// `size_of::<HostTable>()` (the guest refuses a table of another size).
    pub size: u32,
    /// `MODE_SERVICES`, `MODE_ALIAS` or `MODE_PROBE`.
    pub mode: u32,
    /// Aliasing phase.
    pub phase: u32,
    /// `SAVE_NORMAL`, `SAVE_WRITE_ONLY` or `SAVE_READ_ONLY`.
    pub save_mode: u32,
    /// Declares `[addr, addr + bytes)` CPU-written and to be made GPU-visible at the next boundary (0 = accepted).
    pub publish: unsafe extern "system" fn(addr: u64, bytes: u64) -> u32,
    /// Reports one observation (`KEY_*`).
    pub note: unsafe extern "system" fn(key: u32, a: u64, b: u64),
}

/// The entry point of a guest: its PE entry, called by the harness after `process_attach`.
pub type GuestEntry = unsafe extern "system" fn(host: *const HostTable) -> u32;
