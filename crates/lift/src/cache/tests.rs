//! L1 cache unit tests (spec 15 §4, gate 5 check 10): key coverage, the binding codec, hit sources, and every
//! rejection reason on a planted fault, each followed by a cold lift that rewrites the entry byte for byte.

use super::*;
use std::sync::atomic::AtomicU32;

/// `s_endpgm`.
const END: u32 = 0xBF81_0000;
/// `v_mov_b32 v0, 1.0`.
const MOV: u32 = 0x7E00_02F2;

type R<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// A fresh cache root under the system temporary directory, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("biscuit-l1-test-{}-{n}", std::process::id())))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn program() -> (Vec<u32>, LiftConfig) {
    (vec![MOV, END], LiftConfig::default())
}

/// Lifts the test program into a fresh cache and returns the entry path, its bytes and the cold result.
fn seeded(root: &Scratch) -> R<(PathBuf, Vec<u8>, Arc<LiftOutput>)> {
    let (code, cfg) = program();
    let cache = L1Cache::open(&root.0)?;
    let (out, source) = cache.get_or_lift(&code, &cfg)?;
    assert_eq!(source, L1Source::Lifted);
    assert_eq!(cache.stats().write_errors, 0);
    let path = cache.path(&ShaderKey::new(&code, &cfg));
    Ok((path.clone(), fs::read(path)?, out))
}

/// Recomputes the checksum of an edited file, so a fault behind the checksum check is what gets reported.
fn reseal(file: &mut [u8]) {
    let sum = checksum(file).to_le_bytes();
    file[40..48].copy_from_slice(&sum);
}

fn put_u32(file: &mut [u8], at: usize, v: u32) {
    file[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(file: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([file[at], file[at + 1], file[at + 2], file[at + 3]])
}

#[test]
fn cache_is_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<L1Cache>();
}

/// FNV-1a 64 test vectors [A: IETF draft-eastlake-fnv].
#[test]
fn fnv1a_vectors() {
    assert_eq!(fnv(FNV_BASIS, b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv(FNV_BASIS, b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv(FNV_BASIS, b"foobar"), 0x8594_4171_f739_67e8);
}

/// Every part of the configuration and of the code changes the key.
#[test]
fn key_covers_config_and_code() {
    let (code, base) = program();
    let key = ShaderKey::new(&code, &base);
    assert_eq!(key, ShaderKey::new(&code, &base));
    assert_eq!(key.hash, fnv(FNV_BASIS, &key.bytes));
    assert!(key.bytes.starts_with(b"IBK1"));
    let edits: [fn(&mut LiftConfig); 16] = [
        |c| c.stage = Stage::Fragment,
        |c| c.wave = MaskWidth::Wave64,
        |c| c.strategy = WaveStrategy::Native64,
        |c| c.float.denorm16 = 0,
        |c| c.host.shader_fma_f32 = true,
        |c| c.push.window_offset = Some(200),
        |c| c.abi.sgprs.push(UserSgprBinding { sgpr: 3, source: SgprSource::Const(7) }),
        |c| c.abi.vgprs.push(UserVgprBinding { vgpr: 1, source: VgprSource::FragCoord { axis: 2 } }),
        |c| c.local_size[1] = 2,
        |c| c.fast_ftz = true,
        |c| c.mesh.max_vertices = 3,
        |c| c.image_types.push((DescSource::Push { offset: 4 }, ImageSampledType::Sint)),
        |c| c.target.float16 = true,
        |c| c.io.links.push(ParamLink { attr: 1, slot: 2, flat: true }),
        |c| c.io.pos[1] = PosSlot::ClipCull { first: 4 },
        |c| c.tables.push(DescTable { bank: 1, offset: 0, stride: 32, len: 4 }),
    ];
    let mut seen = vec![key.bytes.clone()];
    for (i, edit) in edits.iter().enumerate() {
        let mut c = base.clone();
        edit(&mut c);
        let k = ShaderKey::new(&code, &c);
        assert!(!seen.contains(&k.bytes), "edit {i} does not reach the key");
        seen.push(k.bytes);
    }
    assert_ne!(ShaderKey::new(&[END], &base).bytes, key.bytes);
    assert_ne!(ShaderKey::new(&[MOV, MOV, END], &base).bytes, key.bytes);
}

/// The binding codec round-trips every variant and refuses truncation, bad tags and trailing bytes.
#[test]
fn binding_round_trip() {
    let sources = [
        DescSource::Bank { bank: 1, offset: 64 },
        DescSource::Push { offset: 8 },
        DescSource::BankBase { bank: 2 },
        DescSource::DynamicBank { bank: 3 },
        DescSource::WindowRelative,
    ];
    let images = DIMS
        .iter()
        .zip(KINDS.iter().cycle())
        .zip(sources.iter().cycle())
        .map(|((dim, kind), source)| ImageBinding { binding: 7, source: *source, dim: *dim, kind: *kind, count: 8, stride: 32 })
        .collect();
    let desc = BindingDesc {
        push: vec![PushField { offset: 16, bytes: 8 }, PushField { offset: 64, bytes: 4 }],
        banks: vec![
            BankBinding { bank: 0, binding: None, push_offset: Some(16) },
            BankBinding { bank: 1, binding: Some(1), push_offset: None },
        ],
        buffers: sources.iter().map(|s| BufferBinding { binding: 2, source: *s, writable: true, atomic: false }).collect(),
        images,
        samplers: vec![SamplerBinding { binding: 9, source: sources[0], count: 4, stride: 16 }],
        bda: sources.iter().map(|s| BdaRange { source: *s, writable: false, atomic: true }).collect(),
        lds_bytes: 256,
        local_size: [64, 1, 1],
        required_subgroup_size: Some(32),
        full_subgroups: true,
        float: FloatModes { denorm_preserve: true, host_divergent: true, denorm_preserve16: true, ..FloatModes::default() },
    };
    let mut e = Enc::default();
    enc_binding(&mut e, &desc);
    let mut d = Dec { b: &e.0 };
    assert_eq!(dec_binding(&mut d), Some(desc));
    assert!(d.b.is_empty());
    for cut in 0..e.0.len() {
        assert_eq!(dec_binding(&mut Dec { b: &e.0[..cut] }), None, "truncated at {cut}");
    }
    // A list count larger than the remaining input is refused before anything is reserved.
    assert_eq!(dec_binding(&mut Dec { b: &[0xFF, 0xFF, 0xFF, 0xFF, 0] }), None);
}

/// Cold lift, then memory, then (from a second cache on the same directory) disk; the three results are equal and a
/// cold lift into another directory writes the identical file.
#[test]
fn sources_and_determinism() -> R {
    let (code, cfg) = program();
    let root = Scratch::new();
    let (path, file, cold) = seeded(&root)?;
    assert_eq!(*cold, crate::lift_program(&code, &cfg)?);
    let first = L1Cache::open(&root.0)?;
    let key = ShaderKey::new(&code, &cfg);
    assert_eq!(first.get(&key).as_deref(), Some(&*cold));
    let (again, source) = first.get_or_lift(&code, &cfg)?;
    assert_eq!((source, &*again), (L1Source::Memory, &*cold));
    let stats = first.stats();
    assert_eq!((stats.disk, stats.memory, stats.lifted, stats.rejects), (1, 1, 0, [0; 10]));
    assert_eq!((stats.hits(L1Source::Disk), stats.hits(L1Source::Memory)), (1, 1));
    // A miss is not a rejection, and a lift error is returned, not cached.
    assert_eq!(first.get(&ShaderKey::new(&[END], &cfg)), None);
    assert!(first.get_or_lift(&[0xFFFF_FFFF], &cfg).is_err());
    assert_eq!(first.stats().rejects, [0; 10]);
    let other = Scratch::new();
    let (other_path, other_file, _) = seeded(&other)?;
    assert_eq!(path.file_name(), other_path.file_name());
    assert_eq!(file, other_file, "two cold lifts must write identical bytes");
    assert_eq!(decode_file(&file, &key).as_ref(), Ok(&*cold));
    // No temporary file is left behind.
    let leftovers = fs::read_dir(path.parent().unwrap_or(&root.0))?.filter_map(Result::ok).count();
    assert_eq!(leftovers, 1);
    Ok(())
}

/// Every planted fault is rejected with its reason, falls back to a cold lift equal to the original result, and
/// leaves a valid entry behind.
#[test]
fn faults_are_rejected() -> R {
    let (code, cfg) = program();
    let key = ShaderKey::new(&code, &cfg);
    let key_len = key.bytes.len();
    let spirv_at = HEADER + key_len;
    type Fault = (&'static str, L1Reject, fn(&mut Vec<u8>, usize));
    let faults: [Fault; 14] = [
        ("truncated header", L1Reject::Size, |f, _| f.truncate(20)),
        ("empty file", L1Reject::Size, |f, _| f.clear()),
        ("truncated payload", L1Reject::Layout, |f, _| f.truncate(f.len() - 1)),
        ("bit flip in the SPIR-V", L1Reject::Checksum, |f, at| f[at + 9] ^= 0x10),
        ("bit flip in the checksum", L1Reject::Checksum, |f, _| f[41] ^= 1),
        ("wrong magic", L1Reject::Magic, |f, _| f[3] = b'2'),
        ("wrong format", L1Reject::Format, |f, _| put_u32(f, 8, 2)),
        ("wrong isa schema", L1Reject::Schema, |f, _| f[12] = f[12].wrapping_add(1)),
        ("wrong lift schema", L1Reject::Schema, |f, _| f[14] = f[14].wrapping_add(1)),
        ("layout mismatch", L1Reject::Layout, |f, _| {
            let words = get_u32(f, 28);
            put_u32(f, 28, words + 1);
            reseal(f);
        }),
        ("length overflow", L1Reject::Layout, |f, _| {
            put_u32(f, 28, u32::MAX);
            put_u32(f, 32, u32::MAX);
            reseal(f);
        }),
        ("bad binding tag", L1Reject::Binding, |f, _| {
            // The last byte is a `FloatModes` flag: 2 is not a boolean.
            let last = f.len() - 1;
            f[last] = 2;
            reseal(f);
        }),
        ("trailing binding bytes", L1Reject::Binding, |f, _| {
            f.push(0);
            let len = get_u32(f, 32);
            put_u32(f, 32, len + 1);
            reseal(f);
        }),
        ("bad SPIR-V magic", L1Reject::Spirv, |f, at| {
            f[at] ^= 0xFF;
            reseal(f);
        }),
    ];
    for (name, reason, plant) in faults {
        let root = Scratch::new();
        let (path, good, cold) = seeded(&root)?;
        let mut bad = good.clone();
        plant(&mut bad, spirv_at);
        assert_ne!(bad, good, "{name}: the fault changed nothing");
        assert_eq!(decode_file(&bad, &key).err(), Some(reason), "{name}");
        fs::write(&path, &bad)?;
        let cache = L1Cache::open(&root.0)?;
        assert_eq!(cache.get(&key), None, "{name}");
        let (out, source) = cache.get_or_lift(&code, &cfg)?;
        assert_eq!((source, &*out), (L1Source::Lifted, &*cold), "{name}");
        let stats = cache.stats();
        assert_eq!((stats.rejected(reason), stats.rejects.iter().sum::<u64>()), (2, 2), "{name}: {stats:?}");
        assert_eq!(fs::read(&path)?, good, "{name}: the cold lift must rewrite the entry byte for byte");
        let (_, source) = L1Cache::open(&root.0)?.get_or_lift(&code, &cfg)?;
        assert_eq!(source, L1Source::Disk, "{name}");
    }
    Ok(())
}

/// A valid file under another key's name (a hash collision, or a misplaced file) is a miss, never that shader.
#[test]
fn foreign_key_is_rejected() -> R {
    let (code, cfg) = program();
    let root = Scratch::new();
    let (path, good, _) = seeded(&root)?;
    let other_code = [MOV, MOV, END];
    let other = ShaderKey::new(&other_code, &cfg);
    assert_eq!(decode_file(&good, &other).err(), Some(L1Reject::Key));
    let cache = L1Cache::open(&root.0)?;
    fs::write(cache.path(&other), &good)?;
    assert_eq!(cache.get(&other), None);
    assert_eq!(cache.stats().rejected(L1Reject::Key), 1);
    let (out, source) = cache.get_or_lift(&other_code, &cfg)?;
    assert_eq!(source, L1Source::Lifted);
    assert_eq!(*out, crate::lift_program(&other_code, &cfg)?);
    // The same key hash stored with different key bytes is also a key mismatch, not a hit.
    let mut forged = good.clone();
    forged[HEADER + 5] ^= 1;
    reseal(&mut forged);
    assert_eq!(decode_file(&forged, &ShaderKey::new(&code, &cfg)).err(), Some(L1Reject::Key));
    assert_eq!(fs::read(&path)?, good);
    Ok(())
}

/// An unreadable entry (here a directory with the entry's name) counts as an I/O rejection and a write error; the
/// lift still succeeds.
#[test]
fn io_errors_are_counted() -> R {
    let (code, cfg) = program();
    let root = Scratch::new();
    let cache = L1Cache::open(&root.0)?;
    fs::create_dir_all(cache.path(&ShaderKey::new(&code, &cfg)))?;
    let (out, source) = cache.get_or_lift(&code, &cfg)?;
    assert_eq!((source, &*out), (L1Source::Lifted, &crate::lift_program(&code, &cfg)?));
    let stats = cache.stats();
    assert_eq!((stats.rejected(L1Reject::Io), stats.write_errors), (1, 1), "{stats:?}");
    assert_eq!(cache.get_or_lift(&code, &cfg)?.1, L1Source::Memory);
    Ok(())
}
