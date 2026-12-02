//! L1 and L2 corruption faults (Gate 5 check 10, spec 15 §4 and §6). Each fault is written over a valid cache file, a fresh
//! cache is opened on it, and the harness asserts: the file is rejected with exactly the expected reason (and no other),
//! the cold fallback is correct (L1: SPIR-V and bindings equal to the baseline lift; L2: a valid pipeline), the entry is
//! rewritten so the next open is a hit, and nothing panicked. The faults live in their own directory under the cache
//! directory, so the real L1 and L2 files of a run are never touched.

use crate::Res;
use crate::gfx::{self, COLOR};
use crate::shaders;
use biscuit_gpu::l2::{decode_l2, encode_l2, l2_path};
use biscuit_gpu::{BlendState, Device, DeviceIdentity, GraphicsDesc, L2Reject, L2Status, PipelineCompiler, PipelineState};
use biscuit_lift::{L1Cache, L1Reject, L1Source, ShaderKey, lift_program};
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

/// L1 header: `key_len` field offset and the first byte after the header.
const L1_KEY_LEN_AT: usize = 24;
const L1_HEADER: usize = 48;
/// L2 header bytes.
const L2_HEADER: usize = 56;

#[derive(Clone, Copy, Debug)]
enum L1Fault {
    TruncatedHalf,
    TruncatedHeader,
    BitFlip,
    WrongMagic,
    WrongFormat,
    WrongSchema,
    ForeignKey,
}

const L1_FAULTS: [(L1Fault, L1Reject); 7] = [
    (L1Fault::TruncatedHalf, L1Reject::Layout),
    (L1Fault::TruncatedHeader, L1Reject::Size),
    (L1Fault::BitFlip, L1Reject::Checksum),
    (L1Fault::WrongMagic, L1Reject::Magic),
    (L1Fault::WrongFormat, L1Reject::Format),
    (L1Fault::WrongSchema, L1Reject::Schema),
    (L1Fault::ForeignKey, L1Reject::Key),
];

fn put(b: &mut [u8], at: usize, bytes: &[u8]) {
    if let Some(dst) = b.get_mut(at..at + bytes.len()) {
        dst.copy_from_slice(bytes);
    }
}

fn flip(b: &mut [u8], at: usize) {
    let at = at.min(b.len().saturating_sub(1));
    if let Some(x) = b.get_mut(at) {
        *x ^= 0x40;
    }
}

/// `orig` (a valid entry of the key under test) with `fault` applied; `foreign` is a valid entry of another key.
fn mutate_l1(fault: L1Fault, orig: &[u8], foreign: &[u8]) -> Vec<u8> {
    let mut b = orig.to_vec();
    let key_len = orig.get(L1_KEY_LEN_AT..L1_KEY_LEN_AT + 4).and_then(|s| s.try_into().ok()).map_or(0, u32::from_le_bytes) as usize;
    match fault {
        L1Fault::TruncatedHalf => b.truncate(orig.len() / 2),
        L1Fault::TruncatedHeader => b.truncate(20),
        // A byte inside the SPIR-V words: every length field still adds up, only the checksum differs.
        L1Fault::BitFlip => flip(&mut b, L1_HEADER + key_len + 8),
        L1Fault::WrongMagic => flip(&mut b, 0),
        L1Fault::WrongFormat => put(&mut b, 8, &2u32.to_le_bytes()),
        L1Fault::WrongSchema => {
            let isa = orig.get(12..14).and_then(|s| s.try_into().ok()).map_or(0, u16::from_le_bytes);
            put(&mut b, 12, &isa.wrapping_add(1).to_le_bytes());
        }
        L1Fault::ForeignKey => b = foreign.to_vec(),
    }
    b
}

/// One L1 fault: the verdict line and whether it passed.
fn l1_case(dir: &Path, path: &Path, bytes: &[u8], code: &[u32], cfg: &biscuit_lift::LiftConfig, want: L1Reject, base: &biscuit_lift::LiftOutput) -> Res<(String, bool)> {
    fs::write(path, bytes)?;
    let cache = L1Cache::open(dir)?;
    let (out, source) = cache.get_or_lift(code, cfg)?;
    let st = cache.stats();
    let only = st.rejected(want) == 1 && st.rejects.iter().sum::<u64>() == 1;
    let cold = source == L1Source::Lifted && *out == *base;
    // The cold lift rewrote the entry: a fresh cache now serves it from disk with no reject.
    let reopened = L1Cache::open(dir)?;
    let (again, source2) = reopened.get_or_lift(code, cfg)?;
    let rewritten = source2 == L1Source::Disk && *again == *base && reopened.stats().rejects.iter().sum::<u64>() == 0;
    let line = format!("rejected {}x as {want:?} only={only}, cold lift byte-equal={cold}, entry rewritten={rewritten}", st.rejected(want));
    Ok((line, only && cold && rewritten))
}

fn l1_faults(cfg: &biscuit_lift::LiftConfig, dir: &Path) -> Res<bool> {
    let (code, other) = (shaders::vertex(0), shaders::vertex(1));
    let (key, fkey) = (ShaderKey::new(&code, cfg), ShaderKey::new(&other, cfg));
    let entry = |k: &ShaderKey| dir.join("l1").join(format!("{:016x}.l1", k.hash));
    let seed = L1Cache::open(dir)?;
    let (base, source) = seed.get_or_lift(&code, cfg)?;
    seed.get_or_lift(&other, cfg)?;
    let (orig, foreign) = (fs::read(entry(&key))?, fs::read(entry(&fkey))?);
    println!("l1-faults: baseline lift source {source:?}, entry {} bytes, spirv {} words", orig.len(), base.spirv.len());
    let mut all = source == L1Source::Lifted;
    for (fault, want) in L1_FAULTS {
        let bytes = mutate_l1(fault, &orig, &foreign);
        let run = catch_unwind(AssertUnwindSafe(|| l1_case(dir, &entry(&key), &bytes, &code, cfg, want, &base)));
        let (line, ok) = match run {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => (format!("error: {e}"), false),
            Err(_) => ("PANIC".to_string(), false),
        };
        println!("l1-fault {fault:?}: {line} -> {}", if ok { "PASS" } else { "FAIL" });
        all &= ok;
    }
    Ok(all)
}

/// Compiles the base pipeline on a one-worker compiler over `dir`; the L2 load status, whether it is `Ready`, and the
/// compile counters. Shutdown saves the L2 file, so a faulty file is replaced by a valid one.
fn compile_once(dev: &Device, dir: &Path, vs: &[u32], fs_words: &[u32]) -> Res<(L2Status, bool)> {
    let compiler = PipelineCompiler::new(dev, Some(dir), 1)?;
    let (v, f) = (compiler.shader(vs)?, compiler.shader(fs_words)?);
    let id = compiler.request(&GraphicsDesc::new(v, f).color(COLOR, BlendState::REPLACE))?;
    let ready = matches!(compiler.wait(id), PipelineState::Ready(_));
    let status = compiler.stats().l2;
    // SAFETY: the pipeline was never used by GPU work.
    unsafe { compiler.shutdown() }?;
    Ok((status, ready))
}

#[derive(Clone, Copy, Debug)]
enum L2Fault {
    BitFlip,
    Truncated,
    TruncatedHeader,
    OtherVendor,
    OtherDevice,
    OtherUuid,
    OtherDriver,
}

const L2_FAULTS: [(L2Fault, L2Reject); 7] = [
    (L2Fault::BitFlip, L2Reject::Checksum),
    (L2Fault::Truncated, L2Reject::Size),
    (L2Fault::TruncatedHeader, L2Reject::Size),
    (L2Fault::OtherVendor, L2Reject::Identity),
    (L2Fault::OtherDevice, L2Reject::Identity),
    (L2Fault::OtherUuid, L2Reject::Identity),
    (L2Fault::OtherDriver, L2Reject::Identity),
];

/// The file bytes of `fault` over the valid file `orig` of device `id`.
fn mutate_l2(fault: L2Fault, orig: &[u8], id: &DeviceIdentity) -> Vec<u8> {
    let payload = orig.get(L2_HEADER..).unwrap_or(&[]);
    let other = |f: &dyn Fn(&mut DeviceIdentity)| {
        let mut i = *id;
        f(&mut i);
        encode_l2(&i, payload)
    };
    match fault {
        L2Fault::BitFlip => {
            let mut b = orig.to_vec();
            flip(&mut b, L2_HEADER + 40);
            b
        }
        L2Fault::Truncated => orig.get(..orig.len().saturating_sub(1)).unwrap_or(orig).to_vec(),
        L2Fault::TruncatedHeader => orig.get(..40).unwrap_or(orig).to_vec(),
        L2Fault::OtherVendor => other(&|i| i.vendor_id ^= 0x10),
        L2Fault::OtherDevice => other(&|i| i.device_id ^= 0x10),
        L2Fault::OtherUuid => other(&|i| i.pipeline_cache_uuid[0] ^= 0x10),
        L2Fault::OtherDriver => other(&|i| i.driver_version ^= 0x10),
    }
}

fn l2_faults(dev: &Device, dir: &Path) -> Res<bool> {
    let (vo, po) = (lift_program(&shaders::vertex(0), &shaders::vertex_cfg(dev))?, lift_program(&shaders::pixel(0), &shaders::pixel_cfg(dev))?);
    gfx::stage_bindings(&vo.binding)?;
    gfx::stage_bindings(&po.binding)?;
    let path = l2_path(dir, &dev.identity);
    let (cold, ready) = compile_once(dev, dir, &vo.spirv, &po.spirv)?;
    let orig = fs::read(&path)?;
    let valid = decode_l2(&dev.identity, &orig).is_ok();
    println!("l2-faults: cold run L2 {cold:?}, pipeline Ready={ready}, file {} bytes, decodes={valid}", orig.len());
    let mut all = cold == L2Status::Cold && ready && valid;
    // Positive control: the intact file is accepted by the driver.
    let (status, ready) = compile_once(dev, dir, &vo.spirv, &po.spirv)?;
    let loaded = matches!(status, L2Status::Loaded(_)) && ready;
    println!("l2-fault (control, intact file): {status:?}, pipeline Ready={ready} -> {}", if loaded { "PASS" } else { "FAIL" });
    all &= loaded;
    for (fault, want) in L2_FAULTS {
        let bytes = mutate_l2(fault, &orig, &dev.identity);
        let run = catch_unwind(AssertUnwindSafe(|| -> Res<(L2Status, bool)> {
            fs::write(&path, &bytes)?;
            compile_once(dev, dir, &vo.spirv, &po.spirv)
        }));
        let (line, ok) = match run {
            Ok(Ok((status, ready))) => (format!("{status:?}, cold fallback pipeline Ready={ready}"), status == L2Status::Rejected(want) && ready),
            Ok(Err(e)) => (format!("error: {e}"), false),
            Err(_) => ("PANIC".to_string(), false),
        };
        println!("l2-fault {fault:?}: want Rejected({want:?}); got {line} -> {}", if ok { "PASS" } else { "FAIL" });
        all &= ok;
    }
    // Shutdown rewrote the file after the last fault: it is valid again.
    let healed = fs::read(&path).is_ok_and(|b| decode_l2(&dev.identity, &b).is_ok());
    println!("l2-faults: file valid again after the last cold fallback: {healed}");
    Ok(all && healed)
}

pub fn run(dev: &Device, base: &Path) -> Res<bool> {
    let root = base.join("faults");
    let _ = fs::remove_dir_all(&root);
    let l1 = l1_faults(&shaders::vertex_cfg(dev), &root.join("l1-run"))?;
    let l2 = l2_faults(dev, &root.join("l2-run"))?;
    let _ = fs::remove_dir_all(&root);
    println!("cache-faults: L1 {} L2 {} -> {}", if l1 { "PASS" } else { "FAIL" }, if l2 { "PASS" } else { "FAIL" }, if l1 && l2 { "PASS" } else { "FAIL" });
    Ok(l1 && l2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id() -> DeviceIdentity {
        DeviceIdentity { vendor_id: 0x10de, device_id: 0x2f04, driver_version: 1, pipeline_cache_uuid: *b"0123456789abcdef" }
    }

    /// A valid L2 file as the driver would produce (32-byte header plus filler).
    fn l2_file(id: &DeviceIdentity) -> Vec<u8> {
        let mut p = Vec::new();
        for v in [32u32, 1, id.vendor_id, id.device_id] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(&id.pipeline_cache_uuid);
        p.extend((0..96).map(|i| i as u8));
        encode_l2(id, &p)
    }

    /// Every L2 mutation is rejected with exactly its expected reason by the library's own decoder.
    #[test]
    fn l2_mutations_hit_their_reason() {
        let id = id();
        let file = l2_file(&id);
        assert!(decode_l2(&id, &file).is_ok());
        for (fault, want) in L2_FAULTS {
            let bad = mutate_l2(fault, &file, &id);
            assert_eq!(decode_l2(&id, &bad).map(<[u8]>::len), Err(want), "{fault:?}");
        }
    }

    /// The L1 header offsets the mutations rely on match a real entry: `key_len` at 24, the key at 48.
    #[test]
    fn l1_mutations_change_what_they_name() {
        let mut orig = vec![0u8; 200];
        orig[..8].copy_from_slice(b"IBL1SPV\0");
        orig[12..14].copy_from_slice(&1u16.to_le_bytes());
        orig[24..28].copy_from_slice(&40u32.to_le_bytes());
        let foreign = vec![7u8; 90];
        let diff = |f| mutate_l1(f, &orig, &foreign).iter().zip(&orig).filter(|(a, b)| a != b).count();
        assert_eq!(diff(L1Fault::BitFlip), 1);
        assert_eq!(mutate_l1(L1Fault::BitFlip, &orig, &foreign).iter().position(|&x| x == 0x40), Some(L1_HEADER + 40 + 8));
        assert_eq!(mutate_l1(L1Fault::WrongFormat, &orig, &foreign).get(8..12), Some(&2u32.to_le_bytes()[..]));
        assert_eq!(mutate_l1(L1Fault::WrongSchema, &orig, &foreign).get(12..14), Some(&2u16.to_le_bytes()[..]));
        assert_eq!(mutate_l1(L1Fault::TruncatedHalf, &orig, &foreign).len(), 100);
        assert_eq!(mutate_l1(L1Fault::TruncatedHeader, &orig, &foreign).len(), 20);
        assert_eq!(mutate_l1(L1Fault::ForeignKey, &orig, &foreign), foreign);
        assert_eq!(diff(L1Fault::WrongMagic), 1);
    }

    /// The whole L1 fault procedure on a real cache directory (CPU only): each fault is rejected with its exact reason,
    /// the cold lift equals the baseline and the entry is rewritten.
    #[test]
    fn l1_faults_end_to_end() -> Res<()> {
        let dir = std::env::temp_dir().join(format!("biscuit-slice5-faults-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cfg = shaders::vertex_cfg_default();
        let ok = l1_faults(&cfg, &dir);
        let _ = fs::remove_dir_all(&dir);
        assert!(ok?, "every L1 fault passes");
        Ok(())
    }
}
