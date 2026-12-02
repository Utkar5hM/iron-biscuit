//! L2: the on-disk `VkPipelineCache` file (Slice 5, spec 15 §6), one per GPU.
//!
//! `<dir>/l2/<vendorID:08x>-<deviceID:08x>-<uuid hex>.l2`, little-endian: `0` magic `b"IBL2PCH\0"`; `8` format `u32` =
//! 1; `12` `vendorID`; `16` `deviceID`; `20` `driverVersion`; `24` `pipelineCacheUUID[16]`; `40` `payload_len: u64`;
//! `48` FNV-1a 64 of the payload; `56` payload (the bytes of `vkGetPipelineCacheData`).
//!
//! Load ([`decode_l2`]) rejects, in order: I/O error; a length under 56, over 256 MiB or not `56 + payload_len`; magic;
//! format; an identity field differing from the device; checksum; a payload not starting with a matching
//! `VkPipelineCacheHeaderVersionOne` (`headerSize` 32, `headerVersion` 1, same vendor, device and UUID [A]). A rejection
//! ([`L2Reject`]) starts an empty cache: unverified bytes never reach the driver. A missing file is a cold start, not a
//! rejection. Store ([`store_l2`]): a temp file `<name>.<pid>.<n>.tmp` renamed over the final name (atomic replace on
//! NTFS [A Win32 `MoveFileExW`]); a failed write or rename removes the temp file. No `fsync`: a torn file after power
//! loss fails the checksum. The directory is trusted local state: the checksum guards against corruption, not an
//! attacker. Provenance: FNV [A IETF draft-eastlake-fnv]; the driver header layout [A Vulkan 1.4 §10.7].

use crate::caps::DeviceIdentity;
use std::path::{Path, PathBuf};

/// L2 magic.
pub const L2_MAGIC: [u8; 8] = *b"IBL2PCH\0";
/// L2 format version.
pub const L2_FORMAT: u32 = 1;
/// L2 header bytes.
pub const L2_HEADER_BYTES: usize = 56;
/// Largest L2 file accepted.
pub const L2_MAX_BYTES: usize = 256 << 20;
/// `VkPipelineCacheHeaderVersionOne` bytes [A].
const DRIVER_HEADER_BYTES: usize = 32;
/// `VK_PIPELINE_CACHE_HEADER_VERSION_ONE` [A].
const DRIVER_HEADER_VERSION_ONE: u32 = 1;

/// FNV-1a 64 [A IETF draft-eastlake-fnv]: basis `0xcbf29ce484222325`, prime `0x100000001b3`.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// Why an L2 file was not handed to the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum L2Reject {
    /// The file exists but could not be read.
    Io,
    /// Under 56 bytes, over 256 MiB, or not `56 + payload_len`.
    Size,
    /// Not `IBL2PCH\0`.
    Magic,
    /// Format other than 1.
    Format,
    /// Vendor, device, driver version or pipeline-cache UUID of another GPU or driver.
    Identity,
    /// Payload checksum mismatch.
    Checksum,
    /// The payload does not start with a matching `VkPipelineCacheHeaderVersionOne`.
    DriverHeader,
}

/// Outcome of the L2 load at [`PipelineCompiler::new`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum L2Status {
    /// No cache directory: memory-only cache.
    #[default]
    Disabled,
    /// No file yet: empty cache.
    Cold,
    /// Accepted: this many payload bytes went to `vkCreatePipelineCache`.
    Loaded(u64),
    /// Rejected: empty cache.
    Rejected(L2Reject),
}

/// `<vendorID:08x>-<deviceID:08x>-<uuid hex>.l2`.
pub fn l2_file_name(id: &DeviceIdentity) -> String {
    let uuid: String = id.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
    format!("{:08x}-{:08x}-{uuid}.l2", id.vendor_id, id.device_id)
}

/// `<dir>/l2/<file name>`.
pub fn l2_path(dir: &Path, id: &DeviceIdentity) -> PathBuf {
    dir.join("l2").join(l2_file_name(id))
}

/// The L2 file bytes for `payload`.
pub fn encode_l2(id: &DeviceIdentity, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(L2_HEADER_BYTES + payload.len());
    out.extend_from_slice(&L2_MAGIC);
    for v in [L2_FORMAT, id.vendor_id, id.device_id, id.driver_version] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&id.pipeline_cache_uuid);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&fnv1a64(payload).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at.checked_add(4)?)?.try_into().ok().map(u32::from_le_bytes)
}

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    b.get(at..at.checked_add(8)?)?.try_into().ok().map(u64::from_le_bytes)
}

/// Validates an L2 file against `id` in the order of the module notes; the payload on success. Never panics, never
/// indexes unchecked, never trusts a length field.
pub fn decode_l2<'a>(id: &DeviceIdentity, file: &'a [u8]) -> std::result::Result<&'a [u8], L2Reject> {
    if file.len() < L2_HEADER_BYTES || file.len() > L2_MAX_BYTES {
        return Err(L2Reject::Size);
    }
    let payload_len = u64_at(file, 40).ok_or(L2Reject::Size)?;
    if (L2_HEADER_BYTES as u64).checked_add(payload_len) != Some(file.len() as u64) {
        return Err(L2Reject::Size);
    }
    if file.get(..8) != Some(&L2_MAGIC[..]) {
        return Err(L2Reject::Magic);
    }
    if u32_at(file, 8) != Some(L2_FORMAT) {
        return Err(L2Reject::Format);
    }
    let same = u32_at(file, 12) == Some(id.vendor_id)
        && u32_at(file, 16) == Some(id.device_id)
        && u32_at(file, 20) == Some(id.driver_version)
        && file.get(24..40) == Some(&id.pipeline_cache_uuid[..]);
    if !same {
        return Err(L2Reject::Identity);
    }
    let payload = file.get(L2_HEADER_BYTES..).ok_or(L2Reject::Size)?;
    if u64_at(file, 48) != Some(fnv1a64(payload)) {
        return Err(L2Reject::Checksum);
    }
    let driver = payload.len() >= DRIVER_HEADER_BYTES
        && u32_at(payload, 0) == Some(DRIVER_HEADER_BYTES as u32)
        && u32_at(payload, 4) == Some(DRIVER_HEADER_VERSION_ONE)
        && u32_at(payload, 8) == Some(id.vendor_id)
        && u32_at(payload, 12) == Some(id.device_id)
        && payload.get(16..32) == Some(&id.pipeline_cache_uuid[..]);
    if !driver {
        return Err(L2Reject::DriverHeader);
    }
    Ok(payload)
}

/// Reads and validates the L2 file at `path`: the verified payload and the status.
pub fn load_l2(path: &Path, id: &DeviceIdentity) -> (Option<Vec<u8>>, L2Status) {
    let file = match std::fs::read(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (None, L2Status::Cold),
        Err(_) => return (None, L2Status::Rejected(L2Reject::Io)),
    };
    match decode_l2(id, &file) {
        Ok(p) => (Some(p.to_vec()), L2Status::Loaded(p.len() as u64)),
        Err(r) => (None, L2Status::Rejected(r)),
    }
}

/// Writes `payload` to `path` through `<name>.<pid>.<seq>.<n>.tmp` (exclusive create) and a rename; the temp file is
/// removed on failure.
pub fn store_l2(path: &Path, id: &DeviceIdentity, payload: &[u8], n: u64) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().ok_or(std::io::ErrorKind::InvalidInput)?;
    std::fs::create_dir_all(dir)?;
    let name = path.file_name().ok_or(std::io::ErrorKind::InvalidInput)?.to_string_lossy();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!("{name}.{}.{seq}.{n}.tmp", std::process::id()));
    let bytes = encode_l2(id, payload);
    let r = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .and_then(|mut f| f.write_all(&bytes))
        .and_then(|()| std::fs::rename(&tmp, path));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id() -> DeviceIdentity {
        DeviceIdentity { vendor_id: 0x1002, device_id: 0x164e, driver_version: 0x0080_2000, pipeline_cache_uuid: *b"0123456789abcdef" }
    }

    /// A payload with a valid driver header for `id` and `extra` opaque bytes.
    fn payload(id: &DeviceIdentity, extra: usize) -> Vec<u8> {
        let mut p = Vec::new();
        for v in [32u32, 1, id.vendor_id, id.device_id] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(&id.pipeline_cache_uuid);
        p.extend((0..extra).map(|i| i as u8));
        p
    }

    #[test]
    fn fnv1a64_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn l2_header_layout_and_roundtrip() {
        let (i, p) = (id(), payload(&id(), 100));
        let f = encode_l2(&i, &p);
        assert_eq!(f.len(), L2_HEADER_BYTES + p.len());
        assert_eq!(&f[..8], b"IBL2PCH\0");
        assert_eq!(u32_at(&f, 8), Some(1));
        assert_eq!((u32_at(&f, 12), u32_at(&f, 16), u32_at(&f, 20)), (Some(0x1002), Some(0x164e), Some(0x0080_2000)));
        assert_eq!(&f[24..40], b"0123456789abcdef");
        assert_eq!(u64_at(&f, 40), Some(p.len() as u64));
        assert_eq!(u64_at(&f, 48), Some(fnv1a64(&p)));
        assert_eq!(decode_l2(&i, &f), Ok(&p[..]));
        assert_eq!(l2_file_name(&i), "00001002-0000164e-30313233343536373839616263646566.l2");
    }

    /// Truncation, bit flips in every region, foreign GPUs and a bad driver header are each rejected with their reason.
    #[test]
    fn l2_rejections() {
        let (i, p) = (id(), payload(&id(), 64));
        let f = encode_l2(&i, &p);
        let flip = |at: usize| {
            let mut g = f.clone();
            g[at] ^= 0x10;
            decode_l2(&i, &g).map(<[u8]>::len)
        };
        assert_eq!(decode_l2(&i, &f[..f.len() - 1]), Err(L2Reject::Size), "truncated payload");
        assert_eq!(decode_l2(&i, &f[..40]), Err(L2Reject::Size), "truncated header");
        assert_eq!(decode_l2(&i, &[]), Err(L2Reject::Size));
        assert_eq!(flip(41), Err(L2Reject::Size), "payload_len bit flip");
        assert_eq!(flip(0), Err(L2Reject::Magic));
        assert_eq!(flip(8), Err(L2Reject::Format));
        for at in [12, 16, 20, 30] {
            assert_eq!(flip(at), Err(L2Reject::Identity), "identity byte {at}");
        }
        assert_eq!(flip(50), Err(L2Reject::Checksum), "checksum bit flip");
        assert_eq!(flip(L2_HEADER_BYTES + 40), Err(L2Reject::Checksum), "payload bit flip");
        let other = DeviceIdentity { vendor_id: 0x10de, ..i };
        assert_eq!(decode_l2(&other, &f), Err(L2Reject::Identity), "other GPU's file");
        let uuid = DeviceIdentity { pipeline_cache_uuid: [0; 16], ..i };
        assert_eq!(decode_l2(&uuid, &f), Err(L2Reject::Identity), "same GPU, other driver build");
        let mut bad = p.clone();
        bad[4] = 2;
        assert_eq!(decode_l2(&i, &encode_l2(&i, &bad)), Err(L2Reject::DriverHeader), "header version");
        let foreign = payload(&DeviceIdentity { device_id: 1, ..i }, 64);
        assert_eq!(decode_l2(&i, &encode_l2(&i, &foreign)), Err(L2Reject::DriverHeader), "driver header of another device");
        assert_eq!(decode_l2(&i, &encode_l2(&i, &p[..31])), Err(L2Reject::DriverHeader), "short driver header");
    }

    #[test]
    fn l2_store_and_load_on_disk() -> std::io::Result<()> {
        let dir = std::env::temp_dir().join(format!("biscuit-gpu-l2-{}", std::process::id()));
        let i = id();
        let path = l2_path(&dir, &i);
        assert_eq!(load_l2(&path, &i), (None, L2Status::Cold));
        let p = payload(&i, 10);
        store_l2(&path, &i, &p, 0)?;
        store_l2(&path, &i, &p, 1)?;
        assert_eq!(load_l2(&path, &i), (Some(p.clone()), L2Status::Loaded(p.len() as u64)));
        let leftovers = std::fs::read_dir(path.parent().unwrap_or(&dir))?.count();
        assert_eq!(leftovers, 1, "temp files renamed away");
        std::fs::write(&path, b"short")?;
        assert_eq!(load_l2(&path, &i), (None, L2Status::Rejected(L2Reject::Size)));
        std::fs::remove_dir_all(&dir)
    }
}
