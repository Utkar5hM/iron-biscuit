//! The guest ABI (spec 21 S1 to S5): GUIDs, HRESULTs and `#[repr(C)]` structs laid out as the public PC DirectStorage
//! SDK 1.2.3 `dstorage.h` / `dstorageerr.h` **[A]** (verified, see spec 21 ?10 A2), plus
//! the project-owned `IBiscuitStorageQueue` and [`BiscuitTile`]. No console layout, IID or selector value is used.
//!
//! Request fields are decoded once at enqueue into [`Req`]; a request that fails decoding is still enqueued, already
//! failed, so ordering and status entries stay exact.

use crate::StorageError;
use crate::file::FileCore;
use std::sync::Arc;

/// A COM status code.
pub type Hresult = i32;
/// Success.
pub const S_OK: Hresult = 0;
/// `GetHResult` of a status entry whose requests have not all finished.
pub const E_PENDING: Hresult = 0x8000_000A_u32 as i32;
/// No such interface.
pub const E_NOINTERFACE: Hresult = 0x8000_4002_u32 as i32;
/// Null pointer argument.
pub const E_POINTER: Hresult = 0x8000_4003_u32 as i32;
/// Operation aborted (a cancelled request).
pub const E_ABORT: Hresult = 0x8000_4004_u32 as i32;
/// Unspecified failure.
pub const E_FAIL: Hresult = 0x8000_4005_u32 as i32;
/// Invalid argument.
pub const E_INVALIDARG: Hresult = 0x8007_0057_u32 as i32;
/// `E_DSTORAGE_INVALID_QUEUE_CAPACITY` [A].
pub const E_DSTORAGE_INVALID_QUEUE_CAPACITY: Hresult = 0x8924_0003_u32 as i32;
/// `E_DSTORAGE_END_OF_FILE` [A].
pub const E_DSTORAGE_END_OF_FILE: Hresult = 0x8924_0007_u32 as i32;
/// `E_DSTORAGE_REQUEST_TOO_LARGE` [A].
pub const E_DSTORAGE_REQUEST_TOO_LARGE: Hresult = 0x8924_0008_u32 as i32;
/// `E_DSTORAGE_INVALID_DESTINATION_SIZE` [A].
pub const E_DSTORAGE_INVALID_DESTINATION_SIZE: Hresult = 0x8924_000F_u32 as i32;
/// `E_DSTORAGE_QUEUE_CLOSED` [A].
pub const E_DSTORAGE_QUEUE_CLOSED: Hresult = 0x8924_0010_u32 as i32;
/// Win32 `ERROR_INVALID_DATA`: corrupt compressed or framed data.
pub const ERROR_INVALID_DATA: u32 = 13;
/// Win32 `ERROR_INVALID_HANDLE`: a closed or foreign file object.
pub const ERROR_INVALID_HANDLE: u32 = 6;

/// `HRESULT_FROM_WIN32` [A].
pub const fn hresult_from_win32(code: u32) -> Hresult {
    if code == 0 { S_OK } else { ((code & 0xFFFF) | 0x8007_0000) as i32 }
}

/// A GUID in its in-memory layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Guid {
    /// First group.
    pub d1: u32,
    /// Second group.
    pub d2: u16,
    /// Third group.
    pub d3: u16,
    /// Last eight bytes.
    pub d4: [u8; 8],
}

const fn guid(d1: u32, d2: u16, d3: u16, d4: u64) -> Guid {
    Guid { d1, d2, d3, d4: d4.to_be_bytes() }
}

/// `IUnknown` [A].
pub const IID_IUNKNOWN: Guid = guid(0x0000_0000, 0x0000, 0x0000, 0xC000_0000_0000_0046);
/// `IDStorageFactory` [A].
pub const IID_FACTORY: Guid = guid(0x6924_ea0c, 0xc3cd, 0x4826, 0xb10a_f64f_4ed9_27c1);
/// `IDStorageFile` [A].
pub const IID_FILE: Guid = guid(0x5de9_5e7b, 0x955a, 0x4868, 0xa73c_243b_29f4_b8da);
/// `IDStorageStatusArray` [A].
pub const IID_STATUS_ARRAY: Guid = guid(0x8239_7587, 0x7cd5, 0x453b, 0xa02e_3137_9bd6_4656);
/// `IDStorageQueue` [A].
pub const IID_QUEUE: Guid = guid(0xcfdb_d83f, 0x9e06, 0x4fda, 0x8ea5_6904_2137_f49b);
/// `IBiscuitStorageQueue`: project-owned (spec 21 S5), not a PC or console interface.
pub const IID_BISCUIT_QUEUE: Guid = guid(0x3c7e_51a9, 0x0b62, 0x4d18, 0x9f4e_2a61_d07c_85b3);

/// `DSTORAGE_MIN_QUEUE_CAPACITY` [A].
pub const MIN_QUEUE_CAPACITY: u16 = 0x80;
/// `DSTORAGE_MAX_QUEUE_CAPACITY` [A].
pub const MAX_QUEUE_CAPACITY: u16 = 0x2000;
/// Default staging buffer size [A]: 32 MiB.
pub const DEFAULT_STAGING: u64 = 32 << 20;

/// `DSTORAGE_REQUEST_SOURCE_FILE` [A].
pub const SOURCE_FILE: u64 = 0;
/// `DSTORAGE_REQUEST_DESTINATION_MEMORY` [A].
pub const DEST_MEMORY: u64 = 0;
/// `DSTORAGE_REQUEST_DESTINATION_BUFFER` [A].
pub const DEST_BUFFER: u64 = 1;
/// `DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION` [A].
pub const DEST_TEXTURE_REGION: u64 = 2;
/// `DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES` [A].
pub const DEST_MULTIPLE_SUBRESOURCES: u64 = 3;
/// `DSTORAGE_COMPRESSION_FORMAT_NONE` [A].
pub const CODEC_NONE: u8 = 0;
/// Project custom format (public custom range, spec 21 S4): zlib. `GDEFLATE` (1) is `Unsupported`.
pub const CODEC_ZLIB: u8 = 0x80;
/// Project custom format: the generic entropy hook (`IBE0` frame).
pub const CODEC_ENTROPY: u8 = 0x81;
/// Project custom format: zlib then the entropy hook. The source is a `u32` little-endian length of the inflated
/// `IBE0` frame followed by the zlib stream of that frame.
pub const CODEC_ZLIB_ENTROPY: u8 = 0x82;

/// `DSTORAGE_QUEUE_DESC` [A]: 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QueueDesc {
    /// `DSTORAGE_REQUEST_SOURCE_TYPE`.
    pub source_type: u64,
    /// Entries the queue holds.
    pub capacity: u16,
    /// `DSTORAGE_PRIORITY` (-1 to 2).
    pub priority: i8,
    /// Optional name (ignored).
    pub name: *const u8,
    /// `ID3D12Device*` (ignored: the sink names the device).
    pub device: *mut core::ffi::c_void,
}

/// `DSTORAGE_QUEUE_INFO` [A]: 40 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QueueInfo {
    /// The creation descriptor.
    pub desc: QueueDesc,
    /// Free entries.
    pub empty_slot_count: u16,
    /// Enqueues left before the queue submits itself.
    pub request_count_until_auto_submit: u16,
}

/// `DSTORAGE_REQUEST` [A]: 104 bytes. The unions are kept as words and decoded by [`Req::decode`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawRequest {
    /// `DSTORAGE_REQUEST_OPTIONS`: byte 0 the compression format, bytes 1 to 7 reserved; word 1 bit 0 the source
    /// type, bits 1 to 7 the destination type, bits 8 to 55 reserved, and bits 56 to 63 padding.
    pub options: [u64; 2],
    /// `DSTORAGE_SOURCE` (file: object, offset, size; memory: pointer, size).
    pub source: [u64; 3],
    /// `DSTORAGE_DESTINATION`.
    pub destination: [u64; 5],
    /// Bytes after decompression (0 allowed when uncompressed).
    pub uncompressed_size: u32,
    /// `CancellationTag`.
    pub cancellation_tag: u64,
    /// Optional name (ignored).
    pub name: *const u8,
}

/// `IBiscuitStorageQueue::EnqueueTiled` tile description (project-owned, spec 21 S5): 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BiscuitTile {
    /// `AddrSwizzleMode` value (spec 04 §B.4).
    pub mode: u32,
    /// `VkFormat` value of the elements.
    pub format: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Array slices (3D depth once spec 21 §6 T-c lands).
    pub depth_or_slices: u32,
    /// Mip levels.
    pub mips: u32,
    /// Samples (1 only).
    pub samples: u32,
    /// Pipe/bank XOR.
    pub pbx: u32,
}

/// `MAX_PATH`.
pub const MAX_PATH: usize = 260;

/// `DSTORAGE_REQUEST_MAX_NAME` [A].
pub const REQUEST_MAX_NAME: usize = 64;

/// `DSTORAGE_ERROR_PARAMETERS_REQUEST` [A].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ErrorRequest {
    /// The file name (UTF-16, NUL-terminated).
    pub filename: [u16; MAX_PATH],
    /// The request name.
    pub request_name: [u8; REQUEST_MAX_NAME],
    /// The request.
    pub request: RawRequest,
}

/// `DSTORAGE_ERROR_FIRST_FAILURE` parameters union [A].
#[repr(C)]
#[derive(Clone, Copy)]
pub union ErrorParams {
    /// `DSTORAGE_COMMAND_TYPE_REQUEST`.
    pub request: ErrorRequest,
    /// `DSTORAGE_COMMAND_TYPE_SIGNAL`: fence and value.
    pub signal: [u64; 2],
}

/// `DSTORAGE_ERROR_FIRST_FAILURE` [A].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FirstFailure {
    /// The failure's HRESULT.
    pub hresult: Hresult,
    /// `DSTORAGE_COMMAND_TYPE`: 0 request, 1 status, 2 signal.
    pub command_type: u32,
    /// Its parameters.
    pub params: ErrorParams,
}

/// `DSTORAGE_ERROR_RECORD` [A].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ErrorRecord {
    /// Failures since the queue was created.
    pub failure_count: u32,
    /// The first failure.
    pub first_failure: FirstFailure,
}

/// `DSTORAGE_COMMAND_TYPE_REQUEST`.
pub const COMMAND_REQUEST: u32 = 0;
/// `DSTORAGE_COMMAND_TYPE_SIGNAL`.
pub const COMMAND_SIGNAL: u32 = 2;

const _: () = assert!(size_of::<QueueDesc>() == 32 && size_of::<QueueInfo>() == 40 && size_of::<RawRequest>() == 104);
const _: () = assert!(size_of::<BiscuitTile>() == 32 && size_of::<ErrorRequest>() == 688 && size_of::<ErrorRecord>() == 704);

/// The codec of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    /// Stored bytes.
    Stored,
    /// zlib on the CPU.
    Zlib,
    /// The GPU entropy hook.
    Entropy,
    /// zlib, then the GPU entropy hook.
    ZlibEntropy,
}

impl Codec {
    /// The hook is involved.
    pub fn entropy(self) -> bool {
        matches!(self, Self::Entropy | Self::ZlibEntropy)
    }
}

/// Where the bytes come from.
pub enum Src {
    /// A storage file object, `[offset, offset + len)`.
    File {
        /// The file.
        file: Arc<FileCore>,
        /// First byte.
        offset: u64,
        /// Bytes.
        len: u32,
    },
    /// Guest memory.
    Memory {
        /// Address.
        ptr: usize,
        /// Bytes.
        len: u32,
    },
}

impl Src {
    /// Source bytes.
    pub fn len(&self) -> u32 {
        match *self {
            Self::File { len, .. } | Self::Memory { len, .. } => len,
        }
    }
}

/// Where the bytes go.
#[derive(Clone, Copy, Debug)]
pub enum Dst {
    /// Guest memory.
    Memory {
        /// Address.
        ptr: usize,
        /// Bytes.
        len: u32,
    },
    /// `[offset, offset + len)` of a buffer resource.
    Buffer {
        /// Resource handle.
        res: u64,
        /// First byte.
        offset: u64,
        /// Bytes.
        len: u32,
    },
    /// One box of one subresource (`[left, top, front, right, bottom, back]`).
    Region {
        /// Resource handle.
        res: u64,
        /// Subresource index.
        sub: u32,
        /// The box.
        bx: [u32; 6],
    },
    /// Every subresource from `first` on.
    Multi {
        /// Resource handle.
        res: u64,
        /// First subresource.
        first: u32,
    },
}

/// One decoded request.
pub struct Req {
    /// Codec.
    pub codec: Codec,
    /// Source.
    pub src: Src,
    /// Destination.
    pub dst: Dst,
    /// `UncompressedSize`.
    pub size: u32,
    /// `CancellationTag`.
    pub tag: u64,
    /// Tiling of the decoded bytes (`EnqueueTiled`).
    pub tile: Option<BiscuitTile>,
}

impl Req {
    /// Decodes `r` (and the tile of `EnqueueTiled`).
    ///
    /// # Safety
    /// A file source names null or a live COM object pointer the guest received from this process.
    pub unsafe fn decode(r: &RawRequest, tile: Option<BiscuitTile>) -> Result<Self, StorageError> {
        let codec = match r.options[0] & 0xFF {
            0 => Codec::Stored,
            0x80 => Codec::Zlib,
            0x81 => Codec::Entropy,
            0x82 => Codec::ZlibEntropy,
            _ => return Err(StorageError::Unsupported), // GDEFLATE and unknown formats
        };
        let word1 = r.options[1];
        if r.options[0] >> 8 != 0 || word1 & 0x00FF_FFFF_FFFF_FF00 != 0 {
            return Err(StorageError::Unsupported); // a reserved bit may carry a field newer than the pinned release
        }
        let low = |w: u64| w as u32;
        let src = if word1 & 1 == SOURCE_FILE {
            // SAFETY: caller contract.
            let file = unsafe { crate::file::from_com(r.source[0] as *mut core::ffi::c_void) }.ok_or(StorageError::Io(ERROR_INVALID_HANDLE))?;
            Src::File { file, offset: r.source[1], len: low(r.source[2]) }
        } else {
            Src::Memory { ptr: r.source[0] as usize, len: low(r.source[1]) }
        };
        let d = &r.destination;
        let dst = match (word1 >> 1) & 0x7F {
            DEST_MEMORY => Dst::Memory { ptr: d[0] as usize, len: low(d[1]) },
            DEST_BUFFER => Dst::Buffer { res: d[0], offset: d[1], len: low(d[2]) },
            DEST_TEXTURE_REGION => {
                let bx = [(d[1] >> 32) as u32, low(d[2]), (d[2] >> 32) as u32, low(d[3]), (d[3] >> 32) as u32, low(d[4])];
                if bx[3] <= bx[0] || bx[4] <= bx[1] || bx[5] <= bx[2] {
                    return Err(StorageError::SizeMismatch);
                }
                Dst::Region { res: d[0], sub: low(d[1]), bx }
            }
            DEST_MULTIPLE_SUBRESOURCES => Dst::Multi { res: d[0], first: low(d[1]) },
            _ => return Err(StorageError::Unsupported), // TILES and anything newer
        };
        if src.len() == 0 || (codec != Codec::Stored && r.uncompressed_size == 0) {
            return Err(StorageError::SizeMismatch);
        }
        if tile.is_some() && !matches!(dst, Dst::Region { .. } | Dst::Multi { .. }) {
            return Err(StorageError::Unsupported);
        }
        if codec.entropy() && matches!(dst, Dst::Memory { .. }) {
            return Err(StorageError::Unsupported);
        }
        Ok(Self { codec, src, dst, size: r.uncompressed_size, tag: r.cancellation_tag, tile })
    }

    /// Bytes the codecs produce.
    pub fn out_len(&self) -> u32 {
        if self.size == 0 { self.src.len() } else { self.size }
    }
}
