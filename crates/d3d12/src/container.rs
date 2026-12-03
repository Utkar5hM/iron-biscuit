//! Shader containers (spec 19 C4): the public `DXBC` framing and the project part `IBS0`.
//!
//! Framing **[A]\*** (Microsoft `DirectXShaderCompiler` `DxilContainer.h`, NCSA, commit
//! `4488d1caffcd10dc9400378a2552317b00122632`; confirmed against that pin): a 32-byte header (`DXBC` fourcc, 16-byte
//! digest, `u16` major and minor version, `u32` total size, `u32` part count), a `u32` offset per part, and parts of
//! `{u32 fourcc, u32 size, bytes}`. Little-endian. The digest is not checked (framing only).
//!
//! `IBS0` (ours, version 1), all `u32`: `version, stage (0 compute, 1 vertex, 2 pixel), wave (32 or 64), code_words,
//! cfg_bytes`, then `code_words` RDNA2 instruction words, then the cfg block (`cfg_bytes`, a multiple of 4):
//! - `local_size[3]`, `float_mode` (RSRC1 `FLOAT_MODE`), `flags` (bit 0 `IEEE_MODE`, bit 1 `DX10_CLAMP`), `lds_bytes`;
//! - `n`, then `n` user SGPRs `{sgpr, kind, a, b}`: kind 0 root parameter `a` (a table or root CBV: its 64-bit bank
//!   address in `sgpr, sgpr + 1`; root constants: dword `b`), 1 workgroup id axis `a`, 2 constant `a`, 3 the 64-bit
//!   address of vertex buffer slot `a`;
//! - `local_id_vgprs[3]` (`0xFF` = none);
//! - `n`, then `n` entry VGPRs `{vgpr, kind, arg}`: 0 vertex index, 1 instance index, 2 primitive id, 3 front face,
//!   4 frag coord axis `arg`, 5 barycentric (`arg` = mode << 8 | axis, mode in `lift::BaryMode` order), 6 constant
//!   `arg`, 7 sample id, 8 invocation id;
//! - `pos[4]` (`kind | first << 8`: 0 unused, 1 position, 2 point size, 3 clip/cull from `first`), `clip_mask`,
//!   `cull_mask`;
//! - `n`, then `n` links `{attr, slot, flat}`; `n`, then `n` defaults `{attr, value}`;
//! - `mrt[8]` (0 none, 1 float, 2 uint, 3 sint);
//! - `n`, then `n` image sampled types `{root parameter, table offset, type}` (type as `mrt`, 1 to 3);
//! - optionally, `n`, then `n` root CBV block sizes `{root parameter, bytes}`: the bytes the stage reads or writes
//!   from the root CBV address (a multiple of 16, HLSL row packing, and at most 64 KiB, 4096 rows [A] PC). A pipeline
//!   whose stage reads a root CBV that no stage declares is refused (no default range is ever assumed).
//!
//! A descriptor of root table parameter `p` at table offset `k` sits at bank `p`, byte `32 k` (the lift's
//! `DescSource::Bank`); see `rootsig`.

use biscuit_lift::{BaryMode, EntryAbi, FloatMode, ImageSampledType, ParamLink, PosSlot, StageIo, UserVgprBinding, VgprSource};
use biscuit_lift::MaskWidth;

/// Why a stage blob was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderError {
    /// Not a well-formed `DXBC` container (sizes, offsets, overlap, part count).
    Framing,
    /// A part other than `IBS0` (`DXIL`, `SHEX`, any console-private part).
    UnsupportedPart(u32),
    /// No `IBS0` part, or more than one.
    MissingPart,
    /// The `IBS0` header or cfg block does not decode.
    Malformed,
    /// The stage is not the one the pipeline slot expects.
    WrongStage,
}

/// Most parts a container may have.
pub const MAX_PARTS: u32 = 32;
const DXBC: u32 = u32::from_le_bytes(*b"DXBC");
const IBS0: u32 = u32::from_le_bytes(*b"IBS0");
const HEADER: usize = 32;

/// The pipeline stage of an `IBS0` part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    /// Compute.
    Compute,
    /// Vertex.
    Vertex,
    /// Pixel.
    Pixel,
}

/// A user SGPR source in root-parameter terms (resolved against the root layout at pipeline creation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SgprRoot {
    /// Root parameter `param`; for root constants, dword `dword`.
    Param {
        /// Root parameter index.
        param: u32,
        /// Dword of a root-constants parameter (0 otherwise).
        dword: u32,
    },
    /// Workgroup id axis.
    WorkgroupId(u8),
    /// A constant.
    Const(u32),
    /// Address of vertex buffer slot.
    VertexBuffer(u32),
}

/// One decoded `IBS0` part.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ibs0 {
    /// Stage.
    pub stage: ShaderStage,
    /// Guest wave width.
    pub wave: MaskWidth,
    /// RDNA2 instruction words.
    pub code: Vec<u32>,
    /// Guest workgroup size.
    pub local_size: [u32; 3],
    /// Guest float mode.
    pub float: FloatMode,
    /// User SGPRs.
    pub sgprs: Vec<(u8, SgprRoot)>,
    /// Entry ABI without SGPRs (filled from `sgprs` against the root layout).
    pub abi: EntryAbi,
    /// Stage linkage.
    pub io: StageIo,
    /// Sampled type per `(root parameter, table offset)`.
    pub image_types: Vec<(u32, u32, ImageSampledType)>,
    /// Declared root CBV block bytes per root parameter.
    pub cbv_bytes: Vec<(u32, u32)>,
}

/// Largest root CBV block a stage may declare: 4096 rows of 16 bytes **[A]** (`D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT`).
pub const MAX_CBV_BYTES: u32 = 4096 * 16;

struct Reader<'a> {
    words: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> Result<u32, ShaderError> {
        let b = self.words.get(self.at..self.at + 4).ok_or(ShaderError::Malformed)?;
        self.at += 4;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u8(&mut self) -> Result<u8, ShaderError> {
        u8::try_from(self.u32()?).map_err(|_| ShaderError::Malformed)
    }

    fn count(&mut self, limit: u32) -> Result<u32, ShaderError> {
        let n = self.u32()?;
        if n > limit { Err(ShaderError::Malformed) } else { Ok(n) }
    }
}

fn le32(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// The parts of a `DXBC` container as `(fourcc, payload)`, checked: total size equals the blob length, part count at
/// most [`MAX_PARTS`], every offset and size in range, no overlap with the header, the offset table or each other.
pub fn parts(blob: &[u8]) -> Result<Vec<(u32, &[u8])>, ShaderError> {
    let f = ShaderError::Framing;
    if blob.len() < HEADER || le32(blob, 0) != Some(DXBC) {
        return Err(f);
    }
    let total = le32(blob, 24).ok_or(f)? as usize;
    let count = le32(blob, 28).ok_or(f)?;
    if total != blob.len() || count == 0 || count > MAX_PARTS {
        return Err(f);
    }
    let table_end = HEADER + 4 * count as usize;
    let mut spans: Vec<(usize, usize, u32)> = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let off = le32(blob, HEADER + 4 * i).ok_or(f)? as usize;
        if off < table_end || off.checked_add(8).is_none_or(|e| e > total) {
            return Err(f);
        }
        let fourcc = le32(blob, off).ok_or(f)?;
        let size = le32(blob, off + 4).ok_or(f)? as usize;
        let end = (off + 8).checked_add(size).filter(|&e| e <= total).ok_or(f)?;
        spans.push((off, end, fourcc));
    }
    let mut sorted = spans.clone();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[1].0 < w[0].1) {
        return Err(f);
    }
    Ok(spans.into_iter().map(|(off, end, fourcc)| (fourcc, &blob[off + 8..end])).collect())
}

fn sampled(t: u32) -> Result<Option<ImageSampledType>, ShaderError> {
    Ok(match t {
        0 => None,
        1 => Some(ImageSampledType::Float),
        2 => Some(ImageSampledType::Uint),
        3 => Some(ImageSampledType::Sint),
        _ => return Err(ShaderError::Malformed),
    })
}

fn bary(mode: u32) -> Result<BaryMode, ShaderError> {
    Ok(match mode {
        0 => BaryMode::PerspSample,
        1 => BaryMode::PerspCenter,
        2 => BaryMode::PerspCentroid,
        3 => BaryMode::LinearSample,
        4 => BaryMode::LinearCenter,
        5 => BaryMode::LinearCentroid,
        _ => return Err(ShaderError::Malformed),
    })
}

/// Decodes the one `IBS0` part of a stage blob. Every other part is `UnsupportedPart`.
pub fn decode(blob: &[u8]) -> Result<Ibs0, ShaderError> {
    let mut found = None;
    for (fourcc, payload) in parts(blob)? {
        if fourcc != IBS0 {
            return Err(ShaderError::UnsupportedPart(fourcc));
        }
        if found.replace(payload).is_some() {
            return Err(ShaderError::MissingPart);
        }
    }
    let p = found.ok_or(ShaderError::MissingPart)?;
    let mut r = Reader { words: p, at: 0 };
    let (version, stage, wave, code_words, cfg_bytes) = (r.u32()?, r.u32()?, r.u32()?, r.u32()? as usize, r.u32()? as usize);
    if version != 1 || cfg_bytes % 4 != 0 || code_words == 0 || 20 + 4 * code_words + cfg_bytes != p.len() {
        return Err(ShaderError::Malformed);
    }
    let stage = match stage {
        0 => ShaderStage::Compute,
        1 => ShaderStage::Vertex,
        2 => ShaderStage::Pixel,
        _ => return Err(ShaderError::Malformed),
    };
    let wave = match wave {
        32 => MaskWidth::Wave32,
        64 => MaskWidth::Wave64,
        _ => return Err(ShaderError::Malformed),
    };
    let code = (0..code_words).map(|_| r.u32()).collect::<Result<Vec<_>, _>>()?;
    let local_size = [r.u32()?, r.u32()?, r.u32()?];
    let (mode, flags) = (r.u8()?, r.u32()?);
    let float = FloatMode::from_rsrc1(mode, flags & 1 != 0, flags & 2 != 0);
    let lds_bytes = r.u32()?;
    let mut sgprs = Vec::new();
    for _ in 0..r.count(106)? {
        let (sgpr, kind, a, b) = (r.u8()?, r.u32()?, r.u32()?, r.u32()?);
        sgprs.push((
            sgpr,
            match kind {
                0 => SgprRoot::Param { param: a, dword: b },
                1 if a < 3 => SgprRoot::WorkgroupId(a as u8),
                2 => SgprRoot::Const(a),
                3 => SgprRoot::VertexBuffer(a),
                _ => return Err(ShaderError::Malformed),
            },
        ));
    }
    let id = |v: u32| if v == 0xFF { Ok(None) } else { u8::try_from(v).map(Some).map_err(|_| ShaderError::Malformed) };
    let local_id_vgprs = [id(r.u32()?)?, id(r.u32()?)?, id(r.u32()?)?];
    let mut vgprs = Vec::new();
    for _ in 0..r.count(256)? {
        let (vgpr, kind, arg) = (r.u8()?, r.u32()?, r.u32()?);
        let axis = u8::try_from(arg & 0xFF).map_err(|_| ShaderError::Malformed)?;
        let source = match kind {
            0 => VgprSource::VertexIndex,
            1 => VgprSource::InstanceIndex,
            2 => VgprSource::PrimitiveId,
            3 => VgprSource::FrontFace,
            4 => VgprSource::FragCoord { axis },
            5 => VgprSource::Bary { mode: bary(arg >> 8)?, axis },
            6 => VgprSource::Const(arg),
            7 => VgprSource::SampleId,
            8 => VgprSource::InvocationId,
            _ => return Err(ShaderError::Malformed),
        };
        vgprs.push(UserVgprBinding { vgpr, source });
    }
    let mut io = StageIo::default();
    for slot in &mut io.pos {
        let v = r.u32()?;
        *slot = match v & 0xFF {
            0 => PosSlot::Unused,
            1 => PosSlot::Position,
            2 => PosSlot::PointSize,
            3 => PosSlot::ClipCull { first: u8::try_from(v >> 8).map_err(|_| ShaderError::Malformed)? },
            _ => return Err(ShaderError::Malformed),
        };
    }
    (io.clip_mask, io.cull_mask) = (r.u8()?, r.u8()?);
    for _ in 0..r.count(64)? {
        io.links.push(ParamLink { attr: r.u8()?, slot: r.u8()?, flat: r.u32()? != 0 });
    }
    for _ in 0..r.count(64)? {
        io.defaults.push((r.u8()?, r.u8()?));
    }
    for m in &mut io.mrt {
        *m = sampled(r.u32()?)?;
    }
    let mut image_types = Vec::new();
    for _ in 0..r.count(256)? {
        let (param, offset) = (r.u32()?, r.u32()?);
        image_types.push((param, offset, sampled(r.u32()?)?.ok_or(ShaderError::Malformed)?));
    }
    let mut cbv_bytes: Vec<(u32, u32)> = Vec::new();
    if r.at != p.len() {
        for _ in 0..r.count(64)? {
            let (param, bytes) = (r.u32()?, r.u32()?);
            if bytes == 0 || bytes % 16 != 0 || bytes > MAX_CBV_BYTES || cbv_bytes.iter().any(|c| c.0 == param) {
                return Err(ShaderError::Malformed);
            }
            cbv_bytes.push((param, bytes));
        }
    }
    if r.at != p.len() {
        return Err(ShaderError::Malformed);
    }
    let abi = EntryAbi { sgprs: Vec::new(), local_id_vgprs, lds_bytes, vgprs };
    Ok(Ibs0 { stage, wave, code, local_size, float, sgprs, abi, io, image_types, cbv_bytes })
}
