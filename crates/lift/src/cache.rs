//! L1: the deterministic SPIR-V disk cache (spec 15 §4, std only).
//!
//! A lift is a pure function of (code, [`LiftConfig`]), so its result can be stored under a key made of exactly those
//! inputs. The workspace has no hash crate and none is added: FNV-1a 64 [A: IETF draft-eastlake-fnv] names and
//! checksums entries, and every hit compares the full stored key, so a collision costs a miss, never a wrong shader.
//! `std`'s `DefaultHasher` is not used (its algorithm is not stable across Rust releases). The cache directory is
//! trusted local state: the checksum guards against corruption, not against an attacker.
//!
//! Key bytes: `b"IBK1"`, every [`LiftConfig`] field in declaration order, then the code length and words. Encoding:
//! little-endian fixed width; `bool` and enum tags `u8` by explicit `match`; `Option` = tag + value; `Vec` = `u32`
//! count + items. Each struct is destructured without `..`, so a new field does not compile until it is keyed.
//!
//! File `<dir>/l1/<hash:016x>.l1`: `0` magic `b"IBL1SPV\0"`; `8` format `u32` = 1; `12` isa schema `u16`; `14` lift
//! schema `u16`; `16` key hash `u64`; `24` `key_len: u32`; `28` `spirv_words: u32`; `32` `binding_len: u32`; `36` zero
//! `u32`; `40` checksum `u64` = FNV-1a over bytes `[0, 40)` then `[48, end)`; `48` key bytes, SPIR-V words,
//! [`BindingDesc`] in the same canonical encoding. A load never panics, indexes unchecked or trusts a length field;
//! every rejection is counted and falls back to a cold lift that rewrites the entry.

use crate::config::{
    BankBinding, BaryMode, BdaRange, BindingDesc, BufferBinding, ConstantPath, DescSource, DescTable, EntryAbi, FloatMode,
    FloatModes, HostFloatCaps, ImageBinding, ImageDim, ImageKind, ImageSampledType, LiftConfig, LiftError, LiftOutput,
    MeshOutput, MeshTopology, ParamLink, PosSlot, PushField, PushLayout, SamplerBinding, SgprSource, Stage, StageIo,
    TargetCaps, UserSgprBinding, UserVgprBinding, VgprSource, WaveStrategy,
};
use biscuit_isa::MaskWidth;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::{fs, io};

const MAGIC: [u8; 8] = *b"IBL1SPV\0";
const FORMAT: u32 = 1;
const HEADER: usize = 48;
const MAX_FILE: usize = 16 << 20;
const SPIRV_MAGIC: u32 = 0x0723_0203;
const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a 64 of `bytes`, continuing from `h`.
fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        h = (h ^ u64::from(*b)).wrapping_mul(FNV_PRIME);
    }
    h
}

/// Canonical byte writer.
#[derive(Default)]
struct Enc(Vec<u8>);

impl Enc {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn flag(&mut self, v: bool) {
        self.0.push(u8::from(v));
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn len(&mut self, n: usize) {
        self.u32(u32::try_from(n).unwrap_or(u32::MAX));
    }
    fn opt<T>(&mut self, v: &Option<T>, mut f: impl FnMut(&mut Self, &T)) {
        self.flag(v.is_some());
        if let Some(x) = v {
            f(self, x);
        }
    }
    fn list<T>(&mut self, v: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.len(v.len());
        for x in v {
            f(self, x);
        }
    }
}

/// Canonical byte reader; every read is bounds-checked.
struct Dec<'a> {
    b: &'a [u8],
}

impl Dec<'_> {
    fn u8(&mut self) -> Option<u8> {
        let (x, rest) = self.b.split_first()?;
        self.b = rest;
        Some(*x)
    }
    fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn u32(&mut self) -> Option<u32> {
        let (x, rest) = self.b.split_first_chunk::<4>()?;
        self.b = rest;
        Some(u32::from_le_bytes(*x))
    }
    fn opt<T>(&mut self, mut f: impl FnMut(&mut Self) -> Option<T>) -> Option<Option<T>> {
        if self.flag()? { f(self).map(Some) } else { Some(None) }
    }
    /// A list whose items take at least one byte each, so a hostile count cannot reserve more than the input holds.
    fn list<T>(&mut self, mut f: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let n = self.u32()? as usize;
        if n > self.b.len() {
            return None;
        }
        (0..n).map(|_| f(self)).collect()
    }
}

fn enc_source(e: &mut Enc, s: &DescSource) {
    match *s {
        DescSource::Bank { bank, offset } => {
            e.u8(0);
            e.u32(bank);
            e.u32(offset);
        }
        DescSource::Push { offset } => {
            e.u8(1);
            e.u32(offset);
        }
        DescSource::BankBase { bank } => {
            e.u8(2);
            e.u32(bank);
        }
        DescSource::DynamicBank { bank } => {
            e.u8(3);
            e.u32(bank);
        }
        DescSource::WindowRelative => e.u8(4),
    }
}

fn dec_source(d: &mut Dec<'_>) -> Option<DescSource> {
    Some(match d.u8()? {
        0 => DescSource::Bank { bank: d.u32()?, offset: d.u32()? },
        1 => DescSource::Push { offset: d.u32()? },
        2 => DescSource::BankBase { bank: d.u32()? },
        3 => DescSource::DynamicBank { bank: d.u32()? },
        4 => DescSource::WindowRelative,
        _ => return None,
    })
}

const fn sampled_tag(t: ImageSampledType) -> u8 {
    match t {
        ImageSampledType::Float => 0,
        ImageSampledType::Uint => 1,
        ImageSampledType::Sint => 2,
    }
}

const fn bary_tag(m: BaryMode) -> u8 {
    match m {
        BaryMode::PerspSample => 0,
        BaryMode::PerspCenter => 1,
        BaryMode::PerspCentroid => 2,
        BaryMode::LinearSample => 3,
        BaryMode::LinearCenter => 4,
        BaryMode::LinearCentroid => 5,
    }
}

const DIMS: [ImageDim; 9] = [
    ImageDim::D1,
    ImageDim::D2,
    ImageDim::D3,
    ImageDim::D2Array,
    ImageDim::Cube,
    ImageDim::D1Array,
    ImageDim::D2Ms,
    ImageDim::D2MsArray,
    ImageDim::CubeArray,
];

const fn dim_tag(d: ImageDim) -> u8 {
    match d {
        ImageDim::D1 => 0,
        ImageDim::D2 => 1,
        ImageDim::D3 => 2,
        ImageDim::D2Array => 3,
        ImageDim::Cube => 4,
        ImageDim::D1Array => 5,
        ImageDim::D2Ms => 6,
        ImageDim::D2MsArray => 7,
        ImageDim::CubeArray => 8,
    }
}

const KINDS: [ImageKind; 3] = [ImageKind::Sampled, ImageKind::Storage, ImageKind::StorageAtomic];

const fn kind_tag(k: ImageKind) -> u8 {
    match k {
        ImageKind::Sampled => 0,
        ImageKind::Storage => 1,
        ImageKind::StorageAtomic => 2,
    }
}

fn dec_dim(d: &mut Dec<'_>) -> Option<ImageDim> {
    let t = d.u8()?;
    DIMS.iter().copied().find(|x| dim_tag(*x) == t)
}

fn dec_kind(d: &mut Dec<'_>) -> Option<ImageKind> {
    let t = d.u8()?;
    KINDS.iter().copied().find(|k| kind_tag(*k) == t)
}

fn enc_config(e: &mut Enc, cfg: &LiftConfig) {
    let LiftConfig {
        stage,
        wave,
        strategy,
        float,
        host,
        push,
        abi,
        local_size,
        fast_ftz,
        allow_unrooted_bda,
        mesh,
        image_types,
        target,
        io,
        tables,
    } = cfg;
    e.u8(match stage {
        Stage::Compute => 0,
        Stage::Vertex => 1,
        Stage::Fragment => 2,
        Stage::Geometry => 3,
        Stage::TessControl => 4,
        Stage::TessEval => 5,
        Stage::Mesh => 6,
        Stage::Amplification => 7,
    });
    e.u8(match wave {
        MaskWidth::Wave32 => 0,
        MaskWidth::Wave64 => 1,
    });
    e.u8(match strategy {
        WaveStrategy::Native32 => 0,
        WaveStrategy::Native64 => 1,
        WaveStrategy::Paired64 => 2,
    });
    let FloatMode { denorm32, ieee, dx10_clamp, denorm16, round16 } = *float;
    e.u8(denorm32);
    e.flag(ieee);
    e.flag(dx10_clamp);
    e.u8(denorm16);
    e.u8(round16);
    let HostFloatCaps {
        denorm_preserve_f32,
        denorm_flush_to_zero_f32,
        signed_zero_inf_nan_preserve_f32,
        subgroup_uniform_control_flow,
        subgroup_broadcast_dynamic_id,
        shader_fma_f32,
    } = *host;
    for f in [
        denorm_preserve_f32,
        denorm_flush_to_zero_f32,
        signed_zero_inf_nan_preserve_f32,
        subgroup_uniform_control_flow,
        subgroup_broadcast_dynamic_id,
        shader_fma_f32,
    ] {
        e.flag(f);
    }
    let PushLayout { path, image_offset, image_bytes, constant_offset, heap_stride, bda_stride, max_bytes, window_offset } =
        *push;
    e.u8(match path {
        ConstantPath::HeapPushAddress => 0,
        ConstantPath::PushUbo => 1,
        ConstantPath::Bda => 2,
    });
    for v in [image_offset, image_bytes, constant_offset, heap_stride, bda_stride, max_bytes] {
        e.u32(v);
    }
    e.opt(&window_offset, |e, w| e.u32(*w));
    let EntryAbi { sgprs, local_id_vgprs, lds_bytes, vgprs } = abi;
    e.list(sgprs, |e, s| {
        let UserSgprBinding { sgpr, source } = *s;
        e.u8(sgpr);
        match source {
            SgprSource::Push { offset } => {
                e.u8(0);
                e.u32(offset);
            }
            SgprSource::BankAddress { bank } => {
                e.u8(1);
                e.u32(bank);
            }
            SgprSource::WorkgroupId { axis } => {
                e.u8(2);
                e.u8(axis);
            }
            SgprSource::Const(c) => {
                e.u8(3);
                e.u32(c);
            }
        }
    });
    for v in local_id_vgprs {
        e.opt(v, |e, n| e.u8(*n));
    }
    e.u32(*lds_bytes);
    e.list(vgprs, |e, v| {
        let UserVgprBinding { vgpr, source } = *v;
        e.u8(vgpr);
        match source {
            VgprSource::VertexIndex => e.u8(0),
            VgprSource::InstanceIndex => e.u8(1),
            VgprSource::InvocationId => e.u8(2),
            VgprSource::PrimitiveId => e.u8(3),
            VgprSource::SampleId => e.u8(4),
            VgprSource::FrontFace => e.u8(5),
            VgprSource::FragCoord { axis } => {
                e.u8(6);
                e.u8(axis);
            }
            VgprSource::Bary { mode, axis } => {
                e.u8(7);
                e.u8(bary_tag(mode));
                e.u8(axis);
            }
            VgprSource::Const(c) => {
                e.u8(8);
                e.u32(c);
            }
        }
    });
    for v in local_size {
        e.u32(*v);
    }
    e.flag(*fast_ftz);
    e.flag(*allow_unrooted_bda);
    let MeshOutput { max_vertices, max_primitives, topology } = *mesh;
    e.u32(max_vertices);
    e.u32(max_primitives);
    e.u8(match topology {
        MeshTopology::Points => 0,
        MeshTopology::Lines => 1,
        MeshTopology::Triangles => 2,
    });
    e.list(image_types, |e, (s, t)| {
        enc_source(e, s);
        e.u8(sampled_tag(*t));
    });
    let TargetCaps {
        float16,
        float16_controls,
        nonuniform_indexing,
        cube_array,
        sample_rate_shading,
        clip_cull_distance,
        stencil_export,
        geometry_shader,
        max_patch_components,
    } = *target;
    for f in [
        float16,
        float16_controls,
        nonuniform_indexing,
        cube_array,
        sample_rate_shading,
        clip_cull_distance,
        stencil_export,
        geometry_shader,
    ] {
        e.flag(f);
    }
    e.u32(max_patch_components);
    let StageIo { pos, clip_mask, cull_mask, links, defaults, mrt } = io;
    for p in pos {
        match *p {
            PosSlot::Unused => e.u8(0),
            PosSlot::Position => e.u8(1),
            PosSlot::PointSize => e.u8(2),
            PosSlot::ClipCull { first } => {
                e.u8(3);
                e.u8(first);
            }
        }
    }
    e.u8(*clip_mask);
    e.u8(*cull_mask);
    e.list(links, |e, l| {
        let ParamLink { attr, slot, flat } = *l;
        e.u8(attr);
        e.u8(slot);
        e.flag(flat);
    });
    e.list(defaults, |e, (attr, d)| {
        e.u8(*attr);
        e.u8(*d);
    });
    for t in mrt {
        e.opt(t, |e, t| e.u8(sampled_tag(*t)));
    }
    e.list(tables, |e, t| {
        let DescTable { bank, offset, stride, len } = *t;
        for v in [bank, offset, stride, len] {
            e.u32(v);
        }
    });
}

fn enc_binding(e: &mut Enc, b: &BindingDesc) {
    let BindingDesc {
        push,
        banks,
        buffers,
        images,
        samplers,
        bda,
        lds_bytes,
        local_size,
        required_subgroup_size,
        full_subgroups,
        float,
    } = b;
    e.list(push, |e, f| {
        let PushField { offset, bytes } = *f;
        e.u32(offset);
        e.u32(bytes);
    });
    e.list(banks, |e, b| {
        let BankBinding { bank, binding, push_offset } = *b;
        e.u32(bank);
        e.opt(&binding, |e, v| e.u32(*v));
        e.opt(&push_offset, |e, v| e.u32(*v));
    });
    e.list(buffers, |e, b| {
        let BufferBinding { binding, source, writable, atomic } = *b;
        e.u32(binding);
        enc_source(e, &source);
        e.flag(writable);
        e.flag(atomic);
    });
    e.list(images, |e, b| {
        let ImageBinding { binding, source, dim, kind, count, stride } = *b;
        e.u32(binding);
        enc_source(e, &source);
        e.u8(dim_tag(dim));
        e.u8(kind_tag(kind));
        e.u32(count);
        e.u32(stride);
    });
    e.list(samplers, |e, b| {
        let SamplerBinding { binding, source, count, stride } = *b;
        e.u32(binding);
        enc_source(e, &source);
        e.u32(count);
        e.u32(stride);
    });
    e.list(bda, |e, b| {
        let BdaRange { source, writable, atomic } = *b;
        enc_source(e, &source);
        e.flag(writable);
        e.flag(atomic);
    });
    e.u32(*lds_bytes);
    for v in local_size {
        e.u32(*v);
    }
    e.opt(required_subgroup_size, |e, v| e.u32(*v));
    e.flag(*full_subgroups);
    let FloatModes {
        denorm_preserve,
        denorm_flush_to_zero,
        signed_zero_inf_nan_preserve,
        software_flush,
        host_divergent,
        denorm_preserve16,
        signed_zero_inf_nan_preserve16,
    } = *float;
    for f in [
        denorm_preserve,
        denorm_flush_to_zero,
        signed_zero_inf_nan_preserve,
        software_flush,
        host_divergent,
        denorm_preserve16,
        signed_zero_inf_nan_preserve16,
    ] {
        e.flag(f);
    }
}

fn dec_binding(d: &mut Dec<'_>) -> Option<BindingDesc> {
    let push = d.list(|d| Some(PushField { offset: d.u32()?, bytes: d.u32()? }))?;
    let banks = d.list(|d| {
        Some(BankBinding { bank: d.u32()?, binding: d.opt(Dec::u32)?, push_offset: d.opt(Dec::u32)? })
    })?;
    let buffers = d.list(|d| {
        Some(BufferBinding { binding: d.u32()?, source: dec_source(d)?, writable: d.flag()?, atomic: d.flag()? })
    })?;
    let images = d.list(|d| {
        Some(ImageBinding {
            binding: d.u32()?,
            source: dec_source(d)?,
            dim: dec_dim(d)?,
            kind: dec_kind(d)?,
            count: d.u32()?,
            stride: d.u32()?,
        })
    })?;
    let samplers = d.list(|d| {
        Some(SamplerBinding { binding: d.u32()?, source: dec_source(d)?, count: d.u32()?, stride: d.u32()? })
    })?;
    let bda = d.list(|d| Some(BdaRange { source: dec_source(d)?, writable: d.flag()?, atomic: d.flag()? }))?;
    let lds_bytes = d.u32()?;
    let local_size = [d.u32()?, d.u32()?, d.u32()?];
    let required_subgroup_size = d.opt(Dec::u32)?;
    let full_subgroups = d.flag()?;
    let float = FloatModes {
        denorm_preserve: d.flag()?,
        denorm_flush_to_zero: d.flag()?,
        signed_zero_inf_nan_preserve: d.flag()?,
        software_flush: d.flag()?,
        host_divergent: d.flag()?,
        denorm_preserve16: d.flag()?,
        signed_zero_inf_nan_preserve16: d.flag()?,
    };
    Some(BindingDesc {
        push,
        banks,
        buffers,
        images,
        samplers,
        bda,
        lds_bytes,
        local_size,
        required_subgroup_size,
        full_subgroups,
        float,
    })
}

/// The cache key of one lift: the canonical encoding of (config, code) and its FNV-1a 64.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShaderKey {
    /// FNV-1a 64 of `bytes` (the entry's file name).
    pub hash: u64,
    /// Canonical key bytes, compared in full on every hit.
    pub bytes: Box<[u8]>,
}

impl ShaderKey {
    /// Key of lifting `code` under `cfg`.
    pub fn new(code: &[u32], cfg: &LiftConfig) -> Self {
        let mut e = Enc(Vec::with_capacity(256 + 4 * code.len()));
        e.0.extend_from_slice(b"IBK1");
        enc_config(&mut e, cfg);
        e.len(code.len());
        for w in code {
            e.u32(*w);
        }
        Self { hash: fnv(FNV_BASIS, &e.0), bytes: e.0.into_boxed_slice() }
    }
}

/// Why a cache file was not used (spec 15 §4, in check order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum L1Reject {
    /// The file exists but could not be read.
    Io,
    /// Shorter than the header or over 16 MiB.
    Size,
    /// Wrong magic.
    Magic,
    /// Unknown file format.
    Format,
    /// Written by another decoder or lifter schema.
    Schema,
    /// The length fields do not add up to the file length.
    Layout,
    /// Checksum mismatch (corruption).
    Checksum,
    /// The stored key is not the requested one (hash collision or a misplaced file).
    Key,
    /// The binding description does not decode, or bytes trail it.
    Binding,
    /// The payload is not SPIR-V (or failed re-validation).
    Spirv,
}

impl L1Reject {
    const fn index(self) -> usize {
        match self {
            Self::Io => 0,
            Self::Size => 1,
            Self::Magic => 2,
            Self::Format => 3,
            Self::Schema => 4,
            Self::Layout => 5,
            Self::Checksum => 6,
            Self::Key => 7,
            Self::Binding => 8,
            Self::Spirv => 9,
        }
    }
}

/// Where a result came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum L1Source {
    /// The in-process map.
    Memory,
    /// A validated cache file.
    Disk,
    /// A cold lift.
    Lifted,
}

/// Cache counters since [`L1Cache::open`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct L1Stats {
    /// Memory hits.
    pub memory: u64,
    /// Disk hits.
    pub disk: u64,
    /// Cold lifts that succeeded.
    pub lifted: u64,
    /// Rejected files, indexed in [`L1Reject`] declaration order (see [`L1Stats::rejected`]).
    pub rejects: [u64; 10],
    /// Entries that could not be written (the cache is best effort).
    pub write_errors: u64,
}

impl L1Stats {
    /// Files rejected for `reason`.
    pub const fn rejected(&self, reason: L1Reject) -> u64 {
        self.rejects[reason.index()]
    }

    /// Results served from `source`.
    pub const fn hits(&self, source: L1Source) -> u64 {
        match source {
            L1Source::Memory => self.memory,
            L1Source::Disk => self.disk,
            L1Source::Lifted => self.lifted,
        }
    }
}

fn checksum(file: &[u8]) -> u64 {
    let head = file.get(..40).unwrap_or(file);
    fnv(fnv(FNV_BASIS, head), file.get(HEADER..).unwrap_or(&[]))
}

/// Serialises one entry.
fn encode_file(key: &ShaderKey, out: &LiftOutput) -> Vec<u8> {
    let mut binding = Enc::default();
    enc_binding(&mut binding, &out.binding);
    let mut f = Enc(Vec::with_capacity(HEADER + key.bytes.len() + 4 * out.spirv.len() + binding.0.len()));
    f.0.extend_from_slice(&MAGIC);
    f.u32(FORMAT);
    f.0.extend_from_slice(&biscuit_isa::SCHEMA_VERSION.to_le_bytes());
    f.0.extend_from_slice(&crate::SCHEMA_VERSION.to_le_bytes());
    f.0.extend_from_slice(&key.hash.to_le_bytes());
    f.len(key.bytes.len());
    f.len(out.spirv.len());
    f.len(binding.0.len());
    f.u32(0);
    f.0.extend_from_slice(&[0; 8]);
    f.0.extend_from_slice(&key.bytes);
    for w in &out.spirv {
        f.u32(*w);
    }
    f.0.extend_from_slice(&binding.0);
    let sum = checksum(&f.0).to_le_bytes();
    if let Some(slot) = f.0.get_mut(40..HEADER) {
        slot.copy_from_slice(&sum);
    }
    f.0
}

/// Validates and deserialises one entry for `key`, rejecting in the order of spec 15 §4.
fn decode_file(file: &[u8], key: &ShaderKey) -> Result<LiftOutput, L1Reject> {
    if file.len() < HEADER || file.len() > MAX_FILE {
        return Err(L1Reject::Size);
    }
    let u16_at = |at: usize| file.get(at..at + 2).and_then(|b| b.first_chunk::<2>()).map(|b| u16::from_le_bytes(*b));
    let u32_at = |at: usize| file.get(at..at + 4).and_then(|b| b.first_chunk::<4>()).map(|b| u32::from_le_bytes(*b));
    let u64_at = |at: usize| file.get(at..at + 8).and_then(|b| b.first_chunk::<8>()).map(|b| u64::from_le_bytes(*b));
    if file.get(..8) != Some(&MAGIC[..]) {
        return Err(L1Reject::Magic);
    }
    if u32_at(8) != Some(FORMAT) {
        return Err(L1Reject::Format);
    }
    if (u16_at(12), u16_at(14)) != (Some(biscuit_isa::SCHEMA_VERSION), Some(crate::SCHEMA_VERSION)) {
        return Err(L1Reject::Schema);
    }
    let (Some(key_len), Some(words), Some(binding_len), Some(0)) = (u32_at(24), u32_at(28), u32_at(32), u32_at(36)) else {
        return Err(L1Reject::Layout);
    };
    let (key_len, words, binding_len) = (key_len as usize, words as usize, binding_len as usize);
    let spirv_at = HEADER.checked_add(key_len);
    let binding_at = words.checked_mul(4).and_then(|n| spirv_at?.checked_add(n));
    let (Some(spirv_at), Some(binding_at)) = (spirv_at, binding_at) else {
        return Err(L1Reject::Layout);
    };
    if binding_at.checked_add(binding_len) != Some(file.len()) {
        return Err(L1Reject::Layout);
    }
    if u64_at(40) != Some(checksum(file)) {
        return Err(L1Reject::Checksum);
    }
    if file.get(HEADER..spirv_at) != Some(&key.bytes[..]) || u64_at(16) != Some(key.hash) {
        return Err(L1Reject::Key);
    }
    let mut d = Dec { b: file.get(binding_at..).ok_or(L1Reject::Layout)? };
    let binding = dec_binding(&mut d).filter(|_| d.b.is_empty()).ok_or(L1Reject::Binding)?;
    let spirv: Vec<u32> = file
        .get(spirv_at..binding_at)
        .ok_or(L1Reject::Layout)?
        .chunks_exact(4)
        .filter_map(|c| c.first_chunk::<4>().map(|b| u32::from_le_bytes(*b)))
        .collect();
    if spirv.first() != Some(&SPIRV_MAGIC) {
        return Err(L1Reject::Spirv);
    }
    Ok(LiftOutput { spirv, binding })
}

#[derive(Default)]
struct Counters {
    memory: AtomicU64,
    disk: AtomicU64,
    lifted: AtomicU64,
    rejects: [AtomicU64; 10],
    write_errors: AtomicU64,
}

/// Entries sharing one key hash: full key bytes and the result.
type Bucket = Vec<(Box<[u8]>, Arc<LiftOutput>)>;

/// The L1 cache: an in-process map over a directory of entry files. `Send + Sync`; the map sits behind one short
/// lock that is never held across a lift or file I/O.
#[derive(Debug)]
pub struct L1Cache {
    dir: PathBuf,
    mem: Mutex<HashMap<u64, Bucket>>,
    stats: Counters,
    /// `BISCUIT_REQUIRE_SPIRV_VAL` was set when the cache was opened: disk hits are re-validated before use.
    revalidate: bool,
}

impl std::fmt::Debug for Counters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Counters")
    }
}

impl L1Cache {
    /// Opens (creating it if needed) the cache under `dir`; entries live in `<dir>/l1`.
    pub fn open(dir: &Path) -> io::Result<Self> {
        let dir = dir.join("l1");
        fs::create_dir_all(&dir)?;
        let revalidate =
            std::env::var("BISCUIT_REQUIRE_SPIRV_VAL").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Ok(Self { dir, mem: Mutex::default(), stats: Counters::default(), revalidate })
    }

    fn path(&self, key: &ShaderKey) -> PathBuf {
        self.dir.join(format!("{:016x}.l1", key.hash))
    }

    fn scratch(&self, key: &ShaderKey, what: &str) -> PathBuf {
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        self.dir.join(format!("{:016x}.l1.{}.{n}.{what}", key.hash, std::process::id()))
    }

    fn write_exclusive(tmp: &Path, bytes: &[u8]) -> io::Result<()> {
        use io::Write;
        fs::OpenOptions::new().write(true).create_new(true).open(tmp).and_then(|mut f| f.write_all(bytes))
    }

    fn remember(&self, key: &ShaderKey, out: &Arc<LiftOutput>) {
        let mut mem = self.mem.lock().unwrap_or_else(PoisonError::into_inner);
        let bucket = mem.entry(key.hash).or_default();
        if !bucket.iter().any(|(k, _)| *k == key.bytes) {
            bucket.push((key.bytes.clone(), Arc::clone(out)));
        }
    }

    fn reject(&self, why: L1Reject) {
        self.stats.rejects[why.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// Runs `spirv-val` (`SPIRV_VAL`, else `PATH`) for Vulkan 1.3 and 1.4 on `words`; anything but two clean runs is
    /// a failure.
    fn valid(&self, key: &ShaderKey, words: &[u32]) -> bool {
        let tmp = self.scratch(key, "val.tmp");
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let tool = std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into());
        let ok = Self::write_exclusive(&tmp, &bytes).is_ok()
            && ["vulkan1.3", "vulkan1.4"].iter().all(|env| {
                let run = std::process::Command::new(&tool).args(["--target-env", env]).arg(&tmp).output();
                run.is_ok_and(|o| o.status.success())
            });
        let _ = fs::remove_file(&tmp);
        ok
    }

    fn load(&self, key: &ShaderKey) -> Option<Arc<LiftOutput>> {
        let file = match fs::read(self.path(key)) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return None,
            Err(_) => {
                self.reject(L1Reject::Io);
                return None;
            }
        };
        match decode_file(&file, key) {
            Ok(out) if self.revalidate && !self.valid(key, &out.spirv) => {
                self.reject(L1Reject::Spirv);
                None
            }
            Ok(out) => Some(Arc::new(out)),
            Err(why) => {
                self.reject(why);
                None
            }
        }
    }

    /// Writes the entry to a temporary file in the cache directory, then renames it over the final name (an atomic
    /// replace). No `fsync`: a torn file fails its checksum. A failure removes the temporary file and is only counted.
    fn store(&self, key: &ShaderKey, out: &LiftOutput) {
        let tmp = self.scratch(key, "tmp");
        let bytes = encode_file(key, out);
        let written = Self::write_exclusive(&tmp, &bytes).and_then(|()| fs::rename(&tmp, self.path(key)));
        if written.is_err() {
            let _ = fs::remove_file(&tmp);
            self.stats.write_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn lookup(&self, key: &ShaderKey) -> Option<(Arc<LiftOutput>, L1Source)> {
        let hit = {
            let mem = self.mem.lock().unwrap_or_else(PoisonError::into_inner);
            mem.get(&key.hash).and_then(|b| b.iter().find(|(k, _)| *k == key.bytes)).map(|(_, out)| Arc::clone(out))
        };
        if let Some(out) = hit {
            self.stats.memory.fetch_add(1, Ordering::Relaxed);
            return Some((out, L1Source::Memory));
        }
        let out = self.load(key)?;
        self.remember(key, &out);
        self.stats.disk.fetch_add(1, Ordering::Relaxed);
        Some((out, L1Source::Disk))
    }

    /// The cached result for `key`: memory, then disk. `None` on a miss or a rejected file.
    pub fn get(&self, key: &ShaderKey) -> Option<Arc<LiftOutput>> {
        self.lookup(key).map(|(out, _)| out)
    }

    /// The lift of `code` under `cfg`, from the cache when possible; a cold lift is stored. Lift errors are not cached.
    pub fn get_or_lift(&self, code: &[u32], cfg: &LiftConfig) -> Result<(Arc<LiftOutput>, L1Source), LiftError> {
        let key = ShaderKey::new(code, cfg);
        if let Some(hit) = self.lookup(&key) {
            return Ok(hit);
        }
        self.lift_missed(&key, code, cfg).map(|out| (out, L1Source::Lifted))
    }

    /// Lifts `code` under `cfg` after [`get`](Self::get) missed `key` (its key) and stores the result: a caller that
    /// must know about a miss before lifting skips a second lookup. Lift errors are not cached.
    pub fn lift_missed(&self, key: &ShaderKey, code: &[u32], cfg: &LiftConfig) -> Result<Arc<LiftOutput>, LiftError> {
        let out = Arc::new(crate::lift_program(code, cfg)?);
        self.store(key, &out);
        self.remember(key, &out);
        self.stats.lifted.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    /// Counters since the cache was opened.
    pub fn stats(&self) -> L1Stats {
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let mut rejects = [0; 10];
        for (r, a) in rejects.iter_mut().zip(&self.stats.rejects) {
            *r = get(a);
        }
        L1Stats {
            memory: get(&self.stats.memory),
            disk: get(&self.stats.disk),
            lifted: get(&self.stats.lifted),
            rejects,
            write_errors: get(&self.stats.write_errors),
        }
    }
}

#[cfg(test)]
mod tests;
