//! Lifter inputs ([`LiftConfig`]), outputs ([`LiftOutput`], [`BindingDesc`]) and the typed error (spec 10 §3).
//!
//! Nothing here names a Vulkan type: `biscuit-gpu` turns a [`BindingDesc`] into pipeline state. [`PushLayout`] mirrors
//! `biscuit-gpu::constants` by value (specs 08/09); `lift` never imports it.

use biscuit_isa::{DecodeError, MaskWidth};
use std::fmt;

/// Pipeline stage of the guest program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Compute shader.
    Compute,
    /// Vertex shader.
    Vertex,
    /// Pixel (fragment) shader.
    Fragment,
    /// Geometry shader.
    Geometry,
    /// Hull (tessellation control) shader.
    TessControl,
    /// Domain (tessellation evaluation) shader.
    TessEval,
    /// Mesh shader.
    Mesh,
}

impl Stage {
    /// True for every stage that is not compute or mesh (one guest lane per host invocation, spec 10 §5).
    pub const fn is_graphics(self) -> bool {
        !matches!(self, Self::Compute | Self::Mesh)
    }
}

/// How guest waves map onto host subgroups (spec 10 §5). The caller picks it from device caps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaveStrategy {
    /// Guest Wave32 on a required subgroup size of 32.
    Native32,
    /// Guest Wave64 on a required subgroup size of 64.
    Native64,
    /// Guest Wave64 on a 32-wide host: each invocation runs guest lanes `s` and `32 + s` (twinned VGPRs).
    Paired64,
}

/// Guest FP32 float mode from RSRC1 `FLOAT_MODE`, `IEEE_MODE` and `DX10_CLAMP` (spec 10 §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FloatMode {
    /// FP_DENORM for 32-bit: 0 flush in and out, 1 flush out, 2 flush in, 3 no flush.
    pub denorm32: u8,
    /// IEEE mode (signalling NaN quieting, `omod` disabled).
    pub ieee: bool,
    /// DX10 clamp (NaN clamps to 0).
    pub dx10_clamp: bool,
}

impl FloatMode {
    /// Builds the mode from the 8-bit RSRC1 `FLOAT_MODE` field (`denorm32` = bits 5:4) and the two flags.
    pub const fn from_rsrc1(float_mode: u8, ieee: bool, dx10_clamp: bool) -> Self {
        Self { denorm32: (float_mode >> 4) & 3, ieee, dx10_clamp }
    }
}

impl Default for FloatMode {
    fn default() -> Self {
        Self { denorm32: 3, ieee: true, dx10_clamp: true }
    }
}

/// Host shader features the emitter depends on (float controls, subgroup and FMA features), read by the caller from
/// the device, never by `lift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HostFloatCaps {
    /// `shaderDenormPreserveFloat32`.
    pub denorm_preserve_f32: bool,
    /// `shaderDenormFlushToZeroFloat32`.
    pub denorm_flush_to_zero_f32: bool,
    /// `shaderSignedZeroInfNanPreserveFloat32`.
    pub signed_zero_inf_nan_preserve_f32: bool,
    /// `shaderSubgroupUniformControlFlow` (`VK_KHR_shader_subgroup_uniform_control_flow`) enabled.
    pub subgroup_uniform_control_flow: bool,
    /// `subgroupBroadcastDynamicId` enabled; without it a non-constant readlane id lowers to a shuffle.
    pub subgroup_broadcast_dynamic_id: bool,
    /// `shaderFmaFloat32` (`VK_KHR_shader_fma`) enabled: `OpFmaKHR` instead of `GLSL.std.450 Fma`.
    pub shader_fma_f32: bool,
}

impl Default for HostFloatCaps {
    /// No float-control modes or FMA extension; subgroup uniform control flow and dynamic broadcast ids present
    /// (both GPUs of the dev machine [M]).
    fn default() -> Self {
        Self {
            denorm_preserve_f32: false,
            denorm_flush_to_zero_f32: false,
            signed_zero_inf_nan_preserve_f32: false,
            subgroup_uniform_control_flow: true,
            subgroup_broadcast_dynamic_id: true,
            shader_fma_f32: false,
        }
    }
}

/// Constant-bank path chosen at device creation (spec 08 §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstantPath {
    /// Descriptor heap, UBO at a push address: block index in push data, UBO declared at binding = bank.
    HeapPushAddress,
    /// Push-descriptor UBO at binding = bank.
    PushUbo,
    /// 64-bit device address in push constants, read as `PhysicalStorageBuffer`.
    Bda,
}

/// Push-data layout, mirrored by value from `biscuit-gpu::constants` (specs 08/09).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PushLayout {
    /// Constant-bank path.
    pub path: ConstantPath,
    /// Start of the image/sampler index region (bytes `0..4` image, `4..8` sampler).
    pub image_offset: u32,
    /// Size of the image/sampler region (16).
    pub image_bytes: u32,
    /// Start of the constant banks (16).
    pub constant_offset: u32,
    /// Push bytes per bank on the heap path (16: 8 B address, 4 B block index).
    pub heap_stride: u32,
    /// Push bytes per bank on the BDA path (8).
    pub bda_stride: u32,
    /// Push bytes available (`maxPushDataSize` / `maxPushConstantsSize`).
    pub max_bytes: u32,
}

impl Default for PushLayout {
    fn default() -> Self {
        Self {
            path: ConstantPath::Bda,
            image_offset: 0,
            image_bytes: 16,
            constant_offset: 16,
            heap_stride: 16,
            bda_stride: 8,
            max_bytes: 256,
        }
    }
}

impl PushLayout {
    /// Push byte offset the shader reads for `bank`: the heap block index (address + 8), the BDA address, or `None`
    /// on the push-UBO path. Fails when the bank does not fit `max_bytes`.
    pub fn bank_push_offset(&self, bank: u32) -> Option<Option<u32>> {
        let (offset, bytes) = match self.path {
            ConstantPath::HeapPushAddress => (self.constant_offset + bank.checked_mul(self.heap_stride)? + 8, 4),
            ConstantPath::Bda => (self.constant_offset + bank.checked_mul(self.bda_stride)?, 8),
            ConstantPath::PushUbo => return Some(None),
        };
        (offset + bytes <= self.max_bytes).then_some(Some(offset))
    }
}

/// Where a user SGPR's initial value comes from (spec 04 A.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SgprSource {
    /// One dword of push data at a byte offset.
    Push {
        /// Byte offset (4-aligned).
        offset: u32,
    },
    /// The 64-bit base address of constant bank `bank` (an SGPR pair: `sgpr`, `sgpr + 1`).
    BankAddress {
        /// Bank index.
        bank: u32,
    },
    /// Workgroup id along an axis (0..=2).
    WorkgroupId {
        /// Axis.
        axis: u8,
    },
    /// A constant.
    Const(u32),
}

/// One declared initial SGPR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UserSgprBinding {
    /// First SGPR.
    pub sgpr: u8,
    /// Value source.
    pub source: SgprSource,
}

/// Declared initial register state of the entry point. Anything not declared starts undefined; an undefined value
/// reaching an address or a branch is [`LiftError::ResourceUnresolved`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct EntryAbi {
    /// User and system SGPRs.
    pub sgprs: Vec<UserSgprBinding>,
    /// VGPR holding the local invocation id per axis (compute), if any.
    pub local_id_vgprs: [Option<u8>; 3],
    /// Guest LDS allocation in bytes (RSRC2 `LDS_SIZE`).
    pub lds_bytes: u32,
}

/// Everything the lifter needs besides the code.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LiftConfig {
    /// Stage.
    pub stage: Stage,
    /// Guest wave width.
    pub wave: MaskWidth,
    /// Host mapping of guest waves.
    pub strategy: WaveStrategy,
    /// Guest float mode.
    pub float: FloatMode,
    /// Host float controls.
    pub host: HostFloatCaps,
    /// Push layout.
    pub push: PushLayout,
    /// Entry ABI.
    pub abi: EntryAbi,
    /// Guest workgroup size.
    pub local_size: [u32; 3],
}

impl Default for LiftConfig {
    fn default() -> Self {
        Self {
            stage: Stage::Compute,
            wave: MaskWidth::Wave32,
            strategy: WaveStrategy::Native32,
            float: FloatMode::default(),
            host: HostFloatCaps::default(),
            push: PushLayout::default(),
            abi: EntryAbi::default(),
            local_size: [32, 1, 1],
        }
    }
}

/// Where a descriptor (V#, T#, S#) or a pointer was loaded from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DescSource {
    /// Constant bank `bank` at byte `offset`.
    Bank {
        /// Bank.
        bank: u32,
        /// Byte offset of the first dword.
        offset: u32,
    },
    /// Push data at byte `offset`.
    Push {
        /// Byte offset of the first dword.
        offset: u32,
    },
    /// The base address of constant bank `bank` itself (BDA pointers only).
    BankBase {
        /// Bank.
        bank: u32,
    },
}

/// A storage buffer the shader accesses through a guest V#.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferBinding {
    /// Binding in set 0.
    pub binding: u32,
    /// V# location.
    pub source: DescSource,
    /// Written by the shader.
    pub writable: bool,
    /// Used by atomics.
    pub atomic: bool,
}

/// Image dimensionality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageDim {
    /// 1D.
    D1,
    /// 2D.
    D2,
    /// 3D.
    D3,
    /// 2D array.
    D2Array,
}

/// How an image binding is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageKind {
    /// Sampled through a sampler.
    Sampled,
    /// Storage image, unknown format.
    Storage,
    /// Storage image with atomics (`R32ui`).
    StorageAtomic,
}

/// An image the shader accesses through a guest T#.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageBinding {
    /// Binding in set 0.
    pub binding: u32,
    /// T# location.
    pub source: DescSource,
    /// Dimensionality.
    pub dim: ImageDim,
    /// Usage.
    pub kind: ImageKind,
}

/// A sampler (S#).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerBinding {
    /// Binding in set 0.
    pub binding: u32,
    /// S# location.
    pub source: DescSource,
}

/// A constant bank the shader reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BankBinding {
    /// Bank index.
    pub bank: u32,
    /// UBO binding in set 0 (heap and push-UBO paths).
    pub binding: Option<u32>,
    /// Push byte offset the shader reads (heap block index or BDA address).
    pub push_offset: Option<u32>,
}

/// A device-address range root the shader dereferences (I3: every address is declared).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BdaRange {
    /// Where the 64-bit base pointer comes from.
    pub source: DescSource,
    /// Written by the shader.
    pub writable: bool,
    /// Used by atomics.
    pub atomic: bool,
}

/// One push-data field the shader reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PushField {
    /// Byte offset.
    pub offset: u32,
    /// Size in bytes (4 or 8).
    pub bytes: u32,
}

/// FP32 float controls the module declares, and whether denormal results may differ from the guest.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FloatModes {
    /// `DenormPreserve 32` declared.
    pub denorm_preserve: bool,
    /// `DenormFlushToZero 32` declared.
    pub denorm_flush_to_zero: bool,
    /// `SignedZeroInfNanPreserve 32` declared.
    pub signed_zero_inf_nan_preserve: bool,
    /// Explicit software flushes were inserted (mixed or dynamic guest mode).
    pub software_flush: bool,
    /// The host cannot express the guest denormal mode: denormal fixtures are host-divergent (Gate 2 item 4).
    pub host_divergent: bool,
}

/// Everything `biscuit-gpu` needs to build a pipeline for the lifted module (descriptor set 0).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct BindingDesc {
    /// Push fields read, ascending offset.
    pub push: Vec<PushField>,
    /// Constant banks read.
    pub banks: Vec<BankBinding>,
    /// Storage buffers.
    pub buffers: Vec<BufferBinding>,
    /// Images.
    pub images: Vec<ImageBinding>,
    /// Samplers.
    pub samplers: Vec<SamplerBinding>,
    /// Device-address roots.
    pub bda: Vec<BdaRange>,
    /// Workgroup (LDS) bytes.
    pub lds_bytes: u32,
    /// Host workgroup size.
    pub local_size: [u32; 3],
    /// `requiredSubgroupSize`, with `REQUIRE_FULL_SUBGROUPS` when `full_subgroups`.
    pub required_subgroup_size: Option<u32>,
    /// `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` needed.
    pub full_subgroups: bool,
    /// Float controls.
    pub float: FloatModes,
}

/// Result of a successful lift.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LiftOutput {
    /// SPIR-V 1.6 words.
    pub spirv: Vec<u32>,
    /// Pipeline-facing description.
    pub binding: BindingDesc,
}

/// Typed lift failure; the lifter never panics and never guesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LiftError {
    /// Decoder failure.
    Decode(DecodeError),
    /// Operation outside the lifted surface.
    UnsupportedOp {
        /// Guest byte offset.
        offset: u32,
        /// Mnemonic or IR operation name.
        op: &'static str,
    },
    /// `s_setpc` / `s_swappc` / `s_call`.
    IndirectBranch {
        /// Guest byte offset.
        offset: u32,
    },
    /// `_b32` and `_b64` EXEC forms mixed, or a mask width that does not match the program.
    MixedWaveWidth {
        /// Guest byte offset.
        offset: u32,
    },
    /// `v_readlane` whose lane index is not wave-uniform.
    NonConstantReadlane {
        /// Guest byte offset.
        offset: u32,
    },
    /// An address, descriptor or branch condition that does not trace to declared state.
    ResourceUnresolved {
        /// Guest byte offset.
        offset: u32,
    },
    /// Irreducible flow over budget.
    IrreducibleCfg {
        /// Entries of the offending SCC.
        entries: u32,
        /// Blocks after dispatch insertion.
        blocks: u32,
    },
    /// Structurizer post-condition `rule` (1..=7) failed at `block`.
    StructureCheck {
        /// Rule number.
        rule: u8,
        /// Output block index.
        block: u32,
    },
    /// Cross-half Wave64 operation in a graphics stage without `Native64`.
    UnsupportedGraphicsWaveOp {
        /// Guest byte offset.
        offset: u32,
        /// Operation.
        op: &'static str,
    },
    /// `s_barrier` in a loop, under a branch, or in irreducible flow under `Paired64`.
    PairedBarrier {
        /// Guest byte offset.
        offset: u32,
    },
    /// `s_barrier` that waves of one workgroup could reach a different number of times (`Native32`/`Native64`).
    DivergentBarrier {
        /// Guest byte offset.
        offset: u32,
    },
    /// More than 128 live twinned VGPRs under `Paired64`.
    ShadowBudget {
        /// Peak live twinned registers.
        live: u32,
    },
    /// Float mode the lifter cannot represent.
    FloatMode {
        /// Why.
        reason: &'static str,
    },
    /// A loop from which no `s_endpgm` is reachable.
    UnboundedLoop {
        /// Block index.
        block: u32,
    },
}

impl From<DecodeError> for LiftError {
    fn from(err: DecodeError) -> Self {
        Self::Decode(err)
    }
}

impl fmt::Display for LiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Decode(e) => write!(f, "decode: {e}"),
            Self::UnsupportedOp { offset, op } => {
                write!(f, "{offset:#x}: unsupported operation `{op}`")
            }
            Self::IndirectBranch { offset } => write!(f, "{offset:#x}: indirect branch"),
            Self::MixedWaveWidth { offset } => write!(f, "{offset:#x}: mixed wave width"),
            Self::NonConstantReadlane { offset } => {
                write!(f, "{offset:#x}: non-uniform readlane index")
            }
            Self::ResourceUnresolved { offset } => {
                write!(f, "{offset:#x}: unresolved resource or undefined state")
            }
            Self::IrreducibleCfg { entries, blocks } => {
                write!(f, "irreducible flow over budget ({entries} entries, {blocks} blocks)")
            }
            Self::StructureCheck { rule, block } => {
                write!(f, "structure rule R{rule} failed at block {block}")
            }
            Self::UnsupportedGraphicsWaveOp { offset, op } => {
                write!(f, "{offset:#x}: cross-half wave op `{op}` in a graphics stage")
            }
            Self::PairedBarrier { offset } => write!(f, "{offset:#x}: barrier in divergent or looping flow (Paired64)"),
            Self::DivergentBarrier { offset } => write!(f, "{offset:#x}: barrier not reached uniformly by the workgroup"),
            Self::ShadowBudget { live } => {
                write!(f, "{live} live twinned VGPRs exceed the 128 budget")
            }
            Self::FloatMode { reason } => write!(f, "float mode: {reason}"),
            Self::UnboundedLoop { block } => write!(f, "block {block} cannot reach s_endpgm"),
        }
    }
}

impl std::error::Error for LiftError {}
