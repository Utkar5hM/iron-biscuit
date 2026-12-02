//! Lifter inputs ([`LiftConfig`]), outputs ([`LiftOutput`], [`BindingDesc`]) and the typed error (spec 10 §3).
//!
//! Nothing here names a Vulkan type: `biscuit-gpu` turns a [`BindingDesc`] into pipeline state. [`PushLayout`] mirrors
//! `biscuit-gpu::constants` by value (specs 08/09); `lift` never imports it.

use biscuit_isa::{DecodeError, MaskWidth};
use std::fmt;

mod io;

pub use io::{BaryMode, DescTable, ParamLink, PosSlot, StageIo, TargetCaps, UserVgprBinding, VgprSource};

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
    /// Mesh shader (`MeshEXT`).
    Mesh,
    /// Amplification (task) shader (`TaskEXT`).
    Amplification,
}

impl Stage {
    /// True for every stage that runs one guest lane per host invocation (not compute, mesh or amplification,
    /// spec 10 §5).
    pub const fn is_graphics(self) -> bool {
        !matches!(self, Self::Compute | Self::Mesh | Self::Amplification)
    }

    /// True when the stage can declare `Workgroup` memory (guest LDS): SPIR-V limits that storage class to the
    /// `GLCompute`, `TaskEXT` and `MeshEXT` execution models.
    pub const fn allows_lds(self) -> bool {
        matches!(self, Self::Compute | Self::Mesh | Self::Amplification)
    }

    /// True when the stage may execute `s_barrier` (`OpControlBarrier`): the workgroup stages plus hull
    /// (tessellation control), whose invocations of one patch synchronise with `barrier()`.
    pub const fn allows_barrier(self) -> bool {
        self.allows_lds() || matches!(self, Self::TessControl)
    }
}

/// Output primitive topology of a mesh shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshTopology {
    /// `OutputPoints`.
    Points,
    /// `OutputLinesEXT`.
    Lines,
    /// `OutputTrianglesEXT`.
    Triangles,
}

/// Mesh-shader output limits declared as execution modes (`OutputVertices`, `OutputPrimitivesEXT`, topology).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshOutput {
    /// `OutputVertices` (at least 1).
    pub max_vertices: u32,
    /// `OutputPrimitivesEXT` (at least 1).
    pub max_primitives: u32,
    /// Output topology.
    pub topology: MeshTopology,
}

impl Default for MeshOutput {
    /// One point: the smallest valid declaration (dead-export pruning against device budgets is Slice 9).
    fn default() -> Self {
        Self { max_vertices: 1, max_primitives: 1, topology: MeshTopology::Points }
    }
}

/// Component type an image binding is declared with (`OpTypeImage` sampled type). Guest VGPRs carry raw dwords, so
/// the emitter bitcasts between this type and the IR value type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageSampledType {
    /// 32-bit float (float, unorm and snorm formats).
    Float,
    /// 32-bit unsigned integer.
    Uint,
    /// 32-bit signed integer.
    Sint,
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
    /// FP_DENORM for 16- and 64-bit (RSRC1 `FLOAT_MODE` bits 7:6), same encoding as `denorm32`. Only 3 (no flush)
    /// can be expressed on a host (`DenormPreserve 16`); any other value marks 16-bit float code host-divergent.
    pub denorm16: u8,
    /// FP_ROUND for 16- and 64-bit (RSRC1 `FLOAT_MODE` bits 3:2): 0 = RTE, 3 = RTZ; 1 (RTP) and 2 (RTN) are refused.
    pub round16: u8,
}

impl FloatMode {
    /// Builds the mode from the 8-bit RSRC1 `FLOAT_MODE` field (`round16` = bits 3:2, `denorm32` = bits 5:4,
    /// `denorm16` = bits 7:6) and the two flags.
    pub const fn from_rsrc1(float_mode: u8, ieee: bool, dx10_clamp: bool) -> Self {
        Self {
            denorm32: (float_mode >> 4) & 3,
            ieee,
            dx10_clamp,
            denorm16: (float_mode >> 6) & 3,
            round16: (float_mode >> 2) & 3,
        }
    }
}

impl Default for FloatMode {
    fn default() -> Self {
        Self { denorm32: 3, ieee: true, dx10_clamp: true, denorm16: 3, round16: 0 }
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
    /// Byte offset (8-aligned) of the guest-window record that [`LiftConfig::allow_unrooted_bda`] accesses are rebased
    /// through: guest window base `u64` at `+0`, host device address of that base `u64` at `+8`, window size in
    /// bytes `u64` at `+16` ([`WINDOW_RECORD_BYTES`]). `None` (default): no record, so unrooted addresses are refused
    /// even under `allow_unrooted_bda`.
    pub window_offset: Option<u32>,
}

/// Size of the push-data window record ([`PushLayout::window_offset`]).
pub const WINDOW_RECORD_BYTES: u32 = 24;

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
            window_offset: None,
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
    /// Guest LDS allocation in bytes (RSRC2 `LDS_SIZE`); in [`Stage::TessControl`] one patch's shared region.
    pub lds_bytes: u32,
    /// Entry VGPRs of a graphics stage (spec 15 §3).
    pub vgprs: Vec<UserVgprBinding>,
}

/// Everything the lifter needs besides the code.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LiftConfig {
    /// Stage.
    pub stage: Stage,
    /// Guest wave width.
    pub wave: MaskWidth,
    /// Host mapping of guest waves (ignored in graphics stages: one guest lane per invocation at both widths).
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
    /// Skip mode-driven software FP32 flushes (static or dynamic guest flush modes the host cannot express): smaller,
    /// faster SPIR-V whose denormal results may differ from the guest (reported as `host_divergent`). The op-forced
    /// flushes of `rcp`/`rsq`/`sqrt`/`exp`/`log` stay. `false` (default) keeps strict parity for the oracle.
    pub fast_ftz: bool,
    /// Accept device addresses that do not trace to a declared root (pointers loaded from memory: BVH nodes, scene
    /// tables) and buffer descriptors read at wave-uniform dynamic constant-bank offsets. They are reported as
    /// [`DescSource::WindowRelative`] / [`DescSource::DynamicBank`] roots, which the runtime must cover with a
    /// conservative whole-window bind-timeline wait. Such a guest address is never dereferenced as is: the shader
    /// rebases it through the window record at [`PushLayout::window_offset`] (`host + (g - guest)`) and accesses it
    /// only when the whole 4-byte access lies inside the window and is 4-byte aligned (else loads read 0, stores and
    /// atomics are dropped). Without a window record they are refused. `false` (default) fails closed (I3).
    pub allow_unrooted_bda: bool,
    /// Mesh-shader output declaration ([`Stage::Mesh`] only).
    pub mesh: MeshOutput,
    /// Sampled type per image descriptor location; images not listed are `Float`, except atomics (`Uint`).
    pub image_types: Vec<(DescSource, ImageSampledType)>,
    /// Host features the lowering may use.
    pub target: TargetCaps,
    /// Graphics stage linkage (exports and interpolated inputs).
    pub io: StageIo,
    /// Guest descriptor tables (bindless T# / S# at run-time bank offsets).
    pub tables: Vec<DescTable>,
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
            fast_ftz: false,
            allow_unrooted_bda: false,
            mesh: MeshOutput::default(),
            image_types: Vec::new(),
            target: TargetCaps::default(),
            io: StageIo::default(),
            tables: Vec::new(),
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
    /// Buffer descriptors read from constant bank `bank` at a wave-uniform run-time offset; the accesses go through
    /// the descriptor's base address, rebased through the window (BDA roots only, [`LiftConfig::allow_unrooted_bda`]).
    /// Only raw V#s are in bounds [A: RDNA2 ISA buffer resource]: `TYPE` (word 3 `[31:30]`) 0, `ADD_TID_ENABLE`
    /// (word 3 `[23]`) 0, `SWIZZLE_ENABLE` (word 1 `[31]`) 0, `STRIDE` 0 and `OOB_SELECT` (word 3 `[29:28]`) 3
    /// (in range when `offset + 4 <= num_records`) or 2 (in range when `num_records != 0`). Structured modes 0 / 1
    /// and every other encoding are out of range: loads read 0, stores and atomics are dropped.
    DynamicBank {
        /// Bank.
        bank: u32,
    },
    /// A device address loaded from memory or otherwise not traceable to declared entry state: anywhere in the guest
    /// GPU window (BDA roots only, [`LiftConfig::allow_unrooted_bda`]).
    WindowRelative,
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
    /// Cube (sampled by a direction rebuilt from the guest's face-relative `(s, t, face)`; texel access goes
    /// through a [`ImageDim::D2Array`] binding of the same T#).
    Cube,
    /// Cube array (cube sampling when the target has `cube_array`; the layer is the fourth coordinate).
    CubeArray,
    /// 1D array.
    D1Array,
    /// 2D multisample.
    D2Ms,
    /// 2D multisample array.
    D2MsArray,
}

impl ImageDim {
    /// From the MIMG `DIM` field (`SQ_RSRC_IMG_*`: 1D, 2D, 3D, Cube, 1D array, 2D array, 2D MSAA, 2D MSAA array).
    pub const fn from_mimg(dim: u8) -> Option<Self> {
        Some(match dim {
            0 => Self::D1,
            1 => Self::D2,
            2 => Self::D3,
            3 => Self::Cube,
            4 => Self::D1Array,
            5 => Self::D2Array,
            6 => Self::D2Ms,
            7 => Self::D2MsArray,
            _ => return None,
        })
    }

    /// Address dwords of the texel coordinate (including the array slice, cube face and MSAA fragment index).
    pub const fn coords(self) -> usize {
        match self {
            Self::D1 => 1,
            Self::D2 | Self::D1Array => 2,
            Self::D3 | Self::Cube | Self::CubeArray | Self::D2Array | Self::D2Ms => 3,
            Self::D2MsArray => 4,
        }
    }

    /// Cube or cube array.
    pub const fn is_cube(self) -> bool {
        matches!(self, Self::Cube | Self::CubeArray)
    }

    /// Multisampled: the last coordinate dword is the fragment (sample) index.
    pub const fn is_ms(self) -> bool {
        matches!(self, Self::D2Ms | Self::D2MsArray)
    }

    /// Gradient axes (`dx`/`dy` pairs per axis) of a derivative sample.
    pub const fn grad_axes(self) -> usize {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D3 => 3,
            _ => 2,
        }
    }
}

/// How an image binding is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageKind {
    /// Sampled image: read through a sampler, or texel-fetched (`OpImageFetch`) when the program only loads it.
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
    /// Descriptors in the binding: 1, or the length of a bindless table (`source` is then its element 0).
    pub count: u32,
    /// Guest bytes between consecutive elements of a table (0 for a single descriptor).
    pub stride: u32,
}

impl Default for ImageBinding {
    /// A single sampled 2D descriptor at push offset 0 (`count` 1, `stride` 0).
    fn default() -> Self {
        Self {
            binding: 0,
            source: DescSource::Push { offset: 0 },
            dim: ImageDim::D2,
            kind: ImageKind::Sampled,
            count: 1,
            stride: 0,
        }
    }
}

/// A sampler (S#).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerBinding {
    /// Binding in set 0.
    pub binding: u32,
    /// S# location.
    pub source: DescSource,
    /// Descriptors in the binding: 1, or the length of a bindless table (`source` is then its element 0).
    pub count: u32,
    /// Guest bytes between consecutive elements of a table (0 for a single descriptor).
    pub stride: u32,
}

impl Default for SamplerBinding {
    /// A single descriptor at push offset 0 (`count` 1, `stride` 0).
    fn default() -> Self {
        Self { binding: 0, source: DescSource::Push { offset: 0 }, count: 1, stride: 0 }
    }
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
    /// `DenormPreserve 16` declared.
    pub denorm_preserve16: bool,
    /// `SignedZeroInfNanPreserve 16` declared.
    pub signed_zero_inf_nan_preserve16: bool,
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
    /// The program needs a host feature [`TargetCaps`] does not grant.
    MissingCap {
        /// Guest byte offset.
        offset: u32,
        /// Vulkan feature or limit name.
        cap: &'static str,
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
            Self::MissingCap { offset, cap } => write!(f, "{offset:#x}: target lacks `{cap}`"),
        }
    }
}

impl std::error::Error for LiftError {}
