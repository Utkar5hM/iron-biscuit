//! Slice 5 graphics inputs of the lifter (spec 15 §3): host target capabilities, entry VGPR sources, stage I/O linkage
//! and guest descriptor tables. Plain data; nothing here names a Vulkan type.

use super::ImageSampledType;

/// Host features the graphics lowering may rely on, read by the caller from the device. A feature the program needs
/// and the target lacks is [`super::LiftError::MissingCap`], never a silent fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TargetCaps {
    /// `shaderFloat16` (the `Float16` capability; 16-bit integers and 16-bit storage are never needed).
    pub float16: bool,
    /// The Float16 float controls: `shaderSignedZeroInfNanPreserveFloat16`, `shaderDenormPreserveFloat16` and an
    /// independent 16-bit denormal behaviour.
    pub float16_controls: bool,
    /// The two `*ArrayDynamicIndexing` and two `*ArrayNonUniformIndexing` image / sampler features (bindless tables).
    pub nonuniform_indexing: bool,
    /// `imageCubeArray`: cube sampling keeps the array layer (`CubeArray`), else it is dropped (`Cube`).
    pub cube_array: bool,
    /// `sampleRateShading` (`SampleId`, `Sample` interpolation).
    pub sample_rate_shading: bool,
    /// `shaderClipDistance` and `shaderCullDistance`.
    pub clip_cull_distance: bool,
    /// `VK_EXT_shader_stencil_export`.
    pub stencil_export: bool,
    /// `geometryShader`: enables `Geometry` capability for fragment `PrimitiveId`.
    pub geometry_shader: bool,
    /// `maxTessellationControlPerPatchOutputComponents` (the Vulkan minimum is 120).
    pub max_patch_components: u32,
}

impl Default for TargetCaps {
    /// No optional feature; 120 per-patch output components.
    fn default() -> Self {
        Self {
            float16: false,
            float16_controls: false,
            nonuniform_indexing: false,
            cube_array: false,
            sample_rate_shading: false,
            clip_cull_distance: false,
            stencil_export: false,
            geometry_shader: false,
            max_patch_components: 120,
        }
    }
}

/// Barycentric pair a pixel shader interpolates with (perspective or linear, at the sample, centre or centroid).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BaryMode {
    /// Perspective, per sample.
    PerspSample,
    /// Perspective, pixel centre.
    PerspCenter,
    /// Perspective, centroid.
    PerspCentroid,
    /// Linear (no perspective), per sample.
    LinearSample,
    /// Linear, pixel centre.
    LinearCenter,
    /// Linear, centroid.
    LinearCentroid,
}

impl BaryMode {
    /// `NoPerspective` interpolation.
    pub const fn linear(self) -> bool {
        matches!(self, Self::LinearSample | Self::LinearCenter | Self::LinearCentroid)
    }

    /// `Centroid` interpolation.
    pub const fn centroid(self) -> bool {
        matches!(self, Self::PerspCentroid | Self::LinearCentroid)
    }

    /// `Sample` interpolation.
    pub const fn sample(self) -> bool {
        matches!(self, Self::PerspSample | Self::LinearSample)
    }
}

/// Where an entry VGPR's initial value comes from (spec 15 §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VgprSource {
    /// `VertexIndex` ([`super::Stage::Vertex`]).
    VertexIndex,
    /// `InstanceIndex` ([`super::Stage::Vertex`]).
    InstanceIndex,
    /// `InvocationId` ([`super::Stage::TessControl`]).
    InvocationId,
    /// `PrimitiveId` ([`super::Stage::Fragment`]).
    PrimitiveId,
    /// `SampleId` ([`super::Stage::Fragment`], needs `sample_rate_shading`).
    SampleId,
    /// `FrontFacing ? 0xFFFF_FFFF : 0` ([`super::Stage::Fragment`]).
    FrontFace,
    /// One component of `FragCoord` as float bits ([`super::Stage::Fragment`]).
    FragCoord {
        /// Component, 0..=3.
        axis: u8,
    },
    /// One barycentric of a pair ([`super::Stage::Fragment`]); only `v_interp_p1/p2_f32` may read it.
    Bary {
        /// Interpolation mode of the pair.
        mode: BaryMode,
        /// 0 = `i` (the `p1` operand), 1 = `j` (the `p2` operand).
        axis: u8,
    },
    /// A constant.
    Const(u32),
}

/// One declared initial VGPR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UserVgprBinding {
    /// VGPR.
    pub vgpr: u8,
    /// Value source.
    pub source: VgprSource,
}

/// Meaning of one `exp pos0..3` slot, declared by the caller.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PosSlot {
    /// Not exported; an export to it is refused.
    #[default]
    Unused,
    /// `BuiltIn Position` (vec4).
    Position,
    /// `.x` is `BuiltIn PointSize`; other enabled components are refused.
    PointSize,
    /// Component `k` is clip / cull distance `first + k` (`first` is 0 or 4).
    ClipCull {
        /// Index of the first distance of this slot.
        first: u8,
    },
}

/// One vertex-to-pixel link: pixel-shader `attr<attr>` reads vertex-shader `param<slot>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParamLink {
    /// Pixel-shader attribute index (`attrN`).
    pub attr: u8,
    /// Vertex-shader parameter slot (`paramN`), the `Location` on both sides.
    pub slot: u8,
    /// Flat link: raw `uvec4` bits, no interpolation.
    pub flat: bool,
}

/// Stage input / output linkage; the same value goes to both stages of a pair, so `Location`, type and flatness match
/// by construction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StageIo {
    /// Meaning of `exp pos0..3`.
    pub pos: [PosSlot; 4],
    /// Distances (bit `d` = distance `d`) written to `ClipDistance`, in ascending order.
    pub clip_mask: u8,
    /// Distances written to `CullDistance`, in ascending order (a distance in both masks is a clip distance).
    pub cull_mask: u8,
    /// Parameter links.
    pub links: Vec<ParamLink>,
    /// `(attr, d)`: an unlinked attribute reads the constant `d` = 0..=3:
    /// `(0,0,0,0)`, `(0,0,0,1)`, `(1,1,1,0)`, `(1,1,1,1)`.
    pub defaults: Vec<(u8, u8)>,
    /// Component type of each colour target `mrt0..7` (`None`: an export to it is refused).
    pub mrt: [Option<ImageSampledType>; 8],
}

impl Default for StageIo {
    /// `pos0` is the position; nothing else is declared.
    fn default() -> Self {
        Self {
            pos: [PosSlot::Position, PosSlot::Unused, PosSlot::Unused, PosSlot::Unused],
            clip_mask: 0,
            cull_mask: 0,
            links: Vec::new(),
            defaults: Vec::new(),
            mrt: [None; 8],
        }
    }
}

impl StageIo {
    /// The link feeding pixel-shader attribute `attr`.
    pub fn link(&self, attr: u8) -> Option<&ParamLink> {
        self.links.iter().find(|l| l.attr == attr)
    }

    /// True when a link with `slot` is flat (the parameter is declared `uvec4`).
    pub fn flat_slot(&self, slot: u8) -> bool {
        self.links.iter().any(|l| l.slot == slot && l.flat)
    }
}

/// A guest descriptor table inside a constant bank: `len` descriptors of `stride` bytes from byte `offset`. A T# or S#
/// loaded at a run-time bank offset must fall in one (bindless, spec 15 §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescTable {
    /// Bank.
    pub bank: u32,
    /// Byte offset of element 0.
    pub offset: u32,
    /// Bytes per element.
    pub stride: u32,
    /// Elements.
    pub len: u32,
}
