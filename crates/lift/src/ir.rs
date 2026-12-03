//! Typed IR (spec 10 §3): one [`Function`] of [`Block`]s holding [`Inst`]s over SSA [`Value`]s.
//!
//! The same data structure carries two forms. In *register form* guest registers and structurizer flags are
//! [`Var`]s read and written with [`IrOp::LoadVar`] / [`IrOp::StoreVar`]; in *SSA form* (after
//! [`crate::ssa::construct`]) no variable access remains and joins carry [`IrOp::Phi`]. Registers are untyped dwords:
//! ops bitcast explicitly. Lane-varying memory ops take their EXEC predicate (a lane [`Ty::Bool`]) as the last
//! argument; scalar ops never do.

use crate::config::{BaryMode, ImageDim};
use biscuit_isa::ExpTarget;
use std::sync::Arc;

/// Scalar component type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Scalar {
    /// Boolean.
    Bool,
    /// 32-bit unsigned.
    U32,
    /// 32-bit signed.
    I32,
    /// IEEE binary32.
    F32,
    /// 64-bit unsigned.
    U64,
    /// 64-bit signed.
    I64,
    /// IEEE binary64.
    F64,
    /// IEEE binary16 (one half of a dword, reached by a `U32 <-> Vec2(F16)` bitcast: component 0 is the low half).
    F16,
}

/// IR value type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Ty {
    /// Boolean (lane predicate, SCC).
    Bool,
    /// 32-bit unsigned.
    U32,
    /// 32-bit signed.
    I32,
    /// binary32.
    F32,
    /// 64-bit unsigned.
    U64,
    /// 64-bit signed.
    I64,
    /// binary64.
    F64,
    /// binary16.
    F16,
    /// Two components.
    Vec2(Scalar),
    /// Three components.
    Vec3(Scalar),
    /// Four components.
    Vec4(Scalar),
    /// Wave32 lane mask (EXEC, VCC, compare results read as SGPRs).
    Mask32,
    /// Wave64 lane mask.
    Mask64,
}

impl Scalar {
    /// The scalar as a [`Ty`].
    pub const fn ty(self) -> Ty {
        match self {
            Self::Bool => Ty::Bool,
            Self::U32 => Ty::U32,
            Self::I32 => Ty::I32,
            Self::F32 => Ty::F32,
            Self::U64 => Ty::U64,
            Self::I64 => Ty::I64,
            Self::F64 => Ty::F64,
            Self::F16 => Ty::F16,
        }
    }
}

impl Ty {
    /// Component type (`self` for scalars and masks).
    pub const fn elem(self) -> Ty {
        match self {
            Self::Vec2(s) | Self::Vec3(s) | Self::Vec4(s) => s.ty(),
            other => other,
        }
    }

    /// Component count.
    pub const fn components(self) -> u32 {
        match self {
            Self::Vec2(_) => 2,
            Self::Vec3(_) => 3,
            Self::Vec4(_) => 4,
            _ => 1,
        }
    }

    /// Vector of `n` (1..=4) components of `s`.
    pub const fn vec(s: Scalar, n: u32) -> Ty {
        match n {
            2 => Self::Vec2(s),
            3 => Self::Vec3(s),
            4 => Self::Vec4(s),
            _ => s.ty(),
        }
    }

    /// Bit width of a component (Bool counts as 32).
    pub const fn bits(self) -> u32 {
        match self.elem() {
            Self::U64 | Self::I64 | Self::F64 | Self::Mask64 => 64,
            Self::F16 => 16,
            _ => 32,
        }
    }

    /// Floating-point component.
    pub const fn is_float(self) -> bool {
        matches!(self.elem(), Self::F32 | Self::F64 | Self::F16)
    }

    /// Mask of all lanes for a mask type, or the all-ones pattern of an integer.
    pub const fn ones(self) -> u64 {
        if self.bits() == 64 { u64::MAX } else { u32::MAX as u64 }
    }
}

macro_rules! id_type {
    ($(#[$m:meta])* $name:ident) => {
        $(#[$m])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);

        impl $name {
            /// Index into the owning table.
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

id_type!(
    /// SSA value.
    Value
);
id_type!(
    /// Basic block.
    BlockId
);
id_type!(
    /// Register-form variable.
    Var
);

/// Integer comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntCmp {
    /// ==
    Eq,
    /// !=
    Ne,
    /// unsigned <
    ULt,
    /// unsigned <=
    ULe,
    /// unsigned >
    UGt,
    /// unsigned >=
    UGe,
    /// signed <
    SLt,
    /// signed <=
    SLe,
    /// signed >
    SGt,
    /// signed >=
    SGe,
}

/// Float comparison (ordered `O*` false on NaN, unordered `U*` true on NaN).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatCmp {
    /// ordered ==
    OEq,
    /// ordered !=
    ONe,
    /// ordered <
    OLt,
    /// ordered <=
    OLe,
    /// ordered >
    OGt,
    /// ordered >=
    OGe,
    /// unordered ==
    UEq,
    /// unordered !=
    UNe,
    /// unordered <
    ULt,
    /// unordered <=
    ULe,
    /// unordered >
    UGt,
    /// unordered >=
    UGe,
    /// neither is NaN
    Ord,
    /// either is NaN
    Unord,
}

/// Read-modify-write operation of an atomic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    /// add
    Add,
    /// sub
    Sub,
    /// signed min
    SMin,
    /// unsigned min
    UMin,
    /// signed max
    SMax,
    /// unsigned max
    UMax,
    /// and
    And,
    /// or
    Or,
    /// xor
    Xor,
    /// swap
    Exchange,
    /// compare-and-swap: arguments `data` (new), `cmp`
    CmpExchange,
}

/// Built-in input value. Guest-level builtins are rewritten by [`crate::wave64`] into host-level ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Builtin {
    /// Guest lane index in its wave (lane-varying).
    GuestLaneId,
    /// Guest wave index in its workgroup.
    GuestWaveId,
    /// Guest `LocalInvocationId` component (lane-varying).
    GuestLocalId(u8),
    /// Guest EXEC at wave launch (lanes past the workgroup size are 0).
    InitialExec,
    /// `WorkgroupId` component.
    WorkgroupId(u8),
    /// Host `SubgroupLocalInvocationId`.
    SubgroupInvocationId,
    /// Host `SubgroupId`.
    SubgroupId,
    /// `VertexIndex` (vertex stage).
    VertexIndex,
    /// `InstanceIndex` (vertex stage).
    InstanceIndex,
    /// `InvocationId` (tessellation control).
    InvocationId,
    /// `PrimitiveId` (fragment stage).
    PrimitiveId,
    /// `SampleId` (fragment stage).
    SampleId,
    /// `FrontFacing ? 0xFFFF_FFFF : 0` (fragment stage).
    FrontFace,
    /// `FragCoord` component as float bits (fragment stage).
    FragCoord(u8),
    /// Entry barycentric `axis` (0 = `i`, 1 = `j`) of a pair: an opaque value only [`IrOp::InterpP1`] /
    /// [`IrOp::InterpP2`] may read.
    Bary(BaryMode, u8),
    /// `HelperInvocation` at launch (fragment stage, Bool); the launch EXEC bit is its negation.
    HelperInvocation,
    /// High dword of the code address (`s_getpc_b64`): an opaque value, only legal as the high half of a PAL 32-bit
    /// table pointer whose low dword is a declared bank address ([`crate::passes::fold_pairs`] folds the pair).
    CodeHi,
}

/// One `exp` instruction (spec 15 §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExportOp {
    /// Target.
    pub target: ExpTarget,
    /// Component enable mask.
    pub en: u8,
    /// Each source holds two 16-bit halves (colour targets only).
    pub compr: bool,
    /// Last export of its class.
    pub done: bool,
    /// Valid mask: a lane outside EXEC is demoted to a helper invocation before the export.
    pub vm: bool,
}

/// How an [`IrOp::Attr`] reads its stage input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttrMode {
    /// Interpolated with this barycentric pair (a `v_interp_p1_f32` / `v_interp_p2_f32` pair).
    Interp(BaryMode),
    /// The provoking-vertex value (`v_interp_mov_f32 .., p0`): flat links only.
    Flat,
}

/// Screen-space derivative (spec 15 §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DerivKind {
    /// `OpDPdxFine`.
    DxFine,
    /// `OpDPdyFine`.
    DyFine,
    /// `OpDPdxCoarse`.
    DxCoarse,
    /// `OpDPdyCoarse`.
    DyCoarse,
}

/// A resolved descriptor-backed resource slot (index into the binding lists), or a pending descriptor while its dwords
/// are still the leading arguments ([`Res::UNRESOLVED`]: one dword, [`Res::unresolved`]: `n` dwords).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Res(pub u32);

impl Res {
    /// Not yet resolved: argument 0 is the descriptor's first dword.
    pub const UNRESOLVED: Self = Self(u32::MAX);

    /// Not yet resolved: the leading `words` (1..=8) arguments are the descriptor dwords in order (a V# has 4, a T# 8
    /// or 4 with `r128`, an S# 4). Discovery checks that every dword traces to the same descriptor.
    pub const fn unresolved(words: u32) -> Self {
        let w = if words == 0 { 1 } else if words > 8 { 8 } else { words };
        Self(u32::MAX - (w - 1))
    }

    /// Descriptor dwords still carried as arguments, or `None` once resolved.
    pub const fn pending_words(self) -> Option<usize> {
        if self.0 >= u32::MAX - 7 { Some((u32::MAX - self.0) as usize + 1) } else { None }
    }
}

/// Image resource and shape. For a sample, `sampler` is resolved alongside (its dwords follow the image's while
/// unresolved).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImgRes {
    /// Image slot.
    pub image: Res,
    /// Sampler slot (samples only).
    pub sampler: Res,
    /// Dimensionality.
    pub dim: ImageDim,
    /// Bindless element indices carried as leading arguments once resolved: bit 0 the image's array index, bit 1 the
    /// sampler's (in that order, before the coordinate). 0 for single descriptors.
    pub indexed: u8,
}

impl ImgRes {
    /// An image access with pending descriptor dwords (`words` of the T#) and no sampler.
    pub const fn pending(words: u32, dim: ImageDim) -> Self {
        Self { image: Res::unresolved(words), sampler: Res::UNRESOLVED, dim, indexed: 0 }
    }

    /// Leading index arguments of a resolved op.
    pub const fn index_args(self) -> usize {
        (self.indexed & 1) as usize + (self.indexed >> 1 & 1) as usize
    }
}

/// Level-of-detail source of an [`IrOp::ImageSampleOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleLod {
    /// Implicit derivatives (fragment stage only).
    Implicit,
    /// Implicit derivatives plus a bias argument (fragment stage only).
    Bias,
    /// Explicit LOD argument.
    Lod,
    /// Explicit gradients: `dx`, `dy` arguments.
    Grad,
}

/// Shape of an [`IrOp::ImageSampleOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleOp {
    /// LOD source.
    pub lod: SampleLod,
    /// Depth compare: a `dref` argument follows the coordinate; the result is one F32.
    pub dref: bool,
    /// Gather of this component (0..=3) instead of a filtered sample: base level, no LOD argument (`lod` is `Lod`).
    pub gather: Option<u8>,
}

/// IR operation. Argument layouts are listed per variant; `pred` is the lane EXEC predicate.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrOp {
    /// Constant bit pattern of the result type (f32 as bits, Bool as 0/1).
    Const(u64),
    /// Undefined value.
    Undef,
    /// Read a variable (register form).
    LoadVar(Var),
    /// `[value]`: write a variable (register form).
    StoreVar(Var),
    /// Join: one argument per listed predecessor.
    Phi(Vec<BlockId>),
    /// Built-in input.
    Builtin(Builtin),
    /// `[a, b]` wrapping add.
    IAdd,
    /// `[a, b]` wrapping sub.
    ISub,
    /// `[a, b]` low half of the product.
    IMul,
    /// `[a, b]` high half of the unsigned product.
    UMulHi,
    /// `[a, b]` high half of the signed product.
    SMulHi,
    /// `[a, b]` unsigned divide (b != 0).
    UDiv,
    /// `[a, b]` unsigned remainder (b != 0).
    UMod,
    /// `[a, b]` bitwise / logical and.
    And,
    /// `[a, b]` or.
    Or,
    /// `[a, b]` xor.
    Xor,
    /// `[a]` complement.
    Not,
    /// `[a, n]` shift left (n < width).
    Shl,
    /// `[a, n]` logical shift right.
    LShr,
    /// `[a, n]` arithmetic shift right.
    AShr,
    /// `[base, offset, count]` unsigned bitfield extract (32-bit).
    BitExtractU,
    /// `[base, offset, count]` signed bitfield extract (32-bit).
    BitExtractS,
    /// `[base, insert, offset, count]` bitfield insert (32-bit).
    BitInsert,
    /// `[a]` bit reverse (32-bit).
    BitReverse,
    /// `[a]` population count (result U32).
    BitCount,
    /// `[a]` index of the lowest set bit, `u32::MAX` if none.
    FindLsb,
    /// `[a]` index of the highest set bit, `u32::MAX` if none.
    FindMsbU,
    /// `[a]` index of the highest bit differing from the sign, `u32::MAX` if none.
    FindMsbS,
    /// `[a, b]` unsigned min.
    UMin,
    /// `[a, b]` unsigned max.
    UMax,
    /// `[a, b]` signed min.
    SMin,
    /// `[a, b]` signed max.
    SMax,
    /// `[a, b]` integer compare (result Bool).
    ICmp(IntCmp),
    /// `[a, b]` float compare (result Bool).
    FCmp(FloatCmp),
    /// `[a, b]` boolean and.
    LogicalAnd,
    /// `[a, b]` boolean or.
    LogicalOr,
    /// `[a]` boolean not.
    LogicalNot,
    /// `[cond, if_true, if_false]`.
    Select,
    /// `[a, b]`.
    FAdd,
    /// `[a, b]`.
    FSub,
    /// `[a, b]`.
    FMul,
    /// `[a, b]`.
    FDiv,
    /// `[a, b, c]` fused `a * b + c`.
    Fma,
    /// `[a, b]` IEEE minNum.
    FMin,
    /// `[a, b]` IEEE maxNum.
    FMax,
    /// `[a]`.
    FAbs,
    /// `[a]`.
    FNeg,
    /// `[a]`.
    Floor,
    /// `[a]`.
    Ceil,
    /// `[a]`.
    Trunc,
    /// `[a]` round half to even.
    RoundEven,
    /// `[a]` `a - floor(a)`.
    Fract,
    /// `[a]` (forced FTZ in and out for f32, spec 01 row 16).
    Sqrt,
    /// `[a]` reciprocal square root (forced FTZ).
    InvSqrt,
    /// `[a]` reciprocal (forced FTZ).
    Rcp,
    /// `[a]` `2^a` (forced FTZ).
    Exp2,
    /// `[a]` `log2 a` (forced FTZ).
    Log2,
    /// `[a]` sine of radians.
    Sin,
    /// `[a]` cosine of radians.
    Cos,
    /// `[a, exp]` `a * 2^exp`.
    Ldexp,
    /// `[a]` clamp to [0, 1], NaN to 0.
    Saturate,
    /// `[a, b]` legacy multiply: zero times anything is +0 (spec 01 row 20).
    MulLegacy,
    /// `[a, b, c]` legacy fused multiply-add with zero-wins product.
    FmaLegacy,
    /// `[a]` explicit FTZ: a value with a zero exponent becomes a signed zero.
    DenormFlushF32,
    /// Marker: guest FP32 denorm mode changes to the payload (`s_denorm_mode`, `s_setreg MODE`).
    SetFloatMode(u8),
    /// `[a]` float to unsigned.
    ConvFToU,
    /// `[a]` float to signed.
    ConvFToS,
    /// `[a]` unsigned to float.
    ConvUToF,
    /// `[a]` signed to float.
    ConvSToF,
    /// `[a]` float width change.
    FConvert,
    /// `[a]` zero-extend / truncate.
    UConvert,
    /// `[a]` sign-extend / truncate.
    SConvert,
    /// `[a]` same-width reinterpretation.
    Bitcast,
    /// `[c0, c1, ..]` build a vector.
    Construct,
    /// `[v]` component.
    Extract(u32),
    /// `[lo, hi]` 64-bit from two dwords.
    MakeU64,
    /// `[a]` low dword of a 64-bit value.
    U64Lo,
    /// `[a]` high dword of a 64-bit value.
    U64Hi,
    /// `[mask]` this lane's bit of a guest mask (lane Bool).
    LaneActive,
    /// `[pred]` guest-wide mask of lanes whose predicate is set (wave-uniform mask).
    Ballot,
    /// `[value, lane]` value of a uniform lane.
    Readlane,
    /// `[value, exec]` value of the first active lane (lane 0 when EXEC is 0).
    Readfirstlane,
    /// `[old, value, lane]` write one lane.
    Writelane,
    /// `[mask_dword, add]` `v_mbcnt_lo/hi`: popcount of mask bits below this lane plus `add`.
    Mbcnt {
        /// `v_mbcnt_hi` (mask bits 32..63).
        hi: bool,
    },
    /// `[value, sel_lo, sel_hi]` `v_permlane16` / `v_permlanex16` inside each 32-lane half.
    Permlane {
        /// `v_permlanex16` (swap rows).
        x16: bool,
    },
    /// `[byte_addr, data]` `ds_bpermute_b32` / DPP16 fetch: read `data` of lane `(addr >> 2) & 31` inside the reader's own
    /// 32-lane half (gfx1030).
    Bpermute,
    /// `[pred]` host `OpGroupNonUniformBallot` (Vec4 U32).
    SgBallot,
    /// `[value, id]` host broadcast from a dynamically uniform invocation.
    SgBroadcast,
    /// `[value]` host broadcast from the first active invocation.
    SgBroadcastFirst,
    /// `[value, id]` host shuffle.
    SgShuffle,
    /// Push-data dword (or qword for a 64-bit result) at a byte offset.
    PushLoad(u32),
    /// 64-bit base address of a constant bank.
    BankAddress(u32),
    /// `[base_u64, byte_offset]` SMEM dword load; resolved to [`IrOp::UboLoad`].
    ScalarLoad,
    /// `[byte_offset]` constant-bank dword.
    UboLoad(u32),
    /// `[byte_offset]` dword of the guest program image ([`Function::code`]); 0 past its end.
    CodeLoad,
    /// `[addr_u64, pred]` device-address dword load.
    BdaLoad,
    /// `[addr_u64, data, pred]` device-address dword store.
    BdaStore,
    /// `[addr_u64, data, (cmp), pred]` device-address atomic, returns the old value.
    BdaAtomic(AtomicOp),
    /// `[(desc), byte_offset, pred]` storage-buffer dword load.
    BufferLoad(Res),
    /// `[(desc), byte_offset, data, pred]` storage-buffer dword store.
    BufferStore(Res),
    /// `[(desc), byte_offset, data, (cmp), pred]` storage-buffer atomic.
    BufferAtomic(Res, AtomicOp),
    /// `[(desc), coord, (lod), pred]` texel read (Vec4): `OpImageRead` on a storage binding, `OpImageFetch` on a
    /// sampled one (the only form that takes the mip level).
    ImageLoad(ImgRes),
    /// `[(desc), coord, data_vec4, pred]` storage-image write.
    ImageStore(ImgRes),
    /// `[(desc), (sampler), coord, lod, pred]` explicit-LOD sample (Vec4 F32).
    ImageSample(ImgRes),
    /// `[(desc), (sampler), coord, (dref), (bias | lod | dx, dy), pred]` sample or gather (Vec4 F32; F32 for a
    /// non-gather depth compare).
    ImageSampleOp(ImgRes, SampleOp),
    /// `[(desc), lod, pred]` `image_get_resinfo`: size (zero-padded to 3 components) and mip level count (Vec4 U32).
    ImageQuery(ImgRes),
    /// `[(desc), coord, data, pred]` storage-image atomic (`R32ui`).
    ImageAtomic(ImgRes, AtomicOp),
    /// `[byte_addr, pred]` LDS dword load (relaxed Workgroup atomic).
    LdsLoad,
    /// `[byte_addr, data, pred]` LDS dword store (relaxed Workgroup atomic).
    LdsStore,
    /// `[byte_addr, data, (cmp), pred]` LDS atomic.
    LdsAtomic(AtomicOp),
    /// `s_barrier`: workgroup execution and LDS barrier.
    Barrier,
    /// Lockstep LDS fence: subgroup execution and memory barrier (spec 02 inv 11).
    SubgroupBarrier,
    /// `[s0, s1, s2, s3, pred]` `exp`: the four source dwords (0 for disabled components) under the lane predicate.
    Export(ExportOp),
    /// `[i]` `v_interp_p1_f32`: a marker only its [`IrOp::InterpP2`] may read.
    InterpP1 {
        /// Attribute.
        attr: u8,
        /// Channel.
        chan: u8,
    },
    /// `[p1, j, pred]` `v_interp_p2_f32`; resolved to [`IrOp::Attr`] with its `p1`.
    InterpP2 {
        /// Attribute.
        attr: u8,
        /// Channel.
        chan: u8,
    },
    /// Raw dword of pixel-shader input `attr<attr>.<chan>` (interpolated by the host, or flat).
    Attr {
        /// Attribute.
        attr: u8,
        /// Channel.
        chan: u8,
        /// Interpolation.
        mode: AttrMode,
    },
    /// `[value, pred]` value of lane `4q + perm[lane & 3]` of this lane's quad (fragment DPP `quad_perm`); only a
    /// derivative pattern may consume it.
    QuadFetch([u8; 4]),
    /// `[value]` screen-space derivative of an F32.
    Deriv(DerivKind),
    /// `[mask]` `s_wqm`: every lane of a quad with a set lane.
    Wqm,
}

impl IrOp {
    /// True when the op must not be removed even if its result is unused.
    pub fn has_side_effects(&self) -> bool {
        matches!(
            self,
            Self::StoreVar(_)
                | Self::SetFloatMode(_)
                | Self::BdaStore
                | Self::BdaAtomic(_)
                | Self::BufferStore(_)
                | Self::BufferAtomic(..)
                | Self::ImageStore(_)
                | Self::ImageAtomic(..)
                | Self::LdsStore
                | Self::LdsAtomic(_)
                | Self::Barrier
                | Self::SubgroupBarrier
                | Self::Export(_)
        )
    }

    /// True for lane memory ops whose last argument is the EXEC predicate.
    pub fn is_predicated(&self) -> bool {
        matches!(
            self,
            Self::BdaLoad
                | Self::BdaStore
                | Self::BdaAtomic(_)
                | Self::BufferLoad(_)
                | Self::BufferStore(_)
                | Self::BufferAtomic(..)
                | Self::ImageLoad(_)
                | Self::ImageStore(_)
                | Self::ImageSample(_)
                | Self::ImageSampleOp(..)
                | Self::ImageQuery(_)
                | Self::ImageAtomic(..)
                | Self::LdsLoad
                | Self::LdsStore
                | Self::LdsAtomic(_)
                | Self::Export(_)
        )
    }

    /// True for ops whose result depends on the other invocations of the pixel quad (implicit-derivative samples and
    /// explicit derivatives): they need quad-uniform control flow.
    pub fn needs_quad_uniform(&self) -> bool {
        self.is_implicit_sample() || matches!(self, Self::Deriv(_))
    }

    /// True for a sample with implicit derivatives (implicit LOD or bias, not a gather). It has no side effects, and
    /// its derivatives need quad-uniform control flow, so it is emitted outside the EXEC predicate and masked after.
    pub fn is_implicit_sample(&self) -> bool {
        matches!(self, Self::ImageSampleOp(_, s) if s.gather.is_none() && matches!(s.lod, SampleLod::Implicit | SampleLod::Bias))
    }

    /// True for guest cross-lane operations (spec 02 §1.2).
    pub fn is_cross_lane(&self) -> bool {
        matches!(
            self,
            Self::Ballot
                | Self::Readlane
                | Self::Readfirstlane
                | Self::Writelane
                | Self::Mbcnt { .. }
                | Self::Permlane { .. }
                | Self::Bpermute
                | Self::QuadFetch(_)
                | Self::Wqm
        )
    }

    /// Short name used in diagnostics.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Ballot => "ballot",
            Self::Readlane => "v_readlane_b32",
            Self::Readfirstlane => "v_readfirstlane_b32",
            Self::Writelane => "v_writelane_b32",
            Self::Mbcnt { hi: false } => "v_mbcnt_lo_u32_b32",
            Self::Mbcnt { hi: true } => "v_mbcnt_hi_u32_b32",
            Self::Permlane { x16: false } => "v_permlane16_b32",
            Self::Permlane { x16: true } => "v_permlanex16_b32",
            Self::Bpermute => "ds_bpermute_b32",
            Self::LaneActive => "lane mask test",
            Self::Builtin(Builtin::GuestLaneId) => "lane id",
            Self::Builtin(Builtin::GuestWaveId) => "wave id",
            Self::Builtin(Builtin::GuestLocalId(_)) => "local id",
            Self::BitCount => "mask popcount",
            Self::FindLsb => "mask ff1",
            Self::Barrier => "s_barrier",
            Self::LdsLoad | Self::LdsStore | Self::LdsAtomic(_) => "lds",
            Self::Export(_) => "exp",
            Self::InterpP1 { .. } => "v_interp_p1_f32",
            Self::InterpP2 { .. } => "v_interp_p2_f32",
            Self::Attr { .. } => "v_interp_mov_f32",
            Self::QuadFetch(_) => "dpp quad_perm",
            Self::Deriv(_) => "derivative",
            Self::Wqm => "s_wqm",
            Self::Builtin(Builtin::Bary(..)) => "barycentric",
            Self::Builtin(Builtin::CodeHi) => "s_getpc_b64 value used outside a code-constant load",
            Self::Builtin(_) => "entry builtin",
            _ => "ir op",
        }
    }
}

/// One instruction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Inst {
    /// Result value, `None` for void ops.
    pub result: Option<Value>,
    /// Operation.
    pub op: IrOp,
    /// Arguments.
    pub args: Vec<Value>,
    /// Guest byte offset (diagnostics).
    pub offset: u32,
}

/// Block terminator. Guest branches are wave-uniform, so every terminator is host-uniform (spec 02 inv 3).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Terminator {
    /// Unconditional.
    Branch(BlockId),
    /// Two-way on a uniform Bool.
    CondBranch {
        /// Condition.
        cond: Value,
        /// Taken when true.
        t: BlockId,
        /// Taken when false.
        f: BlockId,
    },
    /// Multi-way on a uniform U32 (dispatchers only).
    Switch {
        /// Selector.
        sel: Value,
        /// Default target.
        default: BlockId,
        /// `(literal, target)` cases.
        cases: Vec<(u32, BlockId)>,
    },
    /// `s_endpgm`.
    Return,
    /// No successor (unreachable merge blocks).
    Unreachable,
}

impl Terminator {
    /// Successors in terminator order (may repeat).
    pub fn succs(&self) -> Vec<BlockId> {
        match self {
            Self::Branch(b) => vec![*b],
            Self::CondBranch { t, f, .. } => vec![*t, *f],
            Self::Switch { default, cases, .. } => {
                let mut v = vec![*default];
                v.extend(cases.iter().map(|c| c.1));
                v
            }
            Self::Return | Self::Unreachable => Vec::new(),
        }
    }

    /// Value operands.
    pub fn uses(&self) -> Option<Value> {
        match self {
            Self::CondBranch { cond, .. } => Some(*cond),
            Self::Switch { sel, .. } => Some(*sel),
            _ => None,
        }
    }

    /// Rewrites the value operand.
    pub fn map_uses(&mut self, mut f: impl FnMut(Value) -> Value) {
        match self {
            Self::CondBranch { cond, .. } => *cond = f(*cond),
            Self::Switch { sel, .. } => *sel = f(*sel),
            _ => {}
        }
    }

    /// Rewrites successor block ids.
    pub fn map_targets(&mut self, mut f: impl FnMut(BlockId) -> BlockId) {
        match self {
            Self::Branch(b) => *b = f(*b),
            Self::CondBranch { t, f: e, .. } => {
                *t = f(*t);
                *e = f(*e);
            }
            Self::Switch { default, cases, .. } => {
                *default = f(*default);
                for c in cases {
                    c.1 = f(c.1);
                }
            }
            Self::Return | Self::Unreachable => {}
        }
    }
}

/// Structured-control-flow annotation of a header block (SPIR-V merge instruction).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Merge {
    /// `OpSelectionMerge`.
    Selection(BlockId),
    /// `OpLoopMerge`.
    Loop {
        /// Merge block.
        merge: BlockId,
        /// Continue target.
        cont: BlockId,
    },
}

/// Basic block.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Block {
    /// Body (phis first in SSA form).
    pub insts: Vec<Inst>,
    /// Terminator.
    pub term: Terminator,
    /// Merge instruction, set by the structurizer.
    pub merge: Option<Merge>,
}

/// Role of a variable (diagnostics and the shadow budget).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VarKind {
    /// Guest SGPR.
    Sgpr(u8),
    /// Guest VGPR (twinned under `Paired64`).
    Vgpr(u8),
    /// SCC.
    Scc,
    /// VCC.
    Vcc,
    /// EXEC.
    Exec,
    /// M0.
    M0,
    /// Compiler temporary (demoted SSA value, structurizer flag or selector).
    Temp,
}

/// A register-form variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarInfo {
    /// Type.
    pub ty: Ty,
    /// Wave-uniform (scalar) or lane-varying.
    pub uniform: bool,
    /// Role.
    pub kind: VarKind,
}

/// One function: block 0 is the entry.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Function {
    /// Blocks.
    pub blocks: Vec<Block>,
    /// Type of every value.
    pub values: Vec<Ty>,
    /// Variables.
    pub vars: Vec<VarInfo>,
    /// Guest program image read by [`IrOp::CodeLoad`] (PC-relative constant tables).
    pub code: Arc<[u32]>,
}

/// A lifted program (one entry point).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Module {
    /// Entry function.
    pub func: Function,
}

impl Default for Function {
    fn default() -> Self {
        Self::new()
    }
}

impl Function {
    /// Empty function with an entry block that returns.
    pub fn new() -> Self {
        Self {
            blocks: vec![Block { insts: Vec::new(), term: Terminator::Return, merge: None }],
            values: Vec::new(),
            vars: Vec::new(),
            code: Arc::from(Vec::new()),
        }
    }

    /// Entry block.
    pub const ENTRY: BlockId = BlockId(0);

    /// Appends an empty block that returns.
    pub fn add_block(&mut self) -> BlockId {
        self.blocks.push(Block { insts: Vec::new(), term: Terminator::Return, merge: None });
        BlockId(self.blocks.len() as u32 - 1)
    }

    /// New variable.
    pub fn new_var(&mut self, ty: Ty, uniform: bool, kind: VarKind) -> Var {
        self.vars.push(VarInfo { ty, uniform, kind });
        Var(self.vars.len() as u32 - 1)
    }

    /// New value of type `ty` (not yet defined by an instruction).
    pub fn new_value(&mut self, ty: Ty) -> Value {
        self.values.push(ty);
        Value(self.values.len() as u32 - 1)
    }

    /// Type of a value.
    pub fn ty(&self, v: Value) -> Ty {
        self.values[v.index()]
    }

    /// Block by id.
    pub fn block(&self, b: BlockId) -> &Block {
        &self.blocks[b.index()]
    }

    /// Mutable block by id.
    pub fn block_mut(&mut self, b: BlockId) -> &mut Block {
        &mut self.blocks[b.index()]
    }

    /// Builder positioned at the end of `b`.
    pub fn at(&mut self, b: BlockId) -> Builder<'_> {
        Builder { func: self, block: b, offset: 0 }
    }

    /// Successor lists by block index.
    pub fn succs(&self) -> Vec<Vec<usize>> {
        self.blocks.iter().map(|b| b.term.succs().iter().map(|s| s.index()).collect()).collect()
    }

    /// Predecessor lists by block index, in block order, one entry per edge.
    pub fn preds(&self) -> Vec<Vec<usize>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for (i, b) in self.blocks.iter().enumerate() {
            for s in b.term.succs() {
                preds[s.index()].push(i);
            }
        }
        preds
    }

    /// `(block, index)` of the instruction defining each value.
    pub fn defs(&self) -> Vec<Option<(usize, usize)>> {
        let mut defs = vec![None; self.values.len()];
        for (bi, b) in self.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if let Some(r) = inst.result {
                    defs[r.index()] = Some((bi, ii));
                }
            }
        }
        defs
    }

    /// Defining instruction of `v` given a [`Function::defs`] table.
    pub fn def_inst<'a>(&'a self, defs: &[Option<(usize, usize)>], v: Value) -> Option<&'a Inst> {
        defs.get(v.index()).copied().flatten().map(|(b, i)| &self.blocks[b].insts[i])
    }

    /// Constant payload of `v`, if it is defined by [`IrOp::Const`].
    pub fn const_of(&self, defs: &[Option<(usize, usize)>], v: Value) -> Option<u64> {
        match self.def_inst(defs, v)?.op {
            IrOp::Const(c) => Some(c),
            _ => None,
        }
    }

    /// Collapses `CondBranch` with equal targets into `Branch` and removes blocks unreachable from the entry,
    /// renumbering the rest in their original order.
    pub fn normalize(&mut self) {
        for b in &mut self.blocks {
            if let Terminator::CondBranch { t, f, .. } = b.term {
                if t == f {
                    b.term = Terminator::Branch(t);
                }
            }
        }
        let succs = self.succs();
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![0usize];
        while let Some(b) = stack.pop() {
            if !std::mem::replace(&mut seen[b], true) {
                stack.extend(succs[b].iter().copied());
            }
        }
        if seen.iter().all(|s| *s) {
            return;
        }
        let order: Vec<usize> = (0..self.blocks.len()).filter(|b| seen[*b]).collect();
        self.reorder(&order);
    }

    /// Keeps only blocks in `order`, in that order, remapping every block reference (phi lists included). A phi
    /// entry whose predecessor is dropped goes with its argument: a dropped block is dead, so its edge is too.
    pub fn reorder(&mut self, order: &[usize]) {
        let mut map = vec![u32::MAX; self.blocks.len()];
        for (new, old) in order.iter().enumerate() {
            map[*old] = new as u32;
        }
        let mut old = std::mem::take(&mut self.blocks);
        for &o in order {
            let mut b =
                std::mem::replace(&mut old[o], Block { insts: Vec::new(), term: Terminator::Return, merge: None });
            b.term.map_targets(|t| BlockId(map[t.index()]));
            b.merge = b.merge.map(|m| match m {
                Merge::Selection(x) => Merge::Selection(BlockId(map[x.index()])),
                Merge::Loop { merge, cont } => {
                    Merge::Loop { merge: BlockId(map[merge.index()]), cont: BlockId(map[cont.index()]) }
                }
            });
            for inst in &mut b.insts {
                if let IrOp::Phi(preds) = &mut inst.op {
                    if preds.iter().any(|p| map[p.index()] == u32::MAX) {
                        let mut kept = preds.iter().map(|p| map[p.index()] != u32::MAX).collect::<Vec<_>>().into_iter();
                        inst.args.retain(|_| kept.next().unwrap_or(true));
                        preds.retain(|p| map[p.index()] != u32::MAX);
                    }
                    for p in preds.iter_mut() {
                        *p = BlockId(map[p.index()]);
                    }
                }
            }
            self.blocks.push(b);
        }
    }

    /// Rewrites every value use (instruction arguments and terminators) through `f`.
    pub fn map_all_uses(&mut self, mut f: impl FnMut(Value) -> Value) {
        for b in &mut self.blocks {
            for inst in &mut b.insts {
                for a in &mut inst.args {
                    *a = f(*a);
                }
            }
            b.term.map_uses(&mut f);
        }
    }

    /// Removes side-effect-free instructions whose results nothing live reads.
    pub fn dce(&mut self) {
        // Liveness from the roots (side effects, result-less instructions, terminator operands), so a dead phi
        // cycle (a loop-carried value nothing outside the cycle reads) goes too.
        let defs = self.defs();
        let mut live = vec![false; self.values.len()];
        let mut work = Vec::new();
        for b in &self.blocks {
            for i in &b.insts {
                if i.op.has_side_effects() || i.result.is_none() {
                    work.extend(&i.args);
                }
            }
            work.extend(b.term.uses());
        }
        while let Some(v) = work.pop() {
            if std::mem::replace(&mut live[v.index()], true) {
                continue;
            }
            if let Some((b, i)) = defs[v.index()] {
                work.extend(&self.blocks[b].insts[i].args);
            }
        }
        for b in &mut self.blocks {
            b.insts.retain(|i| i.op.has_side_effects() || i.result.is_none_or(|r| live[r.index()]));
        }
    }
}

/// Appends instructions to one block.
#[derive(Debug)]
pub struct Builder<'a> {
    /// Function being built.
    pub func: &'a mut Function,
    /// Current block.
    pub block: BlockId,
    /// Guest offset stamped on new instructions.
    pub offset: u32,
}

impl Builder<'_> {
    /// Moves to the end of another block.
    pub fn switch_to(&mut self, b: BlockId) {
        self.block = b;
    }

    /// Appends a value-producing op.
    pub fn op(&mut self, op: IrOp, args: &[Value], ty: Ty) -> Value {
        let r = self.func.new_value(ty);
        let offset = self.offset;
        self.func.block_mut(self.block).insts.push(Inst { result: Some(r), op, args: args.to_vec(), offset });
        r
    }

    /// Appends a void op.
    pub fn void(&mut self, op: IrOp, args: &[Value]) {
        let offset = self.offset;
        self.func.block_mut(self.block).insts.push(Inst { result: None, op, args: args.to_vec(), offset });
    }

    /// Constant of type `ty`.
    pub fn cnst(&mut self, ty: Ty, bits: u64) -> Value {
        self.op(IrOp::Const(bits), &[], ty)
    }

    /// U32 constant.
    pub fn u32(&mut self, v: u32) -> Value {
        self.cnst(Ty::U32, u64::from(v))
    }

    /// F32 constant.
    pub fn f32(&mut self, v: f32) -> Value {
        self.cnst(Ty::F32, u64::from(v.to_bits()))
    }

    /// Bool constant.
    pub fn bool(&mut self, v: bool) -> Value {
        self.cnst(Ty::Bool, u64::from(v))
    }

    /// Reads a variable.
    pub fn load(&mut self, var: Var) -> Value {
        let ty = self.func.vars[var.index()].ty;
        self.op(IrOp::LoadVar(var), &[], ty)
    }

    /// Writes a variable.
    pub fn store(&mut self, var: Var, v: Value) {
        self.void(IrOp::StoreVar(var), &[v]);
    }

    /// Binary op with the type of `a`.
    pub fn bin(&mut self, op: IrOp, a: Value, b: Value) -> Value {
        let ty = self.func.ty(a);
        self.op(op, &[a, b], ty)
    }

    /// Integer compare.
    pub fn icmp(&mut self, c: IntCmp, a: Value, b: Value) -> Value {
        self.op(IrOp::ICmp(c), &[a, b], Ty::Bool)
    }

    /// Select with the type of `t`.
    pub fn select(&mut self, c: Value, t: Value, f: Value) -> Value {
        let ty = self.func.ty(t);
        self.op(IrOp::Select, &[c, t, f], ty)
    }

    /// Sets the terminator of the current block.
    pub fn term(&mut self, t: Terminator) {
        self.func.block_mut(self.block).term = t;
    }
}
