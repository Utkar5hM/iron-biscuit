//! Operand signatures shared by the generated opcode tables ([`crate::tables`]) and the per-format decoders.
//!
//! A signature lists the explicit operand slots of one instruction form in the order the AMD ISA XML gives them, with
//! their width in dwords and read/write role. The decoders walk a signature instead of switching on opcodes.

use crate::inst::{BranchCond, Implicit};

/// Role flags: operand is read.
pub(crate) const R: u8 = 1;
/// Role flags: operand is written.
pub(crate) const W: u8 = 2;
/// Role flags: operand is read and written.
pub(crate) const RW: u8 = 3;
/// Width flag: operand is a lane mask, 1 dword in Wave32 and 2 in Wave64 (the low bits then hold 1).
pub(crate) const MASK: u8 = 0x80;

/// Source class: any source operand.
pub(crate) const AN: u8 = 0;
/// Source class: must be a VGPR.
pub(crate) const VG: u8 = 1;
/// Source class: must not be a VGPR (SGPR, special register, inline constant or literal).
pub(crate) const SC: u8 = 2;
/// Source class: must be a scalar register or special register (no constant).
pub(crate) const RG: u8 = 3;

/// Instruction field an operand slot is encoded in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum F {
    /// SOP1/SOP2/SOPK scalar destination (7 bits).
    Sdst,
    /// SOP source 0 (8 bits).
    Ssrc0,
    /// SOP source 1 (8 bits).
    Ssrc1,
    /// Trailing literal dword that is an operand of its own (`v_fmaak/fmamk`, `s_setreg_imm32_b32`).
    Lit,
    /// VOP destination VGPR (8 bits).
    Vdst,
    /// VOP `vdst` field holding a scalar destination (`v_readfirstlane`, VOP3 compares).
    Vsdst,
    /// VOP2/VOPC source 1 VGPR (8 bits).
    Vsrc1,
    /// VOP source 0 (9 bits).
    Src0,
    /// VOP3 source 1 (9 bits).
    Src1,
    /// VOP3 source 2 (9 bits).
    Src2,
    /// VOP3B scalar destination (7 bits).
    Sdst3,
    /// VOP3 `v_cmpx` destination slot: implicit EXEC, the field is not an operand.
    Cmpx,
}

/// One explicit operand slot.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Opd {
    pub f: F,
    /// Width in dwords, optionally with [`MASK`].
    pub dw: u8,
    /// [`R`] / [`W`] / [`RW`].
    pub rw: u8,
    /// [`AN`] / [`VG`] / [`SC`].
    pub cls: u8,
}

/// Const constructor used by the generated tables.
pub(crate) const fn o(f: F, dw: u8, rw: u8, cls: u8) -> Opd {
    Opd { f, dw, rw, cls }
}

/// Program-counter behaviour of a scalar op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flow {
    Next,
    Jump,
    Cond(BranchCond),
    End,
    Indirect,
}

/// Signature of one SALU/VALU instruction form.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sig {
    pub opds: &'static [Opd],
    pub imp: Implicit,
    /// The `simm16` field is an operand (else it must be zero).
    pub imm: bool,
    pub flow: Flow,
}

/// SMEM: `sdata` / `sbase` width in dwords, 0 = field absent.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SmemShape {
    pub sdata: u8,
    pub sbase: u8,
}

/// FLAT/SCRATCH/GLOBAL: `vdst` and `data` widths (0 = absent), address operand present, atomic.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlatShape {
    pub vdst: u8,
    pub data: u8,
    pub addr: bool,
    pub atomic: bool,
}

pub(crate) const BUF_LOAD: u8 = 0;
pub(crate) const BUF_STORE: u8 = 1;
pub(crate) const BUF_ATOMIC: u8 = 2;
pub(crate) const BUF_NONE: u8 = 3;

/// MUBUF/MTBUF: kind, `vdata` width (loads: result; stores/atomics: data in), atomic return width.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BufShape {
    pub kind: u8,
    pub vdata: u8,
    pub ret: u8,
}

/// DS: result width, address present, data widths (0 = absent), reads M0.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DsShape {
    pub vdst: u8,
    pub addr: bool,
    pub data0: u8,
    pub data1: u8,
    pub m0: bool,
}

pub(crate) const IMG_LOAD: u8 = 0;
pub(crate) const IMG_STORE: u8 = 1;
pub(crate) const IMG_ATOMIC: u8 = 2;
pub(crate) const IMG_RESINFO: u8 = 3;
pub(crate) const IMG_SAMPLE: u8 = 4;
/// `image_bvh*_intersect_ray`: fixed 4-dword result, 128-bit resource, own address layout (spec 15 §2).
pub(crate) const IMG_BVH: u8 = 5;

/// MIMG address model. Address dwords = `pre` (offset/bias/compare) + derivatives + coordinates + `post` (lod/clamp/mip).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ImgShape {
    pub kind: u8,
    pub pre: u8,
    pub post: u8,
    /// 0 none, 1 full derivatives, 2 packed 16-bit derivatives (`_g16`).
    pub deriv: u8,
    /// Coordinates are part of the address (false: `image_get_resinfo`, one mip-level dword).
    pub coords: bool,
    /// MSAA dimensions are reserved for this op.
    pub nomsaa: bool,
    pub sampler: bool,
    /// Gather ops always return four components.
    pub gather: bool,
    pub cmpswap: bool,
}
