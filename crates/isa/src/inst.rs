//! Decoded instruction, typed opcodes, control flow and the fail-closed decode error (spec 10 section 2).

use crate::operand::{
    BufferModifiers, Dpp8Modifiers, DppModifiers, DsModifiers, DstOperand, ExpModifiers, FlatModifiers, ImageModifiers,
    SdwaModifiers, SmemModifiers, SrcOperand, VintrpModifiers, Vop3pModifiers, VopModifiers,
};
use crate::operand_vec::OperandVec;
use std::fmt;

/// Explicit destinations of an [`Inst`] (at most two in gfx1030: `v_swap_b32`, VOP3B `vdst` + `sdst`).
pub type DstList = OperandVec<DstOperand, 2>;
/// Explicit sources of an [`Inst`] (at most 16: an NSA MIMG address of 13 dwords plus resource, sampler, data).
pub type SrcList = OperandVec<SrcOperand, 16>;

/// Microcode format of an instruction. `Dpp16` and `Sdwa` (spec 10 §2 amendment 3C: the AMD driver emits them for
/// subgroup scans and byte/word selects) decode with [`Modifiers::Dpp`] / [`Modifiers::Sdwa`]; `op` keeps its
/// VOP1/VOP2/VOPC table enum. `Vintrp`, `Exp`, `Vop3p` and `Dpp8` decode since Slice 5 (spec 15 §2); `Dpp8` keeps the
/// VOP1/VOP2 enum (the ISA XML defines no VOPC DPP form).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Encoding {
    /// Scalar, one source.
    Sop1,
    /// Scalar, two sources.
    Sop2,
    /// Scalar compare (writes SCC).
    Sopc,
    /// Scalar with 16-bit immediate.
    Sopk,
    /// Scalar program control (branches, waits, barrier, end).
    Sopp,
    /// Vector, one source.
    Vop1,
    /// Vector, two sources.
    Vop2,
    /// Vector compare (result to VCC).
    Vopc,
    /// 64-bit vector form: VOP3-only ops and VOP1/VOP2/VOPC promoted with modifiers and arbitrary destinations.
    Vop3,
    /// Packed 16-bit vector, dot products and mixed-precision FMA.
    Vop3p,
    /// Parameter interpolation.
    Vintrp,
    /// DPP8 lane-select form of VOP1/2.
    Dpp8,
    /// DPP16 lane-select form of VOP1/2/C.
    Dpp16,
    /// Sub-dword addressing form of VOP1/2/C.
    Sdwa,
    /// Scalar memory.
    Smem,
    /// LDS / GDS.
    Ds,
    /// FLAT, GLOBAL and SCRATCH (segment in [`FlatModifiers`]).
    Flat,
    /// Untyped buffer.
    Mubuf,
    /// Typed buffer.
    Mtbuf,
    /// Image.
    Mimg,
    /// Export.
    Exp,
}

/// Declares a typed opcode table: variant per hardware opcode, `from_raw`, `raw` and the LLVM-compatible mnemonic.
/// Tables are generated from the AMD machine-readable ISA XML (`amdgpu_isa_rdna2.xml`, MIT, spec 01 section 1); see
/// [`crate::tables`].
macro_rules! opcodes {
    ($(#[$meta:meta])* $name:ident { $($variant:ident = $code:literal => $mnemonic:literal),* $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            $(#[doc = $mnemonic] $variant,)*
        }

        impl $name {
            /// Opcode for a raw opcode field value, `None` if not in the table (fail closed).
            pub const fn from_raw(code: u16) -> Option<Self> {
                match code {
                    $($code => Some(Self::$variant),)*
                    _ => None,
                }
            }

            /// Raw opcode field value.
            pub const fn raw(self) -> u16 {
                match self { $(Self::$variant => $code,)* }
            }

            /// Lower-case mnemonic as printed by `llvm-mc -mcpu=gfx1030` (oracle comparison).
            pub const fn mnemonic(self) -> &'static str {
                match self { $(Self::$variant => $mnemonic,)* }
            }
        }
    };
}
pub(crate) use opcodes;

pub use crate::tables::{
    BufOp, DsOp, FlatOp, ImgOp, SmemOp, Sop1Op, Sop2Op, SopcOp, SopkOp, SoppOp, VintrpOp, Vop1Op, Vop2Op, Vop3Op, Vop3pOp,
    VopcOp,
};

/// Typed opcode. A VOP3-promoted VOP1/VOP2/VOPC op keeps its base opcode (`Vop2(..)` with [`Encoding::Vop3`]), so
/// semantics are keyed once per operation; [`Opcode::Vop3`] is only for VOP3-only operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Opcode {
    /// SOP1.
    Sop1(Sop1Op),
    /// SOP2.
    Sop2(Sop2Op),
    /// SOPC.
    Sopc(SopcOp),
    /// SOPK.
    Sopk(SopkOp),
    /// SOPP.
    Sopp(SoppOp),
    /// VOP1 (either encoding).
    Vop1(Vop1Op),
    /// VOP2 (either encoding).
    Vop2(Vop2Op),
    /// VOPC (either encoding).
    Vopc(VopcOp),
    /// VOP3-only.
    Vop3(Vop3Op),
    /// SMEM.
    Smem(SmemOp),
    /// FLAT / GLOBAL / SCRATCH.
    Flat(FlatOp),
    /// MUBUF / MTBUF.
    Buf(BufOp),
    /// MIMG.
    Img(ImgOp),
    /// DS.
    Ds(DsOp),
    /// VINTRP.
    Vintrp(VintrpOp),
    /// VOP3P.
    Vop3p(Vop3pOp),
    /// EXP (one operation; the target is in [`ExpModifiers`]).
    Exp,
}

impl Opcode {
    /// Mnemonic without encoding suffix (`_e32`/`_e64` are added by the printer from [`Inst::encoding`]).
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Sop1(o) => o.mnemonic(),
            Self::Sop2(o) => o.mnemonic(),
            Self::Sopc(o) => o.mnemonic(),
            Self::Sopk(o) => o.mnemonic(),
            Self::Sopp(o) => o.mnemonic(),
            Self::Vop1(o) => o.mnemonic(),
            Self::Vop2(o) => o.mnemonic(),
            Self::Vopc(o) => o.mnemonic(),
            Self::Vop3(o) => o.mnemonic(),
            Self::Smem(o) => o.mnemonic(),
            Self::Flat(o) => o.mnemonic(),
            Self::Buf(o) => o.mnemonic(),
            Self::Img(o) => o.mnemonic(),
            Self::Ds(o) => o.mnemonic(),
            Self::Vintrp(o) => o.mnemonic(),
            Self::Vop3p(o) => o.mnemonic(),
            Self::Exp => "exp",
        }
    }
}

/// Immediate fields beyond operands, one shape per format.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Modifiers {
    /// SOP1/SOP2/SOPC, and VOP1/VOP2/VOPC without modifiers.
    #[default]
    None,
    /// SOPK/SOPP raw 16-bit immediate (extension is per opcode; branch targets are resolved into [`ControlFlow`]).
    Simm16(u16),
    /// VOP3 modifiers.
    Vop(VopModifiers),
    /// SMEM.
    Smem(SmemModifiers),
    /// FLAT / GLOBAL / SCRATCH.
    Flat(FlatModifiers),
    /// MUBUF / MTBUF.
    Buffer(BufferModifiers),
    /// MIMG.
    Image(ImageModifiers),
    /// DS.
    Ds(DsModifiers),
    /// SDWA form of VOP1/VOP2/VOPC.
    Sdwa(SdwaModifiers),
    /// DPP16 form of VOP1/VOP2/VOPC.
    Dpp(DppModifiers),
    /// VINTRP.
    Vintrp(VintrpModifiers),
    /// EXP.
    Exp(ExpModifiers),
    /// VOP3P.
    Vop3p(Vop3pModifiers),
    /// DPP8 form of VOP1/VOP2.
    Dpp8(Dpp8Modifiers),
}

/// Registers an instruction reads or writes without naming them in its operand fields. Mask registers (VCC, EXEC)
/// take the decoder's [`crate::MaskWidth`]. Every VALU op is additionally masked by EXEC; that is not listed here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Implicit(u8);

impl Implicit {
    /// Nothing implicit.
    pub const NONE: Self = Self(0);
    /// Reads SCC (`s_cselect`, `s_addc`, `s_cbranch_scc*`).
    pub const READ_SCC: Self = Self(1);
    /// Writes SCC (most SALU ops).
    pub const WRITE_SCC: Self = Self(1 << 1);
    /// Reads VCC (VOP2 `v_cndmask`, carry-in, `s_cbranch_vcc*`).
    pub const READ_VCC: Self = Self(1 << 2);
    /// Writes VCC (VOPC, VOP2 carry-out).
    pub const WRITE_VCC: Self = Self(1 << 3);
    /// Reads EXEC as data (`s_*_saveexec`, `s_cbranch_exec*`).
    pub const READ_EXEC: Self = Self(1 << 4);
    /// Writes EXEC (`v_cmpx_*`, `s_*_saveexec`).
    pub const WRITE_EXEC: Self = Self(1 << 5);
    /// Reads M0 (LDS bounds, `s_movrel*`, `s_sendmsg`).
    pub const READ_M0: Self = Self(1 << 6);
    /// Reads the old destination value without listing it in `src` (accumulators `v_fmac_*`, `v_dot*c_*`, `s_addk`,
    /// `s_cmov*`, `v_writelane`, `s_bitset*`): `dst` is also an input.
    pub const READS_DST: Self = Self(1 << 7);

    /// Union of two sets.
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// `self` without the flags of `other`.
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// True if every flag of `other` is present.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

/// Branch condition of `s_cbranch_*` (wave-uniform by construction).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BranchCond {
    /// SCC == 0.
    Scc0,
    /// SCC == 1.
    Scc1,
    /// VCC == 0.
    Vccz,
    /// VCC != 0.
    Vccnz,
    /// EXEC == 0.
    Execz,
    /// EXEC != 0.
    Execnz,
}

/// Effect of an instruction on the program counter. Targets are byte offsets into the decoded code slice and are
/// checked in range by the decoder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ControlFlow {
    /// Falls through to the next instruction.
    #[default]
    Next,
    /// Unconditional branch.
    Jump {
        /// Target byte offset.
        target: u32,
    },
    /// Conditional branch; falls through otherwise.
    CondJump {
        /// Condition.
        cond: BranchCond,
        /// Target byte offset.
        target: u32,
    },
    /// `s_endpgm`.
    End,
    /// PC computed at run time (`s_setpc`, `s_swappc`, `s_call`): the lifter refuses it (spec 02 fail-closed 1.7).
    Indirect,
}

/// One decoded instruction. Operand order per format is fixed by spec 10 section 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    /// Byte offset in the code slice.
    pub offset: u32,
    /// Length in dwords, including literal and NSA dwords.
    pub dwords: u8,
    /// Microcode format.
    pub encoding: Encoding,
    /// Typed opcode.
    pub op: Opcode,
    /// Explicit destinations.
    pub dst: DstList,
    /// Explicit sources.
    pub src: SrcList,
    /// Format immediates.
    pub mods: Modifiers,
    /// Implicit register reads and writes.
    pub implicit: Implicit,
    /// Program-counter effect.
    pub flow: ControlFlow,
}

impl Inst {
    /// Byte offset of the next sequential instruction.
    pub const fn next_offset(&self) -> u32 {
        self.offset + 4 * self.dwords as u32
    }
}

/// Fail-closed decode error. The decoder never guesses: anything it cannot represent exactly is one of these.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecodeError {
    /// `offset` is not a multiple of 4.
    Misaligned {
        /// Byte offset.
        offset: u32,
    },
    /// The instruction needs more dwords than the slice holds.
    Truncated {
        /// Byte offset.
        offset: u32,
        /// Dwords required.
        need: u8,
    },
    /// No known format prefix.
    UnknownEncoding {
        /// Byte offset.
        offset: u32,
        /// First dword.
        word: u32,
    },
    /// Known format outside the decoder's scope.
    UnsupportedEncoding {
        /// Byte offset.
        offset: u32,
        /// Format.
        encoding: Encoding,
    },
    /// Opcode not in the table for its format.
    UnsupportedOpcode {
        /// Byte offset.
        offset: u32,
        /// Format.
        encoding: Encoding,
        /// Raw opcode field.
        opcode: u16,
    },
    /// Operand code outside scope or a register range overrunning its file.
    UnsupportedOperand {
        /// Byte offset.
        offset: u32,
        /// Raw operand code.
        code: u16,
    },
    /// A must-be-zero field is nonzero, or a field value is reserved.
    ReservedField {
        /// Byte offset.
        offset: u32,
        /// Format.
        encoding: Encoding,
    },
    /// Branch target outside the code slice.
    BranchOutOfRange {
        /// Byte offset of the branch.
        offset: u32,
        /// Computed target byte offset.
        target: i64,
    },
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Misaligned { offset } => write!(f, "{offset:#x}: offset not dword-aligned"),
            Self::Truncated { offset, need } => write!(f, "{offset:#x}: truncated, needs {need} dwords"),
            Self::UnknownEncoding { offset, word } => write!(f, "{offset:#x}: unknown encoding {word:#010x}"),
            Self::UnsupportedEncoding { offset, encoding } => write!(f, "{offset:#x}: unsupported {encoding:?}"),
            Self::UnsupportedOpcode { offset, encoding, opcode } => {
                write!(f, "{offset:#x}: unsupported {encoding:?} opcode {opcode}")
            }
            Self::UnsupportedOperand { offset, code } => write!(f, "{offset:#x}: unsupported operand code {code}"),
            Self::ReservedField { offset, encoding } => write!(f, "{offset:#x}: reserved field in {encoding:?}"),
            Self::BranchOutOfRange { offset, target } => write!(f, "{offset:#x}: branch target {target} out of range"),
        }
    }
}

impl std::error::Error for DecodeError {}
