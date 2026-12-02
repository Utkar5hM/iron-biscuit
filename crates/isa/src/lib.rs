//! RDNA2 (gfx1030) instruction decoder: the frozen `biscuit-isa` boundary of Slice 3 (spec 10 section 2).
//!
//! - [`operand`]: registers, inline constants, source/destination operands and per-format modifier fields.
//! - [`inst`]: [`Inst`], [`Encoding`], typed opcode tables, [`ControlFlow`], [`Implicit`] effects, [`DecodeError`].
//! - [`bits`]: compile-time-checked bitfields and the encoding classifier.
//! - [`decode`]: the [`Gfx1030`] [`Decoder`].
//! - [`print`]: LLVM-style assembly text ([`Inst::display`], `Display` for operands and [`Inst`]).
//!
//! Opcode tables come from AMD's MIT machine-readable ISA XML (spec 01 §1); no proprietary or console input.
//! Decoding fails closed: anything not represented exactly is a [`DecodeError`], never a guess.
//!
//! Stage 3B conventions on top of spec 10 section 2 (all derived from the XML; none changes a frozen public name):
//! - `FlatOp` raw values carry the segment as `(seg << 8) | opcode` and `BufOp` raw values tag MTBUF with bit 8, because
//!   FLAT/GLOBAL/SCRATCH and MUBUF/MTBUF reuse opcode numbers; `FlatOp::segment` / `BufOp::is_typed` recover the space.
//! - VOPC in the 32-bit encoding has `dst = []` and the `Implicit::WRITE_VCC` flag; in VOP3 form the compare mask is
//!   `dst = [sdst]`. `v_cmpx` never has a `dst`. Source operands of the literal-carrying ops (`v_fmaak/fmamk_*`,
//!   `s_setreg_imm32_b32`) are listed in field order (`v_fmamk`: `[src0, vsrc1, K]`; the printer emits assembly order
//!   `src0, K, vsrc1`), the literal as `SrcOperand::Literal32`. `v_swap_b32` lists both registers in `dst`.
//!   Ops that read their old destination (`v_fmac_*`, `v_dot*c_*`, `s_addk/mulk/cmov*`, `v_writelane`, `s_bitset*`) set
//!   `Implicit::READS_DST`; `dst` is not duplicated in `src`.
//! - Atomics return (`dst` present) only when `glc` is set. FLAT-family M0 reads are not reported (gfx10 FLAT/GLOBAL
//!   ignore M0); SMEM `soffset` is mirrored in `src[1]` and `SmemModifiers::offset.sgpr`.
//! - MIMG address counts follow the XML's per-op maxima (checked at generation time). `d16`, `tfe` and `lwe` change the
//!   data-register width and are decoded faithfully.
//!
//! Slice 5 additions (spec 15 §2): VINTRP, EXP, VOP3P and DPP8 decode; MIMG `a16` packs coordinates and `post` operands
//! two per dword; `image_bvh*_intersect_ray` decode and print. [`SCHEMA_VERSION`] versions every decode result and text.

#![forbid(unsafe_code)]

pub mod bits;
pub mod decode;
pub mod inst;
pub mod operand;
pub mod operand_vec;
pub mod print;
mod shape;
mod tables;

pub use decode::Gfx1030;
pub use inst::{
    BranchCond, BufOp, ControlFlow, DecodeError, DstList, DsOp, Encoding, FlatOp, ImgOp, Implicit, Inst, Modifiers, Opcode,
    SmemOp, Sop1Op, Sop2Op, SopcOp, SopkOp, SoppOp, SrcList, VintrpOp, Vop1Op, Vop2Op, Vop3Op, Vop3pOp, VopcOp,
};
pub use operand_vec::OperandVec;
pub use print::InstDisplay;
pub use operand::{
    BufferModifiers, Dpp8Modifiers, DppModifiers, DsModifiers, DstOperand, ExpModifiers, ExpTarget, FlatModifiers,
    FlatSegment, ImageModifiers, InlineFloat, MaskWidth, Omod, Reg, RegRange, SdwaModifiers, SmemModifiers, SmemOffset,
    SpecialReg, SrcOperand, VintrpModifiers, VintrpParam, Vop3pModifiers, VopModifiers,
};

/// Version of the decoder's observable output: bumped by any change to an [`Inst`] produced from the same words or to its
/// printed text (spec 15 §2). Caches keyed on decoded or printed programs include it.
pub const SCHEMA_VERSION: u16 = 2;

/// A target-specific instruction decoder.
pub trait Decoder {
    /// Guest wave width the decoder sizes mask operands for.
    fn wave(&self) -> MaskWidth;

    /// Decodes the instruction at byte `offset` of `code` (the whole program, so branch targets are range-checked).
    fn decode_one(&self, code: &[u32], offset: u32) -> Result<Inst, DecodeError>;
}

/// Sequential decoder over a code slice; yields each instruction and stops after the first error.
#[derive(Debug)]
pub struct InstStream<'a, D: ?Sized> {
    decoder: &'a D,
    code: &'a [u32],
    offset: u32,
    done: bool,
}

impl<'a, D: Decoder + ?Sized> InstStream<'a, D> {
    /// Stream from byte offset 0.
    pub fn new(decoder: &'a D, code: &'a [u32]) -> Self {
        Self { decoder, code, offset: 0, done: false }
    }
}

impl<D: Decoder + ?Sized> Iterator for InstStream<'_, D> {
    type Item = Result<Inst, DecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.offset as usize >= 4 * self.code.len() {
            return None;
        }
        let result = self.decoder.decode_one(self.code, self.offset);
        match &result {
            Ok(inst) => self.offset = inst.next_offset(),
            Err(_) => self.done = true,
        }
        Some(result)
    }
}

impl<D: Decoder + ?Sized> std::iter::FusedIterator for InstStream<'_, D> {}

/// Decodes every instruction of `code` in order (linear sweep). The lifter's CFG builder uses [`Decoder::decode_one`]
/// on reachable offsets instead, so padding after `s_endpgm` is never decoded.
pub fn decode_all<D: Decoder + ?Sized>(decoder: &D, code: &[u32]) -> Result<Vec<Inst>, DecodeError> {
    InstStream::new(decoder, code).collect()
}
