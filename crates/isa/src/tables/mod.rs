//! Opcode tables and operand signatures for gfx1030 (RDNA2), generated from AMD's machine-readable ISA XML.
//!
//! Source: `amdgpu_isa_rdna2.xml` from `AMD_GPU_MR_ISA_XML_2026_08_06.zip` (SHA-256
//! `82404f1126761b7877595b622afa7e1f311f2f41e89a3abe9aaf8ad045c082e2`), AMD Public Use, MIT license. Every opcode number
//! was cross-checked against the XML's `EncodingIdentifier` values and bit layouts (provenance tier [A]).
//! Variant names are the CamelCase of the instruction name; mnemonics are the lower-case instruction names. This file is
//! mechanically generated; do not edit by hand.
//!
//! Copyright (c) 2026 Advanced Micro Devices, Inc., or its affiliates.
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//! documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
//! rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and
//! this permission notice shall be included in all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
//! WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
//! COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//! OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

mod alu;
mod gfx;
mod mem;

pub(crate) use alu::is_vop3_interp;
pub use alu::{Sop1Op, Sop2Op, SopcOp, SopkOp, SoppOp, Vop1Op, Vop2Op, Vop3Op, VopcOp};
pub(crate) use gfx::{dpp_vop1, dpp_vop2};
pub use gfx::{VintrpOp, Vop3pOp};
pub use mem::{BufOp, DsOp, FlatOp, ImgOp, SmemOp};
