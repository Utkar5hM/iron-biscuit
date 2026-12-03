//! Pure-Rust SPIR-V 1.6 emitter (spec 10 §3): `PhysicalStorageBuffer64` addressing, Vulkan memory model, structured
//! control flow from the checked structurizer, deterministic id assignment (output is a pure function of the IR).
//!
//! Lane memory ops whose EXEC predicate is not constant-true are wrapped in a local selection (`OpSelectionMerge` plus a
//! conditional branch) so inactive lanes never touch memory; the IR block's own merge instruction stays on its last
//! piece. Constant-bank, storage-buffer and LDS accesses address dwords; LDS uses relaxed `Workgroup`-scope atomics.

mod gfx;
mod image;
pub mod module;

use crate::config::{
    ConstantPath, FloatModes, ImageDim, ImageKind, ImageSampledType, LiftConfig, LiftError, MeshTopology, Stage,
};
use crate::ir::{
    AtomicOp, Builtin, FloatCmp, Function, Inst, IntCmp, IrOp, Merge, Scalar, Terminator, Ty, Value,
};
use crate::passes::Resources;
use crate::wave64::Launch;
use module::{Module, cap, class, deco, glsl, inst, op, scope};
use std::collections::HashMap;

/// `AcquireRelease | UniformMemory | WorkgroupMemory`: a barrier orders LDS and the storage-buffer / device-address
/// accesses (which carry `NonPrivatePointer`) under the Vulkan memory model.
const SEM_BARRIER: u32 = 0x8 | 0x40 | 0x100;
/// `AcquireRelease | UniformMemory | OutputMemory`: the tessellation-control barrier.
const SEM_BARRIER_TCS: u32 = 0x8 | 0x40 | 0x1000;
/// Memory operands `Aligned 4 | NonPrivatePointer` of device-address loads and stores.
const MEM_BDA: u32 = 0x2 | 0x20;
/// Memory operand `NonPrivatePointer` of storage-buffer loads and stores.
const MEM_NON_PRIVATE: u32 = 0x20;
const UBO_VEC4S: u32 = 4096;
/// Largest `u32` table one `OpConstantComposite` can hold (16-bit word count: opcode, type, result, elements).
pub const MAX_CODE_WORDS: usize = 0xFFFF - 3;

struct Globals {
    push: Option<(u32, Vec<(u32, u32)>)>,
    banks: HashMap<u32, u32>,
    buffers: Vec<u32>,
    /// Variable, image type and whether the binding is a bindless array.
    images: Vec<(u32, u32, bool)>,
    /// Variable, sampler type and whether the binding is a bindless array.
    samplers: Vec<(u32, u32, bool)>,
    lds: Option<u32>,
    code: Option<u32>,
    builtins: HashMap<u32, (u32, u32)>,
    io: gfx::StageVars,
}

struct Emitter<'a> {
    m: Module,
    func: &'a Function,
    cfg: &'a LiftConfig,
    res: &'a Resources,
    g: Globals,
    ids: Vec<u32>,
    labels: Vec<u32>,
    exit: Vec<u32>,
    pieces: Vec<Vec<(u32, u32)>>,
    piece_cursor: usize,
    current: usize,
    body: Vec<u32>,
    cur_label: u32,
    defs: Vec<Option<(usize, usize)>>,
    image_types: Vec<ImageSampledType>,
    /// Dword ids bitcast from an `f32` id, and the bits of `u32` constant ids, for [`Emitter::as_f32`].
    f32_src: HashMap<u32, u32>,
    u32_bits: HashMap<u32, u64>,
    /// `f32` ids bitcast from a 32-bit integer id, for [`Emitter::flush`].
    u32_src: HashMap<u32, u32>,
    /// The dword bitcast of an `f32` id and the SPIR-V block (counted by [`Emitter::region`]) it was emitted in.
    bits_of: HashMap<u32, (u32, u32)>,
    /// Count of emitted labels: two ids emitted under the same count are in one SPIR-V block.
    region: u32,
}

fn unsupported(i: &Inst) -> LiftError {
    LiftError::UnsupportedOp { offset: i.offset, op: i.op.name() }
}

impl Emitter<'_> {
    fn ty(&mut self, t: Ty) -> u32 {
        match t {
            Ty::Bool => self.m.bool(),
            Ty::U32 | Ty::I32 | Ty::Mask32 => self.m.uint(32),
            Ty::U64 | Ty::I64 | Ty::Mask64 => self.m.uint(64),
            Ty::F32 => self.m.float(32),
            Ty::F64 => self.m.float(64),
            Ty::F16 => self.m.float(16),
            Ty::Vec2(s) | Ty::Vec3(s) | Ty::Vec4(s) => {
                let e = self.ty(s.ty());
                self.m.vec(e, t.components())
            }
        }
    }

    fn vty(&mut self, v: Value) -> u32 {
        let t = self.func.ty(v);
        self.ty(t)
    }

    fn cnst(&mut self, t: Ty, bits: u64) -> u32 {
        match t {
            Ty::Bool => self.m.const_bool(bits != 0),
            _ => {
                let id = self.ty(t);
                self.m.constant(id, bits, t.bits() == 64)
            }
        }
    }

    fn id(&mut self, v: Value) -> u32 {
        if self.ids[v.index()] == 0 {
            self.ids[v.index()] = self.m.id();
        }
        self.ids[v.index()]
    }

    fn emit(&mut self, opcode: u16, ty: u32, operands: &[u32]) -> u32 {
        let r = self.m.id();
        let mut ops = vec![ty, r];
        ops.extend_from_slice(operands);
        inst(&mut self.body, opcode, &ops);
        r
    }

    fn emit_to(&mut self, opcode: u16, ty: u32, result: u32, operands: &[u32]) {
        let mut ops = vec![ty, result];
        ops.extend_from_slice(operands);
        inst(&mut self.body, opcode, &ops);
    }

    fn ext(&mut self, ty: u32, f: u32, args: &[u32]) -> u32 {
        let mut ops = vec![self.m.glsl, f];
        ops.extend_from_slice(args);
        self.emit(op::EXT_INST, ty, &ops)
    }

    fn builtin(&mut self, b: u32, t: Ty) -> u32 {
        let (var, ty) = self.builtin_var(b, t);
        self.emit(op::LOAD, ty, &[var])
    }

    /// The input variable decorated `BuiltIn b` and its type, declared on first use.
    fn builtin_var(&mut self, b: u32, t: Ty) -> (u32, u32) {
        if let Some(&v) = self.g.builtins.get(&b) {
            return v;
        }
        let ty = self.ty(t);
        let var = self.m.global(ty, class::INPUT);
        self.m.decorate(var, deco::BUILTIN, &[b]);
        // Integer fragment inputs must be `Flat`; float and boolean builtins take no interpolation decoration.
        if self.cfg.stage == Stage::Fragment && matches!(t, Ty::U32 | Ty::I32) {
            self.m.decorate(var, deco::FLAT, &[]);
        }
        if matches!(b, 40 | 41) {
            self.m.caps.insert(cap::GROUP_NON_UNIFORM);
        }
        self.g.builtins.insert(b, (var, ty));
        (var, ty)
    }

    fn push_member(&mut self, offset: u32) -> Result<(u32, u32), LiftError> {
        let unresolved = LiftError::ResourceUnresolved { offset: 0 };
        let (var, fields) = self.g.push.as_ref().ok_or(unresolved)?;
        let idx = fields.iter().position(|f| f.0 == offset).ok_or(unresolved)?;
        Ok((*var, idx as u32 | (fields[idx].1 << 16)))
    }

    fn push_load(&mut self, offset: u32) -> Result<u32, LiftError> {
        let (var, packed) = self.push_member(offset)?;
        let (idx, bytes) = (packed & 0xFFFF, packed >> 16);
        let ty = self.m.uint(bytes * 8);
        let pt = self.m.ptr(class::PUSH_CONSTANT, ty);
        let k = self.m.const_u32(idx);
        let p = self.emit(op::ACCESS_CHAIN, pt, &[var, k]);
        Ok(self.emit(op::LOAD, ty, &[p]))
    }

    fn setup(&mut self) -> Result<(), LiftError> {
        let res = self.res;
        if !res.push.is_empty() {
            let mut members = Vec::new();
            let mut fields = Vec::new();
            for f in &res.push {
                members.push(self.m.uint(f.bytes * 8));
                fields.push((f.offset, f.bytes));
            }
            let st = self.m.ty_unique(op::TYPE_STRUCT, &members);
            self.m.decorate(st, deco::BLOCK, &[]);
            for (i, f) in res.push.iter().enumerate() {
                self.m.member_decorate(st, i as u32, deco::OFFSET, &[f.offset]);
            }
            let var = self.m.global(st, class::PUSH_CONSTANT);
            self.g.push = Some((var, fields));
        }
        for b in &res.banks {
            let Some(binding) = b.binding else { continue };
            let u = self.m.uint(32);
            let v4 = self.m.vec(u, 4);
            let len = self.m.const_u32(UBO_VEC4S);
            let arr = self.m.ty_unique(op::TYPE_ARRAY, &[v4, len]);
            self.m.decorate(arr, deco::ARRAY_STRIDE, &[16]);
            let st = self.m.ty_unique(op::TYPE_STRUCT, &[arr]);
            self.m.decorate(st, deco::BLOCK, &[]);
            self.m.member_decorate(st, 0, deco::OFFSET, &[0]);
            let var = self.m.global(st, class::UNIFORM);
            self.m.decorate(var, deco::DESCRIPTOR_SET, &[0]);
            self.m.decorate(var, deco::BINDING, &[binding]);
            self.g.banks.insert(b.bank, var);
        }
        for b in &res.buffers {
            let u = self.m.uint(32);
            let arr = self.m.ty_unique(op::TYPE_RUNTIME_ARRAY, &[u]);
            self.m.decorate(arr, deco::ARRAY_STRIDE, &[4]);
            let st = self.m.ty_unique(op::TYPE_STRUCT, &[arr]);
            self.m.decorate(st, deco::BLOCK, &[]);
            self.m.member_decorate(st, 0, deco::OFFSET, &[0]);
            if !b.writable {
                self.m.member_decorate(st, 0, deco::NON_WRITABLE, &[]);
            }
            let var = self.m.global(st, class::STORAGE_BUFFER);
            self.m.decorate(var, deco::DESCRIPTOR_SET, &[0]);
            self.m.decorate(var, deco::BINDING, &[b.binding]);
            self.g.buffers.push(var);
        }
        for (i, b) in res.images.iter().enumerate() {
            let sampled_ty = self.image_elem(self.image_types[i]);
            // (Dim, Arrayed, MS) [A: SPIR-V OpTypeImage]: Dim 1D = 0, 2D = 1, 3D = 2, Cube = 3.
            let (dim, arrayed, ms) = match b.dim {
                ImageDim::D1 => (0, 0, 0),
                ImageDim::D2 => (1, 0, 0),
                ImageDim::D3 => (2, 0, 0),
                ImageDim::Cube => (3, 0, 0),
                ImageDim::CubeArray => (3, 1, 0),
                ImageDim::D1Array => (0, 1, 0),
                ImageDim::D2Array => (1, 1, 0),
                ImageDim::D2Ms => (1, 0, 1),
                ImageDim::D2MsArray => (1, 1, 1),
            };
            let (sampled, format) = match b.kind {
                ImageKind::Sampled => (1, 0),
                ImageKind::Storage => (2, 0),
                ImageKind::StorageAtomic => (2, 33),
            };
            if dim == 0 {
                self.m.caps.insert(if sampled == 1 { cap::SAMPLED_1D } else { cap::IMAGE_1D });
            }
            if ms == 1 && sampled == 2 {
                self.m.caps.insert(cap::STORAGE_IMAGE_MULTISAMPLE);
                if arrayed == 1 {
                    self.m.caps.insert(cap::IMAGE_MS_ARRAY);
                }
            }
            if b.kind == ImageKind::Storage {
                self.m.caps.insert(cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
                self.m.caps.insert(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            }
            if b.dim == ImageDim::CubeArray {
                self.m.caps.insert(cap::SAMPLED_CUBE_ARRAY);
            }
            let ity = self.m.ty(op::TYPE_IMAGE, &[sampled_ty, dim, 0, arrayed, ms, sampled, format]);
            let table = b.stride != 0;
            let var = self.table_var(ity, table, b.count, sampled == 2);
            self.m.decorate(var, deco::DESCRIPTOR_SET, &[0]);
            self.m.decorate(var, deco::BINDING, &[b.binding]);
            self.g.images.push((var, ity, table));
        }
        for s in &res.samplers {
            let sty = self.m.ty(op::TYPE_SAMPLER, &[]);
            let table = s.stride != 0;
            let var = self.table_var(sty, table, s.count, false);
            self.m.decorate(var, deco::DESCRIPTOR_SET, &[0]);
            self.m.decorate(var, deco::BINDING, &[s.binding]);
            self.g.samplers.push((var, sty, table));
        }
        self.setup_io()?;
        let uses_lds = self
            .func
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, IrOp::LdsLoad | IrOp::LdsStore | IrOp::LdsAtomic(_)));
        if uses_lds && self.cfg.stage == Stage::TessControl {
            self.g.lds = Some(self.patch_lds_var());
        } else if uses_lds {
            let u = self.m.uint(32);
            // One spare dword absorbs out-of-range accesses (RDNA2 ISA section 3.6.1: writes dropped, reads return 0).
            let len = self.m.const_u32(self.lds_dwords() + 1);
            let arr = self.m.ty(op::TYPE_ARRAY, &[u, len]);
            self.g.lds = Some(self.m.global(arr, class::WORKGROUP));
        }
        if self.func.blocks.iter().flat_map(|b| &b.insts).any(|i| i.op == IrOp::CodeLoad) && !self.func.code.is_empty() {
            if self.func.code.len() > MAX_CODE_WORDS {
                return Err(LiftError::UnsupportedOp { offset: 0, op: "code table exceeds SPIR-V word limit" });
            }
            self.g.code = Some(self.m.private_table(&self.func.code));
        }
        Ok(())
    }

    fn is_true(&self, v: Value) -> bool {
        self.func.const_of(&self.defs, v) == Some(1) && self.func.ty(v) == Ty::Bool
    }

    /// Runs `f` under the lane predicate `pred`; returns the result merged with a null for inactive lanes.
    fn predicated(
        &mut self,
        pred: Value,
        rty: Option<u32>,
        f: impl FnOnce(&mut Self) -> Result<Option<u32>, LiftError>,
    ) -> Result<Option<u32>, LiftError> {
        if self.is_true(pred) {
            return f(self);
        }
        let p = self.id(pred);
        self.branch_on(p, rty, f)
    }

    /// [`Self::predicated`] on an emitted condition id: one local selection, using the block's next reserved piece.
    fn branch_on(
        &mut self,
        p: u32,
        rty: Option<u32>,
        f: impl FnOnce(&mut Self) -> Result<Option<u32>, LiftError>,
    ) -> Result<Option<u32>, LiftError> {
        let (t, m) = match self.pieces[self.current].get(self.piece_cursor) {
            Some(&p) => p,
            None => (self.m.id(), self.m.id()),
        };
        self.piece_cursor += 1;
        let from = self.cur_label;
        inst(&mut self.body, op::SELECTION_MERGE, &[m, 0]);
        inst(&mut self.body, op::BRANCH_CONDITIONAL, &[p, t, m]);
        inst(&mut self.body, op::LABEL, &[t]);
        self.region += 1;
        let r = f(self)?;
        inst(&mut self.body, op::BRANCH, &[m]);
        inst(&mut self.body, op::LABEL, &[m]);
        self.region += 1;
        self.cur_label = m;
        Ok(match (r, rty) {
            (Some(r), Some(ty)) => {
                let null = self.m.null(ty);
                Some(self.emit(op::PHI, ty, &[r, t, null, from]))
            }
            _ => None,
        })
    }

    fn atomic_opcode(a: AtomicOp) -> u16 {
        match a {
            AtomicOp::Add => op::ATOMIC_I_ADD,
            AtomicOp::Sub => op::ATOMIC_I_SUB,
            AtomicOp::SMin => op::ATOMIC_S_MIN,
            AtomicOp::UMin => op::ATOMIC_U_MIN,
            AtomicOp::SMax => op::ATOMIC_S_MAX,
            AtomicOp::UMax => op::ATOMIC_U_MAX,
            AtomicOp::And => op::ATOMIC_AND,
            AtomicOp::Or => op::ATOMIC_OR,
            AtomicOp::Xor => op::ATOMIC_XOR,
            AtomicOp::Exchange => op::ATOMIC_EXCHANGE,
            AtomicOp::CmpExchange => op::ATOMIC_COMPARE_EXCHANGE,
        }
    }

    fn atomic(&mut self, a: AtomicOp, ptr: u32, scope_id: u32, data: &[u32]) -> u32 {
        let u = self.m.uint(32);
        let sc = self.m.const_u32(scope_id);
        let zero = self.m.const_u32(0);
        let mut ops = vec![ptr, sc, zero];
        if a == AtomicOp::CmpExchange {
            ops.push(zero);
        }
        ops.extend_from_slice(data);
        self.emit(Self::atomic_opcode(a), u, &ops)
    }

    fn lds_dwords(&self) -> u32 {
        self.cfg.abi.lds_bytes.div_ceil(4).max(1)
    }

    fn dword_index(&mut self, byte_off: u32) -> u32 {
        let u = self.m.uint(32);
        let two = self.m.const_u32(2);
        self.emit(op::SHIFT_RIGHT_LOGICAL, u, &[byte_off, two])
    }

    fn psb_ptr(&mut self, addr: u32) -> u32 {
        let u = self.m.uint(32);
        let pt = self.m.ptr(class::PHYSICAL_STORAGE_BUFFER, u);
        self.emit(op::CONVERT_U_TO_PTR, pt, &[addr])
    }

    fn bank_load(&mut self, bank: u32, off: u32) -> Result<u32, LiftError> {
        let u = self.m.uint(32);
        if self.cfg.push.path == ConstantPath::Bda {
            let push =
                self.cfg.push.bank_push_offset(bank).flatten().ok_or(LiftError::ResourceUnresolved { offset: 0 })?;
            let base = self.push_load(push)?;
            let u64t = self.m.uint(64);
            let off64 = self.emit(op::U_CONVERT, u64t, &[off]);
            let addr = self.emit(op::I_ADD, u64t, &[base, off64]);
            let p = self.psb_ptr(addr);
            return Ok(self.emit(op::LOAD, u, &[p, MEM_BDA, 4]));
        }
        let var = *self.g.banks.get(&bank).ok_or(LiftError::ResourceUnresolved { offset: 0 })?;
        let (four, two, three) = (self.m.const_u32(4), self.m.const_u32(2), self.m.const_u32(3));
        let mut vec = self.emit(op::SHIFT_RIGHT_LOGICAL, u, &[off, four]);
        if self.cfg.push.path == ConstantPath::HeapPushAddress {
            let push =
                self.cfg.push.bank_push_offset(bank).flatten().ok_or(LiftError::ResourceUnresolved { offset: 0 })?;
            let block = self.push_load(push)?;
            vec = self.emit(op::I_ADD, u, &[vec, block]);
        }
        let dw = self.emit(op::SHIFT_RIGHT_LOGICAL, u, &[off, two]);
        let comp = self.emit(op::BITWISE_AND, u, &[dw, three]);
        let pt = self.m.ptr(class::UNIFORM, u);
        let zero = self.m.const_u32(0);
        let p = self.emit(op::ACCESS_CHAIN, pt, &[var, zero, vec, comp]);
        Ok(self.emit(op::LOAD, u, &[p]))
    }

    fn split64(&mut self, v: u32) -> (u32, u32) {
        let u = self.m.uint(32);
        let u64t = self.m.uint(64);
        let k = self.m.constant(u64t, 32, true);
        let lo = self.emit(op::U_CONVERT, u, &[v]);
        let sh = self.emit(op::SHIFT_RIGHT_LOGICAL, u64t, &[v, k]);
        let hi = self.emit(op::U_CONVERT, u, &[sh]);
        (lo, hi)
    }

    /// Dword bitcast of the `f32` id `x`, shared within one SPIR-V block.
    fn f32_bits(&mut self, x: u32) -> u32 {
        match self.bits_of.get(&x) {
            Some(&(b, r)) if r == self.region => b,
            _ => {
                let u = self.m.uint(32);
                let b = self.emit(op::BITCAST, u, &[x]);
                self.bits_of.insert(x, (b, self.region));
                b
            }
        }
    }

    fn flush(&mut self, x: u32) -> u32 {
        let (u, f, b) = (self.m.uint(32), self.m.float(32), self.m.bool());
        let bits = match self.u32_src.get(&x) {
            Some(&b) => b,
            None => self.f32_bits(x),
        };
        let (em, sm, z) = (self.m.const_u32(0x7F80_0000), self.m.const_u32(0x8000_0000), self.m.const_u32(0));
        let e = self.emit(op::BITWISE_AND, u, &[bits, em]);
        let iz = self.emit(op::I_EQUAL, b, &[e, z]);
        let s = self.emit(op::BITWISE_AND, u, &[bits, sm]);
        let sz = self.emit(op::BITCAST, f, &[s]);
        self.emit(op::SELECT, f, &[iz, sz, x])
    }

    fn inst(&mut self, i: &Inst) -> Result<(), LiftError> {
        let rty_ir = i.result.map(|r| self.func.ty(r));
        let rty = match rty_ir {
            Some(t) => self.ty(t),
            None => 0,
        };
        let a: Vec<u32> = i.args.iter().map(|v| self.id(*v)).collect();
        let arg_ty = i.args.first().map(|v| self.func.ty(*v));
        let is_bool = arg_ty == Some(Ty::Bool);
        let wide = arg_ty.is_some_and(|t| t.bits() == 64);
        let simple = |o: u16| Some((o, a.clone()));
        let mut nocontract = false;
        let plain: Option<(u16, Vec<u32>)> = match &i.op {
            IrOp::IAdd => simple(op::I_ADD),
            IrOp::ISub => simple(op::I_SUB),
            IrOp::IMul => simple(op::I_MUL),
            IrOp::UDiv => simple(op::U_DIV),
            IrOp::UMod => simple(op::U_MOD),
            IrOp::And => simple(if is_bool { op::LOGICAL_AND } else { op::BITWISE_AND }),
            IrOp::Or => simple(if is_bool { op::LOGICAL_OR } else { op::BITWISE_OR }),
            IrOp::Xor => simple(if is_bool { op::LOGICAL_NOT_EQUAL } else { op::BITWISE_XOR }),
            IrOp::Not => simple(if is_bool { op::LOGICAL_NOT } else { op::NOT }),
            IrOp::Shl => simple(op::SHIFT_LEFT_LOGICAL),
            IrOp::LShr => simple(op::SHIFT_RIGHT_LOGICAL),
            IrOp::AShr => simple(op::SHIFT_RIGHT_ARITHMETIC),
            IrOp::BitExtractU => simple(op::BIT_FIELD_U_EXTRACT),
            IrOp::BitExtractS => simple(op::BIT_FIELD_S_EXTRACT),
            IrOp::BitInsert => simple(op::BIT_FIELD_INSERT),
            IrOp::BitReverse => simple(op::BIT_REVERSE),
            IrOp::BitCount if !wide => simple(op::BIT_COUNT),
            IrOp::ICmp(c) => simple(match (c, is_bool) {
                (IntCmp::Eq, true) => op::LOGICAL_EQUAL,
                (IntCmp::Ne, true) => op::LOGICAL_NOT_EQUAL,
                (IntCmp::Eq, _) => op::I_EQUAL,
                (IntCmp::Ne, _) => op::I_NOT_EQUAL,
                (IntCmp::ULt, _) => op::U_LESS_THAN,
                (IntCmp::ULe, _) => op::U_LESS_THAN_EQUAL,
                (IntCmp::UGt, _) => op::U_GREATER_THAN,
                (IntCmp::UGe, _) => op::U_GREATER_THAN_EQUAL,
                (IntCmp::SLt, _) => op::S_LESS_THAN,
                (IntCmp::SLe, _) => op::S_LESS_THAN_EQUAL,
                (IntCmp::SGt, _) => op::S_GREATER_THAN,
                (IntCmp::SGe, _) => op::S_GREATER_THAN_EQUAL,
            }),
            IrOp::FCmp(c) if !matches!(c, FloatCmp::Ord | FloatCmp::Unord) => simple(match c {
                FloatCmp::OEq => op::F_ORD_EQUAL,
                FloatCmp::ONe => op::F_ORD_NOT_EQUAL,
                FloatCmp::OLt => op::F_ORD_LESS_THAN,
                FloatCmp::OLe => op::F_ORD_LESS_THAN_EQUAL,
                FloatCmp::OGt => op::F_ORD_GREATER_THAN,
                FloatCmp::OGe => op::F_ORD_GREATER_THAN_EQUAL,
                FloatCmp::UEq => op::F_UNORD_EQUAL,
                FloatCmp::UNe => op::F_UNORD_NOT_EQUAL,
                FloatCmp::ULt => op::F_UNORD_LESS_THAN,
                FloatCmp::ULe => op::F_UNORD_LESS_THAN_EQUAL,
                FloatCmp::UGt => op::F_UNORD_GREATER_THAN,
                _ => op::F_UNORD_GREATER_THAN_EQUAL,
            }),
            IrOp::LogicalAnd => simple(op::LOGICAL_AND),
            IrOp::LogicalOr => simple(op::LOGICAL_OR),
            IrOp::LogicalNot => simple(op::LOGICAL_NOT),
            IrOp::Select => simple(op::SELECT),
            IrOp::FAdd | IrOp::FSub | IrOp::FMul | IrOp::FDiv => {
                nocontract = true;
                simple(match i.op {
                    IrOp::FAdd => op::F_ADD,
                    IrOp::FSub => op::F_SUB,
                    IrOp::FMul => op::F_MUL,
                    _ => op::F_DIV,
                })
            }
            IrOp::FNeg => simple(op::F_NEGATE),
            IrOp::ConvFToU => simple(op::CONVERT_F_TO_U),
            IrOp::ConvFToS => simple(op::CONVERT_F_TO_S),
            IrOp::ConvUToF => simple(op::CONVERT_U_TO_F),
            IrOp::ConvSToF => simple(op::CONVERT_S_TO_F),
            IrOp::FConvert => simple(op::F_CONVERT),
            IrOp::Construct => simple(op::COMPOSITE_CONSTRUCT),
            IrOp::Extract(k) => Some((op::COMPOSITE_EXTRACT, vec![a[0], *k])),
            _ => None,
        };
        if let (Some((o, ops)), Some(r)) = (plain, i.result) {
            let rid = self.id(r);
            self.emit_to(o, rty, rid, &ops);
            if nocontract {
                self.m.decorate(rid, deco::NO_CONTRACTION, &[]);
            }
            return Ok(());
        }
        let ext = |f: u32| Some(f);
        let gl = match &i.op {
            IrOp::UMin => ext(glsl::U_MIN),
            IrOp::UMax => ext(glsl::U_MAX),
            IrOp::SMin => ext(glsl::S_MIN),
            IrOp::SMax => ext(glsl::S_MAX),
            IrOp::FindMsbU => ext(glsl::FIND_U_MSB),
            IrOp::FindMsbS => ext(glsl::FIND_S_MSB),
            IrOp::FindLsb if !wide => ext(glsl::FIND_I_LSB),
            IrOp::Fma if !(self.cfg.host.shader_fma_f32 && rty_ir == Some(Ty::F32)) => ext(glsl::FMA),
            IrOp::FMin => ext(glsl::N_MIN),
            IrOp::FMax => ext(glsl::N_MAX),
            IrOp::FAbs => ext(glsl::F_ABS),
            IrOp::Floor => ext(glsl::FLOOR),
            IrOp::Ceil => ext(glsl::CEIL),
            IrOp::Trunc => ext(glsl::TRUNC),
            IrOp::RoundEven => ext(glsl::ROUND_EVEN),
            IrOp::Fract => ext(glsl::FRACT),
            IrOp::Sqrt => ext(glsl::SQRT),
            IrOp::InvSqrt => ext(glsl::INVERSE_SQRT),
            IrOp::Exp2 => ext(glsl::EXP2),
            IrOp::Log2 => ext(glsl::LOG2),
            IrOp::Sin => ext(glsl::SIN),
            IrOp::Cos => ext(glsl::COS),
            IrOp::Ldexp => ext(glsl::LDEXP),
            _ => None,
        };
        if let (Some(f), Some(r)) = (gl, i.result) {
            let rid = self.id(r);
            let mut ops = vec![self.m.glsl, f];
            ops.extend(&a);
            self.emit_to(op::EXT_INST, rty, rid, &ops);
            if f == glsl::FMA {
                // Without `shaderFmaFloat32` the fused multiply-add stays one rounding by declaration only; RDNA2
                // compiles it to native `v_fma_f32` (spec 11 §3).
                self.m.decorate(rid, deco::NO_CONTRACTION, &[]);
            }
            return Ok(());
        }
        let result: Option<u32> = match &i.op {
            IrOp::Const(_) | IrOp::Undef | IrOp::Phi(_) => return Ok(()),
            IrOp::Fma => {
                // `VK_KHR_shader_fma`: a single-rounding fused multiply-add that the implementation must honour.
                self.m.caps.insert(cap::FMA_KHR);
                self.m.exts.insert("SPV_KHR_fma");
                Some(self.emit(op::FMA_KHR, rty, &a))
            }
            IrOp::UMulHi | IrOp::SMulHi => {
                let st = self.m.ty(op::TYPE_STRUCT, &[rty, rty]);
                let o = if i.op == IrOp::UMulHi { op::U_MUL_EXTENDED } else { op::S_MUL_EXTENDED };
                let s = self.emit(o, st, &a);
                Some(self.emit(op::COMPOSITE_EXTRACT, rty, &[s, 1]))
            }
            IrOp::BitCount => {
                let u = self.m.uint(32);
                let (lo, hi) = self.split64(a[0]);
                let cl = self.emit(op::BIT_COUNT, u, &[lo]);
                let ch = self.emit(op::BIT_COUNT, u, &[hi]);
                Some(self.emit(op::I_ADD, u, &[cl, ch]))
            }
            IrOp::FindLsb => {
                let (u, b) = (self.m.uint(32), self.m.bool());
                let (lo, hi) = self.split64(a[0]);
                let fl = self.ext(u, glsl::FIND_I_LSB, &[lo]);
                let fh = self.ext(u, glsl::FIND_I_LSB, &[hi]);
                let (k32, z, none) = (self.m.const_u32(32), self.m.const_u32(0), self.m.const_u32(u32::MAX));
                let fh32 = self.emit(op::I_ADD, u, &[fh, k32]);
                let hnz = self.emit(op::I_NOT_EQUAL, b, &[hi, z]);
                let upper = self.emit(op::SELECT, u, &[hnz, fh32, none]);
                let lnz = self.emit(op::I_NOT_EQUAL, b, &[lo, z]);
                Some(self.emit(op::SELECT, u, &[lnz, fl, upper]))
            }
            IrOp::FCmp(c) => {
                let b = self.m.bool();
                let na = self.emit(op::IS_NAN, b, &[a[0]]);
                let nb = self.emit(op::IS_NAN, b, &[a[1]]);
                let any = self.emit(op::LOGICAL_OR, b, &[na, nb]);
                Some(if *c == FloatCmp::Unord { any } else { self.emit(op::LOGICAL_NOT, b, &[any]) })
            }
            IrOp::Rcp => {
                let one = self.cnst(rty_ir.unwrap_or(Ty::F32), u64::from(1.0f32.to_bits()));
                let r = self.emit(op::F_DIV, rty, &[one, a[0]]);
                self.m.decorate(r, deco::NO_CONTRACTION, &[]);
                Some(r)
            }
            IrOp::Saturate => {
                let t = rty_ir.unwrap_or(Ty::F32);
                let one = if t == Ty::F16 { 0x3C00 } else { u64::from(1.0f32.to_bits()) };
                let (z, o) = (self.cnst(t, 0), self.cnst(t, one));
                Some(self.ext(rty, glsl::N_CLAMP, &[a[0], z, o]))
            }
            IrOp::DenormFlushF32 => Some(self.flush(a[0])),
            IrOp::UConvert | IrOp::SConvert | IrOp::Bitcast => {
                let src = self.vty(i.args[0]);
                if src == rty {
                    Some(a[0])
                } else {
                    let o = match i.op {
                        IrOp::UConvert => op::U_CONVERT,
                        IrOp::SConvert => op::S_CONVERT,
                        _ => op::BITCAST,
                    };
                    let src_ty = self.func.ty(i.args[0]);
                    let v = match (o == op::BITCAST, src_ty, rty_ir) {
                        (true, Ty::F32, Some(Ty::U32 | Ty::I32)) => self.f32_bits(a[0]),
                        _ => self.emit(o, rty, &[a[0]]),
                    };
                    match (o == op::BITCAST, src_ty, rty_ir) {
                        (true, Ty::F32, _) => _ = self.f32_src.insert(v, a[0]),
                        (true, Ty::U32 | Ty::I32, Some(Ty::F32)) => _ = self.u32_src.insert(v, a[0]),
                        _ => {}
                    }
                    Some(v)
                }
            }
            IrOp::MakeU64 => {
                let u = self.m.uint(32);
                let v2 = self.m.vec(u, 2);
                let c = self.emit(op::COMPOSITE_CONSTRUCT, v2, &[a[0], a[1]]);
                Some(self.emit(op::BITCAST, rty, &[c]))
            }
            IrOp::U64Lo => Some(self.split64(a[0]).0),
            IrOp::U64Hi => Some(self.split64(a[0]).1),
            IrOp::Builtin(b) => {
                let (code, comp) = match b {
                    Builtin::SubgroupInvocationId => (41, None),
                    Builtin::SubgroupId => (40, None),
                    Builtin::WorkgroupId(axis) => (26, Some(u32::from(*axis))),
                    other => {
                        let v = self.entry_builtin(i, *other, rty)?;
                        if let Some(r) = i.result {
                            self.bind(r, v, rty);
                        }
                        return Ok(());
                    }
                };
                if let Some(c) = comp {
                    let v = self.builtin(code, Ty::Vec3(Scalar::U32));
                    Some(self.emit(op::COMPOSITE_EXTRACT, rty, &[v, c]))
                } else {
                    Some(self.builtin(code, Ty::U32))
                }
            }
            IrOp::SgBallot | IrOp::SgBroadcast | IrOp::SgBroadcastFirst | IrOp::SgShuffle => {
                self.m.caps.insert(cap::GROUP_NON_UNIFORM);
                let o = match i.op {
                    IrOp::SgBallot => op::GROUP_NON_UNIFORM_BALLOT,
                    IrOp::SgBroadcast => op::GROUP_NON_UNIFORM_BROADCAST,
                    IrOp::SgBroadcastFirst => op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
                    _ => op::GROUP_NON_UNIFORM_SHUFFLE,
                };
                self.m.caps.insert(if o == op::GROUP_NON_UNIFORM_SHUFFLE {
                    cap::GROUP_NON_UNIFORM_SHUFFLE
                } else {
                    cap::GROUP_NON_UNIFORM_BALLOT
                });
                let sc = self.m.const_u32(scope::SUBGROUP);
                let mut ops = vec![sc];
                ops.extend(&a);
                Some(self.emit(o, rty, &ops))
            }
            IrOp::PushLoad(off) => Some(self.push_load(*off)?),
            IrOp::BankAddress(bank) if self.cfg.push.path == ConstantPath::Bda => {
                let off = self
                    .cfg
                    .push
                    .bank_push_offset(*bank)
                    .flatten()
                    .ok_or(LiftError::ResourceUnresolved { offset: i.offset })?;
                Some(self.push_load(off)?)
            }
            IrOp::UboLoad(bank) => Some(self.bank_load(*bank, a[0])?),
            IrOp::CodeLoad => {
                let var = self.g.code.ok_or(LiftError::ResourceUnresolved { offset: i.offset })?;
                let u = self.m.uint(32);
                let idx = self.dword_index(a[0]);
                let last = self.m.const_u32(self.func.code.len() as u32 - 1);
                let b = self.m.bool();
                let inside = self.emit(op::U_LESS_THAN_EQUAL, b, &[idx, last]);
                let clamped = self.emit(op::SELECT, u, &[inside, idx, last]);
                let pt = self.m.ptr(class::PRIVATE, u);
                let p = self.emit(op::ACCESS_CHAIN, pt, &[var, clamped]);
                let v = self.emit(op::LOAD, u, &[p]);
                let zero = self.m.const_u32(0);
                Some(self.emit(op::SELECT, u, &[inside, v, zero]))
            }
            IrOp::BdaLoad | IrOp::BdaStore | IrOp::BdaAtomic(_) => {
                let pred = *i.args.last().ok_or_else(|| unsupported(i))?;
                let op_kind = i.op.clone();
                self.predicated(pred, i.result.map(|_| rty), |e| {
                    let u = e.m.uint(32);
                    let p = e.psb_ptr(a[0]);
                    Ok(match op_kind {
                        IrOp::BdaLoad => Some(e.emit(op::LOAD, u, &[p, MEM_BDA, 4])),
                        IrOp::BdaStore => {
                            inst(&mut e.body, op::STORE, &[p, a[1], MEM_BDA, 4]);
                            None
                        }
                        IrOp::BdaAtomic(k) => Some(e.atomic(k, p, scope::QUEUE_FAMILY, &a[1..a.len() - 1])),
                        _ => None,
                    })
                })?
            }
            IrOp::BufferLoad(r) | IrOp::BufferStore(r) | IrOp::BufferAtomic(r, _) => {
                let var =
                    *self.g.buffers.get(r.0 as usize).ok_or(LiftError::ResourceUnresolved { offset: i.offset })?;
                let pred = *i.args.last().ok_or_else(|| unsupported(i))?;
                let op_kind = i.op.clone();
                self.predicated(pred, i.result.map(|_| rty), |e| {
                    let u = e.m.uint(32);
                    let idx = e.dword_index(a[0]);
                    let pt = e.m.ptr(class::STORAGE_BUFFER, u);
                    let zero = e.m.const_u32(0);
                    let p = e.emit(op::ACCESS_CHAIN, pt, &[var, zero, idx]);
                    Ok(match op_kind {
                        IrOp::BufferLoad(_) => Some(e.emit(op::LOAD, u, &[p, MEM_NON_PRIVATE])),
                        IrOp::BufferStore(_) => {
                            inst(&mut e.body, op::STORE, &[p, a[1], MEM_NON_PRIVATE]);
                            None
                        }
                        IrOp::BufferAtomic(_, k) => Some(e.atomic(k, p, scope::QUEUE_FAMILY, &a[1..a.len() - 1])),
                        _ => None,
                    })
                })?
            }
            IrOp::LdsLoad | IrOp::LdsStore if self.cfg.stage == Stage::TessControl => {
                let var = self.g.lds.ok_or(LiftError::ResourceUnresolved { offset: i.offset })?;
                let pred = *i.args.last().ok_or_else(|| unsupported(i))?;
                let store = i.op == IrOp::LdsStore;
                self.predicated(pred, i.result.map(|_| rty), |e| {
                    let p = e.patch_lds_ptr(var, a[0]);
                    if store {
                        inst(&mut e.body, op::STORE, &[p, a[1]]);
                        return Ok(None);
                    }
                    let u = e.m.uint(32);
                    Ok(Some(e.emit(op::LOAD, u, &[p])))
                })?
            }
            IrOp::Export(x) => {
                self.export(i, *x, &a)?;
                None
            }
            IrOp::Attr { attr, chan, .. } => Some(self.attr(i, *attr, *chan)?),
            IrOp::Deriv(k) => Some(self.deriv(*k, rty, a[0])),
            IrOp::LdsLoad | IrOp::LdsStore | IrOp::LdsAtomic(_) => {
                let var = self.g.lds.ok_or(LiftError::ResourceUnresolved { offset: i.offset })?;
                let pred = *i.args.last().ok_or_else(|| unsupported(i))?;
                let op_kind = i.op.clone();
                self.predicated(pred, i.result.map(|_| rty), |e| {
                    let u = e.m.uint(32);
                    let idx = e.dword_index(a[0]);
                    let (n, b) = (e.m.const_u32(e.lds_dwords()), e.m.bool());
                    let inside = e.emit(op::U_LESS_THAN, b, &[idx, n]);
                    let idx = e.emit(op::SELECT, u, &[inside, idx, n]);
                    let pt = e.m.ptr(class::WORKGROUP, u);
                    let p = e.emit(op::ACCESS_CHAIN, pt, &[var, idx]);
                    let zero = e.m.const_u32(0);
                    let r = match op_kind {
                        // Relaxed RMW forms, not `OpAtomicLoad`/`OpAtomicStore`: the AMD Windows driver fails or faults
                        // compiling Workgroup atomic loads/stores [M: oracle diff mem_lds_atomic]. Same relaxed semantics.
                        IrOp::LdsLoad => e.atomic(AtomicOp::Or, p, scope::WORKGROUP, &[zero]),
                        IrOp::LdsStore => {
                            e.atomic(AtomicOp::Exchange, p, scope::WORKGROUP, &[a[1]]);
                            return Ok(None);
                        }
                        IrOp::LdsAtomic(k) => e.atomic(k, p, scope::WORKGROUP, &a[1..a.len() - 1]),
                        _ => return Ok(None),
                    };
                    Ok(Some(e.emit(op::SELECT, u, &[inside, r, zero])))
                })?
            }
            IrOp::ImageLoad(ir)
            | IrOp::ImageStore(ir)
            | IrOp::ImageSample(ir)
            | IrOp::ImageSampleOp(ir, _)
            | IrOp::ImageQuery(ir)
            | IrOp::ImageAtomic(ir, _) => {
                self.image(i, *ir, &a, rty)?
            }
            IrOp::Barrier | IrOp::SubgroupBarrier => {
                let s = if i.op == IrOp::Barrier { scope::WORKGROUP } else { scope::SUBGROUP };
                // Tessellation control has no LDS here: its barrier orders patch outputs (`OutputMemory`) instead.
                let sem = if self.cfg.stage == Stage::TessControl { SEM_BARRIER_TCS } else { SEM_BARRIER };
                let (sc, sem) = (self.m.const_u32(s), self.m.const_u32(sem));
                inst(&mut self.body, op::CONTROL_BARRIER, &[sc, sc, sem]);
                None
            }
            _ => return Err(unsupported(i)),
        };
        if let (Some(r), Some(v)) = (i.result, result) {
            self.bind(r, v, rty);
        }
        Ok(())
    }

    /// Binds an IR result to an emitted id; a result already referenced (by a phi) is defined by a copy.
    fn bind(&mut self, r: Value, v: u32, rty: u32) {
        if self.ids[r.index()] == 0 {
            self.ids[r.index()] = v;
        } else if self.ids[r.index()] != v {
            let id = self.ids[r.index()];
            self.emit_to(op::COPY_OBJECT, rty, id, &[v]);
        }
    }

    fn block(&mut self, b: usize) -> Result<(), LiftError> {
        let func = self.func;
        let block = &func.blocks[b];
        inst(&mut self.body, op::LABEL, &[self.labels[b]]);
        self.region += 1;
        self.cur_label = self.labels[b];
        self.current = b;
        self.piece_cursor = 0;
        for i in &block.insts {
            if let (IrOp::Phi(preds), Some(r)) = (&i.op, i.result) {
                let ty = self.vty(r);
                let rid = self.id(r);
                let mut ops = vec![ty, rid];
                for (p, v) in preds.iter().zip(&i.args) {
                    ops.push(self.id(*v));
                    ops.push(self.exit[p.index()]);
                }
                inst(&mut self.body, op::PHI, &ops);
            }
        }
        for i in block.insts.iter().filter(|i| !matches!(i.op, IrOp::Phi(_))) {
            self.inst(i)?;
        }
        let l = &self.labels;
        match block.merge {
            Some(Merge::Selection(m)) => inst(&mut self.body, op::SELECTION_MERGE, &[l[m.index()], 0]),
            Some(Merge::Loop { merge, cont }) => {
                inst(&mut self.body, op::LOOP_MERGE, &[l[merge.index()], l[cont.index()], 0])
            }
            None => {}
        }
        match &block.term {
            Terminator::Branch(t) => inst(&mut self.body, op::BRANCH, &[self.labels[t.index()]]),
            Terminator::CondBranch { cond, t, f } => {
                let c = self.id(*cond);
                inst(&mut self.body, op::BRANCH_CONDITIONAL, &[c, self.labels[t.index()], self.labels[f.index()]]);
            }
            Terminator::Switch { sel, default, cases } => {
                let mut ops = vec![self.id(*sel), self.labels[default.index()]];
                for (k, t) in cases {
                    ops.push(*k);
                    ops.push(self.labels[t.index()]);
                }
                inst(&mut self.body, op::SWITCH, &ops);
            }
            // A task (amplification) shader ends in `OpEmitMeshTasksEXT`; no task payload is modelled yet, so it
            // launches no mesh workgroups (payload linkage is the mesh-pipeline slice).
            Terminator::Return if self.cfg.stage == Stage::Amplification => {
                let z = self.m.const_u32(0);
                inst(&mut self.body, op::EMIT_MESH_TASKS_EXT, &[z, z, z]);
            }
            Terminator::Return => inst(&mut self.body, op::RETURN, &[]),
            Terminator::Unreachable => inst(&mut self.body, op::UNREACHABLE, &[]),
        }
        Ok(())
    }
}

/// Emits the SPIR-V 1.6 module for a structured, lowered SSA function.
pub fn emit(
    func: &Function,
    cfg: &LiftConfig,
    res: &Resources,
    float: &FloatModes,
    launch: &Launch,
) -> Result<Vec<u32>, LiftError> {
    let mut m = Module::new();
    for c in [cap::SHADER, cap::VULKAN_MEMORY_MODEL, cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES] {
        m.caps.insert(c);
    }
    let n = func.blocks.len();
    let mut e = Emitter {
        m,
        func,
        cfg,
        res,
        g: Globals {
            push: None,
            banks: HashMap::new(),
            buffers: Vec::new(),
            images: Vec::new(),
            samplers: Vec::new(),
            lds: None,
            code: None,
            builtins: HashMap::new(),
            io: gfx::StageVars::default(),
        },
        ids: vec![0; func.values.len()],
        labels: Vec::new(),
        exit: Vec::new(),
        pieces: vec![Vec::new(); n],
        piece_cursor: 0,
        current: 0,
        body: Vec::new(),
        cur_label: 0,
        defs: func.defs(),
        image_types: res.images.iter().zip(0u32..).map(|(b, s)| image::sampled_type(func, cfg, b, s)).collect(),
        f32_src: HashMap::new(),
        u32_bits: HashMap::new(),
        u32_src: HashMap::new(),
        bits_of: HashMap::new(),
        region: 0,
    };
    e.setup()?;
    for b in &func.blocks {
        for i in &b.insts {
            let Some(r) = i.result else { continue };
            let t = func.ty(r);
            match i.op {
                IrOp::Const(bits) => {
                    e.ids[r.index()] = e.cnst(t, bits);
                    if matches!(t, Ty::U32 | Ty::I32) {
                        e.u32_bits.insert(e.ids[r.index()], bits);
                    }
                }
                IrOp::Undef => {
                    let ty = e.ty(t);
                    e.ids[r.index()] = e.m.undef(ty);
                }
                _ => {}
            }
        }
    }
    e.labels = (0..n).map(|_| e.m.id()).collect();
    e.exit = e.labels.clone();
    for (bi, b) in func.blocks.iter().enumerate() {
        for i in &b.insts {
            if !i.op.is_predicated() || i.op.is_implicit_sample() || !i.args.last().is_some_and(|p| !e.is_true(*p)) {
                continue;
            }
            let count = match i.op {
                // A `vm` export branches to demote and (unless `null`) again to predicate the output store.
                IrOp::Export(x) => usize::from(x.vm) + usize::from(x.target != biscuit_isa::ExpTarget::Null),
                _ => 1,
            };
            for _ in 0..count {
                let (t, mm) = (e.m.id(), e.m.id());
                e.pieces[bi].push((t, mm));
                e.exit[bi] = mm;
            }
        }
    }
    let split = e.pieces.iter().any(|p| !p.is_empty());
    let void = e.m.void();
    let fnty = e.m.ty(op::TYPE_FUNCTION, &[void]);
    let fid = e.m.id();
    inst(&mut e.body, op::FUNCTION, &[void, fid, 0, fnty]);
    for b in 0..n {
        e.block(b)?;
    }
    inst(&mut e.body, op::FUNCTION_END, &[]);
    let body = std::mem::take(&mut e.body);
    let mut m = e.m;
    let [x, y, z] = launch.local_size;
    let model = match cfg.stage {
        Stage::Compute => {
            m.modes.push(vec![17, x, y, z]);
            5
        }
        Stage::Vertex => 0,
        Stage::Fragment => {
            m.modes.push(vec![7]);
            4
        }
        Stage::Geometry => {
            m.caps.insert(cap::GEOMETRY);
            m.modes.extend([vec![19], vec![27], vec![26, 1], vec![0, 1]]);
            3
        }
        Stage::TessControl => {
            m.caps.insert(cap::TESSELLATION);
            m.modes.push(vec![26, 1]);
            1
        }
        Stage::TessEval => {
            m.caps.insert(cap::TESSELLATION);
            m.modes.extend([vec![22], vec![1], vec![4]]);
            2
        }
        Stage::Mesh => {
            m.caps.insert(cap::MESH_SHADING_EXT);
            m.exts.insert("SPV_EXT_mesh_shader");
            // OutputVertices = 26, OutputPrimitivesEXT = 5270; OutputPoints = 27, OutputLinesEXT = 5269,
            // OutputTrianglesEXT = 5298 [A: SPV_EXT_mesh_shader].
            let o = cfg.mesh;
            let topology = match o.topology {
                MeshTopology::Points => 27,
                MeshTopology::Lines => 5269,
                MeshTopology::Triangles => 5298,
            };
            let (v, p) = (o.max_vertices.max(1), o.max_primitives.max(1));
            m.modes.extend([vec![17, x, y, z], vec![26, v], vec![5270, p], vec![topology]]);
            5365
        }
        Stage::Amplification => {
            m.caps.insert(cap::MESH_SHADING_EXT);
            m.exts.insert("SPV_EXT_mesh_shader");
            m.modes.push(vec![17, x, y, z]);
            5364
        }
    };
    if float.denorm_preserve {
        m.caps.insert(cap::DENORM_PRESERVE);
        m.modes.push(vec![4459, 32]);
    }
    if float.denorm_flush_to_zero {
        m.caps.insert(cap::DENORM_FLUSH_TO_ZERO);
        m.modes.push(vec![4460, 32]);
    }
    if float.signed_zero_inf_nan_preserve {
        m.caps.insert(cap::SIGNED_ZERO_INF_NAN_PRESERVE);
        m.modes.push(vec![4461, 32]);
    }
    if float.denorm_preserve16 {
        m.caps.insert(cap::DENORM_PRESERVE);
        m.modes.push(vec![module::mode::DENORM_PRESERVE, 16]);
    }
    if float.signed_zero_inf_nan_preserve16 {
        m.caps.insert(cap::SIGNED_ZERO_INF_NAN_PRESERVE);
        m.modes.push(vec![module::mode::SIGNED_ZERO_INF_NAN_PRESERVE, 16]);
    }
    // Subgroup ops after control flow (structured branches or EXEC-predicated memory splits) are only defined to see
    // the whole subgroup when the module declares subgroup-uniform control flow (SPV_KHR_subgroup_uniform_control_flow).
    let subgroup_ops = func.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(i.op, IrOp::SgBallot | IrOp::SgBroadcast | IrOp::SgBroadcastFirst | IrOp::SgShuffle)
    });
    let branches = n > 1 || split;
    let workgroup_stage = matches!(cfg.stage, Stage::Compute | Stage::Mesh | Stage::Amplification);
    if workgroup_stage && subgroup_ops && branches {
        if !cfg.host.subgroup_uniform_control_flow {
            return Err(LiftError::UnsupportedOp { offset: 0, op: "subgroup uniform control flow" });
        }
        m.exts.insert("SPV_KHR_subgroup_uniform_control_flow");
        m.modes.push(vec![4421]);
    }
    let words = m.finish(model, fid, &body);
    if !module::well_formed(&words) {
        return Err(LiftError::UnsupportedOp { offset: 0, op: "SPIR-V instruction exceeds word limit" });
    }
    Ok(words)
}
