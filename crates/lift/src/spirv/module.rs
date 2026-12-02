//! SPIR-V module builder: id allocation, deduplicated types and constants, sections in logical-layout order.
//! Numeric enumerants are from the SPIR-V 1.6 unified specification and GLSL.std.450 [A].

use std::collections::{BTreeSet, HashMap};

/// Opcodes used by the emitter.
#[allow(missing_docs)]
pub mod op {
    pub const UNDEF: u16 = 1;
    pub const EXTENSION: u16 = 10;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONSTANT_NULL: u16 = 46;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COPY_OBJECT: u16 = 83;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
    pub const IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE_GATHER: u16 = 96;
    pub const IMAGE_DREF_GATHER: u16 = 97;
    pub const IMAGE_READ: u16 = 98;
    pub const IMAGE_WRITE: u16 = 99;
    pub const IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const IMAGE_QUERY_LEVELS: u16 = 106;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const F_DIV: u16 = 136;
    pub const U_MOD: u16 = 137;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const IS_NAN: u16 = 156;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const DPDX_FINE: u16 = 210;
    pub const DPDY_FINE: u16 = 211;
    pub const DPDX_COARSE: u16 = 213;
    pub const DPDY_COARSE: u16 = 214;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const RETURN: u16 = 253;
    pub const UNREACHABLE: u16 = 255;
    pub const GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    /// `SPV_KHR_fma` (SPIR-V grammar of SDK 1.4.363).
    pub const FMA_KHR: u16 = 4427;
    /// `SPV_EXT_mesh_shader` task-shader terminator.
    pub const EMIT_MESH_TASKS_EXT: u16 = 5294;
    /// Core in SPIR-V 1.6.
    pub const DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
}

/// Capabilities used by the emitter.
#[allow(missing_docs)]
pub mod cap {
    pub const SHADER: u32 = 1;
    pub const GEOMETRY: u32 = 2;
    pub const TESSELLATION: u32 = 3;
    pub const FLOAT16: u32 = 9;
    pub const FLOAT64: u32 = 10;
    pub const INT64: u32 = 11;
    pub const STORAGE_IMAGE_MULTISAMPLE: u32 = 27;
    pub const SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
    pub const IMAGE_MS_ARRAY: u32 = 30;
    pub const STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 31;
    pub const CLIP_DISTANCE: u32 = 32;
    pub const CULL_DISTANCE: u32 = 33;
    pub const SAMPLE_RATE_SHADING: u32 = 35;
    pub const SAMPLED_1D: u32 = 43;
    pub const IMAGE_1D: u32 = 44;
    pub const SAMPLED_CUBE_ARRAY: u32 = 45;
    pub const IMAGE_QUERY: u32 = 50;
    pub const DERIVATIVE_CONTROL: u32 = 51;
    pub const STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
    pub const STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const DENORM_PRESERVE: u32 = 4464;
    pub const DENORM_FLUSH_TO_ZERO: u32 = 4465;
    pub const SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
    pub const STENCIL_EXPORT_EXT: u32 = 5013;
    pub const MESH_SHADING_EXT: u32 = 5283;
    pub const SHADER_NON_UNIFORM: u32 = 5301;
    pub const SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
    pub const STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
    pub const VULKAN_MEMORY_MODEL: u32 = 5345;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;
    /// `FMAKHR` (`SPV_KHR_fma`).
    pub const FMA_KHR: u32 = 6030;
}

/// Storage classes.
#[allow(missing_docs)]
pub mod class {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const WORKGROUP: u32 = 4;
    pub const PRIVATE: u32 = 6;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const IMAGE: u32 = 11;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

/// Decorations.
#[allow(missing_docs)]
pub mod deco {
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILTIN: u32 = 11;
    pub const NO_PERSPECTIVE: u32 = 13;
    pub const FLAT: u32 = 14;
    pub const PATCH: u32 = 15;
    pub const CENTROID: u32 = 16;
    pub const SAMPLE: u32 = 17;
    pub const NON_WRITABLE: u32 = 24;
    pub const LOCATION: u32 = 30;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const NO_CONTRACTION: u32 = 42;
    pub const NON_UNIFORM: u32 = 5300;
}

/// `BuiltIn` values.
#[allow(missing_docs)]
pub mod bi {
    pub const POSITION: u32 = 0;
    pub const POINT_SIZE: u32 = 1;
    pub const CLIP_DISTANCE: u32 = 3;
    pub const CULL_DISTANCE: u32 = 4;
    pub const PRIMITIVE_ID: u32 = 7;
    pub const INVOCATION_ID: u32 = 8;
    pub const FRAG_COORD: u32 = 15;
    pub const FRONT_FACING: u32 = 17;
    pub const SAMPLE_ID: u32 = 18;
    pub const SAMPLE_MASK: u32 = 20;
    pub const FRAG_DEPTH: u32 = 22;
    pub const HELPER_INVOCATION: u32 = 23;
    pub const VERTEX_INDEX: u32 = 42;
    pub const INSTANCE_INDEX: u32 = 43;
    pub const FRAG_STENCIL_REF_EXT: u32 = 5014;
}

/// Execution modes.
#[allow(missing_docs)]
pub mod mode {
    pub const DEPTH_REPLACING: u32 = 12;
    pub const DENORM_PRESERVE: u32 = 4459;
    pub const SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
    pub const STENCIL_REF_REPLACING_EXT: u32 = 5027;
}

/// Scopes.
#[allow(missing_docs)]
pub mod scope {
    pub const WORKGROUP: u32 = 2;
    pub const SUBGROUP: u32 = 3;
    pub const QUEUE_FAMILY: u32 = 5;
}

/// GLSL.std.450 instructions.
#[allow(missing_docs)]
pub mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const FMA: u32 = 50;
    pub const LDEXP: u32 = 53;
    pub const FIND_I_LSB: u32 = 73;
    pub const FIND_S_MSB: u32 = 74;
    pub const FIND_U_MSB: u32 = 75;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    pub const N_CLAMP: u32 = 81;
}

/// Appends one instruction. A word count past 16 bits cannot be encoded: it is written as 0 (never valid), never
/// truncated, and [`well_formed`] rejects the module.
pub fn inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let words = u32::try_from(operands.len() + 1).ok().filter(|w| *w <= 0xFFFF).unwrap_or(0);
    buf.push((words << 16) | u32::from(opcode));
    buf.extend_from_slice(operands);
}

/// True when every instruction after the 5-word header has a non-zero word count that ends inside the module.
pub fn well_formed(words: &[u32]) -> bool {
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if len == 0 || i + len > words.len() {
            return false;
        }
        i += len;
    }
    i == words.len()
}

/// Nul-terminated, zero-padded literal string words.
pub fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Module under construction.
#[derive(Debug, Default)]
pub struct Module {
    bound: u32,
    /// Declared capabilities.
    pub caps: BTreeSet<u32>,
    /// Declared extensions.
    pub exts: BTreeSet<&'static str>,
    /// Decorations section.
    pub decos: Vec<u32>,
    /// Types, constants and global variables.
    pub globals: Vec<u32>,
    /// Execution modes (operands after the entry id).
    pub modes: Vec<Vec<u32>>,
    /// Global variables (entry-point interface).
    pub interface: Vec<u32>,
    types: HashMap<Vec<u32>, u32>,
    consts: HashMap<(u32, u64), u32>,
    undefs: HashMap<u32, u32>,
    nulls: HashMap<u32, u32>,
    /// GLSL.std.450 import id.
    pub glsl: u32,
}

impl Module {
    /// New module with the GLSL.std.450 import reserved.
    pub fn new() -> Self {
        let mut m = Self { bound: 1, ..Default::default() };
        m.glsl = m.id();
        m
    }

    /// Fresh id.
    pub fn id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    /// Deduplicated type.
    pub fn ty(&mut self, opcode: u16, operands: &[u32]) -> u32 {
        let mut key = vec![u32::from(opcode)];
        key.extend_from_slice(operands);
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        let id = self.id();
        let mut ops = vec![id];
        ops.extend_from_slice(operands);
        inst(&mut self.globals, opcode, &ops);
        self.types.insert(key, id);
        id
    }

    /// Type that is never deduplicated (decorated structs and arrays).
    pub fn ty_unique(&mut self, opcode: u16, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend_from_slice(operands);
        inst(&mut self.globals, opcode, &ops);
        id
    }

    /// `void`.
    pub fn void(&mut self) -> u32 {
        self.ty(op::TYPE_VOID, &[])
    }

    /// `bool`.
    pub fn bool(&mut self) -> u32 {
        self.ty(op::TYPE_BOOL, &[])
    }

    /// Unsigned integer of `bits`.
    pub fn uint(&mut self, bits: u32) -> u32 {
        if bits == 64 {
            self.caps.insert(cap::INT64);
        }
        self.ty(op::TYPE_INT, &[bits, 0])
    }

    /// Signed 32-bit integer (image sampled types only; IR integers are emitted unsigned).
    pub fn sint32(&mut self) -> u32 {
        self.ty(op::TYPE_INT, &[32, 1])
    }

    /// Float of `bits`.
    pub fn float(&mut self, bits: u32) -> u32 {
        if bits == 64 {
            self.caps.insert(cap::FLOAT64);
        }
        if bits == 16 {
            self.caps.insert(cap::FLOAT16);
        }
        self.ty(op::TYPE_FLOAT, &[bits])
    }

    /// Vector.
    pub fn vec(&mut self, elem: u32, n: u32) -> u32 {
        self.ty(op::TYPE_VECTOR, &[elem, n])
    }

    /// Pointer.
    pub fn ptr(&mut self, class: u32, pointee: u32) -> u32 {
        self.ty(op::TYPE_POINTER, &[class, pointee])
    }

    /// Scalar constant of type `ty` (bit pattern; 64-bit types take two words).
    pub fn constant(&mut self, ty: u32, bits: u64, wide: bool) -> u32 {
        if let Some(&id) = self.consts.get(&(ty, bits)) {
            return id;
        }
        let id = self.id();
        if wide {
            inst(&mut self.globals, op::CONSTANT, &[ty, id, bits as u32, (bits >> 32) as u32]);
        } else {
            inst(&mut self.globals, op::CONSTANT, &[ty, id, bits as u32]);
        }
        self.consts.insert((ty, bits), id);
        id
    }

    /// Boolean constant.
    pub fn const_bool(&mut self, v: bool) -> u32 {
        let ty = self.bool();
        if let Some(&id) = self.consts.get(&(ty, u64::from(v))) {
            return id;
        }
        let id = self.id();
        inst(&mut self.globals, if v { op::CONSTANT_TRUE } else { op::CONSTANT_FALSE }, &[ty, id]);
        self.consts.insert((ty, u64::from(v)), id);
        id
    }

    /// `u32` constant.
    pub fn const_u32(&mut self, v: u32) -> u32 {
        let ty = self.uint(32);
        self.constant(ty, u64::from(v), false)
    }

    /// Module-scope `OpUndef`.
    pub fn undef(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.undefs.get(&ty) {
            return id;
        }
        let id = self.id();
        inst(&mut self.globals, op::UNDEF, &[ty, id]);
        self.undefs.insert(ty, id);
        id
    }

    /// `OpConstantNull`.
    pub fn null(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.nulls.get(&ty) {
            return id;
        }
        let id = self.id();
        inst(&mut self.globals, op::CONSTANT_NULL, &[ty, id]);
        self.nulls.insert(ty, id);
        id
    }

    /// Decoration.
    pub fn decorate(&mut self, target: u32, deco: u32, extra: &[u32]) {
        let mut ops = vec![target, deco];
        ops.extend_from_slice(extra);
        inst(&mut self.decos, op::DECORATE, &ops);
    }

    /// Member decoration.
    pub fn member_decorate(&mut self, target: u32, member: u32, deco: u32, extra: &[u32]) {
        let mut ops = vec![target, member, deco];
        ops.extend_from_slice(extra);
        inst(&mut self.decos, op::MEMBER_DECORATE, &ops);
    }

    /// Global variable of `class` (added to the interface).
    pub fn global(&mut self, pointee: u32, class: u32) -> u32 {
        let pt = self.ptr(class, pointee);
        let id = self.id();
        inst(&mut self.globals, op::VARIABLE, &[pt, id, class]);
        self.interface.push(id);
        id
    }

    /// `Private` `u32[len]` global initialised with `words` (added to the interface).
    pub fn private_table(&mut self, words: &[u32]) -> u32 {
        let u = self.uint(32);
        let elems: Vec<u32> = words.iter().map(|w| self.const_u32(*w)).collect();
        let len = self.const_u32(words.len() as u32);
        let arr = self.ty(op::TYPE_ARRAY, &[u, len]);
        let init = self.id();
        let mut ops = vec![arr, init];
        ops.extend(elems);
        inst(&mut self.globals, op::CONSTANT_COMPOSITE, &ops);
        let pt = self.ptr(class::PRIVATE, arr);
        let id = self.id();
        inst(&mut self.globals, op::VARIABLE, &[pt, id, class::PRIVATE, init]);
        self.interface.push(id);
        id
    }

    /// Final binary: header, capabilities, extensions, import, memory model, entry point, modes, decorations,
    /// globals, then `functions`.
    pub fn finish(mut self, model: u32, entry: u32, functions: &[u32]) -> Vec<u32> {
        let mut out = vec![0x0723_0203, 0x0001_0600, 0, 0, 0];
        for c in &self.caps {
            inst(&mut out, op::CAPABILITY, &[*c]);
        }
        for e in &self.exts {
            inst(&mut out, op::EXTENSION, &string(e));
        }
        let mut import = vec![self.glsl];
        import.extend(string("GLSL.std.450"));
        inst(&mut out, op::EXT_INST_IMPORT, &import);
        inst(&mut out, op::MEMORY_MODEL, &[5348, 3]);
        let mut ep = vec![model, entry];
        ep.extend(string("main"));
        self.interface.sort_unstable();
        ep.extend(&self.interface);
        inst(&mut out, op::ENTRY_POINT, &ep);
        for m in &self.modes {
            let mut ops = vec![entry];
            ops.extend(m);
            inst(&mut out, op::EXECUTION_MODE, &ops);
        }
        out.extend(&self.decos);
        out.extend(&self.globals);
        out.extend(functions);
        out[3] = self.bound;
        out
    }
}
