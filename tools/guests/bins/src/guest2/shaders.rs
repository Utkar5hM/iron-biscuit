//! `guest2`'s programs: RDNA2 (gfx1030) instruction words written by hand from the public ISA microcode formats
//! (SOP1, SOPP, SMEM, VOP1, VOP2, VOPC, VINTRP, EXP, DS, MUBUF), spec 15 §2 precedent, framed at build time into the
//! public `DXBC` container with the project part `IBS0` (spec 19 C4). Opcode numbers are those of the AMD ISA XML.
//! `slice7-load` decodes and lifts exactly these words.

const fn sop1(op: u32, d: u32, s0: u32) -> u32 {
    0xBE80_0000 | d << 16 | op << 8 | s0
}

const fn sopp(op: u32) -> u32 {
    0xBF80_0000 | op << 16
}

/// SMEM word 0; the base is the SGPR pair starting at `sbase`.
const fn smem(op: u32, sdata: u32, sbase: u32) -> u32 {
    0xF400_0000 | op << 18 | sdata << 6 | sbase >> 1
}

/// SMEM word 1: immediate byte offset, no SGPR offset (`null`).
const fn smem_off(offset: u32) -> u32 {
    125 << 25 | offset
}

const fn vop1(op: u32, d: u32, s0: u32) -> u32 {
    0x7E00_0000 | d << 17 | op << 9 | s0
}

const fn vop2(op: u32, d: u32, s0: u32, vs1: u32) -> u32 {
    op << 25 | d << 17 | vs1 << 9 | s0
}

const fn vopc(op: u32, s0: u32, vs1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vs1 << 9 | s0
}

const fn ds(op: u32) -> u32 {
    0xD800_0000 | op << 18
}

const fn ds_regs(vdst: u32, data0: u32, addr: u32) -> u32 {
    vdst << 24 | data0 << 8 | addr
}

/// MUBUF word 0 with `offen`.
const fn mubuf(op: u32) -> u32 {
    0xE000_0000 | op << 18 | 1 << 12
}

/// MUBUF word 1: `soffset` is inline 0.
const fn mubuf_regs(srsrc: u32, vdata: u32, vaddr: u32) -> u32 {
    128 << 24 | (srsrc / 4) << 16 | vdata << 8 | vaddr
}

const fn interp(op: u32, d: u32, chan: u32, src: u32) -> u32 {
    0xC800_0000 | d << 18 | op << 16 | chan << 8 | src
}

const fn exp(target: u32, done: u32) -> u32 {
    0xF800_0000 | done << 11 | target << 4 | 0xF
}

const fn exp_regs(a: u32, b: u32, c: u32, d: u32) -> u32 {
    d << 24 | c << 16 | b << 8 | a
}

const fn v(n: u32) -> u32 {
    256 + n
}

const fn ic(i: u32) -> u32 {
    128 + i
}

const S_MOV_B32: u32 = 0x03;
const S_AND_SAVEEXEC_B32: u32 = 0x3C;
const S_ENDPGM: u32 = 0x01;
const S_BARRIER: u32 = 0x0A;
const S_LOAD_DWORDX2: u32 = 0x01;
const S_LOAD_DWORDX4: u32 = 0x02;
const S_LOAD_DWORDX8: u32 = 0x03;
const V_MOV_B32: u32 = 0x01;
const V_CVT_F32_U32: u32 = 0x06;
const V_ADD_F32: u32 = 0x03;
const V_MUL_F32: u32 = 0x08;
const V_LSHLREV_B32: u32 = 0x1A;
const V_AND_B32: u32 = 0x1B;
const V_ADD_NC_U32: u32 = 0x25;
const V_CMP_GT_U32: u32 = 0xC4;
const DS_WRITE_B32: u32 = 0x0D;
const DS_READ_B32: u32 = 0x36;
const BUFFER_LOAD_DWORD: u32 = 0x0C;
const BUFFER_STORE_DWORD: u32 = 0x1C;
const EXEC_LO: u32 = 126;
const VCC_LO: u32 = 106;
const LIT: u32 = 255;
const HALF: u32 = 240;
const ONE: u32 = 242;
const POS0: u32 = 12;
const PARAM0: u32 = 32;
const MRT0: u32 = 0;
/// `1.0 / 255.0`.
const UNORM: u32 = 0x3B80_8081;

/// The tail kernel (64 x 1 x 1, Wave32): `s[0:1]` descriptor table (input V# at byte 0, output V# at byte 32),
/// `s[2:3]` constant buffer `{n, k}`, `s4` workgroup id x, `v0` local id. Lanes below `n` load, every lane writes
/// group memory, a convergent barrier, every lane reads its neighbor, lanes below `n` store `3 in[i] + t + k`.
const CS: [u32; 35] = [
    smem(S_LOAD_DWORDX4, 8, 0),
    smem_off(0),
    smem(S_LOAD_DWORDX4, 12, 0),
    smem_off(32),
    smem(S_LOAD_DWORDX2, 16, 2),
    smem_off(0),
    vop1(V_MOV_B32, 1, 4),
    vop2(V_LSHLREV_B32, 1, ic(6), 1),
    vop2(V_ADD_NC_U32, 1, v(0), 1),
    vop2(V_LSHLREV_B32, 2, ic(2), 1),
    vop1(V_MOV_B32, 3, ic(0)),
    vopc(V_CMP_GT_U32, 16, 1),
    sop1(S_AND_SAVEEXEC_B32, 20, VCC_LO),
    mubuf(BUFFER_LOAD_DWORD),
    mubuf_regs(8, 3, 2),
    sop1(S_MOV_B32, EXEC_LO, 20),
    vop2(V_LSHLREV_B32, 4, ic(2), 0),
    ds(DS_WRITE_B32),
    ds_regs(0, 3, 4),
    sopp(S_BARRIER),
    vop2(V_ADD_NC_U32, 5, ic(1), 0),
    vop2(V_AND_B32, 5, ic(63), 5),
    vop2(V_LSHLREV_B32, 5, ic(2), 5),
    ds(DS_READ_B32),
    ds_regs(6, 0, 5),
    vop2(V_LSHLREV_B32, 7, ic(1), 3),
    vop2(V_ADD_NC_U32, 7, v(3), 7),
    vop2(V_ADD_NC_U32, 7, v(6), 7),
    vop2(V_ADD_NC_U32, 7, 17, 7),
    vopc(V_CMP_GT_U32, 16, 1),
    sop1(S_AND_SAVEEXEC_B32, 20, VCC_LO),
    mubuf(BUFFER_STORE_DWORD),
    mubuf_regs(12, 7, 2),
    sop1(S_MOV_B32, EXEC_LO, 20),
    sopp(S_ENDPGM),
];

/// Vertex program: `s[0:1]` geometry constants, `s[2:3]` color words (written by the compute queue), `v0` vertex
/// index. Position `(ox + sx fx, oy + sy fy, z, 1)`, color `(c0 fx, c1 fy, c2, 1)` with `c = byte / 255`.
const VS: [u32; 34] = [
    smem(S_LOAD_DWORDX8, 8, 0),
    smem_off(0),
    smem(S_LOAD_DWORDX4, 16, 2),
    smem_off(0),
    vop2(V_AND_B32, 1, ic(1), 0),
    vop1(V_CVT_F32_U32, 3, v(1)),
    vop2(V_AND_B32, 2, ic(2), 0),
    vop1(V_CVT_F32_U32, 4, v(2)),
    vop2(V_MUL_F32, 4, HALF, 4),
    vop2(V_MUL_F32, 5, 10, 3),
    vop2(V_ADD_F32, 5, 8, 5),
    vop2(V_MUL_F32, 6, 11, 4),
    vop2(V_ADD_F32, 6, 9, 6),
    vop1(V_MOV_B32, 7, 12),
    vop1(V_MOV_B32, 8, ONE),
    vop1(V_MOV_B32, 9, 16),
    vop2(V_AND_B32, 9, LIT, 9),
    255,
    vop1(V_CVT_F32_U32, 9, v(9)),
    vop2(V_MUL_F32, 9, LIT, 9),
    UNORM,
    vop2(V_MUL_F32, 9, v(3), 9),
    vop1(V_MOV_B32, 10, 17),
    vop2(V_AND_B32, 10, LIT, 10),
    255,
    vop1(V_CVT_F32_U32, 10, v(10)),
    vop2(V_MUL_F32, 10, LIT, 10),
    UNORM,
    vop2(V_MUL_F32, 10, v(4), 10),
    vop1(V_MOV_B32, 11, 18),
    vop2(V_AND_B32, 11, LIT, 11),
    255,
    vop1(V_CVT_F32_U32, 11, v(11)),
    vop2(V_MUL_F32, 11, LIT, 11),
];

/// The rest of the vertex program (split so each table stays readable).
const VS_END: [u32; 6] = [UNORM, exp(POS0, 1), exp_regs(5, 6, 7, 8), exp(PARAM0, 0), exp_regs(9, 10, 11, 8), sopp(S_ENDPGM)];

/// Pixel program: `v0`, `v1` perspective-center barycentrics; `mrt0 = attr0`.
const PS: [u32; 11] = [
    interp(0, 4, 0, 0),
    interp(1, 4, 0, 1),
    interp(0, 5, 1, 0),
    interp(1, 5, 1, 1),
    interp(0, 6, 2, 0),
    interp(1, 6, 2, 1),
    interp(0, 7, 3, 0),
    interp(1, 7, 3, 1),
    exp(MRT0, 1),
    exp_regs(4, 5, 6, 7),
    sopp(S_ENDPGM),
];

/// `FLOAT_MODE` 0xF0 with `IEEE_MODE` and `DX10_CLAMP`.
const FLOAT: [u32; 2] = [0xF0, 3];
const NONE: u32 = 0xFF;

/// Compute cfg block (`container.rs` layout): local size, float mode, LDS bytes, user SGPRs (table parameter 0,
/// constant buffer parameter 1, workgroup id x), local id VGPR 0, no entry VGPRs or linkage.
const CS_CFG: [u32; 38] = [
    64, 1, 1, FLOAT[0], FLOAT[1], 256, //
    3, 0, 0, 0, 0, 2, 0, 1, 0, 4, 1, 0, 0, //
    0, NONE, NONE, //
    0, //
    1, 0, 0, 0, 0, 0, //
    0, 0, //
    0, 0, 0, 0, 0, 0, 0, //
];

/// Compute cfg tail: the last `mrt` entry, no image types, and the parameter block at root slot 1.
const CS_CFG_END: [u32; 5] = [0, 0, 1, 1, 16];

const VS_CFG: [u32; 36] = [
    1, 1, 1, FLOAT[0], FLOAT[1], 0, //
    2, 0, 0, 0, 0, 2, 0, 1, 0, //
    NONE, NONE, NONE, //
    1, 0, 0, 0, //
    1, 0, 0, 0, 0, 0, //
    1, 0, 0, 0, //
    0, //
    0, 0, 0, //
];

/// Vertex cfg tail: `mrt[3..8]`, no image types, and the geometry and color blocks.
const VS_CFG_END: [u32; 11] = [0, 0, 0, 0, 0, 0, 2, 0, 32, 1, 16];

const PS_CFG: [u32; 33] = [
    1, 1, 1, FLOAT[0], FLOAT[1], 0, //
    0, //
    NONE, NONE, NONE, //
    2, 0, 5, 1 << 8, 1, 5, 1 << 8 | 1, //
    1, 0, 0, 0, 0, 0, //
    1, 0, 0, 0, //
    0, //
    1, 0, 0, 0, 0, //
];

/// Pixel cfg tail: `mrt[5..8]` and no image types.
const PS_CFG_END: [u32; 4] = [0, 0, 0, 0];

const fn cat<const A: usize, const B: usize, const N: usize>(a: [u32; A], b: [u32; B]) -> [u32; N] {
    assert!(A + B == N);
    let mut out = [0u32; N];
    let mut i = 0;
    while i < N {
        out[i] = if i < A { a[i] } else { b[i - A] };
        i += 1;
    }
    out
}

/// A one-part `DXBC` container: 32-byte header, offset table, `IBS0 {version, stage, wave, code_words, cfg_bytes}`.
const fn container<const C: usize, const F: usize, const N: usize>(stage: u32, code: [u32; C], cfg: [u32; F]) -> [u32; N] {
    assert!(N == 16 + C + F);
    let head: [u32; 16] = [
        u32::from_le_bytes(*b"DXBC"),
        0,
        0,
        0,
        0,
        1,
        4 * N as u32,
        1,
        36,
        u32::from_le_bytes(*b"IBS0"),
        4 * (5 + C + F) as u32,
        1,
        stage,
        32,
        C as u32,
        4 * F as u32,
    ];
    let mut out = [0u32; N];
    let mut i = 0;
    while i < N {
        out[i] = if i < 16 {
            head[i]
        } else if i < 16 + C {
            code[i - 16]
        } else {
            cfg[i - 16 - C]
        };
        i += 1;
    }
    out
}

/// Compute stage blob.
pub static COMPUTE: [u32; 16 + 35 + 43] = container(0, CS, cat::<38, 5, 43>(CS_CFG, CS_CFG_END));
/// Vertex stage blob.
pub static VERTEX: [u32; 16 + 40 + 47] = container(1, cat::<34, 6, 40>(VS, VS_END), cat::<36, 11, 47>(VS_CFG, VS_CFG_END));
/// Pixel stage blob.
pub static PIXEL: [u32; 16 + 11 + 37] = container(2, PS, cat::<33, 4, 37>(PS_CFG, PS_CFG_END));
