//! `guest3`'s one program: a compute shader that samples every texel of one mip through a point sampler and writes it
//! to a raw buffer. RDNA2 (gfx1030) instruction words written by hand from the public ISA microcode formats (SOP1,
//! SOPP, SMEM, VOP1, VOP2, VOPC, MUBUF, MIMG), spec 15 §2 precedent, framed into the public `DXBC` container with the
//! project part `IBS0` (spec 19 C4). Opcode numbers are those of the AMD ISA XML.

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

/// MUBUF word 0 with `offen`.
const fn mubuf(op: u32) -> u32 {
    0xE000_0000 | op << 18 | 1 << 12
}

/// MUBUF word 1: `soffset` is inline 0.
const fn mubuf_regs(srsrc: u32, vdata: u32, vaddr: u32) -> u32 {
    128 << 24 | (srsrc / 4) << 16 | vdata << 8 | vaddr
}

/// MIMG word 0: all four components, `dim` 1 (2D) or 2 (3D).
const fn mimg(op: u32, dim: u32) -> u32 {
    0xF000_0000 | op << 18 | 0xF << 8 | dim << 3
}

const fn mimg_regs(vaddr: u32, vdata: u32, srsrc: u32, ssamp: u32) -> u32 {
    vaddr | vdata << 8 | (srsrc / 4) << 16 | (ssamp / 4) << 21
}

const fn v(n: u32) -> u32 {
    256 + n
}

const fn ic(i: u32) -> u32 {
    128 + i
}

const S_AND_SAVEEXEC_B32: u32 = 0x3C;
const S_ENDPGM: u32 = 0x01;
const S_LOAD_DWORDX4: u32 = 0x02;
const S_LOAD_DWORDX8: u32 = 0x03;
const V_MOV_B32: u32 = 0x01;
const V_CVT_F32_U32: u32 = 0x06;
const V_CVT_U32_F32: u32 = 0x07;
const V_ADD_F32: u32 = 0x03;
const V_MUL_F32: u32 = 0x08;
const V_MUL_U32_U24: u32 = 0x0B;
const V_LSHLREV_B32: u32 = 0x1A;
const V_OR_B32: u32 = 0x1C;
const V_ADD_NC_U32: u32 = 0x25;
const V_CMP_GT_U32: u32 = 0xC4;
const BUFFER_STORE_DWORD: u32 = 0x1C;
const IMAGE_SAMPLE_L: u32 = 0x24;
const VCC_LO: u32 = 106;
const LIT: u32 = 255;
const HALF: u32 = 240;
/// `255.0`.
const F255: u32 = 0x437F_0000;

const CODE_WORDS: usize = 55;

/// Local size 8 x 8, Wave32. `s[0:1]` table {texture SRV at byte 0, raw UAV at byte 32}, `s[2:3]` sampler table,
/// `s4..s10` root constants {width, height, 1/width, 1/height, lod, first output word, w coordinate}, `s11`, `s12`
/// group ids, `v0`, `v1` local ids. Lanes inside the mip sample its texel centre (of the depth slice the w coordinate
/// names, for a 3D texture) and store `r | g << 8 | b << 16 | a << 24`.
const fn code(volume: bool) -> [u32; CODE_WORDS] {
    // 2D reads `{u, v, lod}`, 3D `{u, v, w, lod}`, from `v4` on.
    let (dim, third) = if volume { (2, 10) } else { (1, 8) };
    [
    smem(S_LOAD_DWORDX4, 28, 0),
    smem_off(32),
    smem(S_LOAD_DWORDX8, 16, 0),
    smem_off(0),
    smem(S_LOAD_DWORDX4, 24, 2),
    smem_off(0),
    vop1(V_MOV_B32, 2, 11),
    vop2(V_LSHLREV_B32, 2, ic(3), 2),
    vop2(V_ADD_NC_U32, 2, v(0), 2),
    vop1(V_MOV_B32, 3, 12),
    vop2(V_LSHLREV_B32, 3, ic(3), 3),
    vop2(V_ADD_NC_U32, 3, v(1), 3),
    vopc(V_CMP_GT_U32, 4, 2),
    sop1(S_AND_SAVEEXEC_B32, 14, VCC_LO),
    vopc(V_CMP_GT_U32, 5, 3),
    sop1(S_AND_SAVEEXEC_B32, 15, VCC_LO),
    vop1(V_CVT_F32_U32, 4, v(2)),
    vop2(V_ADD_F32, 4, HALF, 4),
    vop2(V_MUL_F32, 4, 6, 4),
    vop1(V_CVT_F32_U32, 5, v(3)),
    vop2(V_ADD_F32, 5, HALF, 5),
    vop2(V_MUL_F32, 5, 7, 5),
    vop1(V_MOV_B32, 6, third),
    vop1(V_MOV_B32, 7, 8),
    mimg(IMAGE_SAMPLE_L, dim),
    mimg_regs(4, 8, 16, 24),
    vop2(V_MUL_F32, 8, LIT, 8),
    F255,
    vop2(V_ADD_F32, 8, HALF, 8),
    vop1(V_CVT_U32_F32, 8, v(8)),
    vop2(V_MUL_F32, 9, LIT, 9),
    F255,
    vop2(V_ADD_F32, 9, HALF, 9),
    vop1(V_CVT_U32_F32, 9, v(9)),
    vop2(V_MUL_F32, 10, LIT, 10),
    F255,
    vop2(V_ADD_F32, 10, HALF, 10),
    vop1(V_CVT_U32_F32, 10, v(10)),
    vop2(V_MUL_F32, 11, LIT, 11),
    F255,
    vop2(V_ADD_F32, 11, HALF, 11),
    vop1(V_CVT_U32_F32, 11, v(11)),
    vop2(V_LSHLREV_B32, 9, ic(8), 9),
    vop2(V_LSHLREV_B32, 10, ic(16), 10),
    vop2(V_LSHLREV_B32, 11, ic(24), 11),
    vop2(V_OR_B32, 12, v(8), 9),
    vop2(V_OR_B32, 12, v(10), 12),
    vop2(V_OR_B32, 12, v(11), 12),
    vop2(V_MUL_U32_U24, 13, 4, 3),
    vop2(V_ADD_NC_U32, 13, v(2), 13),
    vop2(V_ADD_NC_U32, 13, 9, 13),
    vop2(V_LSHLREV_B32, 14, ic(2), 13),
    mubuf(BUFFER_STORE_DWORD),
    mubuf_regs(28, 12, 14),
    sopp(S_ENDPGM),
    ]
}

const NONE: u32 = 0xFF;
const CFG_WORDS: usize = 72;

/// Compute cfg block (`container.rs` layout).
const CFG: [u32; CFG_WORDS] = [
    8, 8, 1, 0xF0, 3, 0, // local size, float mode, flags, LDS
    11, // user SGPRs
    0, 0, 0, 0, 2, 0, 1, 0, // the two tables
    4, 0, 2, 0, 5, 0, 2, 1, 6, 0, 2, 2, 7, 0, 2, 3, 8, 0, 2, 4, 9, 0, 2, 5, 10, 0, 2, 6, // root constants
    11, 1, 0, 0, 12, 1, 1, 0, // group ids x, y
    0, 1, NONE, // local id VGPRs
    0, // entry VGPRs
    1, 0, 0, 0, 0, 0, // position slots, clip, cull
    0, 0, // links, defaults
    0, 0, 0, 0, 0, 0, 0, 0, // render targets
    0, // image types
];

const TOTAL: usize = 16 + CODE_WORDS + CFG_WORDS;

/// A one-part `DXBC` container: 32-byte header, offset table, `IBS0 {version, stage, wave, code_words, cfg_bytes}`.
const fn container(volume: bool) -> [u32; TOTAL] {
    let words = code(volume);
    let head: [u32; 16] = [
        u32::from_le_bytes(*b"DXBC"),
        0,
        0,
        0,
        0,
        1,
        4 * TOTAL as u32,
        1,
        36,
        u32::from_le_bytes(*b"IBS0"),
        4 * (5 + CODE_WORDS + CFG_WORDS) as u32,
        1,
        0,
        32,
        CODE_WORDS as u32,
        4 * CFG_WORDS as u32,
    ];
    let mut out = [0u32; TOTAL];
    let mut i = 0;
    while i < TOTAL {
        out[i] = if i < 16 {
            head[i]
        } else if i < 16 + CODE_WORDS {
            words[i - 16]
        } else {
            CFG[i - 16 - CODE_WORDS]
        };
        i += 1;
    }
    out
}

/// The sampling kernel over a 2D texture.
pub static SAMPLE_2D: [u32; TOTAL] = container(false);
/// The sampling kernel over a 3D texture.
pub static SAMPLE_3D: [u32; TOTAL] = container(true);

/// Root signature (version 1.0): parameter 0 a table {SRV at 0, UAV at 1}, parameter 1 a sampler table, parameter 2
/// seven root constants.
pub static ROOT: [u32; 48] = {
    let payload: [u32; 37] = [1, 3, 24, 0, 0, 0, 0, 0, 60, 0, 0, 108, 1, 0, 136, 2, 68, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 116, 3, 1, 0, 0, 0, 0, 0, 7];
    let mut out = [0u32; 48];
    let head = [u32::from_le_bytes(*b"DXBC"), 0, 0, 0, 0, 1, 4 * 48, 1, 36, u32::from_le_bytes(*b"RTS0"), 4 * 37];
    let mut i = 0;
    while i < 48 {
        out[i] = if i < 11 { head[i] } else { payload[i - 11] };
        i += 1;
    }
    out
};
