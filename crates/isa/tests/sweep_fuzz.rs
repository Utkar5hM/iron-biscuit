//! Table-wide sweeps and deterministic fuzzing of the gfx1030 decoder.
//!
//! * every opcode of every table decodes from a minimal encoding (so the XML-derived operand signatures are consistent
//!   with the field layouts and the per-format decoders);
//! * 700k pseudo-random words/streams never panic, and every `Ok` instruction has a valid length, in-bounds branch
//!   targets, valid register ranges, re-decodes identically from its own dwords, and prints.

use biscuit_isa::bits::base_dwords;
use biscuit_isa::*;

const W32: Gfx1030 = Gfx1030 { wave: MaskWidth::Wave32 };
const W64: Gfx1030 = Gfx1030 { wave: MaskWidth::Wave64 };

fn raws<T>(limit: u16, from_raw: impl Fn(u16) -> Option<T>) -> Vec<(u16, T)> {
    (0..limit).filter_map(|r| from_raw(r).map(|t| (r, t))).collect()
}

/// Decodes `w` followed by zero padding (so literals and branch targets are in range).
fn dec(d: &Gfx1030, w: &[u32]) -> Result<Inst, DecodeError> {
    let mut v = w.to_vec();
    v.extend([0, 0, 0, 0]);
    d.decode_one(&v, 0)
}

/// Decodes the first word of each candidate for both wave widths; the op must decode under at least one candidate, and
/// the printed text must start with its mnemonic.
fn sweep<T: Copy>(name: &str, ops: &[(u16, T)], mnemonic: impl Fn(T) -> &'static str, cands: impl Fn(u16, T) -> Vec<Vec<u32>>) {
    let mut bad = Vec::new();
    for &(raw, op) in ops {
        let mut ok = false;
        for c in cands(raw, op) {
            for d in [&W32, &W64] {
                if let Ok(i) = dec(d, &c) {
                    ok = true;
                    let t = i.display(d.wave).to_string();
                    assert!(t.starts_with(mnemonic(op)), "{name} {raw:#x}: {t}");
                    assert!(i.dwords >= base_dwords(i.encoding), "{t}");
                }
            }
        }
        if !ok {
            bad.push(mnemonic(op));
        }
    }
    assert!(bad.is_empty(), "{name}: no minimal encoding decodes for {bad:?}");
}

#[test]
fn table_invariants() {
    fn check<T: Copy + PartialEq + std::fmt::Debug>(name: &str, ops: &[(u16, T)], raw: impl Fn(T) -> u16, mn: impl Fn(T) -> &'static str, prefix: &[&str], count: usize) {
        assert_eq!(ops.len(), count, "{name} entry count (AMD XML)");
        let mut seen = std::collections::HashSet::new();
        for &(r, op) in ops {
            assert_eq!(raw(op), r);
            assert!(seen.insert(mn(op)), "{name}: duplicate mnemonic {}", mn(op));
            assert!(mn(op) == mn(op).to_lowercase() && prefix.iter().any(|p| mn(op).starts_with(p)), "{}", mn(op));
        }
    }
    check("sop1", &raws(0x200, Sop1Op::from_raw), Sop1Op::raw, Sop1Op::mnemonic, &["s_"], 65);
    check("sop2", &raws(0x200, Sop2Op::from_raw), Sop2Op::raw, Sop2Op::mnemonic, &["s_"], 51);
    check("sopc", &raws(0x200, SopcOp::from_raw), SopcOp::raw, SopcOp::mnemonic, &["s_"], 18);
    check("sopk", &raws(0x200, SopkOp::from_raw), SopkOp::raw, SopkOp::mnemonic, &["s_"], 27);
    check("sopp", &raws(0x200, SoppOp::from_raw), SoppOp::raw, SoppOp::mnemonic, &["s_"], 36);
    check("vop1", &raws(0x200, Vop1Op::from_raw), Vop1Op::raw, Vop1Op::mnemonic, &["v_"], 81);
    check("vop2", &raws(0x200, Vop2Op::from_raw), Vop2Op::raw, Vop2Op::mnemonic, &["v_"], 47);
    check("vopc", &raws(0x200, VopcOp::from_raw), VopcOp::raw, VopcOp::mnemonic, &["v_cmp"], 190);
    check("vop3", &raws(0x400, Vop3Op::from_raw), Vop3Op::raw, Vop3Op::mnemonic, &["v_"], 111);
    check("smem", &raws(0x200, SmemOp::from_raw), SmemOp::raw, SmemOp::mnemonic, &["s_"], 14);
    check("flat", &raws(0x400, FlatOp::from_raw), FlatOp::raw, FlatOp::mnemonic, &["flat_", "global_", "scratch_"], 133);
    check("buf", &raws(0x200, BufOp::from_raw), BufOp::raw, BufOp::mnemonic, &["buffer_", "tbuffer_"], 91);
    check("img", &raws(0x200, ImgOp::from_raw), ImgOp::raw, ImgOp::mnemonic, &["image_"], 130);
    check("vop3p", &raws(0x80, Vop3pOp::from_raw), Vop3pOp::raw, Vop3pOp::mnemonic, &["v_pk_", "v_dot", "v_fma_mix"], 29);
    check("vintrp", &raws(4, VintrpOp::from_raw), VintrpOp::raw, VintrpOp::mnemonic, &["v_interp_"], 3);
    check("ds", &raws(0x200, DsOp::from_raw), DsOp::raw, DsOp::mnemonic, &["ds_"], 123);
    // The seed SOPP rows keep their numbers; promoted VOP3 ranges never overlap VOP3-only ops.
    assert_eq!(SoppOp::SEndpgm.raw(), 1);
    assert_eq!(SoppOp::SWaitcnt.raw(), 12);
    assert!(raws(0x400, Vop3Op::from_raw).iter().all(|&(r, _)| !(r < 0x140 || (0x180..0x200).contains(&r))));
    // MUBUF and MTBUF opcode spaces are tagged apart.
    assert!(raws(0x100, BufOp::from_raw).iter().all(|(_, o)| !o.is_typed()));
    assert!(raws(0x200, BufOp::from_raw).iter().filter(|(r, _)| *r >= 0x100).all(|(_, o)| o.is_typed()));
    // FLAT / GLOBAL / SCRATCH share numbers but not table entries.
    assert_ne!(FlatOp::FlatLoadDword.raw(), FlatOp::GlobalLoadDword.raw());
}

#[test]
fn every_scalar_op_decodes() {
    let c = |w: u32| vec![vec![w]];
    sweep("sop1", &raws(0x200, Sop1Op::from_raw), Sop1Op::mnemonic, |r, _| c(0xBE80_0000 | u32::from(r) << 8));
    sweep("sop2", &raws(0x200, Sop2Op::from_raw), Sop2Op::mnemonic, |r, _| c(0x8000_0000 | u32::from(r) << 23));
    sweep("sopc", &raws(0x200, SopcOp::from_raw), SopcOp::mnemonic, |r, _| c(0xBF00_0000 | u32::from(r) << 16));
    sweep("sopk", &raws(0x200, SopkOp::from_raw), SopkOp::mnemonic, |r, _| c(0xB000_0000 | u32::from(r) << 23));
    sweep("sopp", &raws(0x200, SoppOp::from_raw), SoppOp::mnemonic, |r, _| c(0xBF80_0000 | u32::from(r) << 16));
    sweep("smem", &raws(0x200, SmemOp::from_raw), SmemOp::mnemonic, |r, _| {
        vec![vec![0xF400_0000 | u32::from(r) << 18, 125 << 25]]
    });
}

#[test]
fn every_vector_op_decodes() {
    let v = 256u32;
    // Source-slot candidates: each slot is an SGPR or a VGPR (some ops require one or the other).
    let combos = |w0: u32| -> Vec<Vec<u32>> {
        (0..8u32)
            .map(|m| {
                let s = |i: u32| if m >> i & 1 != 0 { v } else { 0 };
                vec![w0, s(0) | s(1) << 9 | s(2) << 18]
            })
            .collect()
    };
    let e32 = |w0: u32| -> Vec<Vec<u32>> { vec![vec![w0 | v], vec![w0]] };
    sweep("vop1", &raws(0x200, Vop1Op::from_raw), Vop1Op::mnemonic, |r, _| e32(0x7E00_0000 | u32::from(r) << 9));
    sweep("vop2", &raws(0x200, Vop2Op::from_raw), Vop2Op::mnemonic, |r, _| e32(u32::from(r) << 25));
    sweep("vopc", &raws(0x200, VopcOp::from_raw), VopcOp::mnemonic, |r, _| e32(0x7C00_0000 | u32::from(r) << 17));
    sweep("vop3-only", &raws(0x400, Vop3Op::from_raw), Vop3Op::mnemonic, |r, _| combos(0x35 << 26 | u32::from(r) << 16));
    // VOP3 promotions: every VOPC op has one; VOP1 + VOP2 together have 119 (426 VOP3 records - 190 - 111 - 6 VINTRP).
    let mut promoted = (0, 0, 0);
    for raw in 0u32..0x400 {
        let ok = combos(0x35 << 26 | raw << 16).iter().any(|c| dec(&W32, c).is_ok() || dec(&W64, c).is_ok());
        match raw {
            0x000..=0x0FF => promoted.0 += usize::from(ok),
            0x100..=0x13F | 0x180..=0x1FF => promoted.1 += usize::from(ok),
            _ => promoted.2 += usize::from(ok),
        }
    }
    assert_eq!(promoted, (190, 119, 111));
}

#[test]
fn every_memory_op_decodes() {
    sweep("ds", &raws(0x200, DsOp::from_raw), DsOp::mnemonic, |r, _| vec![vec![0xD800_0000 | u32::from(r) << 18, 0]]);
    sweep("flat", &raws(0x400, FlatOp::from_raw), FlatOp::mnemonic, |r, _| {
        let (seg, opc) = (u32::from(r >> 8), u32::from(r & 0xFF));
        vec![vec![0xDC00_0000 | seg << 14 | opc << 18, 125 << 16], vec![0xDC00_0000 | seg << 14 | opc << 18, 0]]
    });
    sweep("buf", &raws(0x200, BufOp::from_raw), BufOp::mnemonic, |r, _| {
        let w0 = if r >= 0x100 {
            0xE800_0000 | u32::from(r & 7) << 16
        } else {
            0xE000_0000 | u32::from(r & 0x7F) << 18 | u32::from(r >> 7) << 25
        };
        let hi = if r >= 0x100 { u32::from(r >> 3) & 1 } else { 0 };
        let w1 = hi << 21 | 128 << 24;
        vec![vec![w0 | 1 << 12, w1], vec![w0, w1], vec![w0, w1 & !(128 << 24)]]
    });
    sweep("img", &raws(0x200, ImgOp::from_raw), ImgOp::mnemonic, |r, _| {
        let w0 = 0xF000_0000 | u32::from(r >> 7) | 1 << 3 | u32::from(r & 0x7F) << 18;
        let bvh = 0xF000_0000 | u32::from(r >> 7) | u32::from(r & 0x7F) << 18 | 0xF << 8 | 1 << 12 | 1 << 15;
        (1..=3).map(|dmask| vec![w0 | dmask << 8, 0]).chain([vec![bvh, 0]]).collect()
    });
}

/// xorshift64*: deterministic, dependency-free.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// Dense or sparse random bits (sparse words keep most fields zero, which the strict decoder prefers).
    fn word(&mut self) -> u32 {
        let (a, b, c) = (self.next(), self.next(), self.next());
        match self.next() & 3 {
            0 => a,
            1 => a & b,
            _ => a & b & c,
        }
    }
}

/// `(prefix bits, prefix mask)` of every encoding, plus DPP/SDWA triggers.
const TEMPLATES: [(u32, u32); 21] = [
    (0xBE80_0000, 0xFF80_0000), // SOP1
    (0xBF00_0000, 0xFF80_0000), // SOPC
    (0xBF80_0000, 0xFF80_0000), // SOPP
    (0xB000_0000, 0xF800_0000), // SOPK
    (0x8000_0000, 0xC000_0000), // SOP2
    (0x7E00_0000, 0xFE00_0000), // VOP1
    (0x7C00_0000, 0xFE00_0000), // VOPC
    (0x0000_0000, 0x8000_0000), // VOP2
    (0xD400_0000, 0xFC00_0000), // VOP3
    (0xF400_0000, 0xFC00_0000), // SMEM
    (0xD800_0000, 0xFC00_0000), // DS
    (0xDC00_0000, 0xFC00_0000), // FLAT
    (0xE000_0000, 0xFC00_0000), // MUBUF
    (0xE800_0000, 0xFC00_0000), // MTBUF
    (0xF000_0000, 0xFC00_0000), // MIMG
    (0xCC00_0000, 0xFC00_0000), // VOP3P
    (0xC800_0000, 0xFC00_0000), // VINTRP
    (0xF800_0000, 0xFC00_0000), // EXP
    (0x7E00_00E9, 0xFE00_01FE), // DPP8 (VOP1, fi 0 or 1)
    (0x0000_00E9, 0x8000_01FE), // DPP8 (VOP2, fi 0 or 1)
    (0x0000_0000, 0x0000_0000), // anything
];

fn check(code: &[u32], inst: &Inst, d: &Gfx1030) {
    let end = inst.offset + 4 * u32::from(inst.dwords);
    assert!(inst.dwords >= base_dwords(inst.encoding) && end as usize <= 4 * code.len(), "{inst:?}");
    match inst.flow {
        ControlFlow::Jump { target } | ControlFlow::CondJump { target, .. } => {
            assert!(target % 4 == 0 && (target as usize) < 4 * code.len(), "{inst:?}");
        }
        _ => {}
    }
    for r in inst.dst.iter().copied().chain(inst.src.iter().filter_map(|s| match s {
        SrcOperand::Reg(r) => Some(*r),
        _ => None,
    })) {
        assert!(r.dwords >= 1, "{inst:?}");
        match r.reg {
            Reg::Sgpr(n) => assert!(u16::from(n) + u16::from(r.dwords) <= 106, "{inst:?}"),
            Reg::Vgpr(n) => assert!(u16::from(n) + u16::from(r.dwords) <= 256, "{inst:?}"),
            Reg::Special(_) => {}
        }
    }
    let text = inst.display(d.wave).to_string();
    assert!(text.starts_with(inst.op.mnemonic()) && !text.contains("  "), "{text}");
    // Re-decoding only the instruction's own dwords gives the same instruction (no over-read), branches aside.
    if matches!(inst.flow, ControlFlow::Next | ControlFlow::End | ControlFlow::Indirect) {
        let i = (inst.offset / 4) as usize;
        let own = &code[i..i + usize::from(inst.dwords)];
        let again = d.decode_one(own, 0);
        assert_eq!(again, Ok(Inst { offset: 0, ..inst.clone() }), "{text}");
    }
}

#[test]
fn fuzz_never_panics_and_ok_is_well_formed() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut per_enc = std::collections::HashMap::<Encoding, usize>::new();
    let mut errors = std::collections::HashMap::<&'static str, usize>::new();
    let mut total = 0usize;
    // 1. Pure random words (single/double/triple dword programs).
    for _ in 0..300_000 {
        let len = 1 + (rng.next() % 3) as usize;
        let code: Vec<u32> = (0..len).map(|_| rng.next()).collect();
        for d in [&W32, &W64] {
            let _ = d.decode_one(&code, 0);
            let _ = d.decode_one(&code, 4 * (rng.next() % 4));
        }
    }
    // 2. Format-directed streams: valid prefixes with sparse/dense fields, 1..=8 dwords, decoded as a whole stream.
    for _ in 0..200_000 {
        let len = 1 + (rng.next() % 8) as usize;
        let mut code = Vec::with_capacity(len);
        for _ in 0..len {
            let (p, m) = TEMPLATES[(rng.next() as usize) % TEMPLATES.len()];
            code.push(p | (rng.word() & !m));
        }
        for d in [&W32, &W64] {
            for item in InstStream::new(d, &code) {
                match item {
                    Ok(inst) => {
                        total += 1;
                        *per_enc.entry(inst.encoding).or_default() += 1;
                        check(&code, &inst, d);
                    }
                    Err(e) => {
                        let k = match e {
                            DecodeError::Misaligned { .. } => "misaligned",
                            DecodeError::Truncated { .. } => "truncated",
                            DecodeError::UnknownEncoding { .. } => "unknown",
                            DecodeError::UnsupportedEncoding { .. } => "unsupported-encoding",
                            DecodeError::UnsupportedOpcode { .. } => "unsupported-opcode",
                            DecodeError::UnsupportedOperand { .. } => "unsupported-operand",
                            DecodeError::ReservedField { .. } => "reserved",
                            DecodeError::BranchOutOfRange { .. } => "branch",
                        };
                        *errors.entry(k).or_default() += 1;
                        assert!(!e.to_string().is_empty());
                    }
                }
            }
        }
    }
    // 3. Opcode-directed: every table op with random (sparse) operand fields.
    for _ in 0..200_000 {
        let (p, m) = TEMPLATES[(rng.next() as usize) % (TEMPLATES.len() - 1)];
        let mut w0 = p | (rng.word() & !m);
        // Snap a random format's opcode field to a real op about half the time.
        if rng.next() & 1 == 0 {
            w0 = match p {
                0xBE80_0000 => w0 & !(0xFF << 8) | (rng.next() % 0x70) << 8,
                0x8000_0000 => w0 & !(0x7F << 23) | (rng.next() % 0x40) << 23,
                0x7E00_0000 => w0 & !(0xFF << 9) | (rng.next() % 0x60) << 9,
                _ => w0,
            };
        }
        let code = [w0, rng.word(), rng.word(), rng.word(), rng.word()];
        for d in [&W32, &W64] {
            for inst in InstStream::new(d, &code).flatten() {
                total += 1;
                *per_enc.entry(inst.encoding).or_default() += 1;
                check(&code, &inst, d);
            }
        }
    }
    eprintln!("fuzz: {total} well-formed instructions; per encoding {per_enc:?}; errors {errors:?}");
    assert!(total > 100_000, "only {total} well-formed instructions reached");
    for e in [
        Encoding::Sop1,
        Encoding::Sop2,
        Encoding::Sopc,
        Encoding::Sopk,
        Encoding::Sopp,
        Encoding::Vop1,
        Encoding::Vop2,
        Encoding::Vopc,
        Encoding::Vop3,
        Encoding::Smem,
        Encoding::Ds,
        Encoding::Flat,
        Encoding::Mubuf,
        Encoding::Mtbuf,
        Encoding::Mimg,
        Encoding::Vop3p,
        Encoding::Vintrp,
        Encoding::Exp,
        Encoding::Dpp8,
    ] {
        assert!(per_enc.get(&e).copied().unwrap_or(0) >= 200, "{e:?}: {per_enc:?}");
    }
    for k in ["truncated", "unknown", "unsupported-encoding", "unsupported-opcode", "unsupported-operand", "reserved", "branch"] {
        assert!(errors.get(k).copied().unwrap_or(0) > 0, "no {k} error reached: {errors:?}");
    }
}
