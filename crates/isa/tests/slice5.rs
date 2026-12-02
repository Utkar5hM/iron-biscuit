//! Slice 5 decode contract (spec 15 §2): operand lists, modifiers, implicit effects and fail-closed errors of VINTRP,
//! EXP, VOP3P, DPP8, MIMG `a16` and the BVH ops, plus targeted no-panic fuzzing. Text parity with LLVM is
//! `slice5_oracle.rs`; words here come from that fixture or from the field layouts in `bits.rs`.

use biscuit_isa::*;
use std::hash::Hash;

const W32: Gfx1030 = Gfx1030 { wave: MaskWidth::Wave32 };
const W64: Gfx1030 = Gfx1030 { wave: MaskWidth::Wave64 };

fn dec(words: &[u32]) -> Result<Inst, DecodeError> {
    W32.decode_one(words, 0)
}
/// Decodes words that must decode.
fn ok(words: &[u32]) -> Inst {
    let r = dec(words);
    assert!(r.is_ok(), "{words:08X?}: {r:?}");
    r.unwrap_or_else(|_| unreachable!())
}
fn v(n: u8, dwords: u8) -> RegRange {
    RegRange { reg: Reg::Vgpr(n), dwords }
}
fn sv(n: u8) -> SrcOperand {
    SrcOperand::Reg(v(n, 1))
}
fn reserved(e: Encoding) -> Result<Inst, DecodeError> {
    Err(DecodeError::ReservedField { offset: 0, encoding: e })
}

#[test]
fn schema_version_and_public_traits() {
    fn traits<T: std::fmt::Debug + Clone + Copy + PartialEq + Eq + Hash>() {}
    traits::<VintrpOp>();
    traits::<VintrpParam>();
    traits::<VintrpModifiers>();
    traits::<ExpTarget>();
    traits::<ExpModifiers>();
    traits::<Vop3pOp>();
    traits::<Vop3pModifiers>();
    traits::<Dpp8Modifiers>();
    traits::<Opcode>();
    traits::<Modifiers>();
    assert_eq!(SCHEMA_VERSION, 1);
    assert_eq!(Opcode::Exp.mnemonic(), "exp");
    for raw in 0..64u8 {
        if let Some(t) = ExpTarget::from_raw(raw) {
            assert_eq!(t.raw(), raw);
        }
    }
    let listed = (0..64u8).filter(|&r| ExpTarget::from_raw(r).is_some()).count();
    assert_eq!(listed, 8 + 1 + 1 + 4 + 1 + 32);
}

#[test]
fn vintrp() {
    let p1 = ok(&[0xC804_0002]);
    assert_eq!((p1.encoding, p1.op, p1.dwords), (Encoding::Vintrp, Opcode::Vintrp(VintrpOp::VInterpP1F32), 1));
    assert_eq!((p1.dst.as_slice(), p1.src.as_slice()), ([v(1, 1)].as_slice(), [sv(2)].as_slice()));
    assert_eq!(p1.mods, Modifiers::Vintrp(VintrpModifiers { attr: 0, chan: 0, param: None }));
    assert_eq!(p1.implicit, Implicit::READ_M0);
    let p2 = ok(&[0xC805_0003]);
    assert_eq!(p2.implicit, Implicit::READ_M0.with(Implicit::READS_DST));
    let mov = ok(&[0xC806_0F00]);
    assert!(mov.src.is_empty());
    assert_eq!(mov.mods, Modifiers::Vintrp(VintrpModifiers { attr: 3, chan: 3, param: Some(VintrpParam::P10) }));
    assert_eq!(mov.to_string(), "v_interp_mov_f32_e32 v1, p10, attr3.w");
    // OP 3, attr > 31, mov VSRC > 2.
    assert_eq!(dec(&[0xC807_0F00]), Err(DecodeError::UnsupportedOpcode { offset: 0, encoding: Encoding::Vintrp, opcode: 3 }));
    assert_eq!(dec(&[0xC804_8002]), reserved(Encoding::Vintrp));
    assert_eq!(dec(&[0xC806_0F03]), reserved(Encoding::Vintrp));
    // The VOP3 forms (f32 promotions and the 16-bit interps) stay refused.
    for op in [0x200u32, 0x342] {
        assert_eq!(
            dec(&[0x35 << 26 | op << 16, 0]),
            Err(DecodeError::UnsupportedEncoding { offset: 0, encoding: Encoding::Vintrp })
        );
    }
}

#[test]
fn exp() {
    let e = ok(&[0xF800_1C0F, 0x0000_0100]);
    assert_eq!((e.op, e.dwords, e.implicit), (Opcode::Exp, 2, Implicit::READ_EXEC));
    assert!(e.dst.is_empty());
    assert_eq!(e.src.as_slice(), [sv(0), sv(1), sv(0), sv(0)].as_slice());
    assert_eq!(
        e.mods,
        Modifiers::Exp(ExpModifiers { target: ExpTarget::Mrt(0), en: 0xF, compr: true, done: true, vm: true })
    );
    assert_eq!(e.to_string(), "exp mrt0, v0, v0, v1, v1 done compr vm");
    // `src` keeps every field in order even when disabled.
    let p = ok(&[0xF800_08C3, 0x0102_0304]);
    assert_eq!(p.src.as_slice(), [sv(4), sv(3), sv(2), sv(1)].as_slice());
    assert_eq!(p.to_string(), "exp pos0, v4, v3, off, off done");
    let m = |tgt: u32| dec(&[0xF800_0000 | tgt << 4 | 0xF, 0]).map(|i| i.mods);
    assert!(matches!(m(15), Ok(Modifiers::Exp(ExpModifiers { target: ExpTarget::Pos(3), .. }))));
    assert!(matches!(m(63), Ok(Modifiers::Exp(ExpModifiers { target: ExpTarget::Param(31), .. }))));
    assert!(matches!(m(20), Ok(Modifiers::Exp(ExpModifiers { target: ExpTarget::Prim, .. }))));
    for bad in [10, 11, 16, 21, 31] {
        assert_eq!(m(bad), reserved(Encoding::Exp).map(|i| i.mods), "target {bad}");
    }
    assert_eq!(dec(&[0xF800_200F, 0]), reserved(Encoding::Exp));
    assert_eq!(dec(&[0xF800_000F]), Err(DecodeError::Truncated { offset: 0, need: 2 }));
}

#[test]
fn vop3p() {
    let i = ok(&[0xCC0F_CA01, 0x3202_0702]);
    assert_eq!((i.op, i.dwords, i.implicit), (Opcode::Vop3p(Vop3pOp::VPkAddF16), 2, Implicit::NONE));
    assert_eq!((i.dst.as_slice(), i.src.as_slice()), ([v(1, 1)].as_slice(), [sv(2), sv(3)].as_slice()));
    assert_eq!(
        i.mods,
        Modifiers::Vop3p(Vop3pModifiers { op_sel: 1, op_sel_hi: 2, neg_lo: 1, neg_hi: 2, clamp: true })
    );
    // An absent src2 keeps no modifier bits; its field may be 0 or 128 (LLVM's encoding), nothing else.
    let plain = ok(&[0xCC0F_4001, 0x1802_0702]);
    assert_eq!(plain.mods, Modifiers::Vop3p(Vop3pModifiers { op_sel_hi: 3, ..Default::default() }));
    assert_eq!(dec(&[0xCC0F_4001, 0x1A02_0702]).map(|i| i.mods), Ok(plain.mods));
    assert_eq!(dec(&[0xCC0F_4001, 0x1C12_0702]), reserved(Encoding::Vop3p));
    assert_eq!(dec(&[0xCC0F_6001, 0x1802_0702]), reserved(Encoding::Vop3p));
    assert_eq!(dec(&[0xCC0F_4401, 0x9802_0702]), reserved(Encoding::Vop3p));
    // Shared literal: one trailing dword, both slots read it.
    let lit = ok(&[0xCC0F_4001, 0x1801_FEFF, 0x1234_5678]);
    assert_eq!(lit.dwords, 3);
    assert_eq!(lit.src.as_slice(), [SrcOperand::Literal32(0x1234_5678); 2].as_slice());
    assert_eq!(dec(&[0xCC0F_4001, 0x1801_FEFF]), Err(DecodeError::Truncated { offset: 0, need: 3 }));
    // v_fma_mixlo/hi keep the other half of vdst; mix refuses literals; byte dot products refuse op_sel.
    assert_eq!(dec(&[0xCC21_0001, 0x0412_0702]).map(|i| i.implicit), Ok(Implicit::READS_DST));
    assert_eq!(dec(&[0xCC20_0001, 0x03FE_06FF, 0]), Err(DecodeError::UnsupportedOperand { offset: 0, code: 255 }));
    assert_eq!(dec(&[0xCC16_4801, 0x1C12_0702]), reserved(Encoding::Vop3p));
    // Unassigned opcodes and bits 25:23.
    assert_eq!(dec(&[0xCC1A_4001, 0x1C12_0702]), Err(DecodeError::UnsupportedOpcode { offset: 0, encoding: Encoding::Vop3p, opcode: 0x1A }));
    assert_eq!(dec(&[0xCC8F_4001, 0x1802_0702]), reserved(Encoding::Vop3p));
    // Table facts from the XML.
    let ops: Vec<Vop3pOp> = (0..0x80).filter_map(Vop3pOp::from_raw).collect();
    assert_eq!(ops.len(), 29);
    assert_eq!(ops.iter().filter(|o| o.sources() == 3).count(), 13);
    assert_eq!(ops.iter().filter(|o| o.is_mix()).map(|o| o.op_sel_hi_default()).collect::<Vec<_>>(), [0, 0, 0]);
    assert_eq!(Vop3pOp::VPkFmaF16.op_sel_hi_default(), 7);
    assert_eq!(Vop3pOp::VPkAddF16.op_sel_hi_default(), 3);
}

#[test]
fn dpp8() {
    let i = ok(&[0x7E0A_02EA, 0xFED6_C901]);
    assert_eq!((i.encoding, i.op, i.dwords), (Encoding::Dpp8, Opcode::Vop1(Vop1Op::VMovB32), 2));
    assert_eq!(i.src.as_slice(), [sv(1)].as_slice());
    assert_eq!(i.mods, Modifiers::Dpp8(Dpp8Modifiers { lane_sel: [1, 1, 3, 3, 5, 5, 7, 7], fetch_inactive: true }));
    // Carry ops name VCC by wave width.
    let c = [0x020A_06E9, 0xFAC6_8801];
    assert_eq!(W64.decode_one(&c, 0).map(|i| i.display(MaskWidth::Wave64).to_string()).as_deref(),
        Ok("v_cndmask_b32_dpp v5, v1, v3, vcc dpp8:[0,1,2,3,4,5,6,7]"));
    // Exactly the XML DPP8 ops decode (59 VOP1, 42 VOP2; LLVM agrees op by op in the oracle sweep); no VOPC DPP8.
    let n1 = (0..0x80u32).filter(|op| dec(&[0x7E0A_00E9 | op << 9, 0xFAC6_8801]).is_ok()).count();
    let n2 = (0..0x3Eu32).filter(|op| dec(&[op << 25 | 0x000A_06E9, 0xFAC6_8801]).is_ok()).count();
    assert_eq!((n1, n2), (59, 42));
    let unsupported = Err(DecodeError::UnsupportedEncoding { offset: 0, encoding: Encoding::Dpp8 });
    assert_eq!(dec(&[0x7C02_00E9, 0xFAC6_8801]), unsupported);
    assert_eq!(dec(&[0x580A_06E9, 0xFAC6_8801]), unsupported); // v_fmamk_f32 has no DPP form
}

#[test]
fn mimg_a16_and_bvh() {
    let img = |op: ImgOp, dim: u32, nsa: u32| 0xF000_0000 | u32::from(op.raw() >> 7) | u32::from(op.raw() & 0x7F) << 18 | dim << 3 | 0xF << 8 | nsa << 1;
    let a16 = 1 << 30;
    let addr = |words: &[u32]| dec(words).map(|i| (i.src.first().copied(), i.dwords));
    // 3D sample: 3 coordinates pack into 2 dwords; sample_l 2D array: x, y, layer, lod -> 2.
    assert_eq!(addr(&[img(ImgOp::ImageSample, 2, 0), 0x0022_1400 | a16]), Ok((Some(SrcOperand::Reg(v(0, 2))), 2)));
    assert_eq!(addr(&[img(ImgOp::ImageSampleL, 5, 0), 0x0022_1400 | a16]), Ok((Some(SrcOperand::Reg(v(0, 2))), 2)));
    // Derivatives and offset/compare keep their dwords: sample_c_d_o 2D = 2 + 4 + 1.
    assert_eq!(addr(&[img(ImgOp::ImageSampleCDO, 1, 0), 0x0022_1400 | a16]), Ok((Some(SrcOperand::Reg(v(0, 7))), 2)));
    // NSA lists one VGPR per packed dword; a wrong NSA dword count is reserved.
    let nsa = ok(&[img(ImgOp::ImageSampleB, 1, 1), 0x0022_0014 | a16, 21]);
    assert_eq!(nsa.src.len(), 2 + 2);
    assert!(matches!(nsa.mods, Modifiers::Image(ImageModifiers { a16: true, nsa_dwords: 1, .. })));
    assert_eq!(dec(&[img(ImgOp::ImageSample, 1, 1), 0x0022_1400 | a16, 1]), reserved(Encoding::Mimg));
    // BVH: 4-dword result, 128-bit resource, no sampler; 11 / 12 address dwords, 8 / 9 with a16.
    for (w0, w1, n, a) in [
        (0xF198_9F01u32, 0x0001_0409u32, 11u8, false),
        (0xF19C_9F01, 0x0001_0409, 12, false),
        (0xF198_9F01, 0x4001_0409, 8, true),
        (0xF19C_9F01, 0x4001_0409, 9, true),
    ] {
        let i = ok(&[w0, w1]);
        assert_eq!(i.dst.as_slice(), [v(4, 4)].as_slice());
        assert_eq!(i.src.as_slice(), [SrcOperand::Reg(v(9, n)), SrcOperand::Reg(RegRange { reg: Reg::Sgpr(4), dwords: 4 })].as_slice());
        assert!(matches!(i.mods, Modifiers::Image(ImageModifiers { a16, r128: true, unorm: true, dmask: 0xF, .. }) if a16 == a));
    }
    let nsa = ok(&[0xF19C_9F05, 0x4003_0432, 0x302F_2E33, 0x0403_0231]);
    assert_eq!((nsa.src.len(), nsa.dwords), (9 + 1, 4));
    // Every fixed field is checked.
    for (clear0, set0, set1) in [(0xF << 8, 7 << 8, 0), (1 << 12, 0, 0), (1 << 15, 0, 0), (0, 1 << 13, 0), (0, 1 << 3, 0), (0, 0, 1 << 31), (0, 0, 1 << 21)] {
        assert_eq!(dec(&[(0xF198_9F01 & !clear0) | set0, 0x0001_0409 | set1]), reserved(Encoding::Mimg));
    }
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

    fn sparse(&mut self) -> u32 {
        let (a, b) = (self.next(), self.next());
        if self.next() & 1 == 0 { a & b } else { a }
    }
}

/// Random and edge word streams over the Slice 5 prefixes never panic; every `Ok` re-decodes identically from its own
/// dwords, consumes no more than it has, and prints with its mnemonic first.
#[test]
fn fuzz_slice5_never_panics() {
    // (word-0 bits, mask of the bits kept random)
    const T: [(u32, u32); 8] = [
        (0xC800_0000, 0x03FF_FFFF), // VINTRP
        (0xF800_0000, 0x03FF_FFFF), // EXP
        (0xF800_0000, 0x0000_1FFF), // EXP, reserved bits clear
        (0xCC00_0000, 0x03FF_FFFF), // VOP3P
        (0xCC00_0000, 0x007F_FFFF), // VOP3P, reserved bits clear
        (0x7E00_00E9, 0x01FF_FE01), // DPP8 VOP1
        (0x0000_00E9, 0x7FFF_FE01), // DPP8 VOP2
        (0xF198_9F01, 0x0006_0006), // BVH (opcode bit 18 and NSA random)
    ];
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let (mut ok, mut seen) = (0usize, std::collections::HashSet::new());
    for round in 0..300_000u32 {
        let (bits, mask) = T[(round % T.len() as u32) as usize];
        let len = 1 + (rng.next() % 5) as usize;
        let mut code = vec![bits | (rng.sparse() & mask)];
        code.extend((1..len).map(|_| rng.sparse()));
        if round % 3 == 0 {
            code[1..].iter_mut().for_each(|w| *w |= 1 << 30); // MIMG a16 / VOP3P bits in word 1
        }
        for d in [&W32, &W64] {
            match d.decode_one(&code, 0) {
                Ok(i) => {
                    ok += 1;
                    seen.insert(i.encoding);
                    assert!(usize::from(i.dwords) <= code.len(), "{i:?}");
                    let text = i.display(d.wave).to_string();
                    assert!(text.starts_with(i.op.mnemonic()) && !text.contains("  "), "{text}");
                    assert_eq!(d.decode_one(&code[..usize::from(i.dwords)], 0), Ok(i.clone()), "{text}");
                }
                Err(e) => assert!(!e.to_string().is_empty()),
            }
        }
    }
    // Edge streams: all zeros / ones after each prefix, every truncation.
    for (bits, mask) in T {
        for fill in [0u32, u32::MAX, 0x5555_5555, 0xAAAA_AAAA] {
            let code = [bits | (fill & mask), fill, fill, fill, fill];
            for n in 0..=code.len() {
                let _ = W32.decode_one(&code[..n], 0);
                let _ = W64.decode_one(&code[..n], 0);
            }
        }
    }
    assert!(ok > 20_000, "only {ok} instructions decoded");
    for e in [Encoding::Vintrp, Encoding::Exp, Encoding::Vop3p, Encoding::Dpp8, Encoding::Mimg] {
        assert!(seen.contains(&e), "{e:?} never decoded: {seen:?}");
    }
}
