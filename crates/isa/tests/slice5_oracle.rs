//! Spec 15 §2 ISA gate, offline: our decoder against the pinned LLVM (`fixtures/slice5.oracle`, see `fixtures/regen.py`).
//!
//! Each data line is `WORDS | TEXT` from `llvm-objdump --mcpu=gfx1030` (Wave32). In `@roundtrip` and `@accept` sections
//! the decoder must print exactly `TEXT` and consume every word, or fail when LLVM refuses the words (`.long`). In
//! `@refuse` sections LLVM decodes something spec 15 refuses (fail closed), so the decoder must return an error.

use biscuit_isa::*;

const W32: Gfx1030 = Gfx1030 { wave: MaskWidth::Wave32 };

#[test]
fn decoder_matches_llvm_objdump() {
    let fixture = include_str!("fixtures/slice5.oracle");
    let (mut section, mut checked, mut bad) = ("", 0, Vec::new());
    for line in fixture.lines() {
        if line.starts_with('@') {
            section = line;
            continue;
        }
        let Some((words, text)) = line.split_once(" | ") else { continue };
        if line.starts_with('#') {
            continue;
        }
        let code: Vec<u32> = words.split_whitespace().filter_map(|w| u32::from_str_radix(w, 16).ok()).collect();
        let refused = section == "@refuse" || text.contains(".long");
        let got = W32.decode_one(&code, 0);
        let ok = match &got {
            Ok(i) => !refused && i.to_string() == text && usize::from(i.dwords) == code.len(),
            Err(_) => refused,
        };
        checked += 1;
        if !ok {
            let got = got.map(|i| format!("{i} ({} dwords)", i.dwords)).unwrap_or_else(|e| format!("ERR {e}"));
            bad.push(format!("{section} {words}: llvm `{text}`, ours `{got}`"));
        }
    }
    assert!(checked > 2700, "fixture too small: {checked} lines");
    assert!(bad.is_empty(), "{} of {checked} lines differ:\n{}", bad.len(), bad.join("\n"));
}
