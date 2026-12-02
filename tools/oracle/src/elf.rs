//! Minimal ELF64 little-endian section reader for the compute-shader image `VK_AMD_shader_info` returns
//! (`.text` = raw RDNA2 machine code; `.note` / `.AMDGPU.*` = PAL metadata and register configuration; `.symtab` names
//! the stage entries of a graphics pipeline image).

fn rd<const N: usize>(b: &[u8], at: usize) -> Option<[u8; N]> {
    b.get(at..at.checked_add(N)?)?.try_into().ok()
}

/// `(name, contents)` of every section with file contents; `None` when `elf` is not a well-formed ELF64 LE image.
pub fn sections(elf: &[u8]) -> Option<Vec<(String, &[u8])>> {
    if elf.get(..4)? != b"\x7fELF" || *elf.get(4)? != 2 || *elf.get(5)? != 1 {
        return None;
    }
    let shoff = usize::try_from(u64::from_le_bytes(rd(elf, 0x28)?)).ok()?;
    let ent = usize::from(u16::from_le_bytes(rd(elf, 0x3a)?));
    let num = usize::from(u16::from_le_bytes(rd(elf, 0x3c)?));
    let strndx = usize::from(u16::from_le_bytes(rd(elf, 0x3e)?));
    let header = |i: usize| -> Option<(u32, u32, &[u8])> {
        let at = shoff.checked_add(i.checked_mul(ent)?)?;
        let name = u32::from_le_bytes(rd(elf, at)?);
        let kind = u32::from_le_bytes(rd(elf, at + 4)?);
        let off = usize::try_from(u64::from_le_bytes(rd(elf, at + 0x18)?)).ok()?;
        let size = usize::try_from(u64::from_le_bytes(rd(elf, at + 0x20)?)).ok()?;
        Some((name, kind, if kind == 8 { &[] } else { elf.get(off..off.checked_add(size)?)? }))
    };
    let (_, _, names) = header(strndx)?;
    let mut out = Vec::new();
    for i in 0..num {
        let (name, kind, data) = header(i)?;
        if kind == 0 || kind == 8 {
            continue;
        }
        let text = names.get(name as usize..)?.split(|&c| c == 0).next()?;
        out.push((String::from_utf8_lossy(text).into_owned(), data));
    }
    Some(out)
}

/// `(st_value, st_size)` of the symbol `name` from `.symtab` / `.strtab` (`Elf64_Sym`: 24 bytes, name at 0, value at
/// 8, size at 16). In a graphics pipeline image the value is the stage entry's byte offset in `.text`.
pub fn symbol(elf: &[u8], name: &str) -> Option<(u64, u64)> {
    let secs = sections(elf)?;
    let find = |n: &str| secs.iter().find(|(s, _)| s == n).map(|(_, d)| *d);
    let (syms, strs) = (find(".symtab")?, find(".strtab")?);
    syms.chunks_exact(24).find_map(|e| {
        let at = u32::from_le_bytes(rd(e, 0)?) as usize;
        let text = strs.get(at..)?.split(|&c| c == 0).next()?;
        (text == name.as_bytes()).then(|| Some((u64::from_le_bytes(rd(e, 8)?), u64::from_le_bytes(rd(e, 16)?))))?
    })
}

#[cfg(test)]
mod tests {
    use super::sections;

    /// One `.text` section (4 bytes) and a string table, hand-assembled.
    #[test]
    fn reads_text_section() {
        let mut e = vec![0u8; 0x40];
        e[..6].copy_from_slice(b"\x7fELF\x02\x01");
        let strtab = b"\0.text\0.shstrtab\0";
        let (text_off, str_off, sh_off) = (0x40u64, 0x44u64, 0x60u64);
        e[0x28..0x30].copy_from_slice(&sh_off.to_le_bytes());
        e[0x3a..0x3c].copy_from_slice(&0x40u16.to_le_bytes());
        e[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes());
        e[0x3e..0x40].copy_from_slice(&2u16.to_le_bytes());
        e.extend_from_slice(&[1, 2, 3, 4]);
        e.extend_from_slice(strtab);
        e.resize(0x60, 0);
        for (name, kind, off, size) in [(0u32, 0u32, 0u64, 0u64), (1, 1, text_off, 4), (7, 3, str_off, strtab.len() as u64)] {
            let mut h = [0u8; 0x40];
            h[..4].copy_from_slice(&name.to_le_bytes());
            h[4..8].copy_from_slice(&kind.to_le_bytes());
            h[0x18..0x20].copy_from_slice(&off.to_le_bytes());
            h[0x20..0x28].copy_from_slice(&size.to_le_bytes());
            e.extend_from_slice(&h);
        }
        let s = sections(&e).unwrap_or_default();
        assert_eq!(s.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), [".text", ".shstrtab"]);
        assert_eq!(s[0].1, &[1, 2, 3, 4]);
    }
}
