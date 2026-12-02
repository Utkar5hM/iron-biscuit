//! PAL code-object metadata of the compute shader `VK_AMD_shader_info` returns: the ELF `.note` entry named `AMDGPU`
//! (type 32, `NT_AMDGPU_METADATA`) holds a MessagePack map (public format: msgpack.org spec; key names from LLVM
//! `AMDGPUUsage`, "AMDGPU PAL Code Object Metadata" — provenance [A]/[B]). Only the compute-stage keys the lifter's
//! entry ABI needs are read; everything else is skipped.

/// A decoded MessagePack value (only the kinds PAL metadata uses).
#[derive(Debug, Clone, PartialEq)]
enum Val {
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bin,
    Arr(Vec<Val>),
    Map(Vec<(Val, Val)>),
}

fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (h, t) = (b.get(..n)?, b.get(n..)?);
    *b = t;
    Some(h)
}

fn be(b: &mut &[u8], n: usize) -> Option<u64> {
    Some(take(b, n)?.iter().fold(0u64, |a, &x| (a << 8) | u64::from(x)))
}

fn value(b: &mut &[u8], depth: u32) -> Option<Val> {
    if depth > 32 {
        return None;
    }
    let t = *take(b, 1)?.first()?;
    let seq = |b: &mut &[u8], n: usize, map: bool| -> Option<Val> {
        if map {
            (0..n).map(|_| Some((value(b, depth + 1)?, value(b, depth + 1)?))).collect::<Option<_>>().map(Val::Map)
        } else {
            (0..n).map(|_| value(b, depth + 1)).collect::<Option<_>>().map(Val::Arr)
        }
    };
    let text = |b: &mut &[u8], n: usize| Some(Val::Str(String::from_utf8_lossy(take(b, n)?).into_owned()));
    Some(match t {
        0x00..=0x7f => Val::Int(i64::from(t)),
        0xe0..=0xff => Val::Int(i64::from(t as i8)),
        0x80..=0x8f => seq(b, usize::from(t & 15), true)?,
        0x90..=0x9f => seq(b, usize::from(t & 15), false)?,
        0xa0..=0xbf => text(b, usize::from(t & 31))?,
        0xc0 => Val::Nil,
        0xc2 | 0xc3 => Val::Bool(t == 0xc3),
        0xc4..=0xc6 => {
            let n = be(b, 1 << (t - 0xc4))? as usize;
            take(b, n)?;
            Val::Bin
        }
        0xca => Val::Float(f64::from(f32::from_bits(be(b, 4)? as u32))),
        0xcb => Val::Float(f64::from_bits(be(b, 8)?)),
        0xcc..=0xcf => Val::Int(be(b, 1 << (t - 0xcc))? as i64),
        0xd0..=0xd3 => {
            let n = 1usize << (t - 0xd0);
            let raw = be(b, n)?;
            let sh = 64 - 8 * n as u32;
            Val::Int(((raw << sh) as i64) >> sh)
        }
        0xd9..=0xdb => {
            let n = be(b, 1 << (t - 0xd9))? as usize;
            text(b, n)?
        }
        0xdc | 0xdd => {
            let n = be(b, 2 << (t - 0xdc))? as usize;
            seq(b, n, false)?
        }
        0xde | 0xdf => {
            let n = be(b, 2 << (t - 0xde))? as usize;
            seq(b, n, true)?
        }
        _ => return None,
    })
}

impl Val {
    fn get(&self, key: &str) -> Option<&Val> {
        match self {
            Val::Map(kv) => kv.iter().find(|(k, _)| matches!(k, Val::Str(s) if s == key)).map(|(_, v)| v),
            _ => None,
        }
    }

    fn int(&self) -> Option<i64> {
        match self {
            Val::Int(i) => Some(*i),
            _ => None,
        }
    }

    fn flag(&self) -> Option<bool> {
        match self {
            Val::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn first(&self) -> Option<&Val> {
        match self {
            Val::Arr(a) => a.first(),
            _ => None,
        }
    }
}

/// Compute-stage facts from the PAL metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsMeta {
    /// `.wavefront_size` (32 or 64).
    pub wave: u32,
    /// `.user_sgprs`: system SGPRs (workgroup ids) follow the user SGPRs.
    pub user_sgprs: u32,
    /// `.user_data_reg_map`: user-data entry per user SGPR (`u32::MAX` = unmapped).
    pub reg_map: Vec<u32>,
    /// `.tgid_x_en`, `.tgid_y_en`, `.tgid_z_en`.
    pub tgid: [bool; 3],
    /// `.tg_size_en` (an SGPR after the workgroup ids).
    pub tg_size: bool,
    /// `.tidig_comp_cnt`: local-id VGPRs v0..=v`n`.
    pub tid_comps: u32,
    /// `.float_mode` (RSRC1 FLOAT_MODE).
    pub float_mode: u8,
    /// `.ieee_mode`.
    pub ieee: bool,
    /// `.lds_size` in bytes.
    pub lds_bytes: u32,
    /// `.threadgroup_dimensions`.
    pub local_size: [u32; 3],
}

/// Reads the compute-stage metadata from the `.note` section of the shader ELF.
pub fn compute_meta(note: &[u8]) -> Option<CsMeta> {
    let mut at = 0usize;
    while at + 12 <= note.len() {
        let word = |i: usize| -> Option<usize> { Some(u32::from_le_bytes(note.get(i..i + 4)?.try_into().ok()?) as usize) };
        let (namesz, descsz, ty) = (word(at)?, word(at + 4)?, word(at + 8)?);
        let name_at = at + 12;
        let desc_at = name_at + namesz.next_multiple_of(4);
        let name = note.get(name_at..name_at + namesz)?;
        if ty == 32 && name.starts_with(b"AMDGPU") {
            let mut desc = note.get(desc_at..desc_at + descsz)?;
            return parse(&value(&mut desc, 0)?);
        }
        at = desc_at + descsz.next_multiple_of(4);
    }
    None
}

fn parse(root: &Val) -> Option<CsMeta> {
    let pipe = root.get("amdpal.pipelines")?.first()?;
    let cs = pipe.get(".hardware_stages")?.get(".cs")?;
    let regs = pipe.get(".compute_registers")?;
    let i = |v: &Val, k: &str| v.get(k).and_then(Val::int);
    let f = |v: &Val, k: &str| v.get(k).and_then(Val::flag).unwrap_or(false);
    let reg_map = match cs.get(".user_data_reg_map")? {
        Val::Arr(a) => a.iter().map(|v| v.int().map_or(u32::MAX, |x| x as u32)).collect(),
        _ => return None,
    };
    let dims = match cs.get(".threadgroup_dimensions")? {
        Val::Arr(a) if a.len() == 3 => [a[0].int()? as u32, a[1].int()? as u32, a[2].int()? as u32],
        _ => return None,
    };
    Some(CsMeta {
        wave: i(cs, ".wavefront_size")? as u32,
        user_sgprs: i(cs, ".user_sgprs")? as u32,
        reg_map,
        tgid: [f(regs, ".tgid_x_en"), f(regs, ".tgid_y_en"), f(regs, ".tgid_z_en")],
        tg_size: f(regs, ".tg_size_en"),
        tid_comps: i(regs, ".tidig_comp_cnt").unwrap_or(0) as u32,
        float_mode: i(cs, ".float_mode")? as u8,
        ieee: f(cs, ".ieee_mode"),
        lds_bytes: i(cs, ".lds_size").unwrap_or(0) as u32,
        local_size: dims,
    })
}

#[cfg(test)]
mod tests {
    use super::{Val, value};

    #[test]
    fn decodes_nested_map() {
        // {"a": [1, -2, 300], "b": true}
        let bytes = [0x82, 0xa1, b'a', 0x93, 0x01, 0xfe, 0xcd, 0x01, 0x2c, 0xa1, b'b', 0xc3];
        let v = value(&mut &bytes[..], 0);
        let want = Val::Map(vec![
            (Val::Str("a".into()), Val::Arr(vec![Val::Int(1), Val::Int(-2), Val::Int(300)])),
            (Val::Str("b".into()), Val::Bool(true)),
        ]);
        assert_eq!(v, Some(want));
    }
}
