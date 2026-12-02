//! PAL code-object metadata of the shaders `VK_AMD_shader_info` returns: the ELF `.note` entry named `AMDGPU`
//! (type 32, `NT_AMDGPU_METADATA`) holds a MessagePack map (public format: msgpack.org spec; key names from LLVM
//! `AMDGPUUsage`, "AMDGPU PAL Code Object Metadata"; provenance [A]/[B]). Only the compute-stage keys and the
//! graphics keys the lifter's entry ABI and stage linkage need are read; everything else is skipped.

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

    fn arr(&self) -> Option<&[Val]> {
        match self {
            Val::Arr(a) => Some(a),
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
    parse(&root(note)?)
}

/// The decoded `NT_AMDGPU_METADATA` map of a `.note` section.
fn root(note: &[u8]) -> Option<Val> {
    let mut at = 0usize;
    while at + 12 <= note.len() {
        let word = |i: usize| -> Option<usize> { Some(u32::from_le_bytes(note.get(i..i + 4)?.try_into().ok()?) as usize) };
        let (namesz, descsz, ty) = (word(at)?, word(at + 4)?, word(at + 8)?);
        let name_at = at + 12;
        let desc_at = name_at + namesz.next_multiple_of(4);
        let name = note.get(name_at..name_at + namesz)?;
        if ty == 32 && name.starts_with(b"AMDGPU") {
            let mut desc = note.get(desc_at..desc_at + descsz)?;
            return value(&mut desc, 0);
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

/// One hardware stage of a graphics pipeline (`.hardware_stages.gs` for an NGG vertex shader, `.ps`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwStage {
    /// `.wavefront_size`.
    pub wave: u32,
    /// `.user_sgprs` (counting the 8 system SGPRs of a merged `.gs` stage).
    pub user_sgprs: u32,
    /// `.user_data_reg_map` (`u32::MAX` = unmapped).
    pub reg_map: Vec<u32>,
    /// `.float_mode`.
    pub float_mode: u8,
    /// `.ieee_mode`.
    pub ieee: bool,
}

/// One `.spi_ps_input_cntl` entry: pixel-shader attribute `i` reads vertex parameter `offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsInput {
    /// `.offset` (the vertex shader's `param` slot).
    pub offset: u8,
    /// `.flat_shade`.
    pub flat: bool,
    /// `.default_val` (used when `offset` has bit 5 set, `0x20`: no parameter).
    pub default_val: u8,
}

/// Graphics facts of an NGG VS + PS pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GfxMeta {
    /// `.hardware_stages.gs` (the vertex shader on an NGG pipeline).
    pub gs: HwStage,
    /// `.hardware_stages.ps`.
    pub ps: HwStage,
    /// `.spi_ps_input_addr` as bits in register order (`persp_sample_ena` = bit 0 .. `pos_fixed_pt_ena` = bit 15).
    pub ps_input_addr: u16,
    /// `.spi_ps_input_cntl`, one per attribute.
    pub ps_inputs: Vec<PsInput>,
    /// `.es_vgpr_comp_cnt`.
    pub es_vgpr_comp_cnt: u32,
    /// `.spi_shader_pos_format` (`exp pos0..3`; 0 = unused).
    pub pos_format: [u32; 4],
    /// `.spi_shader_col_format` per colour target (`col_N_export_format`).
    pub col_format: [u32; 8],
}

/// Names of the `SPI_PS_INPUT_ADDR` bits in register order [A: RDNA2 register reference; B: LLVM `AMDGPUUsage`].
pub const PS_INPUT_BITS: [&str; 16] = [
    ".persp_sample_ena",
    ".persp_center_ena",
    ".persp_centroid_ena",
    ".persp_pull_model_ena",
    ".linear_sample_ena",
    ".linear_center_ena",
    ".linear_centroid_ena",
    ".line_stipple_tex_ena",
    ".pos_x_float_ena",
    ".pos_y_float_ena",
    ".pos_z_float_ena",
    ".pos_w_float_ena",
    ".front_face_ena",
    ".ancillary_ena",
    ".sample_coverage_ena",
    ".pos_fixed_pt_ena",
];

fn hw_stage(v: &Val) -> Option<HwStage> {
    let reg_map = v.get(".user_data_reg_map")?.arr()?.iter().map(|v| v.int().map_or(u32::MAX, |x| x as u32)).collect();
    Some(HwStage {
        wave: v.get(".wavefront_size")?.int()? as u32,
        user_sgprs: v.get(".user_sgprs")?.int()? as u32,
        reg_map,
        float_mode: v.get(".float_mode")?.int()? as u8,
        ieee: v.get(".ieee_mode").and_then(Val::flag).unwrap_or(false),
    })
}

/// Reads the NGG graphics metadata from the `.note` section of either stage's ELF (both carry the whole pipeline).
pub fn graphics_meta(note: &[u8]) -> Option<GfxMeta> {
    let root = root(note)?;
    let pipe = root.get("amdpal.pipelines")?.first()?;
    let hw = pipe.get(".hardware_stages")?;
    let regs = pipe.get(".graphics_registers")?;
    let addr = regs.get(".spi_ps_input_addr")?;
    let mut ps_input_addr = 0u16;
    for (i, name) in PS_INPUT_BITS.iter().enumerate() {
        if addr.get(name).and_then(Val::flag).unwrap_or(false) {
            ps_input_addr |= 1 << i;
        }
    }
    let ps_inputs = match regs.get(".spi_ps_input_cntl") {
        Some(v) => v
            .arr()?
            .iter()
            .map(|e| {
                Some(PsInput {
                    offset: e.get(".offset")?.int()? as u8,
                    flat: e.get(".flat_shade").and_then(Val::flag).unwrap_or(false),
                    default_val: e.get(".default_val").and_then(Val::int).unwrap_or(0) as u8,
                })
            })
            .collect::<Option<_>>()?,
        None => Vec::new(),
    };
    let mut pos_format = [0u32; 4];
    if let Some(a) = regs.get(".spi_shader_pos_format").and_then(Val::arr) {
        for (slot, v) in pos_format.iter_mut().zip(a) {
            *slot = v.int()? as u32;
        }
    }
    let mut col_format = [0u32; 8];
    let cols = regs.get(".spi_shader_col_format")?;
    for (i, slot) in col_format.iter_mut().enumerate() {
        *slot = cols.get(&format!(".col_{i}_export_format")).and_then(Val::int).unwrap_or(0) as u32;
    }
    Some(GfxMeta {
        gs: hw_stage(hw.get(".gs")?)?,
        ps: hw_stage(hw.get(".ps")?)?,
        ps_input_addr,
        ps_inputs,
        es_vgpr_comp_cnt: regs.get(".es_vgpr_comp_cnt").and_then(Val::int).unwrap_or(0) as u32,
        pos_format,
        col_format,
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
