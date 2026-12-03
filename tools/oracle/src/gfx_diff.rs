//! `oracle gfx-diff [--validate] [--bench] [--spirv-opt] [--device amd|rtx|both] [--only <name>] [--dump-dir <dir>]
//! [--plant-swapped-export]`: VS + PS differential oracle of the graphics lifter (spec 15 §7 checks 2-6 and 12).
//!
//! 1. **AMD RDNA2 iGPU** (one device open at a time): each case's GLSL pair (`corpus/gfx/`) is compiled and drawn
//!    natively into a 64 x 64 `R8G8B8A8_UNORM` target. The pixels are the golden. `VK_AMD_shader_info` gives the NGG
//!    vertex (`.gs`) and pixel (`.ps`) machine code and the PAL metadata, from which [`stage_configs`] derives each
//!    stage's entry ABI and the VS -> PS linkage. Both stages are lifted for the iGPU, checked with `spirv-val`
//!    (vulkan1.3 and vulkan1.4) and drawn: every pixel must equal the golden.
//! 2. **NVIDIA RTX 5070**: the same code is lifted with the RTX target caps, validated and drawn. Integer, flat,
//!    FP16, UNORM `texelFetch` and bindless cases (`Tol::Exact`) must be exact; smooth-interpolated, filtered and
//!    sRGB-decoded ones (`Tol::Lsb1`) may differ by at most 1 per 8-bit channel and are listed.
//!
//! `--plant-swapped-export` swaps the `TARGET` fields of the first two same-class `exp` instructions of one stage in
//! the guest code words before the lift (check 12): every planted case must then mismatch the golden (cases without
//! such a pair are n/a, and at least one case must be planted). `--bench` times
//! the cold lift of each stage n = 200 times (budget p99 <= 2 ms in release). With `llvm-objdump` on `PATH` (or
//! `LLVM_OBJDUMP`) the `biscuit-isa` text of each stage is compared with `llvm-objdump -d --mcpu=gfx1030` (check 2).
//! `--spirv-opt` also runs `spirv-opt -O` (on `PATH` or `SPIRV_OPT`) on every validated lifted module and prints the
//! words over its result and the lift p50 / p99 over the corpus per target (Spec 24 C1); it never feeds the pipeline.

use crate::corpus::{self, AMD_IGPU};
use crate::diff::{RTX, host_caps, validated};
use crate::gfxrun::{Desc, Draw, SIZE, Tex, View};
use crate::gpu::{self, Ctx};
use crate::{Res, capture, elf, opt, pal, tool};
use biscuit_isa::{Encoding, ExpTarget, Gfx1030, MaskWidth, Modifiers, decode_all};
use biscuit_lift::{
    BaryMode, DescSource, DescTable, EntryAbi, FloatMode, ImageDim, ImageKind, ImageSampledType, LiftConfig, LiftOutput,
    ParamLink, PosSlot, SgprSource, Stage, StageIo, TargetCaps, UserSgprBinding, UserVgprBinding, VgprSource,
    lift_program,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Pixel tolerance of the RTX run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tol {
    /// Bit-exact (integer, flat, `texelFetch`, nearest fetch at exact coordinates).
    Exact,
    /// At most 1 per 8-bit channel (smooth interpolation, derivatives, filtered cube sampling).
    Lsb1,
}

/// One VS + PS case.
pub struct GfxCase {
    /// Name.
    pub name: &'static str,
    /// Vertex shader (`corpus/gfx/<vs>.vert`).
    pub vs: &'static str,
    /// Pixel shader (`corpus/gfx/<fs>.frag`).
    pub fs: &'static str,
    /// Triangle-list vertices.
    pub vertices: u32,
    /// Native descriptor set 0.
    pub set: fn() -> Vec<(u32, Desc)>,
    /// RTX tolerance.
    pub tol: Tol,
}

fn no_set() -> Vec<(u32, Desc)> {
    Vec::new()
}

fn cube_set() -> Vec<(u32, Desc)> {
    vec![(0, Desc::Combined(Tex::Cube, View::Cube))]
}

fn srgb_set() -> Vec<(u32, Desc)> {
    vec![(0, Desc::Combined(Tex::Srgb, View::D2))]
}

fn unorm4_set() -> Vec<(u32, Desc)> {
    vec![(0, Desc::Combined(Tex::Unorm4, View::D2))]
}

fn bindless_set() -> Vec<(u32, Desc)> {
    vec![(0, Desc::Sampled((0..4).map(Tex::Array).collect(), View::D2)), (1, Desc::Sampler)]
}

/// The VS + PS corpus (spec 15 §7 check 4).
/// `fetch_srgb` is within one LSB: sRGB decode precision is the implementation's [A Vulkan sRGB-to-linear
/// conversion tolerance; M the two GPUs land one 8-bit step apart, both ways, on 8 texel channels].
pub const CASES: [GfxCase; 9] = [
    GfxCase { name: "smooth_persp", vs: "fullscreen", fs: "smooth", vertices: 3, set: no_set, tol: Tol::Lsb1 },
    GfxCase { name: "flat_int", vs: "grid", fs: "flat_int", vertices: 96, set: no_set, tol: Tol::Exact },
    GfxCase { name: "kill_deriv", vs: "fullscreen", fs: "kill", vertices: 3, set: no_set, tol: Tol::Lsb1 },
    GfxCase { name: "demote_deriv", vs: "fullscreen", fs: "demote", vertices: 3, set: no_set, tol: Tol::Lsb1 },
    GfxCase { name: "fp16_packed", vs: "grid", fs: "fp16", vertices: 96, set: no_set, tol: Tol::Exact },
    GfxCase { name: "cube_sample", vs: "fullscreen", fs: "cube", vertices: 3, set: cube_set, tol: Tol::Lsb1 },
    GfxCase { name: "fetch_srgb", vs: "fullscreen", fs: "fetch", vertices: 3, set: srgb_set, tol: Tol::Lsb1 },
    GfxCase { name: "fetch_unorm4", vs: "fullscreen", fs: "fetch", vertices: 3, set: unorm4_set, tol: Tol::Exact },
    GfxCase { name: "bindless", vs: "grid", fs: "bindless", vertices: 96, set: bindless_set, tol: Tol::Exact },
];

fn source(file: &str) -> Option<&'static str> {
    Some(match file {
        "fullscreen.vert" => include_str!("../corpus/gfx/fullscreen.vert"),
        "grid.vert" => include_str!("../corpus/gfx/grid.vert"),
        "smooth.frag" => include_str!("../corpus/gfx/smooth.frag"),
        "flat_int.frag" => include_str!("../corpus/gfx/flat_int.frag"),
        "kill.frag" => include_str!("../corpus/gfx/kill.frag"),
        "demote.frag" => include_str!("../corpus/gfx/demote.frag"),
        "fp16.frag" => include_str!("../corpus/gfx/fp16.frag"),
        "cube.frag" => include_str!("../corpus/gfx/cube.frag"),
        "fetch.frag" => include_str!("../corpus/gfx/fetch.frag"),
        "bindless.frag" => include_str!("../corpus/gfx/bindless.frag"),
        _ => return None,
    })
}

/// Bytes of one guest descriptor in an AMD descriptor set [M: the T# / S# `s_load` offsets of the corpus PS code]:
/// a T# is 8 dwords, an S# 4; a combined image sampler is its T# followed by its S#.
const T_BYTES: u32 = 32;
const S_BYTES: u32 = 16;

/// What sits at one byte offset of the native set: an image (texture, view) or the sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Image(Tex, View),
    Sampler,
}

/// The native set's guest memory layout: `(offset, slot)` for every descriptor, bindings in ascending order [M].
fn native_layout(set: &[(u32, Desc)]) -> Vec<(u32, Slot)> {
    let mut sorted: Vec<&(u32, Desc)> = set.iter().collect();
    sorted.sort_by_key(|(b, _)| *b);
    let mut at = 0;
    let mut out = Vec::new();
    for (_, d) in sorted {
        match d {
            Desc::Combined(t, v) => {
                out.push((at, Slot::Image(*t, *v)));
                out.push((at + T_BYTES, Slot::Sampler));
                at += T_BYTES + S_BYTES;
            }
            Desc::Sampled(ts, v) => {
                for &t in ts {
                    out.push((at, Slot::Image(t, *v)));
                    at += T_BYTES;
                }
            }
            Desc::Sampler => {
                out.push((at, Slot::Sampler));
                at += S_BYTES;
            }
        }
    }
    out
}

/// Bindless tables of the native set: every sampled-image array of more than one element.
fn native_tables(set: &[(u32, Desc)]) -> Vec<DescTable> {
    let layout = native_layout(set);
    let mut tables = Vec::new();
    for (_, d) in set {
        if let Desc::Sampled(ts, v) = d {
            if ts.len() > 1 {
                if let Some(&(offset, _)) = layout.iter().find(|(_, s)| *s == Slot::Image(ts[0], *v)) {
                    tables.push(DescTable { bank: 0, offset, stride: T_BYTES, len: ts.len() as u32 });
                }
            }
        }
    }
    tables
}

/// PAL user-data entry of descriptor set 0's table pointer when the pipeline layout has one set and no push
/// constants [M], and the special entries of the vertex base and the instance base [M].
const SET0_ENTRY: u32 = 1;
const BASE_VERTEX: u32 = 0x1000_0003;
const BASE_INSTANCE: u32 = 0x1000_0004;
/// First user-data SGPR of a merged (NGG) `.gs` stage: s0..s7 are system SGPRs [B Mesa / LLVM `AMDGPUUsage`; M].
const GS_USER_SGPR0: u8 = 8;
/// NGG `gs_tg_info` (s2): one vertex (bits 20:12), no primitive (bits 30:22); `merged_wave_info` (s3): one ES vertex
/// (bits 7:0), wave 0 (bits 27:24). A lifted vertex is lane 0 of a one-vertex wave (spec 15 §3).
const GS_TG_INFO: u32 = 1 << 12;
const MERGED_WAVE_INFO: u32 = 1;
/// ES VGPRs of an NGG vertex shader start after the five GS VGPRs: v5 vertex id, v8 instance id [M].
const ES_VERTEX_ID: u8 = 5;
const ES_INSTANCE_ID: u8 = 8;
/// VGPRs taken by each `SPI_PS_INPUT_ADDR` bit, in register order [A RDNA2 register reference; B LLVM].
const PS_INPUT_VGPRS: [u8; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];

fn wave(w: u32) -> Result<MaskWidth, String> {
    match w {
        32 => Ok(MaskWidth::Wave32),
        64 => Ok(MaskWidth::Wave64),
        w => Err(format!("wavefront size {w}")),
    }
}

fn user_sgprs(stage: &pal::HwStage, first: u8, has_set: bool, sgprs: &mut Vec<UserSgprBinding>) -> Result<(), String> {
    for (i, &e) in stage.reg_map.iter().enumerate() {
        let sgpr = first + i as u8;
        let source = match e {
            u32::MAX => continue,
            SET0_ENTRY if has_set => SgprSource::BankAddress { bank: 0 },
            // `VertexIndex` / `InstanceIndex` already include the bases; the draw uses 0 for both.
            BASE_VERTEX | BASE_INSTANCE => SgprSource::Const(0),
            // Other PAL special entries (`EsGsLdsSize`, `DrawIndex`, ..) stay undeclared: the corpus code never needs
            // them, and an undefined value reaching an address or a branch fails the lift closed.
            e if e >= 0x1000_0000 => continue,
            e => return Err(format!("s{sgpr} holds PAL user-data entry {e:#x}, which the corpus does not use")),
        };
        sgprs.push(UserSgprBinding { sgpr, source });
    }
    Ok(())
}

/// The entry VGPRs of a pixel shader from `SPI_PS_INPUT_ADDR`.
fn ps_vgprs(addr: u16) -> Vec<UserVgprBinding> {
    let mut out = Vec::new();
    let mut v = 0u8;
    for (bit, &n) in PS_INPUT_VGPRS.iter().enumerate() {
        if addr & (1 << bit) == 0 {
            continue;
        }
        let bary = |mode| (0..2).map(move |axis| VgprSource::Bary { mode, axis }).collect::<Vec<_>>();
        let sources: Vec<VgprSource> = match bit {
            0 => bary(BaryMode::PerspSample),
            1 => bary(BaryMode::PerspCenter),
            2 => bary(BaryMode::PerspCentroid),
            4 => bary(BaryMode::LinearSample),
            5 => bary(BaryMode::LinearCenter),
            6 => bary(BaryMode::LinearCentroid),
            8..=11 => vec![VgprSource::FragCoord { axis: bit as u8 - 8 }],
            12 => vec![VgprSource::FrontFace],
            _ => Vec::new(), // pull model, line stipple, ancillary, coverage, fixed-point position: left undeclared
        };
        for (k, s) in sources.into_iter().enumerate() {
            out.push(UserVgprBinding { vgpr: v + k as u8, source: s });
        }
        v += n;
    }
    out
}

/// Colour-export format to the MRT component type (`SPI_SHADER_COL_FORMAT`: 7 `UINT16_ABGR`, 8 `SINT16_ABGR`).
fn mrt_type(fmt: u32) -> Option<ImageSampledType> {
    match fmt {
        0 => None,
        7 => Some(ImageSampledType::Uint),
        8 => Some(ImageSampledType::Sint),
        _ => Some(ImageSampledType::Float),
    }
}

/// Lift configurations of the VS and the PS of one pipeline from its PAL metadata (spec 15 §3).
pub fn stage_configs(m: &pal::GfxMeta, tables: Vec<DescTable>, has_set: bool) -> Result<[LiftConfig; 2], String> {
    let mut io = StageIo::default();
    for (k, slot) in io.pos.iter_mut().enumerate() {
        *slot = match (k, m.pos_format[k]) {
            (_, 0) => PosSlot::Unused,
            (0, _) => PosSlot::Position,
            (k, f) => return Err(format!("exp pos{k} has format {f}; only pos0 is used by the corpus")),
        };
    }
    for (attr, input) in m.ps_inputs.iter().enumerate() {
        if input.offset & 0x20 != 0 {
            io.defaults.push((attr as u8, input.default_val));
        } else {
            io.links.push(ParamLink { attr: attr as u8, slot: input.offset, flat: input.flat });
        }
    }
    for (slot, &f) in io.mrt.iter_mut().zip(&m.col_format) {
        *slot = mrt_type(f);
    }
    let mut vs_sgprs = vec![
        UserSgprBinding { sgpr: 2, source: SgprSource::Const(GS_TG_INFO) },
        UserSgprBinding { sgpr: 3, source: SgprSource::Const(MERGED_WAVE_INFO) },
    ];
    user_sgprs(&m.gs, GS_USER_SGPR0, has_set, &mut vs_sgprs)?;
    let mut vs_vgprs = vec![UserVgprBinding { vgpr: ES_VERTEX_ID, source: VgprSource::VertexIndex }];
    if m.es_vgpr_comp_cnt >= 3 {
        vs_vgprs.push(UserVgprBinding { vgpr: ES_INSTANCE_ID, source: VgprSource::InstanceIndex });
    }
    let mut ps_sgprs = Vec::new();
    user_sgprs(&m.ps, 0, has_set, &mut ps_sgprs)?;
    let base = |stage, hw: &pal::HwStage, sgprs, vgprs| -> Result<LiftConfig, String> {
        Ok(LiftConfig {
            stage,
            wave: wave(hw.wave)?,
            float: FloatMode::from_rsrc1(hw.float_mode, hw.ieee, true),
            abi: EntryAbi { sgprs, vgprs, ..EntryAbi::default() },
            local_size: [1, 1, 1],
            io: io.clone(),
            tables: tables.clone(),
            ..LiftConfig::default()
        })
    };
    Ok([base(Stage::Vertex, &m.gs, vs_sgprs, vs_vgprs)?, base(Stage::Fragment, &m.ps, ps_sgprs, ps_vgprs(m.ps_input_addr))?])
}

/// The lifter's target caps for a device.
fn target(ctx: &Ctx) -> TargetCaps {
    let g = ctx.caps.gfx;
    TargetCaps {
        float16: g.float16,
        float16_controls: g.float16_controls,
        nonuniform_indexing: g.nonuniform,
        cube_array: g.cube_array,
        ..TargetCaps::default()
    }
}

/// Swaps the `TARGET` fields of the first two `exp` instructions of one class (position, parameter or colour) with
/// different targets; returns a description, or `None` when the code has no such pair.
pub fn plant_swapped_export(code: &mut [u32], wave: MaskWidth) -> Option<String> {
    let insts = decode_all(&Gfx1030 { wave }, code).ok()?;
    let class = |t: ExpTarget| match t {
        ExpTarget::Pos(_) => Some(0),
        ExpTarget::Param(_) => Some(1),
        ExpTarget::Mrt(_) => Some(2),
        _ => None,
    };
    let exps: Vec<(usize, ExpTarget)> = insts
        .iter()
        .filter(|i| i.encoding == Encoding::Exp)
        .filter_map(|i| match i.mods {
            Modifiers::Exp(m) => Some(((i.offset / 4) as usize, m.target)),
            _ => None,
        })
        .collect();
    for (k, &(a, ta)) in exps.iter().enumerate() {
        for &(b, tb) in &exps[k + 1..] {
            if class(ta).is_some() && class(ta) == class(tb) && ta != tb {
                let field = 0x3f << 4;
                let (wa, wb) = (*code.get(a)?, *code.get(b)?);
                code[a] = (wa & !field) | (wb & field);
                code[b] = (wb & !field) | (wa & field);
                return Some(format!("swapped {ta:?} @{:#x} <-> {tb:?} @{:#x}", 4 * a, 4 * b));
            }
        }
    }
    None
}

/// One stage after extraction: machine code, configuration, disassembly.
pub(crate) struct StageCode {
    pub(crate) code: Vec<u32>,
    pub(crate) cfg: LiftConfig,
}

/// Lift of one stage for one device.
struct StageLift {
    lifted: Result<LiftOutput, String>,
    val: Vec<String>,
    /// Cold-lift latency p50 / p99 in µs.
    lat: (f64, f64),
    /// Words after `spirv-opt -O` (`--spirv-opt` only).
    opt: Option<Result<usize, String>>,
}

/// Result of one case.
struct CaseRun {
    case: &'static GfxCase,
    error: Option<String>,
    stages: Vec<StageCode>,
    golden: Vec<u32>,
    plant: Option<String>,
    isa_check: String,
    /// Per device (AMD, RTX): stage lifts and the draw verdict.
    targets: [Option<([StageLift; 2], Verdict)>; 2],
}

#[derive(Debug)]
enum Verdict {
    Exact,
    /// Pixels that differ, max channel delta.
    Diff(usize, u8),
    Error(String),
}

fn pct(times: &mut [f64], p: f64) -> f64 {
    times.sort_by(f64::total_cmp);
    times.get(((times.len().max(1) - 1) as f64 * p).round() as usize).copied().unwrap_or(0.0)
}

fn lift_stage(st: &StageCode, ctx: &Ctx, reps: u32, measure: bool, dir: &Path, tag: &str) -> StageLift {
    let cfg = LiftConfig { host: host_caps(&ctx.caps), target: target(ctx), ..st.cfg.clone() };
    let mut times = Vec::new();
    let mut lifted = Err(String::new());
    for _ in 0..reps.max(1) {
        let t = Instant::now();
        lifted = lift_program(&st.code, &cfg).map_err(|e| e.to_string());
        times.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let (mut val, mut opt) = (Vec::new(), None);
    if let Ok(out) = &lifted {
        let path = dir.join(format!("{tag}.spv"));
        val = spirv_val(&path, &out.spirv);
        opt = (measure && val.is_empty()).then(|| opt_words(&path));
    }
    StageLift { lifted, val, lat: (pct(&mut times, 0.5), pct(&mut times, 0.99)), opt }
}

/// Words of the module at `spv` after `spirv-opt -O`: an external size oracle for `--spirv-opt`, never in the pipeline.
pub fn opt_words(spv: &Path) -> Result<usize, String> {
    let out = spv.with_extension("opt.spv");
    let (src, dst) = (spv.to_string_lossy().into_owned(), out.to_string_lossy().into_owned());
    match capture(&tool("SPIRV_OPT", "spirv-opt"), &["-O", "--target-env=vulkan1.3", &src, "-o", &dst]) {
        Ok((true, _)) => std::fs::metadata(&out).map(|m| m.len() as usize / 4).map_err(|e| e.to_string()),
        Ok((false, log)) => Err(log.trim().to_owned()),
        Err(e) => Err(e.to_string()),
    }
}

/// One `--spirv-opt` row: module name, our words, words after `spirv-opt -O`.
pub type OptRow = (String, usize, usize);

/// Prints the C1 size and latency summary of one target: words over `spirv-opt -O` (corpus total and worst module) and
/// the corpus p50 / p99 of the per-module lift p50 (µs).
pub fn c1_summary(target: &str, rows: &[OptRow], mut lift_p50: Vec<f64>) {
    let (ours, opt) = rows.iter().fold((0, 0), |(a, b), r| (a + r.1, b + r.2));
    let over = |a: usize, b: usize| 100.0 * (a as f64 - b as f64) / b.max(1) as f64;
    let worst = rows.iter().max_by(|a, b| over(a.1, a.2).total_cmp(&over(b.1, b.2)));
    let worst = worst.map_or(String::from("n/a"), |r| format!("{} {}/{} ({:+.1}%)", r.0, r.1, r.2, over(r.1, r.2)));
    let n = lift_p50.len();
    println!(
        "c1 {target}: modules={} words={ours} spirv-opt-O={opt} ({:+.1}%) worst={worst} | lift p50-of-modules={:.1}us          p99-of-modules={:.1}us n={n}",
        rows.len(),
        over(ours, opt),
        pct(&mut lift_p50, 0.5),
        pct(&mut lift_p50, 0.99)
    );
}

/// Writes `spirv` to `path` and runs `spirv-val` for vulkan1.3 and vulkan1.4; returns the failures.
pub fn spirv_val(path: &Path, spirv: &[u32]) -> Vec<String> {
    let mut val = Vec::new();
    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    if let Err(e) = std::fs::write(path, bytes) {
        return vec![e.to_string()];
    }
    let file = path.to_string_lossy().into_owned();
    for env in ["vulkan1.3", "vulkan1.4"] {
        match capture(&tool("SPIRV_VAL", "spirv-val"), &["--target-env", env, &file]) {
            Ok((true, _)) => {}
            Ok((false, log)) => val.push(format!("{env}: {}", log.trim())),
            Err(e) => val.push(format!("{env}: {e}")),
        }
    }
    val
}

/// The lifted pipeline's descriptor set: each lifted image / sampler binding resolved through the native layout.
fn lifted_set(native: &[(u32, Desc)], outs: [&LiftOutput; 2]) -> Result<Vec<(u32, Desc)>, String> {
    let layout = native_layout(native);
    let at = |source: DescSource| -> Result<(u32, Slot), String> {
        match source {
            DescSource::Bank { bank: 0, offset } => {
                layout.iter().find(|(o, _)| *o == offset).copied().ok_or(format!("no native descriptor at set offset {offset}"))
            }
            s => Err(format!("descriptor source {s:?} is not in set 0")),
        }
    };
    let mut set: Vec<(u32, Desc)> = Vec::new();
    for out in outs {
        let b = &out.binding;
        if !b.push.is_empty() || !b.banks.is_empty() || !b.buffers.is_empty() || !b.bda.is_empty() {
            return Err(format!("lifted module needs push {:?} banks {:?} buffers {:?} bda {:?}", b.push, b.banks, b.buffers, b.bda));
        }
        for img in &b.images {
            if img.kind != ImageKind::Sampled {
                return Err(format!("image binding {} is {:?}", img.binding, img.kind));
            }
            let view = match img.dim {
                ImageDim::D2 => View::D2,
                ImageDim::Cube => View::Cube,
                ImageDim::CubeArray => View::CubeArray,
                ImageDim::D2Array => View::D2Array,
                d => return Err(format!("image dimension {d:?}")),
            };
            let (first, _) = at(img.source)?;
            let mut texs = Vec::new();
            for k in 0..img.count.max(1) {
                match layout.iter().find(|(o, _)| *o == first + k * img.stride) {
                    Some((_, Slot::Image(t, _))) => texs.push(*t),
                    _ => return Err(format!("image binding {} element {k} is not an image", img.binding)),
                }
            }
            push_binding(&mut set, img.binding, Desc::Sampled(texs, view))?;
        }
        for s in &b.samplers {
            if s.count > 1 || at(s.source)?.1 != Slot::Sampler {
                return Err(format!("sampler binding {} does not resolve to the sampler", s.binding));
            }
            push_binding(&mut set, s.binding, Desc::Sampler)?;
        }
    }
    Ok(set)
}

fn push_binding(set: &mut Vec<(u32, Desc)>, binding: u32, d: Desc) -> Result<(), String> {
    match set.iter().find(|(b, _)| *b == binding) {
        Some((_, old)) if *old == d => Ok(()),
        Some((_, old)) => Err(format!("binding {binding} is both {old:?} and {d:?}")),
        None => {
            set.push((binding, d));
            Ok(())
        }
    }
}

fn compare(golden: &[u32], got: &[u32]) -> Verdict {
    if golden.len() != got.len() {
        return Verdict::Error(format!("{} pixels, golden {}", got.len(), golden.len()));
    }
    let (mut n, mut worst) = (0usize, 0u8);
    for (a, b) in golden.iter().zip(got) {
        if a != b {
            n += 1;
            for (x, y) in a.to_le_bytes().iter().zip(b.to_le_bytes()) {
                worst = worst.max(x.abs_diff(y));
            }
        }
    }
    if n == 0 { Verdict::Exact } else { Verdict::Diff(n, worst) }
}

/// Lifts both stages for `ctx`, draws them and compares with the golden.
fn run_target(ctx: &Ctx, run: &CaseRun, reps: u32, measure: bool, dir: &Path, tag: &str) -> ([StageLift; 2], Verdict) {
    let stage_tag = |i: usize| format!("{}.{}.{tag}", run.case.name, ["vs", "ps"][i]);
    let lifts = [0, 1].map(|i| lift_stage(&run.stages[i], ctx, reps, measure, dir, &stage_tag(i)));
    let verdict = (|| -> Result<Verdict, String> {
        let mut outs = Vec::new();
        for (l, st) in lifts.iter().zip(["vs", "ps"]) {
            match &l.lifted {
                Err(e) => return Err(format!("{st} LIFT-ERROR({e})")),
                Ok(_) if !l.val.is_empty() => return Err(format!("{st} SPIRV-VAL({})", l.val.join("; "))),
                Ok(o) => outs.push(o),
            }
        }
        let set = lifted_set(&(run.case.set)(), [outs[0], outs[1]])?;
        let out = ctx.draw(&Draw { vs: &outs[0].spirv, fs: &outs[1].spirv, vertices: run.case.vertices, set: &set, reps: 3 }).map_err(|e| format!("RUN-ERROR({e})"))?;
        if !out.stable {
            return Err("pixels differ between repetitions".into());
        }
        if let Some(d) = std::env::var_os("BISCUIT_ORACLE_PIXELS") {
            let bytes: Vec<u8> = out.pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
            let _ = std::fs::write(Path::new(&d).join(format!("{}.{tag}.rgba", run.case.name)), bytes);
        }
        Ok(compare(&run.golden, &out.pixels))
    })();
    (lifts, verdict.unwrap_or_else(Verdict::Error))
}

/// Compares the `biscuit-isa` text of `code` with `llvm-objdump -d --mcpu=gfx1030` over the driver's ELF (check 2).
fn isa_text_check(elf_path: &Path, code: &[u32], wave: MaskWidth) -> Result<(usize, usize), String> {
    let objdump = tool("LLVM_OBJDUMP", "llvm-objdump");
    let (ok, text) = capture(&objdump, &["-d", "--mcpu=gfx1030", &elf_path.to_string_lossy()]).map_err(|_| "llvm-objdump not found".to_owned())?;
    if !ok {
        return Err(format!("llvm-objdump failed: {}", text.lines().next().unwrap_or("")));
    }
    let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let theirs: Vec<String> = text
        .lines()
        .filter_map(|l| l.split_once("//").map(|(i, _)| norm(i)))
        .filter(|l| !l.is_empty() && !l.ends_with(':'))
        .collect();
    let ours = decode_all(&Gfx1030 { wave }, code).map_err(|e| format!("decode: {e}"))?;
    let mut bad = 0;
    for (k, inst) in ours.iter().enumerate() {
        let mine = norm(&inst.display(wave).to_string());
        if theirs.get(k) != Some(&mine) {
            if bad < 4 {
                println!("    isa text #{k}: biscuit `{mine}`, llvm-objdump `{}`", theirs.get(k).map_or("<missing>", String::as_str));
            }
            bad += 1;
        }
    }
    Ok((ours.len(), bad + theirs.len().saturating_sub(ours.len())))
}

/// Both stages' code (each sliced at its entry symbol: the image holds the whole pipeline) and base lift
/// configurations, from the driver's VS and PS pipeline ELFs (`VK_AMD_shader_info`). Pure: `oracle l1` rebuilds the
/// same inputs from the dumped files in a second process.
pub(crate) fn stages_from_elfs(case: &GfxCase, elfs: [&[u8]; 2]) -> Result<[StageCode; 2], String> {
    let mut codes = Vec::new();
    let mut meta = None;
    for (bin, entry) in elfs.into_iter().zip(["_amdgpu_gs_main", "_amdgpu_ps_main"]) {
        let secs = elf::sections(bin).ok_or("shader binary is not ELF64")?;
        let find = |n: &str| secs.iter().find(|(s, _)| s == n).map(|(_, d)| *d);
        let text = find(".text").ok_or("no .text")?;
        let (at, size) = elf::symbol(bin, entry).ok_or(format!("no {entry} symbol"))?;
        let (at, size) = (at as usize, size as usize);
        let end = if size == 0 { text.len() } else { (at + size).min(text.len()) };
        codes.push(corpus::words(text.get(at..end).ok_or(format!("{entry} lies outside .text"))?));
        if meta.is_none() {
            meta = Some(pal::graphics_meta(find(".note").ok_or("no .note")?).ok_or("no PAL graphics metadata")?);
        }
    }
    let meta = meta.ok_or("no metadata")?;
    let set = (case.set)();
    let [vc, pc] = stage_configs(&meta, native_tables(&set), !set.is_empty())?;
    let mut codes = codes.into_iter();
    let mut next = || codes.next().ok_or("stage code");
    Ok([StageCode { code: next()?, cfg: vc }, StageCode { code: next()?, cfg: pc }])
}

/// Dumped pipeline ELF of one stage (`vs` or `ps`) of a case.
pub(crate) fn elf_path(dir: &Path, case: &str, st: &str) -> PathBuf {
    dir.join(format!("{case}.{st}.amd.elf"))
}

/// Native draw on the iGPU: golden pixels, both stages' code and configs, and the planted fault if requested.
fn native(ctx: &Ctx, case: &'static GfxCase, dir: &Path, plant: bool) -> CaseRun {
    let mut run = CaseRun { case, error: None, stages: Vec::new(), golden: Vec::new(), plant: None, isa_check: String::new(), targets: [None, None] };
    let r = (|| -> Res<()> {
        let src = |file: String| source(&file).ok_or(format!("no corpus file {file}"));
        let vs = corpus::compile_stage(dir, &format!("{}.{}", case.name, case.vs), src(format!("{}.vert", case.vs))?, "", "vert")?;
        let fs = corpus::compile_stage(dir, &format!("{}.{}", case.name, case.fs), src(format!("{}.frag", case.fs))?, "", "frag")?;
        let set = (case.set)();
        let out = ctx.draw(&Draw { vs: &vs, fs: &fs, vertices: case.vertices, set: &set, reps: 3 })?;
        if !out.stable {
            return Err("native pixels differ between repetitions".into());
        }
        let [Some(vs_isa), Some(ps_isa)] = &out.isa else { return Err("no VK_AMD_shader_info binaries for VS and PS".into()) };
        for (isa, st) in [(vs_isa, "vs"), (ps_isa, "ps")] {
            std::fs::write(dir.join(format!("{}.{st}.amd.s", case.name)), &isa.disasm)?;
            std::fs::write(elf_path(dir, case.name, st), &isa.binary)?;
        }
        let mut stages = stages_from_elfs(case, [&vs_isa.binary, &ps_isa.binary])?;
        let checks: Vec<String> = stages
            .iter()
            .zip(["vs", "ps"])
            .map(|(s, st)| match isa_text_check(&elf_path(dir, case.name, st), &s.code, s.cfg.wave) {
                Ok((n, 0)) => format!("{st} {n} insts 0 mismatches"),
                Ok((n, bad)) => format!("{st} {n} insts {bad} MISMATCHES"),
                Err(e) => format!("{st} skipped ({e})"),
            })
            .collect();
        if plant {
            // A case whose stages have no two same-class exports has nothing to plant (reported n/a).
            run.plant = stages
                .iter_mut()
                .zip(["vs", "ps"])
                .find_map(|(s, st)| plant_swapped_export(&mut s.code, s.cfg.wave).map(|p| format!("{st}: {p}")));
        }
        run.stages = stages.into();
        run.isa_check = checks.join(", ");
        run.golden = out.pixels;
        Ok(())
    })();
    if let Err(e) = r {
        run.error = Some(e.to_string());
    }
    run
}

/// Native extraction for `oracle l1`: draws every case on the iGPU, leaving both stages' pipeline ELFs in `dir`.
pub(crate) fn dump_for_l1(ctx: &Ctx, dir: &Path) -> Result<(), String> {
    for case in &CASES {
        if let Some(e) = native(ctx, case, dir, false).error {
            return Err(format!("{}: {e}", case.name));
        }
    }
    Ok(())
}

/// `oracle gfx-diff`.
pub fn gfx_diff(args: &[String]) -> Res<bool> {
    let device = opt(args, "--device").unwrap_or("both");
    if !matches!(device, "amd" | "rtx" | "both") {
        return Err(format!("--device must be amd, rtx or both, got `{device}`").into());
    }
    if args.iter().any(|a| a == "--validate") && std::env::var_os("BISCUIT_ORACLE_VALIDATING").is_none() {
        return validated(args, if device == "amd" { 1 } else { 2 });
    }
    let bench = args.iter().any(|a| a == "--bench");
    let reps = if bench { 200 } else { 1 };
    let plant = args.iter().any(|a| a == "--plant-swapped-export");
    let measure = args.iter().any(|a| a == "--spirv-opt");
    let only = opt(args, "--only");
    let dir = match opt(args, "--dump-dir") {
        Some(d) => PathBuf::from(d),
        None => corpus::scratch()?,
    };
    std::fs::create_dir_all(&dir)?;
    let mut runs = Vec::new();
    {
        let amd = gpu::open(corpus::parse_uuid(AMD_IGPU)?)?;
        let g = amd.caps.gfx;
        println!("phase 1: {} (float16={} float16_controls={} nonuniform={} cube_array={} amd_shader_info={})", amd.name, g.float16, g.float16_controls, g.nonuniform, g.cube_array, amd.caps.amd_info);
        for case in CASES.iter().filter(|c| only.is_none_or(|o| c.name.contains(o))) {
            runs.push(native(&amd, case, &dir, plant));
        }
        if device != "rtx" {
            for run in runs.iter_mut().filter(|r| r.error.is_none() && (!plant || r.plant.is_some())) {
                run.targets[0] = Some(run_target(&amd, run, reps, measure, &dir, "amd"));
            }
        }
    }
    if device != "amd" {
        let nv = gpu::open(corpus::parse_uuid(RTX)?)?;
        let g = nv.caps.gfx;
        println!("phase 2: {} (float16={} float16_controls={} nonuniform={} cube_array={})", nv.name, g.float16, g.float16_controls, g.nonuniform, g.cube_array);
        for run in runs.iter_mut().filter(|r| r.error.is_none() && (!plant || r.plant.is_some())) {
            run.targets[1] = Some(run_target(&nv, run, reps, measure, &dir, "nv"));
        }
    }
    report(&runs, plant, bench, measure)
}

fn report(runs: &[CaseRun], plant: bool, bench: bool, measure: bool) -> Res<bool> {
    println!("case           dwords vs/ps | golden fnv1a64 covered | target  lift_us vs p50/p99  ps p50/p99  spv vs/ps | result");
    let mut failed = 0;
    let mut planted = 0;
    let mut lat = [Vec::new(), Vec::new()];
    let (mut c1, mut c1_lat): ([Vec<OptRow>; 2], [Vec<f64>; 2]) = Default::default();
    for r in runs {
        if let Some(e) = &r.error {
            println!("{:<14} ERROR {e}", r.case.name);
            failed += 1;
            continue;
        }
        let covered = r.golden.iter().filter(|&&p| p != 0).count();
        println!(
            "{:<14} {:>5}/{:<5} | {:#018x} {:>4}/{} | tol={:?} isa-text: {}",
            r.case.name,
            r.stages[0].code.len(),
            r.stages[1].code.len(),
            corpus::fnv1a64(&r.golden),
            covered,
            SIZE * SIZE,
            r.case.tol,
            r.isa_check
        );
        match &r.plant {
            Some(p) => println!("{:<29}planted: {p}", ""),
            None if plant => println!("{:<29}planted: n/a (no two same-class exp targets)", ""),
            None => {}
        }
        for (i, t) in r.targets.iter().enumerate() {
            let Some((lifts, v)) = t else { continue };
            for (s, l) in lifts.iter().enumerate() {
                lat[s].push(l.lat.1);
                c1_lat[i].push(l.lat.0);
                let name = format!("{}.{}", r.case.name, ["vs", "ps"][s]);
                match (&l.lifted, &l.opt) {
                    (Ok(o), Some(Ok(w))) => c1[i].push((name, o.spirv.len(), *w)),
                    (_, Some(Err(e))) => println!("{:<29}spirv-opt {name}: {e}", ""),
                    _ => {}
                }
            }
            let ok = match (plant, v) {
                (true, Verdict::Diff(..)) => {
                    planted += 1;
                    true
                }
                (true, _) => false,
                (false, Verdict::Exact) => true,
                (false, Verdict::Diff(_, d)) => i == 1 && r.case.tol == Tol::Lsb1 && *d <= 1,
                (false, Verdict::Error(_)) => false,
            };
            failed += usize::from(!ok);
            let words = |k: usize| lifts[k].lifted.as_ref().map_or(0, |o| o.spirv.len());
            let res = match v {
                Verdict::Exact => "exact (0 pixels differ)".to_owned(),
                Verdict::Diff(n, d) => format!("{} {n} pixels differ, max channel delta {d}", if ok && !plant { "within-1-LSB" } else if plant { "DETECTED" } else { "MISMATCH" }),
                Verdict::Error(e) => format!("ERROR {e}"),
            };
            let res = if plant && matches!(v, Verdict::Exact) { "NOT DETECTED (exact)".to_owned() } else { res };
            println!(
                "{:<29}| {:<7} {:>7.1}/{:<7.1} {:>7.1}/{:<7.1} {:>5}/{:<5} | {res}",
                "",
                ["amd", "rtx5070"][i],
                lifts[0].lat.0,
                lifts[0].lat.1,
                lifts[1].lat.0,
                lifts[1].lat.1,
                words(0),
                words(1)
            );
        }
    }
    let max = |v: &[f64]| v.iter().copied().fold(0.0f64, f64::max);
    if measure {
        for (i, t) in ["amd", "rtx5070"].iter().enumerate() {
            c1_summary(t, &c1[i], std::mem::take(&mut c1_lat[i]));
        }
    }
    if bench {
        let build = if cfg!(debug_assertions) { "debug build: budgets apply to release" } else { "release" };
        let over = lat.iter().any(|l| max(l) > 2000.0);
        println!("bench ({build}): cold lift n=200 worst p99 vs={:.1}us ps={:.1}us (budget 2000us) {}", max(&lat[0]), max(&lat[1]), if over { "OVER BUDGET" } else { "ok" });
        if over && !cfg!(debug_assertions) {
            failed += 1;
        }
    }
    if plant {
        let n = runs.iter().filter(|r| r.plant.is_some()).count();
        println!("summary: plant-swapped-export planted cases={n} detected={planted} failed={failed}");
        return Ok(failed == 0 && planted > 0);
    }
    println!("summary: cases={} failed={failed}", runs.len());
    Ok(failed == 0)
}

#[cfg(test)]
mod tests {
    use super::{Desc, Slot, T_BYTES, Tex, View, native_layout, plant_swapped_export, ps_vgprs};
    use biscuit_lift::{BaryMode, VgprSource};

    #[test]
    fn layout_packs_bindings_in_order() {
        let set = vec![(1, Desc::Sampler), (0, Desc::Sampled(vec![Tex::Array(0), Tex::Array(1)], View::D2))];
        let l = native_layout(&set);
        assert_eq!(l, vec![(0, Slot::Image(Tex::Array(0), View::D2)), (T_BYTES, Slot::Image(Tex::Array(1), View::D2)), (2 * T_BYTES, Slot::Sampler)]);
    }

    #[test]
    fn ps_vgprs_follow_input_addr() {
        // persp_center (v0, v1), pos_x (v2), pos_y (v3).
        let v = ps_vgprs(0b11_0000_0010);
        let src: Vec<_> = v.iter().map(|b| (b.vgpr, b.source)).collect();
        assert_eq!(
            src,
            vec![
                (0, VgprSource::Bary { mode: BaryMode::PerspCenter, axis: 0 }),
                (1, VgprSource::Bary { mode: BaryMode::PerspCenter, axis: 1 }),
                (2, VgprSource::FragCoord { axis: 0 }),
                (3, VgprSource::FragCoord { axis: 1 }),
            ]
        );
    }

    #[test]
    fn plants_param_swap() {
        // exp param0 v10, v9, v8, v1 ; exp param1 v7, off, off, off ; s_endpgm
        let mut code = vec![0xf800_020f, 0x0108_090a, 0xf800_0211, 0x0000_0007, 0xbf81_0000];
        assert!(plant_swapped_export(&mut code, biscuit_isa::MaskWidth::Wave32).is_some());
        assert_eq!(code[0], 0xf800_021f);
        assert_eq!(code[2], 0xf800_0201);
    }
}
