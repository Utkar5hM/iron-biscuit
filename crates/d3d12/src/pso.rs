//! Root signatures and pipeline states (spec 19 C5, G1, G2).
//!
//! `Create*PipelineState` checks the container framing, the root signature and the fixed-function state on the
//! caller, then enqueues a deferred request: the compiler worker lifts each stage through the L1 cache, maps the
//! lifted bindings onto the root layout (renumbering the SPIR-V `Binding` decorations so stages agree), publishes
//! what the pipeline reads for the recorder, and compiles. The call blocks its thread until the pipeline is ready or
//! failed, the PC contract (spec 21 R5): a failed compile is returned there, and recording never sees a pending
//! pipeline. Creations from several threads still compile in parallel on the workers.
//!
//! Struct layouts **[A]\*** from `d3d12.h` v1.619.5 (x64): `D3D12_GRAPHICS_PIPELINE_STATE_DESC` 656 bytes,
//! `D3D12_COMPUTE_PIPELINE_STATE_DESC` 56; enum values from the same header.

use crate::com::{Com, E_INVALIDARG, Guid, Hresult, IID_PAGEABLE, IID_PIPELINE_STATE, IID_ROOT_SIGNATURE, Interface, child_iids};
use crate::container::{self, Ibs0, SgprRoot, ShaderStage};
use crate::rootsig::{self, VERTEX_SLOTS};
use crate::rt::{Descriptors, Runtime, format, is_depth};
use ash::vk;
use biscuit_gpu::heap::root::{RangeKind, RootBackend, RootLayout, RootParam, RootSlot};
use biscuit_gpu::pipeline::{DeferredDesc, Stages};
use biscuit_gpu::{BlendState, DescBinding, DescKind, DescSource, GraphicsDesc, PipelineId, PipelineState, ShaderId, StageBindings};
use biscuit_lift::{
    ConstantPath, DescSource as LiftSource, ImageDim, ImageKind, L1Cache, LiftConfig, LiftOutput, PushLayout, SgprSource, ShaderKey, Stage, UserSgprBinding,
};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

/// A decoded root signature, shared by the pipelines and lists that use it.
pub struct RootData {
    /// Guest parameters.
    pub params: Vec<RootParam>,
    /// Layout of the guest parameters plus the vertex slots.
    pub layout: RootLayout,
}

impl RootData {
    /// Guest parameter count.
    pub fn guest(&self) -> u32 {
        self.params.len() as u32
    }
}

/// `ID3D12RootSignature`.
pub struct RootSig {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// Its data.
    pub data: Arc<RootData>,
}

impl Interface for RootSig {
    const NAME: &'static str = "ID3D12RootSignature";
    const TRAP: usize = 8;
    const IIDS: &'static [Guid] = child_iids!(IID_ROOT_SIGNATURE);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        crate::com::build::<Self, 8>(&V, 8, &[])
    }
}

/// `CreateRootSignature` body.
pub fn create_root(rt: &Arc<Runtime>, blob: &[u8]) -> Result<*mut c_void, Hresult> {
    let params = rootsig::decode(blob).map_err(|_| E_INVALIDARG)?;
    let layout = RootLayout::new(&rootsig::with_vertex_slots(&params), rt.cfg.backend, rt.max_push).map_err(|_| E_INVALIDARG)?;
    Ok(Com::create(RootSig { rt: rt.clone(), data: Arc::new(RootData { params, layout }) }))
}

/// A descriptor one pipeline stage reads, resolved per draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsedDesc {
    /// Root parameter.
    pub param: u32,
    /// Table offset.
    pub offset: u32,
    /// Host binding kind.
    pub kind: DescKind,
    /// Set-0 binding (push backend).
    pub binding: u32,
    /// Push index offset (heap backend).
    pub push_offset: Option<u32>,
    /// The image a stage declares here is 3D (false for 2D images and non-images).
    pub volume: bool,
}

/// A root CBV one pipeline reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsedCbv {
    /// Root parameter.
    pub param: u32,
    /// Written through its device address.
    pub write: bool,
    /// Declared block bytes (the range a draw tracks and must find in one placement).
    pub bytes: u32,
}

/// What a pipeline reads, published by its compile job before the compile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Used {
    /// Descriptors (deduplicated by parameter and offset).
    pub descs: Vec<UsedDesc>,
    /// Root CBVs read.
    pub cbvs: Vec<UsedCbv>,
    /// Vertex buffer slots read.
    pub vbs: Vec<u32>,
}

/// `ID3D12PipelineState`.
pub struct Pso {
    /// The runtime.
    pub rt: Arc<Runtime>,
    /// The compiler request.
    pub id: PipelineId,
    /// A compute pipeline.
    pub compute: bool,
    /// Its root signature.
    pub root: Arc<RootData>,
    /// What it reads (set by the job before the compile finishes).
    pub used: Arc<OnceLock<Used>>,
    /// Graphics: the list topology `IASetPrimitiveTopology` must name (`D3D_PRIMITIVE_TOPOLOGY`).
    pub topology: u32,
    /// Graphics: the attachment formats the bound targets must match.
    pub targets: Targets,
}

/// Attachment formats of a graphics pipeline (dynamic rendering needs the bound views to match exactly).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Targets {
    /// Color formats `0..n`.
    pub colors: [vk::Format; 8],
    /// Color target count.
    pub n: usize,
    /// Depth format (`UNDEFINED`: no depth target).
    pub depth: vk::Format,
}

impl Interface for Pso {
    const NAME: &'static str = "ID3D12PipelineState";
    const TRAP: usize = 7;
    // `ID3D12PipelineState : ID3D12Pageable` [A]* PC.
    const IIDS: &'static [Guid] = child_iids!(IID_PAGEABLE, IID_PIPELINE_STATE);
    fn vtable() -> &'static [usize] {
        static V: OnceLock<Box<[usize]>> = OnceLock::new();
        crate::com::build::<Self, 7>(&V, 9, &[])
    }
}

/// `D3D12_SHADER_BYTECODE`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Bytecode {
    /// Blob.
    pub ptr: *const u8,
    /// Bytes.
    pub len: usize,
}

impl Bytecode {
    fn bytes(&self) -> Option<&[u8]> {
        // SAFETY: the guest passes a readable blob of `len` bytes (D3D12 contract).
        (!self.ptr.is_null() && self.len != 0).then(|| unsafe { std::slice::from_raw_parts(self.ptr, self.len) })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StreamOut {
    decl: *const c_void,
    entries: u32,
    strides: *const u32,
    num_strides: u32,
    rasterized: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RtBlend {
    enable: i32,
    logic: i32,
    src: u32,
    dst: u32,
    op: u32,
    src_a: u32,
    dst_a: u32,
    op_a: u32,
    logic_op: u32,
    mask: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Blend {
    alpha_to_coverage: i32,
    independent: i32,
    rt: [RtBlend; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Raster {
    fill: u32,
    cull: u32,
    front_ccw: i32,
    bias: i32,
    bias_clamp: f32,
    slope: f32,
    clip: i32,
    msaa: i32,
    aa_lines: i32,
    forced_samples: u32,
    conservative: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StencilOp {
    fail: u32,
    depth_fail: u32,
    pass: u32,
    func: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Depth {
    enable: i32,
    write: u32,
    func: u32,
    stencil: i32,
    read_mask: u8,
    write_mask: u8,
    front: StencilOp,
    back: StencilOp,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Cached {
    ptr: *const c_void,
    len: usize,
}

/// `D3D12_INPUT_LAYOUT_DESC`: `{pInputElementDescs, NumElements}` (16 bytes, x64).
#[repr(C)]
#[derive(Clone, Copy)]
struct InputLayout {
    elements: *const c_void,
    count: u32,
}

/// `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
#[repr(C)]
pub struct GraphicsPsoDesc {
    root: *mut c_void,
    vs: Bytecode,
    ps: Bytecode,
    ds: Bytecode,
    hs: Bytecode,
    gs: Bytecode,
    stream_out: StreamOut,
    blend: Blend,
    sample_mask: u32,
    raster: Raster,
    depth: Depth,
    input: InputLayout,
    strip_cut: u32,
    topology_type: u32,
    num_rts: u32,
    rtv_formats: [u32; 8],
    dsv_format: u32,
    samples: [u32; 2],
    node_mask: u32,
    cached: Cached,
    flags: u32,
}

/// `D3D12_COMPUTE_PIPELINE_STATE_DESC`.
#[repr(C)]
pub struct ComputePsoDesc {
    root: *mut c_void,
    cs: Bytecode,
    node_mask: u32,
    cached: Cached,
    flags: u32,
}

const _: () = assert!(size_of::<GraphicsPsoDesc>() == 656 && size_of::<ComputePsoDesc>() == 56 && size_of::<Blend>() == 328 && size_of::<InputLayout>() == 16);

fn blend_factor(b: u32) -> Option<vk::BlendFactor> {
    use vk::BlendFactor as F;
    Some(match b {
        1 => F::ZERO,
        2 => F::ONE,
        3 => F::SRC_COLOR,
        4 => F::ONE_MINUS_SRC_COLOR,
        5 => F::SRC_ALPHA,
        6 => F::ONE_MINUS_SRC_ALPHA,
        7 => F::DST_ALPHA,
        8 => F::ONE_MINUS_DST_ALPHA,
        9 => F::DST_COLOR,
        10 => F::ONE_MINUS_DST_COLOR,
        11 => F::SRC_ALPHA_SATURATE,
        _ => return None,
    })
}

fn blend_op(b: u32) -> Option<vk::BlendOp> {
    use vk::BlendOp as O;
    Some(match b {
        1 => O::ADD,
        2 => O::SUBTRACT,
        3 => O::REVERSE_SUBTRACT,
        4 => O::MIN,
        5 => O::MAX,
        _ => return None,
    })
}

fn compare(f: u32) -> Option<vk::CompareOp> {
    (1..=8).contains(&f).then(|| vk::CompareOp::from_raw(f as i32 - 1))
}

fn blend_state(b: &RtBlend) -> Option<BlendState> {
    if b.logic != 0 {
        return None;
    }
    Some(BlendState {
        enable: b.enable != 0,
        src_color: blend_factor(b.src)?,
        dst_color: blend_factor(b.dst)?,
        color_op: blend_op(b.op)?,
        src_alpha: blend_factor(b.src_a)?,
        dst_alpha: blend_factor(b.dst_a)?,
        alpha_op: blend_op(b.op_a)?,
        write_mask: vk::ColorComponentFlags::from_raw(u32::from(b.mask & 0xF)),
    })
}

/// The fixed-function part of a graphics description (shaders and bindings come from the job), the list topology
/// it draws, and its attachment formats.
///
/// Refused: an input layout (shaders fetch vertices through the vertex-slot addresses; the PC input assembler is not
/// implemented) and any depth bias (the host pipeline has no bias state; a nonzero bias would be silently dropped).
fn fixed(d: &GraphicsPsoDesc) -> Option<(GraphicsDesc, u32, Targets)> {
    let none = |b: &Bytecode| b.ptr.is_null() || b.len == 0;
    let (r, z) = (&d.raster, &d.depth);
    if !(none(&d.ds) && none(&d.hs) && none(&d.gs)) || !d.stream_out.decl.is_null() || d.blend.alpha_to_coverage != 0 {
        return None;
    }
    if d.input.count != 0 || r.bias != 0 || r.bias_clamp != 0.0 || r.slope != 0.0 {
        return None;
    }
    if r.fill != 3 || r.clip == 0 || r.conservative != 0 || r.forced_samples != 0 || z.stencil != 0 || d.samples != [1, 0] || d.sample_mask & 1 == 0 {
        return None;
    }
    let (topology, list) = match d.topology_type {
        1 => (vk::PrimitiveTopology::POINT_LIST, 1),
        2 => (vk::PrimitiveTopology::LINE_LIST, 2),
        3 => (vk::PrimitiveTopology::TRIANGLE_LIST, 4),
        _ => return None,
    };
    let mut g = GraphicsDesc::new(ShaderId::default(), ShaderId::default());
    g.topology = topology;
    g.cull = match r.cull {
        1 => vk::CullModeFlags::NONE,
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        _ => return None,
    };
    // The viewport is flipped (negative height), which keeps the guest's winding.
    g.front_face = if r.front_ccw != 0 { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE };
    if d.num_rts > 8 {
        return None;
    }
    for i in 0..d.num_rts as usize {
        let b = if d.blend.independent != 0 { &d.blend.rt[i] } else { &d.blend.rt[0] };
        g = g.color(format(d.rtv_formats[i]).filter(|f| !is_depth(*f))?, blend_state(b)?);
    }
    if d.dsv_format != 0 {
        g.depth_format = format(d.dsv_format).filter(|f| is_depth(*f))?;
        g.depth_test = z.enable != 0;
        g.depth_write = z.enable != 0 && z.write == 1;
        g.depth_compare = compare(z.func)?;
    } else if z.enable != 0 {
        return None;
    }
    let mut t = Targets { n: g.color_formats.len(), depth: g.depth_format, ..Targets::default() };
    t.colors[..t.n].copy_from_slice(&g.color_formats);
    Some((g, list, t))
}

/// The lift configuration of one stage against `root`.
fn lift_cfg(rt: &Runtime, s: &Ibs0, root: &RootData) -> Option<LiftConfig> {
    let stage = match s.stage {
        ShaderStage::Compute => Stage::Compute,
        ShaderStage::Vertex => Stage::Vertex,
        ShaderStage::Pixel => Stage::Fragment,
    };
    let guest = root.guest();
    let mut abi = s.abi.clone();
    for &(sgpr, src) in &s.sgprs {
        let source = match src {
            SgprRoot::Param { param, dword } => match root.params.get(param as usize)? {
                RootParam::Table(_) | RootParam::Cbv if dword == 0 => SgprSource::BankAddress { bank: param },
                RootParam::Constants { dwords } if dword < *dwords => match root.layout.entry(param, 0)?.slot {
                    RootSlot::Constants { push_offset, .. } => SgprSource::Push { offset: push_offset + 4 * dword },
                    _ => return None,
                },
                _ => return None,
            },
            SgprRoot::WorkgroupId(axis) => SgprSource::WorkgroupId { axis },
            SgprRoot::Const(c) => SgprSource::Const(c),
            SgprRoot::VertexBuffer(slot) if slot < VERTEX_SLOTS => SgprSource::BankAddress { bank: guest + slot },
            SgprRoot::VertexBuffer(_) => return None,
        };
        abi.sgprs.push(UserSgprBinding { sgpr, source });
    }
    let push = PushLayout { path: ConstantPath::Bda, constant_offset: root.layout.cbv_base(), bda_stride: 8, max_bytes: rt.max_push, ..PushLayout::default() };
    let image_types = s.image_types.iter().map(|&(p, k, t)| (LiftSource::Bank { bank: p, offset: k * 32 }, t)).collect();
    Some(LiftConfig {
        stage,
        wave: s.wave,
        strategy: match s.wave {
            biscuit_lift::MaskWidth::Wave32 => biscuit_lift::WaveStrategy::Native32,
            biscuit_lift::MaskWidth::Wave64 => biscuit_lift::WaveStrategy::Paired64,
        },
        float: s.float,
        host: rt.host_caps,
        push,
        abi,
        local_size: s.local_size,
        image_types,
        target: rt.target_caps,
        io: s.io.clone(),
        ..LiftConfig::default()
    })
}

/// Host strides of the resource and sampler heaps (heap backend; 0 on the push backend).
fn strides(rt: &Runtime) -> (u32, u32) {
    match &rt.desc {
        Descriptors::Heap(h) => {
            let s = |l: biscuit_frame::slots::SpaceLayout| l.size.next_multiple_of(l.align) as u32;
            (s(h.resource_layout()), s(h.sampler_layout()))
        }
        Descriptors::Push(_) => (0, 0),
    }
}

const BAD: biscuit_gpu::Error = biscuit_gpu::Error::Invalid("lifted shader reads outside its root signature (spec 19 C5)");
const NO_CBV_BYTES: biscuit_gpu::Error = biscuit_gpu::Error::Invalid("root CBV read with no declared block size (spec 19 D2)");

/// The root CBV block sizes the stages declare (the largest per parameter); each must name a root CBV parameter.
fn declared_cbvs(root: &RootData, stages: &[&Ibs0]) -> Result<Vec<(u32, u32)>, Hresult> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &(param, bytes) in stages.iter().flat_map(|s| &s.cbv_bytes) {
        if root.params.get(param as usize) != Some(&RootParam::Cbv) {
            return Err(E_INVALIDARG);
        }
        match out.iter_mut().find(|c| c.0 == param) {
            Some(c) => c.1 = c.1.max(bytes),
            None => out.push((param, bytes)),
        }
    }
    Ok(out)
}

/// Maps one lifted stage onto `root`: its bindings, the SPIR-V with renumbered bindings, and what it reads. `cbv` is
/// the declared root CBV block sizes; reading a root CBV without one is refused.
fn map_stage(
    out: &LiftOutput,
    root: &RootData,
    cbv: &[(u32, u32)],
    backend: RootBackend,
    strides: (u32, u32),
    used: &mut Used,
) -> biscuit_gpu::Result<(Vec<u32>, StageBindings)> {
    let b = &out.binding;
    let guest = root.guest();
    let mut renumber: Vec<(u32, u32)> = Vec::new();
    let mut bindings: Vec<DescBinding> = Vec::new();
    let mut add = |old: u32, src: LiftSource, count: u32, want: &[RangeKind], kind: DescKind, volume: bool, used: &mut Used| -> biscuit_gpu::Result<()> {
        let LiftSource::Bank { bank, offset } = src else { return Err(BAD) };
        if bank >= guest || offset % 32 != 0 || count != 1 {
            return Err(BAD);
        }
        let e = root.layout.entry(bank, offset / 32).ok_or(BAD)?;
        let RootSlot::Descriptor { kind: rk, binding, push_offset } = e.slot else { return Err(BAD) };
        if !want.contains(&rk) {
            return Err(BAD);
        }
        let source = match (backend, push_offset) {
            (RootBackend::Heap, Some(push_offset)) => {
                let stride = if kind == DescKind::Sampler { strides.1 } else { strides.0 };
                DescSource::PushIndex { heap_offset: 0, push_offset, stride }
            }
            (RootBackend::Push, None) => DescSource::Set,
            _ => return Err(BAD),
        };
        if let Some(prev) = bindings.iter().find(|d| d.binding == binding) {
            if prev.kind != kind {
                return Err(BAD);
            }
        } else {
            bindings.push(DescBinding { binding, kind, count: 1, source });
        }
        renumber.push((old, binding));
        let u = UsedDesc { param: bank, offset: offset / 32, kind, binding, push_offset, volume };
        match used.descs.iter().find(|d| d.param == u.param && d.offset == u.offset) {
            // Two stages reading one table entry must agree on what it holds.
            Some(prev) if prev.kind != kind || prev.volume != volume => return Err(BAD),
            Some(_) => {}
            None => used.descs.push(u),
        }
        Ok(())
    };
    for i in &b.images {
        let volume = match i.dim {
            ImageDim::D2 => false,
            ImageDim::D3 => true,
            _ => return Err(BAD),
        };
        let (want, kind): (&[RangeKind], _) = match i.kind {
            ImageKind::Sampled => (&[RangeKind::Srv], DescKind::SampledImage),
            ImageKind::Storage | ImageKind::StorageAtomic => (&[RangeKind::Uav], DescKind::StorageImage),
        };
        add(i.binding, i.source, i.count, want, kind, volume, used)?;
    }
    for s in &b.buffers {
        let want: &[RangeKind] = if s.writable || s.atomic { &[RangeKind::Uav] } else { &[RangeKind::Srv, RangeKind::Uav, RangeKind::Cbv] };
        add(s.binding, s.source, 1, want, DescKind::StorageBuffer, false, used)?;
    }
    for s in &b.samplers {
        add(s.binding, s.source, s.count, &[RangeKind::Sampler], DescKind::Sampler, false, used)?;
    }
    let bank_addr = |bank: u32, write: bool, used: &mut Used| -> biscuit_gpu::Result<()> {
        if bank < guest {
            if root.params.get(bank as usize) != Some(&RootParam::Cbv) {
                return Err(BAD);
            }
            let bytes = cbv.iter().find(|c| c.0 == bank).map(|c| c.1).ok_or(NO_CBV_BYTES)?;
            match used.cbvs.iter_mut().find(|c| c.param == bank) {
                Some(c) => c.write |= write,
                None => used.cbvs.push(UsedCbv { param: bank, write, bytes }),
            }
        } else if bank < guest + VERTEX_SLOTS && !write {
            if !used.vbs.contains(&(bank - guest)) {
                used.vbs.push(bank - guest);
            }
        } else {
            return Err(BAD);
        }
        Ok(())
    };
    for k in &b.banks {
        if k.binding.is_some() || k.push_offset != Some(root.layout.cbv_base() + 8 * k.bank) {
            return Err(BAD);
        }
        bank_addr(k.bank, false, used)?;
    }
    for r in &b.bda {
        let LiftSource::BankBase { bank } = r.source else { return Err(BAD) };
        bank_addr(bank, r.writable || r.atomic, used)?;
    }
    let spirv = renumber_bindings(&out.spirv, &renumber).ok_or(BAD)?;
    let push_bytes = root.layout.push_bytes();
    Ok((spirv, StageBindings { bindings, push_bytes, required_subgroup_size: b.required_subgroup_size }))
}

/// Rewrites every `OpDecorate <id> Binding <old>` (opcode 71, decoration 33, SPIR-V 1.6 §3 [A]) to its new number.
fn renumber_bindings(words: &[u32], map: &[(u32, u32)]) -> Option<Vec<u32>> {
    let mut out = words.to_vec();
    let mut at = 5;
    while at < out.len() {
        let (count, op) = ((out[at] >> 16) as usize, out[at] & 0xFFFF);
        if count == 0 || at + count > out.len() {
            return None;
        }
        if op == 71 && count == 4 && out[at + 2] == 33 {
            let old = out[at + 3];
            out[at + 3] = map.iter().find(|m| m.0 == old).map(|m| m.1)?;
        }
        at += count;
    }
    Some(out)
}

fn lift(l1: &L1Cache, s: &Ibs0, cfg: &LiftConfig) -> biscuit_gpu::Result<Arc<LiftOutput>> {
    l1.get_or_lift(&s.code, cfg).map(|(o, _)| o).map_err(|_| biscuit_gpu::Error::Invalid("lift failed"))
}

fn stage(blob: &Bytecode, want: ShaderStage) -> Result<Ibs0, Hresult> {
    let s = container::decode(blob.bytes().ok_or(E_INVALIDARG)?).map_err(|_| E_INVALIDARG)?;
    if s.stage != want { Err(E_INVALIDARG) } else { Ok(s) }
}

/// # Safety
/// `p` is null or a live `ID3D12RootSignature` of this frontend.
unsafe fn root_of(p: *mut c_void) -> Result<Arc<RootData>, Hresult> {
    // SAFETY: caller contract.
    unsafe { Com::<RootSig>::from(p) }.map(|r| r.body.data.clone()).ok_or(E_INVALIDARG)
}

/// `CreateGraphicsPipelineState` body.
///
/// # Safety
/// `d.root` is null or a live root signature; bytecode pointers are readable for their lengths.
pub unsafe fn create_graphics(rt: &Arc<Runtime>, d: &GraphicsPsoDesc) -> Result<*mut c_void, Hresult> {
    // SAFETY: caller contract.
    let root = unsafe { root_of(d.root) }?;
    let (vs, ps) = (stage(&d.vs, ShaderStage::Vertex)?, stage(&d.ps, ShaderStage::Pixel)?);
    let (g, topology, targets) = fixed(d).ok_or(E_INVALIDARG)?;
    let cbv = declared_cbvs(&root, &[&vs, &ps])?;
    let (vcfg, pcfg) = (lift_cfg(rt, &vs, &root).ok_or(E_INVALIDARG)?, lift_cfg(rt, &ps, &root).ok_or(E_INVALIDARG)?);
    let used = Arc::new(OnceLock::new());
    let (l1, r2, u2, backend, st) = (rt.l1.clone(), root.clone(), used.clone(), rt.cfg.backend, strides(rt));
    let job = Box::new(move || {
        // On an L1 miss the two stages lift independently: the pixel stage on a scoped thread while this worker lifts
        // the vertex stage, so a blocking create waits for the longer lift, not their sum (measured [M]: 0.8 + 1.1 ms
        // cold). A hit, or a refused thread, takes both inline.
        let key = ShaderKey::new(&ps.code, &pcfg);
        let pixel = || l1.lift_missed(&key, &ps.code, &pcfg).map_err(|_| biscuit_gpu::Error::Invalid("lift failed"));
        let (vo, po) = match l1.get(&key) {
            Some(hit) => (lift(&l1, &vs, &vcfg), Ok(hit)),
            None => std::thread::scope(|t| match std::thread::Builder::new().spawn_scoped(t, pixel) {
                Ok(h) => {
                    let vo = lift(&l1, &vs, &vcfg);
                    (vo, h.join().unwrap_or(Err(biscuit_gpu::Error::Invalid("lift panicked"))))
                }
                Err(_) => (lift(&l1, &vs, &vcfg), pixel()),
            }),
        };
        let (vo, po) = (vo?, po?);
        let mut u = Used::default();
        let (vs, vs_bindings) = map_stage(&vo, &r2, &cbv, backend, st, &mut u)?;
        let (fs, fs_bindings) = map_stage(&po, &r2, &cbv, backend, st, &mut u)?;
        check_push(backend, &vs_bindings, &fs_bindings)?;
        let _ = u2.set(u);
        Ok(Stages::Graphics { vs, fs, vs_bindings, fs_bindings })
    });
    let id = rt.compiler.request_deferred(job, DeferredDesc::Graphics(g)).map_err(|_| E_INVALIDARG)?;
    ready(rt, id)?;
    Ok(Com::create(Pso { rt: rt.clone(), id, compute: false, root, used, topology, targets }))
}

/// `CreateComputePipelineState` body.
///
/// # Safety
/// As [`create_graphics`].
pub unsafe fn create_compute(rt: &Arc<Runtime>, d: &ComputePsoDesc) -> Result<*mut c_void, Hresult> {
    // SAFETY: caller contract.
    let root = unsafe { root_of(d.root) }?;
    let cs = stage(&d.cs, ShaderStage::Compute)?;
    let cbv = declared_cbvs(&root, &[&cs])?;
    let cfg = lift_cfg(rt, &cs, &root).ok_or(E_INVALIDARG)?;
    let used = Arc::new(OnceLock::new());
    let (l1, r2, u2, backend, st) = (rt.l1.clone(), root.clone(), used.clone(), rt.cfg.backend, strides(rt));
    let job = Box::new(move || {
        let out = lift(&l1, &cs, &cfg)?;
        let mut u = Used::default();
        let (cs, bindings) = map_stage(&out, &r2, &cbv, backend, st, &mut u)?;
        check_push(backend, &bindings, &StageBindings::default())?;
        let _ = u2.set(u);
        Ok(Stages::Compute { cs, bindings })
    });
    let id = rt.compiler.request_deferred(job, DeferredDesc::Compute).map_err(|_| E_INVALIDARG)?;
    ready(rt, id)?;
    Ok(Com::create(Pso { rt: rt.clone(), id, compute: true, root, used, topology: 0, targets: Targets::default() }))
}

/// Blocks until `id` is built (spec 21 R5); a failed build is the creation's `E_INVALIDARG`.
fn ready(rt: &Runtime, id: PipelineId) -> Result<(), Hresult> {
    let from = std::time::Instant::now();
    let state = rt.compiler.wait(id);
    let ns = u64::try_from(from.elapsed().as_nanos()).unwrap_or(u64::MAX);
    rt.stats.create_pso_wait_ns.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    if matches!(state, PipelineState::Ready(_)) { Ok(()) } else { Err(E_INVALIDARG) }
}

/// Push backend: the pipeline's descriptors must fit one push (spec 19 G2: refused at creation otherwise).
fn check_push(backend: RootBackend, a: &StageBindings, b: &StageBindings) -> biscuit_gpu::Result<()> {
    if backend == RootBackend::Push {
        let mut n: Vec<u32> = a.bindings.iter().chain(&b.bindings).map(|d| d.binding).collect();
        n.sort_unstable();
        n.dedup();
        if n.len() > biscuit_gpu::heap::MAX_PUSH_WRITES {
            return Err(biscuit_gpu::Error::Invalid("more descriptors than one push carries"));
        }
    }
    Ok(())
}
