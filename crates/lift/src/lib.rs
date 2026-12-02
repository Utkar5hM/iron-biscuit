//! Shader lifter (Slice 3): machine code to structured SPIR-V plus a binding description (spec 10 §3–§6).
//!
//! Pipeline: decode (reachable offsets) → register-form IR → Braun SSA → ReadLaneElimination → resource discovery →
//! SSA destruction → structurisation (reducible recovery, irreducible dispatcher) → mandatory R1–R7 check → SSA →
//! float-mode policy → wave lowering (Native32 / Native64 / Paired64) → implicit-derivative uniformity check → SPIR-V
//! 1.6 emission.
//!
//! Must not depend on any runtime crate or on a console container format. Design: `docs/decisions/D4`, specs 01-02, 10.

#![forbid(unsafe_code)]

mod cfg;
mod check;
pub mod config;
mod denorm;
mod frontend;
pub mod ir;
mod lower;
mod passes;
mod scalarize;
mod spirv;
mod ssa;
mod structurize;
mod wave64;

pub use config::{
    BankBinding, BdaRange, BindingDesc, BufferBinding, ConstantPath, DescSource, EntryAbi, FloatMode, FloatModes,
    HostFloatCaps, ImageBinding, ImageDim, ImageKind, ImageSampledType, LiftConfig, LiftError, LiftOutput, MeshOutput,
    MeshTopology, PushField, PushLayout, SamplerBinding, SgprSource, Stage, UserSgprBinding, WINDOW_RECORD_BYTES,
    WaveStrategy,
};
pub use ir::Module;
pub use structurize::MAX_SCC_ENTRIES;

/// Live twinned-VGPR budget of a Paired64 shader (spec 10 §5).
pub const PAIRED_SHADOW_BUDGET: u32 = 128;

/// Runs the mandatory R1–R7 structure checker on already-structured IR (the same check every lift ends with).
pub fn check_structure(module: &Module) -> Result<(), LiftError> {
    check::check(&module.func)
}

/// Lifts gfx1030 machine code (`code[0]` is the entry) to SPIR-V.
pub fn lift_program(code: &[u32], config: &LiftConfig) -> Result<LiftOutput, LiftError> {
    compile_func(frontend::lift(code, config)?, config)
}

/// Compiles register-form (or SSA-form) IR to SPIR-V; the back half of [`lift_program`]. The caller's module is
/// borrowed, so its function is cloned once (the program image is shared, not copied).
pub fn compile_ir(module: &Module, config: &LiftConfig) -> Result<LiftOutput, LiftError> {
    compile_func(module.func.clone(), config)
}

fn compile_func(mut func: ir::Function, config: &LiftConfig) -> Result<LiftOutput, LiftError> {
    func.normalize();
    let paired = config.strategy == WaveStrategy::Paired64 && !config.stage.is_graphics();
    if paired {
        let live = ssa::peak_varying_vars(&func);
        if live > PAIRED_SHADOW_BUDGET {
            return Err(LiftError::ShadowBudget { live });
        }
    }
    ssa::construct(&mut func);
    if let Some(i) = ssa::undefined_branch(&func) {
        return Err(LiftError::ResourceUnresolved { offset: u32::try_from(i).unwrap_or(u32::MAX) });
    }
    passes::fold_pairs(&mut func);
    passes::read_lane_elimination(&mut func, config.wave.lanes())?;
    let res = passes::discover(&mut func, config)?;
    func.dce();
    ssa::destruct(&mut func);
    structurize::structurize(&mut func, paired)?;
    ssa::construct(&mut func);
    let float = denorm::apply(&mut func, config)?;
    wave64::lower(&mut func, config)?;
    structurize::check_derivatives(&func)?;
    let launch = wave64::launch(config)?;
    let spirv = spirv::emit(&func, config, &res, &float, &launch)?;
    let binding = BindingDesc {
        push: res.push.clone(),
        banks: res.banks.clone(),
        buffers: res.buffers.clone(),
        images: res.images.clone(),
        samplers: res.samplers.clone(),
        bda: res.bda.clone(),
        lds_bytes: config.abi.lds_bytes,
        local_size: launch.local_size,
        required_subgroup_size: launch.subgroup,
        full_subgroups: launch.full,
        float,
    };
    Ok(LiftOutput { spirv, binding })
}
