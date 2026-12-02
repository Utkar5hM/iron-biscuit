//! Fixture plumbing shared by the integration tests: a tiny IR scaffold and the external `spirv-val` oracle.

#![allow(dead_code)]

pub mod asm;

use biscuit_isa::MaskWidth;
use biscuit_lift::ir::{Builtin, Function, IntCmp, IrOp, Ty, Value, Var, VarKind};
use biscuit_lift::{EntryAbi, LiftConfig, LiftOutput, Module, Stage, WaveStrategy, compile_ir};
use std::error::Error;
use std::ffi::OsStr;
use std::io::ErrorKind;
use std::path::Path;
use std::process::Command;
use std::sync::Once;
use std::sync::atomic::{AtomicU32, Ordering};

/// Test result.
pub type R<T = ()> = Result<T, Box<dyn Error>>;

/// Structural SPIR-V check used when `spirv-val` is absent: magic number, a five-word header and instruction word
/// counts that tile the module exactly.
pub fn well_formed(words: &[u32]) -> bool {
    if words.first() != Some(&0x0723_0203) || words.len() < 5 {
        return false;
    }
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if len == 0 || i + len > words.len() {
            return false;
        }
        i += len;
    }
    i == words.len()
}

/// Runs `spirv-val --target-env vulkan1.3` and `vulkan1.4` (from `SPIRV_VAL`, else `PATH`) on `words`.
///
/// When the tool is not installed the module only gets the structural [`well_formed`] check and one stderr note, so a
/// clean Rust-only checkout passes; `BISCUIT_REQUIRE_SPIRV_VAL=1` (or `true`, CI lane 2) turns a missing tool into a
/// failure. The temporary `.spv` file is removed on every path.
pub fn validate(name: &str, words: &[u32]) -> R {
    static N: AtomicU32 = AtomicU32::new(0);
    static NOTE: Once = Once::new();
    let require =
        std::env::var("BISCUIT_REQUIRE_SPIRV_VAL").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let tool = std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into());
    let n = N.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("biscuit-lift-{}-{n}-{name}.spv", std::process::id()));
    std::fs::write(&path, words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
    let result = run_spirv_val(&tool, &path, name);
    let _ = std::fs::remove_file(&path);
    match result {
        Err(e) if e.kind() == ErrorKind::NotFound && !require => {
            if !well_formed(words) {
                return Err(format!("{name}: malformed SPIR-V (spirv-val not installed)").into());
            }
            NOTE.call_once(|| eprintln!("note: spirv-val not found; SPIR-V checked structurally only"));
            Ok(())
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            Err(format!("spirv-val not runnable ({e}) and BISCUIT_REQUIRE_SPIRV_VAL is set; set SPIRV_VAL or PATH").into())
        }
        Err(e) => Err(e.to_string().into()),
        Ok(()) => {
            eprintln!("spirv-val ok: {name}");
            Ok(())
        }
    }
}

/// Runs the validator for both target environments; a rejection is an `InvalidData` error carrying the tool output.
fn run_spirv_val(tool: &OsStr, path: &Path, name: &str) -> std::io::Result<()> {
    for env in ["vulkan1.3", "vulkan1.4"] {
        let out = Command::new(tool).args(["--target-env", env]).arg(path).output()?;
        if !out.status.success() {
            let msg = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            let what = format!("spirv-val ({env}) rejected {name}: {msg}");
            return Err(std::io::Error::new(ErrorKind::InvalidData, what));
        }
    }
    Ok(())
}

/// Compiles and validates.
pub fn lift_ok(name: &str, func: Function, cfg: &LiftConfig) -> R<LiftOutput> {
    let out = compile_ir(&Module { func }, cfg)?;
    validate(name, &out.spirv)?;
    Ok(out)
}

/// Compute config with 256 bytes of LDS.
pub fn cfg(wave64: bool, strategy: WaveStrategy, local: u32) -> LiftConfig {
    LiftConfig {
        stage: Stage::Compute,
        wave: if wave64 { MaskWidth::Wave64 } else { MaskWidth::Wave32 },
        strategy,
        abi: EntryAbi { lds_bytes: 256, ..EntryAbi::default() },
        local_size: [local, 1, 1],
        ..LiftConfig::default()
    }
}

/// Instructions of a module as `(opcode, operands)`.
pub fn ops(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let (len, op) = ((words[i] >> 16) as usize, (words[i] & 0xFFFF) as u16);
        if len == 0 || i + len > words.len() {
            break;
        }
        out.push((op, &words[i + 1..i + len]));
        i += len;
    }
    out
}

/// Number of instructions with `opcode`.
pub fn count(words: &[u32], opcode: u16) -> usize {
    ops(words).iter().filter(|(o, _)| *o == opcode).count()
}

/// True when `OpExecutionMode %main <mode>` is present.
pub fn has_mode(words: &[u32], mode: u32) -> bool {
    ops(words).iter().any(|(o, a)| *o == 16 && a.get(1) == Some(&mode))
}

/// True when `OpCapability <cap>` is declared.
pub fn has_cap(words: &[u32], cap: u32) -> bool {
    ops(words).iter().any(|(o, a)| *o == 17 && a.first() == Some(&cap))
}

/// Number of `OpDecorate <id> <deco>` instructions.
pub fn decorated(words: &[u32], deco: u32) -> usize {
    ops(words).iter().filter(|(o, a)| *o == 71 && a.get(1) == Some(&deco)).count()
}

/// True when a variable is decorated `BuiltIn <builtin>`.
pub fn has_builtin(words: &[u32], builtin: u32) -> bool {
    ops(words).iter().any(|(o, a)| *o == 71 && a.get(1) == Some(&11) && a.get(2) == Some(&builtin))
}

/// Register-form fixture scaffold: guest EXEC initialised from the launch mask in the entry block.
pub struct Fx {
    /// Function under construction.
    pub f: Function,
    /// EXEC.
    pub exec: Var,
    /// Mask type.
    pub mask: Ty,
    /// Integer type of the mask.
    pub mint: Ty,
}

impl Fx {
    /// New scaffold.
    pub fn new(wave64: bool) -> Self {
        let mut f = Function::new();
        let (mask, mint) = if wave64 { (Ty::Mask64, Ty::U64) } else { (Ty::Mask32, Ty::U32) };
        let exec = f.new_var(mask, true, VarKind::Exec);
        let mut b = f.at(Function::ENTRY);
        let e = b.op(IrOp::Builtin(Builtin::InitialExec), &[], mask);
        b.store(exec, e);
        Self { f, exec, mask, mint }
    }

    /// Uniform SGPR-like variable.
    pub fn sgpr(&mut self, n: u8) -> Var {
        self.f.new_var(Ty::U32, true, VarKind::Sgpr(n))
    }

    /// Lane-varying VGPR-like variable.
    pub fn vgpr(&mut self, n: u8) -> Var {
        self.f.new_var(Ty::U32, false, VarKind::Vgpr(n))
    }

    /// This lane's EXEC bit in `b`.
    pub fn active(&mut self, b: usize) -> Value {
        let exec = self.exec;
        let mut bb = self.f.at(biscuit_lift::ir::BlockId(b as u32));
        let e = bb.load(exec);
        bb.op(IrOp::LaneActive, &[e], Ty::Bool)
    }

    /// `EXEC != 0` in `b`.
    pub fn exec_nz(&mut self, b: usize) -> Value {
        let (exec, mint) = (self.exec, self.mint);
        let mut bb = self.f.at(biscuit_lift::ir::BlockId(b as u32));
        let e = bb.load(exec);
        let i = bb.op(IrOp::Bitcast, &[e], mint);
        let z = bb.cnst(mint, 0);
        bb.icmp(IntCmp::Ne, i, z)
    }

    /// Guest builtin in `b`.
    pub fn builtin(&mut self, b: usize, which: Builtin) -> Value {
        self.f.at(biscuit_lift::ir::BlockId(b as u32)).op(IrOp::Builtin(which), &[], Ty::U32)
    }

    /// EXEC-predicated `out[idx] = v` through the device address in push bytes 64..72.
    pub fn store_out(&mut self, b: usize, idx: Value, v: Value) {
        let p = self.active(b);
        let mut bb = self.f.at(biscuit_lift::ir::BlockId(b as u32));
        let base = bb.op(IrOp::PushLoad(64), &[], Ty::U64);
        let four = bb.u32(4);
        let off = bb.bin(IrOp::IMul, idx, four);
        let off = bb.op(IrOp::UConvert, &[off], Ty::U64);
        let addr = bb.bin(IrOp::IAdd, base, off);
        bb.void(IrOp::BdaStore, &[addr, v, p]);
    }
}
