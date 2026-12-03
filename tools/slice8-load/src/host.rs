//! The host half of the `guest3` fixture ABI: what the guest observed and the bytes it handed back, plus the storage
//! counters snapshotted at every scenario boundary and at the uninstall the guest asks for.

use biscuit_guests::slice8::*;
use biscuit_storage::Report;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// What one run collected.
#[derive(Default)]
pub struct Log {
    pub result: Option<(u64, u64)>,
    pub hresults: Vec<(u64, u64)>,
    pub stream_status: BTreeMap<u64, u32>,
    pub tex_status: BTreeMap<u64, u32>,
    /// `(value, completed in time)` of every fence wait.
    pub fences: Vec<(u64, bool)>,
    /// `(kind, index, sub)` -> the bytes.
    pub data: BTreeMap<(u32, u32, u32), Vec<u8>>,
    /// Scenario -> the storage counters when it started.
    pub phases: BTreeMap<u64, Report>,
    pub order: Option<(u64, u64)>,
    pub auto: Option<(u64, u64)>,
    /// `scenario << 32 | request` -> HRESULT.
    pub shut_status: BTreeMap<u64, u32>,
    /// Scenario -> requests pending when it shut down.
    pub shut_live: BTreeMap<u64, u64>,
    /// Scenario -> its poisoned destinations stayed untouched.
    pub shut_quiet: BTreeMap<u64, bool>,
    /// The report of the uninstall the guest asked for.
    pub final_report: Option<Report>,
    /// QPC ticks per second (0: not noted).
    pub qpf: u64,
    /// `(ticks, commands, REC_* kind)` of every DIRECT list recorded (`N3_RECORD`).
    pub records: Vec<(u64, u64, u64)>,
    /// Lists the guest says it recorded (`N3_LISTS`).
    pub lists: Option<u64>,
    /// `(scenario, ticks)` from a texture scenario's first enqueue to its sampled readback (`N3_STREAM_SAMPLE`).
    pub stream_sample: Vec<(u64, u64)>,
}

static LOG: Mutex<Option<Log>> = Mutex::new(None);

fn log() -> MutexGuard<'static, Option<Log>> {
    LOG.lock().unwrap_or_else(PoisonError::into_inner)
}

fn with(f: impl FnOnce(&mut Log)) {
    if let Some(l) = log().as_mut() {
        f(l);
    }
}

pub fn begin() {
    *log() = Some(Log::default());
}

pub fn finish() -> Log {
    log().take().unwrap_or_default()
}

unsafe extern "system" fn note(key: u32, a: u64, b: u64) {
    let phase = if key == N3_PHASE { biscuit_storage::report() } else { None };
    with(|l| match key {
        N3_RESULT => l.result = Some((a, b)),
        N3_HRESULT => l.hresults.push((a, b)),
        N3_STREAM_STATUS => drop(l.stream_status.insert(a, b as u32)),
        N3_TEX_STATUS => drop(l.tex_status.insert(a, b as u32)),
        N3_PHASE => {
            if let Some(r) = phase {
                l.phases.insert(a, r);
            }
        }
        N3_FENCE => l.fences.push((a, b != 0)),
        N3_ORDER => l.order = Some((a, b)),
        N3_AUTO => l.auto = Some((a, b)),
        N3_SHUT_STATUS => drop(l.shut_status.insert(a, b as u32)),
        N3_SHUT => drop(l.shut_live.insert(a, b)),
        N3_SHUT_QUIET => drop(l.shut_quiet.insert(a, b != 0)),
        N3_QPF => l.qpf = a,
        N3_RECORD => l.records.push((a, b & ((1 << REC_SHIFT) - 1), b >> REC_SHIFT)),
        N3_LISTS => l.lists = Some(a),
        N3_STREAM_SAMPLE => l.stream_sample.push((a, b)),
        _ => {}
    });
}

unsafe extern "system" fn data(kind: u32, index: u32, sub: u32, data: *const u8, bytes: u64) {
    if data.is_null() {
        return;
    }
    // SAFETY: the guest passes `bytes` live bytes it finished writing.
    let v = unsafe { std::slice::from_raw_parts(data, bytes as usize) }.to_vec();
    with(|l| drop(l.data.insert((kind, index, sub), v)));
}

unsafe extern "system" fn delay(mask: u64, value: u64, after: u32) -> u32 {
    u32::from(biscuit_storage::delay_tag(mask, value, after).is_err())
}

unsafe extern "system" fn counter(which: u32) -> u64 {
    let Some(r) = biscuit_storage::report() else { return 0 };
    match which {
        C_STAGING => r.staging_bytes,
        C_WRAPS => r.ring_wraps,
        C_LIVE => r.requests.saturating_sub(r.completed + r.failed + r.cancelled),
        _ => 0,
    }
}

unsafe extern "system" fn shutdown() -> u32 {
    let Some(r) = biscuit_storage::uninstall() else { return 1 };
    with(|l| {
        l.phases.insert(u64::from(SCENE_UNINSTALL) + 1, r.clone());
        l.final_report = Some(r);
    });
    0
}

/// The table of one run over `assets` with `draws` per R1 list; `textures` must outlive the guest.
pub fn table(assets: &crate::assets::Assets, textures: &[Tex], draws: u32) -> Host3 {
    Host3 {
        size: size_of::<Host3>() as u32,
        mode: MODE3_RUN,
        streams: assets.streams,
        order: assets.order,
        auto: assets.auto,
        sustain: assets.sustain,
        textures: textures.as_ptr(),
        n_textures: textures.len() as u32,
        draws,
        note,
        data,
        delay,
        counter,
        shutdown,
    }
}
