//! The verdict of one run: every byte the guest handed back against the plaintext generated first, and the storage
//! counters each scenario must move. One summary line per scenario.

use crate::assets::Assets;
use crate::cli::Plant;
use crate::host::Log;
use biscuit_guests::slice8::*;
use biscuit_storage::{ENTROPY_MODES, ERROR_KINDS, MODES, Report};

/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: corrupt compressed or framed data.
const E_CORRUPT: u32 = 0x8007_000D;
const E_ABORT: u32 = 0x8000_4004;

/// The failures of one scenario.
#[derive(Default)]
struct Scene {
    problems: Vec<String>,
}

impl Scene {
    fn expect(&mut self, ok: bool, what: impl FnOnce() -> String) {
        if !ok {
            self.problems.push(what());
        }
    }

    fn compare(&mut self, got: Option<&[u8]>, want: &[u8], what: &str) -> bool {
        let ok = got == Some(want);
        self.expect(ok, || match got {
            None => format!("{what}: the guest handed back nothing"),
            Some(g) if g.len() != want.len() => format!("{what}: {} bytes, expected {}", g.len(), want.len()),
            Some(g) => {
                let n = g.iter().zip(want).filter(|(a, b)| a != b).count();
                let at = g.iter().zip(want).position(|(a, b)| a != b).unwrap_or(0);
                format!("{what}: {n} of {} bytes differ, first at {at}", want.len())
            }
        });
        ok
    }

    fn bytes(&mut self, log: &Log, key: (u32, u32, u32), want: &[u8], what: &str) -> bool {
        self.compare(log.data.get(&key).map(Vec::as_slice), want, what)
    }

    fn line(self, name: &str, counters: &str, all: &mut Vec<String>) {
        println!("scenario {name}: {} | {counters}", if self.problems.is_empty() { "PASS" } else { "FAIL" });
        for p in self.problems.iter().take(8) {
            println!("  problem: {p}");
        }
        if self.problems.len() > 8 {
            println!("  ... {} more", self.problems.len() - 8);
        }
        all.extend(self.problems.into_iter().map(|p| format!("{name}: {p}")));
    }
}

/// The counters scenario `n` moved.
struct Delta<'a> {
    a: &'a Report,
    b: &'a Report,
}

impl Delta<'_> {
    fn get(&self, f: impl Fn(&Report) -> u64) -> u64 {
        f(self.b).saturating_sub(f(self.a))
    }

    fn terminal(&self) -> String {
        format!("requests {} completed {} failed {} cancelled {}", self.get(|r| r.requests), self.get(|r| r.completed), self.get(|r| r.failed), self.get(|r| r.cancelled))
    }
}

/// Runs `f` over scenario `n`'s counters; a scenario that never finished is a failure.
fn delta(log: &Log, n: u32, s: &mut Scene, f: impl FnOnce(&mut Scene, &Delta<'_>) -> String) -> String {
    match (log.phases.get(&u64::from(n)), log.phases.get(&(u64::from(n) + 1))) {
        (Some(a), Some(b)) => f(s, &Delta { a, b }),
        _ => {
            s.problems.push("the scenario never finished".into());
            "no counters".into()
        }
    }
}

fn streaming(log: &Log, a: &Assets, corrupt: bool, all: &mut Vec<String>) {
    let mut s = Scene::default();
    let mut matched = 0;
    for (i, plain) in a.stream_plain.iter().enumerate() {
        let damaged = corrupt && (i == S_ZLIB_BUF || i == S_ENTROPY_BUF);
        let want = if damaged { E_CORRUPT } else { 0 };
        let got = log.stream_status.get(&(i as u64)).copied();
        s.expect(got == Some(want), || format!("request {i}: status {got:x?}, expected {want:#x}"));
        if !damaged {
            matched += u32::from(s.bytes(log, (D_STREAM, i as u32, 0), plain, &format!("request {i}")));
        }
    }
    let counters = delta(log, 1, &mut s, |s, d| {
        let bad = if corrupt { 2 } else { 0 };
        s.expect(d.get(|r| r.requests) == STREAMS as u64 && d.get(|r| r.failed) == bad && d.get(|r| r.completed) == STREAMS as u64 - bad, || d.terminal());
        s.expect(d.get(|r| r.entropy_modes[0]) == 2 - bad / 2, || "buffer-direct entropy count".into());
        format!(
            "{} | byte-exact destinations {matched} (assets round-trip the reference inflate) | modes {MODES:?} {:?} | bytes read {} inflated {} staged {} | overlay file streamed",
            d.terminal(),
            std::array::from_fn::<u64, 4, _>(|k| d.get(|r| r.modes[k])),
            d.get(|r| r.bytes_read),
            d.get(|r| r.bytes_inflated),
            d.get(|r| r.bytes_staged)
        )
    });
    s.line("1 streaming (factory/queue/status/signal)", &counters, all);
}

fn ordering(log: &Log, a: &Assets, all: &mut Vec<String>) {
    let mut s = Scene::default();
    s.bytes(log, (D_ORDER_SHARED, 0, 0), &a.order_plain[0], "the delayed first request must have written last");
    s.bytes(log, (D_ORDER_OTHER, 0, 0), &a.order_plain[2], "third ordered destination");
    s.bytes(log, (D_AUTO, 0, 0), &a.auto_plain, "auto-submitted destination");
    let (polls, signalled) = log.order.unwrap_or_default();
    s.expect(signalled > 0, || "no completion marker observed".into());
    let (until, after) = log.auto.unwrap_or_default();
    let half = u64::from(AUTO_CAPACITY / 2);
    s.expect(until >> 32 == half && until & 0xFFFF_FFFF == 1 && after == half, || format!("auto-submit counts {} {} {after}", until >> 32, until & 0xFFFF_FFFF));
    let counters = delta(log, 2, &mut s, |s, d| {
        s.expect(d.get(|r| r.delayed) == 1, || format!("delayed {}", d.get(|r| r.delayed)));
        s.expect(d.get(|r| r.cancelled) == u64::from(CANCELLED) && d.get(|r| r.failed) == 0, || d.terminal());
        format!(
            "{} | delayed {} (a later request overtook it) | status marker after {polls} polls, signal value {signalled} | auto-submit: requests until submit {} -> {} -> {after}, no Submit call",
            d.terminal(),
            d.get(|r| r.delayed),
            until >> 32,
            until & 0xFFFF_FFFF
        )
    });
    s.line("2 ordering (delayed first, marker, auto-submit, cancel)", &counters, all);
}

fn sustained(log: &Log, a: &Assets, all: &mut Vec<String>) {
    let mut s = Scene::default();
    let want: Vec<u8> = (0..SUSTAIN_REQUESTS).flat_map(|k| a.sustain_plain[(k % 2) as usize].iter().copied()).collect();
    s.bytes(log, (D_SUSTAIN, 0, 0), &want, "sustained destination");
    let counters = delta(log, 3, &mut s, |s, d| {
        let (wraps, stalls, staged) = (d.get(|r| r.ring_wraps), d.get(|r| r.backpressure_stalls), d.get(|r| r.bytes_staged));
        s.expect(wraps > 0 && stalls > 0, || format!("wraps {wraps} stalls {stalls}"));
        s.expect(staged >= want.len() as u64, || format!("only {staged} bytes staged"));
        s.expect(d.get(|r| r.completed) == u64::from(SUSTAIN_REQUESTS), || d.terminal());
        format!(
            "{} | ring {SUSTAIN_RING} B | ring wraps {wraps} | backpressure stalls {stalls} | ring full {} | bytes staged {staged} | compared {} B",
            d.terminal(),
            d.get(|r| r.ring_full),
            want.len()
        )
    });
    s.line("3 sustained (shrunken staging ring)", &counters, all);
}

pub fn swizzled(t: &Tex) -> bool {
    t.kind == KIND_TILED && t.tile.mode != 0
}

/// Textures with witnessed swizzle differences and the texels compared.
fn textures(log: &Log, a: &Assets, n: u32, s: &mut Scene, plant: Option<Plant>) -> (usize, u64) {
    let (mut wrong, mut texels) = (0, 0);
    for (i, t) in a.textures.iter().enumerate().filter(|(_, t)| t.tex.scenario == n) {
        let got = log.tex_status.get(&(i as u64)).copied();
        s.expect(got == Some(0), || format!("{}: status {got:x?}", t.label));
        let expected_difference = plant == Some(Plant::SwizzleEq) && swizzled(&t.tex);
        let mut differed = false;
        for (sub, want) in &t.expected {
            let actual = log.data.get(&(D_TEX, i as u32, *sub)).map(Vec::as_slice);
            if expected_difference && actual.is_some_and(|got| got.len() == want.len() && got != want) {
                differed = true;
            } else {
                s.compare(actual, want, &format!("{} mip {} plane {}", t.label, sub >> 8, sub & 0xFF));
            }
            texels += want.len() as u64 / 4;
        }
        wrong += usize::from(differed);
    }
    (wrong, texels)
}

fn count(a: &Assets, n: u32) -> u64 {
    a.textures.iter().filter(|t| t.tex.scenario == n).count() as u64
}

fn entropy(log: &Log, a: &Assets, plant: Option<Plant>, all: &mut Vec<String>) -> usize {
    let mut s = Scene::default();
    let (wrong, texels) = textures(log, a, 4, &mut s, plant);
    let counters = delta(log, 4, &mut s, |s, d| {
        let images = a.textures.iter().filter(|t| t.tex.scenario == 4 && t.tex.kind != KIND_TILED).count() as u64;
        let tiled = count(a, 4) - images;
        s.expect(d.get(|r| r.entropy_modes[1]) == images && d.get(|r| r.entropy_modes[2]) == tiled, || "entropy destination modes".into());
        format!("{} | textures {} ({images} image-copy, {tiled} tiled-detile) | {texels} texels sampled live on DIRECT and compared byte for byte with the plaintext", d.terminal(), count(a, 4))
    });
    s.line("4 entropy hook (synthetic tables and streams)", &counters, all);
    // Exactly what was exercised, from the requests that completed.
    let mut used: Vec<(&str, u32, u32)> = Vec::new();
    for (i, slot) in [(S_ENTROPY_BUF, 1), (S_BOTH_BUF, 5)] {
        if !(plant == Some(Plant::CorruptStream) && i == S_ENTROPY_BUF) {
            used.push((ENTROPY_MODES[0], a.streams[i].codec, slot));
        }
    }
    for t in a.textures.iter().filter(|t| matches!(t.tex.scenario, 4 | 6)) {
        let mode = if t.tex.kind == KIND_TILED { ENTROPY_MODES[2] } else { ENTROPY_MODES[1] };
        used.extend(t.slot.map(|slot| (mode, t.tex.asset.codec, slot)));
    }
    used.sort_unstable();
    used.dedup();
    let list: Vec<String> = used.iter().map(|(m, c, t)| format!("{m}/{c:#04x}/slot{t}")).collect();
    println!("  entropy exercised (destination mode/codec/table slot): {}", list.join(" "));
    wrong
}

fn tiled(log: &Log, a: &Assets, n: u32, name: &str, shape: &str, all: &mut Vec<String>, plant: Option<Plant>) -> usize {
    let mut s = Scene::default();
    let (wrong, texels) = textures(log, a, n, &mut s, plant);
    let counters = delta(log, n, &mut s, |s, d| {
        let surfaces = count(a, n);
        s.expect(d.get(|r| r.tiled) == surfaces && d.get(|r| r.completed) == surfaces, || d.terminal());
        format!("{} | surfaces {surfaces}: {shape} | {texels} texels sampled live and compared pixel for pixel with the linear source", d.terminal())
    });
    s.line(name, &counters, all);
    wrong
}

fn shutdown(log: &Log, a: &Assets, n: u32, name: &str, all: &mut Vec<String>) {
    let mut s = Scene::default();
    let status = |k: u32| log.shut_status.get(&(u64::from(n) << 32 | u64::from(k))).copied();
    let (mut done, mut aborted) = (0u64, 0u64);
    for k in 0..SHUT_REQUESTS {
        match status(k) {
            Some(0) => {
                done += 1;
                let want = &a.sustain_plain[(k % 2) as usize];
                if k % SHUT_MEM_EVERY == SHUT_MEM_AT {
                    s.bytes(log, (D_SHUT_MEM, n, k), want, &format!("completed memory request {k}"));
                } else {
                    let at = (k * SUSTAIN_BYTES) as usize;
                    let got = log.data.get(&(D_SHUT, n, 0)).and_then(|d| d.get(at..at + want.len()));
                    s.compare(got, want, &format!("completed buffer request {k}"));
                }
            }
            Some(E_ABORT) => aborted += 1,
            other => s.expect(false, || format!("request {k} ended in an undocumented state {other:x?}")),
        }
    }
    s.expect(status(SHUT_REQUESTS) == Some(E_ABORT), || format!("the delayed request: {:x?}", status(SHUT_REQUESTS)));
    s.expect(done > 0 && aborted > 0, || format!("completed {done} aborted {aborted}"));
    let live = log.shut_live.get(&u64::from(n)).copied().unwrap_or(0);
    s.expect(live > 1, || format!("only {live} requests were pending"));
    s.expect(log.shut_quiet.get(&u64::from(n)) == Some(&true), || "a destination was written after the shutdown".into());
    let counters = delta(log, n, &mut s, |s, d| {
        s.expect(d.get(|r| r.requests) == u64::from(SHUT_REQUESTS) + 1 && d.get(|r| r.completed) == done && d.get(|r| r.cancelled) == aborted + 1 && d.get(|r| r.failed) == 0, || d.terminal());
        s.expect(d.get(|r| r.ring_wraps) > 0 && d.get(|r| r.delayed) == 1, || format!("wraps {} delayed {}", d.get(|r| r.ring_wraps), d.get(|r| r.delayed)));
        format!(
            "pending at shutdown {live} | {} | statuses: {done} S_OK (byte-exact), {} E_ABORT, 0 other | ring wraps {} | fence signalled | poisoned destinations untouched",
            d.terminal(),
            aborted + 1,
            d.get(|r| r.ring_wraps)
        )
    });
    s.line(name, &counters, all);
}

/// Prints the scenarios and returns all failures and the number of textures with expected swizzle differences.
pub fn scenarios(log: &Log, a: &Assets, plant: Option<Plant>) -> (Vec<String>, usize) {
    let mut all = Vec::new();
    streaming(log, a, plant == Some(Plant::CorruptStream), &mut all);
    ordering(log, a, &mut all);
    sustained(log, a, &mut all);
    let mut wrong = entropy(log, a, plant, &mut all);
    wrong += tiled(log, a, 5, "5 tiled 1 B / 2 B upload", "modes LINEAR, 64KB_S, 64KB_D, 64KB_R_X, 64KB_Z_X x R8, R8G8, 301x211, 3 mips", &mut all, plant);
    wrong += tiled(log, a, 6, "6 tiled 3D upload", "R8G8 64KB_R_X 96x80x24, R8 64KB_Z_X 200x144x16, RGBA8 64KB_R_X 64x64x9 (entropy); first, middle and last depth slice of every mip, each with its own pattern", &mut all, plant);
    shutdown(log, a, SCENE_CLOSE, "7 shutdown in flight (queue Close)", &mut all);
    shutdown(log, a, SCENE_UNINSTALL, "8 shutdown in flight (runtime uninstall)", &mut all);
    // Spec 22 §7 evidence gap (spec 24 H0 item 5): a full staging ring is forced by scenario 3 (shrunken ring) and by
    // the two shutdown fixtures, which keep bulk requests queued behind a delayed one; never by the streaming scenarios.
    let forced = [3, u64::from(SCENE_CLOSE), u64::from(SCENE_UNINSTALL)];
    let per: Vec<(u64, u64)> = log.phases.iter().zip(log.phases.iter().skip(1)).map(|((&n, a), (_, b))| (n, b.ring_full - a.ring_full)).collect();
    let outside: u64 = per.iter().filter(|(n, _)| !forced.contains(n)).map(|p| p.1).sum();
    let listed: Vec<String> = per.iter().map(|(n, k)| format!("{n}: {k}")).collect();
    println!("storage: ring_full per scenario {} (3, 7 and 8 forced); {outside} outside the forced scenarios", listed.join(", "));
    if outside > 0 || per.len() < 8 {
        all.push(format!("ring_full {outside} outside the forced scenarios ({} scenario boundaries recorded)", per.len()));
    }
    let hung = log.fences.iter().filter(|(_, ok)| !ok).count();
    if hung > 0 || log.fences.is_empty() {
        all.push(format!("{hung} of {} fence waits timed out", log.fences.len()));
    }
    (all, wrong)
}

/// The final storage counters as lines.
pub fn totals(r: &Report) {
    let errors: Vec<String> = ERROR_KINDS.iter().zip(r.errors).filter(|(_, n)| *n > 0).map(|(k, n)| format!("{k} {n}")).collect();
    println!(
        "storage: io {} | requests {} completed {} failed {} cancelled {} errors [{}] | tiled {} | submits T {} C {} | latency us p50/p99: io {}/{} decode {}/{} gpu {}/{}",
        r.io_backend,
        r.requests,
        r.completed,
        r.failed,
        r.cancelled,
        errors.join(", "),
        r.tiled,
        r.submits[0],
        r.submits[1],
        r.io_ns.p50 / 1000,
        r.io_ns.p99 / 1000,
        r.decode_ns.p50 / 1000,
        r.decode_ns.p99 / 1000,
        r.gpu_ns.p50 / 1000,
        r.gpu_ns.p99 / 1000
    );
    println!("entropy destination modes {ENTROPY_MODES:?} = {:?}", r.entropy_modes);
    for (slot, t) in r.tables.iter().enumerate() {
        if let Some(t) = t {
            println!("entropy table slot {slot}: id {:#018x} log {} requests {} chunks {} bytes {}", t.id, t.log, t.requests, t.chunks, t.bytes);
        }
    }
}
