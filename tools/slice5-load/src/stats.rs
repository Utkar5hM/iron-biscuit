//! Percentiles, a polling deadline and the cache-statistics report shared by the modes (Gate 5 check 11: the cold and the
//! warm second run are compared line by line).

use biscuit_gpu::{CompileStats, L2Status};
use biscuit_lift::{L1Reject, L1Stats};
use std::time::{Duration, Instant};

/// A polling loop's time budget (never slept against: loops spin on state and check this to fail instead of hanging).
pub struct Deadline(Instant, Duration);

impl Deadline {
    pub fn secs(s: u64) -> Self {
        Self(Instant::now(), Duration::from_secs(s))
    }

    pub fn expired(&self) -> bool {
        self.0.elapsed() > self.1
    }
}

/// Nearest-rank percentile `p` (1..=100) of `sorted` (ascending); 0 when empty.
pub fn percentile(sorted: &[u64], p: usize) -> u64 {
    let rank = (sorted.len() * p).div_ceil(100).max(1);
    sorted.get(rank - 1).copied().unwrap_or(0)
}

/// Nanoseconds as microseconds.
pub fn us(ns: u64) -> f64 {
    ns as f64 / 1_000.0
}

/// Nanoseconds as milliseconds.
pub fn ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

const REJECTS: [(L1Reject, &str); 10] = [
    (L1Reject::Io, "io"),
    (L1Reject::Size, "size"),
    (L1Reject::Magic, "magic"),
    (L1Reject::Format, "format"),
    (L1Reject::Schema, "schema"),
    (L1Reject::Layout, "layout"),
    (L1Reject::Checksum, "checksum"),
    (L1Reject::Key, "key"),
    (L1Reject::Binding, "binding"),
    (L1Reject::Spirv, "spirv"),
];

/// The non-zero rejects of `s`, `none` when clean.
pub fn rejects(s: &L1Stats) -> String {
    let list: Vec<String> = REJECTS.iter().filter(|(r, _)| s.rejected(*r) > 0).map(|(r, n)| format!("{n}={}", s.rejected(*r))).collect();
    if list.is_empty() { "none".into() } else { list.join(",") }
}

/// The L2 load outcome as one token.
pub fn l2(s: &L2Status) -> String {
    match s {
        L2Status::Disabled => "disabled".into(),
        L2Status::Cold => "cold(no file)".into(),
        L2Status::Loaded(n) => format!("loaded({n} bytes)"),
        L2Status::Rejected(r) => format!("rejected({r:?})"),
    }
}

/// Prints the L1 and compiler counters of one stage on two lines. `warm` is true when no lift ran and the L2 file was
/// accepted (the second-run condition of Gate 5 check 11).
pub fn print_caches(label: &str, l1: &L1Stats, c: &CompileStats) {
    println!("cache[{label}] L1: memory={} disk={} lifted={} rejects={} write_errors={}", l1.memory, l1.disk, l1.lifted, rejects(l1), l1.write_errors);
    println!(
        "cache[{label}] L2: {} | pipelines requested={} dedup_hits={} compiled={} failed={} total_compile_ms={:.3} max_compile_ms={:.3} saves={} save_errors={}",
        l2(&c.l2),
        c.requests,
        c.dedup_hits,
        c.compiled,
        c.failed,
        ms(c.total_compile_ns),
        ms(c.max_compile_ns),
        c.l2_saves,
        c.l2_save_errors
    );
    let warm = l1.lifted == 0 && matches!(c.l2, L2Status::Loaded(_));
    println!("cache[{label}] run: {}", if warm { "WARM (0 lifts, L2 file accepted)" } else { "cold or partial (a lift ran or L2 was not loaded)" });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_percentiles() {
        let v: Vec<u64> = (1..=200).collect();
        assert_eq!((percentile(&v, 50), percentile(&v, 99), percentile(&v, 100)), (100, 198, 200));
        assert_eq!(percentile(&[], 99), 0);
        assert_eq!(percentile(&[7], 99), 7);
    }

    #[test]
    fn reject_list_names_only_hits() {
        let mut s = L1Stats::default();
        assert_eq!(rejects(&s), "none");
        s.rejects[6] = 2;
        s.rejects[7] = 1;
        assert_eq!(rejects(&s), "checksum=2,key=1");
    }
}
