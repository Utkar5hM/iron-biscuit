//! Exact percentiles (nearest rank) and throughput for the Stage 4D tables.

use std::time::Duration;

/// A bag of samples in one unit (ms, µs or frames).
#[derive(Default, Debug)]
pub struct Series {
    values: Vec<f64>,
}

impl Series {
    /// Adds one sample.
    pub fn push(&mut self, v: f64) {
        self.values.push(v);
    }
    /// Number of samples.
    pub fn len(&self) -> usize {
        self.values.len()
    }
    /// Nearest-rank percentile (`pct` in 0..=100): the smallest sample with at least `pct`% of samples at or below it.
    pub fn percentile(&self, pct: usize) -> Option<f64> {
        if self.values.is_empty() {
            return None;
        }
        let mut sorted = self.values.clone();
        sorted.sort_by(f64::total_cmp);
        let rank = (pct.min(100) * sorted.len()).div_ceil(100).max(1);
        sorted.get(rank - 1).copied()
    }
    /// Median.
    pub fn p50(&self) -> Option<f64> {
        self.percentile(50)
    }
    /// 99th percentile.
    pub fn p99(&self) -> Option<f64> {
        self.percentile(99)
    }
    /// `"p50 1.234 ms / p99 5.678 ms (n=1000)"`.
    pub fn summary(&self, unit: &str) -> String {
        match (self.p50(), self.p99()) {
            (Some(a), Some(b)) => format!("p50 {a:.3} {unit} / p99 {b:.3} {unit} (n={})", self.len()),
            _ => format!("no samples ({unit})"),
        }
    }
}

/// Duration in milliseconds.
pub fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Duration in microseconds.
pub fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

/// Throughput in GB/s (10^9 bytes per second) for `bytes` moved in `secs`.
pub fn gb_per_s(bytes: u64, secs: f64) -> f64 {
    if secs > 0.0 { bytes as f64 / 1e9 / secs } else { 0.0 }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn series(it: impl IntoIterator<Item = u32>) -> Series {
        let mut s = Series::default();
        it.into_iter().for_each(|v| s.push(f64::from(v)));
        s
    }

    #[test]
    fn nearest_rank_percentiles() {
        let s = series((1..=100).rev()); // unsorted input
        assert_eq!((s.p50(), s.p99(), s.percentile(100), s.percentile(0)), (Some(50.0), Some(99.0), Some(100.0), Some(1.0)));
        let s = series(1..=10);
        assert_eq!((s.p50(), s.p99()), (Some(5.0), Some(10.0)));
        assert_eq!(series([42]).p99(), Some(42.0));
        assert_eq!(Series::default().p50(), None);
    }

    #[test]
    fn units_and_throughput() {
        assert_eq!(ms(Duration::from_micros(1500)), 1.5);
        assert_eq!(us(Duration::from_millis(2)), 2000.0);
        assert_eq!(gb_per_s(2_000_000_000, 0.5), 4.0);
        assert_eq!(gb_per_s(1, 0.0), 0.0);
        assert_eq!(series([1, 2, 3]).summary("ms"), "p50 2.000 ms / p99 3.000 ms (n=3)");
    }
}
