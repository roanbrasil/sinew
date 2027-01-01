//! Statistical reliability and latency summary evaluators inspired by
//! Inspect AI, $\tau$-bench (`pass^k`), and CS329A (`pass@k`).
//!
//! Pair these with [`Experiment::repetitions`](crate::Experiment::repetitions)
//! to measure both **capability** (`pass@k`: probability at least one of $k$
//! trials passes) and **consistency** (`pass^k`: probability all $k$ trials
//! pass), plus tail latency (`p50`, `p95`, `p99`).

use std::collections::BTreeMap;

use crate::{ExampleResult, Score, SummaryEvaluator};

/// Unbiased `pass@k` estimator (Chen et al. / CS329A): averaged across all
/// examples in the dataset, estimates the probability that at least 1 of `k`
/// independent attempts scores `>= threshold` on `key`.
///
/// Requires `repetitions >= k` (examples with fewer than `k` repetitions are
/// skipped; if none qualify, returns `0.0`).
pub struct PassAtK {
    key: String,
    threshold: f64,
    k: usize,
    name: String,
}

impl PassAtK {
    pub fn new(key: impl Into<String>, threshold: f64, k: usize) -> Self {
        let key = key.into();
        let k = k.max(1);
        Self {
            name: format!("pass@{k}:{key}"),
            key,
            threshold,
            k,
        }
    }

    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
}

impl SummaryEvaluator for PassAtK {
    fn name(&self) -> &str {
        &self.name
    }

    fn evaluate(&self, results: &[ExampleResult]) -> Score {
        let grouped = group_by_example(results);
        let mut sum = 0.0;
        let mut counted = 0usize;
        for runs in grouped.values() {
            let n = runs.len();
            if n < self.k {
                continue;
            }
            let c = runs
                .iter()
                .filter(|r| r.score(&self.key).is_some_and(|s| s >= self.threshold))
                .count();
            sum += unbiased_pass_at_k(n, c, self.k);
            counted += 1;
        }
        if counted == 0 {
            return Score::new(&self.name, 0.0)
                .with_reason(format!("no examples with at least {} repetitions", self.k));
        }
        let val = sum / counted as f64;
        Score::new(&self.name, val).with_reason(format!(
            "pass@{}={val:.3} across {counted} example(s) ({} >= {})",
            self.k, self.key, self.threshold
        ))
    }
}

/// $\tau$-bench `pass^k` consistency estimator: probability that **all** `k`
/// independent trials succeed (`(c / n)^k` averaged over examples). Measures
/// production reliability rather than best-case capability.
pub struct PassPowerK {
    key: String,
    threshold: f64,
    k: usize,
    name: String,
}

impl PassPowerK {
    pub fn new(key: impl Into<String>, threshold: f64, k: usize) -> Self {
        let key = key.into();
        let k = k.max(1);
        Self {
            name: format!("pass^{k}:{key}"),
            key,
            threshold,
            k,
        }
    }

    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
}

impl SummaryEvaluator for PassPowerK {
    fn name(&self) -> &str {
        &self.name
    }

    fn evaluate(&self, results: &[ExampleResult]) -> Score {
        let grouped = group_by_example(results);
        if grouped.is_empty() {
            return Score::new(&self.name, 0.0).with_reason("no results");
        }
        let mut sum = 0.0;
        for runs in grouped.values() {
            let n = runs.len() as f64;
            let c = runs
                .iter()
                .filter(|r| r.score(&self.key).is_some_and(|s| s >= self.threshold))
                .count() as f64;
            sum += (c / n).powi(self.k as i32);
        }
        let val = sum / grouped.len() as f64;
        Score::new(&self.name, val).with_reason(format!(
            "pass^{}={val:.3} across {} example(s) ({} >= {})",
            self.k,
            grouped.len(),
            self.key,
            self.threshold
        ))
    }
}

/// Summary evaluator checking that the `percentile` latency (e.g. `p95`, `p99`)
/// is within `max_ms`. Scores `1.0` when `p <= max_ms`, `0.0` otherwise.
pub struct LatencyPercentile {
    percentile: u8,
    max_ms: u64,
    name: String,
}

impl LatencyPercentile {
    /// `percentile` is clamped to `1..=100` (e.g. `50`, `95`, `99`).
    pub fn new(percentile: u8, max_ms: u64) -> Self {
        let p = percentile.clamp(1, 100);
        Self {
            name: format!("latency_p{p}_ms"),
            percentile: p,
            max_ms,
        }
    }

    pub fn p50(max_ms: u64) -> Self {
        Self::new(50, max_ms)
    }

    pub fn p95(max_ms: u64) -> Self {
        Self::new(95, max_ms)
    }

    pub fn p99(max_ms: u64) -> Self {
        Self::new(99, max_ms)
    }

    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
}

impl SummaryEvaluator for LatencyPercentile {
    fn name(&self) -> &str {
        &self.name
    }

    fn evaluate(&self, results: &[ExampleResult]) -> Score {
        if results.is_empty() {
            return Score::new(&self.name, 0.0).with_reason("no results");
        }
        let p_ms = percentile_ms(results, self.percentile);
        let ok = p_ms <= self.max_ms;
        Score::pass(&self.name, ok).with_reason(format!(
            "p{}={}ms (limit {}ms)",
            self.percentile, p_ms, self.max_ms
        ))
    }
}

/// Computes the `percentile` (`1..=100`) latency in milliseconds across `results`.
pub fn percentile_ms(results: &[ExampleResult], percentile: u8) -> u64 {
    if results.is_empty() {
        return 0;
    }
    let mut vals: Vec<u64> = results.iter().map(|r| r.latency_ms).collect();
    vals.sort_unstable();
    sorted_percentile_ms(&vals, percentile)
}

pub(crate) fn sorted_percentile_ms(vals: &[u64], percentile: u8) -> u64 {
    if vals.is_empty() {
        return 0;
    }
    let p = percentile.clamp(1, 100) as usize;
    let rank = (p * vals.len()).div_ceil(100).saturating_sub(1);
    vals[rank.min(vals.len() - 1)]
}

fn group_by_example(results: &[ExampleResult]) -> BTreeMap<&str, Vec<&ExampleResult>> {
    let mut map: BTreeMap<&str, Vec<&ExampleResult>> = BTreeMap::new();
    for r in results {
        map.entry(r.example_id.as_str()).or_default().push(r);
    }
    map
}

/// Numerically stable unbiased estimator: `1 - C(n - c, k) / C(n, k)`.
fn unbiased_pass_at_k(n: usize, c: usize, k: usize) -> f64 {
    if n.saturating_sub(c) < k {
        return 1.0;
    }
    let mut prod = 1.0;
    for i in 0..k {
        prod *= (n - c - i) as f64 / (n - i) as f64;
    }
    (1.0 - prod).clamp(0.0, 1.0)
}
