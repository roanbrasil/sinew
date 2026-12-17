//! Braintrust / Promptfoo-style baseline comparison and CI/CD regression gates.
//!
//! Compare a candidate [`ExperimentReport`] against a saved baseline with
//! [`compare_experiments`], and enforce quality, regression, error-rate, and
//! tail-latency thresholds in CI with [`RegressionGate`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{reliability::percentile_ms, ExperimentReport};

/// Per-metric delta between a baseline and candidate experiment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricDelta {
    pub key: String,
    pub baseline: f64,
    pub candidate: f64,
    /// `candidate - baseline` (positive = improvement, negative = regression).
    pub delta: f64,
}

/// One example whose score on `key` dropped between baseline and candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExampleRegression {
    pub example_id: String,
    pub key: String,
    pub baseline: f64,
    pub candidate: f64,
    pub delta: f64,
}

/// Side-by-side comparison of two [`ExperimentReport`]s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentComparison {
    pub baseline_name: String,
    pub candidate_name: String,
    pub metrics: Vec<MetricDelta>,
    pub regressions: Vec<ExampleRegression>,
    pub improvements: usize,
    pub baseline_p95_ms: u64,
    pub candidate_p95_ms: u64,
}

impl ExperimentComparison {
    /// Renders a Markdown summary table suitable for PR comments or CI logs.
    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "### Eval comparison: `{}` → `{}`\n\n\
             | Metric | Baseline | Candidate | Delta |\n\
             | --- | ---: | ---: | ---: |\n",
            self.baseline_name, self.candidate_name
        );
        for m in &self.metrics {
            let sign = if m.delta >= 0.0 { "+" } else { "" };
            out.push_str(&format!(
                "| `{}` | {:.3} | {:.3} | {sign}{:.3} |\n",
                m.key, m.baseline, m.candidate, m.delta
            ));
        }
        out.push_str(&format!(
            "\n- p95 latency: {}ms → {}ms\n- Example regressions: {} · Improvements: {}\n",
            self.baseline_p95_ms,
            self.candidate_p95_ms,
            self.regressions.len(),
            self.improvements
        ));
        out
    }
}

/// Compares `candidate` against `baseline`, computing per-metric deltas and
/// per-example regressions.
pub fn compare_experiments(
    baseline: &ExperimentReport,
    candidate: &ExperimentReport,
) -> ExperimentComparison {
    let mut keys: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    for (k, agg) in &baseline.aggregates.scores {
        keys.entry(k.clone()).or_insert((0.0, 0.0)).0 = agg.mean;
    }
    for (k, agg) in &candidate.aggregates.scores {
        keys.entry(k.clone()).or_insert((0.0, 0.0)).1 = agg.mean;
    }
    let metrics: Vec<MetricDelta> = keys
        .into_iter()
        .map(|(key, (b, c))| MetricDelta {
            key,
            baseline: b,
            candidate: c,
            delta: c - b,
        })
        .collect();

    // Average score per (example_id, key) to handle multi-repetition runs cleanly.
    let base_by_ex = per_example_means(baseline);
    let cand_by_ex = per_example_means(candidate);
    let mut regressions = Vec::new();
    let mut improvements = 0usize;
    for ((ex_id, key), c_score) in &cand_by_ex {
        if let Some(&b_score) = base_by_ex.get(&(ex_id.clone(), key.clone())) {
            let delta = c_score - b_score;
            if delta < -1e-9 {
                regressions.push(ExampleRegression {
                    example_id: ex_id.clone(),
                    key: key.clone(),
                    baseline: b_score,
                    candidate: *c_score,
                    delta,
                });
            } else if delta > 1e-9 {
                improvements += 1;
            }
        }
    }

    ExperimentComparison {
        baseline_name: baseline.name.clone(),
        candidate_name: candidate.name.clone(),
        metrics,
        regressions,
        improvements,
        baseline_p95_ms: percentile_ms(&baseline.results, 95),
        candidate_p95_ms: percentile_ms(&candidate.results, 95),
    }
}

fn per_example_means(report: &ExperimentReport) -> BTreeMap<(String, String), f64> {
    let mut acc: BTreeMap<(String, String), (f64, usize)> = BTreeMap::new();
    for r in &report.results {
        for s in &r.scores {
            let entry = acc
                .entry((r.example_id.clone(), s.key.clone()))
                .or_insert((0.0, 0));
            entry.0 += s.score;
            entry.1 += 1;
        }
    }
    acc.into_iter()
        .map(|(k, (sum, n))| (k, sum / n as f64))
        .collect()
}

/// Outcome of running a [`RegressionGate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateReport {
    pub passed: bool,
    pub failures: Vec<String>,
}

impl GateReport {
    /// Returns `Ok(())` when the gate passed, or `Err(summary)` suitable for
    /// failing a CI step or `#[test]`.
    pub fn assert_passed(&self) -> Result<(), String> {
        if self.passed {
            Ok(())
        } else {
            Err(format!(
                "eval gate failed:\n- {}",
                self.failures.join("\n- ")
            ))
        }
    }
}

/// Declarative CI/CD gate over an [`ExperimentReport`] (and optional baseline).
#[derive(Debug, Clone, Default)]
pub struct RegressionGate {
    min_scores: Vec<(String, f64)>,
    max_regressions: Vec<(String, f64)>,
    max_error_rate: Option<f64>,
    max_p95_ms: Option<u64>,
}

impl RegressionGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Requires the mean (or summary score) of `key` to be at least `threshold`.
    pub fn min_score(mut self, key: impl Into<String>, threshold: f64) -> Self {
        self.min_scores.push((key.into(), threshold));
        self
    }

    /// Requires `candidate(key) >= baseline(key) - max_drop` when a baseline is
    /// provided.
    pub fn max_regression(mut self, key: impl Into<String>, max_drop: f64) -> Self {
        self.max_regressions.push((key.into(), max_drop.max(0.0)));
        self
    }

    /// Requires the fraction of errored examples to be at most `rate` (`0.0..=1.0`).
    pub fn max_error_rate(mut self, rate: f64) -> Self {
        self.max_error_rate = Some(rate.clamp(0.0, 1.0));
        self
    }

    /// Requires p95 latency across examples to be at most `ms`.
    pub fn max_p95_latency_ms(mut self, ms: u64) -> Self {
        self.max_p95_ms = Some(ms);
        self
    }

    /// Evaluates the gate against `candidate` and an optional `baseline`.
    pub fn check(
        &self,
        candidate: &ExperimentReport,
        baseline: Option<&ExperimentReport>,
    ) -> GateReport {
        let mut failures = Vec::new();

        let metric_value = |report: &ExperimentReport, key: &str| -> Option<f64> {
            report
                .aggregates
                .scores
                .get(key)
                .map(|a| a.mean)
                .or_else(|| {
                    report
                        .summary_scores
                        .iter()
                        .find(|s| s.key == key)
                        .map(|s| s.score)
                })
        };

        for (key, min) in &self.min_scores {
            match metric_value(candidate, key) {
                Some(v) if v + 1e-12 >= *min => {}
                Some(v) => failures.push(format!("`{key}` mean {v:.3} < required {min:.3}")),
                None => failures.push(format!("`{key}` missing from candidate report")),
            }
        }

        if let Some(base) = baseline {
            for (key, max_drop) in &self.max_regressions {
                if let (Some(bv), Some(cv)) =
                    (metric_value(base, key), metric_value(candidate, key))
                {
                    let drop = bv - cv;
                    if drop > *max_drop + 1e-12 {
                        failures.push(format!(
                            "`{key}` regressed by {drop:.3} ({bv:.3} → {cv:.3}, max allowed {max_drop:.3})"
                        ));
                    }
                }
            }
        }

        if let Some(max_err) = self.max_error_rate {
            if !candidate.results.is_empty() {
                let err_rate = candidate.aggregates.errors as f64 / candidate.results.len() as f64;
                if err_rate > max_err + 1e-12 {
                    failures.push(format!(
                        "error rate {:.3} ({}/{}) > max {:.3}",
                        err_rate,
                        candidate.aggregates.errors,
                        candidate.results.len(),
                        max_err
                    ));
                }
            }
        }

        if let Some(max_ms) = self.max_p95_ms {
            let p95 = percentile_ms(&candidate.results, 95);
            if p95 > max_ms {
                failures.push(format!("p95 latency {p95}ms > max {max_ms}ms"));
            }
        }

        GateReport {
            passed: failures.is_empty(),
            failures,
        }
    }
}
