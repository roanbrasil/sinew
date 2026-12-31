//! Braintrust / Promptfoo-style baseline comparison and CI/CD regression gates.
//!
//! Compare a candidate [`ExperimentReport`] against a saved baseline with
//! [`compare_experiments`], and enforce quality, regression, error-rate, and
//! tail-latency thresholds in CI with [`RegressionGate`].

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::{reliability::percentile_ms, ExampleResult, ExperimentReport};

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

/// Baseline cases without a counterpart in the candidate, and the candidate
/// rows of the others. Cases match by id, or by equal inputs because datasets
/// without ids get new ones each time they are loaded.
fn match_cases<'a>(
    baseline: &'a ExperimentReport,
    candidate: &'a ExperimentReport,
) -> (Vec<&'a str>, BTreeMap<&'a str, Vec<&'a ExampleResult>>) {
    let mut by_id: HashMap<&str, Vec<&ExampleResult>> = HashMap::new();
    let mut by_inputs: HashMap<String, Vec<&ExampleResult>> = HashMap::new();
    for r in &candidate.results {
        by_id.entry(&r.example_id).or_default().push(r);
        by_inputs.entry(r.inputs.to_string()).or_default().push(r);
    }
    let mut missing = Vec::new();
    let mut matched = BTreeMap::new();
    for r in &baseline.results {
        let id = r.example_id.as_str();
        if matched.contains_key(id) || missing.contains(&id) {
            continue;
        }
        let rows = by_id
            .get(id)
            .or_else(|| by_inputs.get(&r.inputs.to_string()));
        match rows {
            Some(rows) => {
                matched.insert(id, rows.clone());
            }
            None => missing.push(id),
        }
    }
    (missing, matched)
}

/// `3 (a, b, c)`, with at most ten ids.
fn list_cases(ids: &[&str]) -> String {
    let mut shown = ids[..ids.len().min(10)].join(", ");
    if ids.len() > 10 {
        shown.push_str(", ...");
    }
    format!("{} ({shown})", ids.len())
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
///
/// What cannot be compared fails: a candidate without results, a metric that
/// is missing from a report, and, with a baseline, cases that the candidate
/// did not run or did not score (see
/// [`allow_missing_cases`](Self::allow_missing_cases)).
#[derive(Debug, Clone, Default)]
pub struct RegressionGate {
    min_scores: Vec<(String, f64)>,
    max_regressions: Vec<(String, f64)>,
    max_error_rate: Option<f64>,
    max_p95_ms: Option<u64>,
    allow_missing_cases: bool,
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

    /// Requires `candidate(key) >= baseline(key) - max_drop`. Fails without a
    /// baseline, or when either report lacks `key`.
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

    /// Accepts a candidate that did not run or did not score some cases of the
    /// baseline, e.g. after removing them from the dataset on purpose.
    pub fn allow_missing_cases(mut self) -> Self {
        self.allow_missing_cases = true;
        self
    }

    /// Baseline cases that the candidate did not run, or did not score on a
    /// metric of this gate.
    fn missing_cases(
        &self,
        candidate: &ExperimentReport,
        baseline: &ExperimentReport,
    ) -> Vec<String> {
        let mut failures = Vec::new();
        let (missing, matched) = match_cases(baseline, candidate);
        if !missing.is_empty() {
            failures.push(format!(
                "baseline cases missing from candidate report: {}",
                list_cases(&missing)
            ));
        }
        let keys: std::collections::BTreeSet<&str> = self
            .min_scores
            .iter()
            .chain(&self.max_regressions)
            .map(|(k, _)| k.as_str())
            .filter(|k| candidate.aggregates.scores.contains_key(*k))
            .collect();
        for key in keys {
            let mut unscored: Vec<&str> = Vec::new();
            for r in &baseline.results {
                let id = r.example_id.as_str();
                let Some(rows) = matched.get(id) else {
                    continue;
                };
                // With a maximum error rate, that check judges failed cases.
                let excused =
                    self.max_error_rate.is_some() && rows.iter().all(|c| c.error.is_some());
                if r.score(key).is_some()
                    && !excused
                    && rows.iter().all(|c| c.score(key).is_none())
                    && !unscored.contains(&id)
                {
                    unscored.push(id);
                }
            }
            if !unscored.is_empty() {
                failures.push(format!(
                    "`{key}` not scored for baseline cases: {}",
                    list_cases(&unscored)
                ));
            }
        }
        failures
    }

    /// Evaluates the gate against `candidate` and an optional `baseline`.
    pub fn check(
        &self,
        candidate: &ExperimentReport,
        baseline: Option<&ExperimentReport>,
    ) -> GateReport {
        let mut failures = Vec::new();
        if candidate.results.is_empty() {
            failures.push("candidate report has no results".to_string());
        }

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

        for (key, max_drop) in &self.max_regressions {
            let Some(base) = baseline else {
                failures.push(format!("`{key}` regression check needs a baseline"));
                continue;
            };
            match (metric_value(base, key), metric_value(candidate, key)) {
                (Some(bv), Some(cv)) => {
                    let drop = bv - cv;
                    if drop.is_nan() || drop > *max_drop + 1e-12 {
                        failures.push(format!(
                            "`{key}` regressed by {drop:.3} ({bv:.3} → {cv:.3}, max allowed {max_drop:.3})"
                        ));
                    }
                }
                (None, _) => failures.push(format!("`{key}` missing from baseline report")),
                // `min_score` on the same key already reported it.
                (_, None) if self.min_scores.iter().any(|(k, _)| k == key) => {}
                (_, None) => failures.push(format!("`{key}` missing from candidate report")),
            }
        }

        if let Some(base) = baseline.filter(|_| !self.allow_missing_cases) {
            if !candidate.results.is_empty() {
                failures.extend(self.missing_cases(candidate, base));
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{Aggregates, Score};

    /// One row per `(id, score)`; `None` is a case without a score.
    fn report(rows: &[(&str, Option<f64>)]) -> ExperimentReport {
        let results: Vec<ExampleResult> = rows
            .iter()
            .enumerate()
            .map(|(index, (id, score))| ExampleResult {
                example_id: (*id).into(),
                index,
                repetition: 0,
                inputs: json!({ "case": id }),
                reference: None,
                output: None,
                error: None,
                latency_ms: 1,
                scores: score.iter().map(|s| Score::new("m", *s)).collect(),
            })
            .collect();
        ExperimentReport {
            id: "r".into(),
            name: "r".into(),
            dataset: "d".into(),
            created_ms: 0,
            metadata: json!({}),
            aggregates: Aggregates::from_results(&results),
            results,
            summary_scores: Vec::new(),
            repetitions: 1,
        }
    }

    fn gate() -> RegressionGate {
        RegressionGate::new().max_regression("m", 0.05)
    }

    #[test]
    fn regression_check_fails_when_it_cannot_compare() {
        let scored = report(&[("a", Some(0.9))]);
        let unscored = report(&[("a", None)]);
        assert!(gate().check(&scored, Some(&scored)).passed);
        assert_eq!(
            gate().check(&scored, None).failures,
            ["`m` regression check needs a baseline"]
        );
        assert_eq!(
            gate().check(&unscored, Some(&scored)).failures,
            ["`m` missing from candidate report"]
        );
        assert_eq!(
            gate().check(&scored, Some(&unscored)).failures,
            ["`m` missing from baseline report"]
        );
        let nan = report(&[("a", Some(f64::NAN))]);
        assert!(!gate().check(&nan, Some(&scored)).passed);
    }

    #[test]
    fn an_empty_candidate_never_passes() {
        let gate = RegressionGate::new()
            .max_error_rate(0.0)
            .max_p95_latency_ms(100)
            .allow_missing_cases();
        assert_eq!(
            gate.check(&report(&[]), None).failures,
            ["candidate report has no results"]
        );
    }

    #[test]
    fn dropping_hard_cases_fails_unless_it_is_allowed() {
        let base = report(&[("a", Some(1.0)), ("b", Some(0.0)), ("c", Some(0.0))]);
        let easy = report(&[("a", Some(1.0)), ("b", None)]);
        assert_eq!(
            gate().check(&easy, Some(&base)).failures,
            [
                "baseline cases missing from candidate report: 1 (c)",
                "`m` not scored for baseline cases: 1 (b)"
            ]
        );
        assert!(
            gate()
                .allow_missing_cases()
                .check(&easy, Some(&base))
                .passed
        );
        // New cases in the candidate are fine.
        assert!(
            gate()
                .check(&base, Some(&report(&[("a", Some(0.3))])))
                .passed
        );
    }

    #[test]
    fn cases_match_by_inputs_when_the_ids_are_new() {
        let base = report(&[("a", Some(1.0)), ("b", Some(1.0))]);
        let mut again = base.clone();
        for (i, r) in again.results.iter_mut().enumerate() {
            r.example_id = format!("generated-{i}");
        }
        assert!(gate().check(&again, Some(&base)).passed);
    }

    #[test]
    fn the_error_rate_judges_failed_cases_when_it_is_set() {
        let base = report(&[("a", Some(1.0)), ("b", Some(1.0))]);
        let mut failed = report(&[("a", Some(1.0)), ("b", None)]);
        failed.results[1].error = Some("timeout".into());
        failed.aggregates = Aggregates::from_results(&failed.results);
        assert!(!gate().check(&failed, Some(&base)).passed);
        assert!(
            gate()
                .max_error_rate(0.5)
                .check(&failed, Some(&base))
                .passed
        );
        assert!(
            !gate()
                .max_error_rate(0.1)
                .check(&failed, Some(&base))
                .passed
        );
    }
}
