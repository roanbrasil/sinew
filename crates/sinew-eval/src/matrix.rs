//! Promptfoo-style multi-model / multi-prompt matrix runner.
//!
//! Runs the same [`Dataset`] and [`Evaluator`]s across a named list of
//! candidate targets (models, prompts, or agent configurations) and produces a
//! side-by-side [`MatrixReport`] with per-metric winners and a Markdown table.

use std::collections::BTreeSet;
use std::fmt::Display;
use std::future::Future;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{evaluate, reliability::percentile_ms, Dataset, Evaluator, ExperimentReport};

/// One row (candidate model / prompt) in a [`MatrixReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixEntry {
    pub label: String,
    pub report: ExperimentReport,
    pub p95_ms: u64,
}

/// Side-by-side evaluation matrix across multiple candidate targets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixReport {
    pub dataset_name: String,
    pub entries: Vec<MatrixEntry>,
}

impl MatrixReport {
    /// Returns the label of the highest-scoring candidate for `metric` (ties
    /// broken by lower p95 latency, then earlier entry).
    pub fn winner(&self, metric: &str) -> Option<&str> {
        self.entries
            .iter()
            .filter_map(|e| {
                let score = e.report.aggregates.scores.get(metric)?.mean;
                Some((score, e.p95_ms, e.label.as_str()))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)))
            .map(|(_, _, label)| label)
    }

    /// Renders a Promptfoo-style Markdown comparison table.
    pub fn to_markdown(&self) -> String {
        let mut metrics: BTreeSet<String> = BTreeSet::new();
        for e in &self.entries {
            for k in e.report.aggregates.scores.keys() {
                metrics.insert(k.clone());
            }
        }
        let metrics: Vec<String> = metrics.into_iter().collect();
        let mut out = format!("### Eval matrix: `{}`\n\n| Candidate |", self.dataset_name);
        for m in &metrics {
            out.push_str(&format!(" `{m}` |"));
        }
        out.push_str(" Errors | p95 |\n| --- |");
        for _ in &metrics {
            out.push_str(" ---: |");
        }
        out.push_str(" ---: | ---: |\n");

        for e in &self.entries {
            out.push_str(&format!("| `{}` |", e.label));
            for m in &metrics {
                match e.report.aggregates.scores.get(m) {
                    Some(agg) => out.push_str(&format!(" {:.3} |", agg.mean)),
                    None => out.push_str(" - |"),
                }
            }
            out.push_str(&format!(
                " {} | {}ms |\n",
                e.report.aggregates.errors, e.p95_ms
            ));
        }
        out
    }
}

/// Evaluates every `(label, target)` candidate in `candidates` against the same
/// `dataset` and `evaluators`.
pub async fn evaluate_matrix<F, Fut, E>(
    dataset: &Dataset,
    candidates: Vec<(String, F)>,
    evaluators: &[Box<dyn Evaluator>],
    concurrency: usize,
) -> MatrixReport
where
    F: Fn(Value) -> Fut + Send + Sync,
    Fut: Future<Output = Result<Value, E>> + Send,
    E: Display,
{
    let mut entries = Vec::with_capacity(candidates.len());
    for (label, target) in candidates {
        let mut report = evaluate(target, dataset, evaluators, concurrency).await;
        report.name = label.clone();
        let p95_ms = percentile_ms(&report.results, 95);
        entries.push(MatrixEntry {
            label,
            report,
            p95_ms,
        });
    }
    MatrixReport {
        dataset_name: dataset.name.clone(),
        entries,
    }
}
