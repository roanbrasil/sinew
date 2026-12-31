//! Test-time compute scaling (Best-of-N / adaptive sampling) and weak-verifier
//! ensembles (CS329A / Weaver-style calibrated aggregation).
//!
//! # Example
//!
//! ```
//! use async_trait::async_trait;
//! use sinew_core::test_time::{Verdict, Verifier, VerifierEnsemble, FnVerifier};
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() {
//! let ensemble = VerifierEnsemble::new()
//!     .with_hard(FnVerifier::new("non_empty", |s: &str| {
//!         if s.trim().is_empty() {
//!             Verdict::fail(0.0, "empty output")
//!         } else {
//!             Verdict::pass(1.0, "ok")
//!         }
//!     }))
//!     .with_weighted(1.0, FnVerifier::new("length", |s: &str| {
//!         let score = (s.len() as f64 / 20.0).min(1.0);
//!         Verdict::new(score, score >= 0.5, "length check")
//!     }));
//!
//! let v = ensemble.verify("hello world").await;
//! assert!(v.passed);
//! assert!(v.score >= 0.5);
//! # }
//! ```

use std::sync::Arc;

use async_trait::async_trait;

use crate::{ChatModel, ChatRequest, ChatResponse, Result};

/// Structured output from a [`Verifier`].
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    /// Normalized score in `[0.0, 1.0]`.
    pub score: f64,
    /// Whether the candidate passed this verifier.
    pub passed: bool,
    /// Human-readable feedback or reason.
    pub feedback: String,
}

impl Verdict {
    /// Creates a verdict, clamping `score` into `[0.0, 1.0]`.
    pub fn new(score: f64, passed: bool, feedback: impl Into<String>) -> Self {
        Self {
            score: score.clamp(0.0, 1.0),
            passed,
            feedback: feedback.into(),
        }
    }

    /// Creates a passing verdict.
    pub fn pass(score: f64, feedback: impl Into<String>) -> Self {
        Self::new(score, true, feedback)
    }

    /// Creates a failing verdict.
    pub fn fail(score: f64, feedback: impl Into<String>) -> Self {
        Self::new(score, false, feedback)
    }
}

/// Scores a candidate string with a normalized `[0.0, 1.0]` verdict.
#[async_trait]
pub trait Verifier: Send + Sync {
    /// Identifier for diagnostics and ensemble reports.
    fn name(&self) -> &str;

    /// Evaluates `candidate`.
    async fn verify(&self, candidate: &str) -> Verdict;
}

/// Synchronous closure-backed [`Verifier`].
pub struct FnVerifier<F> {
    name: String,
    f: F,
}

impl<F> FnVerifier<F>
where
    F: Fn(&str) -> Verdict + Send + Sync,
{
    /// Creates a new closure-backed verifier.
    pub fn new(name: impl Into<String>, f: F) -> Self {
        Self {
            name: name.into(),
            f,
        }
    }
}

#[async_trait]
impl<F> Verifier for FnVerifier<F>
where
    F: Fn(&str) -> Verdict + Send + Sync,
{
    fn name(&self) -> &str {
        &self.name
    }

    async fn verify(&self, candidate: &str) -> Verdict {
        (self.f)(candidate)
    }
}

#[derive(Clone)]
struct WeightedEntry {
    weight: f64,
    verifier: Arc<dyn Verifier>,
}

/// Weaver-style ensemble combining hard deterministic verifiers with weighted
/// weak verifiers.
///
/// If any hard verifier returns `passed == false`, the ensemble short-circuits
/// immediately with a failing verdict (`score = 0.0`).
#[derive(Default, Clone)]
pub struct VerifierEnsemble {
    hard: Vec<Arc<dyn Verifier>>,
    weighted: Vec<WeightedEntry>,
    pass_threshold: f64,
}

impl VerifierEnsemble {
    /// Creates an empty ensemble with a default pass threshold of `0.5`.
    pub fn new() -> Self {
        Self {
            hard: Vec::new(),
            weighted: Vec::new(),
            pass_threshold: 0.5,
        }
    }

    /// Sets the minimum weighted score required for `passed == true`.
    pub fn with_pass_threshold(mut self, threshold: f64) -> Self {
        self.pass_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    /// Adds a hard deterministic verifier that short-circuits on failure.
    pub fn with_hard(mut self, verifier: impl Verifier + 'static) -> Self {
        self.hard.push(Arc::new(verifier));
        self
    }

    /// Adds a calibrated weighted verifier.
    pub fn with_weighted(mut self, weight: f64, verifier: impl Verifier + 'static) -> Self {
        self.weighted.push(WeightedEntry {
            weight: weight.max(0.0),
            verifier: Arc::new(verifier),
        });
        self
    }

    /// Evaluates `candidate` against all hard and weighted verifiers.
    /// Hard verifiers run first and short-circuit on failure.
    pub async fn verify_all(&self, candidates: &[String]) -> Vec<Verdict> {
        let mut out = Vec::with_capacity(candidates.len());
        for c in candidates {
            out.push(self.verify(c).await);
        }
        out
    }

    /// Evaluates `candidate` against all hard and weighted verifiers.
    pub async fn verify(&self, candidate: &str) -> Verdict {
        for v in &self.hard {
            let verdict = v.verify(candidate).await;
            if !verdict.passed {
                return Verdict::fail(0.0, format!("[{}] {}", v.name(), verdict.feedback));
            }
        }

        if self.weighted.is_empty() {
            return Verdict::pass(1.0, "all hard verifiers passed");
        }

        let mut total_weight = 0.0;
        let mut weighted_sum = 0.0;
        let mut notes = Vec::with_capacity(self.weighted.len());

        for entry in &self.weighted {
            let verdict = entry.verifier.verify(candidate).await;
            total_weight += entry.weight;
            weighted_sum += entry.weight * verdict.score;
            notes.push(format!("[{}: {:.2}]", entry.verifier.name(), verdict.score));
        }

        let score = if total_weight > 0.0 {
            (weighted_sum / total_weight).clamp(0.0, 1.0)
        } else {
            0.0
        };

        Verdict::new(score, score >= self.pass_threshold, notes.join(" "))
    }
}

/// Outcome of a [`TestTimeScaler`] run.
#[derive(Debug, Clone)]
pub struct ScalingOutcome {
    /// Best-scoring model response.
    pub best: ChatResponse,
    /// Verdict for [`Self::best`].
    pub verdict: Verdict,
    /// Number of candidate samples actually generated.
    pub samples_used: usize,
    /// Whether sampling stopped early because `early_stop_threshold` was met.
    pub stopped_early: bool,
}

/// Best-of-N adaptive test-time compute scaler backed by a [`VerifierEnsemble`].
#[derive(Clone)]
pub struct TestTimeScaler {
    max_samples: usize,
    early_stop_threshold: f64,
    temperature_schedule: Vec<f32>,
    ensemble: VerifierEnsemble,
}

impl TestTimeScaler {
    /// Creates a scaler that generates up to `max_samples` candidates.
    pub fn new(max_samples: usize, ensemble: VerifierEnsemble) -> Self {
        Self {
            max_samples: max_samples.max(1),
            early_stop_threshold: 0.95,
            temperature_schedule: Vec::new(),
            ensemble,
        }
    }

    /// Stops generating further candidates once a candidate achieves at least
    /// `threshold` and passes all hard verifiers.
    pub fn with_early_stop(mut self, threshold: f64) -> Self {
        self.early_stop_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    /// Sets a per-sample temperature schedule. When shorter than `max_samples`,
    /// the last temperature is reused for remaining samples.
    pub fn with_temperatures(mut self, temperatures: impl Into<Vec<f32>>) -> Self {
        self.temperature_schedule = temperatures.into();
        self
    }

    fn temperature_for(&self, idx: usize) -> Option<f32> {
        if self.temperature_schedule.is_empty() {
            return None;
        }
        let pos = idx.min(self.temperature_schedule.len() - 1);
        Some(self.temperature_schedule[pos])
    }

    /// Samples up to `max_samples` responses from `model` and returns the
    /// highest-scoring candidate.
    pub async fn sample(
        &self,
        model: &dyn ChatModel,
        request: &ChatRequest,
    ) -> Result<ScalingOutcome> {
        let mut best: Option<(ChatResponse, Verdict)> = None;
        let mut samples_used = 0usize;
        let mut stopped_early = false;

        for idx in 0..self.max_samples {
            let mut req = request.clone();
            if let Some(temp) = self.temperature_for(idx) {
                req.temperature = Some(temp);
            }
            let resp = model.chat(req).await?;
            samples_used += 1;

            let verdict = self.ensemble.verify(&resp.message.content).await;
            let is_better = best
                .as_ref()
                .is_none_or(|(_, prev)| verdict.score > prev.score);
            if is_better {
                best = Some((resp, verdict.clone()));
            }

            if verdict.passed && verdict.score >= self.early_stop_threshold {
                stopped_early = true;
                break;
            }
        }

        let (best_resp, best_verdict) = best.expect("max_samples is always >= 1");
        Ok(ScalingOutcome {
            best: best_resp,
            verdict: best_verdict,
            samples_used,
            stopped_early,
        })
    }
}

/// Deterministic verifier that checks whether a candidate parses as valid JSON.
pub struct JsonVerifier {
    name: String,
}

impl JsonVerifier {
    /// Creates a new JSON-syntax verifier.
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

#[async_trait]
impl Verifier for JsonVerifier {
    fn name(&self) -> &str {
        &self.name
    }

    async fn verify(&self, candidate: &str) -> Verdict {
        match serde_json::from_str::<serde_json::Value>(candidate.trim()) {
            Ok(_) => Verdict::pass(1.0, "valid json"),
            Err(err) => Verdict::fail(0.0, format!("invalid json: {err}")),
        }
    }
}

/// Deterministic verifier that checks whether a candidate contains a
/// required substring (useful for format/assertion gates with zero LLM cost).
pub struct ContainsVerifier {
    name: String,
    needle: String,
}

impl ContainsVerifier {
    /// Creates a new substring verifier.
    pub fn new(name: impl Into<String>, needle: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            needle: needle.into(),
        }
    }
}

#[async_trait]
impl Verifier for ContainsVerifier {
    fn name(&self) -> &str {
        &self.name
    }

    async fn verify(&self, candidate: &str) -> Verdict {
        if candidate.contains(&self.needle) {
            Verdict::pass(1.0, format!("contains `{}`", self.needle))
        } else {
            Verdict::fail(0.0, format!("missing `{}`", self.needle))
        }
    }
}

/// Deterministic verifier that checks whether a candidate is non-empty after
/// trimming leading and trailing whitespace.
pub struct NonEmptyVerifier {
    name: String,
}

impl NonEmptyVerifier {
    /// Creates a new non-empty verifier.
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

#[async_trait]
impl Verifier for NonEmptyVerifier {
    fn name(&self) -> &str {
        &self.name
    }

    async fn verify(&self, candidate: &str) -> Verdict {
        if candidate.trim().is_empty() {
            Verdict::fail(0.0, "empty output")
        } else {
            Verdict::pass(1.0, "non-empty output")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct SeqModel {
        replies: Mutex<Vec<String>>,
    }

    impl SeqModel {
        fn new(replies: Vec<&str>) -> Self {
            Self {
                replies: Mutex::new(replies.into_iter().rev().map(String::from).collect()),
            }
        }
    }

    #[async_trait]
    impl ChatModel for SeqModel {
        fn name(&self) -> &str {
            "seq"
        }

        async fn chat(&self, _req: ChatRequest) -> Result<ChatResponse> {
            let text = self
                .replies
                .lock()
                .unwrap()
                .pop()
                .unwrap_or_else(|| String::from("fallback"));
            Ok(ChatResponse {
                message: crate::Message::assistant(text),
                usage: crate::Usage::default(),
                model: String::from("seq"),
            })
        }
    }

    #[tokio::test]
    async fn ensemble_short_circuits_on_hard_failure() {
        let ensemble = VerifierEnsemble::new()
            .with_hard(FnVerifier::new("must_have_json", |s| {
                if s.starts_with('{') {
                    Verdict::pass(1.0, "ok")
                } else {
                    Verdict::fail(0.0, "not json")
                }
            }))
            .with_weighted(
                1.0,
                FnVerifier::new("always_one", |_| Verdict::pass(1.0, "hi")),
            );

        let bad = ensemble.verify("plain text").await;
        assert!(!bad.passed);
        assert_eq!(bad.score, 0.0);
        assert!(bad.feedback.contains("must_have_json"));
    }

    #[tokio::test]
    async fn scaler_stops_early_when_threshold_met() {
        let model = SeqModel::new(vec!["bad", "perfect answer", "never called"]);
        let ensemble = VerifierEnsemble::new().with_weighted(
            1.0,
            FnVerifier::new("match", |s| {
                if s == "perfect answer" {
                    Verdict::pass(1.0, "exact")
                } else {
                    Verdict::fail(0.1, "miss")
                }
            }),
        );

        let scaler = TestTimeScaler::new(3, ensemble)
            .with_early_stop(0.95)
            .with_temperatures(vec![0.0, 0.7]);

        let outcome = scaler
            .sample(&model, &ChatRequest::new(vec![crate::Message::user("hi")]))
            .await
            .unwrap();

        assert_eq!(outcome.best.message.content, "perfect answer");
        assert_eq!(outcome.samples_used, 2);
        assert!(outcome.stopped_early);
    }

    #[tokio::test]
    async fn non_empty_verifier_checks_trimmed_content() {
        let verifier = NonEmptyVerifier::new("non_empty");
        assert_eq!(verifier.name(), "non_empty");

        let empty = verifier.verify("   \n\t  ").await;
        assert!(!empty.passed);
        assert_eq!(empty.score, 0.0);

        let ok = verifier.verify("  hello  ").await;
        assert!(ok.passed);
        assert_eq!(ok.score, 1.0);
    }
}
