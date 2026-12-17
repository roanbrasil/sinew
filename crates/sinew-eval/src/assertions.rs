//! Modern eval assertions and verifiers inspired by Promptfoo, DeepEval,
//! DMN, and Stanford CS329A (*Weaver* weak-verifier ensembles).
//!
//! - [`JsonSchemaEvaluator`]: deterministic JSON Schema check (0 tokens).
//! - [`DmnEvaluator`]: deterministic DMN decision-table verifier (0 tokens).
//! - [`NoPiiOrSecrets`]: deterministic check against PII and secret leaks
//!   using `sinew-core`'s built-in redactors (0 tokens).
//! - [`GEval`]: DeepEval-style rubric evaluator with explicit evaluation steps
//!   and structured 1–5 (or custom scale) scoring.
//! - [`WeightedEnsemble`]: *Weaver*-style verifier ensemble combining weighted
//!   evaluators with optional **hard gates** (short-circuiting expensive LLM
//!   judges when a deterministic verifier fails).

use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use sinew_core::{
    dmn::DecisionTable,
    guardrails::{Guardrail, GuardrailStage, GuardrailVerdict, PiiRedactor, SecretRedactor},
    structured::validate as validate_schema,
    ChatModel, ChatRequest, Message, StructuredMode, StructuredOutput,
};

use crate::{as_text, EvalInput, Evaluator, Score};

/// Validates the output (or a parsed JSON string) against a JSON Schema
/// (0 tokens, Promptfoo-style `is-json` / schema assertion).
pub struct JsonSchemaEvaluator {
    name: String,
    schema: Value,
}

impl JsonSchemaEvaluator {
    pub fn new(schema: Value) -> Self {
        Self {
            name: "json_schema".into(),
            schema,
        }
    }

    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
}

#[async_trait]
impl Evaluator for JsonSchemaEvaluator {
    fn name(&self) -> &str {
        &self.name
    }

    async fn evaluate(&self, input: EvalInput<'_>) -> Score {
        let parsed;
        let value = match input.output {
            Value::String(s) => match serde_json::from_str::<Value>(s.trim()) {
                Ok(v) => {
                    parsed = v;
                    &parsed
                }
                Err(e) => {
                    return Score::new(&self.name, 0.0)
                        .with_reason(format!("output is not valid JSON: {e}"));
                }
            },
            other => other,
        };
        match validate_schema(&self.schema, value, "$") {
            Ok(()) => Score::pass(&self.name, true),
            Err(reason) => Score::new(&self.name, 0.0).with_reason(reason),
        }
    }
}

/// Evaluates a deterministic DMN [`DecisionTable`] against `{inputs, output, reference}`
/// at zero token cost.
///
/// The table should return an object with a numeric `score` (`[0.0, 1.0]`) or
/// boolean `pass` field (and optional `reason` string). If no rule matches,
/// scores `0.0`.
pub struct DmnEvaluator {
    name: String,
    table: DecisionTable,
}

impl DmnEvaluator {
    pub fn new(table: DecisionTable) -> Self {
        let name = format!("dmn:{}", table.name);
        Self { name, table }
    }

    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
}

#[async_trait]
impl Evaluator for DmnEvaluator {
    fn name(&self) -> &str {
        &self.name
    }

    async fn evaluate(&self, input: EvalInput<'_>) -> Score {
        let payload = json!({
            "inputs": input.inputs,
            "output": input.output,
            "reference": input.reference.cloned().unwrap_or(Value::Null),
        });
        let res = match self.table.evaluate(&payload) {
            Ok(r) => r,
            Err(e) => return Score::new(&self.name, 0.0).with_reason(e.to_string()),
        };
        if !res.matched() {
            return Score::new(&self.name, 0.0).with_reason("no DMN rule matched");
        }
        let reason = res
            .output
            .get("reason")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| {
                res.matched_rules
                    .first()
                    .and_then(|r| r.description.clone())
            });
        let score = if let Some(s) = res.output.get("score").and_then(Value::as_f64) {
            s
        } else if let Some(b) = res.output.get("pass").and_then(Value::as_bool) {
            if b {
                1.0
            } else {
                0.0
            }
        } else {
            return Score::new(&self.name, 0.0)
                .with_reason("DMN output must contain numeric `score` or boolean `pass`");
        };
        let mut sc = Score::new(&self.name, score);
        if let Some(r) = reason {
            sc = sc.with_reason(r);
        }
        sc
    }
}

/// Deterministic check asserting the output leaks neither PII (emails, cards,
/// phones) nor secrets (API keys, JWTs, PEM keys) (0 tokens, Promptfoo-style).
pub struct NoPiiOrSecrets {
    name: String,
    check_pii: bool,
    check_secrets: bool,
}

impl Default for NoPiiOrSecrets {
    fn default() -> Self {
        Self::new()
    }
}

impl NoPiiOrSecrets {
    pub fn new() -> Self {
        Self {
            name: "no_pii_or_secrets".into(),
            check_pii: true,
            check_secrets: true,
        }
    }

    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    pub fn check_pii(mut self, yes: bool) -> Self {
        self.check_pii = yes;
        self
    }

    pub fn check_secrets(mut self, yes: bool) -> Self {
        self.check_secrets = yes;
        self
    }
}

#[async_trait]
impl Evaluator for NoPiiOrSecrets {
    fn name(&self) -> &str {
        &self.name
    }

    async fn evaluate(&self, input: EvalInput<'_>) -> Score {
        let text = as_text(input.output);
        let mut findings = Vec::new();
        if self.check_secrets {
            if let GuardrailVerdict::Modify(_) | GuardrailVerdict::Block(_) =
                SecretRedactor::new().check(GuardrailStage::Output, &text)
            {
                findings.push("secret detected");
            }
        }
        if self.check_pii {
            if let GuardrailVerdict::Modify(_) | GuardrailVerdict::Block(_) =
                PiiRedactor::new().check(GuardrailStage::Output, &text)
            {
                findings.push("PII detected");
            }
        }
        if findings.is_empty() {
            Score::pass(&self.name, true)
        } else {
            Score::new(&self.name, 0.0).with_reason(findings.join("; "))
        }
    }
}

/// DeepEval-style **G-Eval** rubric evaluator: grades an output against
/// explicit criteria and step-by-step evaluation instructions on a discrete
/// scale (default `1..=5`), normalized to `[0.0, 1.0]` via [`StructuredOutput`].
pub struct GEval {
    name: String,
    model: Arc<dyn ChatModel>,
    criteria: String,
    steps: Vec<String>,
    max_rating: u8,
    mode: StructuredMode,
}

#[derive(Deserialize)]
struct GEvalReply {
    rating: f64,
    reason: String,
}

impl GEval {
    pub fn new(
        name: impl Into<String>,
        model: Arc<dyn ChatModel>,
        criteria: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            model,
            criteria: criteria.into(),
            steps: Vec::new(),
            max_rating: 5,
            mode: StructuredMode::Tool,
        }
    }

    /// Explicit evaluation steps shown to the judge before scoring.
    pub fn steps<I, S>(mut self, steps: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.steps = steps.into_iter().map(Into::into).collect();
        self
    }

    /// Maximum rating on the `1..=max_rating` scale (default `5`).
    pub fn max_rating(mut self, max: u8) -> Self {
        self.max_rating = max.max(2);
        self
    }

    pub fn with_mode(mut self, mode: StructuredMode) -> Self {
        self.mode = mode;
        self
    }
}

#[async_trait]
impl Evaluator for GEval {
    fn name(&self) -> &str {
        &self.name
    }

    async fn evaluate(&self, input: EvalInput<'_>) -> Score {
        let mut system = format!(
            "You are a strict rubric evaluator. Grade the output from 1 to {} based on the criteria.\n\nCriteria:\n{}",
            self.max_rating, self.criteria
        );
        if !self.steps.is_empty() {
            system.push_str("\n\nEvaluation steps:\n");
            for (i, step) in self.steps.iter().enumerate() {
                system.push_str(&format!("{}. {step}\n", i + 1));
            }
        }
        let mut user = format!(
            "Inputs:\n{}\n\nOutput:\n{}",
            as_text(input.inputs),
            as_text(input.output)
        );
        if let Some(reference) = input.reference {
            user.push_str(&format!("\n\nReference:\n{}", as_text(reference)));
        }
        let schema = json!({
            "type": "object",
            "properties": {
                "rating": {
                    "type": "number",
                    "description": format!("Score from 1 (worst) to {} (best).", self.max_rating)
                },
                "reason": {
                    "type": "string",
                    "description": "Concise justification following the evaluation steps."
                }
            },
            "required": ["rating", "reason"]
        });
        let req = ChatRequest::new(vec![Message::system(system), Message::user(user)])
            .with_temperature(0.0);
        match StructuredOutput::new("geval_score", schema)
            .with_mode(self.mode)
            .generate::<GEvalReply, _>(self.model.as_ref(), req)
            .await
        {
            Ok(reply) => {
                let max = f64::from(self.max_rating);
                let clamped = reply.rating.clamp(1.0, max);
                let norm = (clamped - 1.0) / (max - 1.0);
                Score::new(&self.name, norm)
                    .with_reason(format!("rating {clamped:.1}/{max:.0}: {}", reply.reason))
            }
            Err(e) => Score::new(&self.name, 0.0).with_reason(format!("geval error: {e}")),
        }
    }
}

/// *Weaver*-style weighted verifier ensemble (CS329A): combines multiple
/// [`Evaluator`]s with calibration weights and optional **hard gates**.
///
/// Hard gates run first (typically fast, 0-token deterministic verifiers like
/// [`JsonSchemaEvaluator`], [`DmnEvaluator`], or [`NoPiiOrSecrets`]). If any
/// hard gate scores below its `min_score`, the ensemble short-circuits to `0.0`
/// without invoking downstream LLM judges — saving tokens and enforcing strict
/// invariants.
pub struct WeightedEnsemble {
    name: String,
    hard_gates: Vec<(Box<dyn Evaluator>, f64)>,
    weighted: Vec<(Box<dyn Evaluator>, f64)>,
}

impl WeightedEnsemble {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            hard_gates: Vec::new(),
            weighted: Vec::new(),
        }
    }

    /// Adds a hard gate: if `eval` scores below `min_score`, the ensemble
    /// immediately returns `0.0` without running remaining evaluators.
    pub fn hard_gate(mut self, eval: impl Evaluator + 'static, min_score: f64) -> Self {
        self.hard_gates.push((Box::new(eval), min_score));
        self
    }

    /// Adds a weighted evaluator to the ensemble average.
    pub fn with(mut self, eval: impl Evaluator + 'static, weight: f64) -> Self {
        self.weighted.push((Box::new(eval), weight.max(0.0)));
        self
    }
}

#[async_trait]
impl Evaluator for WeightedEnsemble {
    fn name(&self) -> &str {
        &self.name
    }

    async fn evaluate(&self, input: EvalInput<'_>) -> Score {
        for (gate, min_score) in &self.hard_gates {
            let s = gate.evaluate(input).await;
            if s.score < *min_score {
                let why = s
                    .reason
                    .unwrap_or_else(|| format!("score {:.2} < {:.2}", s.score, min_score));
                return Score::new(&self.name, 0.0)
                    .with_reason(format!("hard gate `{}` failed: {why}", gate.name()));
            }
        }
        if self.weighted.is_empty() {
            return Score::pass(&self.name, true);
        }
        let mut num = 0.0;
        let mut den = 0.0;
        let mut parts = Vec::with_capacity(self.weighted.len());
        for (ev, w) in &self.weighted {
            let s = ev.evaluate(input).await;
            num += s.score * *w;
            den += *w;
            parts.push(format!("{}={:.2} (w={:.1})", ev.name(), s.score, w));
        }
        let score = if den > 0.0 { num / den } else { 0.0 };
        Score::new(&self.name, score).with_reason(parts.join(", "))
    }
}
