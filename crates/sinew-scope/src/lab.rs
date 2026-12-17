//! Interactive experiment runner. Keep target and judge on the playground allow-list.
use crate::server::{parse_json, ApiError, ApiResult, AppState};
use axum::{body::Bytes, extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sinew_core::{ChatModel, ChatRequest, Message};
use sinew_eval::{
    as_text, Contains, Dataset, ExactMatch, Experiment, JsonFieldEquals, LlmJudge, NoPiiOrSecrets,
    NumericTolerance, RegexMatch,
};
use std::{collections::HashSet, sync::Arc, time::Duration};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Config {
    dataset: String,
    name: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    prompt: String,
    metrics: Vec<String>,
    #[serde(default)]
    pattern: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    tolerance: f64,
    #[serde(default)]
    judge: String,
    #[serde(default)]
    rubric: String,
    #[serde(default)]
    split: String,
    repetitions: usize,
    concurrency: usize,
    threshold: f64,
}

fn model(state: &AppState, spec: &str) -> Result<Arc<dyn ChatModel>, ApiError> {
    state
        .playground
        .resolve(spec)?
        .map_err(ApiError::bad_request)
}

fn validate(ds: &mut Dataset, c: &Config) -> Result<(), ApiError> {
    let bad = ApiError::bad_request;
    if c.name.trim().is_empty()
        || c.name.len() > 160
        || !(1..=10).contains(&c.repetitions)
        || !(1..=8).contains(&c.concurrency)
        || !(0.01..=1.0).contains(&c.threshold)
        || c.tolerance < 0.0
    {
        return Err(bad(
            "Check name, repetitions (1–10), concurrency (1–8), tolerance and threshold (0.01–1)",
        ));
    }
    if !c.split.is_empty() {
        ds.examples
            .retain(|e| e.metadata["split"].as_str() == Some(c.split.as_str()));
    }
    if ds.examples.is_empty() || ds.examples.len() * c.repetitions > 1000 {
        return Err(bad("Select 1–1000 cases including repetitions"));
    }
    if !c.model.is_empty() && !c.prompt.contains("{{input}}") {
        return Err(bad("Include {{input}} in the prompt"));
    }
    let mut ids = HashSet::new();
    let reference = c
        .metrics
        .iter()
        .any(|m| matches!(m.as_str(), "exact" | "contains" | "number" | "field"));
    for e in &ds.examples {
        if e.id.trim().is_empty() || !ids.insert(&e.id) {
            return Err(bad("Each case needs a unique id"));
        }
        if reference && e.reference.as_ref().is_none_or(Value::is_null) {
            return Err(bad("Missing reference for a selected metric"));
        }
        if c.model.is_empty() && e.inputs.get("output").is_none() {
            return Err(bad("Recorded mode requires inputs.output on every example"));
        }
    }
    if c.metrics.is_empty() || c.metrics.iter().collect::<HashSet<_>>().len() != c.metrics.len() {
        return Err(bad("Choose distinct metrics"));
    }
    Ok(())
}

pub(crate) async fn run(State(state): State<AppState>, body: Bytes) -> ApiResult<Value> {
    if body.len() > 65536 {
        return Err(ApiError::bad_request("Configuration exceeds 64 KiB"));
    }
    let c: Config = serde_json::from_value(parse_json(&body)?)
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let _permit = state.eval_slots.try_acquire().map_err(|_| {
        ApiError(
            StatusCode::TOO_MANY_REQUESTS,
            "Two experiments already running".into(),
        )
    })?;
    let mut ds = state
        .store
        .dataset(&c.dataset)
        .await?
        .ok_or_else(|| ApiError::not_found("dataset"))?;
    validate(&mut ds, &c)?;
    let target = if c.model.is_empty() {
        None
    } else {
        Some(model(&state, &c.model)?)
    };
    let mut experiment = Experiment::new(&ds)
        .name(&c.name)
        .repetitions(c.repetitions)
        .concurrency(c.concurrency);
    for metric in &c.metrics {
        experiment = match metric.as_str() {
            "exact" => experiment.evaluator(ExactMatch::new()),
            "contains" => experiment.evaluator(Contains::reference().ignore_case()),
            "number" => experiment.evaluator(NumericTolerance::absolute(c.tolerance)),
            "field" if !c.path.trim().is_empty() => {
                experiment.evaluator(JsonFieldEquals::new(&c.path))
            }
            "regex" if !c.pattern.is_empty() => experiment.evaluator(
                RegexMatch::new(&c.pattern).map_err(|e| ApiError::bad_request(e.to_string()))?,
            ),
            "privacy" => experiment.evaluator(NoPiiOrSecrets::new()),
            "judge" if !c.rubric.trim().is_empty() => {
                experiment.evaluator(LlmJudge::new(model(&state, &c.judge)?, &c.rubric))
            }
            _ => {
                return Err(ApiError::bad_request(format!(
                    "Unknown or incomplete metric: {metric}"
                )))
            }
        };
    }
    let deadline = state.playground.timeout;
    let template = c.prompt.clone();
    let task = experiment.run(move |inputs| {
        let target = target.clone();
        let prompt = template.clone();
        async move {
            let Some(target) = target else {
                return Ok::<Value, String>(inputs["output"].clone());
            };
            let input = inputs.get("input").unwrap_or(&inputs);
            let request = ChatRequest::new(vec![Message::user(
                prompt.replace("{{input}}", &as_text(input)),
            )]);
            let answer = tokio::time::timeout(deadline, target.chat(request))
                .await
                .map_err(|_| "Model timeout".to_string())?
                .map_err(|e| e.to_string())?;
            let text = answer.message.content;
            Ok(serde_json::from_str::<Value>(&text)
                .ok()
                .filter(|v| v.is_object() || v.is_array())
                .unwrap_or(Value::String(text)))
        }
    });
    let mut report = tokio::time::timeout(Duration::from_secs(900), task)
        .await
        .map_err(|_| {
            ApiError(
                StatusCode::GATEWAY_TIMEOUT,
                "Experiment exceeded 15 minutes".into(),
            )
        })?;
    let passed = report
        .results
        .iter()
        .filter(|r| {
            r.error.is_none()
                && r.scores.len() == c.metrics.len()
                && r.scores.iter().all(|s| s.score >= c.threshold)
        })
        .count();
    report.metadata = json!({"lab":c,"passed":passed,"snapshot":ds});
    state.store.put_experiment(&report).await?;
    Ok(Json(
        json!({"id":report.id,"passed":passed,"count":report.results.len()}),
    ))
}

pub(crate) async fn create(State(state): State<AppState>, body: Bytes) -> ApiResult<Value> {
    let ds: Dataset = serde_json::from_value(parse_json(&body)?)
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let mut ids = HashSet::new();
    if ds.name.trim().is_empty()
        || ds.name.len() > 160
        || ds.examples.is_empty()
        || ds.examples.iter().any(|e| {
            e.id.trim().is_empty() || !ids.insert(&e.id) || e.expected_trajectory.is_some()
        })
    {
        return Err(ApiError::bad_request(
            "Lab requires a name, examples with unique IDs and no trajectory labels",
        ));
    }
    if !state.store.create_dataset(&ds).await? {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "Dataset exists. Choose a new revision name.".into(),
        ));
    }
    Ok(Json(json!({"name":ds.name,"examples":ds.examples.len()})))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GateRequest {
    baseline: String,
    candidate: String,
    min_score: f64,
    max_drop: f64,
    max_latency_ms: u64,
}

type CaseMap<'a> = std::collections::BTreeMap<
    (&'a str, usize),
    (
        Value,
        &'a Option<Value>,
        std::collections::BTreeSet<&'a str>,
    ),
>;
fn comparable_rows(report: &sinew_eval::ExperimentReport) -> Result<CaseMap<'_>, ApiError> {
    let mut rows = std::collections::BTreeMap::new();
    let bad = ApiError::bad_request;
    let lab = &report.metadata["lab"];
    let metrics = lab["metrics"]
        .as_array()
        .ok_or_else(|| bad("Select two Eval lab experiments"))?;
    if metrics.is_empty() || report.results.is_empty() {
        return Err(bad("Empty experiment"));
    }
    for row in &report.results {
        let mut inputs = row.inputs.clone();
        if lab["model"] == "" && inputs.is_object() {
            inputs.as_object_mut().unwrap().remove("output");
        }
        let keys: std::collections::BTreeSet<_> =
            row.scores.iter().map(|s| s.key.as_str()).collect();
        if row.example_id.trim().is_empty()
            || row.error.is_some()
            || keys.len() != metrics.len()
            || keys.len() != row.scores.len()
            || row.scores.iter().any(|s| !(0.0..=1.0).contains(&s.score))
            || rows
                .insert(
                    (row.example_id.as_str(), row.repetition),
                    (inputs, &row.reference, keys),
                )
                .is_some()
        {
            return Err(bad(
                "Each case needs a unique ID per repetition and complete scores without errors",
            ));
        }
    }
    Ok(rows)
}

pub(crate) async fn gate(State(state): State<AppState>, body: Bytes) -> ApiResult<Value> {
    use sinew_eval::{Aggregates, RegressionGate};
    let bad = ApiError::bad_request;
    let req: GateRequest = serde_json::from_value(parse_json(&body)?)
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    if req.baseline == req.candidate
        || !(0.0..=1.0).contains(&req.min_score)
        || !(0.0..=1.0).contains(&req.max_drop)
        || req.max_latency_ms == 0
    {
        return Err(bad(
            "Choose distinct runs, thresholds from 0 to 1 and a positive latency limit",
        ));
    }
    let mut a = state
        .store
        .experiment(&req.baseline)
        .await?
        .ok_or_else(|| ApiError::not_found("baseline"))?;
    let mut b = state
        .store
        .experiment(&req.candidate)
        .await?
        .ok_or_else(|| ApiError::not_found("candidate"))?;
    if comparable_rows(&a)? != comparable_rows(&b)?
        || ["metrics", "pattern", "path", "tolerance", "judge", "rubric"]
            .iter()
            .any(|k| a.metadata["lab"][k] != b.metadata["lab"][k])
    {
        return Err(bad(
            "Use the same inputs, references, repetitions and evaluator settings",
        ));
    }
    a.aggregates = Aggregates::from_results(&a.results);
    b.aggregates = Aggregates::from_results(&b.results);
    let mut gate = RegressionGate::new()
        .max_error_rate(0.0)
        .max_p95_latency_ms(req.max_latency_ms);
    for key in b.aggregates.scores.keys() {
        gate = gate
            .min_score(key, req.min_score)
            .max_regression(key, req.max_drop);
    }
    Ok(Json(json!(gate.check(&b, Some(&a)))))
}
