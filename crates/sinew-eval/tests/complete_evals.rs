//! Integration tests for the complete evals suite:
//! - Deterministic assertions: `JsonSchemaEvaluator`, `DmnEvaluator`, `NoPiiOrSecrets`
//! - Rubric judge: `GEval`
//! - CS329A *Weaver*-style `WeightedEnsemble` with hard-gate short-circuiting
//! - Reliability metrics: `PassAtK`, `PassPowerK`, `LatencyPercentile`
//! - CI/CD baseline comparison & `RegressionGate`
//! - Promptfoo-style `evaluate_matrix`

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use serde_json::{json, Value};
use sinew_core::{
    dmn::{DecisionTable, HitPolicy},
    mock::ScriptedModel,
    Message, ToolCall,
};
use sinew_eval::{
    compare_experiments, evaluate, evaluate_matrix, Contains, Dataset, DmnEvaluator, EvalInput,
    Evaluator, ExactMatch, Experiment, GEval, JsonSchemaEvaluator, LatencyPercentile,
    NoPiiOrSecrets, PassAtK, PassPowerK, RegressionGate, WeightedEnsemble,
};

#[tokio::test]
async fn json_schema_dmn_and_no_pii_or_secrets_evaluators() {
    let schema_eval = JsonSchemaEvaluator::new(json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["answer", "confidence"]
    }));
    let ok = schema_eval
        .evaluate(EvalInput {
            inputs: &json!({}),
            output: &json!({"answer": "42", "confidence": 0.9}),
            reference: None,
        })
        .await;
    assert_eq!(ok.score, 1.0);
    let bad = schema_eval
        .evaluate(EvalInput {
            inputs: &json!({}),
            output: &json!("not json"),
            reference: None,
        })
        .await;
    assert_eq!(bad.score, 0.0);

    // DMN deterministic evaluator (0 tokens)
    let table = DecisionTable::new("discount_check")
        .hit_policy(HitPolicy::First)
        .input("inputs.tier")
        .input("output.discount")
        .output("pass")
        .output("reason")
        .rule(
            [r#""vip""#, "[15..30]"],
            [json!(true), json!("valid VIP discount")],
        )
        .rule(["-", "-"], [json!(false), json!("discount out of policy")]);
    let dmn_eval = DmnEvaluator::new(table);
    let s1 = dmn_eval
        .evaluate(EvalInput {
            inputs: &json!({"tier": "vip"}),
            output: &json!({"discount": 20}),
            reference: None,
        })
        .await;
    assert_eq!(s1.score, 1.0);
    let s2 = dmn_eval
        .evaluate(EvalInput {
            inputs: &json!({"tier": "vip"}),
            output: &json!({"discount": 50}),
            reference: None,
        })
        .await;
    assert_eq!(s2.score, 0.0);

    // NoPiiOrSecrets
    let pii = NoPiiOrSecrets::new();
    assert_eq!(
        pii.evaluate(EvalInput {
            inputs: &json!({}),
            output: &json!("Order #123 shipped."),
            reference: None,
        })
        .await
        .score,
        1.0
    );
    let leaked = pii
        .evaluate(EvalInput {
            inputs: &json!({}),
            output: &json!("Contact ana@example.com with key sk-proj-1234567890abcdefghijklmnop"),
            reference: None,
        })
        .await;
    assert_eq!(leaked.score, 0.0);
    assert!(leaked.reason.unwrap().contains("PII"));
}

#[tokio::test]
async fn geval_and_weighted_ensemble_short_circuit_hard_gates() {
    let judge_model = Arc::new(ScriptedModel::new([Message::assistant_with_tools(
        "",
        vec![ToolCall {
            id: "g1".into(),
            name: "geval_score".into(),
            arguments: json!({"rating": 4, "reason": "clear and accurate"}),
        }],
    )]));
    let geval = GEval::new("clarity", judge_model.clone(), "Evaluate clarity.")
        .steps(["Check conciseness.", "Check factual accuracy."]);

    let ensemble = WeightedEnsemble::new("weaver_check")
        .hard_gate(NoPiiOrSecrets::new(), 1.0)
        .with(Contains::reference(), 1.0)
        .with(geval, 2.0);

    // Hard gate fails -> LLM judge is NOT called (0 tokens spent!).
    let blocked = ensemble
        .evaluate(EvalInput {
            inputs: &json!("q"),
            output: &json!("Email me at bob@example.com"),
            reference: Some(&json!("Paris")),
        })
        .await;
    assert_eq!(blocked.score, 0.0);
    assert!(blocked.reason.unwrap().contains("hard gate"));
    assert_eq!(judge_model.requests().len(), 0);

    // Hard gate passes -> weighted average: (1.0 * 1.0 + 0.75 * 2.0) / 3.0 = 0.8333...
    let passed = ensemble
        .evaluate(EvalInput {
            inputs: &json!("capital?"),
            output: &json!("The capital is Paris."),
            reference: Some(&json!("Paris")),
        })
        .await;
    assert!((passed.score - (2.5 / 3.0)).abs() < 1e-6, "{passed:?}");
    assert_eq!(judge_model.requests().len(), 1);
}

#[tokio::test]
async fn pass_at_k_pass_power_k_and_latency_percentile() {
    let mut ds = Dataset::new("reliability");
    ds.push(json!("q1"), Some(json!("ok")));

    let counter = Arc::new(AtomicUsize::new(0));
    let report = Experiment::new(&ds)
        .name("flaky")
        .repetitions(4)
        .evaluator(ExactMatch::new())
        .summary_evaluator(PassAtK::new("exact_match", 1.0, 2))
        .summary_evaluator(PassPowerK::new("exact_match", 1.0, 2))
        .summary_evaluator(LatencyPercentile::p95(5_000))
        .run({
            let c = counter.clone();
            move |_| {
                let n = c.fetch_add(1, Ordering::SeqCst);
                // 2 of 4 repetitions succeed (50% pass rate).
                async move {
                    Ok::<_, String>(if n.is_multiple_of(2) {
                        json!("ok")
                    } else {
                        json!("no")
                    })
                }
            }
        })
        .await;

    // For n=4, c=2, k=2:
    // pass@2 = 1 - C(2,2)/C(4,2) = 1 - 1/6 = 5/6 ≈ 0.8333
    // pass^2 = (2/4)^2 = 0.25
    let find_summary = |key: &str| {
        report
            .summary_scores
            .iter()
            .find(|s| s.key == key)
            .unwrap()
            .score
    };
    let pat2 = find_summary("pass@2:exact_match");
    let ppow2 = find_summary("pass^2:exact_match");
    assert!((pat2 - 5.0 / 6.0).abs() < 1e-6, "pat2={pat2}");
    assert!((ppow2 - 0.25).abs() < 1e-6, "ppow2={ppow2}");
    assert_eq!(find_summary("latency_p95_ms"), 1.0);
}

#[tokio::test]
async fn baseline_comparison_regression_gate_and_matrix_runner() {
    let mut ds = Dataset::new("capitals");
    ds.push(json!({"country": "France"}), Some(json!("Paris")));
    ds.push(json!({"country": "Brazil"}), Some(json!("Brasilia")));

    let evals: Vec<Box<dyn Evaluator>> = vec![Box::new(ExactMatch::new())];

    let baseline = evaluate(
        |i: Value| async move {
            Ok::<_, String>(match i["country"].as_str() {
                Some("France") => json!("Paris"),
                _ => json!("Brasilia"),
            })
        },
        &ds,
        &evals,
        2,
    )
    .await;

    let regressed = evaluate(
        |i: Value| async move {
            Ok::<_, String>(match i["country"].as_str() {
                Some("France") => json!("Paris"),
                _ => json!("Rio"),
            })
        },
        &ds,
        &evals,
        2,
    )
    .await;

    let cmp = compare_experiments(&baseline, &regressed);
    assert_eq!(cmp.regressions.len(), 1);
    assert_eq!(cmp.improvements, 0);
    assert!(cmp.to_markdown().contains("exact_match"));

    let gate = RegressionGate::new()
        .min_score("exact_match", 0.9)
        .max_regression("exact_match", 0.1)
        .max_error_rate(0.0)
        .max_p95_latency_ms(5_000);
    assert!(gate.check(&baseline, Some(&baseline)).passed);
    let failed = gate.check(&regressed, Some(&baseline));
    assert!(!failed.passed);
    assert_eq!(failed.failures.len(), 2);
    assert!(failed.assert_passed().is_err());

    // Promptfoo-style multi-model matrix runner
    let matrix = evaluate_matrix(
        &ds,
        vec![
            (
                "model-weak".to_string(),
                Box::new(|_: Value| {
                    Box::pin(async { Ok::<_, String>(json!("Paris")) })
                        as std::pin::Pin<
                            Box<dyn std::future::Future<Output = Result<Value, String>> + Send>,
                        >
                })
                    as Box<
                        dyn Fn(
                                Value,
                            ) -> std::pin::Pin<
                                Box<dyn std::future::Future<Output = Result<Value, String>> + Send>,
                            > + Send
                            + Sync,
                    >,
            ),
            (
                "model-strong".to_string(),
                Box::new(|i: Value| {
                    Box::pin(async move {
                        Ok::<_, String>(match i["country"].as_str() {
                            Some("France") => json!("Paris"),
                            _ => json!("Brasilia"),
                        })
                    })
                        as std::pin::Pin<
                            Box<dyn std::future::Future<Output = Result<Value, String>> + Send>,
                        >
                }),
            ),
        ],
        &evals,
        2,
    )
    .await;
    assert_eq!(matrix.winner("exact_match"), Some("model-strong"));
    let md = matrix.to_markdown();
    assert!(md.contains("model-weak") && md.contains("model-strong"));
}
