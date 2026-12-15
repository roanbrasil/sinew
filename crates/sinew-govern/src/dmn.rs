//! DMN decision tables as deterministic [`Policy`] evaluators.
//!
//! [`DmnPolicy`] wraps a [`sinew_core::dmn::DecisionTable`] so governance rules
//! (eligibility, approval thresholds, denials, redactions) can be authored in
//! DMN XML, JSON, or Rust and evaluated deterministically inside a
//! [`ControlPlane`](crate::ControlPlane).
//!
//! The table receives a JSON object with fields:
//! - `agent`, `user`, `tenant`, `target`, `kind` (`"tool"` or `"model"`),
//!   `side_effects` (`bool`), `arguments` (the tool call's arguments), and
//!   `metadata`.
//!
//! Expected output columns:
//! - `decision`: `"allow"`, `"ask"`, `"deny"`, or `"redact"` (case-insensitive).
//! - `reason` (optional): explanation shown in `Ask`/`Deny` verdicts.
//! - `redact` (optional): JSON array of field paths (e.g. `["/token"]`) when
//!   `decision` is `"redact"`.
//!
//! If no rule matches, the policy abstains (`Ok(None)`). If the table fails to
//! evaluate or emits an unknown decision string, it returns an error (and
//! `PolicySet` fails closed to `Deny`).

use async_trait::async_trait;
use serde_json::{json, Value};
use sinew_core::dmn::DecisionTable;

use crate::{
    decision::Decision,
    error::{GovernError, Result},
    policy::Policy,
    request::{Request, RequestKind},
};

/// A [`Policy`] backed by a deterministic DMN [`DecisionTable`].
///
/// ```
/// use serde_json::json;
/// use sinew_core::dmn::{DecisionTable, HitPolicy};
/// use sinew_govern::{AgentProfile, ControlPlane, Decision, DmnPolicy, Request};
///
/// # tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(async {
/// let table = DecisionTable::new("transfer-limits")
///     .hit_policy(HitPolicy::First)
///     .input("target")
///     .input("arguments.amount")
///     .output("decision")
///     .output("reason")
///     .rule([r#""transfer""#, "> 10000"], [json!("deny"), json!("above hard limit")])
///     .rule([r#""transfer""#, "> 1000"], [json!("ask"), json!("large transfer needs approval")])
///     .rule([r#""transfer""#, "-"], [json!("allow"), json!("")]);
///
/// let cp = ControlPlane::builder()
///     .agent(AgentProfile::new("bank"))
///     .policy(DmnPolicy::new(table))
///     .build();
/// let v = cp.check(Request::tool("bank", "transfer", json!({"amount": 2500}))).await;
/// assert!(matches!(v.decision, Decision::Ask { .. }));
/// # });
/// ```
#[derive(Debug, Clone)]
pub struct DmnPolicy {
    id: String,
    table: DecisionTable,
}

impl DmnPolicy {
    /// Wraps `table` as a policy whose id is `table.name`.
    pub fn new(table: DecisionTable) -> Self {
        let id = table.name.clone();
        Self { id, table }
    }

    /// Overrides the policy id recorded in verdicts and audit logs.
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    /// The underlying DMN decision table.
    pub fn table(&self) -> &DecisionTable {
        &self.table
    }
}

#[async_trait]
impl Policy for DmnPolicy {
    fn id(&self) -> &str {
        &self.id
    }

    async fn evaluate(&self, request: &Request) -> Result<Option<Decision>> {
        let kind = match request.kind {
            RequestKind::Tool => "tool",
            RequestKind::Model => "model",
        };
        let input = json!({
            "agent": request.agent,
            "user": request.user,
            "tenant": request.tenant,
            "target": request.target(),
            "kind": kind,
            "side_effects": request.side_effects,
            "arguments": request.arguments,
            "metadata": request.metadata,
        });
        let eval_err = |message: String| GovernError::Evaluation {
            policy: self.id.clone(),
            message,
        };
        let result = self
            .table
            .evaluate(&input)
            .map_err(|e| eval_err(e.to_string()))?;
        if !result.matched() {
            return Ok(None);
        }
        let Some(obj) = result.output.as_object() else {
            return Err(eval_err(
                "DMN policy requires a single-hit table returning an object".into(),
            ));
        };
        let decision_str = obj.get("decision").and_then(Value::as_str).ok_or_else(|| {
            eval_err("DMN policy output is missing string field `decision`".into())
        })?;
        let reason = obj
            .get("reason")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                result
                    .matched_rules
                    .first()
                    .and_then(|r| r.description.clone())
            })
            .unwrap_or_else(|| format!("matched DMN rule in `{}`", self.id));

        match decision_str.trim().to_ascii_lowercase().as_str() {
            "allow" => Ok(Some(Decision::Allow)),
            "ask" => Ok(Some(Decision::ask(reason))),
            "deny" => Ok(Some(Decision::deny(reason))),
            "redact" => {
                let fields: Vec<String> = obj
                    .get("redact")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                Ok(Some(Decision::redact(fields)))
            }
            other => Err(eval_err(format!(
                "DMN policy returned unknown decision `{other}`"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ControlPlane;
    use sinew_core::dmn::HitPolicy;

    #[tokio::test]
    async fn dmn_policy_evaluates_allow_ask_deny_redact_and_abstain() {
        let table = DecisionTable::new("wire-rules")
            .hit_policy(HitPolicy::First)
            .input("target")
            .input("arguments.amount")
            .output("decision")
            .output("reason")
            .output("redact")
            .named_rule(
                "r-deny",
                "hard cap",
                [r#""wire""#, "> 10000"],
                [json!("deny"), json!("over 10k cap"), json!([])],
            )
            .named_rule(
                "r-ask",
                "human review",
                [r#""wire""#, "(1000..10000]"],
                [json!("ask"), json!("needs approval"), json!([])],
            )
            .named_rule(
                "r-redact",
                "mask account",
                [r#""wire""#, "[0..1000]"],
                [json!("redact"), json!(""), json!(["/account"])],
            );

        let cp = ControlPlane::builder()
            .agent(crate::AgentProfile::new("pay"))
            .policy(DmnPolicy::new(table).with_id("dmn-wire"))
            .build();

        let denied = cp
            .check(Request::tool("pay", "wire", json!({"amount": 25000})))
            .await;
        assert!(
            matches!(denied.decision, Decision::Deny { ref reason } if reason == "over 10k cap")
        );
        assert_eq!(denied.policy_id.as_deref(), Some("dmn-wire"));

        let ask = cp
            .check(Request::tool("pay", "wire", json!({"amount": 2500})))
            .await;
        assert!(matches!(ask.decision, Decision::Ask { ref reason } if reason == "needs approval"));

        let red = cp
            .check(Request::tool(
                "pay",
                "wire",
                json!({"amount": 500, "account": "1234"}),
            ))
            .await;
        assert_eq!(red.redact, vec!["/account"]);

        // Non-matching tool abstains and falls through to default Allow (no side effects).
        let other = cp.check(Request::tool("pay", "balance", json!({}))).await;
        assert_eq!(other.decision, Decision::Allow);
    }
}
