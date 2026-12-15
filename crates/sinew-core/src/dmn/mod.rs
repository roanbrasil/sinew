//! Deterministic Decision Tables (DMN) and FEEL unary test evaluator.
//!
//! Instead of spending LLM tokens on deterministic business rules (eligibility,
//! pricing, risk tiers, routing, compliance), extract structured inputs once
//! with [`StructuredOutput`](crate::StructuredOutput) and evaluate a
//! [`DecisionTable`] at zero token cost with a full audit trail of which rule
//! rows matched.
//!
//! ```
//! use serde_json::json;
//! use sinew_core::dmn::{DecisionTable, HitPolicy};
//!
//! let table = DecisionTable::new("discount")
//!     .hit_policy(HitPolicy::First)
//!     .input("tier")
//!     .input("amount")
//!     .output("discount_pct")
//!     .rule([r#""gold""#, ">= 100"], [json!(20)])
//!     .rule([r#""gold""#, "-"], [json!(10)])
//!     .rule(["-", "[500..10000]"], [json!(15)])
//!     .rule(["-", "-"], [json!(0)]);
//!
//! let res = table.evaluate(&json!({"tier": "gold", "amount": 250})).unwrap();
//! assert_eq!(res.output["discount_pct"], 20);
//! assert_eq!(res.matched_rules.len(), 1);
//! assert_eq!(res.matched_rules[0].index, 0);
//! ```

mod feel;
mod xml;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;

pub use feel::matches_unary_test;

use crate::{Error, Result, Runnable, Tool, ToolSpec};

/// Errors produced while parsing, validating, or evaluating a [`DecisionTable`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DmnError {
    #[error("FEEL expression error: {0}")]
    Feel(String),
    #[error("DMN XML error: {0}")]
    Xml(String),
    #[error("invalid decision table `{table}`: {message}")]
    InvalidTable { table: String, message: String },
    #[error("UNIQUE hit policy violated in `{table}`: rules {rules:?} all matched")]
    UniqueViolation { table: String, rules: Vec<usize> },
    #[error("ANY hit policy violated in `{table}`: matching rules produced different outputs")]
    AnyViolation { table: String },
    #[error("COLLECT {op:?} requires numeric outputs in `{table}`")]
    NonNumericCollect { table: String, op: CollectOp },
}

/// Aggregation operator for [`HitPolicy::Collect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectOp {
    /// Return all matching outputs as a JSON array.
    #[default]
    List,
    /// Sum numeric outputs.
    Sum,
    /// Minimum numeric output.
    Min,
    /// Maximum numeric output.
    Max,
    /// Count of matching rules.
    Count,
}

/// Standard DMN hit policy controlling how multiple matching rules combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitPolicy {
    /// At most one rule may match; multiple matches return [`DmnError::UniqueViolation`].
    #[default]
    Unique,
    /// First matching rule in table order wins.
    First,
    /// Multiple rules may match only if they all produce identical outputs.
    Any,
    /// Multiple rules may match; the winner is ordered by the first output column's
    /// [`OutputColumn::allowed_values`] (earlier value has higher priority).
    Priority,
    /// Return all matching rules' outputs in table order (as a JSON array).
    RuleOrder,
    /// Collect all matching rules' outputs (or aggregate with [`CollectOp`]).
    Collect(CollectOp),
}

/// One input column of a [`DecisionTable`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputColumn {
    /// Key name in the input JSON object (or dotted path / JSON pointer).
    pub name: String,
    /// Optional human-readable label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Optional explicit path expression (defaults to `name`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<String>,
    /// Optional description (used when exposed as a [`DmnTool`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// One output column of a [`DecisionTable`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputColumn {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Ordered list of allowed values (highest priority first for [`HitPolicy::Priority`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_values: Vec<Value>,
}

/// One rule row in a [`DecisionTable`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rule {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// FEEL unary test per input column (same length as `DecisionTable::inputs`).
    pub inputs: Vec<String>,
    /// Output value per output column (same length as `DecisionTable::outputs`).
    pub outputs: Vec<Value>,
}

/// Audit record of one rule that matched during [`DecisionTable::evaluate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchedRule {
    /// Zero-based row index in the decision table.
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub output: Value,
}

/// Result of evaluating a [`DecisionTable`], including its audit trail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionResult {
    pub table: String,
    pub hit_policy: HitPolicy,
    /// Rules that matched (in table order, or priority order for `Priority`).
    pub matched_rules: Vec<MatchedRule>,
    /// Final decision output (`Value::Null` when no rule matched for single-hit
    /// policies, `Value::Array` for `RuleOrder`/`Collect(List)`).
    pub output: Value,
}

impl DecisionResult {
    /// `true` when at least one rule matched.
    pub fn matched(&self) -> bool {
        !self.matched_rules.is_empty()
    }
}

/// A deterministic DMN decision table evaluated with zero LLM tokens.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionTable {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub hit_policy: HitPolicy,
    pub inputs: Vec<InputColumn>,
    pub outputs: Vec<OutputColumn>,
    pub rules: Vec<Rule>,
}

impl DecisionTable {
    /// Starts an empty table with [`HitPolicy::Unique`].
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: None,
            hit_policy: HitPolicy::Unique,
            inputs: Vec::new(),
            outputs: Vec::new(),
            rules: Vec::new(),
        }
    }

    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.description = Some(desc.into());
        self
    }

    pub fn hit_policy(mut self, policy: HitPolicy) -> Self {
        self.hit_policy = policy;
        self
    }

    /// Adds an input column (name may be a top-level key, dotted path like
    /// `user.tier`, or JSON pointer `/user/tier`).
    pub fn input(mut self, name: impl Into<String>) -> Self {
        self.inputs.push(InputColumn {
            name: name.into(),
            label: None,
            expr: None,
            description: None,
        });
        self
    }

    /// Adds an input column with an explicit path expression and description.
    pub fn input_column(mut self, col: InputColumn) -> Self {
        self.inputs.push(col);
        self
    }

    /// Adds an output column.
    pub fn output(mut self, name: impl Into<String>) -> Self {
        self.outputs.push(OutputColumn {
            name: name.into(),
            label: None,
            allowed_values: Vec::new(),
        });
        self
    }

    /// Adds an output column with ordered `allowed_values` (for [`HitPolicy::Priority`]).
    pub fn output_with_priority(
        mut self,
        name: impl Into<String>,
        allowed_values: impl IntoIterator<Item = Value>,
    ) -> Self {
        self.outputs.push(OutputColumn {
            name: name.into(),
            label: None,
            allowed_values: allowed_values.into_iter().collect(),
        });
        self
    }

    /// Appends a rule row.
    pub fn rule<I, S, O>(mut self, inputs: I, outputs: O) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
        O: IntoIterator<Item = Value>,
    {
        self.rules.push(Rule {
            id: None,
            description: None,
            inputs: inputs.into_iter().map(Into::into).collect(),
            outputs: outputs.into_iter().collect(),
        });
        self
    }

    /// Appends a rule row with an explicit id and description for audit logs.
    pub fn named_rule<I, S, O>(
        mut self,
        id: impl Into<String>,
        description: impl Into<String>,
        inputs: I,
        outputs: O,
    ) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
        O: IntoIterator<Item = Value>,
    {
        self.rules.push(Rule {
            id: Some(id.into()),
            description: Some(description.into()),
            inputs: inputs.into_iter().map(Into::into).collect(),
            outputs: outputs.into_iter().collect(),
        });
        self
    }

    /// Parses a DMN 1.3 / 1.5 XML document containing a `<decisionTable>`.
    pub fn from_dmn_xml(xml_str: &str) -> std::result::Result<Self, DmnError> {
        xml::parse_dmn_xml(xml_str)
    }

    /// Deserializes a table from JSON.
    pub fn from_json(json_str: &str) -> std::result::Result<Self, DmnError> {
        let table: Self = serde_json::from_str(json_str).map_err(|e| DmnError::InvalidTable {
            table: "<json>".into(),
            message: e.to_string(),
        })?;
        table.validate()?;
        Ok(table)
    }

    /// Checks that every rule's input/output counts match the table's columns.
    pub fn validate(&self) -> std::result::Result<(), DmnError> {
        if self.outputs.is_empty() {
            return Err(DmnError::InvalidTable {
                table: self.name.clone(),
                message: "decision table must have at least one output column".into(),
            });
        }
        for (i, r) in self.rules.iter().enumerate() {
            if r.inputs.len() != self.inputs.len() {
                return Err(DmnError::InvalidTable {
                    table: self.name.clone(),
                    message: format!(
                        "rule {i} has {} input entries, expected {}",
                        r.inputs.len(),
                        self.inputs.len()
                    ),
                });
            }
            if r.outputs.len() != self.outputs.len() {
                return Err(DmnError::InvalidTable {
                    table: self.name.clone(),
                    message: format!(
                        "rule {i} has {} output entries, expected {}",
                        r.outputs.len(),
                        self.outputs.len()
                    ),
                });
            }
        }
        Ok(())
    }

    /// Evaluates the table against `input` deterministically (0 LLM tokens).
    pub fn evaluate(&self, input: &Value) -> std::result::Result<DecisionResult, DmnError> {
        self.validate()?;
        let resolved: Vec<Value> = self
            .inputs
            .iter()
            .map(|col| {
                let path = col.expr.as_deref().unwrap_or(&col.name);
                lookup_path(input, path)
            })
            .collect();

        let mut matches = Vec::new();
        for (index, rule) in self.rules.iter().enumerate() {
            let mut all_ok = true;
            for (expr, val) in rule.inputs.iter().zip(&resolved) {
                if !matches_unary_test(expr, val)? {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                matches.push(MatchedRule {
                    index,
                    id: rule.id.clone(),
                    description: rule.description.clone(),
                    output: self.rule_output_object(rule),
                });
                if self.hit_policy == HitPolicy::First {
                    break;
                }
            }
        }

        let output = self.combine(&mut matches)?;
        Ok(DecisionResult {
            table: self.name.clone(),
            hit_policy: self.hit_policy,
            matched_rules: matches,
            output,
        })
    }

    fn rule_output_object(&self, rule: &Rule) -> Value {
        let mut map = Map::with_capacity(self.outputs.len());
        for (col, val) in self.outputs.iter().zip(&rule.outputs) {
            map.insert(col.name.clone(), val.clone());
        }
        Value::Object(map)
    }

    fn combine(&self, matches: &mut [MatchedRule]) -> std::result::Result<Value, DmnError> {
        match self.hit_policy {
            HitPolicy::Unique => match matches.len() {
                0 => Ok(Value::Null),
                1 => Ok(matches[0].output.clone()),
                _ => Err(DmnError::UniqueViolation {
                    table: self.name.clone(),
                    rules: matches.iter().map(|m| m.index).collect(),
                }),
            },
            HitPolicy::First => Ok(matches
                .first()
                .map(|m| m.output.clone())
                .unwrap_or(Value::Null)),
            HitPolicy::Any => {
                let Some(first) = matches.first() else {
                    return Ok(Value::Null);
                };
                if matches.iter().any(|m| m.output != first.output) {
                    return Err(DmnError::AnyViolation {
                        table: self.name.clone(),
                    });
                }
                Ok(first.output.clone())
            }
            HitPolicy::Priority => {
                if matches.is_empty() {
                    return Ok(Value::Null);
                }
                let primary = &self.outputs[0];
                matches.sort_by_key(|m| {
                    let val = &m.output[&primary.name];
                    primary
                        .allowed_values
                        .iter()
                        .position(|v| v == val)
                        .unwrap_or(usize::MAX)
                });
                Ok(matches[0].output.clone())
            }
            HitPolicy::RuleOrder | HitPolicy::Collect(CollectOp::List) => Ok(Value::Array(
                matches.iter().map(|m| m.output.clone()).collect(),
            )),
            HitPolicy::Collect(CollectOp::Count) => Ok(json!(matches.len())),
            HitPolicy::Collect(op @ (CollectOp::Sum | CollectOp::Min | CollectOp::Max)) => {
                if matches.is_empty() {
                    return Ok(if op == CollectOp::Sum {
                        json!(0)
                    } else {
                        Value::Null
                    });
                }
                let col = &self.outputs[0].name;
                let mut nums = Vec::with_capacity(matches.len());
                for m in matches.iter() {
                    let n = m.output.get(col).and_then(Value::as_f64).ok_or_else(|| {
                        DmnError::NonNumericCollect {
                            table: self.name.clone(),
                            op,
                        }
                    })?;
                    nums.push(n);
                }
                let val = match op {
                    CollectOp::Sum => nums.iter().sum::<f64>(),
                    CollectOp::Min => nums.iter().copied().fold(f64::INFINITY, f64::min),
                    CollectOp::Max => nums.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    _ => unreachable!(),
                };
                Ok(json!(val))
            }
        }
    }

    /// Wraps this table as a zero-token [`Tool`] (`DmnTool`).
    pub fn into_tool(self) -> DmnTool {
        DmnTool::new(self)
    }
}

#[async_trait]
impl Runnable<Value, DecisionResult> for DecisionTable {
    async fn invoke(&self, input: Value) -> Result<DecisionResult> {
        self.evaluate(&input)
            .map_err(|e| Error::Other(e.to_string()))
    }
}

/// Exposes a [`DecisionTable`] as a deterministic, zero-token [`Tool`].
#[derive(Debug, Clone)]
pub struct DmnTool {
    table: DecisionTable,
}

impl DmnTool {
    pub fn new(table: DecisionTable) -> Self {
        Self { table }
    }

    pub fn table(&self) -> &DecisionTable {
        &self.table
    }
}

#[async_trait]
impl Tool for DmnTool {
    fn spec(&self) -> ToolSpec {
        let mut props = Map::new();
        for col in &self.table.inputs {
            let mut schema = Map::new();
            if let Some(desc) = col.description.as_ref().or(col.label.as_ref()) {
                schema.insert("description".into(), Value::String(desc.clone()));
            }
            props.insert(col.name.clone(), Value::Object(schema));
        }
        ToolSpec {
            name: self.table.name.clone(),
            description: self
                .table
                .description
                .clone()
                .unwrap_or_else(|| format!("Evaluate DMN decision table `{}`.", self.table.name)),
            parameters: json!({
                "type": "object",
                "properties": Value::Object(props),
            }),
        }
    }

    async fn call(&self, arguments: Value) -> Result<Value> {
        let res = self.table.evaluate(&arguments).map_err(|e| Error::Tool {
            name: self.table.name.clone(),
            message: e.to_string(),
        })?;
        serde_json::to_value(&res).map_err(|e| Error::Tool {
            name: self.table.name.clone(),
            message: e.to_string(),
        })
    }
}

fn lookup_path(root: &Value, path: &str) -> Value {
    let p = path.trim();
    if p.is_empty() || p == "$" {
        return root.clone();
    }
    if p.starts_with('/') {
        return root.pointer(p).cloned().unwrap_or(Value::Null);
    }
    let mut cur = root;
    for seg in p.split('.') {
        match cur.get(seg) {
            Some(next) => cur = next,
            None => return Value::Null,
        }
    }
    cur.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feel_unary_tests_cover_ranges_comparisons_lists_and_not() {
        assert!(matches_unary_test("", &json!(1)).unwrap());
        assert!(matches_unary_test("-", &json!("anything")).unwrap());
        assert!(matches_unary_test("42", &json!(42)).unwrap());
        assert!(matches_unary_test("42", &json!(42.0)).unwrap());
        assert!(!matches_unary_test("42", &json!(43)).unwrap());
        assert!(matches_unary_test("< 10", &json!(9.5)).unwrap());
        assert!(!matches_unary_test("< 10", &json!(10)).unwrap());
        assert!(matches_unary_test("<= 10", &json!(10)).unwrap());
        assert!(matches_unary_test("> 10", &json!(11)).unwrap());
        assert!(matches_unary_test(">= 10", &json!(10)).unwrap());
        assert!(matches_unary_test("= true", &json!(true)).unwrap());
        assert!(matches_unary_test("!= \"blocked\"", &json!("ok")).unwrap());
        assert!(matches_unary_test("[0..100]", &json!(0)).unwrap());
        assert!(matches_unary_test("[0..100]", &json!(100)).unwrap());
        assert!(!matches_unary_test("(0..100)", &json!(0)).unwrap());
        assert!(!matches_unary_test("(0..100)", &json!(100)).unwrap());
        assert!(matches_unary_test("]0..100[", &json!(50)).unwrap());
        assert!(matches_unary_test(r#""US", "EU", "UK""#, &json!("EU")).unwrap());
        assert!(!matches_unary_test(r#""US", "EU", "UK""#, &json!("BR")).unwrap());
        assert!(matches_unary_test(r#"not("US", "EU")"#, &json!("BR")).unwrap());
        assert!(!matches_unary_test(r#"not("US", "EU")"#, &json!("US")).unwrap());
        assert!(matches_unary_test("< 0, > 100", &json!(150)).unwrap());
        assert!(matches_unary_test("null", &json!(null)).unwrap());
        // Type mismatches evaluate cleanly to false (never panic).
        assert!(!matches_unary_test("> 10", &json!("ten")).unwrap());
        assert!(!matches_unary_test("[0..10]", &json!(null)).unwrap());
        // Malformed expressions return Feel errors.
        assert!(matches_unary_test(r#""unterminated"#, &json!("x")).is_err());
        assert!(matches_unary_test("> abc", &json!(5)).is_err());
        assert!(matches_unary_test("1, ", &json!(1)).is_err());
    }

    #[test]
    fn unique_first_any_priority_rule_order_and_collect_hit_policies() {
        // Unique violation
        let uniq = DecisionTable::new("u")
            .input("x")
            .output("y")
            .rule(["> 0"], [json!("a")])
            .rule(["> 5"], [json!("b")]);
        assert!(matches!(
            uniq.evaluate(&json!({"x": 10})),
            Err(DmnError::UniqueViolation { .. })
        ));
        assert_eq!(uniq.evaluate(&json!({"x": 3})).unwrap().output["y"], "a");
        assert!(!uniq.evaluate(&json!({"x": -1})).unwrap().matched());

        // First
        let first = uniq.clone().hit_policy(HitPolicy::First);
        assert_eq!(first.evaluate(&json!({"x": 10})).unwrap().output["y"], "a");

        // Any (identical outputs ok, differing outputs error)
        let any_ok = DecisionTable::new("a")
            .hit_policy(HitPolicy::Any)
            .input("x")
            .output("y")
            .rule(["> 0"], [json!("same")])
            .rule(["> 5"], [json!("same")]);
        assert_eq!(
            any_ok.evaluate(&json!({"x": 10})).unwrap().output["y"],
            "same"
        );
        let any_bad = uniq.clone().hit_policy(HitPolicy::Any);
        assert!(matches!(
            any_bad.evaluate(&json!({"x": 10})),
            Err(DmnError::AnyViolation { .. })
        ));

        // Priority
        let prio = DecisionTable::new("p")
            .hit_policy(HitPolicy::Priority)
            .input("score")
            .output_with_priority("risk", [json!("critical"), json!("high"), json!("low")])
            .rule([">= 50"], [json!("low")])
            .rule([">= 80"], [json!("critical")])
            .rule([">= 70"], [json!("high")]);
        assert_eq!(
            prio.evaluate(&json!({"score": 90})).unwrap().output["risk"],
            "critical"
        );

        // RuleOrder & Collect aggregations
        let ro = DecisionTable::new("c")
            .hit_policy(HitPolicy::RuleOrder)
            .input("x")
            .output("v")
            .rule([">= 1"], [json!(10)])
            .rule([">= 5"], [json!(25)])
            .rule([">= 10"], [json!(5)]);
        assert_eq!(
            ro.evaluate(&json!({"x": 10})).unwrap().output,
            json!([{"v": 10}, {"v": 25}, {"v": 5}])
        );
        assert_eq!(
            ro.clone()
                .hit_policy(HitPolicy::Collect(CollectOp::Sum))
                .evaluate(&json!({"x": 10}))
                .unwrap()
                .output,
            json!(40.0)
        );
        assert_eq!(
            ro.clone()
                .hit_policy(HitPolicy::Collect(CollectOp::Min))
                .evaluate(&json!({"x": 10}))
                .unwrap()
                .output,
            json!(5.0)
        );
        assert_eq!(
            ro.clone()
                .hit_policy(HitPolicy::Collect(CollectOp::Max))
                .evaluate(&json!({"x": 10}))
                .unwrap()
                .output,
            json!(25.0)
        );
        assert_eq!(
            ro.hit_policy(HitPolicy::Collect(CollectOp::Count))
                .evaluate(&json!({"x": 10}))
                .unwrap()
                .output,
            json!(3)
        );
    }

    #[test]
    fn parses_dmn_xml_and_evaluates_nested_paths() {
        let xml = r#"
        <?xml version="1.0" encoding="UTF-8"?>
        <dmn:definitions xmlns:dmn="https://www.omg.org/spec/DMN/20191111/MODEL/">
          <dmn:decision id="d1" name="loan_approval">
            <dmn:decisionTable id="dt1" hitPolicy="FIRST">
              <dmn:input id="i1" label="Credit Score">
                <dmn:inputExpression><dmn:text>applicant.score</dmn:text></dmn:inputExpression>
              </dmn:input>
              <dmn:input id="i2" label="Amount">
                <dmn:inputExpression><dmn:text>/loan/amount</dmn:text></dmn:inputExpression>
              </dmn:input>
              <dmn:output id="o1" name="decision"/>
              <dmn:rule id="r1">
                <dmn:description>Auto-approve strong score under 50k</dmn:description>
                <dmn:inputEntry><dmn:text>&gt;= 750</dmn:text></dmn:inputEntry>
                <dmn:inputEntry><dmn:text>&lt;= 50000</dmn:text></dmn:inputEntry>
                <dmn:outputEntry><dmn:text>"approve"</dmn:text></dmn:outputEntry>
              </dmn:rule>
              <dmn:rule id="r2">
                <dmn:description>Escalate otherwise</dmn:description>
                <dmn:inputEntry><dmn:text>-</dmn:text></dmn:inputEntry>
                <dmn:inputEntry><dmn:text>-</dmn:text></dmn:inputEntry>
                <dmn:outputEntry><dmn:text>"review"</dmn:text></dmn:outputEntry>
              </dmn:rule>
            </dmn:decisionTable>
          </dmn:decision>
        </dmn:definitions>
        "#;
        let table = DecisionTable::from_dmn_xml(xml).unwrap();
        assert_eq!(table.name, "loan_approval");
        assert_eq!(table.hit_policy, HitPolicy::First);

        let approved = table
            .evaluate(&json!({"applicant": {"score": 780}, "loan": {"amount": 25000}}))
            .unwrap();
        assert_eq!(approved.output["decision"], "approve");
        assert_eq!(approved.matched_rules[0].id.as_deref(), Some("r1"));
        assert_eq!(
            approved.matched_rules[0].description.as_deref(),
            Some("Auto-approve strong score under 50k")
        );

        let review = table
            .evaluate(&json!({"applicant": {"score": 680}, "loan": {"amount": 25000}}))
            .unwrap();
        assert_eq!(review.output["decision"], "review");
        assert_eq!(review.matched_rules[0].id.as_deref(), Some("r2"));
    }

    #[tokio::test]
    async fn runnable_and_tool_integrations_work_at_zero_tokens() {
        let table = DecisionTable::new("shipping_tier")
            .description("Determines shipping tier by country and order total.")
            .hit_policy(HitPolicy::First)
            .input("country")
            .input("total")
            .output("tier")
            .named_rule(
                "r-free",
                "Free US shipping",
                [r#""US""#, ">= 50"],
                [json!("free")],
            )
            .named_rule("r-std", "Standard", ["-", "-"], [json!("standard")]);

        // Runnable
        let res = table
            .invoke(json!({"country": "US", "total": 75}))
            .await
            .unwrap();
        assert_eq!(res.output["tier"], "free");

        // Tool
        let tool = table.into_tool();
        assert_eq!(tool.spec().name, "shipping_tier");
        let out = tool
            .call(json!({"country": "BR", "total": 100}))
            .await
            .unwrap();
        assert_eq!(out["output"]["tier"], "standard");
        assert_eq!(out["matched_rules"][0]["id"], "r-std");
    }
}
