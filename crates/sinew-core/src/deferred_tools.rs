//! Deferred tool surface (`search_tools`) to cut prompt schema bloat.
//!
//! Sending 50+ MCP tool schemas in every request burns thousands of input
//! tokens before the agent even starts. [`DeferredToolBox`] keeps the full
//! [`ToolBox`] callable at runtime while exposing only pinned tools plus a
//! lightweight `search_tools` meta-tool ([`ToolSearchTool`]). When the model
//! searches for a capability, matched tools are activated and included in
//! subsequent [`active_specs`](DeferredToolBox::active_specs) /
//! [`active_toolbox`](DeferredToolBox::active_toolbox) calls in deterministic
//! alphabetical order (preserving prompt prefix caches).
//!
//! ```
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() {
//! use serde_json::json;
//! use sinew_core::deferred_tools::{DeferredToolBox, SEARCH_TOOLS_NAME};
//! use sinew_core::{FnTool, ToolBox, ToolCall};
//!
//! let mut all = ToolBox::new();
//! all.register(FnTool::new("send_email", "Send an email to a recipient", json!({}), |_| Ok(json!("sent"))));
//! all.register(FnTool::new("query_sql", "Run a read-only SQL query", json!({}), |_| Ok(json!([]))));
//! all.register(FnTool::new("read_file", "Read a file from disk", json!({}), |_| Ok(json!(""))));
//!
//! let deferred = DeferredToolBox::new(all).always_expose(["read_file"]);
//! // Initially only `read_file` and `search_tools` are sent to the model.
//! let names: Vec<String> = deferred.active_specs().into_iter().map(|s| s.name).collect();
//! assert_eq!(names, vec!["read_file", SEARCH_TOOLS_NAME]);
//!
//! // Calling `search_tools` activates matching tools on demand.
//! let res = deferred.call(&ToolCall {
//!     id: "1".into(),
//!     name: SEARCH_TOOLS_NAME.into(),
//!     arguments: json!({"query": "email"}),
//! }).await.unwrap();
//! assert_eq!(res["matched"][0]["name"], "send_email");
//!
//! let names_after: Vec<String> = deferred.active_specs().into_iter().map(|s| s.name).collect();
//! assert_eq!(names_after, vec!["read_file", SEARCH_TOOLS_NAME, "send_email"]);
//! # }
//! ```

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::{json, Value};

use crate::{Error, Result, Tool, ToolBox, ToolCall, ToolSpec};

/// Default name of the tool-discovery meta-tool.
pub const SEARCH_TOOLS_NAME: &str = "search_tools";

/// A [`ToolBox`] wrapper that defers tool schemas until discovered via
/// [`ToolSearchTool`].
///
/// Cloning shares the set of activated tools, so a [`ToolSearchTool`] invoked
/// by an agent activates tools for the same `DeferredToolBox` handle.
#[derive(Clone)]
pub struct DeferredToolBox {
    catalog: ToolBox,
    always_exposed: BTreeSet<String>,
    activated: Arc<Mutex<BTreeSet<String>>>,
    search_tool_name: String,
    default_limit: usize,
}

impl DeferredToolBox {
    /// Wraps `catalog` with all tools deferred until searched (none pinned).
    pub fn new(catalog: ToolBox) -> Self {
        Self {
            catalog,
            always_exposed: BTreeSet::new(),
            activated: Arc::new(Mutex::new(BTreeSet::new())),
            search_tool_name: SEARCH_TOOLS_NAME.into(),
            default_limit: 5,
        }
    }

    /// Pins these tool names so their schemas are always sent on turn 1.
    pub fn always_expose<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.always_exposed
            .extend(names.into_iter().map(Into::into));
        self
    }

    /// Renames the discovery meta-tool (default [`SEARCH_TOOLS_NAME`]).
    pub fn with_search_tool_name(mut self, name: impl Into<String>) -> Self {
        self.search_tool_name = name.into();
        self
    }

    /// Default maximum number of tools returned per search (default `5`).
    pub fn with_default_limit(mut self, limit: usize) -> Self {
        self.default_limit = limit.max(1);
        self
    }

    /// Number of tools in the full catalog.
    pub fn total_tools(&self) -> usize {
        self.catalog.specs().len()
    }

    /// Number of tools currently deferred (neither pinned nor activated).
    pub fn deferred_count(&self) -> usize {
        let active = self.activated.lock().unwrap();
        self.catalog
            .specs()
            .into_iter()
            .filter(|s| !self.always_exposed.contains(&s.name) && !active.contains(&s.name))
            .count()
    }

    /// Manually activates a tool by name (returns `true` if it exists in the catalog).
    pub fn activate(&self, name: &str) -> bool {
        if self.catalog.get(name).is_some() {
            self.activated.lock().unwrap().insert(name.to_string());
            true
        } else {
            false
        }
    }

    /// Returns the discovery meta-tool backed by this `DeferredToolBox`.
    pub fn search_tool(&self) -> ToolSearchTool {
        ToolSearchTool {
            deferred: self.clone(),
        }
    }

    /// Searches deferred and pinned tools by keyword relevance across name,
    /// description, and parameter property names, activating all matches.
    pub fn search(&self, query: &str, limit: Option<usize>) -> Vec<ToolSpec> {
        let limit = limit.unwrap_or(self.default_limit).max(1);
        let tokens: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(str::to_ascii_lowercase)
            .collect();

        let mut scored: Vec<(usize, ToolSpec)> = self
            .catalog
            .specs()
            .into_iter()
            .filter_map(|spec| {
                let score = if tokens.is_empty() {
                    1
                } else {
                    score_spec(&spec, &tokens)
                };
                (score > 0).then_some((score, spec))
            })
            .collect();

        // Higher score first; tie-break alphabetically for determinism.
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        let matched: Vec<ToolSpec> = scored.into_iter().take(limit).map(|(_, s)| s).collect();

        let mut active = self.activated.lock().unwrap();
        for spec in &matched {
            active.insert(spec.name.clone());
        }
        matched
    }

    /// Specs currently exposed to the model: pinned + activated + `search_tools`,
    /// sorted alphabetically by name for prompt-cache stability.
    pub fn active_specs(&self) -> Vec<ToolSpec> {
        let (mut specs, remaining) = {
            let active = self.activated.lock().unwrap();
            let specs: Vec<ToolSpec> = self
                .catalog
                .specs()
                .into_iter()
                .filter(|s| self.always_exposed.contains(&s.name) || active.contains(&s.name))
                .collect();
            let remaining = self.deferred_count_locked(&active);
            (specs, remaining)
        };
        if remaining > 0 {
            specs.push(self.search_tool_spec(remaining));
        }
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        specs
    }

    /// Builds a [`ToolBox`] containing all currently active tools plus
    /// `search_tools` (when any tools remain deferred).
    pub fn active_toolbox(&self) -> ToolBox {
        let (mut tb, remaining) = {
            let active = self.activated.lock().unwrap();
            let mut tb = ToolBox::new();
            for tool in self.catalog.tools() {
                let name = tool.spec().name;
                if self.always_exposed.contains(&name) || active.contains(&name) {
                    tb.register_arc(tool.clone());
                }
            }
            let remaining = self.deferred_count_locked(&active);
            (tb, remaining)
        };
        if remaining > 0 {
            tb.register(self.search_tool());
        }
        tb
    }

    fn search_tool_spec(&self, remaining: usize) -> ToolSpec {
        ToolSpec {
            name: self.search_tool_name.clone(),
            description: format!(
                "Search and load additional tools on demand ({remaining} deferred tools available). \
                 Pass keywords describing the capability you need."
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords describing the tool or action needed (e.g. 'email', 'sql', 'calendar')."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of matching tools to load."
                    }
                },
                "required": ["query"]
            }),
        }
    }

    /// Executes `call` against either `search_tools` or any tool in the full
    /// underlying catalog.
    pub async fn call(&self, call: &ToolCall) -> Result<Value> {
        if call.name == self.search_tool_name {
            return self.search_tool().call(call.arguments.clone()).await;
        }
        self.catalog.call(call).await
    }

    fn deferred_count_locked(&self, active: &BTreeSet<String>) -> usize {
        self.catalog
            .specs()
            .into_iter()
            .filter(|s| !self.always_exposed.contains(&s.name) && !active.contains(&s.name))
            .count()
    }
}

/// Meta-tool that searches and activates deferred tools from a [`DeferredToolBox`].
#[derive(Clone)]
pub struct ToolSearchTool {
    deferred: DeferredToolBox,
}

#[async_trait]
impl Tool for ToolSearchTool {
    fn spec(&self) -> ToolSpec {
        let remaining = self.deferred.deferred_count();
        self.deferred.search_tool_spec(remaining)
    }

    async fn call(&self, arguments: Value) -> Result<Value> {
        let query = arguments
            .get("query")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Tool {
                name: self.deferred.search_tool_name.clone(),
                message: "missing required string argument `query`".into(),
            })?;
        let limit = arguments
            .get("limit")
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        let matched = self.deferred.search(query, limit);
        let summaries: Vec<Value> = matched
            .iter()
            .map(|s| {
                json!({
                    "name": s.name,
                    "description": s.description,
                    "parameters": s.parameters,
                })
            })
            .collect();
        Ok(json!({
            "matched": summaries,
            "remaining_deferred": self.deferred.deferred_count(),
        }))
    }
}

fn score_spec(spec: &ToolSpec, tokens: &[String]) -> usize {
    let name_lc = spec.name.to_ascii_lowercase();
    let desc_lc = spec.description.to_ascii_lowercase();
    let param_keys: Vec<String> = spec
        .parameters
        .get("properties")
        .and_then(Value::as_object)
        .map(|m| m.keys().map(|k| k.to_ascii_lowercase()).collect())
        .unwrap_or_default();

    let mut score = 0;
    for tok in tokens {
        if name_lc == *tok {
            score += 10;
        } else if name_lc.contains(tok.as_str()) {
            score += 5;
        }
        if desc_lc.contains(tok.as_str()) {
            score += 2;
        }
        if param_keys.iter().any(|k| k.contains(tok.as_str())) {
            score += 1;
        }
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FnTool;

    fn sample_catalog() -> ToolBox {
        let mut tb = ToolBox::new();
        for (name, desc, params) in [
            (
                "send_email",
                "Send an email message to a recipient",
                json!({"type": "object", "properties": {"to": {"type": "string"}}}),
            ),
            (
                "list_emails",
                "List recent inbox emails",
                json!({"type": "object", "properties": {"folder": {"type": "string"}}}),
            ),
            (
                "query_postgres",
                "Execute a read-only SQL query against Postgres",
                json!({"type": "object", "properties": {"sql": {"type": "string"}}}),
            ),
            (
                "create_ticket",
                "Create a Jira support ticket",
                json!({"type": "object", "properties": {"title": {"type": "string"}}}),
            ),
            (
                "read_file",
                "Read a local file",
                json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            ),
        ] {
            tb.register(FnTool::new(name, desc, params, move |_| Ok(json!(name))));
        }
        tb
    }

    #[tokio::test]
    async fn defers_schemas_until_searched_and_sorts_deterministically() {
        let deferred = DeferredToolBox::new(sample_catalog()).always_expose(["read_file"]);
        assert_eq!(deferred.total_tools(), 5);
        assert_eq!(deferred.deferred_count(), 4);

        let initial: Vec<String> = deferred
            .active_specs()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(initial, vec!["read_file", SEARCH_TOOLS_NAME]);

        let out = deferred
            .call(&ToolCall {
                id: "1".into(),
                name: SEARCH_TOOLS_NAME.into(),
                arguments: json!({"query": "email", "limit": 2}),
            })
            .await
            .unwrap();
        assert_eq!(out["matched"].as_array().unwrap().len(), 2);
        assert_eq!(out["remaining_deferred"], 2);

        let after: Vec<String> = deferred
            .active_specs()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(
            after,
            vec!["list_emails", "read_file", SEARCH_TOOLS_NAME, "send_email"]
        );

        // Full catalog remains callable via `DeferredToolBox::call`.
        let ticket = deferred
            .call(&ToolCall {
                id: "2".into(),
                name: "create_ticket".into(),
                arguments: json!({"title": "bug"}),
            })
            .await
            .unwrap();
        assert_eq!(ticket, json!("create_ticket"));
    }

    #[test]
    fn hides_search_tool_once_all_tools_are_active() {
        let deferred = DeferredToolBox::new(sample_catalog());
        deferred.search("", Some(10));
        assert_eq!(deferred.deferred_count(), 0);
        let names: Vec<String> = deferred
            .active_specs()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert!(!names.contains(&SEARCH_TOOLS_NAME.to_string()));
        assert_eq!(names.len(), 5);
    }
}
