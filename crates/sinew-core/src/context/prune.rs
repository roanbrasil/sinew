//! AgentDiet-inspired trajectory reduction: prune superseded tool outputs.
//!
//! Long-running tool agents accumulate redundant history: older reads of a file
//! that was later edited or re-read, identical tool calls repeated across steps,
//! and failed tool retries once a later call succeeded. [`PruneSupersededTools`]
//! compacts those obsolete tool results into short placeholders while keeping
//! tool-call / tool-result pairing intact and leaving the latest valid results
//! untouched.

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use serde_json::Value;

use super::{ContextBudget, ContextStrategy};
use crate::message::{Message, Role};
use crate::Result;

/// Prefix of the placeholder replacing a superseded tool result.
pub const SUPERSEDED_MARKER: &str = "[tool result superseded";

/// Replaces obsolete / superseded tool results with a compact placeholder.
///
/// A tool result is considered *superseded* when:
/// 1. The same `(tool_name, arguments)` is called again later in the history.
/// 2. A configured resource-scoped tool (e.g. `read_file` on `path`) is later
///    re-read or mutated by an invalidating tool (e.g. `edit_file` /
///    `write_file` on the same `path`).
/// 3. An earlier call to `tool_name` returned an error (`error:` / `Error:`)
///    and a later call to the same `tool_name` succeeded (when
///    [`prune_failed_retries`](Self::prune_failed_retries) is enabled, the
///    default).
///
/// Only results with at least [`min_chars`](Self::min_chars) characters are
/// compacted, and the last unread tool turn (after the final assistant message)
/// is never touched.
///
/// ```
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() {
/// use serde_json::json;
/// use sinew_core::context::{ContextBudget, ContextStrategy, PruneSupersededTools, SUPERSEDED_MARKER};
/// use sinew_core::{Message, ToolCall};
///
/// let msgs = vec![
///     Message::user("fix main.rs"),
///     Message::assistant_with_tools("", vec![ToolCall {
///         id: "1".into(), name: "read_file".into(), arguments: json!({"path": "main.rs"}),
///     }]),
///     Message::tool_result("1", "fn main() {}\n".repeat(40)),
///     Message::assistant_with_tools("", vec![ToolCall {
///         id: "2".into(), name: "edit_file".into(), arguments: json!({"path": "main.rs"}),
///     }]),
///     Message::tool_result("2", "ok"),
///     Message::assistant("Updated main.rs."),
/// ];
/// let out = PruneSupersededTools::new()
///     .apply(msgs, &ContextBudget::new(100_000))
///     .await
///     .unwrap();
/// assert!(out[2].content.starts_with(SUPERSEDED_MARKER));
/// assert_eq!(out[4].content, "ok");
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct PruneSupersededTools {
    min_chars: usize,
    prune_failed_retries: bool,
    /// `(tool_name, arg_key)` pairs whose results are keyed by that argument.
    resource_keys: HashMap<String, String>,
    /// `writer_tool -> [(reader_tool, arg_key)]` invalidations.
    invalidations: HashMap<String, Vec<(String, String)>>,
}

impl Default for PruneSupersededTools {
    fn default() -> Self {
        Self::new()
    }
}

impl PruneSupersededTools {
    /// Creates a pruner with sensible defaults for common file/search tools:
    /// - `read_file` (keyed by `path`), invalidated by `write_file` and `edit_file`
    /// - `list_dir` / `list_files` (keyed by `path`), invalidated by `write_file` / `delete_file`
    /// - identical `(tool, arguments)` deduplication and failed-retry pruning enabled
    /// - `min_chars = 120`
    pub fn new() -> Self {
        Self::empty()
            .resource_key("read_file", "path")
            .resource_key("list_dir", "path")
            .resource_key("list_files", "path")
            .invalidates("write_file", "read_file", "path")
            .invalidates("edit_file", "read_file", "path")
            .invalidates("write_file", "list_dir", "path")
            .invalidates("delete_file", "read_file", "path")
            .invalidates("delete_file", "list_dir", "path")
    }

    /// Creates a pruner with no built-in tool rules (only exact duplicate calls
    /// and failed retries unless configured).
    pub fn empty() -> Self {
        Self {
            min_chars: 120,
            prune_failed_retries: true,
            resource_keys: HashMap::new(),
            invalidations: HashMap::new(),
        }
    }

    /// Results shorter than `n` characters are left alone (default `120`).
    pub fn min_chars(mut self, n: usize) -> Self {
        self.min_chars = n;
        self
    }

    /// Whether to compact failed tool results once a later call to the same
    /// tool succeeds (default `true`).
    pub fn prune_failed_retries(mut self, yes: bool) -> Self {
        self.prune_failed_retries = yes;
        self
    }

    /// Treats later calls to `tool` with the same `arg_key` value as
    /// superseding earlier calls to `tool` on that resource.
    pub fn resource_key(mut self, tool: impl Into<String>, arg_key: impl Into<String>) -> Self {
        self.resource_keys.insert(tool.into(), arg_key.into());
        self
    }

    /// Treats a call to `writer_tool` with `arg_key` as superseding earlier
    /// results from `reader_tool` with the same `arg_key` value.
    pub fn invalidates(
        mut self,
        writer_tool: impl Into<String>,
        reader_tool: impl Into<String>,
        arg_key: impl Into<String>,
    ) -> Self {
        self.invalidations
            .entry(writer_tool.into())
            .or_default()
            .push((reader_tool.into(), arg_key.into()));
        self
    }
}

#[derive(Clone)]
struct CallInfo {
    name: String,
    args: Value,
    args_key: String,
}

#[async_trait]
impl ContextStrategy for PruneSupersededTools {
    fn name(&self) -> &'static str {
        "prune_superseded_tools"
    }

    async fn apply(
        &self,
        mut messages: Vec<Message>,
        _budget: &ContextBudget,
    ) -> Result<Vec<Message>> {
        // Index every tool call by its call id.
        let mut calls: HashMap<String, CallInfo> = HashMap::new();
        for msg in &messages {
            if msg.role == Role::Assistant {
                for tc in &msg.tool_calls {
                    calls.insert(
                        tc.id.clone(),
                        CallInfo {
                            name: tc.name.clone(),
                            args: tc.arguments.clone(),
                            args_key: canonical_json(&tc.arguments),
                        },
                    );
                }
            }
        }

        // Only prune results that the model has already seen (i.e. before the
        // last assistant message).
        let Some(last_assistant) = messages.iter().rposition(|m| m.role == Role::Assistant) else {
            return Ok(messages);
        };

        // Scan backwards from the end so we know what happened *later*.
        let mut seen_exact: HashSet<(String, String)> = HashSet::new();
        let mut seen_resource: HashMap<(String, String), String> = HashMap::new();
        let mut seen_success: HashSet<String> = HashSet::new();
        let mut reasons: HashMap<usize, String> = HashMap::new();

        for idx in (0..messages.len()).rev() {
            let msg = &messages[idx];
            if msg.role != Role::Tool {
                continue;
            }
            let Some(call_id) = msg.tool_call_id.as_deref() else {
                continue;
            };
            let Some(info) = calls.get(call_id) else {
                continue;
            };
            let is_err = looks_like_error(&msg.content);

            if idx < last_assistant && !msg.content.starts_with(SUPERSEDED_MARKER) {
                let char_len = msg.content.chars().count();
                if char_len >= self.min_chars {
                    if seen_exact.contains(&(info.name.clone(), info.args_key.clone())) {
                        reasons.insert(
                            idx,
                            format!(
                                "{SUPERSEDED_MARKER}: `{}` called again with same arguments, {char_len} characters omitted]",
                                info.name
                            ),
                        );
                    } else if let Some(key_name) = self.resource_keys.get(&info.name) {
                        if let Some(val) = arg_string(&info.args, key_name) {
                            if let Some(by) = seen_resource.get(&(info.name.clone(), val.clone())) {
                                reasons.insert(
                                    idx,
                                    format!(
                                        "{SUPERSEDED_MARKER}: `{}` on `{val}` invalidated by later `{by}`, {char_len} characters omitted]",
                                        info.name
                                    ),
                                );
                            }
                        }
                    } else if self.prune_failed_retries
                        && is_err
                        && seen_success.contains(&info.name)
                    {
                        reasons.insert(
                            idx,
                            format!(
                                "{SUPERSEDED_MARKER}: failed `{}` retried successfully later, {char_len} characters omitted]",
                                info.name
                            ),
                        );
                    }
                    // Also check failed retries for resource-keyed tools if not already marked.
                    if !reasons.contains_key(&idx)
                        && self.prune_failed_retries
                        && is_err
                        && seen_success.contains(&info.name)
                    {
                        reasons.insert(
                            idx,
                            format!(
                                "{SUPERSEDED_MARKER}: failed `{}` retried successfully later, {char_len} characters omitted]",
                                info.name
                            ),
                        );
                    }
                }
            }

            // Record this call as a later event for earlier messages.
            seen_exact.insert((info.name.clone(), info.args_key.clone()));
            if !is_err {
                seen_success.insert(info.name.clone());
            }
            if let Some(key_name) = self.resource_keys.get(&info.name) {
                if let Some(val) = arg_string(&info.args, key_name) {
                    seen_resource
                        .entry((info.name.clone(), val))
                        .or_insert_with(|| info.name.clone());
                }
            }
            if let Some(targets) = self.invalidations.get(&info.name) {
                for (reader_tool, key_name) in targets {
                    if let Some(val) = arg_string(&info.args, key_name) {
                        seen_resource
                            .entry((reader_tool.clone(), val))
                            .or_insert_with(|| info.name.clone());
                    }
                }
            }
        }

        for (idx, placeholder) in reasons {
            messages[idx].content = placeholder;
            messages[idx].parts.clear();
        }
        Ok(messages)
    }
}

fn looks_like_error(s: &str) -> bool {
    let t = s.trim_start();
    t.starts_with("error:") || t.starts_with("Error:") || t.starts_with("ERROR:")
}

fn arg_string(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(|v| match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    })
}

fn canonical_json(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by_key(|(k, _)| *k);
            let mut out = String::from("{");
            for (i, (k, val)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                out.push_str(&canonical_json(val));
            }
            out.push('}');
            out
        }
        Value::Array(arr) => {
            let mut out = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&canonical_json(item));
            }
            out.push(']');
            out
        }
        _ => v.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::check_tool_pairing;
    use crate::ToolCall;
    use serde_json::json;

    #[tokio::test]
    async fn prunes_reads_invalidated_by_edit_and_keeps_latest() {
        let big = "line of code\n".repeat(30);
        let msgs = vec![
            Message::user("edit app.rs"),
            Message::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "1".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "app.rs"}),
                }],
            ),
            Message::tool_result("1", big.clone()),
            Message::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "2".into(),
                    name: "edit_file".into(),
                    arguments: json!({"path": "app.rs", "diff": "+x"}),
                }],
            ),
            Message::tool_result("2", "applied"),
            Message::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "3".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "app.rs"}),
                }],
            ),
            Message::tool_result("3", big.clone()),
            Message::assistant("Done!"),
        ];
        let out = PruneSupersededTools::new()
            .apply(msgs, &ContextBudget::new(100_000))
            .await
            .unwrap();
        assert!(check_tool_pairing(&out).is_ok());
        assert!(out[2].content.starts_with(SUPERSEDED_MARKER));
        assert_eq!(out[4].content, "applied");
        assert_eq!(out[6].content, big);
    }

    #[tokio::test]
    async fn prunes_exact_duplicates_and_failed_retries() {
        let big_err = format!("error: timeout connecting to database {}", "x".repeat(150));
        let big_ok = "row1,row2\n".repeat(25);
        let msgs = vec![
            Message::user("query"),
            Message::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "1".into(),
                    name: "sql_query".into(),
                    arguments: json!({"q": "SELECT 1", "limit": 10}),
                }],
            ),
            Message::tool_result("1", big_err),
            Message::assistant_with_tools(
                "",
                vec![ToolCall {
                    id: "2".into(),
                    name: "sql_query".into(),
                    arguments: json!({"limit": 10, "q": "SELECT 1"}),
                }],
            ),
            Message::tool_result("2", big_ok.clone()),
            Message::assistant("Got the rows."),
        ];
        let out = PruneSupersededTools::new()
            .apply(msgs, &ContextBudget::new(100_000))
            .await
            .unwrap();
        assert!(check_tool_pairing(&out).is_ok());
        assert!(out[2].content.starts_with(SUPERSEDED_MARKER));
        assert_eq!(out[4].content, big_ok);
    }
}
