//! Cache-first prompt layout and mid-session cache-bust detection.
//!
//! Provider prompt caching (Anthropic, OpenAI, Gemini) achieves 75–95% input
//! token discounts **only** when the leading prefix — system prompt, pinned
//! skills, and tool schemas — stays byte-identical across turns. A single
//! timestamp prepended to the system prompt or a non-deterministically ordered
//! tool schema silently busts the KV cache on every turn.
//!
//! This module provides two building blocks:
//!
//! - [`CacheFirstLayout`]: enforces a strict **Static Prefix / Dynamic Suffix**
//!   boundary, sorts and JSON-canonicalizes tool schemas via
//!   [`canonicalize_tool_specs`], and derives a deterministic
//!   `prompt_cache_key` (SHA-256 of the static prefix).
//! - [`CacheBustDetector`]: records consecutive [`ChatRequest`]s in a session
//!   and flags any mid-session drift in the system prefix, tool schemas, or
//!   tool ordering.
//!
//! ```
//! use sinew_core::context::{CacheBustDetector, CacheFirstLayout};
//! use sinew_core::{Message, ToolSpec};
//! use serde_json::json;
//!
//! let layout = CacheFirstLayout::new("You are a precise assistant.")
//!     .with_static_section("policy", "Always return valid JSON.")
//!     .with_tools(vec![
//!         ToolSpec {
//!             name: "zeta".into(),
//!             description: "Zeta tool".into(),
//!             parameters: json!({"type": "object"}),
//!         },
//!         ToolSpec {
//!             name: "alpha".into(),
//!             description: "Alpha tool".into(),
//!             parameters: json!({"type": "object"}),
//!         },
//!     ]);
//!
//! let mut detector = CacheBustDetector::new();
//! let r1 = layout.build_request(vec![Message::user("turn 1")], Some("time=10:00"));
//! let r2 = layout.build_request(
//!     vec![Message::user("turn 1"), Message::assistant("ok"), Message::user("turn 2")],
//!     Some("time=10:01"),
//! );
//!
//! assert_eq!(r1.tools[0].name, "alpha");
//! assert_eq!(r1.prompt_cache_key, r2.prompt_cache_key);
//! assert!(detector.record_turn(&r1).is_stable());
//! assert!(detector.record_turn(&r2).is_stable());
//! assert_eq!(detector.stats().busts, 0);
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::{ChatRequest, Message, Role, ToolSpec};

/// Sorts `tools` deterministically by [`ToolSpec::name`] and recursively
/// canonicalizes JSON object keys inside each tool's `parameters` schema.
///
/// Using this before sending requests ensures hash-map iteration order in tool
/// registries or JSON schema builders never alters the serialized tool prefix.
pub fn canonicalize_tool_specs(mut tools: Vec<ToolSpec>) -> Vec<ToolSpec> {
    tools.sort_by(|a, b| a.name.cmp(&b.name));
    for spec in &mut tools {
        spec.parameters = canonicalize_json(std::mem::take(&mut spec.parameters));
    }
    tools
}

fn canonicalize_json(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .into_iter()
                .map(|(k, v)| (k, canonicalize_json(v)))
                .collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(canonicalize_json).collect()),
        other => other,
    }
}

/// Enforces a strict **Static Prefix / Dynamic Suffix** layout for multi-turn
/// agent requests.
///
/// Everything registered on `CacheFirstLayout` (base system prompt, pinned
/// static sections, and canonicalized tools) forms an immutable prefix whose
/// SHA-256 digest is exposed via [`Self::prefix_fingerprint`] and attached as
/// [`ChatRequest::prompt_cache_key`] (unless overridden).
///
/// Per-turn dynamic context (timestamps, thread IDs, recalled memories, TODOs)
/// is passed to [`Self::build_request`] and placed **strictly after** the
/// static prefix — never prepended to or interpolated into the system prompt.
#[derive(Debug, Clone)]
pub struct CacheFirstLayout {
    system_prompt: String,
    static_sections: BTreeMap<String, String>,
    tools: Vec<ToolSpec>,
    custom_cache_key: Option<String>,
    dynamic_header: String,
}

impl CacheFirstLayout {
    /// Creates a layout with a fixed base `system_prompt`.
    pub fn new(system_prompt: impl Into<String>) -> Self {
        Self {
            system_prompt: system_prompt.into(),
            static_sections: BTreeMap::new(),
            tools: Vec::new(),
            custom_cache_key: None,
            dynamic_header: "[Runtime Context]".to_string(),
        }
    }

    /// Adds a named static section (e.g. a pinned skill or policy block) that
    /// is rendered into the static system prefix in deterministic alphabetical
    /// key order.
    pub fn with_static_section(
        mut self,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        self.static_sections.insert(name.into(), content.into());
        self
    }

    /// Sets the tool definitions, deterministically sorted by name and
    /// JSON-canonicalized.
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = canonicalize_tool_specs(tools);
        self
    }

    /// Overrides the automatically derived `prompt_cache_key`.
    pub fn with_cache_key(mut self, key: impl Into<String>) -> Self {
        self.custom_cache_key = Some(key.into());
        self
    }

    /// Customizes the header prepended to the dynamic suffix message
    /// (defaults to `"[Runtime Context]"`).
    pub fn with_dynamic_header(mut self, header: impl Into<String>) -> Self {
        self.dynamic_header = header.into();
        self
    }

    /// Renders the byte-stable static system prompt (base prompt + sorted
    /// static sections).
    pub fn static_system_prompt(&self) -> String {
        if self.static_sections.is_empty() {
            return self.system_prompt.clone();
        }
        let mut out = self.system_prompt.clone();
        for (name, body) in &self.static_sections {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("## ");
            out.push_str(name);
            out.push('\n');
            out.push_str(body);
        }
        out
    }

    /// Returns the canonicalized tool specifications.
    pub fn tools(&self) -> &[ToolSpec] {
        &self.tools
    }

    /// Deterministic SHA-256 hex digest of the static prefix (rendered static
    /// system prompt + canonicalized tool schemas).
    pub fn prefix_fingerprint(&self) -> String {
        let system = self.static_system_prompt();
        let mut hasher = Sha256::new();
        hasher.update(b"sinew-cache-prefix-v1\n");
        hasher.update((system.len() as u64).to_be_bytes());
        hasher.update(system.as_bytes());
        hasher.update((self.tools.len() as u64).to_be_bytes());
        for tool in &self.tools {
            let encoded = serde_json::to_string(tool).unwrap_or_default();
            hasher.update((encoded.len() as u64).to_be_bytes());
            hasher.update(encoded.as_bytes());
        }
        hex_encode(&hasher.finalize())
    }

    /// Builds a [`ChatRequest`] with the static prefix first, conversation
    /// `history` after it, and optional per-turn `dynamic_suffix` placed
    /// strictly at the end (after the cache boundary).
    ///
    /// Any leading `Role::System` message already present in `history` is
    /// stripped so the static system prefix is never duplicated or mutated.
    pub fn build_request(
        &self,
        history: Vec<Message>,
        dynamic_suffix: Option<&str>,
    ) -> ChatRequest {
        let mut messages = Vec::with_capacity(history.len() + 2);
        let static_sys = self.static_system_prompt();
        if !static_sys.is_empty() {
            messages.push(Message::system(static_sys));
        }

        let mut iter = history.into_iter().peekable();
        while iter.peek().is_some_and(|m| m.role == Role::System) {
            iter.next();
        }
        messages.extend(iter);

        if let Some(suffix) = dynamic_suffix.map(str::trim).filter(|s| !s.is_empty()) {
            let content = if self.dynamic_header.is_empty() {
                suffix.to_string()
            } else {
                format!("{}\n{}", self.dynamic_header, suffix)
            };
            messages.push(Message::user(content));
        }

        let cache_key = self
            .custom_cache_key
            .clone()
            .unwrap_or_else(|| format!("sinew-{}", &self.prefix_fingerprint()[..16]));

        ChatRequest::new(messages)
            .with_tools(self.tools.clone())
            .with_prompt_cache_key(cache_key)
    }
}

/// Reason a turn's static prefix diverged from the previous turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheBustReason {
    /// The leading system message(s) changed between turns.
    SystemPromptChanged,
    /// The set or JSON schema of tool definitions changed between turns.
    ToolSchemasChanged,
    /// The same tools were provided, but in a different order.
    ToolOrderChanged,
}

/// Result of checking a single turn against the previous turn's static prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheBustReport {
    /// 1-based turn index recorded by the detector.
    pub turn: usize,
    /// Fingerprint of the combined static prefix on this turn.
    pub fingerprint: String,
    /// Empty on the first turn and on every cache-stable turn; non-empty when
    /// one or more prefix components drifted.
    pub reasons: Vec<CacheBustReason>,
}

impl CacheBustReport {
    /// `true` when this turn preserved the static prefix (or was the first turn).
    pub fn is_stable(&self) -> bool {
        self.reasons.is_empty()
    }
}

/// Cumulative prefix stability counters tracked by [`CacheBustDetector`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheBustStats {
    pub turns: usize,
    pub stable_turns: usize,
    pub busts: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PrefixSnapshot {
    system_hash: String,
    tools_ordered_hash: String,
    tools_canonical_hash: String,
    combined_hash: String,
}

/// Stateful multi-turn detector that catches accidental mid-session prompt
/// cache invalidations (e.g. a hook mutating the system prompt or a registry
/// emitting tools in non-deterministic order).
#[derive(Debug, Default, Clone)]
pub struct CacheBustDetector {
    last: Option<PrefixSnapshot>,
    stats: CacheBustStats,
}

impl CacheBustDetector {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inspects `req` and compares its leading system prompt and tool schemas
    /// against the previous turn.
    pub fn record_turn(&mut self, req: &ChatRequest) -> CacheBustReport {
        self.stats.turns += 1;
        let snap = snapshot_request(req);
        let mut reasons = Vec::new();

        if let Some(prev) = &self.last {
            if prev.system_hash != snap.system_hash {
                reasons.push(CacheBustReason::SystemPromptChanged);
            }
            if prev.tools_canonical_hash != snap.tools_canonical_hash {
                reasons.push(CacheBustReason::ToolSchemasChanged);
            } else if prev.tools_ordered_hash != snap.tools_ordered_hash {
                reasons.push(CacheBustReason::ToolOrderChanged);
            }
        }

        if reasons.is_empty() {
            self.stats.stable_turns += 1;
        } else {
            self.stats.busts += 1;
        }

        let report = CacheBustReport {
            turn: self.stats.turns,
            fingerprint: snap.combined_hash.clone(),
            reasons,
        };
        self.last = Some(snap);
        report
    }

    /// Returns cumulative stability statistics for this session.
    pub fn stats(&self) -> CacheBustStats {
        self.stats
    }

    /// Resets the detector for a fresh session.
    pub fn reset(&mut self) {
        self.last = None;
        self.stats = CacheBustStats::default();
    }
}

fn snapshot_request(req: &ChatRequest) -> PrefixSnapshot {
    let mut sys_hasher = Sha256::new();
    for msg in req.messages.iter().take_while(|m| m.role == Role::System) {
        sys_hasher.update((msg.content.len() as u64).to_be_bytes());
        sys_hasher.update(msg.content.as_bytes());
    }
    let system_hash = hex_encode(&sys_hasher.finalize());

    let tools_ordered_hash = hash_tools(&req.tools);
    let canonical = canonicalize_tool_specs(req.tools.clone());
    let tools_canonical_hash = hash_tools(&canonical);

    let mut combined = Sha256::new();
    combined.update(system_hash.as_bytes());
    combined.update(b":");
    combined.update(tools_ordered_hash.as_bytes());
    let combined_hash = hex_encode(&combined.finalize());

    PrefixSnapshot {
        system_hash,
        tools_ordered_hash,
        tools_canonical_hash,
        combined_hash,
    }
}

fn hash_tools(tools: &[ToolSpec]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((tools.len() as u64).to_be_bytes());
    for tool in tools {
        let encoded = serde_json::to_string(tool).unwrap_or_default();
        hasher.update((encoded.len() as u64).to_be_bytes());
        hasher.update(encoded.as_bytes());
    }
    hex_encode(&hasher.finalize())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(name: &str, description: &str, parameters: Value) -> ToolSpec {
        ToolSpec {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    #[test]
    fn canonicalize_sorts_tools_and_nested_schema_keys() {
        let t1 = spec(
            "zeta",
            "z",
            json!({"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "number"}}}),
        );
        let t2 = spec("alpha", "a", json!({"required": ["x"], "type": "object"}));

        let a = canonicalize_tool_specs(vec![t1.clone(), t2.clone()]);
        let b = canonicalize_tool_specs(vec![t2, t1]);

        assert_eq!(a[0].name, "alpha");
        assert_eq!(a[1].name, "zeta");
        assert_eq!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap()
        );
    }

    #[test]
    fn cache_first_layout_keeps_prefix_byte_identical_across_turns() {
        let layout = CacheFirstLayout::new("You are a coding agent.")
            .with_static_section("skills", "Use cargo test.")
            .with_static_section("format", "Be concise.")
            .with_tools(vec![
                spec("write_file", "Write", json!({"type": "object"})),
                spec("read_file", "Read", json!({"type": "object"})),
            ]);

        let mut detector = CacheBustDetector::new();

        let r1 = layout.build_request(
            vec![Message::user("hello")],
            Some("timestamp=2026-12-20T01:00:00Z thread=t1"),
        );
        let r2 = layout.build_request(
            vec![
                Message::user("hello"),
                Message::assistant("hi"),
                Message::user("next"),
            ],
            Some("timestamp=2026-12-20T01:05:00Z thread=t1"),
        );

        assert_eq!(r1.messages[0].role, Role::System);
        assert_eq!(r1.messages[0].content, r2.messages[0].content);
        assert!(r1
            .messages
            .last()
            .unwrap()
            .content
            .contains("[Runtime Context]"));
        assert!(r2.messages.last().unwrap().content.contains("01:05:00Z"));
        assert_eq!(r1.prompt_cache_key, r2.prompt_cache_key);

        let rep1 = detector.record_turn(&r1);
        let rep2 = detector.record_turn(&r2);
        assert!(rep1.is_stable());
        assert!(rep2.is_stable());
        assert_eq!(rep1.fingerprint, rep2.fingerprint);
        assert_eq!(
            detector.stats(),
            CacheBustStats {
                turns: 2,
                stable_turns: 2,
                busts: 0
            }
        );
    }

    #[test]
    fn detector_flags_system_change_tool_reorder_and_schema_change() {
        let mut detector = CacheBustDetector::new();
        let tools_ab = vec![
            spec("a", "A", json!({"type": "object"})),
            spec("b", "B", json!({"type": "object"})),
        ];
        let tools_ba = vec![tools_ab[1].clone(), tools_ab[0].clone()];
        let tools_modified = vec![
            spec("a", "A modified", json!({"type": "object"})),
            tools_ab[1].clone(),
        ];

        let t1 = ChatRequest::new(vec![Message::system("sys v1"), Message::user("hi")])
            .with_tools(tools_ab.clone());
        assert!(detector.record_turn(&t1).is_stable());

        // Reordered tools -> ToolOrderChanged (not ToolSchemasChanged)
        let t2 = ChatRequest::new(vec![Message::system("sys v1"), Message::user("hi 2")])
            .with_tools(tools_ba);
        let r2 = detector.record_turn(&t2);
        assert_eq!(r2.reasons, vec![CacheBustReason::ToolOrderChanged]);

        // System prompt mutated + tool schema mutated
        let t3 = ChatRequest::new(vec![Message::system("sys v2"), Message::user("hi 3")])
            .with_tools(tools_modified);
        let r3 = detector.record_turn(&t3);
        assert_eq!(
            r3.reasons,
            vec![
                CacheBustReason::SystemPromptChanged,
                CacheBustReason::ToolSchemasChanged,
            ]
        );
        assert_eq!(detector.stats().busts, 2);
        assert_eq!(detector.stats().stable_turns, 1);
    }
}
