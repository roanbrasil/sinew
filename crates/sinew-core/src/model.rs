use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::{
    stream::{events_from_response, ChatStream},
    Message, Result, ToolSpec,
};

/// Constrains the shape of the model's text reply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Any JSON object (OpenAI `json_object`).
    Json,
    /// JSON matching a schema (OpenAI `json_schema`). Providers without native
    /// support ignore it; [`StructuredOutput`](crate::StructuredOutput) also
    /// puts the schema in the prompt so the request still works.
    JsonSchema {
        name: String,
        schema: serde_json::Value,
    },
}

/// Whether and which tool the model must call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    /// Must call some tool.
    Required,
    /// Must call this tool.
    Tool(String),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// Optional cross-provider prompt cache routing key (e.g. OpenAI
    /// `prompt_cache_key`). Requests sharing a static prefix and routing key
    /// are routed to the same cache shard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// Optional request-level metadata (e.g. tenant tier, route hints) used by
    /// routers and hooks without changing the message list.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub metadata: std::collections::BTreeMap<String, String>,
}

impl From<Vec<Message>> for ChatRequest {
    fn from(messages: Vec<Message>) -> Self {
        Self::new(messages)
    }
}

impl From<Message> for ChatRequest {
    fn from(m: Message) -> Self {
        Self::new(vec![m])
    }
}

/// A single user message.
impl From<String> for ChatRequest {
    fn from(text: String) -> Self {
        Self::new(vec![Message::user(text)])
    }
}

/// A single user message.
impl From<&str> for ChatRequest {
    fn from(text: &str) -> Self {
        Self::new(vec![Message::user(text)])
    }
}

impl ChatRequest {
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Default::default()
        }
    }
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }
    pub fn with_temperature(mut self, t: f32) -> Self {
        self.temperature = Some(t);
        self
    }
    pub fn with_max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = Some(n);
        self
    }
    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }
    pub fn with_response_format(mut self, format: ResponseFormat) -> Self {
        self.response_format = Some(format);
        self
    }
    pub fn with_prompt_cache_key(mut self, key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(key.into());
        self
    }

    /// Sets a single request-level metadata entry (e.g. tenant tier or route hint).
    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Returns the value of a request-level metadata key, if present.
    pub fn metadata_get(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    /// Returns `true` when the request carries a metadata entry matching `(key, value)`.
    pub fn has_metadata(&self, key: &str, value: &str) -> bool {
        self.metadata_get(key) == Some(value)
    }
}

/// Token counts for one response (or a sum of several).
///
/// `input_tokens` is the whole prompt, including any part served from the
/// provider's prompt cache (`cached_input_tokens`) or written to it
/// (`cache_creation_input_tokens`). `output_tokens` includes reasoning /
/// thinking tokens, which are also reported on their own in
/// `reasoning_tokens`. The extra fields are zero when the provider does not
/// report them; build values with `..Default::default()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    /// Prompt tokens read from the provider's cache (subset of `input_tokens`).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cached_input_tokens: u32,
    /// Prompt tokens written to the cache (Anthropic; subset of `input_tokens`).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_creation_input_tokens: u32,
    /// Reasoning / thinking tokens (subset of `output_tokens`).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub reasoning_tokens: u32,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

impl Usage {
    pub fn new(input_tokens: u32, output_tokens: u32) -> Self {
        Self {
            input_tokens,
            output_tokens,
            ..Default::default()
        }
    }

    pub fn total_tokens(&self) -> u32 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    /// Estimated cost in USD from the built-in [price table](crate::pricing),
    /// or `None` when the model is unknown (local models, new releases).
    pub fn cost(&self, model: &str) -> Option<f64> {
        crate::pricing::price_for(model).map(|p| p.cost(self))
    }

    /// Fraction of prompt input tokens served from the provider's prompt cache
    /// (`cached_input_tokens / input_tokens`), in `0.0..=1.0`. Returns `0.0`
    /// when `input_tokens == 0`.
    pub fn cache_hit_ratio(&self) -> f64 {
        if self.input_tokens == 0 {
            return 0.0;
        }
        let cached = self.cached_input_tokens.min(self.input_tokens);
        f64::from(cached) / f64::from(self.input_tokens)
    }

    /// Estimated net USD saved by prompt caching relative to uncached input
    /// pricing for `model` (positive when cache read discounts exceed any
    /// cache write surcharge), or `None` when the model is unknown.
    pub fn cache_savings(&self, model: &str) -> Option<f64> {
        crate::pricing::price_for(model).map(|p| p.cache_savings(self))
    }
}

impl std::ops::Add for Usage {
    type Output = Usage;
    fn add(mut self, rhs: Usage) -> Usage {
        self += rhs;
        self
    }
}

impl std::ops::AddAssign for Usage {
    fn add_assign(&mut self, rhs: Usage) {
        self.input_tokens = self.input_tokens.saturating_add(rhs.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(rhs.output_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(rhs.cached_input_tokens);
        self.cache_creation_input_tokens = self
            .cache_creation_input_tokens
            .saturating_add(rhs.cache_creation_input_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(rhs.reasoning_tokens);
    }
}

impl std::iter::Sum for Usage {
    fn sum<I: Iterator<Item = Usage>>(iter: I) -> Usage {
        iter.fold(Usage::default(), |a, b| a + b)
    }
}

impl ChatResponse {
    /// Estimated cost of this response in USD (see [`Usage::cost`]); uses the
    /// model name the provider reported.
    pub fn cost(&self) -> Option<f64> {
        self.usage.cost(&self.model)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub message: Message,
    pub usage: Usage,
    pub model: String,
}

/// What a model (and the way Sinew talks to it) supports. `false` means
/// unsupported *or unknown*: custom models report nothing unless they
/// override [`ChatModel::capabilities`].
///
/// Hosted and local OpenAI-compatible servers vary by model (a text-only
/// model behind an endpoint that accepts images still cannot see them), so
/// treat these as what the provider's API accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Capabilities {
    /// Calls tools.
    pub tools: bool,
    /// Streams incrementally (not the default whole-response fallback).
    pub streaming: bool,
    /// Accepts images.
    pub vision: bool,
    /// Accepts PDF documents.
    pub pdf: bool,
    /// Accepts audio input.
    pub audio: bool,
    /// Native schema-constrained output for [`ResponseFormat::JsonSchema`]
    /// (otherwise `StructuredOutput` falls back to a tool call or prompt).
    pub json_schema: bool,
    /// Reports cached prompt tokens in [`Usage::cached_input_tokens`].
    pub cached_tokens: bool,
    /// Honors sampling parameters such as `temperature`.
    pub sampling: bool,
    /// Honors [`ToolChoice::Tool`] (forcing one specific tool).
    pub forced_tool_choice: bool,
}

impl Capabilities {
    /// Nothing known.
    pub const fn none() -> Self {
        Self {
            tools: false,
            streaming: false,
            vision: false,
            pdf: false,
            audio: false,
            json_schema: false,
            cached_tokens: false,
            sampling: false,
            forced_tool_choice: false,
        }
    }

    /// Everything supported (e.g. test models).
    pub const fn all() -> Self {
        Self {
            tools: true,
            streaming: true,
            vision: true,
            pdf: true,
            audio: true,
            json_schema: true,
            cached_tokens: true,
            sampling: true,
            forced_tool_choice: true,
        }
    }

    pub const fn with_tools(mut self, v: bool) -> Self {
        self.tools = v;
        self
    }
    pub const fn with_streaming(mut self, v: bool) -> Self {
        self.streaming = v;
        self
    }
    pub const fn with_vision(mut self, v: bool) -> Self {
        self.vision = v;
        self
    }
    pub const fn with_pdf(mut self, v: bool) -> Self {
        self.pdf = v;
        self
    }
    pub const fn with_audio(mut self, v: bool) -> Self {
        self.audio = v;
        self
    }
    pub const fn with_json_schema(mut self, v: bool) -> Self {
        self.json_schema = v;
        self
    }
    pub const fn with_cached_tokens(mut self, v: bool) -> Self {
        self.cached_tokens = v;
        self
    }
    pub const fn with_sampling(mut self, v: bool) -> Self {
        self.sampling = v;
        self
    }
    pub const fn with_forced_tool_choice(mut self, v: bool) -> Self {
        self.forced_tool_choice = v;
        self
    }
}

/// Anything that can answer a chat request.
#[async_trait]
pub trait ChatModel: Send + Sync {
    /// Model identifier used in traces.
    fn name(&self) -> &str;
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse>;

    /// Streams the response as [`StreamEvent`](crate::StreamEvent)s.
    ///
    /// The default implementation calls [`chat`](Self::chat) and replays the
    /// whole response as a single text delta plus complete tool calls, so
    /// every model can be streamed; providers override it with real
    /// incremental output. Errors that happen before the first byte are
    /// returned directly; later ones arrive as `Err` items.
    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream> {
        let resp = self.chat(request).await?;
        let events = events_from_response(resp).into_iter().map(Ok);
        Ok(Box::pin(futures_util::stream::iter(events)))
    }

    /// What this model supports; see [`Capabilities`]. The default reports
    /// nothing; providers and wrappers override it.
    fn capabilities(&self) -> Capabilities {
        Capabilities::none()
    }
}

#[async_trait]
impl<T: ChatModel + ?Sized> ChatModel for Arc<T> {
    fn name(&self) -> &str {
        (**self).name()
    }
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        (**self).chat(request).await
    }
    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream> {
        (**self).chat_stream(request).await
    }
    fn capabilities(&self) -> Capabilities {
        (**self).capabilities()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_defaults_empty() {
        let req = ChatRequest::from("hello");
        assert!(req.metadata.is_empty());
        assert_eq!(req.metadata_get("tier"), None);
        assert!(!req.has_metadata("tier", "pro"));
    }

    #[test]
    fn with_metadata_sets_and_overwrites_keys() {
        let req = ChatRequest::from("hello")
            .with_metadata("tier", "free")
            .with_metadata("region", "us-east")
            .with_metadata("tier", "pro");

        assert_eq!(req.metadata.len(), 2);
        assert_eq!(req.metadata_get("tier"), Some("pro"));
        assert_eq!(req.metadata_get("region"), Some("us-east"));
        assert_eq!(req.metadata_get("missing"), None);

        assert!(req.has_metadata("tier", "pro"));
        assert!(!req.has_metadata("tier", "free"));
        assert!(!req.has_metadata("missing", "pro"));
    }

    #[test]
    fn metadata_serde_roundtrip_and_skip_when_empty() {
        let empty = ChatRequest::from("hello");
        let empty_json = serde_json::to_value(&empty).unwrap();
        assert!(empty_json.get("metadata").is_none());

        let with_meta = ChatRequest::from("hello").with_metadata("tenant", "acme");
        let json = serde_json::to_string(&with_meta).unwrap();
        let decoded: ChatRequest = serde_json::from_str(&json).unwrap();
        assert!(decoded.has_metadata("tenant", "acme"));
        assert_eq!(decoded.metadata_get("tenant"), Some("acme"));
    }
}
