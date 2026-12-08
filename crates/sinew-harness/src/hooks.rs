//! Hooks (middleware) around model and tool calls.
//!
//! Every method has a no-op default, so a hook implements only what it needs.
//! Hooks run in registration order.

use async_trait::async_trait;
use sinew_core::{ChatRequest, ChatResponse, ToolCall};

use crate::approval::{ApprovalRecord, RiskLevel};
use crate::Result;

/// Where a hook is running.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookContext {
    pub thread_id: String,
    /// Model calls already made in this turn.
    pub step: u32,
    /// Subagent nesting level (0 = top-level agent).
    pub depth: usize,
    /// Name of the agent (or subagent) running.
    pub agent: String,
}

/// Where in a step [`Hook::should_stop`] is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StepPhase {
    /// In the `agent` node, before the model is called (after the budget
    /// checks).
    BeforeModel,
    /// In the `tools` node, before the approved tool calls of the step run
    /// (also after a human answered an approval request).
    BeforeTools,
}

/// A `before_tool` verdict. When several hooks and the permission policy
/// disagree, the most restrictive verdict wins (deny > ask > allow).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolDecision {
    Allow,
    /// Pause the run for human approval (see [`Agent::resume`](crate::Agent::resume)).
    /// Bypassed when [`AgentBuilder::auto_approve`](crate::AgentBuilder::auto_approve) is enabled.
    Ask(String),
    /// Pause the run for mandatory human approval (for example from a
    /// governance policy): unlike [`Ask`](Self::Ask), `auto_approve` / `--yes`
    /// cannot bypass it. Inside a subagent (where no human can answer), it
    /// becomes a denial.
    RequireApproval(String),
    /// Do not run the tool; the model sees `error: permission denied: <reason>`.
    Deny(String),
}

#[async_trait]
pub trait Hook: Send + Sync {
    /// Inspect or rewrite the request (messages, tools, temperature...).
    /// An error aborts the run.
    async fn before_model(&self, _ctx: &HookContext, _request: &mut ChatRequest) -> Result<()> {
        Ok(())
    }

    /// Inspect or rewrite the model's reply before it enters the state.
    async fn after_model(&self, _ctx: &HookContext, _response: &mut ChatResponse) -> Result<()> {
        Ok(())
    }

    /// Allow, deny or ask for approval; may rewrite the call's arguments.
    async fn before_tool(&self, _ctx: &HookContext, _call: &mut ToolCall) -> ToolDecision {
        ToolDecision::Allow
    }

    /// Inspect or rewrite a tool's output before the model sees it.
    async fn after_tool(&self, _ctx: &HookContext, _call: &ToolCall, _output: &mut String) {}

    /// Ends the turn when it returns `Some(reason)`: a kill switch checked
    /// at every step. Before a model call, the model is not called; before
    /// tools, every pending call is answered with `skipped: <reason>`. The
    /// turn then finishes with
    /// [`StopReason::Guardrail(reason)`](crate::StopReason::Guardrail).
    async fn should_stop(&self, _ctx: &HookContext, _phase: StepPhase) -> Option<String> {
        None
    }

    /// The risk level of this call, if the hook knows it (a policy engine,
    /// for example). The harness uses the highest of every hook's answer
    /// and the [`ApprovalConfig`](crate::ApprovalConfig) level; it is
    /// carried in the [`ApprovalRequest`](crate::ApprovalRequest), and
    /// calls at or above [`ApprovalConfig::ask_at`](crate::ApprovalConfig::ask_at)
    /// need approval. Asked for every call after
    /// [`before_tool`](Self::before_tool).
    async fn tool_risk(&self, _ctx: &HookContext, _call: &ToolCall) -> Option<RiskLevel> {
        None
    }

    /// Called for every approval decision, in
    /// [`Agent::resume`](crate::Agent::resume), with the request exactly as
    /// it was shown. Wire an audit log here. Also called for approvals
    /// refused because they did not satisfy the
    /// [`Confirmation`](crate::Confirmation) (`ApprovalOutcome::Rejected`).
    async fn on_approval(&self, _ctx: &HookContext, _record: &ApprovalRecord) {}
}
