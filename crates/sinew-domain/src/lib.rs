//! Validated bounded contexts and contracts for tool requests.
//! The host binds the tenant and agent. Only the owning service may mutate its state.
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sinew_govern::{Decision, GovernError, Policy, Request, RequestKind};
use std::collections::HashSet;

/// An offline example for Scope and the CLI.
pub const REFUNDS: &str = include_str!("refunds.json");

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Context {
    pub id: String,
    pub owner: String,
    pub agents: Vec<String>,
    pub tools: Vec<String>,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Allow,
    Ask,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub agent: String,
    pub tool: String,
    pub mode: Mode,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "limit"
    )]
    pub max_cents: Option<u64>,
}
fn limit<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    u64::deserialize(d).map(Some)
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Map {
    pub tenant: String,
    pub contexts: Vec<Context>,
    pub contracts: Vec<Contract>,
}

/// An immutable map. A single agent belongs to one context within a tenant.
#[derive(Debug, Clone)]
pub struct DomainPolicy(Map);
fn valid(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
}
impl TryFrom<Map> for DomainPolicy {
    type Error = String;
    fn try_from(map: Map) -> Result<Self, String> {
        if !valid(&map.tenant) || map.contexts.is_empty() {
            return Err("Provide a tenant and at least one context".into());
        }
        let (mut contexts, mut agents, mut tools, mut pairs) = (
            HashSet::new(),
            HashSet::new(),
            HashSet::new(),
            HashSet::new(),
        );
        for c in &map.contexts {
            if !valid(&c.id) || !contexts.insert(&c.id) || c.owner.trim().is_empty() {
                return Err(format!(
                    "Invalid context, duplicate ID or missing owner: {}",
                    c.id
                ));
            }
            for a in &c.agents {
                if !valid(a) || !agents.insert(a) {
                    return Err(format!("Invalid or duplicate agent: {a}"));
                }
            }
            for t in &c.tools {
                if !valid(t) || !tools.insert(format!("{}.{t}", c.id)) {
                    return Err(format!("Invalid or duplicate tool: {t}"));
                }
            }
        }
        for g in &map.contracts {
            if !agents.contains(&g.agent)
                || !tools.contains(&g.tool)
                || !pairs.insert((&g.agent, &g.tool))
                || g.max_cents == Some(0)
            {
                return Err(format!(
                    "Unknown endpoint, duplicate contract or zero limit: {} → {}",
                    g.agent, g.tool
                ));
            }
        }
        Ok(Self(map))
    }
}
impl DomainPolicy {
    pub fn map(&self) -> &Map {
        &self.0
    }
    /// Evaluate a single proposed call. Missing grants and invalid amounts fail closed.
    pub fn decide(&self, tenant: &str, agent: &str, tool: &str, args: &Value) -> Decision {
        if self.0.tenant != tenant {
            return Decision::deny("Tenant mismatch");
        }
        let Some(g) = self
            .0
            .contracts
            .iter()
            .find(|g| g.agent == agent && g.tool == tool)
        else {
            return Decision::deny("No contract for this agent and tool");
        };
        if !args.is_object() {
            return Decision::deny("Expected an argument object");
        }
        if let Some(max) = g.max_cents {
            if !args["amount_cents"]
                .as_u64()
                .is_some_and(|v| v > 0 && v <= max)
            {
                return Decision::deny(format!("amount_cents must be an integer from 1 to {max}"));
            }
        }
        match g.mode {
            Mode::Ask => Decision::ask("The owner requires human approval"),
            Mode::Allow => Decision::allow(),
        }
    }
}
#[async_trait]
impl Policy for DomainPolicy {
    fn id(&self) -> &str {
        "domain-contracts"
    }
    async fn evaluate(&self, request: &Request) -> Result<Option<Decision>, GovernError> {
        if request.kind != RequestKind::Tool {
            return Ok(None);
        }
        Ok(Some(self.decide(
            request.tenant.as_deref().unwrap_or_default(),
            &request.agent,
            request.tool.as_deref().unwrap_or_default(),
            &request.arguments,
        )))
    }
}
