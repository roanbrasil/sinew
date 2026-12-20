//! Google **A2UI v1.0** (*Agent-to-User Interface*) protocol types and
//! catalog security validator.
//!
//! A2UI separates **declarative UI layout** (`update_components`) from **state**
//! (`update_data_model`) using a flat, adjacency-list component graph that can
//! be streamed incrementally over SSE, AG-UI, or A2A message parts.
//!
//! Crucially, agents never emit executable HTML or JavaScript: every outgoing
//! [`A2uiMessage`] is validated against a client-owned [`ComponentCatalog`]
//! allow-list before reaching the renderer, rejecting unknown components,
//! disallowed properties, and unsafe URL schemes (`javascript:`, `data:`, etc.).
//!
//! ```
//! use serde_json::json;
//! use sinew_core::a2ui::{
//!     call_binding, path_binding, A2uiComponent, ComponentCatalog, SurfaceBuilder,
//! };
//!
//! let catalog = ComponentCatalog::standard();
//! let messages = SurfaceBuilder::new("surface-1", "sinew.standard.v1", "root")
//!     .with_title("Confirm Action")
//!     .component(A2uiComponent::new("root", "Card").with_children(["title", "ok"]))
//!     .component(A2uiComponent::new("title", "Text").with_prop("text", path_binding("/heading")))
//!     .component(
//!         A2uiComponent::new("ok", "Button")
//!             .with_prop("label", json!("Continue"))
//!             .with_prop("onPress", call_binding("confirm", json!({"ok": true}))),
//!     )
//!     .data("/heading", json!("Ready to deploy?"))
//!     .build_validated(&catalog)
//!     .expect("valid standard surface");
//!
//! assert_eq!(messages.len(), 3);
//! ```

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Protocol version implemented by this module.
pub const A2UI_VERSION: &str = "1.0";

/// Standard Sinew catalog identifier matched by [`ComponentCatalog::standard`].
pub const STANDARD_CATALOG_ID: &str = "sinew.standard.v1";

/// Maximum JSON nesting depth allowed in component props during validation.
const MAX_PROP_DEPTH: usize = 16;

/// Maximum number of components permitted in a single `UpdateComponents` batch.
const MAX_COMPONENTS_PER_BATCH: usize = 512;

/// A2UI v1.0 wire message exchanged between an agent and a client renderer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum A2uiMessage {
    /// Initializes a new UI surface bound to a client-advertised catalog.
    CreateSurface {
        surface_id: String,
        catalog_id: String,
        root_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    /// Upserts one or more flat adjacency-list components on a surface.
    UpdateComponents {
        surface_id: String,
        components: Vec<A2uiComponent>,
    },
    /// Updates data bound by `@path` references at a JSON Pointer path.
    UpdateDataModel {
        surface_id: String,
        path: String,
        value: Value,
    },
    /// Removes a surface from the client renderer.
    DeleteSurface { surface_id: String },
    /// Agent-to-renderer typed RPC invocation (e.g. scroll, focus, toast).
    CallRendererFunction {
        surface_id: String,
        function: String,
        #[serde(default)]
        args: Value,
    },
    /// Renderer-to-agent typed RPC invocation (e.g. button press, form submit).
    CallAgentFunction {
        surface_id: String,
        function: String,
        #[serde(default)]
        args: Value,
    },
}

impl A2uiMessage {
    /// Returns the `surface_id` targeted by this message.
    pub fn surface_id(&self) -> &str {
        match self {
            Self::CreateSurface { surface_id, .. }
            | Self::UpdateComponents { surface_id, .. }
            | Self::UpdateDataModel { surface_id, .. }
            | Self::DeleteSurface { surface_id }
            | Self::CallRendererFunction { surface_id, .. }
            | Self::CallAgentFunction { surface_id, .. } => surface_id,
        }
    }
}

/// One node in an A2UI surface's adjacency-list component graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct A2uiComponent {
    pub id: String,
    pub component: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub props: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<String>,
}

impl A2uiComponent {
    pub fn new(id: impl Into<String>, component: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            component: component.into(),
            props: BTreeMap::new(),
            children: Vec::new(),
        }
    }

    pub fn with_prop(mut self, name: impl Into<String>, value: Value) -> Self {
        self.props.insert(name.into(), value);
        self
    }

    pub fn with_children<I, S>(mut self, children: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.children = children.into_iter().map(Into::into).collect();
        self
    }
}

/// Builds an A2UI `@path` reactive data-binding object (`{"@path": path}`).
pub fn path_binding(path: impl Into<String>) -> Value {
    json!({ "@path": path.into() })
}

/// Builds an A2UI `@call` action-binding object (`{"@call": function, "args": args}`).
pub fn call_binding(function: impl Into<String>, args: Value) -> Value {
    json!({ "@call": function.into(), "args": args })
}

/// Allow-list specification for a single component type in a [`ComponentCatalog`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentSpec {
    pub name: String,
    pub allowed_props: BTreeSet<String>,
    pub allow_children: bool,
    /// Properties whose string values must be safe HTTP(S) or relative URLs.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub url_props: BTreeSet<String>,
}

impl ComponentSpec {
    pub fn new(name: impl Into<String>, allow_children: bool) -> Self {
        Self {
            name: name.into(),
            allowed_props: BTreeSet::new(),
            allow_children,
            url_props: BTreeSet::new(),
        }
    }

    pub fn with_props<I, S>(mut self, props: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_props.extend(props.into_iter().map(Into::into));
        self
    }

    pub fn with_url_props<I, S>(mut self, props: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for p in props {
            let s = p.into();
            self.allowed_props.insert(s.clone());
            self.url_props.insert(s);
        }
        self
    }
}

/// Security violation reported by [`ComponentCatalog::validate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CatalogViolation {
    InvalidStructure {
        detail: String,
    },
    UnknownComponent {
        component_id: String,
        component: String,
    },
    DisallowedProp {
        component_id: String,
        component: String,
        prop: String,
    },
    ChildrenNotAllowed {
        component_id: String,
        component: String,
    },
    UnsafeUrl {
        component_id: String,
        prop: String,
        value: String,
    },
}

/// Client-owned allow-list of permitted A2UI components and properties.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentCatalog {
    pub id: String,
    pub components: BTreeMap<String, ComponentSpec>,
}

impl ComponentCatalog {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            components: BTreeMap::new(),
        }
    }

    pub fn allow(mut self, spec: ComponentSpec) -> Self {
        self.components.insert(spec.name.clone(), spec);
        self
    }

    /// Standard zero-trust catalog suitable for HITL approvals, forms, and
    /// structured agent outputs.
    pub fn standard() -> Self {
        Self::new(STANDARD_CATALOG_ID)
            .allow(ComponentSpec::new("Card", true).with_props(["title", "variant"]))
            .allow(ComponentSpec::new("Column", true).with_props(["gap", "align"]))
            .allow(ComponentSpec::new("Row", true).with_props(["gap", "align", "justify"]))
            .allow(ComponentSpec::new("Text", false).with_props(["text", "variant", "muted"]))
            .allow(ComponentSpec::new("Badge", false).with_props(["label", "tone"]))
            .allow(ComponentSpec::new("Alert", false).with_props(["title", "message", "severity"]))
            .allow(ComponentSpec::new("KeyValue", false).with_props([
                "label",
                "value",
                "sensitive",
            ]))
            .allow(
                ComponentSpec::new("Button", false)
                    .with_props(["label", "variant", "disabled", "onPress"]),
            )
            .allow(ComponentSpec::new("TextField", false).with_props([
                "label",
                "value",
                "placeholder",
                "required",
                "onChange",
            ]))
            .allow(ComponentSpec::new("Divider", false))
            .allow(
                ComponentSpec::new("Link", false)
                    .with_props(["label"])
                    .with_url_props(["href"]),
            )
    }

    /// Validates a single [`A2uiMessage`] against this catalog.
    pub fn validate(&self, msg: &A2uiMessage) -> Result<(), Vec<CatalogViolation>> {
        let mut violations = Vec::new();
        if msg.surface_id().trim().is_empty() {
            violations.push(CatalogViolation::InvalidStructure {
                detail: "surface_id must not be empty".into(),
            });
        }

        match msg {
            A2uiMessage::CreateSurface {
                catalog_id,
                root_id,
                ..
            } => {
                if catalog_id.trim().is_empty() {
                    violations.push(CatalogViolation::InvalidStructure {
                        detail: "catalog_id must not be empty".into(),
                    });
                }
                if root_id.trim().is_empty() {
                    violations.push(CatalogViolation::InvalidStructure {
                        detail: "root_id must not be empty".into(),
                    });
                }
            }
            A2uiMessage::UpdateComponents { components, .. } => {
                if components.len() > MAX_COMPONENTS_PER_BATCH {
                    violations.push(CatalogViolation::InvalidStructure {
                        detail: format!(
                            "component batch size {} exceeds limit {}",
                            components.len(),
                            MAX_COMPONENTS_PER_BATCH
                        ),
                    });
                }
                for comp in components {
                    self.validate_component(comp, &mut violations);
                }
            }
            A2uiMessage::UpdateDataModel { path, value, .. } => {
                if !path.is_empty() && !path.starts_with('/') {
                    violations.push(CatalogViolation::InvalidStructure {
                        detail: format!("data model path '{path}' must be empty or start with '/'"),
                    });
                }
                if json_depth(value) > MAX_PROP_DEPTH {
                    violations.push(CatalogViolation::InvalidStructure {
                        detail: "data model value exceeds maximum nesting depth".into(),
                    });
                }
            }
            A2uiMessage::DeleteSurface { .. } => {}
            A2uiMessage::CallRendererFunction { function, args, .. }
            | A2uiMessage::CallAgentFunction { function, args, .. } => {
                if function.trim().is_empty() {
                    violations.push(CatalogViolation::InvalidStructure {
                        detail: "RPC function name must not be empty".into(),
                    });
                }
                if json_depth(args) > MAX_PROP_DEPTH {
                    violations.push(CatalogViolation::InvalidStructure {
                        detail: "RPC arguments exceed maximum nesting depth".into(),
                    });
                }
            }
        }

        if violations.is_empty() {
            Ok(())
        } else {
            Err(violations)
        }
    }

    /// Validates a slice of [`A2uiMessage`]s, collecting all violations.
    pub fn validate_all(&self, messages: &[A2uiMessage]) -> Result<(), Vec<CatalogViolation>> {
        let mut all = Vec::new();
        for msg in messages {
            if let Err(v) = self.validate(msg) {
                all.extend(v);
            }
        }
        if all.is_empty() {
            Ok(())
        } else {
            Err(all)
        }
    }

    fn validate_component(&self, comp: &A2uiComponent, violations: &mut Vec<CatalogViolation>) {
        if comp.id.trim().is_empty() {
            violations.push(CatalogViolation::InvalidStructure {
                detail: "component id must not be empty".into(),
            });
        }
        let Some(spec) = self.components.get(&comp.component) else {
            violations.push(CatalogViolation::UnknownComponent {
                component_id: comp.id.clone(),
                component: comp.component.clone(),
            });
            return;
        };
        if !spec.allow_children && !comp.children.is_empty() {
            violations.push(CatalogViolation::ChildrenNotAllowed {
                component_id: comp.id.clone(),
                component: comp.component.clone(),
            });
        }
        for (prop, val) in &comp.props {
            if !spec.allowed_props.contains(prop) {
                violations.push(CatalogViolation::DisallowedProp {
                    component_id: comp.id.clone(),
                    component: comp.component.clone(),
                    prop: prop.clone(),
                });
                continue;
            }
            if json_depth(val) > MAX_PROP_DEPTH {
                violations.push(CatalogViolation::InvalidStructure {
                    detail: format!("prop '{prop}' on '{}' exceeds max depth", comp.id),
                });
            }
            if spec.url_props.contains(prop) {
                if let Some(s) = val.as_str() {
                    if !is_safe_url(s) {
                        violations.push(CatalogViolation::UnsafeUrl {
                            component_id: comp.id.clone(),
                            prop: prop.clone(),
                            value: s.to_string(),
                        });
                    }
                }
            }
        }
    }
}

/// Returns `true` only for `https://`, `http://`, or relative paths (rejecting
/// `javascript:`, `data:`, `vbscript:`, `file:`, and protocol-relative `//`).
fn is_safe_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("https://") || lower.starts_with("http://") {
        return true;
    }
    if trimmed.starts_with('/') && !trimmed.starts_with("//") {
        return true;
    }
    false
}

fn json_depth(val: &Value) -> usize {
    match val {
        Value::Array(items) => 1 + items.iter().map(json_depth).max().unwrap_or(0),
        Value::Object(map) => 1 + map.values().map(json_depth).max().unwrap_or(0),
        _ => 1,
    }
}

/// Fluent builder for constructing a declarative A2UI surface message sequence.
#[derive(Debug, Clone)]
pub struct SurfaceBuilder {
    surface_id: String,
    catalog_id: String,
    root_id: String,
    title: Option<String>,
    components: Vec<A2uiComponent>,
    data_updates: Vec<(String, Value)>,
}

impl SurfaceBuilder {
    pub fn new(
        surface_id: impl Into<String>,
        catalog_id: impl Into<String>,
        root_id: impl Into<String>,
    ) -> Self {
        Self {
            surface_id: surface_id.into(),
            catalog_id: catalog_id.into(),
            root_id: root_id.into(),
            title: None,
            components: Vec::new(),
            data_updates: Vec::new(),
        }
    }

    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    pub fn component(mut self, component: A2uiComponent) -> Self {
        self.components.push(component);
        self
    }

    pub fn data(mut self, path: impl Into<String>, value: Value) -> Self {
        self.data_updates.push((path.into(), value));
        self
    }

    /// Emits `[CreateSurface, UpdateComponents?, UpdateDataModel*]` without validation.
    pub fn build(self) -> Vec<A2uiMessage> {
        let mut out = Vec::with_capacity(2 + self.data_updates.len());
        out.push(A2uiMessage::CreateSurface {
            surface_id: self.surface_id.clone(),
            catalog_id: self.catalog_id,
            root_id: self.root_id,
            title: self.title,
        });
        if !self.components.is_empty() {
            out.push(A2uiMessage::UpdateComponents {
                surface_id: self.surface_id.clone(),
                components: self.components,
            });
        }
        for (path, value) in self.data_updates {
            out.push(A2uiMessage::UpdateDataModel {
                surface_id: self.surface_id.clone(),
                path,
                value,
            });
        }
        out
    }

    /// Builds the surface messages and validates every message against `catalog`.
    pub fn build_validated(
        self,
        catalog: &ComponentCatalog,
    ) -> Result<Vec<A2uiMessage>, Vec<CatalogViolation>> {
        let messages = self.build();
        catalog.validate_all(&messages)?;
        Ok(messages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_serialization_of_all_message_variants() {
        let messages = vec![
            A2uiMessage::CreateSurface {
                surface_id: "s1".into(),
                catalog_id: STANDARD_CATALOG_ID.into(),
                root_id: "root".into(),
                title: Some("Hello".into()),
            },
            A2uiMessage::UpdateComponents {
                surface_id: "s1".into(),
                components: vec![
                    A2uiComponent::new("root", "Text").with_prop("text", path_binding("/msg"))
                ],
            },
            A2uiMessage::UpdateDataModel {
                surface_id: "s1".into(),
                path: "/msg".into(),
                value: json!("hi"),
            },
            A2uiMessage::CallRendererFunction {
                surface_id: "s1".into(),
                function: "focus".into(),
                args: json!({"id": "root"}),
            },
            A2uiMessage::CallAgentFunction {
                surface_id: "s1".into(),
                function: "submit".into(),
                args: json!({"ok": true}),
            },
            A2uiMessage::DeleteSurface {
                surface_id: "s1".into(),
            },
        ];

        let encoded = serde_json::to_string(&messages).unwrap();
        let decoded: Vec<A2uiMessage> = serde_json::from_str(&encoded).unwrap();
        assert_eq!(messages, decoded);
    }

    #[test]
    fn catalog_rejects_unknown_components_disallowed_props_children_and_xss_urls() {
        let catalog = ComponentCatalog::standard();
        let bad = A2uiMessage::UpdateComponents {
            surface_id: "s1".into(),
            components: vec![
                A2uiComponent::new("evil", "ScriptTag").with_prop("code", json!("alert(1)")),
                A2uiComponent::new("txt", "Text")
                    .with_prop("text", json!("ok"))
                    .with_prop("dangerouslySetInnerHTML", json!("<b>x</b>"))
                    .with_children(["child"]),
                A2uiComponent::new("lnk", "Link")
                    .with_prop("label", json!("Click"))
                    .with_prop("href", json!("javascript:alert(1)")),
                A2uiComponent::new("lnk2", "Link")
                    .with_prop("label", json!("Safe"))
                    .with_prop("href", json!("https://example.com/docs")),
            ],
        };

        let errs = catalog.validate(&bad).unwrap_err();
        assert!(errs.iter().any(|e| matches!(
            e,
            CatalogViolation::UnknownComponent { component, .. } if component == "ScriptTag"
        )));
        assert!(errs.iter().any(|e| matches!(
            e,
            CatalogViolation::DisallowedProp { prop, .. } if prop == "dangerouslySetInnerHTML"
        )));
        assert!(errs
            .iter()
            .any(|e| matches!(e, CatalogViolation::ChildrenNotAllowed { .. })));
        assert!(errs.iter().any(|e| matches!(
            e,
            CatalogViolation::UnsafeUrl { prop, .. } if prop == "href"
        )));
        // Safe https:// link must not trigger a violation.
        assert!(!errs.iter().any(|e| matches!(
            e,
            CatalogViolation::UnsafeUrl { component_id, .. } if component_id == "lnk2"
        )));
    }
}
