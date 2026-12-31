//! Minimal BPMN 2.0 workflow model, validator, and Mermaid exporter.
//!
//! This module provides the structural building blocks for compiling BPMN 2.0
//! processes onto [`StateGraph`](crate::StateGraph) without adding extra XML
//! dependencies:
//!
//! - [`BpmnElement`] covers core events, tasks, and gateways.
//! - [`SequenceFlow`] connects elements with optional guard conditions.
//! - [`BpmnProcess`] validates reachability and exports a Mermaid flowchart
//!   compatible with [`GraphView`](crate::GraphView).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// A BPMN 2.0 core flow element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BpmnElement {
    /// Entry event of a process.
    StartEvent,
    /// Terminal event of a process.
    EndEvent,
    /// Deterministic Rust/HTTP task or bounded LLM call.
    ServiceTask,
    /// Human-in-the-loop approval task (maps to an interrupt).
    UserTask,
    /// Deterministic decision-table (DMN) evaluation task.
    BusinessRuleTask,
    /// Exclusive (XOR) gateway evaluated with zero LLM tokens.
    ExclusiveGateway,
    /// Parallel (AND) fork/join gateway.
    ParallelGateway,
    /// Durable timer/deadline intermediate event.
    TimerEvent,
}

/// Directed connection between two [`BpmnElement`] nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceFlow {
    /// Unique identifier for the flow.
    pub id: String,
    /// Source element ID.
    pub source: String,
    /// Target element ID.
    pub target: String,
    /// Optional guard label (used on outgoing flows from XOR gateways).
    pub condition: Option<String>,
}

/// Validation error returned by [`BpmnProcess::validate`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BpmnError {
    /// Process has no [`BpmnElement::StartEvent`].
    #[error("BPMN process `{0}` has no StartEvent")]
    MissingStart(String),
    /// Process has no [`BpmnElement::EndEvent`].
    #[error("BPMN process `{0}` has no EndEvent")]
    MissingEnd(String),
    /// A [`SequenceFlow`] references an unknown element ID.
    #[error("sequence flow `{flow}` references unknown element `{element}`")]
    UnknownElement {
        /// Flow identifier.
        flow: String,
        /// Missing element identifier.
        element: String,
    },
}

/// A BPMN 2.0 process definition built with a fluent Rust API.
#[derive(Debug, Clone)]
pub struct BpmnProcess {
    /// Process identifier.
    pub id: String,
    elements: BTreeMap<String, (BpmnElement, String)>,
    flows: Vec<SequenceFlow>,
}

impl BpmnProcess {
    /// Creates an empty BPMN process with the given `id`.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            elements: BTreeMap::new(),
            flows: Vec::new(),
        }
    }

    /// Adds a flow element with an ID, kind, and human-readable label.
    pub fn add_element(
        &mut self,
        id: impl Into<String>,
        kind: BpmnElement,
        label: impl Into<String>,
    ) -> &mut Self {
        self.elements.insert(id.into(), (kind, label.into()));
        self
    }

    /// Connects `source` to `target` with an optional guard condition.
    pub fn add_flow(
        &mut self,
        id: impl Into<String>,
        source: impl Into<String>,
        target: impl Into<String>,
        condition: Option<&str>,
    ) -> &mut Self {
        self.flows.push(SequenceFlow {
            id: id.into(),
            source: source.into(),
            target: target.into(),
            condition: condition.map(str::to_string),
        });
        self
    }

    /// Returns the ID of the first element matching `kind`, if any.
    pub fn find_first(&self, kind: &BpmnElement) -> Option<&str> {
        self.elements
            .iter()
            .find(|(_, (k, _))| k == kind)
            .map(|(id, _)| id.as_str())
    }

    /// Returns all outgoing sequence flows from `element_id`.
    pub fn outgoing(&self, element_id: &str) -> Vec<&SequenceFlow> {
        self.flows
            .iter()
            .filter(|f| f.source == element_id)
            .collect()
    }

    /// Returns all registered elements.
    pub fn elements(&self) -> &BTreeMap<String, (BpmnElement, String)> {
        &self.elements
    }

    /// Returns all sequence flows.
    pub fn flows(&self) -> &[SequenceFlow] {
        &self.flows
    }

    /// Returns the number of registered elements.
    pub fn element_count(&self) -> usize {
        self.elements.len()
    }

    /// Returns the number of registered sequence flows.
    pub fn flow_count(&self) -> usize {
        self.flows.len()
    }

    /// Validates structural invariants (at least one start/end and valid flow endpoints).
    pub fn validate(&self) -> Result<(), BpmnError> {
        let has_start = self
            .elements
            .values()
            .any(|(k, _)| *k == BpmnElement::StartEvent);
        if !has_start {
            return Err(BpmnError::MissingStart(self.id.clone()));
        }

        let has_end = self
            .elements
            .values()
            .any(|(k, _)| *k == BpmnElement::EndEvent);
        if !has_end {
            return Err(BpmnError::MissingEnd(self.id.clone()));
        }

        let ids: BTreeSet<&str> = self.elements.keys().map(String::as_str).collect();
        for flow in &self.flows {
            if !ids.contains(flow.source.as_str()) {
                return Err(BpmnError::UnknownElement {
                    flow: flow.id.clone(),
                    element: flow.source.clone(),
                });
            }
            if !ids.contains(flow.target.as_str()) {
                return Err(BpmnError::UnknownElement {
                    flow: flow.id.clone(),
                    element: flow.target.clone(),
                });
            }
        }

        Ok(())
    }

    /// Returns `true` if the process flow graph contains no directed cycles.
    ///
    /// Uses Kahn's topological-sort algorithm over registered elements and
    /// their interconnecting sequence flows.
    pub fn is_acyclic(&self) -> bool {
        let mut in_degree: BTreeMap<&str, usize> =
            self.elements.keys().map(|id| (id.as_str(), 0)).collect();
        let mut adj: BTreeMap<&str, Vec<&str>> = self
            .elements
            .keys()
            .map(|id| (id.as_str(), Vec::new()))
            .collect();

        for flow in &self.flows {
            let source = flow.source.as_str();
            let target = flow.target.as_str();
            if let (Some(neighbors), Some(deg)) = (adj.get_mut(source), in_degree.get_mut(target)) {
                neighbors.push(target);
                *deg += 1;
            }
        }

        let mut queue: VecDeque<&str> = in_degree
            .iter()
            .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
            .collect();
        let mut visited = 0usize;

        while let Some(node) = queue.pop_front() {
            visited += 1;
            if let Some(neighbors) = adj.get(node) {
                for &next in neighbors {
                    if let Some(deg) = in_degree.get_mut(next) {
                        *deg -= 1;
                        if *deg == 0 {
                            queue.push_back(next);
                        }
                    }
                }
            }
        }

        visited == self.elements.len()
    }

    /// Renders the process as a Mermaid `flowchart LR` diagram.
    pub fn to_mermaid(&self) -> String {
        let mut out = String::from("flowchart LR\n");
        for (id, (kind, label)) in &self.elements {
            let line = match kind {
                BpmnElement::StartEvent | BpmnElement::EndEvent | BpmnElement::TimerEvent => {
                    format!("    {id}((\"{label}\"))\n")
                }
                BpmnElement::ExclusiveGateway | BpmnElement::ParallelGateway => {
                    format!("    {id}{{\"{label}\"}}\n")
                }
                BpmnElement::ServiceTask
                | BpmnElement::UserTask
                | BpmnElement::BusinessRuleTask => {
                    format!("    {id}[\"{label}\"]\n")
                }
            };
            out.push_str(&line);
        }
        for flow in &self.flows {
            if let Some(cond) = &flow.condition {
                out.push_str(&format!(
                    "    {} -->|\"{}\"| {}\n",
                    flow.source, cond, flow.target
                ));
            } else {
                out.push_str(&format!("    {} --> {}\n", flow.source, flow.target));
            }
        }
        out
    }

    /// Renders the process as a Graphviz DOT `digraph` diagram.
    pub fn to_dot(&self) -> String {
        let mut out = format!("digraph {} {{\n    rankdir=LR;\n", self.id);
        for (id, (kind, label)) in &self.elements {
            let shape = match kind {
                BpmnElement::StartEvent | BpmnElement::EndEvent | BpmnElement::TimerEvent => {
                    "circle"
                }
                BpmnElement::ExclusiveGateway | BpmnElement::ParallelGateway => "diamond",
                BpmnElement::ServiceTask
                | BpmnElement::UserTask
                | BpmnElement::BusinessRuleTask => "box",
            };
            out.push_str(&format!("    {id} [label=\"{label}\", shape={shape}];\n"));
        }
        for flow in &self.flows {
            if let Some(cond) = &flow.condition {
                out.push_str(&format!(
                    "    {} -> {} [label=\"{}\"];\n",
                    flow.source, flow.target, cond
                ));
            } else {
                out.push_str(&format!("    {} -> {};\n", flow.source, flow.target));
            }
        }
        out.push_str("}\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_exports_mermaid() {
        let mut p = BpmnProcess::new("approval");
        p.add_element("start", BpmnElement::StartEvent, "Start")
            .add_element("gw", BpmnElement::ExclusiveGateway, "Approved?")
            .add_element("task", BpmnElement::ServiceTask, "Execute")
            .add_element("end", BpmnElement::EndEvent, "End")
            .add_flow("f1", "start", "gw", None)
            .add_flow("f2", "gw", "task", Some("yes"))
            .add_flow("f3", "task", "end", None)
            .add_flow("f4", "gw", "end", Some("no"));

        assert!(p.validate().is_ok());
        let mermaid = p.to_mermaid();
        assert!(mermaid.contains("flowchart LR"));
        assert!(mermaid.contains("gw -->|\"yes\"| task"));
    }

    #[test]
    fn rejects_unknown_flow_endpoint() {
        let mut p = BpmnProcess::new("broken");
        p.add_element("start", BpmnElement::StartEvent, "Start")
            .add_element("end", BpmnElement::EndEvent, "End")
            .add_flow("bad", "start", "missing", None);

        assert!(matches!(
            p.validate(),
            Err(BpmnError::UnknownElement { .. })
        ));
    }

    #[test]
    fn is_acyclic_returns_true_for_dag() {
        let mut p = BpmnProcess::new("dag");
        p.add_element("start", BpmnElement::StartEvent, "Start")
            .add_element("gw", BpmnElement::ExclusiveGateway, "Approved?")
            .add_element("task", BpmnElement::ServiceTask, "Execute")
            .add_element("end", BpmnElement::EndEvent, "End")
            .add_flow("f1", "start", "gw", None)
            .add_flow("f2", "gw", "task", Some("yes"))
            .add_flow("f3", "task", "end", None)
            .add_flow("f4", "gw", "end", Some("no"));

        assert!(p.is_acyclic());
    }

    #[test]
    fn is_acyclic_detects_cycle_and_self_loop() {
        let mut cyclic = BpmnProcess::new("cyclic");
        cyclic
            .add_element("start", BpmnElement::StartEvent, "Start")
            .add_element("a", BpmnElement::ServiceTask, "Task A")
            .add_element("b", BpmnElement::UserTask, "Review")
            .add_element("end", BpmnElement::EndEvent, "End")
            .add_flow("f1", "start", "a", None)
            .add_flow("f2", "a", "b", None)
            .add_flow("f3", "b", "a", Some("revise"))
            .add_flow("f4", "b", "end", Some("approve"));
        assert!(!cyclic.is_acyclic());

        let mut self_loop = BpmnProcess::new("self_loop");
        self_loop
            .add_element("start", BpmnElement::StartEvent, "Start")
            .add_element("a", BpmnElement::ServiceTask, "Retry")
            .add_element("end", BpmnElement::EndEvent, "End")
            .add_flow("f1", "start", "a", None)
            .add_flow("f2", "a", "a", Some("retry"))
            .add_flow("f3", "a", "end", None);
        assert!(!self_loop.is_acyclic());
    }

    #[test]
    fn counts_elements_and_flows() {
        let mut p = BpmnProcess::new("summary");
        assert_eq!(p.element_count(), 0);
        assert_eq!(p.flow_count(), 0);

        p.add_element("start", BpmnElement::StartEvent, "Start")
            .add_element("task", BpmnElement::ServiceTask, "Work")
            .add_element("end", BpmnElement::EndEvent, "End")
            .add_flow("f1", "start", "task", None)
            .add_flow("f2", "task", "end", None);

        assert_eq!(p.element_count(), 3);
        assert_eq!(p.flow_count(), 2);
    }
}
