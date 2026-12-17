#![doc = include_str!("../README.md")]
pub mod routing;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;

/// A task has a stable ID within its crew. Dependencies must already exist.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    pub agent: String,
    pub instruction: String,
    pub requires: Vec<String>,
    pub review: bool,
}

/// Only direct dependency outputs are shared with the assigned agent.
#[derive(Debug, PartialEq, Eq)]
pub struct Assignment {
    pub task: Task,
    pub inputs: BTreeMap<String, String>,
    pub reviewer: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Status {
    Blocked,
    AwaitingReview,
    Ready,
    Completed(String),
    Failed(String),
    Rejected,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum Error {
    #[error("empty identifier or instruction")]
    Empty,
    #[error("duplicate identifier or dependency")]
    Duplicate,
    #[error("unknown agent")]
    UnknownAgent,
    #[error("unknown task or dependency")]
    UnknownTask,
    #[error("operation not allowed in the current task state")]
    InvalidState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Entry {
    task: Task,
    reviewer: Option<String>,
    outcome: Option<Status>,
}

/// Single-owner coordination state. Only restore snapshots from trusted storage.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Crew {
    agents: BTreeSet<String>,
    entries: BTreeMap<String, Entry>,
}

impl Crew {
    pub fn register(&mut self, agent: &str) -> Result<(), Error> {
        if agent.trim().is_empty() {
            return Err(Error::Empty);
        }
        if !self.agents.insert(agent.into()) {
            return Err(Error::Duplicate);
        }
        Ok(())
    }

    /// Insert in dependency order. Forward references and cycles are rejected.
    pub fn submit(&mut self, task: Task) -> Result<(), Error> {
        if task.id.trim().is_empty() || task.instruction.trim().is_empty() {
            return Err(Error::Empty);
        }
        if !self.agents.contains(&task.agent) {
            return Err(Error::UnknownAgent);
        }
        if self.entries.contains_key(&task.id)
            || task.requires.iter().collect::<BTreeSet<_>>().len() != task.requires.len()
        {
            return Err(Error::Duplicate);
        }
        if task
            .requires
            .iter()
            .any(|id| !self.entries.contains_key(id))
        {
            return Err(Error::UnknownTask);
        }
        self.entries.insert(
            task.id.clone(),
            Entry {
                task,
                reviewer: None,
                outcome: None,
            },
        );
        Ok(())
    }

    pub fn status(&self, id: &str) -> Result<Status, Error> {
        let entry = self.entries.get(id).ok_or(Error::UnknownTask)?;
        if let Some(outcome) = &entry.outcome {
            return Ok(outcome.clone());
        }
        for dep in &entry.task.requires {
            if !matches!(
                self.entries.get(dep).and_then(|e| e.outcome.as_ref()),
                Some(Status::Completed(_))
            ) {
                return Ok(Status::Blocked);
            }
        }
        if entry.task.review && entry.reviewer.is_none() {
            return Ok(Status::AwaitingReview);
        }
        Ok(Status::Ready)
    }

    /// Inspect work before review, including the identity of any reviewer.
    pub fn tasks(&self) -> impl Iterator<Item = (&Task, Option<&str>)> {
        self.entries
            .values()
            .map(|e| (&e.task, e.reviewer.as_deref()))
    }

    /// The host authenticates the human reviewer. Rejection is terminal.
    pub fn review(&mut self, id: &str, reviewer: &str, approve: bool) -> Result<(), Error> {
        if reviewer.trim().is_empty() {
            return Err(Error::Empty);
        }
        if self.status(id)? != Status::AwaitingReview {
            return Err(Error::InvalidState);
        }
        let entry = self.entries.get_mut(id).ok_or(Error::UnknownTask)?;
        entry.reviewer = Some(reviewer.into());
        if !approve {
            entry.outcome = Some(Status::Rejected);
        }
        Ok(())
    }

    /// Reopen a failed task. A new attempt needs a fresh approval when gated.
    pub fn retry(&mut self, id: &str) -> Result<(), Error> {
        let entry = self.entries.get_mut(id).ok_or(Error::UnknownTask)?;
        if !matches!(entry.outcome, Some(Status::Failed(_))) {
            return Err(Error::InvalidState);
        }
        entry.outcome = None;
        entry.reviewer = None;
        Ok(())
    }

    /// Dispatch one ready task through a host-supplied executor. Executor errors
    /// become recorded failures. Invalid transitions never invoke the executor.
    pub async fn run<F, Fut>(&mut self, id: &str, execute: F) -> Result<Status, Error>
    where
        F: FnOnce(Assignment) -> Fut,
        Fut: Future<Output = Result<String, String>>,
    {
        if self.status(id)? != Status::Ready {
            return Err(Error::InvalidState);
        }
        let entry = self.entries.get(id).ok_or(Error::UnknownTask)?;
        let mut inputs = BTreeMap::new();
        for dep in &entry.task.requires {
            if let Status::Completed(output) = self.status(dep)? {
                inputs.insert(dep.clone(), output);
            }
        }
        let assignment = Assignment {
            task: entry.task.clone(),
            inputs,
            reviewer: entry.reviewer.clone(),
        };
        let outcome = match execute(assignment).await {
            Ok(value) => Status::Completed(value),
            Err(error) => Status::Failed(error),
        };
        self.entries.get_mut(id).ok_or(Error::UnknownTask)?.outcome = Some(outcome.clone());
        Ok(outcome)
    }
}
