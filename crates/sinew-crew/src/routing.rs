//! Semantic routing over host-provided embeddings. No network calls.
use crate::{Crew, Error, Task};
use std::collections::BTreeMap;

/// The host supplies only candidates authorized for this specific task.
pub type Profiles = BTreeMap<String, Vec<f32>>;

#[derive(Debug, Clone, PartialEq)]
pub struct Match {
    pub agent: String,
    pub similarity: f64,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum RouteError {
    #[error("invalid or incompatible embedding")]
    InvalidVector,
    #[error("threshold must be finite and between zero and one")]
    InvalidThreshold,
    #[error("no unique match met the similarity threshold")]
    Abstained,
    #[error(transparent)]
    Crew(#[from] Error),
}

fn norm(vector: &[f32]) -> Result<f64, RouteError> {
    let length = vector
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    if length.is_finite() && length > 0.0 {
        Ok(length)
    } else {
        Err(RouteError::InvalidVector)
    }
}

impl Crew {
    /// Rank eligible agents by cosine similarity, breaking ties by name for display.
    pub fn recommend(&self, query: &[f32], profiles: &Profiles) -> Result<Vec<Match>, RouteError> {
        let scale = norm(query)?;
        let mut ranked = Vec::new();
        for (agent, vector) in profiles {
            if !self.agents.contains(agent) {
                return Err(Error::UnknownAgent.into());
            }
            if vector.len() != query.len() {
                return Err(RouteError::InvalidVector);
            }
            let dot: f64 = vector
                .iter()
                .zip(query)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            let similarity = (dot / (scale * norm(vector)?)).clamp(-1., 1.);
            ranked.push(Match {
                agent: agent.clone(),
                similarity,
            });
        }
        ranked.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
        Ok(ranked)
    }

    /// Assign a new task for human review. Does not run any executor.
    pub fn delegate(
        &mut self,
        id: &str,
        instruction: &str,
        requires: Vec<String>,
        query: &[f32],
        profiles: &Profiles,
        minimum: f64,
    ) -> Result<Match, RouteError> {
        if !(0.0..=1.0).contains(&minimum) {
            return Err(RouteError::InvalidThreshold);
        }
        let ranked = self.recommend(query, profiles)?;
        let best = ranked.first().ok_or(RouteError::Abstained)?;
        if best.similarity < minimum
            || ranked
                .get(1)
                .is_some_and(|next| best.similarity - next.similarity <= 1e-9)
        {
            return Err(RouteError::Abstained);
        }
        self.submit(Task {
            id: id.into(),
            agent: best.agent.clone(),
            instruction: instruction.into(),
            requires,
            review: true,
        })?;
        Ok(best.clone())
    }
}

/// Compare ranking quality on labeled cases without submitting tasks.
#[cfg(feature = "frontier")]
pub mod frontier {
    use super::*;

    pub struct Case {
        pub query: Vec<f32>,
        pub expected: String,
    }

    #[derive(Default, Debug, PartialEq, Eq)]
    pub struct Comparison {
        pub cases: usize,
        pub baseline_hits: usize,
        pub candidate_hits: usize,
        pub regressions: usize,
    }

    /// Both sets must use the same embedding space and eligible agent IDs.
    pub fn compare(
        crew: &Crew,
        baseline: &Profiles,
        candidate: &Profiles,
        cases: &[Case],
    ) -> Result<Comparison, RouteError> {
        if !baseline.keys().eq(candidate.keys()) {
            return Err(Error::UnknownAgent.into());
        }
        let mut report = Comparison::default();
        for case in cases {
            if !baseline.contains_key(&case.expected) {
                return Err(Error::UnknownAgent.into());
            }
            let hit = |profiles| -> Result<bool, RouteError> {
                let ranked = crew.recommend(&case.query, profiles)?;
                Ok(ranked.first().is_some_and(|m| m.agent == case.expected))
            };
            let old = hit(baseline)?;
            let new = hit(candidate)?;
            report.cases += 1;
            report.baseline_hits += usize::from(old);
            report.candidate_hits += usize::from(new);
            report.regressions += usize::from(old && !new);
        }
        Ok(report)
    }
}

/// Host-provided revisions. Include the tenant and embedding model in the scope.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RouteRevision {
    pub scope: String,
    pub task: String,
    pub capabilities: String,
}

struct Ranking {
    revision: RouteRevision,
    query: Vec<f32>,
    profiles: Profiles,
    matches: Vec<Match>,
}

/// A bounded, single-entry ranking cache. Never stores authorization decisions.
#[derive(Default)]
pub struct RouteCache {
    last: Option<Ranking>,
}

impl RouteCache {
    /// Returns eligible candidates and whether scoring was reused. The host
    /// must check authorization and available capacity in `eligible` each time.
    /// This is advice only. Recheck permissions at execution time.
    pub fn recommend(
        &mut self,
        crew: &Crew,
        revision: &RouteRevision,
        query: &[f32],
        profiles: &Profiles,
        mut eligible: impl FnMut(&str) -> bool,
    ) -> Result<(Vec<Match>, bool), RouteError> {
        let filter = |ranking: &Ranking, eligible: &mut dyn FnMut(&str) -> bool| {
            ranking
                .matches
                .iter()
                .filter(|m| eligible(&m.agent))
                .cloned()
                .collect()
        };
        if let Some(last) = &self.last {
            if last.revision == *revision
                && last.query == query
                && last.profiles == *profiles
                && profiles.keys().all(|agent| crew.agents.contains(agent))
            {
                return Ok((filter(last, &mut eligible), true));
            }
        }
        let ranking = Ranking {
            matches: crew.recommend(query, profiles)?,
            revision: revision.clone(),
            query: query.to_vec(),
            profiles: profiles.clone(),
        };
        let result = filter(&ranking, &mut eligible);
        self.last = Some(ranking);
        Ok((result, false))
    }
}
