//! Persistent [`Checkpointer`] implementations for `sinew-graph`.
//!
//! - [`SqliteCheckpointer`] (feature `sqlite`, on by default): a single file,
//!   or an in-memory database for tests.
//! - [`PostgresCheckpointer`] (feature `postgres`): shared storage for several
//!   processes or hosts.
//!
//! Both store every [`Checkpoint`] as an opaque JSON blob, next to indexed
//! columns for the thread id, the step, the creation time, the checkpoint id
//! and the subgraph namespace. Other fields added to `Checkpoint` are
//! persisted without a schema change. Tables created by older versions are
//! migrated in place by `ensure_schema` (two added columns); their rows get
//! synthetic ids (`legacy-<row id>`) that `get` understands.
//!
//! [`SqliteStore`] (feature `sqlite`) is a durable long-term
//! [`Store`](sinew_graph::Store) for memories shared across threads.
//!
//! Besides the [`Checkpointer`] trait, both implement [`CheckpointStore`] for
//! housekeeping: listing and deleting threads, and pruning old checkpoints.
//!
//! ```no_run
//! # #[cfg(feature = "sqlite")]
//! # async fn demo() -> Result<(), sinew_checkpoint::CheckpointError> {
//! use sinew_checkpoint::{CheckpointStore, SqliteCheckpointer};
//!
//! // Keep at most 50 checkpoints per thread.
//! let store = SqliteCheckpointer::connect("sqlite://agent.db")
//!     .await?
//!     .with_retention(50);
//! println!("threads: {:?}", store.list_threads().await?);
//! // graph.with_checkpointer(store) ...
//! # Ok(()) }
//! ```
//!
//! [`Checkpoint`]: sinew_graph::Checkpoint
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/roanbrasil/sinew/main/docs/assets/logo-128.png",
    html_favicon_url = "https://raw.githubusercontent.com/roanbrasil/sinew/main/docs/assets/logo-128.png"
)]

use async_trait::async_trait;
pub use sinew_graph::{Checkpoint, Checkpointer};
/// Re-exported so callers can build pools for `from_pool` without a version mismatch.
pub use sqlx;

#[cfg(feature = "postgres")]
mod postgres;
#[cfg(feature = "sqlite")]
mod sqlite;
#[cfg(feature = "sqlite")]
mod store;

#[cfg(feature = "postgres")]
pub use postgres::PostgresCheckpointer;
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteCheckpointer;
#[cfg(feature = "sqlite")]
pub use store::SqliteStore;

/// Name of the table both backends create.
pub const TABLE: &str = "sinew_checkpoints";

/// Errors returned by the persistent checkpointers.
#[derive(Debug, thiserror::Error)]
pub enum CheckpointError {
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
    #[error("checkpoint (de)serialization failed: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("step {0} does not fit in a signed 64-bit column")]
    StepOverflow(usize),
    #[error("stored step {0} is negative")]
    NegativeStep(i64),
}

/// Housekeeping operations shared by the persistent checkpointers.
#[async_trait]
pub trait CheckpointStore: Checkpointer {
    /// All thread ids, most recently written first.
    async fn list_threads(&self) -> Result<Vec<String>, CheckpointError>;

    /// Deletes every checkpoint of a thread. Returns the number of rows removed.
    async fn delete_thread(&self, thread_id: &str) -> Result<u64, CheckpointError>;

    /// Keeps only the `keep` most recently written checkpoints of a thread and
    /// the newest one of each namespace (`keep = 0` empties the thread).
    /// Returns the number of rows removed.
    async fn prune(&self, thread_id: &str, keep: usize) -> Result<u64, CheckpointError>;

    /// Applies [`prune`](CheckpointStore::prune) to every thread at once.
    async fn prune_all(&self, keep: usize) -> Result<u64, CheckpointError>;
}

/// Internal helpers shared by the backends.
#[cfg(any(feature = "sqlite", feature = "postgres"))]
mod util {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{Checkpoint, CheckpointError};

    pub(crate) fn step_to_db(step: usize) -> Result<i64, CheckpointError> {
        i64::try_from(step).map_err(|_| CheckpointError::StepOverflow(step))
    }

    pub(crate) fn keep_to_db(keep: usize) -> i64 {
        i64::try_from(keep).unwrap_or(i64::MAX)
    }

    #[cfg_attr(not(feature = "sqlite"), allow(dead_code))]
    pub(crate) fn now_millis() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
            .unwrap_or(0)
    }

    pub(crate) fn encode(checkpoint: &Checkpoint) -> Result<String, CheckpointError> {
        Ok(serde_json::to_string(checkpoint)?)
    }

    /// Decodes a stored blob. Rows written before checkpoints had ids get
    /// a stable synthetic id, `legacy-<row id>`, accepted by `get`.
    pub(crate) fn decode_row(row_id: i64, blob: &str) -> Result<Checkpoint, CheckpointError> {
        let mut cp: Checkpoint = serde_json::from_str(blob)?;
        if cp.checkpoint_id.is_empty() {
            cp.checkpoint_id = format!("{LEGACY_PREFIX}{row_id}");
        }
        Ok(cp)
    }

    pub(crate) const LEGACY_PREFIX: &str = "legacy-";

    pub(crate) fn legacy_row_id(checkpoint_id: &str) -> Option<i64> {
        checkpoint_id.strip_prefix(LEGACY_PREFIX)?.parse().ok()
    }

    /// The `checkpoint_id` column value (NULL for checkpoints without id).
    pub(crate) fn id_to_db(checkpoint: &Checkpoint) -> Option<&str> {
        (!checkpoint.checkpoint_id.is_empty()).then_some(checkpoint.checkpoint_id.as_str())
    }
}
