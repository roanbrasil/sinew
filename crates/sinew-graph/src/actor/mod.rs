//! BEAM/OTP-inspired Actor runtime and Supervision Trees for resilient
//! multi-agent execution.
//!
//! Each [`Actor`] owns isolated private state (no shared mutable memory) and
//! processes messages sequentially from a bounded mailbox ([`ActorRef`]),
//! providing natural backpressure. [`Supervisor`]s organize actors into OTP
//! supervision trees (`OneForOne`, `OneForAll`, `RestForOne`) with restart
//! intensity budgets and *let-it-crash* fault isolation: when a worker panics
//! or fails, the supervisor restarts it cleanly and updates its
//! [`SupervisedRef`] so callers keep communicating transparently.
//!
//! ```
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() {
//! use std::time::Duration;
//! use async_trait::async_trait;
//! use tokio::sync::oneshot;
//! use sinew_graph::actor::{Actor, ActorContext, RestartPolicy, SupervisionStrategy, Supervisor};
//!
//! enum Msg { Add(u64), Get(oneshot::Sender<u64>) }
//!
//! struct Counter { total: u64 }
//!
//! #[async_trait]
//! impl Actor for Counter {
//!     type Message = Msg;
//!     async fn handle(&mut self, msg: Msg, _ctx: &mut ActorContext<Msg>) -> Result<(), String> {
//!         match msg {
//!             Msg::Add(n) => self.total += n,
//!             Msg::Get(tx) => { let _ = tx.send(self.total); }
//!         }
//!         Ok(())
//!     }
//! }
//!
//! let (builder, counter) = Supervisor::builder("root")
//!     .strategy(SupervisionStrategy::OneForOne)
//!     .child("counter", 16, RestartPolicy::Permanent, || Counter { total: 0 });
//! let handle = builder.start().await;
//!
//! counter.send(Msg::Add(7)).await.unwrap();
//! let total = counter.ask(Msg::Get, Duration::from_secs(1)).await.unwrap();
//! assert_eq!(total, 7);
//! handle.shutdown().await;
//! # }
//! ```

mod supervisor;
#[cfg(feature = "identity")]
mod verified;
#[cfg(feature = "identity")]
pub use verified::{InboxError, VerifiedInbox, VerifiedText};

use std::time::Duration;

use async_trait::async_trait;
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

pub use supervisor::{
    RestartIntensity, RestartPolicy, SupervisedRef, SupervisionStrategy, Supervisor,
    SupervisorBuilder, SupervisorEvent, SupervisorHandle,
};

/// Errors returned when sending messages to or querying an actor.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ActorError {
    #[error("actor `{0}` mailbox is closed")]
    MailboxClosed(String),
    #[error("actor `{0}` mailbox is full (backpressure)")]
    MailboxFull(String),
    #[error("ask to actor `{0}` timed out")]
    Timeout(String),
    #[error("actor `{0}` dropped reply channel before answering")]
    ReplyDropped(String),
}

/// Why an actor task exited.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExitReason {
    /// Exited cleanly via [`ActorContext::stop`] or mailbox closure.
    Normal,
    /// Returned `Err(reason)` from `on_start` or `handle`.
    Error(String),
    /// Panicked while executing (caught by Tokio's task boundary).
    Panicked(String),
    /// Aborted by its supervisor during restart or shutdown.
    Stopped,
}

impl ExitReason {
    /// `true` when the actor exited due to an error or panic.
    pub fn is_abnormal(&self) -> bool {
        matches!(self, ExitReason::Error(_) | ExitReason::Panicked(_))
    }
}

/// Execution context handed to an [`Actor`] on start and for every message.
pub struct ActorContext<M> {
    id: String,
    self_ref: ActorRef<M>,
    stopping: bool,
}

impl<M> ActorContext<M> {
    /// This actor's logical identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// A handle to this actor's own mailbox.
    pub fn self_ref(&self) -> ActorRef<M> {
        self.self_ref.clone()
    }

    /// Requests a clean shutdown after the current message finishes.
    pub fn stop(&mut self) {
        self.stopping = true;
    }
}

/// An isolated unit of concurrent state and behavior with a bounded mailbox.
#[async_trait]
pub trait Actor: Send + 'static {
    type Message: Send + 'static;

    /// Called once after the actor is spawned (and on every restart).
    async fn on_start(&mut self, _ctx: &mut ActorContext<Self::Message>) -> Result<(), String> {
        Ok(())
    }

    /// Handles one message from the actor's mailbox. Returning `Err` triggers
    /// an abnormal exit (handled by the actor's [`Supervisor`]).
    async fn handle(
        &mut self,
        msg: Self::Message,
        ctx: &mut ActorContext<Self::Message>,
    ) -> Result<(), String>;

    /// Called before the actor terminates cleanly (or after `handle` returns `Err`).
    async fn on_stop(&mut self) {}
}

/// Typed, cloneable handle to an actor's bounded mailbox.
pub struct ActorRef<M> {
    id: String,
    tx: mpsc::Sender<M>,
}

impl<M> Clone for ActorRef<M> {
    fn clone(&self) -> Self {
        Self {
            id: self.id.clone(),
            tx: self.tx.clone(),
        }
    }
}

impl<M> std::fmt::Debug for ActorRef<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActorRef")
            .field("id", &self.id)
            .field("closed", &self.tx.is_closed())
            .finish()
    }
}

impl<M> ActorRef<M> {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    /// Enqueues `msg`, awaiting capacity if the bounded mailbox is full.
    pub async fn send(&self, msg: M) -> Result<(), ActorError> {
        self.tx
            .send(msg)
            .await
            .map_err(|_| ActorError::MailboxClosed(self.id.clone()))
    }

    /// Attempts to enqueue `msg` without waiting, returning
    /// [`ActorError::MailboxFull`] under backpressure.
    pub fn try_send(&self, msg: M) -> Result<(), ActorError> {
        self.tx.try_send(msg).map_err(|e| match e {
            mpsc::error::TrySendError::Full(_) => ActorError::MailboxFull(self.id.clone()),
            mpsc::error::TrySendError::Closed(_) => ActorError::MailboxClosed(self.id.clone()),
        })
    }

    /// Sends a request message carrying a `oneshot::Sender<R>` and awaits the
    /// reply up to `timeout`.
    pub async fn ask<R>(
        &self,
        make_msg: impl FnOnce(oneshot::Sender<R>) -> M,
        timeout: Duration,
    ) -> Result<R, ActorError> {
        let (tx, rx) = oneshot::channel();
        self.send(make_msg(tx)).await?;
        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(val)) => Ok(val),
            Ok(Err(_)) => Err(ActorError::ReplyDropped(self.id.clone())),
            Err(_) => Err(ActorError::Timeout(self.id.clone())),
        }
    }
}

/// Spawns a standalone actor with a bounded mailbox of `capacity`.
pub fn spawn_actor<A: Actor>(
    id: impl Into<String>,
    mut actor: A,
    capacity: usize,
) -> (ActorRef<A::Message>, JoinHandle<ExitReason>) {
    let id = id.into();
    let (tx, mut rx) = mpsc::channel(capacity.max(1));
    let actor_ref = ActorRef { id: id.clone(), tx };
    let mut ctx = ActorContext {
        id,
        self_ref: actor_ref.clone(),
        stopping: false,
    };
    let handle = tokio::spawn(async move {
        if let Err(e) = actor.on_start(&mut ctx).await {
            actor.on_stop().await;
            return ExitReason::Error(e);
        }
        if ctx.stopping {
            actor.on_stop().await;
            return ExitReason::Normal;
        }
        while let Some(msg) = rx.recv().await {
            if let Err(e) = actor.handle(msg, &mut ctx).await {
                actor.on_stop().await;
                return ExitReason::Error(e);
            }
            if ctx.stopping {
                break;
            }
        }
        actor.on_stop().await;
        ExitReason::Normal
    });
    (actor_ref, handle)
}
