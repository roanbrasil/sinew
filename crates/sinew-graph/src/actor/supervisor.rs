//! OTP-style Supervision Trees (`OneForOne`, `OneForAll`, `RestForOne`).

use std::collections::VecDeque;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use super::{spawn_actor, Actor, ActorError, ActorRef, ExitReason};

/// How a [`Supervisor`] reacts when one child actor exits abnormally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SupervisionStrategy {
    /// Restart only the failed child.
    #[default]
    OneForOne,
    /// Restart every child in the supervision tree (in registration order).
    OneForAll,
    /// Restart the failed child and every child registered after it.
    RestForOne,
}

/// When a child should be restarted upon exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RestartPolicy {
    /// Always restart (even on normal exit).
    #[default]
    Permanent,
    /// Restart only on abnormal exit (`Error` or `Panicked`).
    Transient,
    /// Never restart.
    Temporary,
}

impl RestartPolicy {
    fn should_restart(self, reason: &ExitReason) -> bool {
        match self {
            RestartPolicy::Permanent => !matches!(reason, ExitReason::Stopped),
            RestartPolicy::Transient => reason.is_abnormal(),
            RestartPolicy::Temporary => false,
        }
    }
}

/// Sliding-window restart budget: if more than `max_restarts` occur within
/// `window`, the supervisor stops all children and escalates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestartIntensity {
    pub max_restarts: usize,
    pub window: Duration,
}

impl Default for RestartIntensity {
    fn default() -> Self {
        Self {
            max_restarts: 5,
            window: Duration::from_secs(60),
        }
    }
}

/// Lifecycle events emitted by a [`Supervisor`] for tracing and metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SupervisorEvent {
    Started {
        child: String,
        generation: usize,
    },
    Crashed {
        child: String,
        reason: ExitReason,
    },
    Restarted {
        child: String,
        generation: usize,
    },
    Stopped {
        child: String,
        reason: ExitReason,
    },
    Escalated {
        child: String,
        restarts_in_window: usize,
        window: Duration,
    },
}

/// A stable, cloneable handle to a supervised child actor.
///
/// Whenever the [`Supervisor`] restarts the child, the inner [`ActorRef`] is
/// atomically swapped to the new generation's mailbox, so callers keep sending
/// messages transparently (analogous to a registered process name in Erlang/OTP).
pub struct SupervisedRef<M> {
    id: String,
    inner: Arc<RwLock<Option<ActorRef<M>>>>,
}

impl<M> Clone for SupervisedRef<M> {
    fn clone(&self) -> Self {
        Self {
            id: self.id.clone(),
            inner: self.inner.clone(),
        }
    }
}

impl<M> SupervisedRef<M> {
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Snapshot of the current generation's [`ActorRef`], if running.
    pub fn current(&self) -> Option<ActorRef<M>> {
        self.inner.read().unwrap().clone()
    }

    pub async fn send(&self, msg: M) -> Result<(), ActorError> {
        let r = self
            .current()
            .ok_or_else(|| ActorError::MailboxClosed(self.id.clone()))?;
        r.send(msg).await
    }

    pub fn try_send(&self, msg: M) -> Result<(), ActorError> {
        let r = self
            .current()
            .ok_or_else(|| ActorError::MailboxClosed(self.id.clone()))?;
        r.try_send(msg)
    }

    pub async fn ask<R>(
        &self,
        make_msg: impl FnOnce(oneshot::Sender<R>) -> M,
        timeout: Duration,
    ) -> Result<R, ActorError> {
        let r = self
            .current()
            .ok_or_else(|| ActorError::MailboxClosed(self.id.clone()))?;
        r.ask(make_msg, timeout).await
    }
}

type ChildSpawner = Arc<dyn Fn() -> JoinHandle<ExitReason> + Send + Sync>;
type EventObserver = Arc<dyn Fn(SupervisorEvent) + Send + Sync>;

struct ChildSlot {
    id: String,
    policy: RestartPolicy,
    spawner: ChildSpawner,
    clear_ref: Arc<dyn Fn() + Send + Sync>,
    generation: usize,
    child_abort: Option<tokio::task::AbortHandle>,
    monitor: Option<JoinHandle<()>>,
}

impl ChildSlot {
    fn abort(&mut self) -> bool {
        let mut was_running = false;
        if let Some(h) = self.child_abort.take() {
            h.abort();
            was_running = true;
        }
        if let Some(m) = self.monitor.take() {
            m.abort();
            was_running = true;
        }
        was_running
    }
}

/// Entry point for building an OTP supervision tree.
pub struct Supervisor;

impl Supervisor {
    pub fn builder(name: impl Into<String>) -> SupervisorBuilder {
        SupervisorBuilder {
            name: name.into(),
            strategy: SupervisionStrategy::OneForOne,
            intensity: RestartIntensity::default(),
            children: Vec::new(),
            observer: None,
        }
    }
}

/// Builder for a [`Supervisor`] tree.
pub struct SupervisorBuilder {
    name: String,
    strategy: SupervisionStrategy,
    intensity: RestartIntensity,
    children: Vec<ChildSlot>,
    observer: Option<EventObserver>,
}

impl SupervisorBuilder {
    pub fn strategy(mut self, strategy: SupervisionStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    pub fn intensity(mut self, max_restarts: usize, window: Duration) -> Self {
        self.intensity = RestartIntensity {
            max_restarts,
            window,
        };
        self
    }

    pub fn on_event(mut self, f: impl Fn(SupervisorEvent) + Send + Sync + 'static) -> Self {
        self.observer = Some(Arc::new(f));
        self
    }

    /// Registers a supervised child actor and returns a [`SupervisedRef`] that
    /// stays valid across restarts.
    pub fn child<A, F>(
        mut self,
        id: impl Into<String>,
        mailbox_capacity: usize,
        policy: RestartPolicy,
        factory: F,
    ) -> (Self, SupervisedRef<A::Message>)
    where
        A: Actor,
        F: Fn() -> A + Send + Sync + 'static,
    {
        let id = id.into();
        let slot_ref: Arc<RwLock<Option<ActorRef<A::Message>>>> = Arc::new(RwLock::new(None));
        let supervised = SupervisedRef {
            id: id.clone(),
            inner: slot_ref.clone(),
        };
        let spawner_id = id.clone();
        let spawner_ref = slot_ref.clone();
        let spawner: ChildSpawner = Arc::new(move || {
            let actor = factory();
            let (actor_ref, handle) = spawn_actor(spawner_id.clone(), actor, mailbox_capacity);
            *spawner_ref.write().unwrap() = Some(actor_ref);
            handle
        });
        let clear_ref: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            *slot_ref.write().unwrap() = None;
        });
        self.children.push(ChildSlot {
            id,
            policy,
            spawner,
            clear_ref,
            generation: 0,
            child_abort: None,
            monitor: None,
        });
        (self, supervised)
    }

    /// Spawns all registered children in order and starts the supervisor loop.
    pub async fn start(self) -> SupervisorHandle {
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let (exit_tx, mut exit_rx) = mpsc::unbounded_channel::<(usize, usize, ExitReason)>();
        let observer = self.observer.clone();
        let emit = {
            let observer = observer.clone();
            move |ev: SupervisorEvent| {
                if let Some(obs) = &observer {
                    obs(ev);
                }
            }
        };

        let mut children = self.children;
        for (idx, child) in children.iter_mut().enumerate() {
            spawn_child(child, idx, &exit_tx);
            emit(SupervisorEvent::Started {
                child: child.id.clone(),
                generation: child.generation,
            });
        }

        let strategy = self.strategy;
        let intensity = self.intensity;
        let name = self.name;

        let loop_handle = tokio::spawn(async move {
            let mut restart_times: VecDeque<Instant> = VecDeque::new();
            let mut escalated = false;

            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => {
                        stop_all(&mut children, &emit);
                        break;
                    }
                    Some((idx, generation, reason)) = exit_rx.recv() => {
                        // Ignore stale exit signals from an older generation we already stopped.
                        if children[idx].generation != generation {
                            continue;
                        }
                        children[idx].child_abort = None;
                        children[idx].monitor = None;
                        (children[idx].clear_ref)();

                        if reason.is_abnormal() {
                            emit(SupervisorEvent::Crashed {
                                child: children[idx].id.clone(),
                                reason: reason.clone(),
                            });
                        } else {
                            emit(SupervisorEvent::Stopped {
                                child: children[idx].id.clone(),
                                reason: reason.clone(),
                            });
                        }

                        if !children[idx].policy.should_restart(&reason) {
                            continue;
                        }

                        // Check restart intensity sliding window.
                        let now = Instant::now();
                        while restart_times
                            .front()
                            .is_some_and(|t| now.duration_since(*t) > intensity.window)
                        {
                            restart_times.pop_front();
                        }
                        restart_times.push_back(now);
                        if restart_times.len() > intensity.max_restarts {
                            emit(SupervisorEvent::Escalated {
                                child: children[idx].id.clone(),
                                restarts_in_window: restart_times.len(),
                                window: intensity.window,
                            });
                            stop_all(&mut children, &emit);
                            escalated = true;
                            break;
                        }

                        // Apply OTP restart strategy.
                        let range = match strategy {
                            SupervisionStrategy::OneForOne => idx..=idx,
                            SupervisionStrategy::OneForAll => 0..=(children.len() - 1),
                            SupervisionStrategy::RestForOne => idx..=(children.len() - 1),
                        };

                        // Stop affected running siblings in reverse order (OTP convention).
                        for i in range.clone().rev() {
                            if children[i].abort() {
                                (children[i].clear_ref)();
                                emit(SupervisorEvent::Stopped {
                                    child: children[i].id.clone(),
                                    reason: ExitReason::Stopped,
                                });
                            }
                        }

                        // Restart affected children in forward order.
                        for i in range {
                            spawn_child(&mut children[i], i, &exit_tx);
                            emit(SupervisorEvent::Restarted {
                                child: children[i].id.clone(),
                                generation: children[i].generation,
                            });
                        }
                    }
                }
            }
            escalated
        });

        SupervisorHandle {
            name,
            shutdown_tx: Some(shutdown_tx),
            loop_handle,
        }
    }
}

fn spawn_child(
    slot: &mut ChildSlot,
    idx: usize,
    exit_tx: &mpsc::UnboundedSender<(usize, usize, ExitReason)>,
) {
    slot.generation += 1;
    let generation = slot.generation;
    let child_handle = (slot.spawner)();
    slot.child_abort = Some(child_handle.abort_handle());
    let tx = exit_tx.clone();
    let monitor = tokio::spawn(async move {
        let reason = match child_handle.await {
            Ok(r) => r,
            Err(e) if e.is_panic() => ExitReason::Panicked(panic_message(e)),
            Err(_) => ExitReason::Stopped,
        };
        let _ = tx.send((idx, generation, reason));
    });
    slot.monitor = Some(monitor);
}

fn stop_all(children: &mut [ChildSlot], emit: &impl Fn(SupervisorEvent)) {
    for slot in children.iter_mut().rev() {
        if slot.abort() {
            (slot.clear_ref)();
            emit(SupervisorEvent::Stopped {
                child: slot.id.clone(),
                reason: ExitReason::Stopped,
            });
        }
    }
}

fn panic_message(err: tokio::task::JoinError) -> String {
    let payload = err.into_panic();
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "actor panicked".to_string()
    }
}

/// Handle to a running [`Supervisor`] tree.
pub struct SupervisorHandle {
    name: String,
    shutdown_tx: Option<oneshot::Sender<()>>,
    loop_handle: JoinHandle<bool>,
}

impl SupervisorHandle {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Gracefully shuts down the supervisor and aborts all child actors.
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.loop_handle.await;
    }

    /// Waits for the supervisor loop to terminate (e.g. after escalation).
    /// Returns `true` if termination was caused by restart-intensity escalation.
    pub async fn wait(self) -> bool {
        self.loop_handle.await.unwrap_or(false)
    }
}
