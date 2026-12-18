//! Integration tests for BEAM/OTP-inspired Actor runtime and Supervision Trees.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;
use sinew_graph::{
    actor::{
        spawn_actor, Actor, ActorContext, ActorError, ExitReason, RestartPolicy,
        SupervisionStrategy, Supervisor, SupervisorEvent,
    },
    Checkpoint, Checkpointer, MemoryCheckpointer,
};
use tokio::sync::oneshot;

enum WorkerMsg {
    Ping(oneshot::Sender<usize>),
    Fail,
    Panic,
    StopCleanly,
}

struct Worker {
    instance_id: usize,
}

#[async_trait]
impl Actor for Worker {
    type Message = WorkerMsg;

    async fn handle(
        &mut self,
        msg: WorkerMsg,
        ctx: &mut ActorContext<WorkerMsg>,
    ) -> Result<(), String> {
        match msg {
            WorkerMsg::Ping(tx) => {
                let _ = tx.send(self.instance_id);
                Ok(())
            }
            WorkerMsg::Fail => Err("boom".into()),
            WorkerMsg::Panic => panic!("kaboom"),
            WorkerMsg::StopCleanly => {
                ctx.stop();
                Ok(())
            }
        }
    }
}

async fn wait_for_restart<F>(f: F)
where
    F: Fn() -> bool,
{
    for _ in 0..100 {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("timed out waiting for supervisor condition");
}

#[tokio::test]
async fn bounded_mailbox_backpressure_and_ask_timeout() {
    struct SlowActor;
    #[async_trait]
    impl Actor for SlowActor {
        type Message = (Duration, oneshot::Sender<&'static str>);
        async fn handle(
            &mut self,
            (delay, tx): Self::Message,
            _ctx: &mut ActorContext<Self::Message>,
        ) -> Result<(), String> {
            tokio::time::sleep(delay).await;
            let _ = tx.send("done");
            Ok(())
        }
    }

    let (r, handle) = spawn_actor("slow", SlowActor, 1);
    let (tx1, _rx1) = oneshot::channel();
    let (tx2, _rx2) = oneshot::channel();
    let (tx3, _rx3) = oneshot::channel();
    r.send((Duration::from_millis(200), tx1)).await.unwrap();
    // Yield so the actor pops msg 1 and starts sleeping.
    tokio::time::sleep(Duration::from_millis(15)).await;
    // Fill the capacity-1 mailbox.
    r.try_send((Duration::from_millis(10), tx2)).unwrap();
    // Third send hits backpressure immediately.
    assert_eq!(
        r.try_send((Duration::from_millis(10), tx3)),
        Err(ActorError::MailboxFull("slow".into()))
    );

    // Ask times out cleanly if actor takes too long.
    let err = r
        .ask(
            |tx| (Duration::from_millis(200), tx),
            Duration::from_millis(20),
        )
        .await
        .unwrap_err();
    assert_eq!(err, ActorError::Timeout("slow".into()));

    drop(r);
    handle.abort();
}

#[tokio::test]
async fn one_for_one_restarts_failed_or_panicking_child_without_touching_siblings() {
    let a_gen = Arc::new(AtomicUsize::new(0));
    let b_gen = Arc::new(AtomicUsize::new(0));
    let events = Arc::new(Mutex::new(Vec::new()));

    let (builder, ref_a) = Supervisor::builder("sup-1")
        .strategy(SupervisionStrategy::OneForOne)
        .on_event({
            let events = events.clone();
            move |e| events.lock().unwrap().push(e)
        })
        .child("a", 8, RestartPolicy::Permanent, {
            let a_gen = a_gen.clone();
            move || Worker {
                instance_id: a_gen.fetch_add(1, Ordering::SeqCst) + 1,
            }
        });
    let (builder, ref_b) = builder.child("b", 8, RestartPolicy::Permanent, {
        let b_gen = b_gen.clone();
        move || Worker {
            instance_id: b_gen.fetch_add(1, Ordering::SeqCst) + 1,
        }
    });
    let handle = builder.start().await;

    assert_eq!(
        ref_a
            .ask(WorkerMsg::Ping, Duration::from_secs(1))
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        ref_b
            .ask(WorkerMsg::Ping, Duration::from_secs(1))
            .await
            .unwrap(),
        1
    );

    // Crash A via Err, then via panic! ("let it crash").
    ref_a.send(WorkerMsg::Fail).await.unwrap();
    wait_for_restart(|| a_gen.load(Ordering::SeqCst) == 2).await;
    assert_eq!(
        ref_a
            .ask(WorkerMsg::Ping, Duration::from_secs(1))
            .await
            .unwrap(),
        2
    );

    ref_a.send(WorkerMsg::Panic).await.unwrap();
    wait_for_restart(|| a_gen.load(Ordering::SeqCst) == 3).await;
    assert_eq!(
        ref_a
            .ask(WorkerMsg::Ping, Duration::from_secs(1))
            .await
            .unwrap(),
        3
    );

    // Sibling B was never restarted.
    assert_eq!(b_gen.load(Ordering::SeqCst), 1);
    assert_eq!(
        ref_b
            .ask(WorkerMsg::Ping, Duration::from_secs(1))
            .await
            .unwrap(),
        1
    );

    let evs = events.lock().unwrap().clone();
    assert!(evs.iter().any(|e| matches!(
        e,
        SupervisorEvent::Crashed { child, reason: ExitReason::Panicked(msg) }
            if child == "a" && msg.contains("kaboom")
    )));

    handle.shutdown().await;
}

#[tokio::test]
async fn one_for_all_and_rest_for_one_restart_scopes() {
    // RestForOne: A -> B -> C; crashing B restarts B and C, leaving A intact.
    let a = Arc::new(AtomicUsize::new(0));
    let b = Arc::new(AtomicUsize::new(0));
    let c = Arc::new(AtomicUsize::new(0));
    let (builder, ref_a) = Supervisor::builder("rest")
        .strategy(SupervisionStrategy::RestForOne)
        .child("a", 8, RestartPolicy::Permanent, {
            let a = a.clone();
            move || Worker {
                instance_id: a.fetch_add(1, Ordering::SeqCst) + 1,
            }
        });
    let (builder, ref_b) = builder.child("b", 8, RestartPolicy::Permanent, {
        let b = b.clone();
        move || Worker {
            instance_id: b.fetch_add(1, Ordering::SeqCst) + 1,
        }
    });
    let (builder, ref_c) = builder.child("c", 8, RestartPolicy::Permanent, {
        let c = c.clone();
        move || Worker {
            instance_id: c.fetch_add(1, Ordering::SeqCst) + 1,
        }
    });
    let handle = builder.start().await;

    ref_b.send(WorkerMsg::Fail).await.unwrap();
    wait_for_restart(|| c.load(Ordering::SeqCst) == 2).await;
    assert_eq!(a.load(Ordering::SeqCst), 1);
    assert_eq!(b.load(Ordering::SeqCst), 2);
    assert_eq!(c.load(Ordering::SeqCst), 2);
    assert_eq!(
        ref_a
            .ask(WorkerMsg::Ping, Duration::from_secs(1))
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        ref_c
            .ask(WorkerMsg::Ping, Duration::from_secs(1))
            .await
            .unwrap(),
        2
    );
    handle.shutdown().await;

    // OneForAll: crashing B restarts A too.
    let a2 = Arc::new(AtomicUsize::new(0));
    let b2 = Arc::new(AtomicUsize::new(0));
    let (builder, _) = Supervisor::builder("all")
        .strategy(SupervisionStrategy::OneForAll)
        .child("a", 8, RestartPolicy::Permanent, {
            let a2 = a2.clone();
            move || Worker {
                instance_id: a2.fetch_add(1, Ordering::SeqCst) + 1,
            }
        });
    let (builder, ref_b2) = builder.child("b", 8, RestartPolicy::Permanent, {
        let b2 = b2.clone();
        move || Worker {
            instance_id: b2.fetch_add(1, Ordering::SeqCst) + 1,
        }
    });
    let handle2 = builder.start().await;
    ref_b2.send(WorkerMsg::Fail).await.unwrap();
    wait_for_restart(|| a2.load(Ordering::SeqCst) == 2 && b2.load(Ordering::SeqCst) == 2).await;
    handle2.shutdown().await;
}

#[tokio::test]
async fn transient_policy_and_restart_intensity_escalation() {
    let gen = Arc::new(AtomicUsize::new(0));
    let escalated = Arc::new(AtomicUsize::new(0));
    let (builder, ref_w) = Supervisor::builder("esc")
        .intensity(2, Duration::from_secs(10))
        .on_event({
            let escalated = escalated.clone();
            move |e| {
                if matches!(e, SupervisorEvent::Escalated { .. }) {
                    escalated.fetch_add(1, Ordering::SeqCst);
                }
            }
        })
        .child("w", 8, RestartPolicy::Transient, {
            let gen = gen.clone();
            move || Worker {
                instance_id: gen.fetch_add(1, Ordering::SeqCst) + 1,
            }
        });
    let handle = builder.start().await;

    // 1st and 2nd crashes restart (within max_restarts = 2).
    ref_w.send(WorkerMsg::Fail).await.unwrap();
    wait_for_restart(|| gen.load(Ordering::SeqCst) == 2).await;
    ref_w.send(WorkerMsg::Fail).await.unwrap();
    wait_for_restart(|| gen.load(Ordering::SeqCst) == 3).await;

    // 3rd crash exceeds intensity -> escalates and terminates supervisor.
    ref_w.send(WorkerMsg::Fail).await.unwrap();
    assert!(handle.wait().await);
    assert_eq!(escalated.load(Ordering::SeqCst), 1);

    // Transient actor exiting cleanly is NOT restarted.
    let gen2 = Arc::new(AtomicUsize::new(0));
    let (builder2, ref_clean) =
        Supervisor::builder("clean").child("c", 8, RestartPolicy::Transient, {
            let gen2 = gen2.clone();
            move || Worker {
                instance_id: gen2.fetch_add(1, Ordering::SeqCst) + 1,
            }
        });
    let handle2 = builder2.start().await;
    ref_clean.send(WorkerMsg::StopCleanly).await.unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(gen2.load(Ordering::SeqCst), 1);
    assert!(ref_clean.current().is_none());
    handle2.shutdown().await;
}

#[tokio::test]
async fn actor_recovers_state_from_checkpointer_after_crash() {
    enum StepMsg {
        Increment,
        Crash,
        Read(oneshot::Sender<u64>),
    }

    struct DurableActor {
        cp: Arc<MemoryCheckpointer>,
        count: u64,
    }

    #[async_trait]
    impl Actor for DurableActor {
        type Message = StepMsg;

        async fn on_start(&mut self, _ctx: &mut ActorContext<StepMsg>) -> Result<(), String> {
            if let Some(saved) = self
                .cp
                .latest("durable-worker")
                .await
                .map_err(|e| e.to_string())?
            {
                self.count = saved.state["count"].as_u64().unwrap_or(0);
            }
            Ok(())
        }

        async fn handle(
            &mut self,
            msg: StepMsg,
            _ctx: &mut ActorContext<StepMsg>,
        ) -> Result<(), String> {
            match msg {
                StepMsg::Increment => {
                    self.count += 1;
                    self.cp
                        .put(Checkpoint::new(
                            "durable-worker",
                            self.count as usize,
                            Vec::new(),
                            json!({"count": self.count}),
                        ))
                        .await
                        .map_err(|e| e.to_string())?;
                    Ok(())
                }
                StepMsg::Crash => panic!("simulated crash"),
                StepMsg::Read(tx) => {
                    let _ = tx.send(self.count);
                    Ok(())
                }
            }
        }
    }

    let cp = Arc::new(MemoryCheckpointer::new());
    let starts = Arc::new(AtomicUsize::new(0));
    let (builder, worker) =
        Supervisor::builder("durable-sup").child("durable-worker", 8, RestartPolicy::Permanent, {
            let cp = cp.clone();
            let starts = starts.clone();
            move || {
                starts.fetch_add(1, Ordering::SeqCst);
                DurableActor {
                    cp: cp.clone(),
                    count: 0,
                }
            }
        });
    let handle = builder.start().await;

    worker.send(StepMsg::Increment).await.unwrap();
    worker.send(StepMsg::Increment).await.unwrap();
    assert_eq!(
        worker
            .ask(StepMsg::Read, Duration::from_secs(1))
            .await
            .unwrap(),
        2
    );

    // Crash the actor; supervisor restarts it and `on_start` restores count=2.
    worker.send(StepMsg::Crash).await.unwrap();
    wait_for_restart(|| starts.load(Ordering::SeqCst) == 2).await;
    assert_eq!(
        worker
            .ask(StepMsg::Read, Duration::from_secs(1))
            .await
            .unwrap(),
        2
    );

    handle.shutdown().await;
}
