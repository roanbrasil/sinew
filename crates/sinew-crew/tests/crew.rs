use sinew_crew::{Crew, Error, Status, Task};

fn task(id: &str, deps: &[&str], review: bool) -> Task {
    Task {
        id: id.into(),
        agent: "worker".into(),
        instruction: "check".into(),
        requires: deps.iter().map(|d| (*d).into()).collect(),
        review,
    }
}

fn crew() -> Crew {
    let mut c = Crew::default();
    c.register("worker").unwrap();
    c
}

#[test]
fn invalid_graph() {
    let mut c = crew();
    assert_eq!(c.register("worker"), Err(Error::Duplicate));
    assert_eq!(c.submit(task("a", &["a"], false)), Err(Error::UnknownTask));
    c.submit(task("a", &[], false)).unwrap();
    assert_eq!(c.submit(task("a", &[], false)), Err(Error::Duplicate));
    assert_eq!(
        c.submit(task("b", &["a", "a"], false)),
        Err(Error::Duplicate)
    );
    assert_eq!(
        Crew::default().submit(task("a", &[], false)),
        Err(Error::UnknownAgent)
    );
}

#[tokio::test]
async fn rejection_blocks_dispatch_and_dependents() {
    let mut c = crew();
    c.submit(task("a", &[], true)).unwrap();
    c.submit(task("b", &["a"], true)).unwrap();
    assert_eq!(c.review("b", "alice", true), Err(Error::InvalidState));
    assert_eq!(c.review("a", " ", true), Err(Error::Empty));
    c.review("a", "alice", false).unwrap();
    assert_eq!(c.retry("a"), Err(Error::InvalidState));
    for id in ["a", "b"] {
        assert_eq!(
            c.run(id, |_| async { panic!("must not dispatch") }).await,
            Err(Error::InvalidState)
        );
    }
}

#[tokio::test]
async fn retry_needs_fresh_review() {
    let mut c = crew();
    c.submit(task("a", &[], true)).unwrap();
    c.review("a", "alice", true).unwrap();
    let status = c
        .run("a", |_| async { Err("offline".into()) })
        .await
        .unwrap();
    assert_eq!(status, Status::Failed("offline".into()));
    c.retry("a").unwrap();
    assert_eq!(c.status("a"), Ok(Status::AwaitingReview));
    c.review("a", "bob", true).unwrap();
    c.run("a", |job| async move {
        assert_eq!(job.reviewer.as_deref(), Some("bob"));
        Ok("done".into())
    })
    .await
    .unwrap();
    assert_eq!(
        c.run("a", |_| async { panic!("duplicate") }).await,
        Err(Error::InvalidState)
    );
}

#[tokio::test]
async fn restores_pending_work_without_leaking_unrelated_outputs() {
    let mut c = crew();
    for id in ["a", "b", "private"] {
        c.submit(task(id, &[], false)).unwrap();
        c.run(id, |job| async move { Ok(job.task.id) })
            .await
            .unwrap();
    }
    c.submit(task("join", &["a", "b"], true)).unwrap();
    let mut restored: Crew = serde_json::from_slice(&serde_json::to_vec(&c).unwrap()).unwrap();
    restored.review("join", "alex", true).unwrap();
    restored
        .run("join", |job| async move {
            assert_eq!(job.inputs.len(), 2);
            assert_eq!(job.inputs["a"], "a");
            assert_eq!(job.inputs["b"], "b");
            Ok("ok".into())
        })
        .await
        .unwrap();
}
