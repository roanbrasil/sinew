# Sinew Crew

Use `sinew-crew` directly, or enable the `crew` feature on `sinew` and import
`sinew::crew`. The library has no required model provider, async runtime,
database, network service or other Sinew crate. The host maps agent names
to local functions, models or external services.

```rust
use sinew_crew::{Crew, Task, Status};
# #[tokio::main]
# async fn main() -> Result<(), sinew_crew::Error> {
let mut crew = Crew::default();
crew.register("analyst")?;
crew.register("editor")?;
crew.submit(Task {
    id: "draft".into(), agent: "analyst".into(), instruction: "Report test results".into(),
    requires: vec![], review: false,
})?;
crew.submit(Task {
    id: "summary".into(), agent: "editor".into(), instruction: "Summarize".into(),
    requires: vec!["draft".into()], review: true,
})?;
crew.run("draft", |_| async { Ok("All checks passed".into()) }).await?;
assert_eq!(crew.status("summary")?, Status::AwaitingReview);
// Only after the host authenticates the reviewer and receives a decision.
crew.review("summary", "alice", true)?;
let result = crew.run("summary", |job| async move {
    Ok(format!("CI: {}", job.inputs["draft"]))
}).await?;
assert_eq!(result, Status::Completed("CI: All checks passed".into()));
# Ok(())
# }
```

## Lifecycle and recovery

Submit prerequisites first. Inspect `tasks()` and `status(id)` to build a
work queue. Review is available once all direct prerequisites have completed.
Rejection is terminal. A failed executor returns `Ok(Status::Failed(reason))`.
Use `retry` explicitly and collect a fresh decision for a gated retry.

Serialize the crew with Serde between transitions. Store snapshots privately
and authenticate them before restoring them. They contain task outputs and
review decisions. Use one writer per crew. The host controls authorization,
timeouts, scheduling, tool access and persistence. A crash or cancelled future
can leave an external action incomplete or unrecorded. Use a stable operation
ID combining the crew instance and task ID to deduplicate external effects.

Run `cargo test -p sinew-crew` for offline tests and the example.
