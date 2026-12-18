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

## Semantic routing

Embed the instruction and each agent description with the same model and
revision. Supply only authorized agents in `Profiles`. These small synthetic
vectors illustrate the contract.

```rust
use sinew_crew::{Crew, Status, routing::Profiles};
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let mut crew = Crew::default();
crew.register("writer")?;
crew.register("tester")?;
let profiles = Profiles::from([
    ("writer".into(), vec![1., 0.]),
    ("tester".into(), vec![0., 1.]),
]);
let query = [0.1, 0.9];
let advice = crew.recommend(&query, &profiles)?;
assert_eq!(advice[0].agent, "tester");
crew.delegate("t1", "Review tests", vec![], &query, &profiles, 0.8)?;
assert_eq!(crew.status("t1")?, Status::AwaitingReview);
# Ok(())
# }
```

Cosine similarity measures alignment, not probability. Calibrate the minimum
on held-out tasks. The example threshold is illustrative. Automatic selection
abstains on ties or low scores. Manual submission remains available.

Enable `frontier` on this crate or `crew-frontier` on the facade for
`routing::frontier::compare`. Use labeled cases to compare two sets of
profiles with identical agent IDs. Hits count the first ranked agent, with
alphabetical ordering for ties. This measures ranking before approval and
threshold filtering. Check regressions even when total hits increase.
No executor runs and the comparison never promotes a candidate.

### Reusing a ranking

Use one optional `routing::RouteCache` per trust boundary. Pass a `RouteRevision` with the tenant and model scope, task revision and capability revision. The cache compares the query and profile vectors too, so a hit still scans the vectors but avoids sorting and scoring. Supply only profiles the host may inspect. The eligibility callback must check current permissions and available capacity on every lookup. A hit may return no candidates. Ties remain suggestions for review. Recheck authority before executing any action.
