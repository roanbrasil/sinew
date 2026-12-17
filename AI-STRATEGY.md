# AI priorities for Sinew Crew

The three operations below are implemented in [sinew-crew](crates/sinew-crew). The host provides embeddings.

| Priority | First use case |
| --- | --- |
| AI-Enhanced | Rank authorized agents by embedding similarity with Crew::recommend. |
| AI-Native | Use Crew::delegate to assign a task for review or abstain on ambiguous input. |
| AI-Frontier | Compare profile sets offline using routing::frontier::compare. |

## Decisions for each change

Start from a reproducible baseline. Describe what remains under user control and
which inputs may leave the deployment. Keep provider adapters replaceable and
avoid requiring another portfolio product. Preserve a local test path.

Require host authorization and explicit review. Fall back to manual task submission.

## Evaluation and release

Track first-choice accuracy, abstentions and previously correct cases lost. Record model revision, dataset version,
latency and cost per completed task. Choose acceptance limits before evaluation.
Test missing providers, malformed responses and denied permissions.
Run frontier experiments only by explicit opt-in, with external effects disabled.
Document regressions and the rollback procedure before enabling a new default.
