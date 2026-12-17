<img src="https://raw.githubusercontent.com/roanbrasil/sinew/main/docs/assets/logo-128.png" alt="Sinew logo" width="64" align="right">

# sinew-scope

[![crates.io](https://img.shields.io/crates/v/sinew-scope.svg)](https://crates.io/crates/sinew-scope)
[![docs.rs](https://docs.rs/sinew-scope/badge.svg)](https://docs.rs/sinew-scope)
[![CI](https://github.com/roanbrasil/sinew/actions/workflows/ci.yml/badge.svg)](https://github.com/roanbrasil/sinew/actions/workflows/ci.yml)

A local, self-hosted trace viewer, dataset store and experiment dashboard: the LangSmith app side of Sinew.

Part of [Sinew](https://github.com/roanbrasil/sinew): LLM chains, agent graphs, tracing and evaluation in Rust.

## Run it

```sh
cargo install sinew-scope
sinew-scope serve --db scope.db --addr 127.0.0.1:7878   # web UI at http://127.0.0.1:7878/
sinew-scope import traces.jsonl               # load a JSONL trace file
sinew-scope view traces.jsonl                 # tree view in the terminal
```

Send runs from your app with `sinew_trace::HttpSink`, or point any OpenTelemetry exporter (OTLP/HTTP JSON, GenAI semantic conventions) at `/v1/traces`.

## Embed it

```rust
let store = sinew_scope::Store::memory().await.unwrap();
let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
let addr = listener.local_addr()?;
tokio::spawn(sinew_scope::server::serve_with_shutdown(
    listener,
    sinew_scope::router(store, None),
    std::future::pending(),
));
println!("UI at http://{addr}/");
```

See the [scope guide](../../docs/scope.md).

How this crate fits with the others: [architecture guide](https://github.com/roanbrasil/sinew/blob/main/docs/architecture.md).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/roanbrasil/sinew/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/roanbrasil/sinew/blob/main/LICENSE-MIT) at your option.

## Eval lab

From the workspace root run `cargo run -p sinew-scope -- serve --db scope.db --addr 127.0.0.1:7878` and open http://127.0.0.1:7878/#/lab?new=1.
Choose **Use sample**, keep recorded outputs and exact match, then **Run experiment**. Two of three cases should pass. Open **Reuse snapshot** to edit a copy and repeat the run. The saved report retains the selected examples and settings.

The embedded web client imports arrays or JSON Lines. Example row:

```json
{"id":"sum","inputs":{"input":"2+2","output":"4"},"reference":"4","metadata":{"split":"test"}}
```

POST /api/lab/datasets creates a named dataset without overwriting existing names. POST /api/evaluate runs a Rust experiment on a stored dataset and returns the report ID, passing count and total. A row passes when every requested score reaches the threshold without errors. Choose exact match, substring, numeric tolerance, JSON field equality, regex, sensitive data detection or a model judge. A recorded run without a judge needs no provider. Model calls use the playground configuration. Use synthetic data when testing external providers. SQLite stores examples and outputs.

The lab accepts up to 1,000 rows including repetitions, 1–10 repetitions and 1–8 concurrent cases. Keep the HTTP connection open until completion. There is no durable background queue. Use the Rust SDK for custom evaluators, trajectory scoring and regression gates. Scope's existing comparison, annotation and online rule views complement the lab. See the [LangSmith evaluation concepts](https://docs.langchain.com/langsmith/evaluation) for the reference workflow.

### Compare a rerun with its baseline

After **Reuse snapshot**, run the experiment again and choose **Compare with baseline**. In the comparison view, **Check thresholds** tests each metric's mean, its drop from the baseline and the candidate's p95 latency. A failed gate returns HTTP 200 with `passed: false` and `failures`. Treat an HTTP error as an inconclusive check, never a pass.

POST `/api/evaluate/gate` with the same authentication as other Scope endpoints.

```json
{"baseline":"first-id","candidate":"second-id","min_score":0.8,"max_drop":0.05,"max_latency_ms":5000}
```

The gate compares distinct Eval lab reports by example ID and repetition, excluding recorded answers from input equality. Keep references, evaluator settings and metric order unchanged. Reports with missing scores or case errors are rejected. Aggregates are recomputed from rows. The check trusts stored row data and is intended for evaluation, not attestation of externally supplied reports.

## Domain Studio

Open `#/domains` to inspect the offline refund example, edit its map and simulate allowed, denied and review-required calls. [Contract format and enforcement](../sinew-domain/README.md). The protected GET /api/domains/example returns the example. POST /api/domains/preview accepts a map and an optional call with tenant, agent, tool and arguments, up to 256 KiB. It validates the map and returns a verdict without changing the server's policies. Export the map before navigating away.
