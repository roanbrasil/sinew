//! UI test of the graph on the trace page: real `sinew-graph` runs go through
//! a real server, and `graph_ui.js` renders the page that server sends.
//!
//! Needs `node` on the PATH. Without it the test is skipped, except in CI.

use std::{process::Command, sync::Arc};

use serde_json::{json, Value};
use sinew_graph::{CompiledGraph, MemoryCheckpointer, NodeContext, StateGraph, END};
use sinew_scope::{router, Store};
use sinew_trace::{MemorySink, Run, RunKind, Tracer};

const HOSTILE: &str = r#"<img src=x onerror="alert(1)">'&"#;

fn traced(graph: CompiledGraph<u32>) -> (CompiledGraph<u32>, Arc<MemorySink>) {
    let sink = Arc::new(MemorySink::new());
    let graph = graph.with_tracer(Tracer::new().with_shared_sink(sink.clone()));
    (graph, sink)
}

/// `HOSTILE` and the subgraph `review` run twice; `__proto__` never does.
async fn looped() -> Vec<Run> {
    let mut inner = StateGraph::<u32>::new();
    inner.add_node("check", |s: u32| async move { Ok(s) });
    inner.add_node("fix", |s: u32| async move { Ok(s + 10) });
    inner.set_entry_point("check");
    inner.add_conditional_edges(
        "check",
        |s: &u32| if *s < 10 { "fix".into() } else { END.into() },
        ["fix", END],
    );
    inner.add_edge("fix", END);

    let mut g = StateGraph::<u32>::new();
    g.add_node(HOSTILE, |s: u32| async move { Ok(s + 1) });
    g.add_subgraph("review", inner.compile().unwrap());
    g.add_node("__proto__", |s: u32| async move { Ok(s) });
    g.set_entry_point(HOSTILE);
    g.add_edge(HOSTILE, "review");
    g.add_conditional_edges(
        "review",
        |s: &u32| if *s < 12 { HOSTILE.into() } else { END.into() },
        [HOSTILE, "__proto__", END],
    );
    g.add_edge("__proto__", END);
    let (graph, sink) = traced(g.compile().unwrap());
    assert_eq!(graph.invoke(0).await.unwrap(), 12);
    sink.runs()
}

async fn breakpoint() -> Vec<Run> {
    let mut g = StateGraph::<u32>::new();
    g.add_node("draft", |s: u32| async move { Ok(s) });
    g.add_node("send", |s: u32| async move { Ok(s) });
    g.set_entry_point("draft");
    g.add_edge("draft", "send");
    g.add_edge("send", END);
    let graph = g
        .compile()
        .unwrap()
        .with_checkpointer(MemoryCheckpointer::new())
        .interrupt_before(["send"]);
    let (graph, sink) = traced(graph);
    graph.run("t", Some(0)).await.unwrap();
    sink.runs()
}

/// The interrupted trace and the one of the resumed run.
async fn interrupted() -> (Vec<Run>, Vec<Run>) {
    let mut g = StateGraph::<u32>::new();
    g.add_node("plan", |s: u32| async move { Ok(s) });
    g.add_node("look", |s: u32| async move { Ok(s) });
    g.add_node_with_context("ask", |s: u32, ctx: NodeContext| async move {
        let n: u32 = ctx.interrupt("how many?")?;
        Ok(s + n)
    });
    g.set_entry_point("plan");
    g.add_fan_out("plan", ["look", "ask"]);
    g.add_edge("look", END);
    g.add_edge("ask", END);
    g.with_reducer(|a: u32, b: u32| a.max(b));
    let graph = g
        .compile()
        .unwrap()
        .with_checkpointer(MemoryCheckpointer::new());
    let (graph, sink) = traced(graph);
    graph.run("t", Some(0)).await.unwrap();
    let first = sink.runs();
    graph.resume("t", 3).await.unwrap();
    let second = sink.runs().split_off(first.len());
    (first, second)
}

async fn failed() -> Vec<Run> {
    let mut g = StateGraph::<u32>::new();
    g.add_node("ok", |s: u32| async move { Ok(s) });
    g.add_node("boom", |_: u32| async move { Err("no luck".into()) });
    g.add_node("after", |s: u32| async move { Ok(s) });
    g.set_entry_point("ok");
    g.add_edge("ok", "boom");
    g.add_edge("boom", "after");
    g.add_edge("after", END);
    let (graph, sink) = traced(g.compile().unwrap());
    graph.invoke(0).await.unwrap_err();
    sink.runs()
}

fn single(name: &str, kind: RunKind, metadata: Value) -> Vec<Run> {
    let sink = Arc::new(MemorySink::new());
    let mut run = Tracer::new()
        .with_shared_sink(sink.clone())
        .start(name, kind, None, json!({}));
    for (k, v) in metadata.as_object().unwrap() {
        run.set_metadata(k, v.clone());
    }
    run.finish(json!({}));
    sink.runs()
}

#[tokio::test(flavor = "multi_thread")]
async fn trace_page_draws_the_graph() {
    if Command::new("node").arg("--version").output().is_err() {
        assert!(std::env::var_os("CI").is_none(), "CI needs node");
        eprintln!("skipped: node is not installed");
        return;
    }
    let (interrupt, resumed) = interrupted().await;
    let huge: Vec<Value> = (0..500)
        .map(|i| json!({"name": format!("n{i}"), "kind": "node"}))
        .collect();
    let odd = json!({"graph": {
        "nodes": [null, 7, {"name": 3}, {"name": "a"}, {"name": "a"}, {"name": "__end__"}],
        "edges": [null, {"from": "a"}, {"from": "a", "to": "ghost"}, {"from": "a", "to": "a", "kind": {}}],
    }});
    let scenarios = [
        ("loop", looped().await),
        ("breakpoint", breakpoint().await),
        ("interrupt", interrupt),
        ("resumed", resumed),
        ("failed", failed().await),
        ("plain", single("job", RunKind::Chain, json!({}))),
        ("odd", single("odd", RunKind::Graph, odd)),
        (
            "huge",
            single(
                "huge",
                RunKind::Graph,
                json!({"graph": {"nodes": huge, "edges": []}}),
            ),
        ),
    ];

    let store = Store::memory().await.unwrap();
    let mut ids = json!({});
    for (name, runs) in &scenarios {
        ids[*name] = json!(runs[0].trace_id);
        let rows: Vec<_> = runs.iter().map(|r| ("ui".into(), r.clone())).collect();
        store.ingest(&rows).await.unwrap();
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(sinew_scope::server::serve_with_shutdown(
        listener,
        router(store, None),
        std::future::pending(),
    ));

    let out = tokio::task::spawn_blocking(move || {
        Command::new("node")
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/graph_ui.js"))
            .args([url, ids.to_string()])
            .output()
            .unwrap()
    })
    .await
    .unwrap();
    server.abort();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
