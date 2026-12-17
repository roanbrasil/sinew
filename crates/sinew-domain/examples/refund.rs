//! Offline command handling. Review decisions come from a trusted host in production.
use serde_json::json;
use sinew_domain::{DomainPolicy, Map, REFUNDS};
use sinew_govern::{Decision, Policy, Request};

#[tokio::main]
async fn main() {
    let policy = DomainPolicy::try_from(serde_json::from_str::<Map>(REFUNDS).unwrap()).unwrap();
    for (tool, cents) in [
        ("risk.assess", 2500),
        ("payments.request-refund", 2500),
        ("payments.settle", 2500),
        ("payments.request-refund", 50001),
    ] {
        let mut r = Request::tool("case-worker", tool, json!({"amount_cents":cents}));
        r.tenant = Some("northwind".into());
        let decision = policy.evaluate(&r).await.unwrap().unwrap();
        println!("{tool} ({cents} cents) → {decision:?}");
        if matches!(decision, Decision::Ask { .. }) {
            println!("Paused for review. No payment issued.")
        }
    }
}
