use serde_json::{json, Value};
use sinew_domain::{DomainPolicy, Map, REFUNDS};
use sinew_govern::{Decision, Policy, Request};
fn map() -> Map {
    serde_json::from_str(REFUNDS).unwrap()
}
#[test]
fn no_implicit_access() {
    let p = DomainPolicy::try_from(map()).unwrap();
    for (tenant, agent, tool) in [
        ("other", "case-worker", "risk.assess"),
        ("northwind", "case-worker", "payments.settle"),
        ("northwind", "analyst", "risk.assess"),
    ] {
        assert!(matches!(
            p.decide(tenant, agent, tool, &json!({})),
            Decision::Deny { .. }
        ));
    }
}
#[test]
fn requires_positive_integral_cents() {
    let p = DomainPolicy::try_from(map()).unwrap();
    let call = |v: Value| p.decide("northwind", "case-worker", "payments.request-refund", &v);
    for v in [
        json!({}),
        json!(null),
        json!({"amount_cents":-1}),
        json!({"amount_cents":"5"}),
        json!({"amount_cents":3.2}),
        json!({"amount_cents":50001}),
        json!({"amount_cents":0}),
    ] {
        assert!(matches!(call(v), Decision::Deny { .. }));
    }
    assert!(matches!(
        call(json!({"amount_cents":50000,"approved":true})),
        Decision::Ask { .. }
    ));
}
#[test]
fn reject_ambiguous_maps() {
    let mut m = map();
    m.contracts.push(m.contracts[0].clone());
    assert!(DomainPolicy::try_from(m).is_err());
    let mut m = map();
    m.contexts[1].agents.push("case-worker".into());
    assert!(DomainPolicy::try_from(m).is_err());
    let mut m = map();
    m.contexts.remove(2);
    assert!(DomainPolicy::try_from(m).is_err());
    let mut v: Value = serde_json::from_str(REFUNDS).unwrap();
    v["contracts"][2]["max_cents"] = Value::Null;
    assert!(serde_json::from_value::<Map>(v).is_err());
}
#[tokio::test]
async fn govern_integration() {
    let p = DomainPolicy::try_from(map()).unwrap();
    let mut r = Request::tool("case-worker", "risk.assess", json!({}));
    assert!(matches!(
        p.evaluate(&r).await.unwrap(),
        Some(Decision::Deny { .. })
    ));
    r.tenant = Some("northwind".into());
    assert_eq!(p.evaluate(&r).await.unwrap(), Some(Decision::Allow));
    assert_eq!(
        p.evaluate(&Request::model("case-worker", "local"))
            .await
            .unwrap(),
        None
    );
}
