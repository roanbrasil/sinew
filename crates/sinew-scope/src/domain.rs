//! Stateless previews only. Maps posted here never change the running control plane.
use crate::server::{ApiError, ApiResult};
use axum::{body::Bytes, Json};
use serde::Deserialize;
use serde_json::{json, Value};
use sinew_domain::{DomainPolicy, Map, REFUNDS};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Preview {
    map: Map,
    call: Option<Call>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    tenant: String,
    agent: String,
    tool: String,
    arguments: Value,
}

pub(crate) async fn example() -> Json<Value> {
    Json(serde_json::from_str(REFUNDS).expect("embedded map"))
}

pub(crate) async fn preview(body: Bytes) -> ApiResult<Value> {
    if body.len() > 262144 {
        return Err(ApiError::bad_request("Map exceeds 256 KiB"));
    }
    let req: Preview =
        serde_json::from_slice(&body).map_err(|e| ApiError::bad_request(e.to_string()))?;
    let policy = DomainPolicy::try_from(req.map).map_err(ApiError::bad_request)?;
    let verdict = req
        .call
        .map(|r| policy.decide(&r.tenant, &r.agent, &r.tool, &r.arguments));
    Ok(Json(json!({"map":policy.map(),"verdict":verdict})))
}
