use std::sync::{Arc, Mutex};

use axum::{
    body::to_bytes,
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode},
    response::Response,
};
use bytes::Bytes;
use claude_code_proxy::{
    MessagesRequest, Provider, RequestContext, json_error, providers::codex::CodexProvider,
};
use reqwest::Client;
use serde::Deserialize;
use tracing::{error, info};

use crate::relay::{apply_rate_limit_headers, relay};

const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
const AUTO_MODE_CLASSIFIER: &[u8] = b"auto-mode-classifier";

#[derive(Clone)]
pub(crate) struct AppState {
    relay_client: Client,
    codex: Arc<CodexProvider>,
    rate_limits: Arc<Mutex<Option<HeaderMap>>>,
}

impl AppState {
    pub(crate) fn new(
        relay_client: Client,
        codex: Arc<CodexProvider>,
        rate_limits: Arc<Mutex<Option<HeaderMap>>>,
    ) -> Self {
        Self {
            relay_client,
            codex,
            rate_limits,
        }
    }
}

#[derive(Deserialize)]
struct ModelPeek {
    model: String,
    tools: Option<serde_json::Value>,
}

#[derive(Debug, PartialEq, Eq)]
enum MessagesRoute {
    RelayToAnthropic,
    Codex(String),
}

fn messages_route(headers: &HeaderMap, body: &[u8]) -> MessagesRoute {
    let Ok(peek) = serde_json::from_slice::<ModelPeek>(body) else {
        return MessagesRoute::RelayToAnthropic;
    };
    let Some(codex_model) = codex_model_for(&peek.model) else {
        return MessagesRoute::RelayToAnthropic;
    };

    if peek.model.starts_with("gpt-") {
        return MessagesRoute::Codex(codex_model);
    }

    if headers.get_all("anthropic-beta").iter().any(|value| {
        value
            .as_bytes()
            .windows(AUTO_MODE_CLASSIFIER.len())
            .any(|window| window == AUTO_MODE_CLASSIFIER)
    }) {
        return MessagesRoute::RelayToAnthropic;
    }

    match peek.tools {
        None | Some(serde_json::Value::Null) => MessagesRoute::RelayToAnthropic,
        Some(serde_json::Value::Array(tools)) if tools.is_empty() => {
            MessagesRoute::RelayToAnthropic
        }
        Some(_) => MessagesRoute::Codex(codex_model),
    }
}

// Family substring matching covers full ids (claude-opus-5, dated haiku ids)
// and the bare aliases Claude Code sends for background traffic.
fn codex_model_for(requested_model: &str) -> Option<String> {
    if requested_model.starts_with("gpt-") {
        return Some(requested_model.to_owned());
    }
    for (family, codex_model) in [
        ("opus", "gpt-5.6-sol"),
        ("sonnet", "gpt-5.6-terra"),
        ("haiku", "gpt-5.6-luna"),
    ] {
        if requested_model.contains(family) {
            return Some(codex_model.to_owned());
        }
    }
    None
}

pub(crate) async fn proxy_request(State(state): State<AppState>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let body = match to_bytes(body, MAX_REQUEST_BYTES).await {
        Ok(body) => body,
        Err(error) => {
            error!(%error, "could not read request body");
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "could not read request body".to_owned(),
            );
        }
    };

    if parts.method == Method::POST
        && parts.uri.path() == "/v1/messages"
        && let MessagesRoute::Codex(model) = messages_route(&parts.headers, &body)
    {
        info!(codex_model = %model, "routing Messages request to Codex");
        let mut response = handle_codex(&state.codex, body, model).await;
        apply_rate_limit_headers(&state.rate_limits, &mut response);
        return response;
    }

    info!(method = %parts.method, path = %parts.uri.path(), "relaying request to Anthropic");

    relay(
        &state.relay_client,
        &state.rate_limits,
        parts.method,
        parts.uri,
        parts.headers,
        body,
    )
    .await
}

async fn handle_codex(provider: &CodexProvider, body: Bytes, model: String) -> Response {
    let mut message: MessagesRequest = match serde_json::from_slice(&body) {
        Ok(message) => message,
        Err(error) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid Messages request: {error}"),
            );
        }
    };
    message.model = Some(model);
    provider
        .handle_messages(
            message,
            RequestContext {
                req_id: uuid::Uuid::new_v4().to_string(),
                session_id: None,
                session_seq: None,
                provider: "codex".to_owned(),
                traffic: None,
                monitor: None,
            },
        )
        .await
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;

    use super::*;

    #[test]
    fn messages_route_decides_anthropic_or_codex() {
        let cases = [
            (
                br#"{"model":"gpt-5.6-luna"}"#.as_slice(),
                None,
                Some("gpt-5.6-luna"),
            ),
            (
                br#"{"model":"gpt-5.6-luna","tools":[{}]}"#.as_slice(),
                Some("auto-mode-classifier"),
                Some("gpt-5.6-luna"),
            ),
            (
                br#"{"model":"claude-opus-5","tools":[{}]}"#.as_slice(),
                None,
                Some("gpt-5.6-sol"),
            ),
            (
                br#"{"model":"opus","tools":{}}"#.as_slice(),
                None,
                Some("gpt-5.6-sol"),
            ),
            (
                br#"{"model":"claude-sonnet-4-5-20250929"}"#.as_slice(),
                None,
                None,
            ),
            (
                br#"{"model":"sonnet","tools":[{}]}"#.as_slice(),
                None,
                Some("gpt-5.6-terra"),
            ),
            (
                br#"{"model":"claude-haiku-4-5-20251001","tools":[{}]}"#.as_slice(),
                None,
                Some("gpt-5.6-luna"),
            ),
            (
                br#"{"model":"haiku","tools":[{}]}"#.as_slice(),
                None,
                Some("gpt-5.6-luna"),
            ),
            (
                br#"{"model":"claude-sonnet-4-5-20250929","tools":null}"#.as_slice(),
                None,
                None,
            ),
            (
                br#"{"model":"claude-sonnet-4-5-20250929","tools":[]}"#.as_slice(),
                None,
                None,
            ),
            (
                br#"{"model":"claude-sonnet-4-5-20250929","tools":[{}]}"#.as_slice(),
                Some("feature,auto-mode-classifier-2026-07-16,other"),
                None,
            ),
            (br#"{"model":"fable","tools":[{}]}"#.as_slice(), None, None),
            (br#"{"messages":[]}"#.as_slice(), None, None),
            (br#"{not json}"#.as_slice(), None, None),
        ];

        for (body, anthropic_beta, codex_model) in cases {
            let mut headers = HeaderMap::new();
            if let Some(anthropic_beta) = anthropic_beta {
                headers.insert("anthropic-beta", anthropic_beta.parse().unwrap());
            }
            let expected = codex_model.map_or(MessagesRoute::RelayToAnthropic, |model| {
                MessagesRoute::Codex(model.to_owned())
            });
            assert_eq!(
                messages_route(&headers, body),
                expected,
                "body: {:?}, anthropic-beta: {:?}",
                body,
                anthropic_beta
            );
        }
    }

    #[test]
    fn classifier_header_matches_all_raw_values() {
        let body = br#"{"model":"claude-sonnet-4-5-20250929","tools":[{}]}"#;
        let cases = [
            vec![
                "feature".parse().unwrap(),
                "auto-mode-classifier".parse().unwrap(),
            ],
            vec![HeaderValue::from_bytes(b"\xffauto-mode-classifier").unwrap()],
        ];

        for values in cases {
            let mut headers = HeaderMap::new();
            for value in values {
                headers.append("anthropic-beta", value);
            }
            assert_eq!(
                messages_route(&headers, body),
                MessagesRoute::RelayToAnthropic,
                "headers: {:?}",
                headers
            );
        }
    }
}
