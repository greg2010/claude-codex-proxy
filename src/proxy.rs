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

fn is_anthropic_side_request(headers: &HeaderMap, body: &[u8]) -> bool {
    if headers
        .get_all("anthropic-beta")
        .iter()
        .filter_map(|value| value.to_str().ok())
        .any(|value| value.contains("auto-mode-classifier"))
    {
        return true;
    }

    let Ok(peek) = serde_json::from_slice::<ModelPeek>(body) else {
        return true;
    };

    // Toolless Messages requests are Claude Code side queries, not model traffic.
    !matches!(peek.tools, Some(serde_json::Value::Array(ref tools)) if !tools.is_empty())
}

#[cfg(test)]
fn codex_model(body: &[u8]) -> Option<String> {
    let peek = serde_json::from_slice::<ModelPeek>(body).ok()?;
    codex_model_for(&peek.model)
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

    if parts.method == Method::POST && parts.uri.path() == "/v1/messages" {
        let requested_model = serde_json::from_slice::<ModelPeek>(&body)
            .ok()
            .map(|peek| peek.model);
        let is_explicit_gpt = requested_model
            .as_deref()
            .is_some_and(|model| model.starts_with("gpt-"));
        if !is_explicit_gpt && is_anthropic_side_request(&parts.headers, &body) {
            info!(
                requested_model = requested_model
                    .as_deref()
                    .unwrap_or("<missing-or-malformed>"),
                "relaying side request to Anthropic"
            );
        } else if let Some(model) = requested_model.as_deref().and_then(codex_model_for) {
            info!(requested_model = requested_model.as_deref(), codex_model = %model, "routing Messages request to Codex");
            let mut response = handle_codex(&state.codex, body, model).await;
            apply_rate_limit_headers(&state.rate_limits, &mut response);
            return response;
        } else {
            info!(
                requested_model = requested_model
                    .as_deref()
                    .unwrap_or("<missing-or-malformed>"),
                "relaying Messages request to Anthropic"
            );
        }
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
    use super::*;

    #[test]
    fn model_peek_replaces_claude_families_and_passes_gpt_through() {
        let cases = [
            (
                br#"{"model":"gpt-5.6-luna","unknown":true}"#.as_slice(),
                Some("gpt-5.6-luna"),
            ),
            (
                br#"{"model":"claude-opus-5"}"#.as_slice(),
                Some("gpt-5.6-sol"),
            ),
            (br#"{"model":"opus"}"#.as_slice(), Some("gpt-5.6-sol")),
            (
                br#"{"model":"claude-sonnet-4-5-20250929"}"#.as_slice(),
                Some("gpt-5.6-terra"),
            ),
            (br#"{"model":"sonnet"}"#.as_slice(), Some("gpt-5.6-terra")),
            (
                br#"{"model":"claude-haiku-4-5-20251001"}"#.as_slice(),
                Some("gpt-5.6-luna"),
            ),
            (br#"{"model":"haiku"}"#.as_slice(), Some("gpt-5.6-luna")),
            (br#"{"model":"fable"}"#.as_slice(), None),
            (br#"{"model":"claude-fable-5"}"#.as_slice(), None),
            (br#"{"messages":[]}"#.as_slice(), None),
            (br#"{not json}"#.as_slice(), None),
        ];

        for (body, expected) in cases {
            assert_eq!(codex_model(body).as_deref(), expected, "body: {:?}", body);
        }
    }

    #[test]
    fn side_requests_relay_to_anthropic() {
        let cases = [
            (
                br#"{"model":"claude-sonnet-4-5-20250929"}"#.as_slice(),
                None,
                true,
            ),
            (
                br#"{"model":"claude-sonnet-4-5-20250929","tools":[{}]}"#.as_slice(),
                None,
                false,
            ),
            (
                br#"{"model":"gpt-5.6-luna","tools":[{}]}"#.as_slice(),
                None,
                false,
            ),
            (
                br#"{"model":"claude-sonnet-4-5-20250929","tools":[]}"#.as_slice(),
                None,
                true,
            ),
            (
                br#"{"model":"claude-sonnet-4-5-20250929","tools":[{}]}"#.as_slice(),
                Some("feature,auto-mode-classifier-2026-07-16,other"),
                true,
            ),
            (br#"{not json}"#.as_slice(), None, true),
        ];

        for (body, anthropic_beta, expected) in cases {
            let mut headers = HeaderMap::new();
            if let Some(anthropic_beta) = anthropic_beta {
                headers.insert("anthropic-beta", anthropic_beta.parse().unwrap());
            }
            assert_eq!(
                is_anthropic_side_request(&headers, body),
                expected,
                "body: {:?}, anthropic-beta: {:?}",
                body,
                anthropic_beta
            );
        }
    }
}
