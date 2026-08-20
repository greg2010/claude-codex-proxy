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
        if let Some(model) = requested_model.as_deref().and_then(codex_model_for) {
            info!(requested_model = requested_model.as_deref(), codex_model = %model, "routing Messages request to Codex");
            let mut response = handle_codex(&state.codex, body, model).await;
            apply_rate_limit_headers(&state.rate_limits, &mut response);
            return response;
        }
        info!(
            requested_model = requested_model
                .as_deref()
                .unwrap_or("<missing-or-malformed>"),
            "relaying Messages request to Anthropic"
        );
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
}
