use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, RwLock},
    task::{Context, Poll},
};

use axum::{
    body::{Body, to_bytes},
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

use crate::{
    relay::{apply_rate_limit_headers, relay},
    routing_config::{ModelRouting, RoutingConfig},
};

const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
const AUTO_MODE_CLASSIFIER: &[u8] = b"auto-mode-classifier";

#[derive(Clone)]
pub(crate) struct AppState {
    relay_client: Client,
    codex: Arc<CodexProvider>,
    rate_limits: Arc<Mutex<Option<HeaderMap>>>,
    routing: Arc<RwLock<RoutingConfig>>,
    usage_file: Arc<crate::usage_file::UsageFileHandle>,
}

impl AppState {
    pub(crate) fn new(
        relay_client: Client,
        codex: Arc<CodexProvider>,
        rate_limits: Arc<Mutex<Option<HeaderMap>>>,
        routing: RoutingConfig,
    ) -> Self {
        let usage_file_enabled = routing.routing().usage_file();
        Self {
            relay_client,
            codex,
            rate_limits,
            routing: Arc::new(RwLock::new(routing)),
            usage_file: Arc::new(crate::usage_file::UsageFileHandle::new(usage_file_enabled)),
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
    Codex(String, bool),
}

fn messages_route(headers: &HeaderMap, body: &[u8], routing: &ModelRouting) -> MessagesRoute {
    let Ok(peek) = serde_json::from_slice::<ModelPeek>(body) else {
        return MessagesRoute::RelayToAnthropic;
    };

    if peek.model.starts_with("gpt-") {
        return MessagesRoute::Codex(peek.model, false);
    }
    let Some(codex_model) = routing.model_for(&peek.model) else {
        return MessagesRoute::RelayToAnthropic;
    };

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
        Some(_) => MessagesRoute::Codex(codex_model.to_owned(), routing.comes_from_file()),
    }
}

const MAX_ROUTING_RELOAD_RETRIES: usize = 2;

fn request_routing(state: &AppState) -> ModelRouting {
    for _ in 0..=MAX_ROUTING_RELOAD_RETRIES {
        let routing_config = match state.routing.read() {
            Ok(config) => config.clone(),
            Err(error) => {
                error!(%error, "routing configuration lock is poisoned; recovering last valid routing");
                error.into_inner().clone()
            }
        };
        let update = match routing_config.prepare_reload() {
            Ok(Some(update)) => update,
            Ok(None) => return routing_config.routing(),
            Err(error) => {
                error!(%error, "could not reload routing.json; retaining last valid routing");
                return routing_config.routing();
            }
        };
        let mut config = match state.routing.write() {
            Ok(config) => config,
            Err(error) => {
                error!(%error, "routing configuration lock is poisoned; recovering last valid routing");
                error.into_inner()
            }
        };
        if config.has_same_fingerprint(&routing_config) {
            let usage_file_enabled = config.routing().usage_file();
            config.install(update);
            let routing = config.routing();
            if routing.usage_file() != usage_file_enabled {
                state.usage_file.set_enabled(routing.usage_file());
            }
            return routing;
        }
    }

    match state.routing.read() {
        Ok(config) => config.routing(),
        Err(error) => {
            error!(%error, "routing configuration lock is poisoned; recovering last valid routing");
            error.into_inner().routing()
        }
    }
}

fn capture_usage_snapshot(codex: &CodexProvider, usage_file: &crate::usage_file::UsageFileHandle) {
    usage_file.capture_snapshot(codex);
}

fn refresh_usage_snapshot(
    codex: Arc<CodexProvider>,
    usage_file: &crate::usage_file::UsageFileHandle,
) {
    usage_file.refresh_snapshot(codex);
}

struct CompletionGuard(Option<Box<dyn FnOnce() + Send>>);

impl CompletionGuard {
    fn new(completion: impl FnOnce() + Send + 'static) -> Self {
        Self(Some(Box::new(completion)))
    }
}

impl Drop for CompletionGuard {
    fn drop(&mut self) {
        if let Some(completion) = self.0.take() {
            completion();
        }
    }
}

pin_project_lite::pin_project! {
    struct UsageSnapshotBody {
        #[pin]
        inner: Body,
        completion: Option<CompletionGuard>,
    }
}

impl http_body::Body for UsageSnapshotBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let this = self.project();
        let poll = this.inner.poll_frame(cx);
        if let Poll::Ready(None) = poll {
            this.completion.take();
        }
        poll
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

fn write_usage_snapshot_on_completion(state: &AppState, response: Response) -> Response {
    let (parts, body) = response.into_parts();
    Response::from_parts(
        parts,
        Body::new(UsageSnapshotBody {
            inner: body,
            completion: Some(CompletionGuard::new({
                let codex = Arc::clone(&state.codex);
                let usage_file = Arc::clone(&state.usage_file);
                move || refresh_usage_snapshot(codex, &usage_file)
            })),
        }),
    )
}

pub(crate) async fn proxy_request(State(state): State<AppState>, request: Request) -> Response {
    proxy_request_with_relay(
        &state,
        request,
        |client, rate_limits, method, uri, headers, body| async move {
            relay(&client, &rate_limits, method, uri, headers, body).await
        },
    )
    .await
}

async fn proxy_request_with_relay<F, Fut>(
    state: &AppState,
    request: Request,
    relay_request: F,
) -> Response
where
    F: FnOnce(
        Client,
        Arc<Mutex<Option<HeaderMap>>>,
        Method,
        axum::http::Uri,
        HeaderMap,
        Bytes,
    ) -> Fut,
    Fut: Future<Output = Response>,
{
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
        let routing = request_routing(state);
        if let MessagesRoute::Codex(model, bypass_override) =
            messages_route(&parts.headers, &body, &routing)
        {
            info!(codex_model = %model, "routing Messages request to Codex");
            let mut response = handle_codex(&state.codex, body, model, bypass_override).await;
            capture_usage_snapshot(&state.codex, &state.usage_file);
            apply_rate_limit_headers(&state.rate_limits, &mut response);
            return write_usage_snapshot_on_completion(state, response);
        }
    }

    info!(method = %parts.method, path = %parts.uri.path(), "relaying request to Anthropic");

    relay_request(
        state.relay_client.clone(),
        Arc::clone(&state.rate_limits),
        parts.method,
        parts.uri,
        parts.headers,
        body,
    )
    .await
}

async fn handle_codex(
    provider: &CodexProvider,
    body: Bytes,
    model: String,
    bypass_override: bool,
) -> Response {
    let message = match codex_message(&body, model, bypass_override) {
        Ok(message) => message,
        Err(error) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("invalid Messages request: {error}"),
            );
        }
    };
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

fn codex_message(
    body: &[u8],
    model: String,
    bypass_provider_model_override: bool,
) -> Result<MessagesRequest, serde_json::Error> {
    let mut message: MessagesRequest = serde_json::from_slice(body)?;
    message.model = Some(model);
    message.bypass_provider_model_override = bypass_provider_model_override;
    Ok(message)
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
    };

    use axum::{
        body::{Body, to_bytes},
        http::HeaderValue,
    };

    use super::*;
    use crate::routing_config::parse_config;

    #[tokio::test]
    async fn completion_hook_runs_after_stream_completion() {
        let completed = Arc::new(AtomicBool::new(false));
        let completion = Arc::clone(&completed);
        let body = Body::new(UsageSnapshotBody {
            inner: Body::from("stream"),
            completion: Some(CompletionGuard::new(move || {
                completion.store(true, Ordering::SeqCst);
            })),
        });

        assert!(!completed.load(Ordering::SeqCst));
        assert_eq!(to_bytes(body, 16).await.unwrap(), "stream");
        assert!(completed.load(Ordering::SeqCst));
    }

    #[test]
    fn startup_disable_deletes_existing_usage_file() {
        let directory =
            std::env::temp_dir().join(format!("claude-codex-proxy-{}", uuid::Uuid::new_v4()));
        let usage_path = directory.join("usage.json");
        let routing_path = directory.join("routing.json");
        fs::create_dir_all(&directory).unwrap();
        fs::write(&usage_path, b"stale").unwrap();
        fs::write(&routing_path, br#"{"models":{},"usage_file":false}"#).unwrap();
        let routing = RoutingConfig::load_from_path(routing_path).unwrap();

        crate::usage_file::UsageFileHandle::for_path(
            routing.routing().usage_file(),
            usage_path.clone(),
        );

        assert!(!usage_path.exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn queued_usage_file_updates_flush_before_assertion() {
        let directory =
            std::env::temp_dir().join(format!("claude-codex-proxy-{}", uuid::Uuid::new_v4()));
        let usage_path = directory.join("usage.json");
        fs::create_dir_all(&directory).unwrap();
        fs::write(&usage_path, b"stale").unwrap();
        let writer = crate::usage_file::UsageFileHandle::for_path(true, usage_path.clone());

        writer.set_enabled(false);
        writer.flush();

        assert!(!usage_path.exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn messages_route_preserves_request_categories() {
        let routing = ModelRouting::defaults();
        let cases = [
            (
                br#"{"model":"gpt-5.6-luna"}"#.as_slice(),
                None,
                MessagesRoute::Codex("gpt-5.6-luna".to_owned(), false),
            ),
            (
                br#"{"model":"claude-opus-5","tools":[{}]}"#.as_slice(),
                None,
                MessagesRoute::Codex("gpt-5.6-sol".to_owned(), false),
            ),
            (
                br#"{"model":"sonnet"}"#.as_slice(),
                None,
                MessagesRoute::RelayToAnthropic,
            ),
            (
                br#"{"model":"claude-sonnet-4-5-20250929","tools":[{}]}"#.as_slice(),
                Some("feature,auto-mode-classifier-2026-07-16,other"),
                MessagesRoute::RelayToAnthropic,
            ),
            (
                br#"{"model":"fable","tools":[{}]}"#.as_slice(),
                None,
                MessagesRoute::RelayToAnthropic,
            ),
        ];

        for (body, anthropic_beta, expected) in cases {
            let mut headers = HeaderMap::new();
            if let Some(anthropic_beta) = anthropic_beta {
                headers.insert("anthropic-beta", anthropic_beta.parse().unwrap());
            }
            assert_eq!(messages_route(&headers, body, &routing), expected);
        }
    }

    #[test]
    fn routing_file_mapping_controls_codex_selection() {
        let routing =
            parse_config(br#"{"models":{"sonnet":"gpt-5.4","haiku":"anthropic"}}"#).unwrap();
        let headers = HeaderMap::new();
        let cases = [
            (
                br#"{"model":"claude-opus-5","tools":[{}]}"#.as_slice(),
                MessagesRoute::RelayToAnthropic,
            ),
            (
                br#"{"model":"claude-sonnet-4","tools":[{}]}"#.as_slice(),
                MessagesRoute::Codex("gpt-5.4".to_owned(), true),
            ),
            (
                br#"{"model":"claude-haiku-4","tools":[{}]}"#.as_slice(),
                MessagesRoute::RelayToAnthropic,
            ),
        ];
        for (body, expected) in cases {
            assert_eq!(messages_route(&headers, body, &routing), expected);
        }
    }

    #[test]
    fn codex_messages_bypass_global_model_override_only_for_file_selected_models()
    -> Result<(), String> {
        let file_routing = parse_config(br#"{"models":{"sonnet":"gpt-5.4"}}"#).unwrap();
        let default_routing = ModelRouting::defaults();
        let headers = HeaderMap::new();
        let cases = [
            (
                br#"{"model":"claude-sonnet-4","tools":[{}]}"#.as_slice(),
                &file_routing,
                "gpt-5.4",
                true,
            ),
            (
                br#"{"model":"claude-sonnet-4","tools":[{}]}"#.as_slice(),
                &default_routing,
                "gpt-5.6-terra",
                false,
            ),
            (
                br#"{"model":"gpt-5.6-luna"}"#.as_slice(),
                &default_routing,
                "gpt-5.6-luna",
                false,
            ),
        ];

        for (body, routing, expected_model, expected_bypass) in cases {
            let (model, bypass) = match messages_route(&headers, body, routing) {
                MessagesRoute::Codex(model, bypass) => (model, bypass),
                MessagesRoute::RelayToAnthropic => {
                    return Err(format!("expected Codex route for {expected_model}"));
                }
            };
            let message = codex_message(body, model, bypass).unwrap();
            assert_eq!(message.model.as_deref(), Some(expected_model));
            assert_eq!(
                message.bypass_provider_model_override, expected_bypass,
                "{expected_model}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn anthropic_file_mapping_preserves_body_at_relay_boundary() {
        let path = std::env::temp_dir().join(format!(
            "claude-codex-proxy-routing-{}",
            uuid::Uuid::new_v4()
        ));
        fs::write(&path, br#"{"models":{"haiku":"anthropic"}}"#).unwrap();
        let state = AppState::new(
            Client::new(),
            Arc::new(CodexProvider::new()),
            Arc::new(Mutex::new(None)),
            RoutingConfig::load_from_path(path.clone()).unwrap(),
        );
        let input = Bytes::from_static(
            br#"{"model":"claude-haiku-4","tools":[{}],"metadata":{"user_id":"a"}}"#,
        );
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/messages")
            .body(Body::from(input.clone()))
            .unwrap();
        let received = Arc::new(Mutex::new(None));
        let captured = Arc::clone(&received);

        proxy_request_with_relay(&state, request, move |_, _, _, _, _, body| async move {
            *captured.lock().unwrap() = Some(body);
            Response::new(Body::empty())
        })
        .await;

        assert_eq!(*received.lock().unwrap(), Some(input));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn classifier_header_matches_all_raw_values() {
        let routing = ModelRouting::defaults();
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
                messages_route(&headers, body, &routing),
                MessagesRoute::RelayToAnthropic,
                "headers: {:?}",
                headers
            );
        }
    }
}
