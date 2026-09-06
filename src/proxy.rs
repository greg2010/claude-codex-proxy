use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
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
    accounts::{AccountManager, SelectedAccount},
    file_watch::SharedWatchedFile,
    relay::{apply_rate_limit_headers, relay},
    routing_config::{ModelRouting, RoutingConfig},
    usage_file::UsageFileHandle,
};

const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
const AUTO_MODE_CLASSIFIER: &[u8] = b"auto-mode-classifier";

#[derive(Clone)]
pub(crate) struct AppState {
    relay_client: Client,
    accounts: Arc<AccountManager>,
    rate_limits: Arc<Mutex<Option<HeaderMap>>>,
    routing: Arc<SharedWatchedFile<ModelRouting>>,
    usage_file: Arc<UsageFileHandle>,
}

impl AppState {
    pub(crate) fn new(
        relay_client: Client,
        accounts: Arc<AccountManager>,
        rate_limits: Arc<Mutex<Option<HeaderMap>>>,
        routing: RoutingConfig,
    ) -> Self {
        Self::with_usage_file(
            relay_client,
            accounts,
            rate_limits,
            routing,
            UsageFileHandle::new,
        )
    }

    /// Builds the state a test drives, with the sidecar confined to `usage_path`.
    ///
    /// The routing configuration still decides whether the sidecar is enabled, so a test observes
    /// the same startup reconciliation the served state performs.
    #[cfg(test)]
    pub(crate) fn for_test(
        accounts: Arc<AccountManager>,
        routing: RoutingConfig,
        usage_path: std::path::PathBuf,
    ) -> Self {
        Self::with_usage_file(
            Client::new(),
            accounts,
            Arc::new(Mutex::new(None)),
            routing,
            |enabled| UsageFileHandle::for_path(enabled, usage_path),
        )
    }

    /// Starts the sidecar writer with the setting the routing configuration carries.
    ///
    /// The handle is built by the caller because a test confines the sidecar to its own path while
    /// the served state uses the configured runtime directory.
    fn with_usage_file(
        relay_client: Client,
        accounts: Arc<AccountManager>,
        rate_limits: Arc<Mutex<Option<HeaderMap>>>,
        routing: RoutingConfig,
        usage_file: impl FnOnce(bool) -> UsageFileHandle,
    ) -> Self {
        let usage_file = usage_file(routing.value().usage_file());
        Self {
            relay_client,
            accounts,
            rate_limits,
            routing: Arc::new(SharedWatchedFile::new(routing)),
            usage_file: Arc::new(usage_file),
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

fn request_routing(state: &AppState) -> ModelRouting {
    let reload = state.routing.reload();
    // `reload` holds no routing lock once it returns, so recording the transition, and the
    // sidecar deletion a disable triggers on the writer thread, never run under that lock.
    if let Some(sequence) = reload.installed() {
        state
            .usage_file
            .set_enabled(sequence, reload.value().usage_file());
    }
    reload.into_value()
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

fn write_usage_snapshot_on_completion(
    state: &AppState,
    response: Response,
    selected: SelectedAccount,
) -> Response {
    let (parts, body) = response.into_parts();
    Response::from_parts(
        parts,
        Body::new(UsageSnapshotBody {
            inner: body,
            completion: Some(CompletionGuard::new({
                let usage_file = Arc::clone(&state.usage_file);
                move || {
                    usage_file.refresh_snapshot(selected.alias(), Arc::clone(selected.provider()))
                }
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
            let selected = state.accounts.resolve_selected();
            let status = match selected.provider().auth_status() {
                Ok(status) => status,
                Err(error) => {
                    error!(alias = %selected.alias().as_str(), %error, "could not read Codex credentials");
                    None
                }
            };
            if status.is_none() {
                return json_error(
                    StatusCode::UNAUTHORIZED,
                    "authentication_error",
                    format!(
                        "Codex account \"{}\" has no valid credentials; run `claude-codex-proxy login {}`",
                        selected.alias().as_str(),
                        selected.alias().as_str()
                    ),
                );
            }
            info!(codex_model = %model, "routing Messages request to Codex");
            let mut response =
                handle_codex(selected.provider(), body, model, bypass_override).await;
            state
                .usage_file
                .capture_snapshot(selected.alias(), selected.provider());
            apply_rate_limit_headers(&state.rate_limits, &mut response);
            return write_usage_snapshot_on_completion(state, response, selected);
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
    use crate::{
        accounts::test_default_auth_file, routing_config::parse_config, test_support::test_dir,
    };

    fn test_accounts(config_dir: &std::path::Path) -> Arc<AccountManager> {
        Arc::new(
            AccountManager::load(config_dir.to_path_buf())
                .unwrap()
                .with_default_auth_file(test_default_auth_file(config_dir)),
        )
    }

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
        let directory = test_dir();
        let usage_path = directory.join("usage.json");
        let routing_path = directory.join("routing.json");
        fs::write(&usage_path, b"stale").unwrap();
        fs::write(&routing_path, br#"{"models":{},"usage_file":false}"#).unwrap();
        let routing = RoutingConfig::load_from_path(routing_path).unwrap();

        AppState::for_test(test_accounts(&directory), routing, usage_path.clone());

        assert!(!usage_path.exists());
    }

    #[test]
    fn queued_usage_file_updates_flush_before_assertion() {
        let directory = test_dir();
        let usage_path = directory.join("usage.json");
        fs::write(&usage_path, b"stale").unwrap();
        let writer = UsageFileHandle::for_path(true, usage_path.clone());

        writer.set_enabled(1, false);
        writer.flush();

        assert!(!usage_path.exists());
    }

    #[test]
    fn routing_reload_disables_the_sidecar_without_holding_the_routing_lock() {
        let directory = test_dir();
        let usage_path = directory.join("usage.json");
        let routing_path = directory.join("routing.json");
        fs::write(&routing_path, br#"{"models":{},"usage_file":true}"#).unwrap();
        let state = AppState::for_test(
            test_accounts(&directory.join("config")),
            RoutingConfig::load_from_path(routing_path.clone()).unwrap(),
            usage_path.clone(),
        );
        state.usage_file.record_snapshot(
            &crate::accounts::AccountAlias::default_account(),
            claude_code_proxy::providers::codex::RateLimitSnapshot {
                allowed: Some(true),
                limit_reached: None,
                primary: None,
                secondary: None,
                has_credits: None,
                unlimited: None,
                balance: None,
                captured_at: 1,
            },
        );
        state.usage_file.flush();
        assert!(usage_path.exists());

        fs::write(&routing_path, br#"{"models":{},"usage_file":false}"#).unwrap();
        let routing = request_routing(&state);
        state.usage_file.flush();

        assert!(!routing.usage_file());
        assert!(!usage_path.exists());
        assert!(state.routing.snapshot().value().comes_from_file());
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
                MessagesRoute::Codex("gpt-6-astra".to_owned(), false),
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
        let directory = test_dir();
        let path = directory.join("routing.json");
        fs::write(&path, br#"{"models":{"haiku":"anthropic"}}"#).unwrap();
        let state = AppState::for_test(
            test_accounts(&directory.join("config")),
            RoutingConfig::load_from_path(path.clone()).unwrap(),
            directory.join("usage.json"),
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
    }

    #[tokio::test]
    async fn relayed_requests_resolve_no_codex_account() {
        let root = test_dir();
        let routing_path = root.join("routing.json");
        fs::write(&routing_path, br#"{"models":{"haiku":"anthropic"}}"#).unwrap();
        fs::create_dir_all(root.join("codex")).unwrap();
        fs::write(root.join("codex/active-account"), b"work\n").unwrap();
        let accounts = test_accounts(&root);
        let state = AppState::for_test(
            Arc::clone(&accounts),
            RoutingConfig::load_from_path(routing_path).unwrap(),
            root.join("usage.json"),
        );
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/messages")
            .body(Body::from(r#"{"model":"claude-haiku-4","tools":[{}]}"#))
            .unwrap();
        let relayed = Arc::new(AtomicBool::new(false));
        let relaying = Arc::clone(&relayed);

        assert_eq!(accounts.cached_provider_count(), 0);
        proxy_request_with_relay(&state, request, move |_, _, _, _, _, _| async move {
            relaying.store(true, Ordering::SeqCst);
            Response::new(Body::empty())
        })
        .await;

        assert!(relayed.load(Ordering::SeqCst));
        // Resolving an account always caches its provider, so an empty cache is proof that the
        // relay path read neither the active selection nor any credential.
        assert_eq!(accounts.cached_provider_count(), 0);
    }

    #[tokio::test]
    async fn completion_usage_is_attributed_to_the_alias_bound_at_request_time() {
        let root = test_dir();
        fs::create_dir_all(root.join("codex/accounts")).unwrap();
        fs::write(
            root.join("codex/accounts/work.json"),
            br#"{"access":"a","refresh":"r","expires":4102444800000,"accountId":"acc"}"#,
        )
        .unwrap();
        let active = root.join("codex/active-account");
        fs::write(&active, b"work\n").unwrap();
        let routing_path = root.join("routing.json");
        fs::write(&routing_path, br#"{"models":{}}"#).unwrap();
        let state = AppState::for_test(
            test_accounts(&root),
            RoutingConfig::load_from_path(routing_path).unwrap(),
            root.join("usage.json"),
        );
        // The Codex route accepts this body and the Messages schema rejects it, so the request
        // reaches the completion guard without contacting an upstream service.
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/messages")
            .body(Body::from(r#"{"model":"gpt-5.6-luna","messages":5}"#))
            .unwrap();

        let response = proxy_request_with_relay(&state, request, |_, _, _, _, _, _| async {
            Response::new(Body::empty())
        })
        .await;

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(state.usage_file.refreshed_aliases().is_empty());

        // The watched file observes this switch, so an attribution that resolved the alias at
        // completion would record the new account.
        fs::write(&active, b"later-account\n").unwrap();
        to_bytes(response.into_body(), 4096).await.unwrap();

        assert_eq!(state.usage_file.refreshed_aliases(), ["work"]);
    }

    #[tokio::test]
    async fn credential_less_codex_route_returns_the_exact_401_body() {
        let root = test_dir();
        fs::create_dir_all(root.join("codex")).unwrap();
        fs::write(root.join("codex/active-account"), b"work\n").unwrap();
        let routing_path = root.join("routing.json");
        fs::write(&routing_path, br#"{"models":{}}"#).unwrap();
        let state = AppState::for_test(
            test_accounts(&root),
            RoutingConfig::load_from_path(routing_path).unwrap(),
            root.join("usage.json"),
        );
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/messages")
            .body(Body::from(r#"{"model":"gpt-5.6-luna"}"#))
            .unwrap();

        let response = proxy_request_with_relay(&state, request, |_, _, _, _, _, _| async {
            Response::new(Body::empty())
        })
        .await;

        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            response.headers().get("content-type").unwrap(),
            "application/json"
        );
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(
            body.as_ref(),
            br#"{"type":"error","error":{"type":"authentication_error","message":"Codex account \"work\" has no valid credentials; run `claude-codex-proxy login work`"}}"#
        );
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
