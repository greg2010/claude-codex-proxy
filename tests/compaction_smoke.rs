//! Exercises native compaction through a real proxy process and a loopback Codex fixture.

use std::{
    collections::VecDeque,
    fs,
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Router,
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::post,
};
use serde_json::{Value, json};
use tokio::task::JoinHandle;

const BINARY: &str = env!("CARGO_BIN_EXE_claude-codex-proxy");
const COMPACT: &str = "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.\nYour task is to create a detailed summary of the conversation so far.";
const SESSION: &str = "compaction-smoke-session";
type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Clone)]
struct Captured {
    account: String,
    session: Option<String>,
    body: Value,
}

#[derive(Clone, Default)]
struct Upstream {
    requests: Arc<Mutex<Vec<Captured>>>,
    fail_compaction: Arc<AtomicBool>,
    /// Encrypted payloads handed out for compaction triggers, in order.
    issued: Arc<Mutex<Vec<String>>>,
    /// Statuses to answer the next replays with instead of a normal completion.
    replay_statuses: Arc<Mutex<VecDeque<u16>>>,
}

async fn upstream(
    State(state): State<Upstream>,
    headers: HeaderMap,
    bytes: Bytes,
) -> (StatusCode, [(String, String); 1], String) {
    let Ok(body) = serde_json::from_slice::<Value>(&bytes) else {
        return (
            StatusCode::BAD_REQUEST,
            [("content-type".into(), "text/plain".into())],
            "invalid fixture request".into(),
        );
    };
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    };
    let account = header("chatgpt-account-id").unwrap_or_default();
    let sequence = {
        let mut requests = state.requests.lock().expect("fixture request lock");
        requests.push(Captured {
            account: account.clone(),
            session: header("session_id"),
            body: body.clone(),
        });
        requests.len()
    };
    if native_content(&body).is_some()
        && let Some(status) = state
            .replay_statuses
            .lock()
            .expect("fixture status lock")
            .pop_front()
    {
        return (
            StatusCode::from_u16(status).expect("fixture status"),
            [("content-type".into(), "application/json".into())],
            json!({"error":{"type":"invalid_request_error","message":"fixture rejected the replay"}})
                .to_string(),
        );
    }
    let is_compaction = body["input"].as_array().is_some_and(|items| {
        items
            .last()
            .is_some_and(|item| item["type"] == "compaction_trigger")
    });
    let id = format!("response-{sequence}");
    let mut events = Vec::new();
    if is_compaction {
        if !state.fail_compaction.load(Ordering::SeqCst) {
            let encrypted = format!("opaque-{account}-{sequence}");
            state
                .issued
                .lock()
                .expect("fixture issued lock")
                .push(encrypted.clone());
            events.push(json!({"type":"response.output_item.done","output_index":0,"item":{"type":"compaction","encrypted_content":encrypted}}));
        }
    } else {
        let text = format!(
            "Portable fixture summary {sequence}: preserve the decisions and unfinished implementation work."
        );
        let item = json!({"type":"message","id":format!("message-{sequence}"),"role":"assistant","status":"completed","content":[{"type":"output_text","text":text,"annotations":[]}]});
        events.push(json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":format!("message-{sequence}"),"role":"assistant","content":[]}}));
        events.push(json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":text}));
        events.push(json!({"type":"response.output_item.done","output_index":0,"item":item}));
    }
    events.push(json!({"type":"response.completed","response":{"id":id,"status":"completed","usage":{"input_tokens":100,"output_tokens":12}}}));
    let data = events
        .into_iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect();
    (
        StatusCode::OK,
        [("content-type".into(), "text/event-stream".into())],
        data,
    )
}

struct Fixture {
    root: PathBuf,
    upstream: Upstream,
    upstream_url: String,
    upstream_task: JoinHandle<()>,
    child: Option<Child>,
    proxy_address: SocketAddr,
    client: reqwest::Client,
}

impl Fixture {
    async fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let root =
            std::env::temp_dir().join(format!("codex-compaction-smoke-{}", uuid::Uuid::new_v4()));
        for name in ["cache", "config/codex/accounts", "home", "run", "state"] {
            fs::create_dir_all(root.join(name))?;
        }
        for alias in ["my", "not_my"] {
            let auth = json!({"access":format!("fake-{alias}"),"refresh":"unused","expires":4102444800000_u64,"accountId":alias});
            fs::write(
                root.join(format!("config/codex/accounts/{alias}.json")),
                auth.to_string(),
            )?;
        }
        fs::write(root.join("config/codex/active-account"), "my\n")?;
        fs::write(
            root.join("config/routing.json"),
            r#"{"models":{"opus":"gpt-5.6-sol","sonnet":"gpt-5.6-terra"},"usage_file":false}"#,
        )?;
        let upstream = Upstream::default();
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let upstream_url = format!("http://{}/responses", listener.local_addr()?);
        let app = Router::new()
            .route("/responses", post(crate::upstream))
            .with_state(upstream.clone());
        let upstream_task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("fixture server failed: {error}");
            }
        });
        // The port is free between this drop and the child's bind; a squatter in that window
        // makes `start` succeed against a foreign server, which the first request then exposes.
        let reservation = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let proxy_address = reservation.local_addr()?;
        drop(reservation);
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(15))
            .build()?;
        let mut fixture = Self {
            root,
            upstream,
            upstream_url,
            upstream_task,
            child: None,
            proxy_address,
            client,
        };
        fixture.start().await?;
        Ok(fixture)
    }

    fn command(&self) -> Command {
        let mut command = Command::new(BINARY);
        command
            .env_clear()
            .env("HOME", self.root.join("home"))
            .env("CCP_CONFIG_DIR", self.root.join("config"))
            .env("XDG_STATE_HOME", self.root.join("state"))
            .env("XDG_CACHE_HOME", self.root.join("cache"))
            .env("XDG_RUNTIME_DIR", self.root.join("run"))
            .env("CCP_CODEX_BASE_URL", &self.upstream_url)
            .env("CCP_CODEX_TRANSPORT", "http")
            .env("CCP_CODEX_PREVIOUS_RESPONSE_ID", "0")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        command
    }

    async fn start(&mut self) -> TestResult {
        let child = self
            .command()
            .args([
                "serve",
                "--port",
                &self.proxy_address.port().to_string(),
                "--idle-timeout",
                "0",
            ])
            .spawn()?;
        self.child = Some(child);
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if let Some(status) = self.child.as_mut().expect("started child").try_wait()? {
                return Err(format!("proxy exited before startup: {status}").into());
            }
            if TcpStream::connect_timeout(&self.proxy_address, Duration::from_millis(30)).is_ok() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err("proxy startup timed out".into());
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    fn stop(&mut self) -> TestResult {
        if let Some(mut child) = self.child.take() {
            if child.try_wait()?.is_none() {
                child.kill()?;
            }
            child.wait()?;
        }
        Ok(())
    }

    fn use_account(&self, alias: &str) -> TestResult {
        let status = self.command().args(["use", alias]).status()?;
        assert!(status.success(), "account switch failed: {alias}");
        Ok(())
    }

    /// Sends one Messages request and returns the proxy's status with the response text.
    async fn request_status(
        &self,
        body: Value,
        session: Option<&str>,
        agent: Option<&str>,
        parent: Option<&str>,
    ) -> Result<(StatusCode, String), Box<dyn std::error::Error>> {
        let mut request = self
            .client
            .post(format!(
                "http://{}/v1/messages?beta=true",
                self.proxy_address
            ))
            .header("content-type", "application/json")
            .body(body.to_string());
        for (name, value) in [
            ("x-claude-code-session-id", session),
            ("x-claude-code-agent-id", agent),
            ("x-claude-code-parent-agent-id", parent),
        ] {
            if let Some(value) = value {
                request = request.header(name, value);
            }
        }
        let response = request.send().await?;
        let status = response.status();
        let bytes = response.text().await?;
        if !status.is_success() {
            return Ok((status, bytes));
        }
        let value: Value = serde_json::from_str(&bytes)?;
        let text = value["content"]
            .as_array()
            .ok_or("missing message content")?
            .iter()
            .filter_map(|block| block["text"].as_str())
            .collect();
        Ok((status, text))
    }

    /// Sends one Messages request that must succeed and returns the response text.
    async fn request(
        &self,
        body: Value,
        session: Option<&str>,
        agent: Option<&str>,
        parent: Option<&str>,
    ) -> Result<String, Box<dyn std::error::Error>> {
        let (status, text) = self.request_status(body, session, agent, parent).await?;
        assert!(status.is_success(), "proxy returned {status}: {text}");
        Ok(text)
    }

    fn last(&self) -> Captured {
        self.upstream
            .requests
            .lock()
            .expect("fixture lock")
            .last()
            .expect("captured request")
            .clone()
    }

    fn request_count(&self) -> usize {
        self.upstream.requests.lock().expect("fixture lock").len()
    }

    /// The encrypted payload the fixture issued for the most recent compaction trigger.
    fn last_issued(&self) -> String {
        self.upstream
            .issued
            .lock()
            .expect("fixture issued lock")
            .last()
            .expect("issued compaction")
            .clone()
    }

    fn reject_next_replay(&self, status: u16) {
        self.upstream
            .replay_statuses
            .lock()
            .expect("fixture status lock")
            .push_back(status);
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if let Err(error) = self.stop() {
            eprintln!("failed to stop proxy test process: {error}");
        }
        self.upstream_task.abort();
        if let Err(error) = fs::remove_dir_all(&self.root) {
            eprintln!(
                "failed to remove compaction fixture {}: {error}",
                self.root.display()
            );
        }
    }
}

fn compact_body(model: &str) -> Value {
    json!({"model":model,"max_tokens":256,"system":"Current coding instructions.","messages":[{"role":"user","content":"Remember the old design decision."},{"role":"assistant","content":"The old plan uses a bounded cache."},{"role":"user","content":COMPACT}]})
}

fn next_body(model: &str, summary: &str) -> Value {
    json!({"model":model,"max_tokens":256,"system":"Current coding instructions.","tools":[{"name":"Read","description":"Read a file","input_schema":{"type":"object","properties":{}}}],"messages":[{"role":"user","content":format!("This session is being continued from a previous conversation.\nSummary:\n{summary}")},{"role":"user","content":"Continue implementation."}]})
}

/// The encrypted payload of the compaction item an upstream request carries, if any.
fn native_content(body: &Value) -> Option<String> {
    body["input"].as_array()?.iter().find_map(|item| {
        (item["type"] == "compaction")
            .then(|| item["encrypted_content"].as_str().map(str::to_owned))
            .flatten()
    })
}

#[tokio::test]
async fn native_checkpoint_survives_restart_and_account_model_switches() -> TestResult {
    let mut fixture = Fixture::new().await?;
    let summary = fixture
        .request(compact_body("claude-opus-5"), Some(SESSION), None, None)
        .await?;
    let checkpoint = fixture.last_issued();
    let requests = fixture
        .upstream
        .requests
        .lock()
        .expect("fixture lock")
        .clone();
    assert_eq!(requests.len(), 2, "native compaction plus portable summary");
    assert_eq!(requests[0].body["model"], "gpt-5.6-sol");
    assert_eq!(
        requests[0].body["input"]
            .as_array()
            .expect("input")
            .last()
            .expect("last input")["type"],
        "compaction_trigger"
    );
    assert!(!requests[0].body.to_string().contains(COMPACT));
    assert!(
        native_content(&requests[1].body).is_none(),
        "portable summary must stay usable independently"
    );
    assert!(
        fixture
            .root
            .join("cache/claude-code-proxy/codex/compactions")
            .is_dir()
    );
    for stale in ["config/codex/compactions", "state/claude-code-proxy/codex"] {
        assert!(!fixture.root.join(stale).exists(), "{stale}");
    }
    fixture.stop()?;
    fixture.start().await?;
    for (account, model, expected_native) in [
        ("my", "claude-opus-5", true),
        ("not_my", "claude-opus-5", false),
        ("my", "claude-sonnet-5", false),
        ("my", "claude-opus-5", true),
    ] {
        fixture.use_account(account)?;
        fixture
            .request(next_body(model, &summary), Some(SESSION), None, None)
            .await?;
        let last = fixture.last();
        assert_eq!(last.account, account);
        assert_eq!(last.session.as_deref(), Some(SESSION));
        assert!(last.body["prompt_cache_key"].is_string());
        assert_eq!(
            native_content(&last.body).as_deref(),
            expected_native.then_some(checkpoint.as_str()),
            "account={account}, model={model}"
        );
        assert!(last.body.to_string().contains("Continue implementation."));
        assert!(
            last.body
                .to_string()
                .contains("Current coding instructions.")
        );
    }
    let replacement = json!({"access":"fake-replacement","refresh":"unused","expires":4102444800000_u64,"accountId":"replacement"});
    fs::write(
        fixture.root.join("config/codex/accounts/my.json"),
        replacement.to_string(),
    )?;
    fixture
        .request(
            next_body("claude-opus-5", &summary),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert_eq!(fixture.last().account, "replacement");
    assert!(
        native_content(&fixture.last().body).is_none(),
        "re-login to the same alias must not reuse a different account's checkpoint"
    );
    Ok(())
}

#[tokio::test]
async fn main_and_subagents_only_replay_their_own_checkpoints() -> TestResult {
    let fixture = Fixture::new().await?;
    let summary = fixture
        .request(
            compact_body("claude-opus-5"),
            Some(SESSION),
            Some("child-a"),
            Some("parent-a"),
        )
        .await?;
    let child = fixture.last_issued();
    for (session, agent, parent, expected) in [
        (Some(SESSION), None, None, false),
        (Some(SESSION), Some("child-b"), Some("parent-a"), false),
        (
            Some("other-session"),
            Some("child-a"),
            Some("parent-a"),
            false,
        ),
        (Some(SESSION), Some("child-a"), Some("parent-a"), true),
        (
            Some(SESSION),
            Some("child-a"),
            Some("different-parent"),
            true,
        ),
        (None, None, None, false),
        (Some(SESSION), None, Some("parent-a"), false),
    ] {
        fixture
            .request(next_body("claude-opus-5", &summary), session, agent, parent)
            .await?;
        let last = fixture.last();
        let context = format!("session={session:?}, agent={agent:?}, parent={parent:?}");
        assert_eq!(
            native_content(&last.body).as_deref(),
            expected.then_some(child.as_str()),
            "{context}"
        );
        let identified = match (session, agent, parent) {
            (Some(session), Some(_), _) | (Some(session), None, None) => Some(session),
            _ => None,
        };
        assert_eq!(last.session.as_deref(), identified, "{context}");
    }
    let main_summary = fixture
        .request(compact_body("claude-opus-5"), Some(SESSION), None, None)
        .await?;
    let main = fixture.last_issued();
    assert_ne!(main, child);
    for (text, agent, parent, expected) in [
        (
            summary.as_str(),
            Some("child-a"),
            Some("parent-a"),
            Some(child.as_str()),
        ),
        (main_summary.as_str(), None, None, Some(main.as_str())),
        (
            main_summary.as_str(),
            Some("child-a"),
            Some("parent-a"),
            None,
        ),
        (summary.as_str(), None, None, None),
    ] {
        fixture
            .request(
                next_body("claude-opus-5", text),
                Some(SESSION),
                agent,
                parent,
            )
            .await?;
        assert_eq!(
            native_content(&fixture.last().body).as_deref(),
            expected,
            "agent={agent:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn failed_native_compaction_still_returns_a_portable_summary() -> TestResult {
    let fixture = Fixture::new().await?;
    fixture
        .upstream
        .fail_compaction
        .store(true, Ordering::SeqCst);
    let summary = fixture
        .request(compact_body("claude-opus-5"), Some(SESSION), None, None)
        .await?;
    assert!(summary.contains("Portable fixture summary"));
    fixture
        .request(
            next_body("claude-opus-5", &summary),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert!(native_content(&fixture.last().body).is_none());
    Ok(())
}

#[tokio::test]
async fn rejected_replays_drop_the_checkpoint_but_transient_failures_keep_it() -> TestResult {
    let fixture = Fixture::new().await?;
    let summary = fixture
        .request(compact_body("claude-opus-5"), Some(SESSION), None, None)
        .await?;
    let checkpoint = fixture.last_issued();

    fixture.reject_next_replay(400);
    let (status, body) = fixture
        .request_status(
            next_body("claude-opus-5", &summary),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert!(status.is_client_error(), "{status}: {body}");
    assert_eq!(
        native_content(&fixture.last().body).as_deref(),
        Some(checkpoint.as_str())
    );
    fixture
        .request(
            next_body("claude-opus-5", &summary),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert!(
        native_content(&fixture.last().body).is_none(),
        "a replay the upstream rejects drops its checkpoint"
    );

    let rebuilt = fixture
        .request(compact_body("claude-opus-5"), Some(SESSION), None, None)
        .await?;
    let checkpoint = fixture.last_issued();
    fixture.reject_next_replay(429);
    let before = fixture.request_count();
    fixture
        .request(
            next_body("claude-opus-5", &rebuilt),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert!(
        fixture.request_count() >= before + 2,
        "the proxy retries a rate-limited replay"
    );
    fixture
        .request(
            next_body("claude-opus-5", &rebuilt),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert_eq!(
        native_content(&fixture.last().body).as_deref(),
        Some(checkpoint.as_str()),
        "a transient failure keeps the checkpoint"
    );
    Ok(())
}

#[tokio::test]
async fn degrades_to_the_portable_summary_when_state_is_missing_or_foreign() -> TestResult {
    let fixture = Fixture::new().await?;
    let cache = fixture
        .root
        .join("cache/claude-code-proxy/codex/compactions");
    let summary = fixture
        .request(compact_body("claude-opus-5"), Some(SESSION), None, None)
        .await?;
    let checkpoint = fixture.last_issued();
    assert!(cache.is_dir());

    // Turns taken elsewhere, for example while routed to Anthropic, only append to the
    // conversation; the summary anchor still opens the checkpoint when routing returns.
    let continued = json!({"model":"claude-opus-5","max_tokens":256,"system":"Current coding instructions.","tools":[{"name":"Read","description":"Read a file","input_schema":{"type":"object","properties":{}}}],"messages":[{"role":"user","content":format!("This session is being continued from a previous conversation.\nSummary:\n{summary}")},{"role":"user","content":"Continue implementation."},{"role":"assistant","content":"Working on it."},{"role":"user","content":"Status?"}]});
    fixture
        .request(continued, Some(SESSION), None, None)
        .await?;
    assert_eq!(
        native_content(&fixture.last().body).as_deref(),
        Some(checkpoint.as_str())
    );
    assert!(fixture.last().body.to_string().contains("Status?"));

    // A summary written by another provider matches no checkpoint and is used as is.
    let foreign =
        "Summary produced elsewhere: the design uses a bounded cache and remains unfinished.";
    fixture
        .request(
            next_body("claude-opus-5", foreign),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert!(native_content(&fixture.last().body).is_none());
    assert!(fixture.last().body.to_string().contains(foreign));

    // Losing the cache directory costs native replay only, and the next compaction rebuilds it.
    fs::remove_dir_all(&cache)?;
    fixture
        .request(
            next_body("claude-opus-5", &summary),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert!(native_content(&fixture.last().body).is_none());
    let rebuilt = fixture
        .request(compact_body("claude-opus-5"), Some(SESSION), None, None)
        .await?;
    let rebuilt_checkpoint = fixture.last_issued();
    assert_ne!(rebuilt_checkpoint, checkpoint);
    assert!(cache.is_dir());
    fixture
        .request(
            next_body("claude-opus-5", &rebuilt),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert_eq!(
        native_content(&fixture.last().body).as_deref(),
        Some(rebuilt_checkpoint.as_str())
    );

    // An unusable cache path never fails a request in either direction.
    fs::remove_dir_all(&cache)?;
    fs::write(&cache, b"not a directory")?;
    let blocked = fixture
        .request(compact_body("claude-opus-5"), Some(SESSION), None, None)
        .await?;
    assert!(blocked.contains("Portable fixture summary"));
    fixture
        .request(
            next_body("claude-opus-5", &blocked),
            Some(SESSION),
            None,
            None,
        )
        .await?;
    assert!(native_content(&fixture.last().body).is_none());
    assert_eq!(fs::read(&cache)?, b"not a directory");
    Ok(())
}
