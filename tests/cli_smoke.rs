//! Runs the built binary against a configuration directory it cannot escape.
//!
//! The isolation is passed to the child process only, so these tests exercise the environment
//! resolution the binary performs at startup without mutating this process.

use std::{
    ffi::{OsStr, OsString},
    fs,
    io::{Read, Write},
    net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream},
    os::unix::{ffi::OsStringExt, fs::PermissionsExt},
    path::PathBuf,
    process::{Child, Command, Output, Stdio},
    time::{Duration, Instant},
};

const BINARY: &str = env!("CARGO_BIN_EXE_claude-codex-proxy");
const CREDENTIALS: &str =
    r#"{"access":"fake","refresh":"fake","expires":4102444800000,"accountId":"acct-x"}"#;
const READY_TIMEOUT: Duration = Duration::from_secs(20);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const READY_POLL: Duration = Duration::from_millis(50);

#[test]
fn cli_reports_and_switches_accounts_in_an_isolated_config_dir() {
    let sandbox = Sandbox::new();
    sandbox.seed_credentials("default");
    let work = sandbox.seed_credentials("work");

    let status = sandbox.run(&["status"]);
    assert!(status.status.success(), "{status:?}");
    assert!(stdout(&status).contains("alias: default"), "{status:?}");
    assert!(
        stdout(&status).contains(&format!(
            "storage: {}",
            sandbox.config_dir().join("codex/auth.json").display()
        )),
        "{status:?}"
    );

    let accounts = sandbox.run(&["accounts"]);
    assert!(accounts.status.success(), "{accounts:?}");
    assert_eq!(stdout(&accounts), "* default\n  work\n");

    let switch = sandbox.run(&["use", "work"]);
    assert!(switch.status.success(), "{switch:?}");
    assert_eq!(
        fs::read(sandbox.config_dir().join("codex/active-account")).unwrap(),
        b"work\n"
    );

    let quiet = sandbox.run(&["status", "--quiet"]);
    assert!(quiet.status.success(), "{quiet:?}");
    assert_silent(&quiet);

    fs::remove_file(&work).unwrap();
    let quiet = sandbox.run(&["status", "--quiet"]);
    assert_eq!(quiet.status.code(), Some(1), "{quiet:?}");
    assert_silent(&quiet);

    let status = sandbox.run(&["status"]);
    assert!(!status.status.success(), "{status:?}");
    assert!(
        stderr(&status).contains(r#"account "work" has no valid credentials"#),
        "{status:?}"
    );

    for alias in ["nope", "UPPER"] {
        let switch = sandbox.run(&["use", alias]);
        assert!(!switch.status.success(), "{alias}: {switch:?}");
    }
    assert_eq!(
        fs::read(sandbox.config_dir().join("codex/active-account")).unwrap(),
        b"work\n"
    );
}

#[test]
fn account_commands_do_not_require_writable_compaction_storage() {
    let cases = [
        ("missing", false, false),
        ("blocked by file", true, false),
        ("read-only directory", false, true),
    ];
    for (name, blocked, read_only) in cases {
        let sandbox = Sandbox::new();
        sandbox.seed_credentials("default");
        sandbox.seed_credentials("work");
        let cache = sandbox
            .root
            .join("home/.cache/claude-code-proxy/codex/compactions");
        fs::create_dir_all(cache.parent().unwrap()).unwrap();
        if blocked {
            fs::write(&cache, b"not a directory").unwrap();
        }
        if read_only {
            fs::create_dir(&cache).unwrap();
            fs::set_permissions(&cache, fs::Permissions::from_mode(0o500)).unwrap();
        }
        for command in [
            &["status"][..],
            &["status", "--quiet"],
            &["accounts"],
            &["use", "work"],
            &["status"],
            &["use", "default"],
        ] {
            let output = sandbox.run(command);
            assert!(output.status.success(), "{name}, {command:?}: {output:?}");
            if command == ["status", "--quiet"] {
                assert_silent(&output);
            }
        }
        if blocked {
            assert_eq!(fs::read(&cache).unwrap(), b"not a directory", "{name}");
        } else if read_only {
            assert_eq!(fs::read_dir(&cache).unwrap().count(), 0, "{name}");
            assert_eq!(
                fs::metadata(&cache).unwrap().permissions().mode() & 0o777,
                0o500,
                "{name}"
            );
        } else {
            assert!(!cache.exists(), "{name}");
        }
    }
}

#[test]
fn routing_toggles_the_file_and_reports_the_mapping_in_effect() {
    let sandbox = Sandbox::new();
    let path = sandbox.config_dir().join("routing.json");

    let status = sandbox.run(&["routing", "status"]);
    assert!(status.status.success(), "{status:?}");
    assert_eq!(
        stdout(&status),
        "fable=anthropic opus=gpt-5.6-sol sonnet=gpt-5.6-terra haiku=gpt-5.6-luna (built-in defaults)\n"
    );
    assert!(!path.exists());

    let off = sandbox.run(&["routing", "off"]);
    assert!(off.status.success(), "{off:?}");
    assert_eq!(
        stdout(&off),
        "fable=anthropic opus=anthropic sonnet=anthropic haiku=anthropic\n"
    );

    fs::write(
        &path,
        br#"{"models":{"opus":"anthropic"},"usage_file":false}"#,
    )
    .unwrap();
    let on = sandbox.run(&["routing", "on"]);
    assert!(on.status.success(), "{on:?}");
    assert_eq!(
        stdout(&on),
        "fable=gpt-6-astra opus=gpt-5.6-sol sonnet=gpt-5.6-terra haiku=gpt-5.6-luna\n"
    );
    let document: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(document["usage_file"], serde_json::Value::Bool(false));
    assert_eq!(document["models"]["opus"], "gpt-5.6-sol");
    assert_eq!(document["models"]["fable"], "gpt-6-astra");

    fs::write(&path, b"[]").unwrap();
    let on = sandbox.run(&["routing", "on"]);
    assert!(!on.status.success(), "{on:?}");
    assert!(stderr(&on).contains("invalid routing.json"), "{on:?}");
    assert_eq!(fs::read(&path).unwrap(), b"[]");
}

/// A proxy URL the upstream Codex client rejects makes it panic while building; the quiet status
/// contract still has to hold.
#[test]
fn quiet_status_stays_silent_when_building_the_provider_panics() {
    let sandbox = Sandbox::new();
    sandbox.seed_credentials("default");

    let quiet = sandbox.run_with_env(&["status", "--quiet"], "HTTPS_PROXY", "ftp://x");

    assert_eq!(quiet.status.code(), Some(1), "{quiet:?}");
    assert_silent(&quiet);
}

/// A non-UTF-8 environment variable makes upstream configuration-directory resolution panic; the
/// quiet status contract still has to hold.
#[test]
fn quiet_status_stays_silent_when_the_environment_is_not_utf8() {
    let sandbox = Sandbox::new();
    sandbox.seed_credentials("default");

    let quiet = sandbox.run_with_env(
        &["status", "--quiet"],
        "CCP_SMOKE_INVALID",
        OsString::from_vec(vec![0xff]),
    );

    assert_eq!(quiet.status.code(), Some(1), "{quiet:?}");
    assert_silent(&quiet);
}

#[test]
fn use_repairs_a_corrupt_active_account_file() {
    let sandbox = Sandbox::new();
    sandbox.seed_credentials("default");
    sandbox.seed_credentials("work");
    let active = sandbox.config_dir().join("codex/active-account");
    fs::write(&active, b"NOT AN ALIAS\n").unwrap();

    for command in [&["status"][..], &["accounts"][..]] {
        let output = sandbox.run(command);
        assert!(!output.status.success(), "{command:?}: {output:?}");
    }

    let quiet = sandbox.run(&["status", "--quiet"]);
    assert_eq!(quiet.status.code(), Some(1), "{quiet:?}");
    assert_silent(&quiet);

    let switch = sandbox.run(&["use", "work"]);
    assert!(switch.status.success(), "{switch:?}");
    assert_eq!(fs::read(&active).unwrap(), b"work\n");

    let status = sandbox.run(&["status"]);
    assert!(status.status.success(), "{status:?}");
    assert!(stdout(&status).contains("alias: work"), "{status:?}");
}

#[test]
fn serve_names_the_live_active_account_in_credential_errors() {
    let sandbox = Sandbox::new();
    let default = sandbox.seed_credentials("default");
    let work = sandbox.seed_credentials("work");
    assert!(sandbox.run(&["use", "work"]).status.success());
    fs::remove_file(default).unwrap();
    fs::remove_file(work).unwrap();
    fs::write(
        sandbox.config_dir().join("routing.json"),
        br#"{"models":{"sonnet":"gpt-5.6-terra"}}"#,
    )
    .unwrap();
    let active = sandbox.config_dir().join("codex/active-account");

    let serve = ServeProcess::start(&sandbox);

    let (status, body) = serve.post_messages();
    assert_eq!(status, 401);
    assert_eq!(body, credential_error("work"));

    fs::write(&active, b"second\n").unwrap();
    let (status, body) = serve.post_messages();
    assert_eq!(status, 401);
    assert_eq!(body, credential_error("second"));

    fs::remove_file(&active).unwrap();
    let (status, body) = serve.post_messages();
    assert_eq!(status, 401);
    assert_eq!(body, credential_error("default"));
}

/// Renders the 401 body the proxy returns for an account without credentials.
fn credential_error(alias: &str) -> String {
    format!(
        r#"{{"type":"error","error":{{"type":"authentication_error","message":"Codex account \"{alias}\" has no valid credentials; run `claude-codex-proxy login {alias}`"}}}}"#
    )
}

/// Asserts the byte silence scripts rely on: `status --quiet` speaks only through its exit code.
fn assert_silent(output: &Output) {
    assert!(
        output.stdout.is_empty(),
        "quiet status wrote stdout: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        output.stderr.is_empty(),
        "quiet status wrote stderr: {:?}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Directory tree that stands in for every location the binary reads at startup.
struct Sandbox {
    root: PathBuf,
}

impl Sandbox {
    fn new() -> Self {
        let root =
            std::env::temp_dir().join(format!("claude-codex-proxy-smoke-{}", uuid::Uuid::new_v4()));
        for directory in ["config", "home", "run"] {
            fs::create_dir_all(root.join(directory)).unwrap();
        }
        Self { root }
    }

    fn config_dir(&self) -> PathBuf {
        self.root.join("config")
    }

    /// Builds a child invocation that resolves every path inside this sandbox.
    fn command(&self) -> Command {
        let mut command = Command::new(BINARY);
        command
            .env("CCP_CONFIG_DIR", self.config_dir())
            .env("HOME", self.root.join("home"))
            .env("XDG_RUNTIME_DIR", self.root.join("run"))
            .env_remove("RUST_LOG")
            .env_remove("XDG_CONFIG_HOME")
            .env_remove("XDG_STATE_HOME")
            .env_remove("XDG_CACHE_HOME")
            .env_remove("ANTHROPIC_BASE_URL")
            .env_remove("LISTEN_FDS")
            .env_remove("LISTEN_PID");
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command().args(args).output().unwrap()
    }

    fn run_with_env(&self, args: &[&str], key: &str, value: impl AsRef<OsStr>) -> Output {
        self.command().args(args).env(key, value).output().unwrap()
    }

    /// Writes credentials the binary accepts as a logged-in account and returns their path.
    fn seed_credentials(&self, alias: &str) -> PathBuf {
        let path = if alias == "default" {
            self.config_dir().join("codex/auth.json")
        } else {
            self.config_dir()
                .join(format!("codex/accounts/{alias}.json"))
        };
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, CREDENTIALS).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        path
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        report_cleanup_failure(
            fs::remove_dir_all(&self.root),
            &self.root.display().to_string(),
        );
    }
}

/// A `serve` child that is killed when the test that started it ends, including on panic.
struct ServeProcess {
    child: Child,
    address: SocketAddr,
}

impl ServeProcess {
    fn start(sandbox: &Sandbox) -> Self {
        let address = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, reserved_port()));
        let child = sandbox
            .command()
            .args([
                "serve",
                "--port",
                &address.port().to_string(),
                "--idle-timeout",
                "0",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut process = Self { child, address };
        process.wait_until_listening();
        process
    }

    fn wait_until_listening(&mut self) {
        let deadline = Instant::now() + READY_TIMEOUT;
        while Instant::now() < deadline {
            match self.child.try_wait().unwrap() {
                Some(status) => panic!(
                    "serve exited before it listened: {status}: {}",
                    self.drain_stderr()
                ),
                None => {
                    if TcpStream::connect_timeout(&self.address, READY_POLL).is_ok() {
                        return;
                    }
                }
            }
            std::thread::sleep(READY_POLL);
        }
        panic!(
            "serve did not listen on {} within {READY_TIMEOUT:?}",
            self.address
        );
    }

    /// Reads what the exited child left on stderr, which reaches EOF because it is gone.
    ///
    /// Only safe to call once the child has exited: a live child holds the pipe open.
    fn drain_stderr(&mut self) -> String {
        let Some(mut stderr) = self.child.stderr.take() else {
            return String::new();
        };
        let mut output = String::new();
        match stderr.read_to_string(&mut output) {
            Ok(_) => output,
            Err(error) => format!("could not read serve stderr: {error}"),
        }
    }

    /// Posts a tool-carrying Sonnet request, which routing.json sends to Codex, and returns the
    /// response status and body.
    fn post_messages(&self) -> (u16, String) {
        let body =
            r#"{"model":"claude-sonnet-4-5","tools":[{"name":"t"}],"messages":[],"max_tokens":1}"#;
        let request = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            self.address,
            body.len()
        );
        let mut stream = TcpStream::connect_timeout(&self.address, REQUEST_TIMEOUT).unwrap();
        stream.set_read_timeout(Some(REQUEST_TIMEOUT)).unwrap();
        stream.set_write_timeout(Some(REQUEST_TIMEOUT)).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();

        let (head, body) = response
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("response has no header terminator: {response:?}"));
        let status = head
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or_else(|| panic!("response has no status code: {head:?}"));
        (status, body.to_owned())
    }
}

impl Drop for ServeProcess {
    fn drop(&mut self) {
        report_cleanup_failure(self.child.kill(), "serve child process");
        report_cleanup_failure(self.child.wait().map(drop), "serve child process");
    }
}

/// Reserves a loopback port and releases it, so the child binds a port nothing else holds.
///
/// Releasing before the child binds leaves a window in which another process can take the port;
/// the child then exits at startup and `wait_until_listening` panics on the early exit.
fn reserved_port() -> u16 {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    listener.local_addr().unwrap().port()
}

/// Reports a cleanup failure without failing the test, which may already be unwinding.
fn report_cleanup_failure(result: std::io::Result<()>, subject: &str) {
    if let Err(error) = result {
        eprintln!("could not clean up {subject}: {error}");
    }
}
