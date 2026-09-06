mod accounts;
mod file_watch;
mod idle;
mod private_file;
mod proxy;
mod relay;
mod routing_config;
#[cfg(test)]
mod test_support;
mod usage_file;

use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{Router, middleware};
use clap::{Parser, Subcommand};
use claude_code_proxy::{paths::config_dir, providers::codex::CodexAuthStatus};
use listenfd::ListenFd;
use reqwest::Client;
use tower_http::trace::TraceLayer;
use tracing::{info, warn};

use crate::{
    accounts::{AccountAlias, AccountManager},
    idle::{IdleTracker, shutdown_signal, track_idle},
    proxy::{AppState, proxy_request},
    routing_config::RoutingTable,
};

#[derive(Parser)]
#[command(about = "Local Anthropic relay that replaces Claude models with GPT models via Codex")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Start the local proxy.
    Serve {
        #[arg(long, default_value_t = 8787)]
        port: u16,
        /// Seconds with no requests before the process exits; 0 disables.
        #[arg(long, default_value_t = 900)]
        idle_timeout: u64,
    },
    /// Sign in to Codex using the upstream PKCE flow.
    Login {
        /// Account to sign in; defaults to `default`.
        #[arg(value_name = "ALIAS", conflicts_with = "active")]
        alias: Option<String>,
        /// Sign in to the account currently selected.
        #[arg(long)]
        active: bool,
    },
    /// Select the active Codex account.
    Use {
        /// Account to make active.
        alias: String,
    },
    /// List configured Codex accounts.
    Accounts,
    /// Show active account status.
    Status {
        #[arg(long)]
        quiet: bool,
    },
    /// Switch every Claude family between Codex and Anthropic.
    Routing {
        #[command(subcommand)]
        action: RoutingAction,
    },
}

#[derive(Subcommand)]
enum RoutingAction {
    /// Route opus, sonnet, and haiku to their built-in Codex models.
    On,
    /// Relay every family to Anthropic.
    Off,
    /// Print the mapping in effect.
    Status,
}

fn main() -> anyhow::Result<()> {
    let command = Cli::parse().command.unwrap_or(Command::Serve {
        port: 8787,
        idle_timeout: 900,
    });
    if logs_to_stderr(&command) {
        // Warnings are the only report of a corrupt credential file, a rejected configuration
        // reload, or a failed sidecar write, and the service runs without `RUST_LOG` set.
        tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::builder()
                    .with_default_directive(tracing_subscriber::filter::LevelFilter::WARN.into())
                    .from_env_lossy(),
            )
            .init();
    }

    // Resolving the configuration directory reads the environment, which panics on a non-UTF-8
    // variable, so each arm resolves it where its own panic policy applies: the quiet arm inside
    // the guarded closure, every other arm where a panic is reported as usual.
    match command {
        Command::Login { alias, active } => {
            let parsed_alias = (!active)
                .then(|| {
                    alias
                        .as_deref()
                        .map_or_else(|| Ok(AccountAlias::default_account()), AccountAlias::new)
                })
                .transpose()?;
            let (manager, alias) = login_target(parsed_alias, config_dir())?;
            manager.provider_for(&alias).login()
        }
        Command::Use { alias } => {
            let alias = AccountAlias::new(&alias)?;
            AccountManager::without_selection(config_dir()).use_alias(&alias)
        }
        Command::Accounts => {
            let manager = AccountManager::load(config_dir())?;
            let listing = manager.accounts()?;
            for alias in listing.aliases {
                let status = match manager.auth_status_for(&alias) {
                    Ok(status) => status,
                    Err(error) => {
                        warn!(alias = %alias.as_str(), %error, "could not inspect account credentials");
                        None
                    }
                };
                println!(
                    "{}",
                    account_line(&alias, &listing.active, status.is_some())
                );
            }
            Ok(())
        }
        Command::Status { quiet } => {
            if quiet {
                if !quiet_status(|| AccountManager::load(config_dir())) {
                    std::process::exit(1);
                }
                return Ok(());
            }
            let (alias, status) = status_result(&AccountManager::load(config_dir())?)?;
            report_status(&alias, status.as_ref())
        }
        Command::Routing { action } => {
            let path = routing_config::path(&config_dir());
            let table = match action {
                RoutingAction::On => Some(RoutingTable::Gpt),
                RoutingAction::Off => Some(RoutingTable::Anthropic),
                RoutingAction::Status => None,
            };
            if let Some(table) = table {
                routing_config::write_table(&path, table)?;
            }
            println!("{}", routing_config::describe(&path)?);
            Ok(())
        }
        Command::Serve { port, idle_timeout } => {
            let manager = AccountManager::load(config_dir())?;
            // Serving is the only command that may hold a tokio runtime: the upstream PKCE login
            // flow builds a nested `reqwest::blocking` runtime, which panics inside an ambient one.
            // Keeping the runtime local to this arm leaves login, use, accounts, and status free of
            // it, so `main` must stay free of `#[tokio::main]`.
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            runtime.block_on(serve(
                port,
                Duration::from_secs(idle_timeout),
                Arc::new(manager),
            ))
        }
    }
}

/// Reports whether a command may emit log output.
///
/// `status --quiet` communicates only through its exit code, so no subscriber is installed for
/// it and `RUST_LOG` cannot make traced warnings escape to stderr.
fn logs_to_stderr(command: &Command) -> bool {
    !matches!(command, Command::Status { quiet: true })
}

/// Renders one `accounts` listing line.
fn account_line(alias: &AccountAlias, active: &AccountAlias, logged_in: bool) -> String {
    format!(
        "{}{}{}",
        if alias == active { "* " } else { "  " },
        alias.as_str(),
        if logged_in { "" } else { " (not logged in)" }
    )
}

/// Resolves the account a `login` invocation targets, with the manager owning its store.
///
/// A named alias identifies its own credential file, so it is resolved without reading the
/// active-account file: `login <alias>` and `use <alias>` are the commands that repair a corrupt
/// selection, and neither may be blocked by one. `login --active` has to read it and fails when
/// it is malformed.
fn login_target(
    alias: Option<AccountAlias>,
    config_dir: std::path::PathBuf,
) -> anyhow::Result<(AccountManager, AccountAlias)> {
    match alias {
        Some(alias) => Ok((AccountManager::without_selection(config_dir), alias)),
        None => {
            let manager = AccountManager::load(config_dir)?;
            let alias = manager.active_alias();
            Ok((manager, alias))
        }
    }
}

/// Returns the active alias and its credential status, failing when the store cannot be read.
fn status_result(
    manager: &AccountManager,
) -> anyhow::Result<(AccountAlias, Option<CodexAuthStatus>)> {
    let alias = manager.active_alias();
    let status = manager.auth_status_for(&alias)?;
    Ok((alias, status))
}

/// Prints the human-readable status of `alias` and fails when it has no credentials.
fn report_status(alias: &AccountAlias, status: Option<&CodexAuthStatus>) -> anyhow::Result<()> {
    println!("alias: {}", alias.as_str());
    let Some(status) = status else {
        anyhow::bail!("account {:?} has no valid credentials", alias.as_str());
    };
    if let Some(account_id) = &status.account_id {
        println!("account_id: {account_id}");
    }
    println!("expires: {}", status.expires);
    println!("storage: {}", status.storage);
    Ok(())
}

/// Evaluates `status --quiet` with the fork's own stderr mirroring and panic output suppressed.
///
/// Skipping the tracing subscriber is not enough: the fork's logger mirrors warnings to stderr
/// regardless, and building a Codex provider can warn about the native certificate store. The
/// guard therefore covers every account and provider access the command performs.
///
/// The upstream Codex HTTP client panics rather than reporting a broken proxy environment, which
/// would leave the command writing a panic message and exiting 101. A caught panic is reported as
/// a missing credential instead, keeping the exit-code-only contract callers script against. Only
/// the quiet path silences panics; every other command keeps reporting them.
fn quiet_status(load: impl FnOnce() -> anyhow::Result<AccountManager>) -> bool {
    let _guard = claude_code_proxy::logging::suppress_stderr();
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    // Nothing observed after the unwind was borrowed across it: `load` is consumed and the manager
    // it builds is dropped inside the caught scope.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        load().and_then(|manager| status_result(&manager))
    }));
    std::panic::set_hook(previous_hook);
    matches!(result, Ok(Ok((_, Some(_)))))
}

async fn serve(
    port: u16,
    idle_timeout: Duration,
    accounts: Arc<AccountManager>,
) -> anyhow::Result<()> {
    // Constructing the active account's provider before the listener binds keeps a broken proxy
    // environment failing at startup: the upstream Codex HTTP client panics rather than reporting
    // such an environment. A later switch to an alias whose provider does not exist yet can still
    // panic in a request task.
    accounts.resolve_selected();
    // Default features are disabled so this client cannot transparently decompress
    // a relay response while retaining its original Content-Encoding header.
    let relay_client = Client::builder().build()?;
    let state = AppState::new(
        relay_client,
        accounts,
        Arc::new(Mutex::new(None)),
        routing_config::load()?,
    );
    let idle = IdleTracker::new();
    let app = Router::new()
        .fallback(proxy_request)
        .with_state(state)
        .layer(middleware::from_fn_with_state(idle.clone(), track_idle))
        .layer(TraceLayer::new_for_http());
    let listener = match ListenFd::from_env().take_tcp_listener(0)? {
        Some(listener) => {
            listener.set_nonblocking(true)?;
            info!("using socket-activated listener");
            tokio::net::TcpListener::from_std(listener)?
        }
        None => tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], port))).await?,
    };
    info!(addr = %listener.local_addr()?, "listening on loopback only");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(idle, idle_timeout))
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_defaults_to_serve() {
        let cli = Cli::try_parse_from(["claude-codex-proxy"]).unwrap();
        assert!(cli.command.is_none());
    }

    #[test]
    fn parser_accepts_account_commands_and_login_forms() {
        let cases: &[(&[&str], bool)] = &[
            (&["claude-codex-proxy", "login"], true),
            (&["claude-codex-proxy", "login", "work"], true),
            (&["claude-codex-proxy", "login", "--active"], true),
            (&["claude-codex-proxy", "use", "work"], true),
            (&["claude-codex-proxy", "accounts"], true),
            (&["claude-codex-proxy", "status", "--quiet"], true),
            (&["claude-codex-proxy", "login", "work", "--active"], false),
        ];
        for &(args, valid) in cases {
            assert_eq!(Cli::try_parse_from(args).is_ok(), valid, "{args:?}");
        }
    }

    #[test]
    fn parser_rejects_invalid_aliases_before_dispatch() {
        let cases = ["WORK", &"a".repeat(33)];
        for alias in cases {
            assert!(AccountAlias::new(alias).is_err());
        }
    }

    #[test]
    fn account_lines_mark_the_active_account_and_missing_credentials() {
        let work = AccountAlias::new("work").unwrap();
        let team = AccountAlias::new("team").unwrap();
        let cases = [
            (&work, &work, true, "* work"),
            (&work, &work, false, "* work (not logged in)"),
            (&work, &team, true, "  work"),
            (&work, &team, false, "  work (not logged in)"),
        ];
        for (alias, active, logged_in, expected) in cases {
            assert_eq!(
                account_line(alias, active, logged_in),
                expected,
                "{:?} active {:?} logged in {logged_in}",
                alias.as_str(),
                active.as_str()
            );
        }
    }

    #[test]
    fn only_quiet_status_suppresses_logging() {
        let cases = [
            (Command::Status { quiet: true }, false),
            (Command::Status { quiet: false }, true),
            (Command::Accounts, true),
            (
                Command::Serve {
                    port: 8787,
                    idle_timeout: 900,
                },
                true,
            ),
        ];
        for (command, expected) in cases {
            assert_eq!(logs_to_stderr(&command), expected);
        }
    }

    #[test]
    fn non_quiet_status_fails_when_the_active_account_has_no_credentials() {
        let status = CodexAuthStatus {
            account_id: Some("account".to_owned()),
            expires: 123,
            storage: "file".to_owned(),
        };
        let alias = AccountAlias::default_account();
        assert!(report_status(&alias, Some(&status)).is_ok());
        assert!(report_status(&alias, None).is_err());
    }

    #[test]
    fn quiet_status_reports_credentials_found_through_the_suppressed_path() {
        let _hook = crate::test_support::lock_panic_hook();
        let root = crate::test_support::test_dir();
        let auth = crate::accounts::test_default_auth_file(&root);
        std::fs::create_dir_all(auth.parent().unwrap()).unwrap();

        let load = || {
            AccountManager::load(root.to_path_buf())
                .map(|manager| manager.with_default_auth_file(auth.clone()))
        };
        assert!(!quiet_status(load));

        std::fs::write(
            &auth,
            br#"{"access":"a","refresh":"r","expires":1000,"accountId":"acc"}"#,
        )
        .unwrap();
        assert!(quiet_status(load));
        assert!(!quiet_status(|| Err(anyhow::anyhow!("load failed"))));
    }

    #[test]
    fn quiet_status_absorbs_a_panicking_load_and_restores_the_panic_hook() {
        static PANICS_SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let _hook = crate::test_support::lock_panic_hook();
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {
            PANICS_SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }));

        let absorbed = quiet_status(|| panic!("provider construction failed"));
        let seen_during = PANICS_SEEN.load(std::sync::atomic::Ordering::Relaxed);
        let after = std::panic::catch_unwind(|| panic!("hook restored"));
        std::panic::set_hook(previous_hook);

        assert!(!absorbed);
        assert_eq!(seen_during, 0, "the caught panic reached the outer hook");
        assert!(after.is_err());
        assert_eq!(
            PANICS_SEEN.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the outer panic hook was not restored"
        );
    }

    #[test]
    fn login_resolves_a_named_alias_without_reading_a_malformed_selection() {
        let root = crate::test_support::test_dir();
        let codex = root.join("codex");
        std::fs::create_dir_all(&codex).unwrap();
        std::fs::write(codex.join("active-account"), b"WORK\n").unwrap();

        let work = AccountAlias::new("work").unwrap();
        let (_manager, target) = login_target(Some(work.clone()), root.to_path_buf()).unwrap();
        assert_eq!(target, work);

        assert!(login_target(None, root.to_path_buf()).is_err());
        assert!(AccountManager::load(root.to_path_buf()).is_err());
    }
}
