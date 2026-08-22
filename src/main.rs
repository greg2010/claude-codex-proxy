mod idle;
mod proxy;
mod relay;
mod routing_config;
mod usage_file;

use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{Router, middleware};
use clap::{Parser, Subcommand};
use claude_code_proxy::{Provider, providers::codex::CodexProvider};
use listenfd::ListenFd;
use reqwest::Client;
use tower_http::trace::TraceLayer;
use tracing::info;

use crate::{
    idle::{IdleTracker, shutdown_signal, track_idle},
    proxy::{AppState, proxy_request},
    routing_config::RoutingConfig,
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
    Login,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    match Cli::parse().command.unwrap_or(Command::Serve {
        port: 8787,
        idle_timeout: 900,
    }) {
        Command::Login => {
            // `cli()` exposes upstream's PKCE login without starting its server.
            CodexProvider::new().cli().login()?;
            Ok(())
        }
        Command::Serve { port, idle_timeout } => {
            // Building the runtime only here (not via #[tokio::main]) keeps Login
            // free of an ambient runtime: the dependency's login flow builds its
            // own nested runtime (reqwest::blocking::Client), which panics if one
            // is already running on this thread.
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            runtime.block_on(serve(port, Duration::from_secs(idle_timeout)))
        }
    }
}

async fn serve(port: u16, idle_timeout: Duration) -> anyhow::Result<()> {
    // Default features are disabled so this client cannot transparently decompress
    // a relay response while retaining its original Content-Encoding header.
    let relay_client = Client::builder().build()?;
    let state = AppState::new(
        relay_client,
        Arc::new(CodexProvider::new()),
        Arc::new(Mutex::new(None)),
        RoutingConfig::load()?,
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
