# claude-codex-proxy

Local-only Anthropic Messages API proxy that transparently replaces Claude
models with GPT-5.6 on the Codex backend. Claude Code keeps requesting its
normal models; the proxy swaps them per family and forwards to Codex:

| Requested family | Sent to Codex |
|---|---|
| opus | `gpt-5.6-sol` |
| sonnet | `gpt-5.6-terra` |
| haiku | `gpt-5.6-luna` |

Matching is by family substring on `POST /v1/messages`, so full ids
(`claude-opus-5`, dated haiku ids) and bare aliases both match. Toolless
Messages requests relay to Anthropic as side queries, except explicit `gpt-*`
model ids, which pass to Codex unchanged. Any other model (e.g. fable) and
every other path relay to Anthropic with bodies unmodified; headers pass through
minus hop-by-hop, with Host rewritten.
Codex responses carry the most recently relayed Anthropic rate-limit headers
so the client's quota display stays populated during Codex traffic.

## Install (Arch)

```sh
cd packaging/arch && makepkg -si
```

Installs the `claude-codex-proxy` binary, the `claudex` launcher, and systemd
user units. The PKGBUILD builds from the local git HEAD, so the repo needs at
least one commit. Elsewhere: `cargo install --path .`.

## Enable

```sh
systemctl --user enable --now claude-codex-proxy.socket
```

The service has no `[Install]` section; the socket unit is what's enabled
for socket activation on `127.0.0.1:8787`. `claudex` also starts the socket
itself if it isn't already running, so this step is only needed to have it
available without running `claudex` first.

## Use

```sh
claudex [claude arguments...]
```

`claudex` runs Codex login on first use, starts the socket-activated proxy,
sets `ANTHROPIC_BASE_URL`, and executes `claude`. Concurrent invocations are
fine; they share one proxy. The proxy exits after 15 idle minutes
(`--idle-timeout` seconds, 0 disables) and systemd restarts it on the next
connection.

Manual operation:

```sh
claude-codex-proxy login
claude-codex-proxy serve --port 8787
```

## Logs

`journalctl --user -u claude-codex-proxy`. The unit sets `RUST_LOG=info`;
manual runs need it exported.

## Security

Binds `127.0.0.1` only. Anthropic credentials pass through untouched and are
never stored; the Codex path never carries them. Codex OAuth tokens live at
`~/.config/claude-code-proxy/codex/auth.json` (managed by the upstream
`claude-code-proxy` crate). Using ChatGPT subscription auth outside Codex CLI
is against OpenAI ToS.

## Development

CI enforces `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
`timeout 300 cargo test`, and `shellcheck scripts/claudex`.
