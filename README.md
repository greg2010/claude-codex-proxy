# claude-codex-proxy

Local-only Anthropic Messages API proxy that replaces selected Claude models
with GPT models served via Codex, while everything else continues to Anthropic
untouched. Claude Code keeps requesting its normal models; per-family routing
decides which requests are rewritten for Codex and which relay to Anthropic,
so a session can, for example, run sonnet and haiku traffic on GPT while opus
stays on Anthropic. The Codex model of each family, the one `routing on`
writes and a `routing.json` entry selects:

| Requested family | Codex model |
|---|---|
| fable | `gpt-6-astra` |
| opus | `gpt-5.6-sol` |
| sonnet | `gpt-5.6-terra` |
| haiku | `gpt-5.6-luna` |

Without a `routing.json`, `opus`, `sonnet`, and `haiku` go to their Codex
model and `fable` relays to Anthropic.

Matching is by family substring on `POST /v1/messages`, so full ids
(`claude-opus-5`, dated haiku ids) and bare aliases both match. Toolless
Messages requests relay to Anthropic as side queries, except explicit `gpt-*`
model ids, which pass to Codex unchanged. A model matching no family, and
every other path, relay to Anthropic with bodies unmodified; headers pass
through minus hop-by-hop, with Host rewritten.

## Routing configuration

`routing.json` in the proxy config directory controls which Claude families use
Codex. The config directory uses the resolution supplied by upstream, the same
on Linux and macOS: `CCP_CONFIG_DIR`, then `$XDG_CONFIG_HOME/claude-code-proxy`,
then `$HOME/.config/claude-code-proxy`.

The same directory contains Codex credentials and the active-account file.

```json
{"models":{"sonnet":"gpt-5.6-terra","haiku":"anthropic"}}
```

`models` accepts only `fable`, `opus`, `sonnet`, and `haiku`. Each value is an upstream
allowlisted `gpt-*` model id or `"anthropic"`. Omitted tiers and `"anthropic"` relay to
Anthropic. With no file, the built-in defaults apply. The proxy reloads
the file before each Messages request. Invalid updates retain the last valid
mapping and are logged; deleting the file restores the built-in defaults.
Models selected by this file bypass the upstream global Codex model override.
Built-in defaults remain subject to `codex.model` or `CCP_CODEX_MODEL`.

## Codex usage sidecar

After each Codex-handled Messages request, the proxy merges Codex subscription
usage into the alias-keyed sidecar at
`$XDG_RUNTIME_DIR/claude-codex-proxy/usage.json`. Without a valid absolute
`XDG_RUNTIME_DIR`, it uses `/tmp/claude-codex-proxy-<uid>.json`. Entries are
attributed to the selected alias and serialized in deterministic
lexicographic key order. The file is private and atomically replaced.

```json
{"default":{"windows":[{"label":"5h","used_percentage":42.0,"resets_at":1755763200,"window_minutes":300}],"credits":{"has_credits":true,"balance":12.5},"limit_reached":false,"captured_at":1755760000}}
```

Each alias retains its latest usage entry when another alias is updated.
`windows` can also use `"weekly"`, `<minutes>m`, or `"unknown"` labels. Add
`"usage_file": false` at the top level of `routing.json` to disable writing and
delete the entire existing sidecar. The key defaults to `true` when omitted or
when `routing.json` is absent.

Codex responses carry the most recently relayed Anthropic rate-limit headers
so the client's quota display stays populated during Codex traffic.

## Compaction

When Claude Code compacts a conversation routed to Codex (`/compact` or
automatic), the proxy sends the transcript to Codex with a trailing
compaction trigger and gets back an opaque encrypted item. Claude Code's
normal summary request then completes as usual, and the proxy stores a
checkpoint holding that encrypted item, retained recent context, and the
exact summary text as an anchor. On a later turn whose first message
contains that summary text, the proxy replays the checkpoint to Codex
instead of the summary, plus everything sent since. A lookup miss falls
back to Claude Code's summary. A replay that Codex rejects as invalid
surfaces that error for the turn and drops the checkpoint, so the next
turn uses the summary; transient upstream failures keep it. The feature
is on for Codex-routed conversations that carry Claude Code's session
headers, and the library's `serverCompaction` setting does not apply to
this proxy.

Codex requests carry Claude Code's session and agent identity, which the
library uses as the prompt cache key and, when its `previousResponseId`
continuation is enabled, for append-only continuation.

Checkpoints live under `codex/compactions` in the proxy cache root
(`$XDG_CACHE_HOME/claude-code-proxy`, by default
`~/.cache/claude-code-proxy`), in a private directory of private files,
and survive proxy restarts. Deleting the directory only costs native
replay for the conversations it held.

| Limit | Value |
|---|---|
| Total size | 64 MiB |
| Checkpoint count | 128 |
| Size per checkpoint | 4 MiB |
| Age since last use | 7 days |

Least recently used checkpoints are evicted first across all sessions and
accounts. Checkpoints are isolated by account and Codex model, so
`claude-codex-proxy use <alias>` mid-conversation switches to an account
that cannot see the previous account's checkpoint and gets the portable
summary instead; switching back replays again. Re-logging in to the same
alias with a different account behaves like a different account. Each
agent or subagent Claude Code spawns gets its own checkpoints, never
replaying the main conversation's and vice versa.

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

`claudex` checks the selected account with `status --quiet`, logs in to that
account with `login --active` when needed, starts the socket-activated proxy,
sets `ANTHROPIC_BASE_URL`, and executes `claude`. Concurrent invocations are
fine; they share one proxy. The proxy exits after 15 idle minutes
(`--idle-timeout` seconds, 0 disables) and systemd restarts it on the next
connection.

```sh
claude-codex-proxy routing on|off|status
```

`on` writes every family to its Codex model (`fable` to `gpt-6-astra`, `opus`
to `gpt-5.6-sol`, `sonnet` to `gpt-5.6-terra`, `haiku` to `gpt-5.6-luna`),
`off` writes every family to `"anthropic"`, and each prints the mapping now
in effect, as `status` does. Other keys in the file, such as `usage_file`,
are kept.

### Account operations

```sh
claude-codex-proxy login [ALIAS]
claude-codex-proxy login --active
claude-codex-proxy use ALIAS
claude-codex-proxy accounts
claude-codex-proxy status [--quiet]
```

Aliases match lowercase `[a-z0-9][a-z0-9_-]{0,31}`. `default` is reserved and
maps to `codex/auth.json`; named accounts use `codex/accounts/<alias>.json`.
The active-account file is `codex/active-account` and contains `<alias>\n`.
When it is missing, `default` is active. Login authenticates the selected or
specified alias without changing selection. `use` validates stored credentials
without refreshing them, then switches the active alias atomically. `accounts`
lists valid stored aliases and the active alias. `status` reports the selected
alias and non-secret auth metadata without network access. `status --quiet`
writes no output and is the stable exit-code-only interface for scripts.

The active-account file is reloaded while the proxy serves requests. A malformed
or unreadable update is logged and the last valid selection remains active.
Deleting the file selects `default` for the next Codex account resolution.

Manual operation:

```sh
claude-codex-proxy status
claude-codex-proxy login --active
claude-codex-proxy serve --port 8787
```

## Logs

`journalctl --user -u claude-codex-proxy`. The unit sets `RUST_LOG=info`;
manual runs need it exported.

## Security

Binds `127.0.0.1` only. Anthropic credentials pass through untouched and are
never stored; the Codex path never carries them. The selected Codex account's
OAuth tokens are stored in the config directory at `codex/auth.json` for
`default` (on macOS without `CCP_CONFIG_DIR`, `default` always saves to the
file and reads the Keychain when the file has no credential), or
`codex/accounts/<alias>.json` for a named account. The active
selection is stored in `codex/active-account`; these files are managed by the
proxy and upstream `claude-code-proxy` crate. Using ChatGPT subscription auth
outside Codex CLI is against OpenAI ToS.

## Development

CI enforces `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
`timeout 300 cargo test`, and `shellcheck scripts/claudex`.
