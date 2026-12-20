# Changelog

Every change that a user of RewindLLM can notice goes here, in the same "what's new" shape app
stores use: short, concrete, no internal jargon. The README links to this file, and each GitHub
release copies its version's section verbatim, so the repo page and the release page never drift.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning: [SemVer](https://semver.org/).

## [Unreleased]

_Nothing yet._

## [0.3.0] — 2026-12-20

### Added

- **`rewindllm setup`** — `pip install rewindllm-cli` is now a complete install: one command fetches the sha256-pinned llama.cpp b6500 runtime and the 644 MiB test GGUF into `~/.rewindllm` (`REWINDLLM_HOME` to move it), and the library finds them without any environment variables. `--lib-only` / `--model-only` skip half.
- **Assert traces in pytest** — installing `rewindllm-cli` registers a `rewindllm` fixture that is the package itself (`assert_trace`, `load_trace`, `Session`, `trace`, `sweep`), so a drift test is three lines.
- **Assert traces in GitHub Actions** — a composite `action.yml` (`uses: balintayisaac/RewindLLM@v0.2.0`, `traces:` input) fetches the pinned runtime/test model when no `model:` is given and fails the job with a per-file `::error` when a token changes or a trace cannot be faithfully replayed.
- **`examples/hello.trace.json`** plus a short README, and a **“Work with me”** section on the landing page and README for fixed-scope LLM debugging / integration work.
- **Docs site** at https://balintayisaac.github.io/RewindLLM/ — the demo, screenshots, architecture diagram and gate evidence on one page.
- **Published to PyPI** as [`rewindllm-cli`](https://pypi.org/project/rewindllm-cli/) 0.2.0 (`pip install rewindllm-cli`; import name and command stay `rewindllm`). The name `rewindllm` was rejected as too similar to the existing `rewind-llm` package; the wheel also now includes `mcp_server`, and the sdist no longer drags in `.venv`.
- **Keyboard shortcuts:** Space plays/pauses the stream; ArrowLeft/ArrowRight walks the active branch and selects each token for the inspector (read-only traces support the arrows too).
- **Reload keeps your session:** reopening the page adopts the session the server still holds — same tokens, same cursor, stream reattached — instead of stranding it.
- **Long generations follow the newest token** (the stream scrolls to the tail), and the layout stacks into one column below 1024 px so the inspector is reachable on narrow screens.

## [0.2.0] — 2026-12-18

### Added

- **MCP stdio server** (`python -m mcp_server.server`, no extra dependency): six tools —
  `trace`, `fork`, `sweep`, `compare_samplers`, `diff`, `assert_trace` — so an agent can
  inspect, fork and assert its own generations. Protocol frames are newline-delimited
  JSON-RPC 2.0; tool failures come back as `isError` results, never a crash.

- **KV accounting in the API and the UI**: `TelemetryEvent` now carries the measured
  `kv_bytes_per_token`, `kv_total_bytes`, `kv_budget_bytes`, and the last step and last
  fork/resume wall times; a collapsible **Accounting** strip under the header shows them
  (`data-testid="kv-toggle"`, `kv-panel`, `kv-bpt`, `kv-total`). `Session.telemetry()`
  exposes the same frozen record to library users.

- **Sampler A/B on one KV state** (`compare_samplers`, `rewindllm compare --temps 0,0.8,1.3`):
  re-anchor at a node, sample `depth` tokens under each sampler configuration with its own
  seed, and compare native log probabilities and entropy on one scale. Greedy ignores the
  seed, so two `T=0` runs must produce identical tokens. Fixed `Session.fork(..., cfg=...)`
  raising `AttributeError` (`_sampler` was looked up on the instance instead of the module).

- **Counterfactual sweep.** `rewindllm sweep --prompt "..." -k 10 --depth 4` forks every one of
  the top-k candidates at a node, continues each for a few tokens, and ranks the branches by mean
  log-probability with their mean entropy — "what if the model had said this instead?". In Python:
  `sweep(session, node_id, k=10, depth=4)`. Branches release their KV lease as they finish, so ten
  candidates need two sequence slots, not eleven.
- `Session.release(node_id)` and `SessionCore.release(node_id)`: drop the KV lease holding a node's
  branch while keeping the node itself resumable from its snapshot.

- **Open a trace read-only.** A JSON trace exported here (or sent to you) can be opened in the UI with no model and no session: `POST /traces` validates and stores it (8 MiB cap, 8 kept), and the token stream, inspector and branch graph replay it. Forking is disabled and the banner says so — a trace is evidence, not a live KV cache.
- **Side-by-side branch diff.** Pick any other node under `Compare with` in the inspector: `POST /sessions/{id}/diff` and `POST /diff` align both root-to-tip paths, mark the first divergence, and report per-step tokens and probabilities, the largest logit delta, whether the sampler changed and where the RNG diverged.

## [0.1.0] — 2026-12-18

### Added

- **Rewind to any token.** Restoring the KV cache for a historical token takes ~0.07 ms and does not
  re-run the prompt. Verified bit-exact: the logits after a rewind are identical in all 151,936
  positions, not merely close.
- **Fork a branch from any token**, including candidates the model rated at 0.05%. Each fork gets its
  own KV history; the branch you forked from is untouched and still reachable.
- **Per-token telemetry**: the selected token's id, text and byte representation, the top-10
  candidates with raw logits, model probabilities and log-probabilities, and the Shannon entropy of
  the model's own next-token distribution at that step.
- **Entropy heatmap** in the token stream: certain tokens green, ambiguous ones amber to red. The
  entropy value is always printed next to the colour, because colour alone is not a measurement.
- **Logit inspector** with a probability bar chart; clicking any candidate rewinds to that step and
  continues from the token you chose.
- **Branch tree (DAG)** with one lane per branch, instant switching, and side-by-side branch
  inspection.
- **REST + WebSocket API**: create a session, stream tokens with their full logit payloads, pause,
  step one token, rewind, fork, export. Reconnects replay from where you left off.
- **Export to JSON or SQLite** with a pinned schema, including sampler configuration and RNG state,
  so a trace is enough to reproduce a branch later.
- **One-command setup**: `make all` fetches the pinned llama.cpp build, the 644 MiB test model, and
  the UI, then builds everything. `make doctor` reports exactly what is installed.

- **Trace diff** — compare two exported traces side by side: the first step where they diverge, the
  tokens each branch chose, and the logit delta at that step. Works on traces from the same model
  (prompt or sampler change) or, once a second model is available, across models.
- **`rewindllm` command** — a console entry point so traces can be produced and asserted without
  starting the server.

### Fixed

- A session whose client vanished mid-stream could stop answering commands until the server was
  restarted. Each session now owns a pump that drains its event stream whether or not anyone is
  watching, so a dead socket costs one dropped stream, not the session.
- Pausing a running stream could overshoot the whole token budget if a fork arrived at the same
  moment. A paused session now stays paused until you ask it to continue.

### Fixed

- A session whose client vanished mid-stream could stop answering commands until the server was
  restarted. Each session now owns a pump that drains its event stream whether or not anyone is
  watching, so a dead socket costs one dropped stream, not the session.
- Pausing a running stream could overshoot the whole token budget if a fork arrived at the same
  moment. A paused session now stays paused until you ask it to continue.

### Notes

- The engine pins llama.cpp **b6500**. Newer builds deprecate `llama_decode` in favour of
  `llama_process`; the pinned build is deliberate and its hashes are verified on every fetch.
- LZ4 is used to frame snapshots, not to shrink them: measured 1.00× on real KV data. Snapshot
  budgets are quoted at raw size.
- The bundled 0.5B model is a *gate* model, not a good writer. It exists so the gates run in seconds
  on a laptop; `REWINDLLM_MODEL` points the same UI at any GGUF you own.

