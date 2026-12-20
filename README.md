<p align="center">
  <img src="assets/banner.svg" alt="RewindLLM — time-travel debugging for local LLMs" width="880">
</p>

<p align="center">
  <a href="https://github.com/balintayisaac/RewindLLM/actions/workflows/ci.yml"><img alt="ci" src="https://github.com/balintayisaac/RewindLLM/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.14-3776ab?style=flat-square">
  <img alt="backend" src="https://img.shields.io/badge/llama.cpp-b6500-8b5cf6?style=flat-square">
  <img alt="gpu" src="https://img.shields.io/badge/GPU-none%20required-0ea5e9?style=flat-square">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-MIT-64748b?style=flat-square"></a>
  <a href="https://balintayisaac.github.io/RewindLLM/"><img alt="site" src="https://img.shields.io/badge/docs-site-34d399?style=flat-square"></a>
</p>

<p align="center"><a href="https://balintayisaac.github.io/RewindLLM/"><b>Landing page &amp; demo →</b></a></p>

**Pause a local LLM in the middle of a sentence. Read every one of its 151,936 logits. Rewind the
KV cache instead of re-prompting. Force a token the model would never pick, and keep both branches.**

RewindLLM is a time-travel debugger for local inference. It drives `llama.cpp` directly — no chat
wrapper, no hidden sampler — so the token stream, the probability distribution behind every token,
and the exact cache state that produced it are all yours to inspect and rewind.

<p align="center">
  <img src="docs/assets/demo.svg" alt="Animated demo: tokens stream in, the run pauses, top-10 logits appear, a low-probability token is forced, and a new branch grows" width="880">
</p>

## Why this exists

`llama-server` can save and restore a slot, but only at **prompt granularity**, into a file, one slot
at a time. It will not tell you what the model thought at token 27, and it cannot fork. The Python
bindings that do expose logits hardcode `seq_id = 0`, so a second branch means a second model.

RewindLLM takes the other road: one context, `n_seq_max` sequences, and a KV manager that owns every
mutation of the cache. A fork is a `seq_cp` plus one decode — **measured at 0.026 ms** — and a rewind
is a state restore at **0.07 ms**, not a re-prompt.

| | llama-server slots | llama-cpp-python | RewindLLM |
|---|---|---|---|
| per-token logits + entropy | ✗ | partial | ✓ |
| rewind to token *t* | ✗ (prompt only) | ✗ | ✓ 0.07 ms |
| fork a live run | ✗ | ✗ | ✓ |
| branch tree / diffing | ✗ | ✗ | ✓ |
| deterministic replay | ✗ | ✗ | ✓ bit-exact |
| runs on CPU, no cloud | ✓ | ✓ | ✓ |

## What's new

Short, user-facing notes live in [`CHANGELOG.md`](CHANGELOG.md) — the same shape an app store uses,
so it answers "what changed since I last looked" without reading commit titles. Each GitHub release
copies its version's section verbatim.

**0.2.0** (on PyPI as [`rewindllm-cli`](https://pypi.org/project/rewindllm-cli/)) — trace diff and side-by-side branch comparison, read-only trace replay in the UI, a
counterfactual sweep and sampler A/B (`rewindllm sweep`, `rewindllm compare`), KV accounting in the
API and the header, and a dependency-free MCP server for agents.

**0.1.0** — first public release: bit-exact rewind to any token, branching forks of a real KV cache,
per-token logits with entropy, REST + WebSocket control, JSON/SQLite export.

## What you can do with it

- **Watch the model hesitate.** Every token is a pill coloured by Shannon entropy over the native
  distribution — green where it is sure, amber and red where the next word is genuinely open.
- **Open any token.** The inspector shows the top-10 candidates with raw logits, probabilities and
  log-probs, measured against a 0.9 ms budget per step.
- **Force a different word.** Click a 0.05 %-probability candidate and the run forks there: the cache
  is copied, the forced token is decoded, and generation continues on a new branch.
- **Go back.** Rewind to any node and replay. Same tokens, bit for bit — the tests assert zero
  differing floats across all 151,936 logits.

<p align="center">
  <img src="docs/assets/02-paused-stream.png" alt="A paused stream: entropy-coloured token pills, controls, and the branch graph" width="880">
</p>
<p align="center">
  <img src="docs/assets/03-logit-inspector.png" alt="The inspector: top-10 candidate bars for a selected token, each clickable to fork" width="880">
</p>

<details>
<summary>More screenshots</summary>

| New session | Forked branch |
|---|---|
| <img src="docs/assets/01-new-session.png" alt="New session form" width="420"> | <img src="docs/assets/04-forked-branch.png" alt="A forked branch in the DAG view" width="420"> |

</details>

## Quickstart

**From PyPI** (distribution name `rewindllm-cli`; the import name and command are still
`rewindllm` — PyPI reserves `rewindllm` as too close to an existing `rewind-llm` package):

```bash
pip install rewindllm-cli        # library + `rewindllm` command + engine + MCP server
rewindllm setup                  # pinned llama.cpp b6500 runtime + 644 MiB test GGUF → ~/.rewindllm
rewindllm run --prompt "A key-value cache is" --tokens 8 --temperature 0
```

The wheel is pure Python; `rewindllm setup` downloads the pinned native runtime and GGUF into
`~/.rewindllm` (override with `REWINDLLM_HOME`). Nothing else is configured, and
`REWINDLLM_MODEL` / `REWINDLLM_LIB` still point at your own files when set.

**From source:**

```bash
git clone https://github.com/balintayisaac/RewindLLM
cd RewindLLM
make all          # venv + pinned llama.cpp b6500 + 644 MB test GGUF + UI build
make demo         # serves UI and API on http://127.0.0.1:8000
```

`make all` is three independent steps, so you can run them separately: `make setup`, `make llama`,
`make model`. The llama.cpp bundle is pinned by sha256 and its ABI is checked at import time ([why
b6500](docs/SUPPORT.md#why-b6500)). The test model is Qwen2.5-0.5B-Instruct q8_0 (644 MiB,
sha256-verified) — small enough to run on a 4-core laptop with no GPU, and good enough to show real
uncertainty before it starts repeating itself.

**Bring your own GGUF.** RewindLLM reads architecture dimensions from the model itself, so any
llama.cpp-loadable GGUF should work:

```bash
REWINDLLM_MODEL=/path/to/model.gguf make dev
```

The KV budget is computed as `2 · n_layer · n_head_kv · head_dim · 2` bytes per token, then
cross-checked against what the library actually reports at runtime. The measurement wins — GQA,
sliding-window and MLA models do not fit a single formula, so the server refuses a geometry whose
predicted cache exceeds the ceiling instead of discovering it as an OOM.

## Use it as a library

Everything the UI does is available from Python, on your own thread, without a
server. `Session` is a context manager over the same engine the debugger uses:

```python
from rewindllm import Session, trace

with Session(model=".models/qwen2.5-0.5b-instruct-q8_0.gguf",
             prompt="Explain KV cache briefly.",
             max_tokens=32, cfg={"temperature": 0}) as s:   # greedy: nothing to sample
    steps = s.run()                     # list[TokenNode], in order
    print([(st.token_id, st.token_text) for st in steps[:4]])
    blob = s.path()[-3]                 # a node three steps back
    child = s.fork(blob.node_id, 11477) # force a token the model would not pick
    print(child.token_text, child.pos)
```

Same thing from the shell:

```console
$ rewindllm run --prompt "Explain KV cache briefly." --tokens 6 --out trace.json
6 tokens · 5.39 bits mean entropy · wrote trace.json

$ rewindllm fork trace.json --node n0006 --token 11477 --tokens 4
branch: 11477 (forced) 315:'of' 264:'a' 25079:'kingdom' 2598:'called'

$ rewindllm diff a.json b.json
token prefix 4/9 steps, first difference at step 4 (diverged)
  A 32976 ' vibrant'  prob 0.00252885
  B 6822 ' bound'    prob 0.00160006
logit |delta|: max 9.79744 at step 5, mean 2.20652
```

## Assert a trace in CI

**pytest plugin** — the `rewindllm` fixture is the package itself:

```python
def test_generation_did_not_drift(rewindllm):
    result = rewindllm.assert_trace("examples/hello.trace.json")
    assert result.ok, result.mismatch
```

**GitHub Action** — replay one or more saved traces and fail the job on any changed token:

```yaml
- uses: balintayisaac/RewindLLM@v0.3.0
  with:
    traces: traces/greeting.json traces/refusal.sqlite
```

Empty `model:` uses the pinned test GGUF; pass `model: path/to/your.gguf` for your own model.

A trace is a recording of what the model actually did: prompt, sampler config,
and per-step token, probability, entropy, candidate list and RNG state. Replaying
it from that record turns "the output changed" into a failing test with a step
number:

```console
$ rewindllm assert trace.json
trace ok: 7 steps replayed, tokens identical

$ rewindllm assert tampered.json
step 3 (pos 7): token 324 != 323
# exit 1
```

Exit codes are meant for CI: `0` identical, `1` diverged, `2` cannot be checked
(the trace was made against a different model fingerprint, or its path contains a
forced token that was never sampled, so there is nothing to re-derive). A
fingerprint mismatch is caught **before any decode** — it names both digests and
the geometry rather than reporting a spurious divergence.

That is the whole point of the project in one line: a generation becomes a
fixture you can diff, assert, and rewind.

## Branch from the terminal, and from an agent

Two more commands use the same forks the UI does:

```console
$ rewindllm sweep --prompt "A list of three fruits is:" -n 4 -k 4 --depth 2
sweep n0004: 4 candidates · depth 2 · ranked by mean log-prob of the continuation
  rank 2  forced     13  mean_logprob -0.166  mean_H 1.22 bits  depth  '. is the'
  rank 0  forced     11  mean_logprob -0.214  mean_H 1.09 bits  depth  ', banana.'
  rank 1  forced    323  mean_logprob -0.829  mean_H 2.79 bits  depth  ' and. If'
  rank 3  forced    320  mean_logprob -1.467  mean_H 3.26 bits  depth  ' (), and'

$ rewindllm compare --prompt "A list of three fruits is:" -n 4 --temps 0,0.8,1.3 --depth 4
compare n0005 (anchor 323 'and'): 3 samplers · depth 4
  T=0.0  seed 0  mean_logprob -0.818  mean_H 3.16 bits  depth  '. If the probability'
  T=0.8  seed 0  mean_logprob -0.917  mean_H 3.11 bits  depth  '. The list is'
  T=1.3  seed 0  mean_logprob -1.324  mean_H 3.11 bits  depth  '. The list must'
```

`fork` takes a saved trace and forces one token at one node; `diff` compares two
traces; a trace opened from the UI's **Open trace** button is read-only replay with no
model loaded, and any node can be compared side by side with **Compare with**.

For agents there is a dependency-free MCP stdio server (`mcp_server/server.py`) exposing
`trace`, `fork`, `sweep`, `compare_samplers`, `diff` and `assert_trace`:

```json
{"mcpServers": {"rewindllm": {"command": ".venv/bin/python",
  "args": ["-m", "mcp_server.server"],
  "env": {"REWINDLLM_MODEL": ".models/qwen2.5-0.5b-instruct-q8_0.gguf"}}}}
```

## How it works

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Architecture: ctypes to libllama, KV manager owning all cache mutation, tracer, session tree, single actor thread, FastAPI websocket, React UI" width="920">
</p>

Three decisions carry the whole design:

1. **ctypes straight into `libllama.so`, nothing in between.** The struct layouts are byte-asserted
   against the pinned headers on import; a mismatch raises `ABIDrift` instead of corrupting memory.
   Zero-Magic means every softmax, mask and byte offset is written down where you can read it.
2. **The KV manager is the only thing allowed to touch the cache.** `decode`, `seq_rm`, `seq_cp`,
   `restore` and `resume` all live there, and a snapshot id names *content*, not a location:
   `{seq}.{epoch}.r{revision}:{pos}`. This was not a stylistic choice — three separate review rounds
   found that any operation the bookkeeping cannot model (a partial `seq_cp`, a prefix `seq_rm`, a
   context handle handed out "for telemetry") becomes a silent no-op that passes tests.
3. **The sampler is ours.** llama.cpp's RNG lives inside its sampler chain and cannot be
   snapshotted, so replay determinism is impossible if you let it sample. We take raw logits and run
   an explicit NumPy softmax / top-k / top-p / min-p, with one PCG64 per branch whose state is stored
   on every node. Telemetry is reported from the **native** distribution (`T=1`), so it describes the
   model rather than the sampler — a greedy run must not claim `entropy = 0`.

One `llama_context` is not thread-safe, so all engine work happens on a single dedicated actor
thread. The HTTP/websocket layer only ever talks to it through queues, and a pause is honoured
between tokens: **0 late tokens over 20 trials**, measured through a real socket.

## What is actually proven

Every claim above has a gate that has been shown to fail when the mechanism behind it is removed —
that is the only reason to trust it. `make test` runs the default set in ~100 s on 4 CPU cores.

| Gate | Claim | Evidence |
|---|---|---|
| 1 | rewind + replay is bit-exact | wipe the sequence, restore from a blob, 30/30 tokens identical, **0 of 151,936 floats differ**; deleting `seq_set_data` turns the gate red |
| 2 | three forks are independent | pairwise **151,936/151,936** logits differ, parent bytes unchanged, **0.00 MiB** RSS growth over 20 fork cycles |
| 3 | the control plane holds | socket tokens match an independent engine run; pause ≤ 1 late node; fork from a 1.36 % candidate; replay without gaps |
| 4 | it works in a browser | Selenium on Firefox: pause mid-stream, inspect 10 candidates, force rank-9, branch appears — [screenshots above](docs/assets) |

Full numbers, including the ones that contradicted an earlier version of this document, live in
[`docs/superpowers/specs`](docs/superpowers/specs) alongside the design and the reviewer checklist.

## Performance on a 4-core laptop, no GPU

| operation | measured |
|---|---|
| forward pass (0.5B q8_0, 4 threads) | 41 ms/token |
| sampler + telemetry per step | 9.7 ms |
| KV rewind (resident blob) | **0.066 ms** median, 0.18 ms max |
| resume (rewind + rebuild logits) | ~45 ms |
| KV per token | 12,288 B (formula) / 12,309 B (measured) |
| snapshot, 512 tokens, 0.5B | ~6 MiB |

Seven-billion-parameter models cost 57 KB per token of KV; the manager budgets 512 MiB by default,
evicts least-recently-used blobs to disk, and reports live/disk bytes in the API so the footprint is
never a mystery.

## Roadmap

Good first issues are labelled. The honest gaps:

- **GPU / Metal / ROCm offload.** The binding layer sets `n_gpu_layers` but nothing has been tested
  beyond CPU.
- **Concurrent sessions.** One session per process today, because one shared model and one actor
  thread are the current memory story.
- **Prompt-level branching.** Forking works on generated tokens; branching on a modified prompt needs
  a re-prefill path.
- **More model families in CI.** Gemma's sliding-window cache and MLA architectures need their own
  gate, not just a formula.
- **Recorded traces as fixtures.** The SQLite export is queryable; a trace corpus would make
  regressions testable without a model.

## Work with me

Need this applied to your model? I take small, fixed-scope engagements: an **LLM output audit** (why
your generations drift, with a trace and a deterministic test that proves it), a **KV-cache / runtime
integration** of RewindLLM into your stack, or a custom fork of the console. Open a
[GitHub Discussion](https://github.com/balintayisaac/RewindLLM/discussions) or an issue with the
`consulting` label and I'll reply with scope and price. Example traces live in [`examples/`](examples/).

## Contributing

The most useful thing you can send is a **failing gate**, not a feature. This project has a rule:
if a capability cannot be modelled by the bookkeeping, it is deleted rather than guarded, and every
reuse path needs a test that first destroys the state it claims to restore. Read
[CONTRIBUTING.md](CONTRIBUTING.md) before your first PR.

```bash
make setup && make llama && make model
make test        # ~100 s
make test-all    # includes the slow 4096-token gate
make bench       # re-measure the rewind/snapshot table above on your machine
make ui-dev      # frontend on :5173, proxying /api to :8000
```

Two things are measured rather than asserted: the performance table and the demo GIF. Both come
from scripts in `scripts/` that drive the real app, and both fail loudly instead of producing a
plausible-looking artifact — `make bench` wipes the sequence before every restore, and
`make e2e` exits non-zero if the forced branch does not render.

```bash
make demo                          # build the UI and serve everything on :8000
make e2e                           # Gate 4: a real browser pauses, forks, and checks the DAG
make gif                           # re-record docs/assets/demo.gif from that same run
```

## License

MIT — see [LICENSE](LICENSE). llama.cpp is MIT; the pinned build and its digests are documented in
[`docs/SUPPORT.md`](docs/SUPPORT.md).
