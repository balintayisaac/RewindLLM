# Contributing to RewindLLM

Thanks for looking. This project is a debugger for local inference, so the bar for a change is not
"it works on my prompt" but **"a gate can fail when the mechanism is removed."** That single rule
explains most of the review comments you will get.

## Setup

```bash
make setup      # uv venv --python 3.14 + pinned requirements
make llama      # pinned llama.cpp b6500 bundle (~12 MB) + headers
make model      # 644 MiB test GGUF, sha256-verified
make test       # ~100 s on 4 cores
```

`make test-all` adds the slow gates (4096-token exact-tail, ~2 min). Everything runs on CPU with
about 800 MB of RAM in use; there is no GPU requirement anywhere.

## The four rules

1. **A gate is only a gate if it can fail.** Before you claim a test proves something, delete the
   mechanism it is supposed to cover and watch it go red. Three gates in this repo's history passed
   vacuously: a restore that was a silent no-op, a cache wipe that never happened, and a determinism
   test comparing two fresh runs of *any* deterministic model. Each one looked green.
2. **A capability the bookkeeping cannot model is deleted, never guarded.** If an operation on the KV
   cache has an effect the snapshot ids cannot describe, remove the operation (or narrow its
   signature) instead of adding a comment that says "don't do this". Partial `seq_cp` aborts the
   process; a prefix `seq_rm` leaves non-contiguous cells while the tail still claims a prefix.
3. **Measure, then trust the measurement.** Every number in the docs came from a probe on this repo's
   hardware, and several of them replaced earlier numbers that were wrong (LZ4 compressing fp16 KV by
   1.02× was an artifact of a probe using the same token 31 times). If a formula and a measurement
   disagree, the measurement wins and the formula gets a comment explaining why.
4. **No hidden state.** The sampler is NumPy, the softmax is written out, the struct offsets are
   asserted on import, and the JSON/SQLite export carries the whole tree. If a behaviour is not
   inspectable from the API or the trace file, it is not done.

## Where things live

| path | responsibility |
|---|---|
| `engine/llama_bindings.py` | ctypes surfaces, ABI table, `Model` / `Context` |
| `engine/kv_manager.py` | the only component allowed to mutate the cache |
| `engine/sampler.py` | softmax, top-k/top-p/min-p, PCG64, entropy |
| `engine/tracer.py` | one step: decode, telemetry, sample, `StepResult` |
| `engine/tree.py` | `SessionTree`, frozen `TokenNode`, `fork_branch` |
| `engine/actor.py` | `SessionCore` + the single worker thread |
| `server/app.py` | REST + websocket, session registry |
| `ui/src` | React 19 + Tailwind v4; hand-rolled SVG for bars and the DAG |

Tests are named after the claim they defend (`test_determinism.py`, `test_forking.py`,
`test_gate3_ws.py`) rather than after the module they import.

## Sending a change

- **Bug**: a failing test first, in a file named after the bug class, then the fix.
- **Feature**: open an issue describing the gate that would prove it. If the gate is hard to write,
  the feature likely needs a smaller first step.
- **Docs**: welcome, but keep the measured numbers honest — do not "round" 12,309 B/token to 12 KiB.

Commit style is `type(scope): imperative summary` (`fix(engine): …`, `test(gate3): …`,
`docs: …`). Keep each commit to one idea; the review checklist is applied per task, not per branch.

## Review checklist (what a reviewer will run)

- Does the new test fail when the mechanism is removed? Ask for the mutation output.
- Does any new public attribute hand out a live `Model`/`Context`/`KVManager`? That is a blocker.
- Does any new parameter let a caller express something the bookkeeping cannot verify?
- Are C buffers owned, freed once, and is `n_ubatch <= n_batch`?
- Do the numbers in the message come from a run on this change, with load average noted?
- Does the default suite stay under the documented RSS ceiling? (No `mallopt`/`malloc_trim` to move
  it — that is process-wide and makes results order-dependent.)

## Good first issues

- A `make bench` table for a second model family (Gemma 2 2B, Llama 3.2 1B) with the KV formula
  cross-checked against `llama_state_seq_get_size`.
- Keyboard navigation in the token stream (j/k to move, `f` to fork at the selected candidate).
- A `--trace` flag for the server that writes the SQLite export on every session close.
- A trace corpus: a handful of recorded sessions used as fixtures so UI regressions are testable
  without loading a model.


## Releasing

1. Fold `[Unreleased]` in `CHANGELOG.md` into a new version section, update the version in
   `pyproject.toml`, commit, tag `vX.Y.Z`, push with `--tags`.
2. Publish a GitHub release whose body is that version's changelog section verbatim.
3. The `publish` workflow builds and uploads to PyPI via Trusted Publishing (OIDC) — no API
   token lives in the repo. It needs a one-time pending publisher on PyPI for
   `balintayisaac/RewindLLM`, workflow `publish.yml`, environment `pypi`.
