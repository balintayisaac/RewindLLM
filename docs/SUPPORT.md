# Support, versions and pinned artifacts

## Pinned versions

| artifact | version / digest |
|---|---|
| llama.cpp build | **b6500** (2025-09-18), `llama-b6500-bin-ubuntu-x64.zip` |
| zip sha256 | `716803084e565fe779bc2d01ea576c418be141f8fabac97509bc6d7c3cd786b2` |
| `libllama.so` sha256 | `4c78e10a321a67969a3ff5bbe89857fa624c055c8413eb99989cd6ac9a99bf76` |
| `llama.h` sha256 | `bc48d0208e154a92b6b1389f3d5734f7e685770d5aea9317df354f7bf4b96d4a` |
| Python | 3.14 (venv via `uv`) |
| test model | Qwen2.5-0.5B-Instruct q8_0, 675,710,816 B |
| model sha256 | `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` |

`scripts/fetch_llama.sh` and `scripts/fetch_model.sh` verify these digests on every run and are
idempotent.

## Why b6500 and not `master`

`master` is now well past v1.1.1 (build b13xxx) and **deprecated `llama_decode` and
`llama_batch_init`** in favour of `llama_process` with `llama_batch_ext_*`. b6500 is the last build
with the settled API this engine is written against — `llama_decode`, `llama_get_logits_ith`,
`llama_memory_seq_cp`, `llama_state_seq_get_data`/`set_data` — plus qwen2 support and the
per-sequence memory API.

The zip ships **binaries only**. The headers are fetched separately from
`raw.githubusercontent.com/ggml-org/llama.cpp/b6500/`; note the path there is `include/llama.h`, not
`llama/include/llama.h`. The loader needs all of them present because `tests/test_abi.py` compiles a
probe against them and compares six struct sizes and forty-five field offsets with the ABI table in
`engine/llama_bindings.py`.

If you want a newer model architecture, bumping the build is a real project: re-pin the digests,
recompile the ABI probe, fix any offsets, and re-measure every number in the docs. `spark2_5`, for
example, first appears in b11000, which is still pre-deprecation — that is the upgrade path.

## Troubleshooting

**`no backends are loaded`** — the CPU backend libraries must be registered before loading a model.
RewindLLM does this for you, in this order, and the order matters:

```
libggml-base.so → libggml.so   (both RTLD_GLOBAL)
ggml_backend_load_all_from_path(<bin dir>)
libllama.so
```

`ggml_backend_load_all()` with no argument does not work; it needs the directory.

**`llama_decode failed with 1`** — the per-sequence capacity is `n_ctx // n_seq_max`, because the KV
cache is *partitioned*, not shared. The engine enforces that before the C call and names the numbers;
if you see the bare library error, you have bypassed the manager.

**`Context's Model was closed before the Context`** — a `Context` outliving its `Model` is a
use-after-free. The bindings raise instead of segfaulting; close contexts first.

**Tests fail with "gate model not found"** — run `make model`, or point `REWINDLLM_MODEL` at a GGUF.
Tests never skip: a missing model is a failure, because a skipped gate is worse than a red one.

**Peak memory** — the default suite needs ~800 MB; `Gate 3` runs a real uvicorn server and is the
reason the documented ceiling is 880 MB rather than 700 MB. Two suites at once on a small box will
swap and manufacture latency failures.

## Measured, not guessed

Numbers in the README and design doc are from this repo's hardware (4 vCPU, 7 GB, no GPU) with the
method stated next to them. Where a number was later found wrong, the design doc records both the
original and the correction — for example the LZ4 ratio (1.02× was a probe artifact; the real figure
is 1.0000×, so compression is framing, not a memory lever) and the snapshot interval formula
(snapshots are prefixes, so the cost of a path is quadratic).
