# RewindLLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local-first LLM time-travel debugger that pauses, inspects, rewinds and forks llama.cpp generation at token granularity with bit-exact KV restore.

**Architecture:** One `llama_context` (b6500, ctypes) with `n_seq_max=8`; a branch is a seq id; fork = `llama_memory_seq_cp` + one decode; durability = LZ4'd `llama_state_seq_get_data` blobs; sampling is our own NumPy chain seeded per branch by PCG64 so replay is bit-exact. All engine calls run on one `EngineActor` thread per session, bridged to FastAPI/WS by queues.

**Tech Stack:** Python 3.14, ctypes → prebuilt `libllama.so`/`libggml*.so` (llama.cpp **b6500**), NumPy 2.5, lz4 4.4, FastAPI 0.168 + uvicorn 0.56, pytest 9.2; UI: Vite + React + TypeScript + Tailwind v4, hand-rolled SVG, zustand.

**Spec:** `docs/superpowers/specs/2026-12-14-rewindllm-design.md`.

## Global Constraints

- Engine model for all gates: `<repo>/.models/qwen2.5-0.5b-instruct-q8_0.gguf` (fetched by `scripts/fetch_model.sh`, sha256 `ca59ca7f…`), overridable by env `REWINDLLM_MODEL`. Never auto-load any other GGUF.
- llama.cpp pin: tag `b6500`, zip `llama-b6500-bin-ubuntu-x64.zip`, sha256 `716803084e565fe779bc2d01ea576c418be141f8fabac97509bc6d7c3cd786b2`.
- Python 3.14.4 only, no `pip`; create the venv with `uv venv --python 3.14` and install with `uv pip`.
- Never iterate the vocabulary in Python; all logit math through NumPy.
- `sizeof`/`offsetof` of every ctypes struct is asserted by a compiled probe before use.
- Reuse one `llama_batch` per session; every `logits[i]` explicitly zeroed before decode.
- Restore order is fixed: `seq_rm(seq, pos+1, -1)` → `set_data` → `seq_rm(seq, pos, -1)` → decode last token.
- **Enforce `n_ctx // n_seq_max` before every decode and snapshot.** llama.cpp does not: decoding one cell past capacity succeeded at `n_ctx` 32/64/128 (only 256 raised), so a blob could claim more tokens than its sequence can hold. The manager and `Context` both check; ``close()`` is terminal and every stateful method raises afterwards.
- **`n_ctx = n_seq_max × max_tokens_per_branch`, always.** A sequence only reaches `n_ctx / n_seq_max` cells (measured: 1024/4 → 256, 2048/8 → 256, 1024/1 → 1024); the cache is partitioned, not shared. The old defaults `n_ctx=1024, n_seq_max=8` gave each branch 128 tokens and failed with a bare `llama_decode -1`. Use `n_ctx=2048, n_seq_max=3` for a 512-token branch cap on this box.
- Snapshot budget 512 MB, spill dir `.rewind/snapshots`, LZ4 level 1.
- `n_batch=64`, `n_ubatch=64`, `n_threads=4` are the defaults for this box.
- **Default `pytest tests/` peak RSS ceiling is 1,020,000 kB (measured 984,476 kB)** (`Maximum resident set size`) so two agents can work on this 2 GB box without manufacturing latency failures. That ceiling is *measured, not tuned*: the suite runs every module in one process, so the peak is one shared 576 MiB model plus the Python/engine heap high-water mark left by earlier modules; a 20×(create→step→delete) session curve plateaus at ~662–669 MB, i.e. nothing grows per session. No test may call `mallopt`/`malloc_trim` to move this number (that is process-wide and makes it order-dependent). A single module with its model resident targets ≤ 700 MB. The earlier 880,000 kB ceiling was set from a five-run range before the library and CLI modules existed; after them `make test` measured **984,476 kB** (the single resident 644 MiB model plus per-module heap high-water: `test_library` 766,852, `test_actor` 788,512, `test_cli` child 779,248). The ceiling is the measured number plus headroom, not a target to tune toward. Gate 3 is the one module that cannot: it runs a real uvicorn server, and one app lifespan is one extra model load/unload cycle (+51 MB even with zero sessions) on top of the HTTP stack's high water, so five measured full-suite peaks with it were 834,720–860,400 kB while the same suite without it is 786,092 kB. The ceiling is that number plus headroom, and tests stay serialized: two suites at once on this box swap and manufacture latency failures. Any test that needs a second 600 MB model loaded while a module fixture's model is alive runs in a child process (`_run_isolated`) whose **exit code and stderr are asserted** — a harness that can swallow a child failure is worse than the memory it saves. Long exact-tail tests (≥1024 tokens) are `@pytest.mark.slow`; `make test-all` runs everything.
- Zero-Magic: no number reaches the UI that is not computed in the engine and carried on the wire.

## Review Focus

- **Rewinding to the newest node** (node whose KV is still live and whose logits are still the context's last output): expected *cheap* no-op; a naive implementation re-decodes into an occupied position and duplicates a token (this exact bug occurred during probing).
- **Forking from a node that is not the active tail** (deep branch, evicted seq): expected identical result to forking from the live tail; must restore from blob first, and must not disturb the current active branch.
- **Prompt longer than `n_batch`** (e.g. 700 tokens with `n_batch=64`): expected automatic chunking into ≤64-token batches with correct positions; a single oversized batch makes `llama_decode` return -1.
- **Context overflow** (generation reaching `n_ctx`): expected a clean `error` event and `done`, not a crash or silent truncation.
- **A branch whose KV was evicted while it was the visible path**: reopening it must restore from blob and re-render with correct tokens, and the tree must not lose the node.

---

## File Structure

```
RewindLLM/
├── pyproject.toml            # project + tool config (pytest, ruff)
├── requirements.txt          # pinned runtime deps
├── Makefile                  # setup / test / dev / ui-dev
├── README.md
├── scripts/
│   ├── fetch_llama.sh        # download b6500, verify sha256, extract to third_party/
│   └── bench_restore.py      # standalone latency report (kv/rebuild/total)
├── third_party/llama-b6500/  # .so + headers (gitignored, fetched)
├── tools/abi_probe.c         # sizeof/offsetof printer, compiled by tests
├── engine/
│   ├── __init__.py
│   ├── llama_bindings.py     # ctypes structs, symbol table, Model, Vocab, Context
│   ├── sampler.py            # softmax/top-k/top-p/min-p/entropy, Candidate, StepResult types
│   ├── kv_manager.py         # SeqPool, KVBlob, snapshot/restore/resume, LRU + spill
│   ├── tracer.py             # prefill/step/append/rebuild_logits + telemetry
│   ├── tree.py               # TokenNode, SessionTree, fork_branch, rewind_to
│   ├── actor.py              # EngineActor thread, commands, events
│   └── export.py             # JSON + SQLite trace writers
├── server/
│   ├── __init__.py
│   ├── schemas.py            # pydantic wire models
│   ├── app.py                # FastAPI routes + WS
│   └── main.py               # `python -m server.main`
├── ui/                       # Vite + React + TS + Tailwind v4
└── tests/
    ├── conftest.py
    ├── test_abi.py
    ├── test_bindings.py
    ├── test_sampler.py
    ├── test_kv_manager.py
    ├── test_determinism.py   # Gate 1
    ├── test_tree.py
    ├── test_forking.py       # Gate 2
    ├── test_actor.py
    ├── test_api.py
    ├── test_ws_client.py     # Gate 3
    └── test_export.py
```

---

### Task 0: Toolchain, vendored binaries, ABI guard

**Files:**
- Create: `scripts/fetch_llama.sh`, `tools/abi_probe.c`, `tests/test_abi.py`, `tests/conftest.py`, `pyproject.toml`, `requirements.txt`, `Makefile`, `.gitignore`
- Create (repo copy): `docs/superpowers/specs/2026-12-14-rewindllm-design.md`
- Modify: none

**Interfaces:**
- Produces: `scripts/fetch_llama.sh` placing libs in `third_party/llama-b6500/lib/` and headers in `third_party/llama-b6500/include/`; pytest fixtures `lib_dir`, `model_path`, `model`, `ctx` in `tests/conftest.py`.

- [ ] **Step 1: Write `tools/abi_probe.c`**

Prints `sizeof` and `offsetof` for `llama_batch`, `llama_model_params`, `llama_context_params`, `llama_token_data`, `llama_token_data_array`, `llama_sampler_chain_params` — one `KEY=VALUE` per line, values matching the design doc's table.

- [ ] **Step 2: Write the failing test `tests/test_abi.py`**

```python
def test_struct_sizes(probe_output):
    assert probe_output["sizeof llama_batch"] == 56
    assert probe_output["offsetof llama_batch.logits"] == 48
    assert probe_output["sizeof llama_context_params"] == 120
    assert probe_output["offsetof llama_context_params.n_seq_max"] == 12
    assert probe_output["sizeof llama_model_params"] == 72
```

`probe_output` fixture compiles `tools/abi_probe.c` with `gcc -I<include> -o <tmp>/abi` and parses it; if `gcc` is missing it **fails with an instruction** (`pytest.fail`), never skips — checklist rule T2.

- [ ] **Step 3: Run it, expect failure** — `uv run pytest tests/test_abi.py -v` → FAIL (`fetch_llama.sh` not run yet, headers missing).

- [ ] **Step 4: Write `scripts/fetch_llama.sh` and run it**

Downloads `https://github.com/ggml-org/llama.cpp/releases/download/b6500/llama-b6500-bin-ubuntu-x64.zip`, checks the pinned sha256, extracts `libllama.so`, `libggml.so`, `libggml-base.so`, `libggml-rpc.so` and all `libggml-cpu-*.so` into `third_party/llama-b6500/lib/`, then fetches headers from `https://raw.githubusercontent.com/ggml-org/llama.cpp/b6500/{llama,ggml}/include/*.h`. Idempotent; `set -euo pipefail`.

- [ ] **Step 5: Write `pyproject.toml` / `requirements.txt`, create venv, install**

`uv venv --python 3.14 && uv pip install -r requirements.txt`. Pin: `numpy==2.5.5`, `lz4==4.4.5`, `fastapi==0.168.0`, `uvicorn==0.56.0`, `websockets==17.4`, `orjson==3.13.0`, `pytest==9.2.0`, `httpx==0.29.0`.

- [ ] **Step 6: Run tests, expect pass** — `uv run pytest tests/test_abi.py -v` → PASS. Then `git init && git add -A && git commit -m "chore: scaffold, pin llama.cpp b6500, guard ABI"`.

---

### Task 1: ctypes bindings — model, vocab, context, single-token decode

**Files:**
- Create: `engine/__init__.py`, `engine/llama_bindings.py`, `tests/test_bindings.py`

**Interfaces:**
- Produces:
  - `load_libraries(lib_dir: Path) -> None` — loads `libggml-base.so`, `libggml.so` (`RTLD_GLOBAL`), calls `ggml_backend_load_all_from_path(str(lib_dir))`, then `libllama.so`; installs **real no-op log callbacks** via `llama_log_set` AND `ggml_log_set` (b6500's header states that passing NULL logs *everything* to stderr, so NULL is not a silencer); idempotent. Raises `RuntimeError: no backends are loaded` when the backend scan finds nothing, instead of letting llama.cpp abort.
  - `class Model: __init__(path: str, n_gpu_layers: int = 0); .vocab -> Vocab; .meta: dict[str,str]; .close()`
    and the architecture dims read from the C API — **never from `meta` strings**:
    `.n_layer`, `.n_head`, `.n_head_kv`, `.n_embd`, `.head_dim` (`n_embd // n_head`), `.n_swa`,
    `.n_ctx_train`, `.n_params`, `.rope_type`, `.desc`.
  - `class Vocab: .n_tokens -> int; .tokenize(text: str, add_special: bool = True) -> list[int]; .token_to_piece(tid: int) -> bytes; .is_eog(tid: int) -> bool`
  - `class Context: __init__(model: Model, n_ctx=1024, n_batch=64, n_ubatch=64, n_seq_max=8, n_threads=4); .decode(tokens: Sequence[int], pos0: int, seq_id: int) -> None; .last_logits() -> np.ndarray; .seq_rm(seq_id, p0, p1=-1) -> bool; .seq_cp(src, dst); .seq_get_size(seq_id) -> int; .seq_get_data(seq_id) -> bytes; .seq_set_data(buf: bytes, seq_id) -> int; .close()`

- [ ] **Step 1: Write failing tests** — `test_vocab_size`, `test_tokenize_roundtrip` (`tokenize("hello world")` → `token_to_piece` concat decodes back, ignoring added specials), `test_decode_one_token` (`decode([11], 0, 0)`; `last_logits()` shape `(151936,)`, all finite), `test_batch_chunking` (decode 200 tokens with `n_batch=64` returns None and last logits finite).
- [ ] **Step 2: Run** — FAIL (module missing).
- [ ] **Step 3: Implement** the structs (fields in exact header order, sizes asserted in `__init_subclass__`-free module-level `assert ctypes.sizeof(...) == N`), the symbol table with `argtypes`/`restype` for every function used, and the three classes. `decode()` must chunk into `n_batch` slices, zero `logits[i]` for all i, set `logits[-1]=1` only on the final slice, and set `n_seq_id[i]=1`, `seq_id[i][0]=seq_id`, `pos[i]=pos0+i`. `last_logits()` returns `np.ctypeslib.as_array(ptr, shape=(n_vocab,)).copy()`.
- [ ] **Step 4: Run** — PASS (≈3 s).
- [ ] **Step 5: Commit** — `feat(engine): ctypes bindings for llama.cpp b6500`.

---

### Task 2: Explicit sampler and entropy

**Files:** Create `engine/sampler.py`, `tests/test_sampler.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class SamplerConfig: temperature: float = 0.8; top_k: int = 40; top_p: float = 0.95; min_p: float = 0.05; seed: int = 0
  @dataclass(frozen=True)
  class Candidate: token_id: int; text: str; logit: float; prob: float; logprob: float; rank: int
  def softmax(logits: np.ndarray, temperature: float) -> np.ndarray          # float64, temperature==0 -> one-hot argmax
  def apply_top_k(probs, k: int) -> np.ndarray                               # zero outside top-k
  def apply_top_p(probs, p: float) -> np.ndarray                             # keep smallest set with cumsum >= p
  def apply_min_p(probs, min_p: float) -> np.ndarray                         # drop p_i < min_p * max(probs)
  def entropy_bits(probs: np.ndarray) -> float
  def candidates(logit_row: np.ndarray, probs: np.ndarray, k: int = 10) -> list[Candidate]
  def sample(probs: np.ndarray, rng: np.random.Generator) -> int
  ```
- Consumes: nothing from Task 1.

- [ ] **Step 1: Failing tests** — `test_temperature_zero_is_argmax`, `test_uniform_entropy` (probs uniform over 8 → `entropy_bits == 3.0` exact), `test_top_k_masks_tail` (sum of masked probs == 1 after renormalise, count non-zero == k), `test_top_p_keeps_minimal_set` (synthetic 4-token dist [0.5,0.3,0.15,0.05], p=0.8 → 2 non-zero), `test_min_p_drops_tiny` (min_p=0.1 on [0.6,0.3,0.05,0.05] → 2 non-zero), `test_same_seed_same_draw` (PCG64(7) twice → identical ids over 100 draws), `test_candidates_sorted_descending`.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** with float64 throughout, `np.argsort(kind="stable")` so ties break by token id, renormalisation after masking, and `temperature==0` short-circuit returning a one-hot at `np.argmax` (documented as the deterministic greedy path).
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** — `feat(engine): explicit NumPy sampler with entropy`.

---

### Task 3: KV manager — seq pool, snapshots, restore, resume

**Files:** Create `engine/kv_manager.py`, `tests/test_kv_manager.py`

**Interfaces:**
- Consumes: `Context` from Task 1.
- Produces:
  ```python
  @dataclass(frozen=True)
  class KVBlob: blob_id: str; seq_id: int; epoch: int; revision: int
                upto_pos: int; n_tokens: int; raw_bytes: int
                fingerprint: str; snapshot_ms: float   # snapshot_ms is a COST, not a timestamp
  # identity is frozen: storage state (data/disk_path/pins/last_used) lives in a
  # manager-private entry keyed by blob_id, so a caller cannot forge a blob by
  # assigning upto_pos into a payload that does not have that many cells.
  @dataclass(frozen=True)
  class ContextTelemetry: n_ctx: int; n_batch: int; n_ubatch: int; n_seq_max: int
                          n_threads: int; kv_bytes_total: int; model_desc: str
  class SeqPool(n_seq_max: int, ctx: Context):   # ctx required: release() must wipe
      acquire() -> int; release(seq: int); live() -> list[int]; epoch(seq: int) -> int
  @dataclass
  class SnapshotStats: count: int; live_bytes: int; disk_bytes: int; evictions: int; hits: int
                       disk_capped: int
  class KVManager(ctx: Context, budget_bytes: int = 512*2**20,
                  spill_dir: Path = Path(".rewind/snapshots"), pool: SeqPool | None = None,
                  max_disk_bytes: int = 2*2**30, fingerprint: str | None = None,
                  bytes_per_token: int | None = None):   # budget/telemetry only, never correctness
      # the manager OWNS mutation: it is the only way revision and tail stay true
      decode(seq_id: int, tokens: Sequence[int], pos0: int, logits_last: bool = True) -> None
      last_logits() -> np.ndarray                    # the only logits access; `ctx` is private
      seq_rm(seq_id: int, p0: int) -> bool           # SUFFIX truncation only; no p1
      seq_cp(src: int, dst: int) -> None             # FULL copy only; partial aborts ggml
      fork_from_blob(dst_seq: int, blob: KVBlob) -> None   # the only legal cross-epoch transfer
      snapshot(seq_id: int, upto_pos: int | None = None) -> KVBlob   # None == live tail
      restore(seq_id: int, blob: KVBlob) -> float           # seconds; seq_rm + set_data
      resume(seq_id: int, blob: KVBlob, last_token: int, last_pos: int) -> np.ndarray  # restore + 1 fwd -> logits
      tail(seq_id: int) -> int | None; revision(seq_id: int) -> int
      telemetry() -> ContextTelemetry   # scalars only; no path to the live Context exists
      get(blob_id: str) -> KVBlob | None
      restore_by_id(seq_id: int, blob_id: str) -> float
      resume_by_id(seq_id: int, blob_id: str, last_token: int, last_pos: int) -> np.ndarray
      drop(blob_id: str); stats() -> SnapshotStats; enforce_budget(); close()
      pin(blob_id: str) / unpin(blob_id: str)               # visible-path refcount blocks eviction
      .fingerprint -> str          # sha256[:16] over model source+desc+dims+n_ctx+n_seq_max+build
  def predict_kv_bytes_per_token(n_layer: int, n_head_kv: int, head_dim: int) -> int   # pure
  def effective_ctx(n_ctx: int, n_swa: int) -> int                                   # SWA cap
  def measure_kv_bytes_per_token(ctx: Context, seq_id: int, n_tokens: int) -> int     # state_seq_get_size
  def snapshot_every_default(bpt: int, n_ctx: int, budget_bytes: int) -> int
  def ceiling_bytes(bpt: int, n_ctx: int, available_ram: int, config_budget: int) -> int
  ```

- [ ] **Step 1: Failing tests** — `test_snapshot_roundtrip` (decode 20 tokens, snapshot, scribble KV by decoding 5 more, restore, next logits equal the snapshot-time logits within `np.array_equal` after rebuilding), `test_blob_size_per_token` (**measured**: 32 tokens → 394,204 B raw = 12,318 B/token, i.e. predicted 12,288 + a 30 B header; assert 12,000–12,500 B/token), `test_restore_under_15ms` (loop 20 restores, assert median < 0.015 s — **measured 0.06 ms median, 0.24 ms max**, so this passes with three orders of magnitude to spare), `test_lz4_framing_not_compression` (**measured reality**: LZ4 buys only ~1.025× on fp16 KV — 394,204 B → 384,769 B at level 1, 384,391 B at level 3 — so assert `1.0 < raw/compressed < 1.15` and print the ratio; the design deliberately does not claim compression as a memory lever), `test_budget_evicts_and_spills` (budget 64 KB → evictions > 0 and a file exists in spill dir), `test_seqpool_exhaustion` (acquire 8 ok, 9th raises `RuntimeError`), `test_kv_bytes_formula_matches_measured` (for the 0.5B at **32 tokens**: `predict_kv_bytes_per_token(model.n_layer, model.n_head_kv, model.head_dim)` == `measure_kv_bytes_per_token(ctx, seq, n_tokens)` ± 32 B), `test_predict_pure_dims` (24×2×64 → 12,288; 36×8×128 → 147,456; a Gemma-like 42×2×256 with `n_swa=4096` → `effective_ctx(8192, 4096) == 4096`), `test_measured_overrides_predicted` (fake blob 4× smaller than predicted → `snapshot_every_default` uses the measured value, and the divergence is logged), `test_snapshot_every_defaults` (measured from the corrected prefix-cost formula at a 512 MiB budget: 0.5B/64 → 1; 0.5B/512 → 6; 7B/512 → 28; 4B/512 → 72 → capped 64 with a warning; 4B/2048 → capped 64 with the "full path cannot be resident" warning), `test_pinned_blob_not_evicted` (pin the oldest blob, blow the budget, assert it survives and the eviction count matches).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement.** `snapshot` = two-sided bound check → `seq_get_data` → store **raw** bytes in `KVBlob.data`. `restore` = length check → `seq_rm(seq, blob.upto_pos+1, -1)` → `seq_set_data` → set the lease's `lineage` **after** the C call succeeds → record elapsed. `resume` = `restore` then `seq_rm(seq, last_pos, -1)`, `ctx.decode([last_token], last_pos, seq)` (single-element token list), and return logits. LRU order kept as an `OrderedDict[blob_id, KVBlob]`; **LZ4 exists only in the spill file** (`lz4.frame.compress` on write, decompress in exactly one place on reload, file unlinked afterwards) — keeping a frame in `data` and handing it to `seq_set_data` is the defect this task exists to avoid, since `seq_set_data` then returns 0 and the restore silently does nothing. `Context.seq_set_data` therefore **raises** when the returned byte count differs from `len(buf)`; that raise is the guard, not a post-hoc assertion in the manager.

Blob ids must identify cells, not just a location: `blob_id` keys on `(seq_id, epoch, revision, upto_pos)`, where the **manager owns every mutation** and bumps `revision` on each `decode`/`seq_rm`/`seq_cp`/`restore`/`resume`. Reuse on an exact key hit is then provably the same cells. Do not key on `lineage` or on `(seq, pos)`: a restore-only trigger misses forward decodes, so restoring one ancestor and decoding two continuations yields the same id for different cells — the fork-from-same-ancestor collision, measured as a 151,936-float divergence. Because the manager owns decode it also knows the exact live tail, so `snapshot(seq, upto_pos=None)` takes the tail, an explicit `upto_pos` must equal it, and there is **no arithmetic bound**: the real header is `588 + 4·n_seq_max + 12·n` (measured 1,364 B at 64 tokens rising to 49,748 B at 4,096), so any `bytes_per_token`-derived limit drifts by 12 B/token and rejects a legitimate exact-tail snapshot. `bytes_per_token` is for budget policy and telemetry only. `pin`/`unpin` bump a counter in `_pins`; `enforce_budget` skips any blob with `pins > 0` and, if that still leaves the budget blown, raises `MemoryBudgetError` rather than evicting a pinned blob. `predict_kv_bytes_per_token` is a pure function of three ints; `measure_kv_bytes_per_token` divides `llama_state_seq_get_size(ctx, seq)` by `n_tokens` and is the **authority** — the session caches it and uses it for both policies, logging the predicted/measured delta once per model (that delta is how an MLA model, whose compressed latent KV the formula overestimates, gets the right ceiling without a per-architecture branch). **State blobs always carry a header**, measured: 20 B for a pristine seq, 616 B at `n_ctx=256` with 1 token, ~1.4 KB at `n_ctx=1024` with 68 tokens — so measure at `n_tokens ≥ 16` (below that the header dominates and the per-token figure is inflated); the ±32 B formula test is therefore specified at 16+ tokens, not 1. Architecture dims come from `Model`'s C-API accessors, never from `meta` strings, because `meta` keys differ across exporters.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** — `feat(engine): LZ4 KV snapshots, seq pool, sub-ms restore`.

---

### Task 4: Tracer — the token loop

**Files:** Create `engine/tracer.py`, `tests/test_tracer.py`

**Interfaces:**
- Consumes `Model`, `Context`, `KVManager`, `SamplerConfig`, sampler functions.
- **The tracer never calls `ctx.decode`/`ctx.seq_rm` directly** — `KVManager.decode`/`seq_rm` are the only mutation paths, because the manager's `revision` and `tail` accounting is what makes blob ids name cells. Constructing a `Context` and handing it to both is fine; bypassing the manager is a bug that will resurface as a stale snapshot in Phase 2.
- Produces:
  ```python
  class BlobGone(RuntimeError): ...        # node's KV was evicted: caller must recompute or fork elsewhere
  @dataclass(frozen=True)
  class RngState: bit_generator: str; state: int; inc: int
                  has_uint32: int = 0; uinteger: int = 0
                  to_state() -> dict            # shape np.random.Generator.bit_generator.state wants
                  from_state(d: dict) -> RngState
  @dataclass(frozen=True)
  class StepResult: token_id: int; token_text: str; token_bytes: bytes
                    pos: int             # position the NEXT token will occupy
                    logit: float; prob: float; logprob: float   # NATIVE: softmax(logits, T=1)
                    candidates: tuple[Candidate, ...]   # top-10 by raw logit, native probs
                    entropy: float       # base-2 over the NATIVE distribution
                    rng_state: RngState  # frozen, post-draw
                    cfg: SamplerConfig
  class Tracer(kv: KVManager, model: Model, cfg: SamplerConfig):   # NO ctx parameter
      set_config(cfg: SamplerConfig, reseed: bool = True) -> None
      prefill(seq_id: int, tokens: list[int]) -> StepResult
      append(seq_id: int, token_id: int) -> StepResult       # pos DERIVED from kv.tail(), never passed
      resume_at(seq_id: int, blob_id: str, forced_token_id: int, rng_state: RngState) -> StepResult
      last_logits() -> np.ndarray
  ```
  `StepResult` carries **no ndarray**: a frozen dataclass holding a buffer is not frozen, and a frozen
  result holding a mutable `dict` is no better — hence `RngState`. **No `step_index`:** a counter that
  resets on `prefill`/`resume_at` cannot be a branch ordinal (it produced 0,1,2 for two sequences'
  first two steps); the tree derives `parent.step_index + 1` from the DAG it actually owns.
  **Two distributions, not one:** telemetry comes from the native `softmax(logits, T=1)` so it is
  invariant to `cfg`, and sampling from `build_probs(cfg)`. Deriving telemetry from the sampler's
  post-mask support made greedy steps report `entropy = 0.0` and `candidates = [1.0, 0.0, …]`, which
  is the opposite of a useful uncertainty heatmap. Reuse one array for both only when `cfg` is a
  no-op (`temperature==1, top_k==0, top_p==1, min_p==0`).
  Position rule: `prefill` decodes `tokens` at `0..n-1`; the returned `StepResult.pos` is `n` and its token is the token *chosen to be decoded at* `n`. `append(seq, token_id)` takes `pos = kv.tail(seq) + 1`, decodes that token there, and returns the next decision with `pos + 1`.

- [ ] **Step 1: Failing tests** — `test_prefill_returns_first_token` (pos == len(prompt)), `test_append_increments_pos`, `test_telemetry_fields` (10 candidates strictly descending by prob with ties broken by lowest id, entropy within `[0, log2(151936)]`, `token_bytes` non-empty, `token_text` matches `token_to_piece`), `test_greedy_telemetry_is_not_one_hot` (at `temperature=0`: entropy `> 0.5` bits, not one-hot, selected token is the native argmax), `test_telemetry_is_invariant_to_sampler_config` (same prefix at `temperature=0` vs `1.2` → candidates and entropy equal to 1e-12), `test_rng_state_is_immutable`, `test_logprob_is_log_of_prob`, `test_resume_reproduces_continuation` (snapshot at step 4, continue to 8, `resume_at` with the step-4 `rng_state` and the step-5 token, then `append` to 8 gives identical ids), `test_blob_gone_raises`, `test_result_is_frozen`, `test_tracer_exposes_no_context`.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** the loop. `StepResult` keeps no raw row — `kv.last_logits()` is the only accessor. Two distributions per step: native `softmax(row, 1.0)` feeds candidates/entropy/`prob`, and `build_probs(row, cfg)` feeds the draw — with a single array reused only when `cfg` is a no-op.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** — `feat(engine): token-by-token tracer with telemetry`.

---

### Task 5: **Gate 1 — determinism and replay**

**Files:** Create `tests/test_determinism.py`

**Interfaces:**
- Consumes `Tracer.prefill(seq_id, tokens)`, `Tracer.append(seq_id, token_id)`, `Tracer.resume_at(seq_id, blob_id, forced_token_id, rng_state)`, `Tracer.last_logits()`, `KVManager.snapshot(seq_id)` / `restore_by_id(seq_id, blob_id)` / `tail(seq_id)`, `RngState`.
- Produces: no new library code. **Gate 1 needs no new API** — `resume_at` already restores, decodes the forced token and draws, so a replay is expressible today. If an implementer feels it needs `sample_from_logits`, that is a sign the replay was written wrong: the row is `Tracer.last_logits()` after the restore step.

- [ ] **Step 1: Write the gate test**

The gate has two halves, because the spec asks for two different proofs. Token equality alone can hide a KV bug (a wrong cache usually still samples the same near-argmax token at 0.8 temperature); logit equality alone does not prove the *branch* replays. Assert both.

```python
PROMPT = "<|im_start|>user\nExplain KV cache briefly.<|im_end|>\n<|im_start|>assistant\n"
N_TOKENS, SNAPSHOT_AT = 50, 20

@pytest.mark.parametrize("cfg", [SamplerConfig(temperature=0.0),
                                 SamplerConfig(temperature=0.8, top_k=40, top_p=0.95,
                                               min_p=0.05, seed=1234)])
def test_replay_is_bit_identical(tracer, kv, prompt_ids, cfg):
    tracer.set_config(cfg, reseed=True)
    results = [tracer.prefill(0, prompt_ids)]
    for _ in range(N_TOKENS - 1):
        results.append(tracer.append(0, results[-1].token_id))
    # snapshot taken mid-run in the loop below, not after it
```

Concretely, the test must do a **single** pass that snapshots at `SNAPSHOT_AT` and keeps going, then rewinds:

1. `prefill` → `results[0]` (pos `base`), `toks = [results[0].token_id]`.
2. For `i` in `1..N_TOKENS-1`: before appending, if `i == SNAPSHOT_AT` then `blob = kv.snapshot(0)` and `row_at_snapshot = kv.last_logits().copy()` (the row that samples `toks[SNAPSHOT_AT]`). Append; record.
3. After the loop: `assert blob.n_tokens == base + SNAPSHOT_AT`, `assert kv.tail(0) == base + N_TOKENS - 1`.
4. `t0 = perf_counter(); kv.restore_by_id(0, blob.blob_id); kv_ms = ...` — assert `kv_ms < 15.0` and print `kv_ms` beside `resume_ms`.
5. `replay = tracer.resume_at(0, blob.blob_id, results[SNAPSHOT_AT].token_id, results[SNAPSHOT_AT].rng_state)`; then continue appending to `N_TOKENS`.
6. `assert replay.token_id == results[SNAPSHOT_AT + 1].token_id`, `assert replay.rng_state == results[SNAPSHOT_AT + 1].rng_state`, and `np.array_equal(tracer.last_logits(), row_after_snapshot)` where `row_after_snapshot` was captured as `results[SNAPSHOT_AT + 1]`'s row during the original pass — i.e. assert **`np.count_nonzero(a != b) == 0`**, printed explicitly so a near-miss is visible.
7. `assert replayed == toks[SNAPSHOT_AT + 1:]` — 100% token identity for the remaining ~29 steps.

- [ ] **Step 2: Run** — `pytest tests/test_determinism.py -v -s`. Expect FAIL only for wiring mistakes at first; the gate is expected to pass, since a reviewer's independent probe already passed it at 30 and 100 tokens (design §9). If it fails, the test is wrong before the engine is — say so in the report rather than changing `engine/`.

- [ ] **Step 3: Add the three tests that make the gate non-vacuous**

```python
def test_gate_would_catch_a_lost_kv()        # sep_rm(0,0) before restore -> replay diverges
def test_sibling_branch_from_same_blob_differs()   # same blob, different forced token -> differs
def test_interval_snapshot_does_not_disturb_a_live_sequence()  # snapshot seq 0 while seq 1 advances
```
`test_gate_would_catch_a_lost_kv` must perform the wipe between the two passes and assert the replay **does not** match — proving the assertions can fail on this machine. Keep it in the suite; a gate that cannot fail is decoration.

- [ ] **Step 4: Run** — PASS. Report `kv_ms` and `resume_ms` from your own run, and note the machine load (the rebuild measured 39–221 ms across runs, so a number without a load note is not comparable).

- [ ] **Step 5: Commit** — `test(engine): gate 1 — bit-exact replay after KV restore`.

---

### Task 6: Session tree and fork

**Files:** Create `engine/tree.py`, `tests/test_tree.py`

**Interfaces:**
- Consumes `StepResult`, `RngState`, `SamplerConfig`, `KVManager`, `Tracer`.
- Produces:

```python
@dataclass(frozen=True)
class TokenNode:
    node_id: str
    parent_id: str | None
    step_index: int          # 0-based WITHIN its branch: always parent.step_index + 1
    pos: int                 # absolute KV position of this token
    token_id: int
    token_text: str
    token_bytes: bytes
    logit: float; prob: float; logprob: float
    candidates: tuple[Candidate, ...]
    entropy: float
    rng_state: RngState
    cfg: SamplerConfig
    kv_blob_id: str | None   # None == no durable KV (never snapshotted, or evicted)
    created_ms: float

class SessionTree:                       # PURE DATA: no engine handle, no Context, no KVManager
    __init__(session_id: str, prompt_tokens: list[int])
    add_node(parent_id: str | None, result: StepResult, blob_id: str | None) -> TokenNode
    get(node_id: str) -> TokenNode
    path_to(node_id: str) -> list[TokenNode]
    children(node_id: str) -> list[str]
    active() -> TokenNode | None; set_active(node_id: str) -> None
    to_wire() -> dict
    __len__() -> int

def fork_branch(tree: SessionTree, kv: KVManager, tracer: Tracer, seq_id: int,
                node_id: str, forced_token_id: int,
                cfg: SamplerConfig | None = None) -> TokenNode
```

- **Why `fork_branch` is a function and not a method.** The tree must stay a pure data structure so its tests need no model, and so no live engine object is reachable from it (the lesson of design §7.7). The fork is explicit about its three dependencies at the call site: restore `node.kv_blob_id` via `tracer.resume_at(seq_id, ...)` with the node's `rng_state`, then record the result under `node_id` as parent. `step_index` is derived (`parent.step_index + 1`), never passed: the tracer no longer owns an ordinal because it cannot know it after a resume.

- [ ] **Step 1: Failing tests** — `test_path_to_root` (root → child → grandchild, `step_index` 0/1/2), `test_two_children_of_one_parent` (both `step_index == parent.step_index + 1`, different token ids, no shared state), `test_fork_from_same_node_is_not_a_cycle`, `test_to_wire_shape` (keys `session_id`, `prompt_tokens`, `nodes`, `edges`, `active_node_id`; every value JSON-serialisable: `token_bytes` base64, `candidates` as dicts, **no ndarray and no `KVBlob` anywhere**), `test_ids_are_monotonic_and_never_reused`, `test_node_is_frozen` (`FrozenInstanceError` on assignment), `test_step_index_derived_from_parent`, `test_kv_blob_id_none_is_allowed_and_survives_wire`.

- [ ] **Step 2: Run** — FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement** the tree as above; ids `n0001…` zero-padded monotonic; `children` insertion-ordered; `to_wire()` emits primitives only.

- [ ] **Step 4: Run** — PASS.

- [ ] **Step 5: Add the fork function and its model-backed tests** in `tests/test_tree_fork.py` — `test_fork_restores_parent_and_creates_child` (child token is the forced one, `pos == parent.pos + 1`, parent bytes unchanged), `test_fork_with_evicted_blob_raises_blob_gone` (drop the blob, then fork → `BlobGone`, tree unchanged), `test_fork_needs_a_fresh_lease` (occupied destination → `ValueError`, tree unchanged). Run, PASS, then commit.

- [ ] **Step 6: Commit** — `feat(engine): session tree with derived step ordinals and explicit fork`.

---

### Task 7: **Gate 2 — three-way fork, no corruption, no leaks**

**Files:** Create `tests/test_forking.py`

**Interfaces:**
- Consumes `Tracer`, `KVManager`, `SeqPool`, `SessionTree`, `fork_branch`, `BlobGone`. No new library code: like Gate 1, this is a test-only gate over the API that exists (`SessionCore` arrives in Task 8, not here).
- Fixture: `n_ctx=2048, n_seq_max=4` (per-sequence capacity 512), `budget_bytes=512 MiB`, pool of 4. The parent holds lease 0 and the three forks hold 1, 2, 3.

- [ ] **Step 1: Write the gate** — generate 10 tokens on seq 0 (prefill + 9 appends) recording every node in the tree; snapshot the node at step 9 (`parent_blob`); capture `parent_row = tracer.last_logits().copy()` and `parent_bytes = ctx.seq_get_data(0)`.

```python
def test_three_forks_are_independent(...):
    cands = parent_node.candidates[:3]
    forks = [fork_branch(tree, kv, tracer, pool.acquire(), parent_node.node_id, c.token_id)
             for c in cands]
```

- [ ] **Step 2: Assert, in this order**
  1. **Independence**: three distinct `node_id`s, three distinct `kv_blob_id`s, `forced_token_id` == the three candidate ids, all three `parent_id == parent_node.node_id`, and `step_index == parent.step_index + 1`.
  2. **Parent untouched**: `ctx.seq_get_data(0) == parent_bytes` byte-for-byte, `kv.tail(0)` unchanged, and a parent `resume_at` still reproduces `parent_row` bitwise (`count_nonzero == 0`).
  3. **Three histories**: each branch appends 5 tokens; the three 5-token continuations are pairwise different, and each branch's token sequence (path with `forced_token_id` substituted) matches what was decoded.
  4. **No cross-contamination**: wipe branch A's lease, `restore_by_id` A's blob, rebuild, and compare logits to A's recorded row (`0` differing) and to B's row (`151936` differing).
  5. **Repeatability**: orphan a lease (release + re-acquire), fork the same parent with the same forced token and same cfg → identical continuation tokens as the first fork of that candidate.
  6. **Accounting**: `stats()` conservation `live_bytes + disk_bytes == sum(raw_bytes of every blob the test created)`, `live_bytes <= budget_bytes`, `count` == expected.
  7. **Bounded memory**: 20 × (acquire → `fork_from_blob` → release) leaves `VmRSS` growth `< 40 MiB` (read `/proc/self/status` before and after, `gc.collect()` between).

- [ ] **Step 3: Run** — FAIL first (no `tests/test_forking.py`).
- [ ] **Step 4: Run** — PASS. Print the three continuations, the conservation numbers and the RSS delta.
- [ ] **Step 5: Commit** — `test(engine): gate 2 — three-way KV fork independence`.

---

### Task 8: Engine actor thread

**Files:** Create `engine/actor.py` (thread layer), `tests/test_actor.py`

**Interfaces:**
- Consumes `SessionCore`.
- Produces:
  ```python
  @dataclass class Command: op: Literal["start","pause","step","resume","rewind","fork","swap_active","export","close"]; args: dict
  class EngineActor:
      __init__(core: SessionCore, loop: asyncio.AbstractEventLoop = None)
      start() -> None; stop(timeout: float = 5.0) -> None
      submit(cmd: Command) -> None
      events: asyncio.Queue            # consumer-facing
  ```
  Events emitted as dicts: `{"type": "node", "seq": n, "node": {...}}`, `{"type":"state","state":"running|paused|done"}`, `{"type":"tree", ...}`, `{"type":"telemetry", ...}`, `{"type":"error","error": "..."}`, `{"type":"done","reason":"max_tokens|eog|stopped"}`.

- [ ] **Step 1: Failing tests** — `test_start_streams_nodes` (start with max_tokens=5 → 5 node events then done), `test_pause_stops_within_one_token`, `test_step_advances_exactly_one`, `test_fork_mid_stream_emits_tree`, `test_stop_joins_thread` (no thread left running), `test_error_event_on_overflow` (max_tokens > n_ctx → error + done, no exception escapes).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement**: `queue.Queue` for commands, `asyncio.run_coroutine_threadsafe(self.events.put(...), loop)` for events, a `threading.Event` for pause, `daemon=False` thread, `stop()` sending a `close` command and `join()`.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** — `feat(engine): single-threaded engine actor with async bridge`.

---

### Task 9: FastAPI server

**Files:** Create `server/__init__.py`, `server/schemas.py`, `server/app.py`, `server/main.py`, `tests/test_api.py`

**Interfaces:**
- Consumes `EngineActor`, `SessionCore`, `SessionTree`.
- Produces: `create_app(session_factory: Callable[[dict], SessionCore]) -> FastAPI` with `POST /sessions`, `GET /sessions/{id}/tree`, `POST /sessions/{id}/export`, `GET /healthz`, `WS /sessions/{id}/stream`.

- [ ] **Step 1: Failing tests** (`httpx.ASGITransport`, no real socket) — `test_create_session_returns_ids_and_prompt_tokens`, `test_tree_after_start`, `test_healthz_reports_rss_and_snapshot_bytes`, `test_export_json_attachment`, `test_ws_rejects_unknown_session` (404 on connect).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** the routes, pydantic models in `schemas.py`, one actor per session in an app-level registry with a lock, `orjson` responses, and a `lifespan` that stops all actors on shutdown.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** — `feat(server): REST + WS surface over the engine actor`.

---

### Task 10: **Gate 3 — WebSocket step and pause→fork**

**Files:** Create `tests/test_ws_client.py`

- [ ] **Step 1: Write the gate test** using a real `uvicorn.Server` on port 0 in a thread. Keep it a **synchronous** pytest function that calls `asyncio.run(...)` on the whole scenario: no `pytest-asyncio` dependency, and no event-loop fixture to fight.

```python
def test_step_then_pause_then_fork(server):
    asyncio.run(_scenario(server))

async def _scenario(server):
    async with websockets.connect(f"ws://127.0.0.1:{server.port}/sessions/{sid}/stream") as ws:
        await ws.send(json.dumps({"op": "start", "args": {"max_tokens": 50}}))
        nodes = []
        while len(nodes) < 5:
            msg = json.loads(await ws.recv())
            if msg["type"] == "node":
                nodes.append(msg["node"])
        await ws.send(json.dumps({"op": "pause"}))
        # drain until state==paused
        ...
        target = nodes[-1]
        alt = target["top_candidates"][1]["token_id"]
        await ws.send(json.dumps({"op": "fork", "args": {"node_id": target["node_id"], "token_id": alt}}))
        got = await collect_until(ws, "tree")
        assert len(got["nodes"]) >= len(nodes) + 1
        assert any(n["parent_id"] == target["node_id"] for n in got["nodes"])
```

- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** whatever the test exposes as missing (expected: fork must be allowed while paused; `tree` event must be emitted after fork; `pause` must be acknowledged with `state`).
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** — `test(server): gate 3 — ws step, pause, fork`.

---

### Task 11: Trace export (JSON + SQLite)

**Files:** Create `engine/export.py`, `tests/test_export.py`

**Interfaces:**
- Produces: `export_json(tree, path: Path) -> Path`, `export_sqlite(tree, path: Path) -> Path`, `load_sqlite(path: Path) -> SessionTree` (roundtrip for tests).

- [ ] **Step 1: Failing tests** — `test_json_roundtrip` (12-node tree → file → `json.load` → node count and edges match), `test_sqlite_schema` (tables `sessions, nodes, candidates, snapshots` exist with the documented columns), `test_sqlite_roundtrip`.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement**; candidates stored as rows (not a blob) so SQL can answer "which token did the model almost choose" — that is the point of the export.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** — `feat(engine): JSON and SQLite trace export`.

---

### Task 12: UI scaffold and live transport

**Files:** Create `ui/package.json`, `ui/vite.config.ts`, `ui/index.html`, `ui/src/{main.tsx,App.tsx,index.css}`, `ui/src/api/ws.ts`, `ui/src/store/session.ts`, `ui/tsconfig.json`

**Interfaces:**
- Produces: `connect(sessionId: string, base?: string): WsClient` with `send(op, args)`, `on(handler)`, auto-reconnect with backoff, frame de-dup by `seq`; zustand store `useSession` with `nodes`, `edges`, `activeNodeId`, `status`, `telemetry`, and actions `applyNode`, `applyTree`, `setStatus`.

- [ ] **Step 1: Scaffold** `npm create vite@latest ui -- --template react-ts`; add `tailwindcss` + `@tailwindcss/vite`, register the plugin in `vite.config.ts`, `@import "tailwindcss";` in `index.css` (v4 has no config file); add `zustand`.
- [ ] **Step 2: Write `test_ws_client`-style failing check** — `npm run build` fails until `App.tsx` imports the store/transport.
- [ ] **Step 3: Implement** transport + store + a minimal `App` that connects and prints node count.
- [ ] **Step 4: Run** — `cd ui && npm run build` → PASS (typecheck included).
- [ ] **Step 5: Commit** — `feat(ui): vite+react+tailwind4 scaffold with ws transport`.

---

### Task 13: Token stream heatmap and transport controls

**Files:** Create `ui/src/components/{TokenStream.tsx,TokenPill.tsx,Controls.tsx}`, `ui/src/lib/entropyColor.ts`; Modify `ui/src/App.tsx`

**Interfaces:**
- Produces: `<TokenStream nodes edges activeNodeId onSelect />`, `<TokenPill node selected onClick />`, `<Controls status onOp />`, `entropyColor(hBits: number): string` (green < 0.8, amber < 1.8, red ≥ 1.8 — thresholds in one place).

- [ ] **Step 1: Failing check** — `npm run build` fails (components missing).
- [ ] **Step 2: Implement** a horizontally wrapping list of pills on the active path only, `title` showing `token_id`, `prob`, `entropy`; clicking selects; controls fire `start/pause/step/resume/rewind` over the WS. Virtualise with a windowed slice when `nodes.length > 500`.
- [ ] **Step 3: Run** — `npm run build` → PASS.
- [ ] **Step 4: Manual check** — start the server, `npm run dev`, confirm pills appear and Pause/Play change state.
- [ ] **Step 5: Commit** — `feat(ui): entropy heatmap token stream and controls`.

---

### Task 14: Logit inspector with fork action

**Files:** Create `ui/src/components/LogitInspector.tsx`; Modify `ui/src/App.tsx`

- [ ] **Step 1: Failing check** — build fails (component missing).
- [ ] **Step 2: Implement** a right-hand drawer for the selected node: raw logit, probability, logprob, entropy; ten horizontal SVG bars scaled by `prob / max(prob)` with the exact number printed at the bar end; each row has a "Fork here" button that sends `{op:"fork", args:{node_id, token_id}}`. Bars are SVG rects with explicit `viewBox`, no chart library.
- [ ] **Step 3: Run** — `npm run build` → PASS; then click a low-probability candidate in the running dev UI and confirm a new branch appears.
- [ ] **Step 4: Commit** — `feat(ui): logit inspector with fork-from-candidate`.

---

### Task 15: Branch DAG and diff

**Files:** Create `ui/src/components/{BranchGraph.tsx,DiffView.tsx}`, `ui/src/lib/layout.ts`; Modify `ui/src/App.tsx`

**Interfaces:**
- Produces: `layoutTree(nodes, edges): {positions: Map<string,{x,y}>, width, height}` — column = `step_index`, row = branch slot in first-seen order; `<BranchGraph ... onSelect onActivate />`; `<DiffView a: TokenNode[] b: TokenNode[] />`.

- [ ] **Step 1: Failing check** — build fails.
- [ ] **Step 2: Implement** SVG circles + elbow paths, active path highlighted, node colour = `entropyColor`, click = select, double-click = `swap_active`; `DiffView` renders two columns with the first divergence index marked.
- [ ] **Step 3: Run** — `npm run build` → PASS.
- [ ] **Step 4: Commit** — `feat(ui): branch DAG and side-by-side diff`.

---

### Task 16: **Gate 4 — end-to-end smoke**

**Files:** Create `scripts/e2e_smoke.py`, `tests/test_e2e_smoke.py` (marked `slow`, skipped unless `REWINDLLM_E2E=1`)

- [ ] **Step 1: Write the failing test** — starts uvicorn, opens `/sessions`, starts streaming, pauses after 8 tokens, picks `top_candidates[-1]` (lowest-probability candidate), forks, then asserts the new branch's first token equals the forced candidate and that `GET /tree` shows two children under the same parent.
- [ ] **Step 2: Run** — `REWINDLLM_E2E=1 uv run pytest tests/test_e2e_smoke.py -v` → FAIL.
- [ ] **Step 3: Fix** whatever breaks (expected: nothing new — this is an integration assertion over Tasks 1–11).
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Browser check** — with `npm run dev` and the API up, load the UI through the browser tool, pause mid-sentence, click the lowest bar, assert a second branch renders in the DAG. Record the screenshot in `docs/`.
- [ ] **Step 6: Commit** — `test: gate 4 end-to-end smoke`.

---

### Task 17: Docs, Makefile, benchmark

**Files:** Create `README.md`, `Makefile`, `scripts/bench_restore.py`, `docs/screenshots/`; Modify `pyproject.toml`

- [ ] **Step 1: `scripts/bench_restore.py`** — prints a table: `model, n_ctx, snapshot B/token, get_ms, set_ms, rebuild_ms, seq_cp_ms`, reusing `KVManager`, so the numbers in the README are regenerable.
- [ ] **Step 2: README** — what it is, the one-screenshot demo, install (`scripts/fetch_llama.sh` + `uv pip install -r requirements.txt`), run (`make dev`), the rewind contract from design §6 verbatim (kv_ms vs total_ms), limitations (§10 risks), and a "why this is hard" section citing the measured numbers.
- [ ] **Step 3: Makefile** — `setup`, `test`, `dev` (uvicorn), `ui-dev`, `ui-build`, `bench`.
- [ ] **Step 4: Run** — `make test` → all green except the skipped e2e; `make bench` → table printed.
- [ ] **Step 5: Commit** — `docs: README, benchmark script, make targets`.

---

### Task 18: Tier-1 (3B–4B) KV-pressure gate

**Files:** Create `scripts/fetch_tier1.sh`, `tests/test_tier1.py`; Modify `tests/conftest.py` (add `tier1_model` fixture)

**Interfaces:**
- Consumes `SessionCore`, `KVManager`, `kv_bytes_per_token`.
- Produces: `REWINDLLM_MODEL_TIER1` env override; a JSON verdict file `reports/tier1-verdict.json` with `{status: "PASS"|"BLOCKED-RESOURCE", model, bpt, peak_rss, tok_per_s, restore_ms, fork_ms, n_ctx, why}`.

- [ ] **Step 1: `scripts/fetch_tier1.sh`** — checks `df` free space ≥ 3 GB before downloading a Qwen3-4B Q4_K_M GGUF into `third_party/models/`; prints a clear `BLOCKED-RESOURCE` line and exits 3 if the disk cannot hold it.
- [ ] **Step 2: Write the failing test** — `test_tier1_pressure` (skips only if the GGUF is absent; otherwise: unload tier 0, load tier 1 with `n_ctx=512`, `snapshot_every_default`, generate 20 tokens, snapshot, fork 2 ways, assert parent logits bitwise unchanged, record peak RSS from `/proc/self/status` `VmHWM`, write the verdict file) and `test_snapshot_every_scales_with_bpt` (pure arithmetic: 4B → 8 at 512 ctx, 64-capped at 2 K).
- [ ] **Step 3: Run** — expect FAIL (no model yet), then `BLOCKED-RESOURCE` with the measured shortfall if the download cannot happen. Both are acceptable outcomes; a *skip* is not.
- [ ] **Step 4: Run with the model present** — PASS, with the verdict JSON committed as evidence.
- [ ] **Step 5: Commit** — `test: tier-1 KV pressure gate with explicit resource verdict`.

---

## Self-Review

**Spec coverage:** deterministic seeding → Task 2 + Gate 1 (with the documented correction: RNG state is stored per node because llama.cpp's sampler chain cannot be snapshotted). KV snapshot/CoW/LZ4/mmap-free restore → Task 3. Telemetry (top-10 raw logits, post-softmax probs, logprobs, entropy) → Tasks 2/4. TokenNode schema → Task 6 (adds `pos`, `rng_state`, `token_bytes`, `logit`, `prob`, `logprob`, `created_ms`, `restore_ms` beyond the spec). `fork_from` → Task 7. Streaming + PAUSE/STEP/RESUME/REWIND_AND_FORK/EXPORT → Tasks 8/9/11. UI heatmap, inspector drawer, fork button, DAG, diffing → Tasks 13/14/15. Repo layout `engine/ server/ ui/ tests/` → File Structure. Zero-Magic → every number computed in engine and asserted in `test_sampler`; ABI guard in Task 0. Memory safety → Tasks 1 (single batch), 3 (budget/LRU/spill), 7 (RSS bound), `/healthz` telemetry. Gate 1–4 → Tasks 5, 7, 10, 16.

**Known deliberate deviation from the spec:** Gate 1's `<15 ms` is asserted for the *KV restore*, with the logit rebuild measured and reported separately (measured 0.15 ms vs ≈53 ms). Design §6 states the contract; the test asserts both numbers so the gap can never be hidden.

**Type consistency:** `StepResult.pos` is absolute KV position everywhere; `TokenNode.pos` mirrors it; `fork_branch(node_id, token_id, cfg)` in the tree layer vs `SessionCore.fork(node_id, token_id, seq_id)` in the orchestration layer — the tree does not own seqs. `kv.resume(seq, blob, last_token, last_pos)` is the only path that rebuilds logits.

**Addenda after approval (user-requested):** memory ceiling and eviction are derived from `kv_bytes_per_token` rather than configured per model (Task 3: `snapshot_every_default`, `ceiling_bytes`, `pin`/`unpin`); the 3B–4B pressure gate is Task 18, and its permitted outcomes are `PASS` or `BLOCKED-RESOURCE` — never a skip. Reviewer gates for subagent execution live in `2026-12-14-rewindllm-reviewer-checklist.md`.

---

## Phase 5 — adoption surface (post-gate work, in build order)

The four gates close the debugger. These tasks make it adoptable; each ships
its own tests and its own CHANGELOG entry under `[Unreleased]`.

| # | Task | Deliverable |
|---|------|-------------|
| 1 | Trace diff (`engine/diff.py`) | `diff_paths` / `diff_files` / `divergence_summary`: first divergence, per-step token and logit deltas, sampler and RNG changes |
| 2 | Library API (`rewindllm/__init__.py`) | `Session` context manager over `SessionCore` on the caller's thread (no actor): `step`, `run`, `fork`, `rewind`, `node`, `path`, `export`, `close`; `trace()` convenience returning a `Trace` |
| 3 | `rewindllm` CLI + `assert-trace` | `run`, `diff`, `fork`, `assert` subcommands; `assert` replays a saved trace from its prompt and recorded sampler config and exits non-zero naming the first changed token — the CI hook |
| 4 | Counterfactual sweep (`rewindllm/sweep.py`) | `sweep(session, node_id, k=10, depth=4)`: fork every candidate, continue `depth` steps, rank by mean logprob and entropy; returns a frozen result table |
| 5 | Sampler A/B | `compare_samplers(session, node_id, configs, depth)`: same KV, different sampler configs, one table |
| 6 | UI trace replay | `POST /sessions/{id}/import` + a "load a `.rewind` someone sent you" panel; tree and inspector work with no model loaded |
| 7 | KV accounting panel | telemetry already carries `rss_bytes`/`kv_live_bytes`/`kv_disk_bytes`/`snapshot_count`; add bytes-per-token, snapshot cost and restore-vs-recompute to the UI |
| 8 | MCP server (`mcp_server/server.py`) | expose `trace`, `fork`, `diff`, `assert` as tools so an agent can debug its own generations |

Rules that stay in force for every Phase 5 task: no public API hands out a live
`Model`/`Context`/`KVManager`/`Tracer`/`SessionCore`; nothing mutable inside a
frozen result; every new claim gets a number from a run on this machine; and a
gate that cannot fail is not shipped.
