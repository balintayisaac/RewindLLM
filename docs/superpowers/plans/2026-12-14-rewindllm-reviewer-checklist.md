# RewindLLM — Reviewer Checklist (subagent-driven execution)

**Use with:** `2026-12-14-rewindllm-plan.md`, one fresh reviewer per task.
**Rule for the reviewer:** you are not reviewing a claim, you are reviewing an artifact. Open the
files, run the commands, read the numbers. A task passes only when every box below is ticked *with
evidence you produced yourself*. Quote the command output in your verdict.

---

## 0. Universal checks (every task)

- [ ] **T1 — The test can fail.** Mutate the implementation in the smallest way that should break the
      test (flip a sign, return the parent instead of the child, skip a `seq_rm`). The test must go
      red. Revert. A test that survives its mutation is decoration, and the task fails.
- [ ] **T2 — No skipped gate.** `pytest -v` shows gate tests as PASSED, not `SKIPPED`. If a gate is
      skipped because a model is missing, the task is incomplete (`xdg` exception: Task 18's
      `BLOCKED-RESOURCE` verdict, which must be written to `reports/`, not skipped).
- [ ] **T3 — No silent model substitution.** The engine under test is
      `qwen2.5-0.5b-instruct-q8_0.gguf` (vocab **151,936**, 24 layers). Print `model.meta` and confirm.
      A test that quietly passes on a different model is a false gate.
- [ ] **T4 — Numbers on the wire are computed, not invented.** Grep the implementation for any
      literal that also appears in the UI or the docs (e.g. `0.8`, `40`, `512`) and confirm each is a
      *default*, never a displayed result.
- [ ] **T5 — C buffers have owners.** Every `llama_batch_init`, `create_string_buffer`, `CDLL`,
      `mmap`, and `lz4` handle has exactly one owner and a `close()` on every exit path, including the
      exception path. Prove it: `pytest` after forcing an exception mid-operation (delete a temp file
      behind the code) and confirm the process exits 0.
- [ ] **T6 — RSS is measured, not assumed.** Run the task's slowest test under
      `/usr/bin/time -v` and record `Maximum resident set size`. Compare to the previous task; growth
      beyond the task's stated budget is a failure.

---

## 1. Task 0 — toolchain and ABI guard

- [ ] `third_party/llama-b6500/lib/` contains `libllama.so` and `libggml*.so`; `sha256sum` of the zip
      matches `716803084e565fe779bc2d01ea576c418be141f8fabac97509bc6d7c3cd786b2`.
- [ ] The ABI probe is compiled by the test itself (not by hand) and asserts **56 / 72 / 120 / 12 / 32 /
      1**. Delete one field from `LlamaContextParams` and confirm the suite fails loudly — if it
      passes, the guards are not wired.
- [ ] No `.so` is committed to git (`git ls-files third_party | grep -c '\.so$'` == 0).
- [ ] `requirements.txt` pins `numpy==2.5.5`, `lz4==4.4.5` — cp314 wheels, not source builds
      (`uv pip list` shows the versions; `pip download --only-binary :all:` succeeds).

## 2. Task 1 — bindings

- [ ] `argtypes` declared for **every** called symbol; a missing `restype` on a pointer-returning
      function is a crash waiting for 64-bit truncation. Grep for `CDLL` and confirm each attribute
      assignment.
- [ ] Load order is `libggml-base.so` → `libggml.so` (both `RTLD_GLOBAL`) →
      `ggml_backend_load_all_from_path(<lib dir>)` → `libllama.so`. Remove the backend call and
      confirm the failure message matches "no backends are loaded".
- [ ] `decode()` zeroes `logits[i]` for **all** i, sets `1` only on the final slice of a chunked
      prompt, and uses `llama_get_logits_ith(ctx, -1)`. Verify with a 200-token prompt at
      `n_batch=64`: last logits finite, no "invalid logits id" message on stderr.
- [ ] `last_logits()` returns a **copy**, not a view: decode again and confirm the previously returned
      array did not change.
- [ ] `travel` — decode 200 tokens in one call with `n_batch=64` returns None and does not assert.

## 3. Task 2 — sampler

- [ ] Softmax accumulates in float64 (`np.float64` cast visible in code); probabilities sum to
      `1.0 ± 1e-12` for a random 151,936-vector.
- [ ] `temperature == 0` returns a one-hot at `argmax` with ties broken by the lowest token id
      (construct an all-equal vector and assert id 0).
- [ ] `apply_top_p` keeps the *minimal* set: for `[0.5,0.3,0.15,0.05]`, `p=0.8` keeps exactly 2 —
      an implementation that keeps 3 has an off-by-one in the cumulative sum.
- [ ] `rng_state` is captured **after** the draw (`bit_generator.state`), and re-creating a
      `PCG64` from it reproduces the *next* draw. Test both directions: restoring an earlier state
      replays the same id.
- [ ] `entropy_bits(uniform(8)) == 3.0` exactly (not `2.9999`).
- [ ] No Python loop over the vocabulary anywhere in the file (`grep -n "for .* in range(n_vocab"` →
      empty; `grep -n "np\."` → present).

## 4. Task 3 — KV manager

- [ ] Restore order is exactly `seq_rm(pos+1)` → `set_data` → `seq_rm(pos)` → decode last token.
      Remove the second `seq_rm` and confirm the roundtrip test fails with a duplicated token — this
      is the bug that produced a duplicated token during design probing.
- [ ] `predict_kv_bytes_per_token` equals a real `measure_kv_bytes_per_token` within 32 B for the 0.5B
      model (measured 12,288 predicted vs 12,309 measured).
- [ ] The dims come from the C API (`Model.n_layer/n_head/n_head_kv/n_embd/n_swa`), not `meta` dict
      keys: grep for `meta\["` in `kv_manager.py` → empty. Corrupt the `meta` dict at runtime and
      confirm the policies still compute.
- [ ] `effective_ctx` caps at `n_swa` when it is > 0 (Gemma/SWA) and returns `n_ctx` when 0; a
      measured `bpt` smaller than predicted (MLA-like) overrides the prediction for
      `snapshot_every_default`.
- [ ] `snapshot_every_default`: 0.5B/64 → 1; 0.5B/128 → 1; 0.5B/256 → 2; 0.5B/512 → 6; 7B/512 → 28; 4B/512 → 72 → capped 64 **and** a warning; 4B/2048 → capped 64 **and** a "cannot be resident" warning
      is emitted (a silent cap at 64 is a lie about cost).
- [ ] A pinned blob is never evicted; when the budget cannot be met, `MemoryBudgetError` is raised
      rather than evicting a pinned blob or silently exceeding the budget.
- [ ] `stats().live_bytes + disk_bytes` accounting is conserved across snapshot → evict → restore →
      drop (assert equality, not "roughly").
- [ ] `restore` median < 15 ms over 20 iterations, and the *raw* `set_data` call is timed separately
      from `resume` (the two numbers must never be conflated — see design §6).

## 5. Task 4 — tracer

- [ ] `prefill(...).pos == len(prompt)`; `append(seq, token, pos).pos == pos + 1`. Verify with a
      7-token prompt and a 3-step walk; an off-by-one here duplicates tokens downstream.
- [ ] `StepResult.logits` is a **copy** (mutate it and confirm the context's buffer is unaffected).
- [ ] `logprob == log(prob)` within 1e-9 for the selected token and for all 10 candidates.
- [ ] `rebuild_logits` after restore is `np.array_equal` to the recorded row (bitwise, not `allclose`).
- [ ] `token_bytes` is non-empty for the empty-string piece, a partial UTF-8 sequence, and a special
      token; `token_text` round-trips through `token_to_piece`.

## 6. Task 5 — Gate 1

- [ ] The test compares **bitwise** (`np.array_equal`) and asserts `replayed == toks[20:50]` with a
      30-element list — not `len(...)`, not `set(...)`.
- [ ] Re-run with `temperature=0.7` and a fixed seed: replay must still be identical (a sampler that
      ignores `rng_state` passes greedy and fails here).
- [ ] `resume_ms` is printed; both `kv.restore` and the total are reported. A single combined number
      fails the review.
- [ ] Run the test twice in one process: the second run must produce the same tokens (no RNG state
      leaking between tests).

## 7. Tasks 6–7 — tree and Gate 2

- [ ] Parent/child consistency is bidirectional: every id in `children` exists, and every node's
      `parent_id` lists it.
- [ ] Forks are siblings: two forks from the same node share a parent and differ in id.
- [ ] Gate 2 asserts **3 distinct** continuations (`len({tuple(c)}) == 3`) and **parent bitwise
      unchanged**; a test that only checks "no exception" fails.
- [ ] `replay_reference` provably comes from the pre-fork run (assert its length and first token).
- [ ] 20 fork/release cycles grow RSS by < 40 MiB (`VmHWM`), proving seq and blob ownership.
- [ ] `to_wire()` contains no `bytes` or `np.ndarray`; `json.dumps` succeeds on it directly.

## 8. Task 8 — actor

- [ ] No `llama_*` call happens outside the actor thread. Prove it: install a thread-id assertion in
      `Context.decode` and run the full suite.
- [ ] `pause` stops within one token (count node events after the ack: ≤1).
- [ ] `stop()` joins; `threading.enumerate()` shows no `EngineActor` threads after the test module.
- [ ] Event `seq` is strictly monotonic per session.
- [ ] Overflow (`max_tokens > n_ctx`) yields `error` then `done`, and the process does not exit.

## 9. Tasks 9–11 — server, Gate 3, export

- [ ] No blocking engine call inside an `async def` handler (grep for `llama`, `time.sleep`,
      `queue.Queue.get(` in `server/`).
- [ ] Unknown session → 404 on `GET /tree` and on WS connect before `accept`.
- [ ] Gate 3 uses a **real socket** (`uvicorn.Server`, port 0), not `TestClient`.
- [ ] After Gate 3, the session is closed and `healthz.rss_bytes` returns to its pre-test baseline.
- [ ] SQLite export stores candidates as **rows**; `SELECT token_id, prob FROM candidates WHERE
      node_id=? ORDER BY rank` answers "what did the model almost say" without parsing JSON.
- [ ] JSON export round-trips: node count, edge set, and every node's `entropy` to full float
      precision.

## 10. Tasks 12–15 — UI

- [ ] `npm run build` passes, and `tsc --noEmit` is part of it (a build that skips typecheck fails).
- [ ] Every number rendered is read from a wire field; grep the components for numeric literals and
      confirm each is a layout constant, not a statistic.
- [ ] Entropy thresholds exist in exactly one module (`lib/entropyColor.ts`); changing them there
      recolours the whole app.
- [ ] The inspector's bar widths are proportional to `prob` (assert with a screenshot of a known
      distribution, or by unit-testing the scale function).
- [ ] Fork from the inspector sends `{op:"fork", node_id, token_id}` — the **candidate's** token id,
      not the selected node's.

## 11. Task 16–18 — end-to-end gates

- [ ] Gate 4 forces the **lowest**-probability candidate and asserts the new branch's first token
      equals it; a test that forks the top candidate proves nothing.
- [ ] The DAG screenshot after the fork shows two children under one parent (recorded in `docs/`).
- [ ] Tier-1 (Task 18): verdict file exists with `status` in `{PASS, BLOCKED-RESOURCE}`; a `SKIPPED`
      result fails the review. If `BLOCKED-RESOURCE`, it must name the measured shortfall (RAM or
      disk, with numbers).
- [ ] `scripts/bench_restore.py` reproduces the design doc's table within 2×; if it cannot, the README
      numbers are wrong and the task fails.

---

## Verdict template

```
TASK <n> — <name>
Status: PASS | FAIL
Evidence:
  <command> → <key output line>
  <command> → <key output line>
Mutation test: <what I broke> → <test that went red> → reverted
RSS: <VmHWM before> → <VmHWM after>
Issues (blocking): <list, each with file:line>
Issues (non-blocking): <list>
```

A reviewer that cannot fill in the Evidence lines has not reviewed the task.
