# RewindLLM — Design

**Date:** 2026-12-14
**Status:** awaiting approval
**Target repo:** this repository (was empty at the start)
**Intended final path in repo:** `docs/superpowers/specs/2026-12-14-rewindllm-design.md`

---

## 1. Intent

Generation is the only part of an LLM stack you cannot step through. You can read every weight and
every token, but the moment between "these logits" and "this token" is a single opaque call, and once
the KV cache has moved forward you cannot go back to a decision point and ask *what if*.

RewindLLM makes that moment a first-class object: a **steppable, forkable, inspectable tree of token
nodes**, each carrying the exact logits, probabilities, entropy and KV bytes that produced it. Pause
mid-sentence, rewind to token 137, force the token the model almost chose, and watch the sentence
become something else — with the original branch still alive beside it.

**What makes it special:** the fork is a real KV-cache fork (`llama_memory_seq_cp` + one decode), not
a re-prompt. No prefix is recomputed. The sibling branch appears in ~0.03 ms of KV work plus a single
forward pass.

**Non-goals:** training, fine-tuning, multi-GPU, engines other than llama.cpp, hosted APIs, a chat
product, prompt templating, quantisation. RewindLLM is a *debugger*, not a chatbot.

**Anti-goal:** a UI that shows plausible-looking numbers it did not compute. Every figure on screen
must come from a raw logit array or a byte count, and each one must be traceable to code.

---

## 2. What was verified before writing this (not assumed)

All numbers below were measured on this machine today: `qwen2.5-0.5b-instruct-q8_0.gguf`
(qwen2, 494M params, n_embd 896, 24 layers, 2 KV heads, vocab 151,936,
644 MiB, sha256 `ca59ca7f…`), llama.cpp
**b6500** prebuilt CPU binaries, 4 threads, no GPU, machine already swapping (349 MB free).

| Claim | Measurement |
|---|---|
| KV blob is compact | **12,309–12,318 B/token** (`llama_state_seq_get_data`) |
| Reading a blob | **0.74 ms** for 68 tokens (837,004 B) |
| Writing a blob back | **0.15 ms** for 419 KB |
| Copying a branch | **0.026 ms** (`llama_memory_seq_cp`) |
| **Rewind, exact logits restored** | **bitwise identical, 0 of 151,936 floats differ** |
| **Replay after rewind** | **30/30 greedy tokens identical** |
| **Parent KV survives a fork** | **bitwise identical after sibling decode** |
| Rewind cost, wall clock | 53.3 ms = 0.15 ms restore + **one** forward pass to rebuild logits |
| Decode / prefill throughput | **22.93 tok/s** / **128.15 tok/s** |
| Model load | 381–529 ms |
| Compute buffer, n_ubatch 64 vs 512 | **37.3 MiB** vs 298.5 MiB |
| Python-level argmax cost | **~140 ms/token** (a trap — see §7.1) |
| One token step, end to end | **56 ms** = 46 ms forward pass + **9.7 ms** telemetry+sampling |
| Telemetry split (vocab 151,936) | native softmax **1.9 ms**, `build_probs` **4.1 ms**, `sample` **0.5 ms** |
| Sampler `build_probs`, greedy | **0.31 ms** (short-circuits to one-hot; telemetry still pays the 1.9 ms softmax) |

**The important negative result:** `llama_state_seq_get_data` stores KV cells only, *not* the logits
buffer. Resuming from a blob therefore needs one forward pass over the last token to repopulate
logits. That single pass is why rewind costs 53 ms and not 0.15 ms, and §6 says exactly what we
report to the user about it.

**Prior art check:** `llama-server` (b6500) has `POST /slots/{id}?action=save|restore` — file-based,
whole-prompt granularity, no per-token logits, no forks, no tree (`restore_ms: 42.9` for 1745 tokens).
GitHub has a GPT-2 entropy viewer (`llm-entropy-visual`) and a logit-lens explorer
(`lens-explorer`); a search for a llama.cpp KV-snapshot debugger returns **zero repos**. Nobody has
combined KV forking with a DAG debugger.

---

## 3. Decisions

### 3.1 Engine binding: ctypes → prebuilt `libllama.so`, tag b6500

Not `llama-cpp-python`: 0.3.38 ships **sdist only** (no wheels, ~20 min build), and its high-level
`Llama` class hardcodes `seq_id=0`, so multi-sequence forking forces you back into its ctypes
internals anyway. Not Rust `llama-cpp-sys-2`: clean FFI, but every DAG and UI iteration pays a
rebuild. Raw ctypes over the official prebuilt `.so` gives us `llama_decode`,
`llama_get_logits_ith`, `llama_state_seq_get_data/set_data`, `llama_memory_seq_cp` directly, and
`pip install` stays trivially fast.

**Why b6500 and not master:** master (v1.1.1 / b13171) **deprecated `llama_decode` and
`llama_batch_init`** in favour of `llama_process` + `llama_batch_ext_*`. b6500 (2025-09-18) has the
settled API we want, plus `llama_memory_seq_cp` and qwen2 support. It is pinned by SHA-256 and the
ABI is asserted in CI (§8, Task 0).

### 3.2 Forking: one context, many sequences

One `llama_context` created with `n_seq_max=8`. A branch is a `seq_id`. Fork = copy the parent's cells
into a free seq (`0.026 ms`) then decode the forced token into it. Exceeding 8 live branches evicts the
least-recently-used branch back to its blob and frees its seq; switching back restores it.

**Capacity rule, measured (this is a hard constraint, not a tuning knob).** A sequence can only reach
`n_ctx / n_seq_max` cells — the cache is partitioned, it is not a shared pool. Probed directly:
`n_ctx=1024, n_seq_max=4` → seq 0 decodes 256 and the 257th returns `rc=1`; `n_ctx=1024,
n_seq_max=1` → 1024; `n_ctx=2048, n_seq_max=8` → 256. So the default `Context(n_ctx=1024,
n_seq_max=8)` gives every branch **128 tokens**, which is a silent trap: Gate 2 forks at token 10 and
passes, and the branch then dies at 128 with a bare `llama_decode -1`.

Therefore `n_ctx = n_seq_max × max_tokens_per_branch`, and KV memory is `bpt × n_ctx` **whether or not
the sequences are live** — a context sized for 8 branches pays for 8 branches up front. That is why the
snapshot path, not `n_seq_max`, is the mechanism for holding many branches: only simultaneously
*streaming* branches need a live seq. Three live sequences at 512 tokens per branch on the 0.5B gate
model = `12288 × 1536` = 18.9 MiB of KV; the same 8 branches would need 50.3 MiB.

### 3.3 Determinism: we own the sampler

Spec asks for bit-identical replay from seeding. That is impossible if the RNG lives inside
llama.cpp's sampler chain (unsnapshottable) and if the only record of a decision is a token id.
So the engine never uses llama.cpp samplers. It takes the raw logit row and runs an explicit NumPy
chain — temperature → full softmax in float64 → top-k → top-p → min-p → renormalise → draw — with
**one `np.random.PCG64` per branch**, whose `bit_generator.state` is stored on every node.

A node is therefore `(parent_id, token_id, sampler_config, rng_state)` — enough to replay any path
exactly, and the extra `rng_state` field is the one addition to the spec's `TokenNode` schema.

### 3.4 Threading: one actor thread per session

`llama_context` is not thread-safe. All engine calls happen on a single `EngineActor` thread per
session; the WebSocket handler is a thin adapter that pushes commands onto a `queue.Queue` and
receives events through `asyncio.run_coroutine_threadsafe`. `llama_decode` never runs on the event
loop.

### 3.5 Frontend: Vite + React + TS + Tailwind v4, hand-rolled SVG

Tailwind v4 is CSS-first (`@tailwindcss/vite`, `@import "tailwindcss"`, no config file). The two
visualisations — top-10 probability bars and the branch DAG — are hand-written SVG. A chart library
would hide the numbers; we are explicitly showing them.

---

## 4. Architecture

```
                 ┌──────────────── browser ────────────────┐
                 │  TokenStream (entropy heatmap)           │
                 │  LogitInspector (top-10 SVG bars)        │
                 │  BranchGraph (SVG DAG, diff)             │
                 └────────────────┬─────────────────────────┘
                                  │ WS /sessions/{id}/stream
                 ┌────────────────┴─────────────────────────┐
                 │ server/app.py  (FastAPI + uvicorn)        │
                 │  REST: POST /sessions, GET /tree,         │
                 │        GET /healthz, POST /export         │
                 │  WS:   commands in, events out            │
                 └────────────────┬─────────────────────────┘
                        Queue(cmds)│▲ asyncio wakeups
                 ┌────────────────┴─────────────────────────┐
                 │ engine/actor.py  EngineActor (1 thread)   │
                 │   ┌──────────┐  ┌──────────┐  ┌────────┐  │
                 │   │ tracer   │→ │ tree     │→ │ kv_mgr │  │
                 │   │(token    │  │(Session  │  │(SeqPool│  │
                 │   │ loop)    │  │ Tree DAG)│  │ snapshot)│ │
                 │   └────┬─────┘  └──────────┘  └───┬────┘  │
                 │        │ sampler (NumPy)          │       │
                 │        └───────────┬───────────────┘       │
                 │            llama_bindings (ctypes)        │
                 └────────────────────┬─────────────────────┘
                                      │ libllama.so / libggml*.so (b6500)
```

**State ownership.** `llama_context` owns KV cells. `SeqPool` owns the 8 seq ids. `SessionTree` owns
the DAG and blob references. `EngineActor` is the only writer of any of it.

---

## 5. Data model

```python
@dataclass(frozen=True)
class SamplerConfig:
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    seed: int = 0

@dataclass
class TokenNode:
    node_id: str            # "n0007" — stable, ordering-friendly
    parent_id: str | None
    step_index: int         # 0-based ordinal WITHIN its branch, always parent.step_index + 1
    pos: int                # absolute KV position of this token
    token_id: int
    token_text: str         # detokenised piece (exact bytes, see §7.3)
    token_bytes: bytes
    logit: float            # raw logit of the chosen token
    prob: float             # NATIVE post-softmax probability, softmax(logits, T=1)
    logprob: float          # log(prob)
    top_candidates: list[Candidate]   # 10 entries by raw logit: id, text, logit, prob, logprob
    entropy: float          # bits, H = -Σ p_i log2 p_i over the NATIVE distribution
    kv_snapshot_ref: str | None       # blob id, None if this node has no durable snapshot
    sampler_config: SamplerConfig
    rng_state: RngState     # frozen PCG64 state *after* the draw
    seq_id: int | None      # live seq currently holding this node's KV (None if evicted)
    created_ms: float
    restore_ms: float | None
```

**Telemetry is about the model, not the sampler.** `prob`, `logprob`, `top_candidates` and `entropy`
are all computed from `softmax(logits, T=1)` with no top-k/top-p/min-p masking, so they are invariant
to `sampler_config`. The first version derived them from the sampler's post-mask distribution, which
made every greedy token report `entropy = 0.0` and `candidates = [1.0, 0.0, …]` — a heatmap that says
"maximally certain" exactly when the user configured determinism, and a fork menu offering nine
zero-probability alternatives. The effective sampling probability is not stored because it is
exactly reconstructible from `prob` + `sampler_config` + `rng_state`.


`SessionTree` is a plain dict `node_id -> TokenNode` plus `children: dict[str, list[str]]`, with
`active_node_id` marking the tail of the visible path and an append-only `events` log. It exposes
`path_to(node_id)`, `fork_branch(...)`, `rewind_to(node_id)`, `to_wire()`.

---

## 6. The rewind contract (what we tell the user)

The spec's Gate 1 sets a <15 ms restore target. Measured truth, at 0.5B/Q8_0 with a 32-token blob,
20 iterations, timed around `seq_rm` + `seq_set_data`:

| case | median | max |
|---|---|---|
| resident, nothing to trim | **0.066 ms** | 0.18 ms |
| resident, trimming a 5-token surplus every call | 0.173 ms | 0.21 ms |
| spilled (file decompressed and deleted) | 0.135 ms | 0.23 ms |

So the target is met with ~200× headroom on the KV side, and the two conditions that move it are
surplus cells to remove and whether the blob has to come back off disk. A single number would hide
both, so every node reports the measured split:

* KV restore alone: **0.07 ms typical**, 0.17 ms when a surplus is trimmed, 0.14 ms from disk.
* Making the node *samplable* again: **+1 forward pass** (~46 ms at 0.5B), because seq blobs do not
  carry logits.

We do **not** paper over this. Every node reports both numbers:

```json
"restore": {"kv_ms": 0.068, "logit_rebuild_ms": 45.9, "total_ms": 46.0, "method": "seq_set_data+1fwd",
            "trimmed_cells": 0, "source": "resident"}
```


If the user wants instant *visual* rewind, the UI re-renders from cached node telemetry with zero engine
work; only *forking or resuming* pays the 53 ms. An optional `logits_cache="fp16"` mode (304 KB/node)
can eliminate the forward pass, but it costs 25× a KV snapshot, so it stays off by default and is
listed as a future flag, not built in v1.

---

## 7. Correctness rules the code must obey

**7.1 Never iterate the vocabulary in Python.** A single `max()`/`.index()` over `array('f')` of
151,936 floats cost ~140 ms/token in the probe — 3× the actual model forward pass. All logits work
goes through `np.ctypeslib.as_array(ptr, shape=(n_vocab,))` and NumPy reductions.

**7.2 All structs are byte-asserted.** `sizeof`/`offsetof` for `llama_batch` (56),
`llama_model_params` (72), `llama_context_params` (120), `llama_token_data` (12),
`llama_token_data_array` (32), `llama_sampler_chain_params` (1) are verified against a gcc-compiled
probe in `tests/test_abi.py`, and the binding layer re-asserts the same numbers at import. Binary
identity is pinned separately: `scripts/fetch_llama.sh` verifies the zip sha256 *and* the resulting
`libllama.so` and `llama.h` digests, so a swapped `.so` fails the setup rather than the ABI test.

**7.3 Bytes, not assumptions.** `token_text` is produced by `llama_token_to_piece` and kept as raw
bytes alongside the decoded string; the UI shows `repr()` when the piece is not valid UTF-8.

**7.4 Restore order is load-bearing:** `seq_rm(mem, seq, pos+1, -1)` → `state_seq_set_data` →
`seq_rm(mem, seq, pos, -1)` → `decode(last_token, pos)`. Restoring over occupied cells or re-decoding
into an occupied position silently duplicates tokens (observed during probing).

**7.5 Batch hygiene:** one reusable `llama_batch` per session, allocated once; `logits[i]` explicitly
zeroed for every slot because `llama_batch_init` leaves the array uninitialised. Freed in `close()`,
with a `__del__` safety net and an explicit `close()` test.

**7.6 Snapshot budget:** 512 MB default. Blobs are framed with LZ4 for integrity and streaming framing,
**not for size**: measured on real ChatML-prompt KV, LZ4 buys **1.0000×** (394,220 B → 394,206 B — frame
overhead exceeds the 14 B saved; levels 1/3/9 and `lz4.block` were all probed, best 1.0046× at level 9).
Plan the budget at **raw** size — compression is not a lever here and claiming otherwise would be
exactly the kind of invented number §7 forbids. An earlier revision of this section claimed 1.025×;
that figure came from a degenerate probe whose 32 "tokens" were the same id repeated 31 times, which
made adjacent KV rows near-identical. On varied text the ratio is 1.0000 — and on a GitHub runner the frame came out **two bytes larger** than the payload (394,220 B → 394,222 B, ratio 0.99999), which is why the test bounds the ratio on both sides: the claim is "not a lever", not "always a small win". LRU eviction spills to
`.rewind/snapshots/*.lz4`; total disk use is capped and reported in `/healthz`.

**7.7 A state reference must name content, not a location.** Three consecutive review rounds of the
KV manager found the same defect shape: a reuse shortcut that assumed `(sequence, position)` — or
`(sequence, epoch, position)` — identified *which* cells a sequence holds. The decisive instance was
`snapshot()` storing the LZ4 frame in `data` and `restore()` handing that frame to
`seq_set_state_data`, which returns 0 on failure; the return was discarded, so every resident restore
was a silent no-op while 21 tests stayed green (each restored into a sequence that still held the
cells). Two rules follow, and they are architectural, not local:

- `Context.seq_set_data` **raises** when the returned byte count differs from `len(buf)`. A C call that
  reports a short write must never be able to look like success.
- A blob id names the cells under `(lease, epoch, revision, position)`, and the **manager owns every
  mutation** — `decode`, `seq_rm`, `seq_cp`, `restore`, `resume` — incrementing `revision` on each.
  Revision is the only sound key: an earlier revision of this rule tried `lineage`, which changed on
  restores but not on forward decodes, so restoring an ancestor and decoding two different
  continuations produced the *same* blob id for different cells (a fork-from-same-ancestor collision,
  measured as a 151,936-float divergence). `(sequence, position)` is not an identity, and neither is
  "the last blob I restored" once decoding resumes.

Corollary on state sizing: the sequence-state header is **not constant**. Measured at `n_seq_max=2`
across 64→4096 tokens: `1364, 2132, 3668, 6740, 12884, 25172, 49748`, i.e. `588 + 4·n_seq_max + 12·n`.
So any bound inferred from `bytes_per_token` drifts by 12 B/token, and a `bytes_per_token` measured at
16 tokens is inflated by the header share. Because the manager owns mutation it knows the exact live
tail, so snapshot bounds are an equality check and never arithmetic — `bytes_per_token` is budget
policy and telemetry only.

Two further corollaries, both learned the hard way in review:

* **A public mutable identity is an escape hatch too.** `KVBlob` was a mutable dataclass, so
  `b.upto_pos = 10000` forged a blob whose payload held 20 cells; the manager forked it and believed
  the lease was 10,000 tokens deep. Identity fields are frozen; storage state lives in a
  manager-private entry keyed by `blob_id`.
* **Do not hand out the live engine object.** `ctx_view()` was added as a "telemetry-only" accessor
  and returned the real `Context`, so `kv.ctx_view().seq_rm(...)` changed cells behind the
  bookkeeping and a subsequent `snapshot` returned a stale blob. Telemetry is a frozen dataclass of
  scalars; there is no supported path to the context object at all.
* **`close()` must be terminal.** It cleared the registry but left `_tail`/`_revision`, so a later
  `snapshot` revived the manager, re-registered an id, and `restore_by_id` then succeeded on a blob
  the caller had been told was gone. Once closed, every stateful method raises and every read returns
  the empty answer; `close()` is idempotent and frees the context exactly once.
* **Enforce the declared per-sequence capacity yourself; llama.cpp will not.** Capacity is
  `n_ctx // n_seq_max`, and decoding one cell past it succeeded at `n_ctx` 32/64/128 (only 256
  raised), so a blob could claim more tokens than its sequence can hold and still be restored. The
  check belongs before the C call, in both `Context.decode` and `KVManager.decode`, and in `snapshot`.

A third corollary, learned the hard way: **expose only the operations whose effect on the cache the
bookkeeping can model.** A partial `seq_cp` is `GGML_ASSERT(is_full)` — a process abort, not an
exception — and a prefix/middle `seq_rm` leaves non-contiguous cells while the tail still claims a
contiguous prefix, so a snapshot taken afterwards silently describes cells that are not there. So
`seq_cp(src, dst)` has no range parameters and `seq_rm(seq, p0)` truncates a suffix and nothing else.
Cross-epoch transfers go through an explicit `fork_from_blob`, because "restore a blob from a lease that
was since wiped and re-acquired" is a different operation and must not be spelled the same way. Every
parameter that lets a caller ask for something unmodellable is a future silent no-op.

The generalisation governs the tree in §5 and the fork in §6: a `TokenNode.kv_snapshot_ref` is never
trusted on position, and the fork path restores by id through this cache — the only component that can
name cells. Corollary for testing: a test written by the author of the bug encodes the same blind spot,
so every reuse path needs a test that first *destroys* the state it claims to restore.

**A node names its lease, so switching branches must reuse it.** Gate 3 found that with
`n_seq_max = 2` a session plus one fork fills the pool, after which `resume_to` a node on the branch
that was forked *from* raised `seq pool exhausted` — the branch you forked from became unreachable,
which is precisely the gesture the UI performs. The lease is not an implementation detail to be
allocated per resume: a blob carries `seq_id` and `epoch`, so `resume_to` restores in place when that
lease is still live in that epoch (a genuine revision bump inside one lineage) and acquires a fresh one
only when it is not. Forking still always takes a fresh lease, because a fork's destination must be
fresh by definition. With the rule, `n_seq_max = 2` is enough for parent-and-child browsing, and
`n_seq_max = 3` leaves room for a fork made while paused on a second branch.

---

## 8. Wire protocol

REST:

| Method | Path | Body / Result |
|---|---|---|
| POST | `/sessions` | `{model_path, prompt, max_tokens, sampler, snapshot_every}` → `{session_id, model_info, prompt_tokens}` |
| GET | `/sessions/{id}/tree` | `{nodes, edges, active_node_id, seq_map, stats}` |
| POST | `/sessions/{id}/export` | `{format: "json"\|"sqlite"}` → file |
| GET | `/healthz` | `{rss_bytes, snapshot_bytes, disk_bytes, n_ctx, n_vocab, active_seq}` |

WebSocket `/sessions/{id}/stream` — client ops: `start`, `pause`, `step`, `resume`, `rewind`,
`fork`, `swap_active`, `export`. Server events: `node`, `state`, `telemetry`, `tree`, `done`,
`error`. Every event carries `session_id` and a monotonic `seq` so the UI can drop stale frames.

---

## 9. Test strategy

| Gate | File | Proof |
|---|---|---|
| 0 | `tests/test_abi.py` | struct sizes match a gcc probe |
| — | `tests/test_sampler.py` | synthetic distributions, temp→0 == argmax, top-p cuts tail, entropy of uniform == log2(n), reseeded draw identical |
| 1 | `tests/test_determinism.py` | 50 tokens, snapshot at 20, **`seq_rm(0,0)` so the sequence is empty**, restore, 30 tokens identical **and logits bitwise identical**, `kv_ms < 15`; plus a corrupted-blob test and a literal golden id list |
| 2 | `tests/test_forking.py` | fork at token 10 into 3 candidates → 3 distinct continuations, parent bitwise unchanged, snapshot accounting balanced, RSS growth bounded |
| 3 | `tests/test_ws_client.py` | real uvicorn + `websockets` client: step 5, pause mid-stream, fork, tree updates |
| 4 | browser smoke | server + UI, pause mid-sentence, force a low-probability token, branch renders |

Gate 4 runs through the browser tool against the Vite dev server, since Playwright is not installed.

**Gate 1 has already been passed by an independent probe** (a reviewer script that imports neither test suite),
before `tests/test_determinism.py` was written, at 50- and 120-token horizons, greedy and
`T=0.8, top_k=40, top_p=0.95, min_p=0.05, seed=1234`:

| horizon | config | ids identical | RngState identical | differing floats | kv restore median / max | rebuild median |
|---|---:|---|---|---:|---|---|
| 30 replay | greedy | yes | yes | **0** | 0.185 / 0.265 ms | 73.8 ms |
| 30 replay | T=0.8 seeded | yes | yes | **0** | 0.161 / 0.207 ms | 220.8 ms |
| 100 replay | greedy | yes | yes | **0** | 0.160 / 0.172 ms | 39.1 ms |
| 100 replay | T=0.8 seeded | yes | yes | **0** | 0.181 / 1.316 ms | 69.5 ms |

**A gate is only a gate if it can fail.** The first version of `test_replay_is_bit_identical` restored into
the same sequence that still held the cells, so deleting `seq_set_data` from `restore` — the round-1 silent
no-op — left both parametrizations green. The gate now empties the sequence (`seq_rm(0,0)`, `tail is None`)
before the timed restore, and a companion test XORs 4 KB of a blob payload past the state header (so the
length check still passes) and asserts the logit comparison differs on all 151,936 entries. The greedy
reference ids are asserted as literals, because a determinism test that only compares two fresh tracers
certifies *any* deterministic model.

The KV portion clears the `<15 ms` target by ~80× at worst; the rebuild varies with machine load
(39–221 ms) and is reported separately. The 120-token restore is not slower than the 50-token one,
which is the expected shape: restore is `seq_rm` + `seq_set_data`, not proportional work per token.

---

## 10. Risks

1. **RAM is the binding constraint** (2.3 GB available, already swapping). Defaults are chosen for
   that: `n_ubatch=64` (37 MiB graph), `n_ctx=1024`, one session, 512 MB snapshot cap. The 7B GGUF on
   this box (28 layers, 4 KV heads, 4.4 GB) **must never auto-load**; it is opt-in via
   `REWINDLLM_MODEL`.
2. **Snapshot cost scales with model size.** 12.3 KB/token at 0.5B ≈ 57 KB/token at 7B ≈ 144 KB/token
   at 4B. At 4 K context a 4B snapshot is 576 MB, so per-token snapshots are not viable there; the
   derived `snapshot_every` rule in §12 handles this from measured `state_seq_get_size`, never a
   hardcoded tier table.
3. **Only 8 live seqs.** Deep trees evict and restore; a restore costs 0.15 ms, so this is a
   throughput detail, not a correctness one — the test asserts blobs are the source of truth.
4. **Binary distribution.** The `.so` bundle is 11.7 MB and not on PyPI; `scripts/fetch_llama.sh`
   downloads b6500, verifies `sha256`, and extracts. No vendored binaries in git.
5. **llama.cpp API drift.** Mitigated by the SHA pin and the ABI test.

---

## 11. Build order

Phase 1 (bindings → sampler → kv_manager → tracer → Gate 1) → Phase 2 (tree → Gate 2) →
Phase 3 (actor → server → Gate 3 → export) → Phase 4 (UI → Gate 4) → polish (README, bench script,
Makefile).

Each phase is independently runnable; the engine is useful from a REPL before any UI exists.

---

## 12. Memory ceiling and eviction (calibrated, not guessed)

The KV footprint of one token is pure arithmetic — no model needed:

```
bytes_per_token = 2 · n_layer · n_head_kv · head_dim · bytes_per_elem
```

Check against two independently measured models:

| model | layers | KV heads | head_dim | formula | measured |
|---|---|---|---|---|---|
| 0.5B qwen2 (`qwen2.5-0.5b`) | 24 | 2 | 64 | **12,288 B** | 12,309 B (blob incl. header) |
| 7B qwen2 (`trinity-q4_k_m`) | 28 | 4 | 128 | **57,344 B** | — |
| 4B qwen3 | 36 | 8 | 128 | **147,456 B** | — |

The 0.5B line matches the measured blob to within a 21-byte header. But the formula is a
**predictor, never the authority**, because three architectures break it:

| architecture | why the formula is wrong | what the code does |
|---|---|---|
| **GQA** (qwen2/3, Llama 3) | correct only if `n_head_kv` is read, not `n_head` | reads `llama_model_n_head_kv` |
| **SWA** (Gemma 2/3, Mistral) | cells outside the sliding window are discarded, so KV is capped at `n_swa`, not `n_ctx` | caps effective ctx at `llama_model_n_swa` when > 0 |
| **MLA** (DeepSeek V2/V3) | KV is a compressed latent, not `2·layers·kv_heads·head_dim` | measurement overrides prediction |

So dimensions are read from the loaded model via the C API — never from a hardcoded table:
`llama_model_n_layer`, `llama_model_n_head`, `llama_model_n_head_kv`, `llama_model_n_embd`,
`llama_model_n_swa`, `llama_model_rope_type` — and every predicate is cross-checked against
`llama_state_seq_get_size(ctx, seq)` after a real decode.

```python
def predict_kv_bytes_per_token(n_layer, n_head_kv, head_dim) -> int   # 2·n_layer·n_head_kv·head_dim·2
def effective_ctx(n_ctx: int, n_swa: int) -> int                     # min(n_ctx, n_swa) if n_swa > 0
def measure_kv_bytes_per_token(ctx, seq_id, n_tokens) -> int          # state_seq_get_size / n_tokens
def snapshot_every_default(bpt, n_ctx, budget) -> int
def ceiling_bytes(bpt, n_ctx, available_ram, config_budget) -> int   # min(budget, 0.35·available)
```

`bpt` passed to the two policies is **measured when a snapshot exists, predicted otherwise**; the
measured value is cached on the session and the divergence between the two is logged once per model
(`predicted=12288 measured=12309 delta=21B` — for a DeepSeek MLA model that delta is the signal that
the formula's model of KV is wrong, and the measured value silently wins). `test_kv_manager.py` asserts
both directions: predicted matches measured for the 0.5B, and a synthetic MLA-like blob where measured
is *smaller* still produces a sane `snapshot_every`.

**Consequence, which is the whole reason for this section:** a snapshot of the full context costs
`bytes_per_token × n_ctx`.

| model | 512-token snapshot | 2 K-token snapshot | full-ctx snapshots in a 512 MB budget |
|---|---|---|---|
| 0.5B | 6 MiB | 24 MiB | ~86 (512 ctx) / ~21 (2 K) |
| 7B | 27 MiB | 109 MiB | ~19 (512 ctx) / ~4 (2 K) |
| 4B | 72 MiB | 288 MiB | **~7 (512 ctx) / ~1 (2 K)** |

So per-token snapshotting — which the spec asks for on short sequences — is affordable at 0.5B and
**not** affordable at 4B. The division of labour is: **formula predicts, `state_seq_get_size`
decides**. `snapshot_every` targets "a full path of `n_ctx` nodes fits in half the budget". Because a
snapshot is a *prefix*, the snapshot taken at step `k·e` costs `bpt·k·e` bytes, so a full path costs a
quadratic sum, not a linear one:

```
Σ_{k=1..n/e} bpt·k·e ≈ bpt·n² / (2e) ≤ budget/2   ⇒   every = ceil(bpt · n_ctx² / budget)
```

clamped to `[1, 64]`, evaluated on the effective (SWA-capped) ctx. Measured consequences at the 512 MB
budget: **0.5B/64 → 1** (per-token, exactly the short-sequence case the spec asks for), **0.5B/512 → 6**,
**7B/512 → 28**, **4B/512 → 72 → capped 64**, **4B/2048 → 1152 → capped 64 with a warning**. The cap is
a usability floor, not a budget guarantee: past it the budget *cannot* hold a full path, and LRU
eviction plus disk spill are what keep the process alive. An earlier draft of this section printed
`0.5B/512 → 1` and `4B/2048 → 144`; those were not derived from the formula and were wrong (the true
values are 6× and 8× larger).

Eviction: LRU over blobs, spill to `.rewind/snapshots`, and **the refcount of a node's blob blocks
eviction while that node is on the visible path**. A fork's parent blob is pinned until the child has
its own snapshot, so eviction can never strand a branch mid-fork.

At `every > 1`, a fork from an unsnapshotted node re-evaluates up to `every - 1` tokens before it can
branch — the honest cost of a 4B model on a 512 MB budget, and it is reported in the fork event as
`pre_fork_replay_ms`.

## 13. Model tiers and the 3B–4B gate

Tier 0 (0.5B) is the fast gate for every task. Tier 1 (3–4B) exists to prove the engine survives
KV-pressure spikes, and it is a **required gate before Phase 2 is called done** — but on this box it
must run with an honest resource verdict rather than a silent skip.

Facts for this machine: 7.8 GB total, **2.3 GB available**, 2.8 GB of swap already in use, 3.7 GB
free disk. A Qwen3-4B Q4_K_M is ~2.5 GB on disk and ~2.5 GB resident when fully touched, plus 72 MiB
of KV at 512 ctx and a 37 MiB compute buffer. It **fits only by swapping**, so the tier-1 gate is
defined as: unload tier 0 first (one session at a time), `n_ctx=512`, 20 tokens, 2 branches, and a
recorded verdict of either `PASS` with measured `tok/s`, `restore_ms` and peak RSS, or
`BLOCKED-RESOURCE` with the measured shortfall — never a skip, never a silent pass.

Downloading a 2.5 GB model into 3.7 GB of free disk is the step that can fail, so `scripts/fetch_tier1.sh`
checks free space, and the gate test prints the exact numbers it could not achieve.

### 13.1 Default-suite memory ceiling (measured, not tuned)

`pytest tests/` runs every module in one process, and the modules do not share a model, so the
measured `Maximum resident set size` of the default suite is **≤ 1,020,000 kB** (984,476 kB after the library and CLI modules joined; 786,092 kB before Gate 3 existed, 834,720–860,400 kB with it). That number is a
property of the process, not a target to tune: one shared 576 MiB model is resident while a module
runs, and the high-water mark also carries the Python/engine heap left by earlier modules. What
matters for leaks is the session curve, and it is flat: 20 × (create → step → delete) plateaus at
~662–669 MB with no per-session growth, and the server module on its own stays under 700 MB.

Consequently: no test may call `mallopt`/`malloc_trim` (or any other process-wide allocator knob) to
manufacture headroom — the same suite peaks at 801,008 kB without such tuning, and a number that
depends on module order is not a measurement. A test that genuinely needs a second model resident
while a module fixture's model is alive still runs in an asserted child process (§9).

## 14. Left to the builder

Exact FastAPI dependency versions (pin after first install), the Vite plugin set beyond React and
Tailwind, colour thresholds on the entropy scale (green < 0.8 bits, amber < 1.8, red ≥ 1.8 — tune
against real output), and the SQLite schema's index choices.

---

## 15. The adoption surface, and what a trace cannot tell you

The four gates close a debugger; they do not make it adoptable. The plan's Phase 5 adds the
surface developers actually integrate with: a library (`rewindllm.Session`, synchronous on the
caller's thread, no actor), a CLI, `rewindllm assert` for CI, a counterfactual sweep, sampler
A/B, UI trace replay, a KV accounting panel, and an MCP server. The design constraints from §7.7
apply unchanged — no public API hands out a live `Model`/`Context`/`KVManager`/`Tracer`, and a
result that is frozen must be frozen all the way down.

`rewindllm assert` is only trustworthy if it can tell two failures apart: *a token changed* and
*a different model replayed the same prompt*. The first is the regression we want to report; the
second is a false accusation. So both export formats now carry `meta.model_desc` and
`meta.fingerprint` (the JSON payload gained a `meta` object after `schema`), and a fingerprint
mismatch is refused **before any decode** rather than reported as a divergence.

A trace is a tree wire, and it records what the engine recorded — no more. Six limits are
deliberate and belong in any diff's documentation rather than in a clever workaround:

1. **Forced tokens carry only an id.** The child node stores `forced_token_id`; its text, logit
   and probability exist only in the parent's top-10 candidates. A forced id outside that list
   has no recorded telemetry, so it is excluded from logit deltas instead of being invented.
2. **A forced token's entropy is the parent's.** The distribution that contained the token is the
   parent node's; using anything else would be fiction. Documented at the use site.
3. **`prob` is the model's temperature-1 probability**, not the sampler's masked effective
   probability, so a `prob` delta says nothing about sampler masking.
4. **RNG states are post-draw.** Two forks of one node share a state and stay identical for one
   draw per step even while their distributions and tokens diverge — `rng_diverged_at is None` is
   correct, and the schema cannot distinguish "stream diverged" from "distribution diverged".
5. **Sampler changes on trailing steps are invisible.** `sampler_changed` compares aligned steps
   plus each path's config set; a config change on a step only the longer path reaches has no
   counterpart to compare against.
6. **A fork's forced token aligns to its parent's step**, not its own, because that is where
   `engine.tree` substitutes it when reconstructing a branch. Without that rule two sibling forks
   would look identical through their shared prefix and appear to diverge one step late.

The general principle is the one from §7.7: a record names what happened, and an analysis refuses
to answer beyond the record. Every "unknown" above is a `None` with a stated reason, never a
default that looks like data.
