"""Gate 2 — three-way fork: three independent KV histories, no corruption, no leaks.

Theorem under test: **a fork is a copy of the parent's KV plus one forced token,
and nothing about forking may alter the parent or its siblings.** Every
assertion below can fail: the comments name the implementation bug that would
break it.

Fixture: ``n_ctx=2048, n_seq_max=4`` (capacity 512 per sequence), 512 MiB
snapshot budget, a pool of four. The parent holds lease 0; the three forks hold
leases 1, 2, 3.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest

from engine.kv_manager import KVManager, SeqPool
from engine.llama_bindings import Context, Model, load_libraries
from engine.sampler import SamplerConfig
from engine.tracer import Tracer
from engine.tree import SessionTree, fork_branch

PROMPT = "<|im_start|>user\nExplain KV cache briefly.<|im_end|>\n<|im_start|>assistant\n"
CFG = SamplerConfig(temperature=0.8, top_k=40, top_p=0.95, min_p=0.05, seed=1234)
BUDGET = 512 * 2**20
N_PARENT_DECISIONS = 10
N_CONTINUATION = 5
GATE_VOCAB = 151_936


@pytest.fixture(scope="module")
def model(lib_dir: Path, model_path: Path) -> Model:
    load_libraries(lib_dir)
    m = Model(model_path)
    yield m
    m.close()


@pytest.fixture(scope="module")
def prompt_ids(model: Model) -> list[int]:
    return model.vocab.tokenize(PROMPT, add_special=False)


@pytest.fixture()
def rig(model: Model, tmp_path: Path):
    ctx = Context(model, n_ctx=2048, n_batch=64, n_ubatch=64, n_seq_max=4)
    pool = SeqPool(4, ctx)
    kv = KVManager(ctx, pool=pool, budget_bytes=BUDGET, spill_dir=tmp_path / "snap")
    tracer = Tracer(kv, model, CFG)
    # Header-only state of a never-decoded sequence: a real reference, not the
    # 588 + 4·n_seq_max + 12·n arithmetic.
    pristine = ctx.seq_get_data(ctx.n_seq_max - 1)
    try:
        yield ctx, kv, pool, tracer, pristine
    finally:
        kv.close()          # closes the context exactly once
        ctx.close()         # idempotent


def _branch_tokens(tree: SessionTree, node_id: str) -> list[int]:
    """Token ids the branch's KV holds, root-first (forced token substituted)."""
    path = tree.path_to(node_id)
    tokens = [node.token_id for node in path]
    for index, node in enumerate(path):
        if index and node.forced_token_id is not None:
            tokens[index - 1] = node.forced_token_id
    return tokens


def _rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def test_three_forks_are_independent(rig, model: Model, prompt_ids: list[int]) -> None:
    ctx, kv, pool, tracer, pristine = rig
    assert ctx.n_ctx // ctx.n_seq_max == 512, "the gate needs 512 cells per sequence"
    assert ctx.seq_get_size(ctx.n_seq_max - 1) < 100   # untouched slot, header only
    tree = SessionTree("gate2", prompt_ids)

    # -- grow the parent: 10 decisions, one snapshot per node ------------------
    parent_seq = pool.acquire()
    assert parent_seq == 0
    parent = tree.add_node(None, tracer.prefill(parent_seq, prompt_ids),
                           kv.snapshot(parent_seq).blob_id)
    for _ in range(N_PARENT_DECISIONS - 1):
        parent = tree.add_node(parent.node_id, tracer.append(parent_seq, parent.token_id),
                               kv.snapshot(parent_seq).blob_id)
    parent_blob = kv.snapshot(parent_seq)
    assert parent_blob.blob_id == parent.kv_blob_id     # same snapshot, reused
    parent_row = tracer.last_logits().copy()
    parent_bytes, parent_tail = ctx.seq_get_data(parent_seq), kv.tail(parent_seq)

    cands = parent.candidates[:3]
    assert len({cand.token_id for cand in cands}) == 3
    assert cands[0].prob > cands[1].prob > cands[2].prob > 0.0
    assert parent.entropy > 0.5, "the prompt's next-token distribution is not spread"

    # -- three forks, each on a fresh lease with its own tracer ----------------
    leases = [pool.acquire() for _ in range(3)]
    tracers = [Tracer(kv, model, CFG) for _ in range(3)]
    forks = [fork_branch(tree, kv, tr, lease, parent.node_id, cand.token_id)
             for tr, lease, cand in zip(tracers, leases, cands)]

    # 1. independence
    assert len({fork.node_id for fork in forks}) == 3
    assert len({fork.kv_blob_id for fork in forks}) == 3
    assert [fork.forced_token_id for fork in forks] == [cand.token_id for cand in cands]
    assert all(fork.parent_id == parent.node_id for fork in forks)
    assert all(fork.step_index == parent.step_index + 1 for fork in forks)

    # 2. parent untouched: bytes, tail, and a replayed decision row
    assert ctx.seq_get_data(parent_seq) == parent_bytes, "a fork altered the parent's cells"
    assert kv.tail(parent_seq) == parent_tail
    previous = tree.get(parent.parent_id)     # restoring node 8 and decoding its token
    tracer.resume_at(parent_seq, previous.kv_blob_id, previous.token_id,
                     previous.rng_state)
    parent_diff = int(np.count_nonzero(tracer.last_logits() != parent_row))
    print(f"\nparent logit_diff after three forks: {parent_diff}")
    assert parent_diff == 0, "the parent's decision no longer replays bitwise"

    # 3. three independent histories
    continuations: list[tuple[int, ...]] = []
    lasts = []
    rows = []
    for fork, lease, tr in zip(forks, leases, tracers):
        node = fork
        tokens = []
        for _ in range(N_CONTINUATION):
            node = tree.add_node(node.node_id, tr.append(lease, node.token_id),
                                 kv.snapshot(lease).blob_id)
            tokens.append(node.token_id)
        continuations.append(tuple(tokens))
        lasts.append(node)
        rows.append(tr.last_logits().copy())
    print(f"continuations: {continuations}")
    # Independence is a property of the cache, so assert it on the logits. The three
    # branches share a seed by construction, so two near-identical rows can draw the
    # same token from the same quantile; that is the sampler agreeing, not the KV
    # being shared. A shared KV shows up as identical rows, which this catches.
    for i, j in ((0, 1), (0, 2), (1, 2)):
        diff = int(np.count_nonzero(rows[i] != rows[j]))
        assert diff > 0, (
            f"branches {i} and {j} produce identical logits after {N_CONTINUATION} "
            f"steps: they share a KV history")
    branch_diffs = [int(np.count_nonzero(rows[i] != parent_row)) for i in range(3)]
    print(f"branch-vs-parent logit diffs: {branch_diffs}, "
          f"branch-vs-branch: {[int(np.count_nonzero(rows[i] != rows[j])) for i, j in ((0,1),(0,2),(1,2))]}")
    assert all(d > 0 for d in branch_diffs), "a branch matches the parent's row"
    for fork, last, tokens in zip(forks, lasts, continuations):
        path = _branch_tokens(tree, last.node_id)
        assert path[-N_CONTINUATION - 1:] == [fork.token_id, *tokens]
        assert path[parent.step_index] == fork.forced_token_id, \
            "the forced token is missing from the reconstructed path"

    # 4. no cross-contamination: rebuild A from its blob, compare with both rows
    last_a, last_b = lasts[0], lasts[1]
    tracers[0].append(leases[0], last_a.token_id)
    row_a = tracers[0].last_logits().copy()
    tracers[1].append(leases[1], last_b.token_id)
    row_b = tracers[1].last_logits().copy()
    ab_diff = int(np.count_nonzero(row_a != row_b))
    print(f"A vs B row diff: {ab_diff}")
    # Not `== GATE_VOCAB`: a single position out of 151,936 can land on the same
    # float32 on another SIMD path (GitHub's runner measured 151,935 here while this
    # box measures 151,936). The claim is "the rows are not shared", which 99% is.
    assert ab_diff > GATE_VOCAB * 0.99, f"two branches share logits: only {ab_diff} of {GATE_VOCAB} differ"

    kv.seq_rm(leases[0], 0)
    assert kv.tail(leases[0]) is None, "the wipe did not empty branch A's lease"
    after_wipe = ctx.seq_get_data(leases[0])
    assert after_wipe == pristine, (
        f"seq_rm left {len(after_wipe)} B in the lease, a pristine sequence is "
        f"{len(pristine)} B: the cells were not actually removed")
    kv.restore_by_id(leases[0], last_a.kv_blob_id)
    kv.decode(leases[0], [last_a.token_id], last_a.pos)
    rebuilt = kv.last_logits()
    own_diff = int(np.count_nonzero(rebuilt != row_a))
    cross_diff = int(np.count_nonzero(rebuilt != row_b))
    print(f"rebuilt A: diff vs A={own_diff}, diff vs B={cross_diff}")
    assert own_diff == 0, "restoring branch A did not reproduce its own row"
    assert cross_diff > GATE_VOCAB * 0.99, f"restoring branch A leaked into B's row: only {cross_diff} differ"

    # 5. repeatability: a reused lease forked the same way is the same branch
    pool.release(leases[2])
    assert kv.tail(leases[2]) is None
    again_lease = pool.acquire()
    assert again_lease == leases[2] and pool.epoch(again_lease) == 1
    fresh = Tracer(kv, model, CFG)
    again = fork_branch(tree, kv, fresh, again_lease, parent.node_id, cands[2].token_id)
    repeat: list[int] = []
    node = again
    for _ in range(N_CONTINUATION):
        node = tree.add_node(node.node_id, fresh.append(again_lease, node.token_id),
                             kv.snapshot(again_lease).blob_id)
        repeat.append(node.token_id)
    print(f"repeated fork continuation == original: {tuple(repeat) == continuations[2]}")
    assert tuple(repeat) == continuations[2], "the same fork produced a different branch"
    assert again.node_id != forks[2].node_id
    assert again.kv_blob_id != forks[2].kv_blob_id

    # 6. accounting: every referenced blob is registered, budget respected
    wire_ids = [node["kv_blob_id"] for node in tree.to_wire()["nodes"]
                if node["kv_blob_id"] is not None]
    blobs = [kv.get(blob_id) for blob_id in wire_ids]
    assert None not in blobs
    raw_sum = sum(blob.raw_bytes for blob in blobs)
    st = kv.stats()
    print(f"stats: {st}; referenced blobs: {len(blobs)}, raw sum: {raw_sum}")
    assert st.count == len(blobs), "the registry and the tree disagree on blob count"
    assert st.live_bytes + st.disk_bytes == raw_sum, "snapshot accounting is not conserved"
    assert st.live_bytes <= BUDGET


def test_fork_release_cycles_do_not_leak(rig, prompt_ids: list[int]) -> None:
    """20 × (acquire -> fork_from_blob -> release) must not grow RSS by 40 MiB.

    A leak would come from keeping per-fork cells/blobs (a missed release or a
    snapshot inside the cycle); each iteration restores the same parent blob.
    """
    _ctx, kv, pool, tracer, _pristine = rig
    parent_seq = pool.acquire()
    result = tracer.prefill(parent_seq, prompt_ids)
    for _ in range(N_PARENT_DECISIONS - 1):
        result = tracer.append(parent_seq, result.token_id)
    parent_blob = kv.snapshot(parent_seq)

    before_stats = kv.stats()
    gc.collect()
    start = _rss_bytes()
    peak = start
    for _ in range(20):
        lease = pool.acquire()
        kv.fork_from_blob(lease, parent_blob)
        pool.release(lease)
        peak = max(peak, _rss_bytes())      # a net check would miss a transient spike
    gc.collect()
    final = _rss_bytes()
    print(f"\nVmRSS: start {start / 2**20:.1f} MiB, peak {peak / 2**20:.1f} MiB "
          f"(peak-start {(peak - start) / 2**20:.2f} MiB), final {final / 2**20:.1f} MiB "
          f"(net {(final - start) / 2**20:+.2f} MiB)")
    assert peak - start < 40 * 2**20, \
        f"fork/release cycles peaked {((peak - start) / 2**20):.1f} MiB above the start"

    after_stats = kv.stats()
    referenced = [kv.get(blob_id) for blob_id in (parent_blob.blob_id,)]
    raw_sum = sum(blob.raw_bytes for blob in referenced)
    print(f"stats before={before_stats} after={after_stats}; raw sum={raw_sum}")
    assert after_stats.count == before_stats.count == 1, "the fork/release loop leaked blobs"
    assert after_stats.live_bytes + after_stats.disk_bytes == raw_sum
    assert after_stats.live_bytes <= BUDGET
