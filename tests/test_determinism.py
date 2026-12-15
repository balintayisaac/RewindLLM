"""Gate 1 — determinism and replay.

The gate has two halves because token equality alone can hide a KV bug (a wrong
cache still samples the same near-argmax token at 0.8 temperature) and logit
equality alone does not prove the *branch* replays. Both are asserted:

1. after ``kv.restore_by_id`` + ``resume_at``'s forced-token decode, the row is
   bit-exact (``np.count_nonzero(replay_row != original_row) == 0``);
2. the replayed step's ``RngState`` equals the original step's;
3. every remaining token is identical (100%);
4. ``kv.restore_by_id`` alone is under 15 ms, printed next to the ``resume_at``
   wall time so the KV-versus-rebuild split stays visible.

Positions are tail-relative, never list indices: the decision after the restore
is at ``pos == blob.upto_pos + 2`` and the tail after it is
``blob.upto_pos + 1``.

The three extra tests keep the gate non-vacuous: a lost KV must be detectable, a
sibling branch from the same blob must differ, and an interval snapshot must not
disturb a live sequence.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from engine.kv_manager import KVManager, SeqPool
from engine.llama_bindings import Context, Model, load_libraries
from engine.sampler import SamplerConfig
from engine.tracer import Tracer

PROMPT = "<|im_start|>user\nExplain KV cache briefly.<|im_end|>\n<|im_start|>assistant\n"
N_TOKENS, SNAPSHOT_AT = 50, 20          # 50 decoded tokens; snapshot before token 20
GREEDY = SamplerConfig(temperature=0.0)
SAMPLED = SamplerConfig(temperature=0.8, top_k=40, top_p=0.95, min_p=0.05, seed=1234)


@pytest.fixture(scope="module")
def model(lib_dir: Path, model_path: Path) -> Model:
    load_libraries(lib_dir)
    m = Model(model_path)
    yield m
    m.close()


@pytest.fixture()
def ctx(model: Model) -> Context:
    # capacity = n_ctx // n_seq_max = 256, enough for 50 tokens + a 14-token prompt
    c = Context(model, n_ctx=512, n_batch=64, n_ubatch=64, n_seq_max=2)
    yield c
    c.close()


@pytest.fixture()
def kv(ctx: Context, tmp_path: Path) -> KVManager:
    manager = KVManager(ctx, spill_dir=tmp_path / "snap")
    yield manager
    manager.close()


@pytest.fixture(scope="module")
def prompt_ids(model: Model) -> list[int]:
    ids = model.vocab.tokenize(PROMPT, add_special=False)
    assert len(ids) + N_TOKENS <= 512 // 2, f"prompt of {len(ids)} tokens exceeds capacity"
    return ids


def _run_and_snapshot(tracer: Tracer, kv: KVManager, seq: int,
                      prompt_ids: list[int]):
    """One pass: prefill + N_TOKENS appends, snapshot at SNAPSHOT_AT.

    Returns ``(results, tokens, blob, row_after)`` where ``blob`` was taken right
    after ``results[SNAPSHOT_AT]`` (so it holds prompt + SNAPSHOT_AT tokens) and
    ``row_after`` is the row of ``results[SNAPSHOT_AT + 1]`` — the row the replay
    must reproduce after its forced-token decode.
    """
    results = [tracer.prefill(seq, prompt_ids)]
    blob = None
    row_after = None
    for _ in range(N_TOKENS):
        results.append(tracer.append(seq, results[-1].token_id))
        if len(results) == SNAPSHOT_AT + 1:
            blob = kv.snapshot(seq)
        elif len(results) == SNAPSHOT_AT + 2:
            row_after = tracer.last_logits().copy()
    assert blob is not None and row_after is not None, "snapshot/row capture missed"
    return results, [r.token_id for r in results], blob, row_after


@pytest.mark.parametrize("cfg", [GREEDY, SAMPLED])
def test_replay_is_bit_identical(ctx: Context, kv: KVManager, model: Model,
                                 prompt_ids: list[int], cfg: SamplerConfig,
                                 monkeypatch) -> None:
    forks: list[int] = []
    real_fork = kv.fork_from_blob

    def counting_fork(dst_seq: int, blob_arg) -> None:
        forks.append(dst_seq)
        real_fork(dst_seq, blob_arg)

    monkeypatch.setattr(kv, "fork_from_blob", counting_fork)

    tracer = Tracer(kv, model, cfg)
    tracer.set_config(cfg, reseed=True)
    results, tokens, blob, row_after = _run_and_snapshot(tracer, kv, 0, prompt_ids)
    base = len(prompt_ids)

    # alignment invariants: everything below is tail-relative
    assert blob.n_tokens == base + SNAPSHOT_AT
    assert kv.tail(0) == base + N_TOKENS - 1

    # Destroy every cell first: a restore that is a silent no-op must not be able
    # to pass by reading cells the sequence already held (the round-1 bug class).
    kv.seq_rm(0, 0)
    assert kv.tail(0) is None
    t0 = time.perf_counter()
    kv.restore_by_id(0, blob.blob_id)
    kv_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    replay = tracer.resume_at(0, blob.blob_id, tokens[SNAPSHOT_AT],
                              results[SNAPSHOT_AT].rng_state)
    resume_ms = (time.perf_counter() - t1) * 1e3

    assert forks == [], "a same-sequence replay must not fork"
    assert replay.pos == blob.upto_pos + 2
    assert kv.tail(0) == blob.upto_pos + 1
    assert replay.token_id == tokens[SNAPSHOT_AT + 1]
    assert replay.rng_state == results[SNAPSHOT_AT + 1].rng_state

    token_diff = int(np.count_nonzero(tracer.last_logits() != row_after))
    print(f"\ncfg={cfg} kv_ms={kv_ms:.3f} resume_ms={resume_ms:.1f} "
          f"rebuild_ms={max(resume_ms - kv_ms, 0.0):.1f} logit_diff={token_diff}")
    assert token_diff == 0, f"{token_diff} logits differ after the restore"
    assert kv_ms < 15.0

    replayed = [replay.token_id]
    while len(replayed) < N_TOKENS - SNAPSHOT_AT:      # results[21:] = 30 tokens
        replayed.append(tracer.append(0, replayed[-1]).token_id)
    assert replayed == tokens[SNAPSHOT_AT + 1:], "the replay diverged"


def test_gate_would_catch_a_lost_kv(ctx: Context, kv: KVManager, model: Model,
                                    prompt_ids: list[int]) -> None:
    """Prove the gate's comparison can fail on this machine.

    A correct ``resume_at`` restores the blob, so wiping the sequence cannot
    change the replay — that is the property being proven. What this test shows
    is that the *reference comparison* is sensitive: with the lease wiped and no
    restore, the only row available is a restart at position 0, and it differs
    from the reference in every float; and the rewind is exact only because the
    blob is restored.
    """
    tracer = Tracer(kv, model, GREEDY)
    results, tokens, blob, row_after = _run_and_snapshot(tracer, kv, 0, prompt_ids)

    kv.seq_rm(0, 0)
    assert kv.tail(0) is None
    with pytest.raises(ValueError, match="empty"):
        tracer.append(0, tokens[SNAPSHOT_AT + 1])      # nothing to continue from

    tracer.prefill(0, prompt_ids)                      # the only move left: restart
    lost_diff = int(np.count_nonzero(tracer.last_logits() != row_after))
    print(f"\nwiped-sequence row vs reference: {lost_diff} of {row_after.size} differ")
    assert lost_diff > 0, "the gate's comparison cannot detect a lost KV"

    replay = tracer.resume_at(0, blob.blob_id, tokens[SNAPSHOT_AT],
                              results[SNAPSHOT_AT].rng_state)
    assert replay.token_id == tokens[SNAPSHOT_AT + 1]
    assert int(np.count_nonzero(tracer.last_logits() != row_after)) == 0


def test_corrupt_payload_is_detected(ctx: Context, kv: KVManager, model: Model,
                                     prompt_ids: list[int]) -> None:
    """A payload that loads (length checks pass) but is wrong must change the row.

    ``_entries`` is private on purpose: no public API corrupts storage, and this
    is the one legitimate caller — it simulates a blob that passed every
    validation and still describes different cells.
    """
    tracer = Tracer(kv, model, GREEDY)
    results, tokens, blob, row_after = _run_and_snapshot(tracer, kv, 0, prompt_ids)

    entry = kv._entries[blob.blob_id]
    data = bytearray(entry.data)
    for i in range(1024, 1024 + 4096):          # inside the cell payload, past the header
        data[i] ^= 0xFF
    entry.data = bytes(data)
    assert len(entry.data) == blob.raw_bytes, "corruption changed the payload length"

    replay = tracer.resume_at(0, blob.blob_id, tokens[SNAPSHOT_AT],
                              results[SNAPSHOT_AT].rng_state)
    diff = int(np.count_nonzero(tracer.last_logits() != row_after))
    print(f"\ncorrupt payload: logit_diff={diff} of {row_after.size}")
    assert isinstance(replay.token_id, int)
    assert diff > 0, "a corrupted payload produced the reference logits"


def test_sibling_branch_from_same_blob_differs(model: Model, prompt_ids: list[int],
                                               tmp_path: Path) -> None:
    """Same blob, different forced token: two distinct continuations, source intact."""
    big = Context(model, n_ctx=512, n_batch=64, n_ubatch=64, n_seq_max=4)
    pool = SeqPool(4, big)
    kv = KVManager(big, pool=pool, spill_dir=tmp_path / "siblings")
    try:
        src = pool.acquire()
        results, tokens, blob, row_after = _run_and_snapshot(
            Tracer(kv, model, GREEDY), kv, src, prompt_ids)
        source_bytes, source_tail = big.seq_get_data(src), kv.tail(src)

        step = results[SNAPSHOT_AT]
        first, second = step.candidates[0].token_id, step.candidates[1].token_id
        assert first != second

        tracer_a = Tracer(kv, model, GREEDY)
        branch_a = tracer_a.resume_at(pool.acquire(), blob.blob_id, first,
                                      step.rng_state)
        row_a = tracer_a.last_logits().copy()
        tracer_b = Tracer(kv, model, GREEDY)
        branch_b = tracer_b.resume_at(pool.acquire(), blob.blob_id, second,
                                      step.rng_state)
        row_b = tracer_b.last_logits().copy()

        diff = int(np.count_nonzero(row_a != row_b))
        print(f"\nsibling rows differ in {diff} of {row_a.size} floats")
        assert diff > 0, "two different forced tokens produced the same row"
        assert branch_a.token_id != branch_b.token_id
        assert big.seq_get_data(src) == source_bytes, "the source branch was touched"
        assert kv.tail(src) == source_tail
    finally:
        kv.close()
        big.close()


def test_interval_snapshot_does_not_disturb_a_live_sequence(
        ctx: Context, kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    """Snapshotting seq 0 while seq 1 advances leaves seq 0 byte-identical."""
    tracer_a = Tracer(kv, model, GREEDY)
    results_a = [tracer_a.prefill(0, prompt_ids)]
    for _ in range(4):
        results_a.append(tracer_a.append(0, results_a[-1].token_id))

    before = ctx.seq_get_data(0)
    tail_before = kv.tail(0)
    blob = kv.snapshot(0)                    # interval snapshot of the live sequence
    assert blob.n_tokens == len(prompt_ids) + 4

    tracer_b = Tracer(kv, model, GREEDY)
    results_b = [tracer_b.prefill(1, prompt_ids)]
    for _ in range(5):
        results_b.append(tracer_b.append(1, results_b[-1].token_id))

    assert ctx.seq_get_data(0) == before, "the other branch changed seq 0"
    assert kv.tail(0) == tail_before
    kv.restore_by_id(0, blob.blob_id)         # and the snapshot is still usable
    assert kv.tail(0) == blob.upto_pos
