"""KV manager gate: snapshots, sub-millisecond restore, and the resume contract.

Every number here was measured on ``syntara-draft-0.5b-q8_0.gguf`` (24 layers,
2 KV heads, head_dim 64, vocab 151,936). The contract under test is design §6:
a ``llama_state_seq`` blob carries KV cells but **no logits**, so ``restore`` is
the cheap part (~0.06 ms) and ``resume`` pays exactly one forward pass to rebuild
the logits (~44–84 ms at 0.5B) — and those logits must be bitwise identical to
the ones seen when that token was originally decoded.

Nothing here iterates the vocabulary, and there is exactly one ``Model`` for the
whole module (this box has ~1–2 GB free and is swapping).
"""
from __future__ import annotations

import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from engine.kv_manager import (
    KVManager,
    MemoryBudgetError,
    SeqPool,
    available_ram_bytes,
    ceiling_bytes,
    effective_ctx,
    measure_kv_bytes_per_token,
    predict_kv_bytes_per_token,
    resolve_bpt,
    snapshot_every_default,
)
from engine.llama_bindings import Context, Model, load_libraries

GATE_VOCAB = 151_936
BUDGET = 512 * 2**20
# Stable in-vocab ids; decoding arbitrary ids is legal and keeps the test off the tokenizer.
TOKENS = [11 + (i % 40) for i in range(64)]
OTHER = [1234 + (i % 40) for i in range(64)]


@pytest.fixture(scope="module")
def model(lib_dir: Path, model_path: Path) -> Model:
    load_libraries(lib_dir)
    m = Model(model_path)
    yield m
    m.close()


@pytest.fixture()
def ctx(model: Model) -> Context:
    c = Context(model, n_ctx=256, n_batch=64, n_ubatch=64, n_seq_max=8)
    yield c
    c.close()


@pytest.fixture()
def kv(ctx: Context, tmp_path: Path) -> KVManager:
    manager = KVManager(ctx, spill_dir=tmp_path / "snap")
    yield manager
    manager.close()


def _decode(ctx: Context, n: int, start: int = 0, seq_id: int = 0) -> None:
    """Decode TOKENS[start:start+n] into `seq_id` at absolute positions start.."""
    ctx.decode(TOKENS[start:start + n], start, seq_id)


def test_snapshot_roundtrip(ctx: Context, kv: KVManager) -> None:
    _decode(ctx, 20)
    logits_at_19 = ctx.last_logits().copy()
    blob = kv.snapshot(0, 19)
    assert blob.raw_bytes == ctx.seq_get_size(0) > 20
    _decode(ctx, 5, start=20)                       # scribble the KV
    kv_ms = kv.restore(0, blob)
    assert isinstance(kv_ms, float)
    assert ctx.seq_get_size(0) == blob.raw_bytes
    assert np.array_equal(kv.resume(0, blob, TOKENS[19], 19), logits_at_19)


def test_blob_size_per_token(ctx: Context, kv: KVManager) -> None:
    _decode(ctx, 32)
    blob = kv.snapshot(0, 31)
    per_token = blob.raw_bytes / 32
    print(f"\n32 tokens -> {blob.raw_bytes:,} B raw = {per_token:,.0f} B/token")
    assert 12_000 <= per_token <= 12_500


def test_restore_under_15ms(ctx: Context, kv: KVManager) -> None:
    _decode(ctx, 32)
    blob = kv.snapshot(0, 31)
    _decode(ctx, 5, start=32)
    samples = [kv.restore(0, blob) for _ in range(20)]
    median, worst = statistics.median(samples), max(samples)
    print(f"\nrestore: median {median * 1e3:.3f} ms, max {worst * 1e3:.3f} ms")
    assert median < 0.015


def test_lz4_framing_not_compression(ctx: Context, kv: KVManager) -> None:
    _decode(ctx, 32)
    blob = kv.snapshot(0, 31)
    assert blob.data is not None
    ratio = blob.raw_bytes / len(blob.data)
    print(f"\nLZ4 framing: {blob.raw_bytes:,} B -> {len(blob.data):,} B = {ratio:.4f}x")
    # Framing/integrity only: LZ4 on fp16 KV buys ~1.025x, never a memory lever.
    assert 1.0 < ratio < 1.15


def test_budget_evicts_and_spills(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=tmp_path / "small")
    try:
        _decode(ctx, 16)
        manager.snapshot(0, 15)
        _decode(ctx, 5, start=16)
        manager.snapshot(0, 20)
        manager.enforce_budget()
        st = manager.stats()
        files = sorted((tmp_path / "small").glob("*.lz4"))
        print(f"\nstats after eviction: {st}; spill files: {[f.name for f in files]}; "
              f"file bytes: {sum(f.stat().st_size for f in files):,}")
        assert st.evictions > 0
        assert files, "no spill file was written"
        assert st.disk_bytes > 0
        assert st.live_bytes <= 64 * 1024
    finally:
        manager.close()


def test_seqpool_exhaustion() -> None:
    pool = SeqPool(8)
    live = [pool.acquire() for _ in range(8)]
    assert len(set(live)) == 8
    assert pool.live() == list(range(8))
    with pytest.raises(RuntimeError, match="exhausted"):
        pool.acquire()
    pool.release(live[3])
    assert pool.acquire() == live[3]
    with pytest.raises(ValueError):
        pool.release(99)


def test_kv_bytes_formula_matches_measured(ctx: Context, model: Model) -> None:
    assert model.vocab.n_tokens == GATE_VOCAB  # checklist T3: the gate model answered
    _decode(ctx, 32)
    measured = measure_kv_bytes_per_token(ctx, 0, 32)
    predicted = predict_kv_bytes_per_token(model.n_layer, model.n_head_kv, model.head_dim)
    print(f"\npredicted={predicted} measured={measured} delta={measured - predicted:+d} B")
    assert predicted == 12_288
    assert abs(predicted - measured) <= 32


def test_predict_pure_dims() -> None:
    assert predict_kv_bytes_per_token(24, 2, 64) == 12_288
    assert predict_kv_bytes_per_token(36, 8, 128) == 147_456
    assert predict_kv_bytes_per_token(42, 2, 256) == 2 * 42 * 2 * 256 * 2
    assert effective_ctx(8192, 4096) == 4096          # Gemma-like SWA cap
    assert effective_ctx(8192, 0) == 8192             # qwen2: no sliding window
    assert effective_ctx(512, 4096) == 512


def test_ceiling_and_available_ram() -> None:
    assert available_ram_bytes() > 0
    # 35% of 2 GiB is 751 MB, below a 4 GiB config cap, so RAM wins on this box.
    assert ceiling_bytes(12_288, 1024, 2 * 2**30, 4 * 2**30) == int(0.35 * 2 * 2**30)
    assert ceiling_bytes(12_288, 1024, 8 * 2**30, BUDGET) == BUDGET  # config wins


def test_measured_overrides_predicted() -> None:
    predicted = 12_288
    measured = predicted // 4                        # an MLA-like blob 4x smaller
    log: list[str] = []
    bpt = resolve_bpt(predicted, measured, log=log.append)
    assert bpt == measured
    assert log and "predicted=12288" in log[0] and "measured=3072" in log[0]
    assert snapshot_every_default(bpt, 512, BUDGET) == 2
    assert snapshot_every_default(predicted, 512, BUDGET) == 6
    assert resolve_bpt(predicted, None) == predicted  # no measurement -> predict
    assert len(log) == 1                             # divergence logged once per model


def test_snapshot_every_defaults() -> None:
    fitting = {(12_288, 64): 1, (12_288, 128): 1, (12_288, 256): 2,
               (12_288, 512): 6, (57_344, 512): 28}
    for (bpt, n_ctx), expected in fitting.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert snapshot_every_default(bpt, n_ctx, BUDGET) == expected
    # The cap is a usability floor, not a budget guarantee: past it a full path
    # cannot be resident, and saying so silently would be a lie about cost.
    for bpt, n_ctx in ((147_456, 512), (147_456, 2048)):
        with pytest.warns(RuntimeWarning, match="capped at 64"):
            assert snapshot_every_default(bpt, n_ctx, BUDGET) == 64


def test_pinned_blob_not_evicted(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=1_100_000, spill_dir=tmp_path / "pins")
    try:
        _decode(ctx, 32)
        oldest = manager.snapshot(0, 31)
        manager.pin(oldest.blob_id)
        _decode(ctx, 5, start=32)
        second = manager.snapshot(0, 36)
        _decode(ctx, 5, start=37)
        manager.snapshot(0, 41)
        _decode(ctx, 5, start=42)
        manager.snapshot(0, 46)
        manager.enforce_budget()
        st = manager.stats()
        spilled = sum(1 for b in manager._blobs.values() if b.data is None)
        print(f"\npinned: {st}, live unpinned evictions={st.evictions}, spilled={spilled}")
        assert oldest.data is not None, "a pinned blob was evicted"
        assert oldest.pins == 1
        assert second.data is None, "the LRU unpinned blob should have spilled"
        assert st.evictions == spilled >= 1
        assert st.live_bytes <= 1_100_000
    finally:
        manager.close()


def test_budget_error_when_only_pinned_remain(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=tmp_path / "full")
    try:
        _decode(ctx, 16)
        blob = manager.snapshot(0, 15)               # auto-spilled: one blob > budget
        manager.pin(blob.blob_id)
        kv_ms = manager.restore(0, blob)             # reload it: now live and pinned
        assert kv_ms >= 0.0
        with pytest.raises(MemoryBudgetError, match=blob.blob_id):
            manager.enforce_budget()
    finally:
        manager.close()


def test_resume_logits_bitwise_identical(ctx: Context, kv: KVManager) -> None:
    _decode(ctx, 20)
    logits_at_19 = ctx.last_logits().copy()
    blob = kv.snapshot(0, 19)
    _decode(ctx, 5, start=20)
    kv_ms = kv.restore(0, blob) * 1e3
    t0 = time.perf_counter()
    resumed = kv.resume(0, blob, TOKENS[19], 19)
    resume_ms = (time.perf_counter() - t0) * 1e3
    rebuild_ms = resume_ms - kv_ms
    print(f"\nrestore kv={kv_ms:.3f} ms, logit rebuild={rebuild_ms:.1f} ms, "
          f"total={resume_ms:.1f} ms")
    assert np.array_equal(resumed, logits_at_19), "resume() did not reproduce the row"
    assert resumed.shape == (GATE_VOCAB,)
    assert kv_ms < 15.0
    assert rebuild_ms > 0.0


def test_restore_does_not_disturb_other_seqs(ctx: Context, kv: KVManager) -> None:
    _decode(ctx, 20)
    logits0 = ctx.last_logits().copy()
    ctx.decode(OTHER[:20], 0, 1)
    logits1 = ctx.last_logits().copy()
    blob = kv.snapshot(0, 19)
    _decode(ctx, 5, start=20)                        # scribble seq 0 only
    kv.restore(0, blob)
    # Re-derive seq 1's row from its own cells 0..18: bitwise identical iff the
    # restore of seq 0 left seq 1 alone.
    ctx.seq_rm(1, 19, -1)
    ctx.decode([OTHER[19]], 19, 1)
    assert np.array_equal(ctx.last_logits(), logits1)
    assert np.array_equal(kv.resume(0, blob, TOKENS[19], 19), logits0)


def test_duplicate_snapshot_does_not_duplicate_memory(ctx: Context, kv: KVManager) -> None:
    _decode(ctx, 16)
    first = kv.snapshot(0, 15)
    live = kv.stats().live_bytes
    hits = kv.stats().hits
    second = kv.snapshot(0, 15)
    st = kv.stats()
    assert second is first
    assert st.count == 1
    assert st.live_bytes == live
    assert st.hits > hits


def test_measure_rejects_short_sequence(ctx: Context) -> None:
    _decode(ctx, 15)
    with pytest.raises(ValueError, match=">= 16"):
        measure_kv_bytes_per_token(ctx, 0, 1)
    with pytest.raises(ValueError, match=">= 16"):
        measure_kv_bytes_per_token(ctx, 0, 15)


def test_unpin_below_zero_raises(ctx: Context, kv: KVManager) -> None:
    _decode(ctx, 16)
    blob = kv.snapshot(0, 15)
    kv.pin(blob.blob_id)
    kv.unpin(blob.blob_id)
    with pytest.raises(ValueError, match="below zero"):
        kv.unpin(blob.blob_id)
    with pytest.raises(KeyError):
        kv.pin("no-such-blob")


def test_spill_reload_roundtrip(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=128 * 1024, spill_dir=tmp_path / "reload")
    try:
        _decode(ctx, 20)
        logits_at_19 = ctx.last_logits().copy()
        blob = manager.snapshot(0, 19)               # 246 KB blob, 128 KB budget
        manager.enforce_budget()
        assert blob.data is None and blob.disk_path is not None
        _decode(ctx, 5, start=20)
        resumed = manager.resume(0, blob, TOKENS[19], 19)
        assert blob.data is not None
        assert np.array_equal(resumed, logits_at_19)
        manager.drop(blob.blob_id)
        assert manager.stats().count == 0
        assert not list((tmp_path / "reload").glob("*.lz4"))
    finally:
        manager.close()


def test_stats_accounting_conserved(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=100 * 1024, spill_dir=tmp_path / "acct")
    try:
        _decode(ctx, 16)
        blob = manager.snapshot(0, 15)
        total = manager.stats().live_bytes + manager.stats().disk_bytes
        assert total == blob.raw_bytes
        manager.enforce_budget()
        st = manager.stats()
        assert st.live_bytes == 0 and st.disk_bytes == blob.raw_bytes
        manager.restore(0, blob)
        st = manager.stats()
        assert st.live_bytes == blob.raw_bytes and st.disk_bytes == 0
        manager.drop(blob.blob_id)
        st = manager.stats()
        assert st.count == 0 and st.live_bytes == 0 and st.disk_bytes == 0
    finally:
        manager.close()


def test_close_is_idempotent_and_removes_spill(ctx: Context, tmp_path: Path) -> None:
    spill = tmp_path / "close"
    manager = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=spill)
    _decode(ctx, 16)
    manager.snapshot(0, 15)
    manager.enforce_budget()
    assert list(spill.glob("*.lz4"))
    manager.close()
    manager.close()
    assert not list(spill.glob("*.lz4"))
    assert manager.stats().count == 0
