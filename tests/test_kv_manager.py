"""KV manager gate: revision-keyed snapshots, exact tails, and the resume contract.

Every number here was measured on ``qwen2.5-0.5b-instruct-q8_0.gguf`` (24 layers,
2 KV heads, head_dim 64, vocab 151,936). The contract under test is design §6:
a ``llama_state_seq`` blob carries KV cells but **no logits**, so ``restore`` is
the cheap part (~0.07 ms) and ``resume`` pays one forward pass to rebuild the
logits (~44–84 ms at 0.5B) — and those logits must be bitwise identical to the
ones seen when that token was originally decoded.

Round 4 replaced lineage-keying with a **revision counter the manager owns**: the
manager is the sole owner of KV mutation, so ``decode``/``seq_rm``/``seq_cp``/
``restore``/``resume`` all bump ``revision`` and maintain the exact live tail.
A blob id names the cells under (lease, epoch, revision, position); an id can
never describe cells that have since changed.

Round 5 narrows the API to the operations the manager can model: ``seq_rm`` is a
suffix truncation, ``seq_cp`` is always full-buffer (b6500 aborts on a partial
copy), an old-epoch blob cannot be restored into a re-acquired lease (fork with
``fork_from_blob``), and the context is no longer reachable as ``kv.ctx``.

Nothing here iterates the vocabulary, and there is exactly one ``Model`` for the
whole module (this box has ~1–2 GB free and is swapping).
"""
from __future__ import annotations

import dataclasses
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from engine.kv_manager import (
    ContextTelemetry,
    KVManager,
    MemoryBudgetError,
    SeqPool,
    available_ram_bytes,
    ceiling_bytes,
    context_fingerprint,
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


@pytest.fixture(autouse=True)
def _isolated_bpt_log() -> None:
    """The once-per-model log is module state; isolation must not depend on test order."""
    import engine.kv_manager as km

    km._LOGGED_BPT.clear()


@pytest.fixture(scope="module")
def model(lib_dir: Path, model_path: Path) -> Model:
    load_libraries(lib_dir)
    m = Model(model_path)
    yield m
    m.close()


@pytest.fixture()
def ctx(model: Model) -> Context:
    c = Context(model, n_ctx=512, n_batch=64, n_ubatch=64, n_seq_max=8)
    yield c
    c.close()


@pytest.fixture()
def kv(ctx: Context, tmp_path: Path) -> KVManager:
    manager = KVManager(ctx, spill_dir=tmp_path / "snap")
    yield manager
    manager.close()


def _decode(kv: KVManager, n: int, start: int = 0, seq: int = 0) -> None:
    """Append TOKENS[start:start+n] at absolute positions start.. through the manager."""
    kv.decode(seq, TOKENS[start:start + n], start)


def _pristine(ctx: Context) -> int:
    """An untouched sequence's blob size (20 B at n_seq_max=4, 36 B at 8)."""
    return ctx.seq_get_size(ctx.n_seq_max - 1)


def _entry(kv: KVManager, blob):
    """The manager-owned storage behind a frozen blob identity (tests only)."""
    return kv._entries[blob.blob_id]


def _watch_calls(kv: KVManager, monkeypatch) -> list[str]:
    """Record every manager->context C-call wrapper that actually runs."""
    log: list[str] = []
    ctx = kv._ctx
    for name in ("seq_rm", "seq_set_data", "seq_cp", "decode"):
        original = getattr(ctx, name)

        def wrapper(*args, _name=name, _orig=original, **kwargs):
            log.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(ctx, name, wrapper)
    return log


def test_snapshot_roundtrip(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 20)
    logits_at_19 = ctx.last_logits().copy()
    blob = kv.snapshot(0, 19)
    assert blob.raw_bytes == ctx.seq_get_size(0) > 20
    assert blob.n_tokens == 20
    assert blob.epoch == 0
    assert blob.revision == 1
    assert blob.blob_id == "0.0.r1:19"
    assert blob.fingerprint == kv.fingerprint
    assert 0.0 <= blob.snapshot_ms < 1000.0
    _decode(kv, 5, start=20)                        # scribble the KV
    kv_ms = kv.restore(0, blob)
    assert isinstance(kv_ms, float)
    assert ctx.seq_get_size(0) == blob.raw_bytes
    assert np.array_equal(kv.resume(0, blob, TOKENS[19], 19), logits_at_19)


def test_blob_ids_encode_lease_epoch_revision_position(ctx: Context, tmp_path: Path) -> None:
    pool = SeqPool(4, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "ids")
    try:
        seq = pool.acquire()
        manager.decode(seq, TOKENS[:20], 0)
        first = manager.snapshot(seq)
        assert first.blob_id == f"{seq}.0.r1:19"
        assert manager.revision(seq) == 1 and manager.tail(seq) == 19
        manager.decode(seq, TOKENS[20:22], 20)
        second = manager.snapshot(seq)
        assert second.blob_id == f"{seq}.0.r2:21"
        pool.release(seq)
        pool.acquire()
        manager.decode(seq, TOKENS[:20], 0)
        third = manager.snapshot(seq)
        assert third.blob_id == f"{seq}.1.r{manager.revision(seq)}:19"
        print(f"\nids: {first.blob_id}, {second.blob_id}, {third.blob_id}")
    finally:
        manager.close()


def test_restore_into_wiped_sequence(ctx: Context, kv: KVManager) -> None:
    """The test whose absence let a no-op restore through: wipe before restoring."""
    _decode(kv, 25)
    logits_at_24 = ctx.last_logits().copy()
    blob = kv.snapshot(0, 24)
    kv.seq_rm(0, 0)
    assert ctx.seq_get_size(0) == _pristine(ctx), "sequence was not actually wiped"
    assert kv.tail(0) is None
    kv.restore(0, blob)
    assert ctx.seq_get_size(0) == blob.raw_bytes, "restore() did not put the cells back"
    assert kv.tail(0) == 24
    resumed = kv.resume(0, blob, TOKENS[24], 24)
    diff = int(np.count_nonzero(resumed != logits_at_24))
    print(f"\nwiped-sequence restore: {diff} of {resumed.size} floats differ")
    assert np.array_equal(resumed, logits_at_24), f"{diff} floats differ after restore"


def test_snapshot_after_inplace_rewind_and_diverged_decode(ctx: Context, kv: KVManager) -> None:
    """Reviewer sequence 1: an in-place rewind + diverged decode must not reuse A."""
    _decode(kv, 20)
    branch_a = kv.snapshot(0, 19)
    assert branch_a.blob_id == "0.0.r1:19"
    kv.resume(0, branch_a, TOKENS[10], 10)          # rewind into the same lease
    kv.decode(0, OTHER[11:20], 11)                  # diverge for positions 11..19
    logits_div = ctx.last_logits().copy()
    branch_b = kv.snapshot(0, 19)
    print(f"\nA={branch_a.blob_id!r} B={branch_b.blob_id!r} "
          f"same_object={branch_b is branch_a}")
    assert branch_b is not branch_a, "snapshot returned the pre-rewind blob"
    assert branch_b.blob_id != branch_a.blob_id
    assert _entry(kv, branch_b).data != _entry(kv, branch_a).data, \
        "payload did not follow the diverged cells"
    assert branch_b.n_tokens == 20
    resumed = kv.resume(0, branch_b, OTHER[19], 19)
    diff = int(np.count_nonzero(resumed != logits_div))
    print(f"resume(B) vs diverged row: {diff} of {resumed.size} differ")
    assert np.array_equal(resumed, logits_div)


def test_same_ancestor_two_continuations_are_distinct(ctx: Context, kv: KVManager) -> None:
    """Reviewer sequence 2: same ancestor, two in-place continuations."""
    _decode(kv, 16)
    ancestor = kv.snapshot(0, 15)
    kv.decode(0, TOKENS[16:20], 16)
    logits_1 = ctx.last_logits().copy()
    first = kv.snapshot(0, 19)
    kv.seq_rm(0, 16)                                # back to the ancestor, same lease
    kv.decode(0, OTHER[16:20], 16)
    logits_2 = ctx.last_logits().copy()
    second = kv.snapshot(0, 19)
    print(f"\nancestor={ancestor.blob_id!r} c1={first.blob_id!r} c2={second.blob_id!r}")
    assert first.blob_id != second.blob_id
    assert _entry(kv, first).data != _entry(kv, second).data
    assert np.array_equal(kv.resume(0, first, TOKENS[19], 19), logits_1)
    assert np.array_equal(kv.resume(0, second, OTHER[19], 19), logits_2)
    assert not np.array_equal(logits_1, logits_2)
    diff = int(np.count_nonzero(logits_1 != logits_2))
    print(f"branch rows differ in {diff} of {logits_1.size} floats")
    # 99%, not 100%: on another SIMD path one float32 out of 151,936 can coincide
    # (GitHub's runner measured 151,935 differing for the same claim in test_forking).
    assert diff > logits_1.size * 0.99, f"only {diff} floats differ between branches"


def test_snapshot_at_wrong_position_raises(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 20)
    with pytest.raises(ValueError) as err:
        kv.snapshot(0, 15)
    message = str(err.value)
    assert "15" in message and "19" in message, message
    assert "tail" in message
    assert kv.stats().count == 0, "the rejected snapshot registered a blob"


@pytest.mark.slow
def test_exact_tail_snapshot_at_4096_succeeds(ctx: Context, tmp_path: Path) -> None:
    """The case the byte-arithmetic bound could not do: an exact-tail snapshot whose
    bytes/token was measured at 16 tokens (where the header inflates it).

    Marked ``slow``: ~83 s and ~1.3 GB RSS on this box, so it is excluded from the
    default run and covered there by the 256-token test below; ``make test-all``
    runs it (with the 1024-token variant). n_ctx is 12288, not 8192: b6500 splits
    the KV cache across n_seq_max, so 8192/2 = 4096 cells per sequence and a
    decode at position 4096 fails with rc=1 (measured). 12288/2 = 6144 leaves
    room; the snapshot payload is identical (the header only depends on n_seq_max,
    not n_ctx).
    """
    big = Context(ctx.model, n_ctx=12288, n_batch=64, n_ubatch=64, n_seq_max=2)
    assert 4096 < 12288 // 2, "the follow-up decode needs a free cell"
    warm = KVManager(big, spill_dir=tmp_path / "warm")
    tuned = None
    try:
        warm.decode(1, TOKENS[:16], 0)
        bpt16 = measure_kv_bytes_per_token(big, 1, 16)
        predicted = predict_kv_bytes_per_token(big.model.n_layer, big.model.n_head_kv,
                                               big.model.head_dim)
        print(f"\nbpt measured at 16 tokens={bpt16} vs predicted={predicted} "
              f"(delta={bpt16 - predicted:+d} B)")
        assert bpt16 > predicted, "the 16-token measurement must be header-inflated here"
        tuned = KVManager(big, spill_dir=tmp_path / "tuned", bytes_per_token=bpt16)
        tokens = [11 + (i % 40) for i in range(4096)]
        tuned.decode(0, tokens, 0)
        assert tuned.tail(0) == 4095
        blob = tuned.snapshot(0)                    # None == live tail
        assert blob.n_tokens == 4096
        assert blob.raw_bytes == big.seq_get_size(0)
        print(f"4096-token exact-tail snapshot: {blob.raw_bytes:,} B "
              f"(revision {blob.revision})")
        assert tuned.snapshot(0, 4095) is blob     # same revision, same tail: reuse
        tuned.decode(0, [42], 4096)                 # one past the end still correct
        assert tuned.tail(0) == 4096
        assert big.seq_get_size(0) > blob.raw_bytes
    finally:
        warm.close()
        if tuned is not None:
            tuned.close()
        big.close()


@pytest.mark.slow
def test_exact_tail_snapshot_at_1024_succeeds(ctx: Context, tmp_path: Path) -> None:
    """Mid-size exact-tail snapshot; slow (~40 MB blob, kept off the default run).

    The default run covers the same property at 256 tokens.
    """
    big = Context(ctx.model, n_ctx=2560, n_batch=64, n_ubatch=64, n_seq_max=2)
    manager = KVManager(big, spill_dir=tmp_path / "exact")
    try:
        tokens = [11 + (i % 40) for i in range(1024)]
        manager.decode(0, tokens, 0)
        assert manager.tail(0) == 1023
        blob = manager.snapshot(0)
        assert blob.n_tokens == 1024
        assert blob.raw_bytes == big.seq_get_size(0)
        assert manager.snapshot(0, 1023) is blob
        print(f"\n1024-token exact-tail snapshot: {blob.raw_bytes:,} B")
        manager.decode(0, [42], 1024)
        assert manager.tail(0) == 1024
        assert big.seq_get_size(0) > blob.raw_bytes
    finally:
        manager.close()
        big.close()


def test_exact_tail_snapshot_at_256_succeeds(model: Model, tmp_path: Path) -> None:
    """Exact-tail snapshots above the header-dominated range, in every default run.

    Cheap on purpose (~10 MB of KV): 256 tokens is still 20x the 16-token point
    where the state header inflates the arithmetic, so an "expected bytes" bound
    regression would still show up here. Uses its own context and no fixture one,
    so the default suite keeps one context live at a time (~700 MB ceiling).
    """
    big = Context(model, n_ctx=768, n_batch=64, n_ubatch=64, n_seq_max=2)
    manager = KVManager(big, spill_dir=tmp_path / "exact256")
    try:
        tokens = [11 + (i % 40) for i in range(256)]
        manager.decode(0, tokens, 0)
        assert manager.tail(0) == 255
        blob = manager.snapshot(0)
        assert blob.n_tokens == 256
        assert blob.raw_bytes == big.seq_get_size(0)
        assert manager.snapshot(0, 255) is blob
        print(f"\n256-token exact-tail snapshot: {blob.raw_bytes:,} B")
        manager.decode(0, [42], 256)
        assert manager.tail(0) == 256
        assert big.seq_get_size(0) > blob.raw_bytes
    finally:
        manager.close()
        big.close()


def test_blob_size_per_token(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 32)
    blob = kv.snapshot(0)
    per_token = blob.raw_bytes / 32
    print(f"\n32 tokens -> {blob.raw_bytes:,} B raw = {per_token:,.0f} B/token")
    assert 12_000 <= per_token <= 12_500


def test_restore_under_15ms(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 32)
    blob = kv.snapshot(0)
    _decode(kv, 5, start=32)
    samples = [kv.restore(0, blob) for _ in range(20)]
    median, worst = statistics.median(samples), max(samples)
    print(f"\nrestore (live hit): median {median * 1e3:.3f} ms, max {worst * 1e3:.3f} ms")
    assert median < 0.015


def test_lz4_framing_not_compression(ctx: Context, tmp_path: Path) -> None:
    # Compression happens only on the way to disk now, so measure the spill file.
    manager = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=tmp_path / "lz4")
    try:
        _decode(manager, 32)
        blob = manager.snapshot(0)
        manager.enforce_budget()
        disk_path = _entry(manager, blob).disk_path
        assert disk_path is not None and disk_path.exists()
        on_disk = len(disk_path.read_bytes())
        ratio = blob.raw_bytes / on_disk
        print(f"\nLZ4 frame on disk: {blob.raw_bytes:,} B raw -> {on_disk:,} B = {ratio:.4f}x")
        # Framing/integrity only: LZ4 on fp16 KV is not a memory lever. The bound is
        # two-sided because the frame can come out a couple of bytes *larger* than the
        # payload (a GitHub runner measured 394,220 B -> 394,222 B), and asserting
        # ratio > 1.0 would then fail on the very point the test exists to make.
        assert 0.99 < ratio < 1.15
    finally:
        manager.close()


def test_budget_evicts_and_spills(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=tmp_path / "small")
    try:
        _decode(manager, 16)
        manager.snapshot(0, 15)
        _decode(manager, 5, start=16)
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


def test_seqpool_exhaustion(ctx: Context) -> None:
    pool = SeqPool(8, ctx)
    live = [pool.acquire() for _ in range(8)]
    assert len(set(live)) == 8
    assert pool.live() == list(range(8))
    with pytest.raises(RuntimeError, match="exhausted"):
        pool.acquire()
    pool.release(live[3])
    assert pool.acquire() == live[3]
    with pytest.raises(ValueError):
        pool.release(99)
    with pytest.raises(ValueError, match="n_seq_max"):
        SeqPool(ctx.n_seq_max + 1, ctx)


def test_kv_bytes_formula_matches_measured(ctx: Context, kv: KVManager,
                                           model: Model) -> None:
    assert model.vocab.n_tokens == GATE_VOCAB  # checklist T3: the gate model answered
    _decode(kv, 32)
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
    bpt = resolve_bpt(predicted, measured, log=log.append, fingerprint="model-a")
    assert bpt == measured
    assert log and "predicted=12288" in log[0] and "measured=3072" in log[0]
    assert snapshot_every_default(bpt, 512, BUDGET) == 2
    assert snapshot_every_default(predicted, 512, BUDGET) == 6
    assert resolve_bpt(predicted, None) == predicted  # no measurement -> predict
    assert len(log) == 1                             # divergence logged once per model
    # A second model instance must log its own divergence, not inherit model-a's flag.
    other: list[str] = []
    resolve_bpt(predicted, measured, log=other.append, fingerprint="model-b")
    assert len(other) == 1
    resolve_bpt(predicted, measured, log=other.append, fingerprint="model-b")
    assert len(other) == 1                           # but only once for model-b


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
        _decode(manager, 32)
        oldest = manager.snapshot(0, 31)
        manager.pin(oldest.blob_id)
        _decode(manager, 5, start=32)
        second = manager.snapshot(0, 36)
        _decode(manager, 5, start=37)
        manager.snapshot(0, 41)
        _decode(manager, 5, start=42)
        manager.snapshot(0, 46)
        manager.enforce_budget()
        st = manager.stats()
        spilled = sum(1 for e in manager._entries.values() if e.data is None)
        print(f"\npinned: {st}, live unpinned evictions={st.evictions}, spilled={spilled}")
        assert _entry(manager, oldest).data is not None, "a pinned blob was evicted"
        assert _entry(manager, oldest).pins == 1
        assert _entry(manager, second).data is None, "the LRU unpinned blob should have spilled"
        assert st.evictions == spilled >= 1
        assert st.live_bytes <= 1_100_000
    finally:
        manager.close()


def test_budget_error_when_only_pinned_remain(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=tmp_path / "full")
    try:
        _decode(manager, 16)
        blob = manager.snapshot(0, 15)               # auto-spilled: one blob > budget
        manager.pin(blob.blob_id)
        kv_ms = manager.restore(0, blob)             # reload it: now live and pinned
        assert kv_ms >= 0.0
        with pytest.raises(MemoryBudgetError, match=blob.blob_id):
            manager.enforce_budget()
    finally:
        manager.close()


def test_resume_logits_bitwise_identical(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 20)
    logits_at_19 = ctx.last_logits().copy()
    blob = kv.snapshot(0, 19)
    _decode(kv, 5, start=20)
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
    _decode(kv, 20)
    logits0 = ctx.last_logits().copy()
    kv.decode(1, OTHER[:20], 0)
    logits1 = ctx.last_logits().copy()
    blob = kv.snapshot(0, 19)
    _decode(kv, 5, start=20)                         # scribble seq 0 only
    kv.restore(0, blob)
    # Re-derive seq 1's row from its own cells 0..18: bitwise identical iff the
    # restore of seq 0 left seq 1 alone.
    kv.seq_rm(1, 19)
    kv.decode(1, [OTHER[19]], 19)
    assert np.array_equal(ctx.last_logits(), logits1)
    assert np.array_equal(kv.resume(0, blob, TOKENS[19], 19), logits0)


def test_unmodellable_ops_rejected(ctx: Context, kv: KVManager) -> None:
    """Partial rm and partial cp cannot be modelled, so they are not in the API."""
    _decode(kv, 20)
    with pytest.raises(TypeError):
        kv.seq_rm(0, 0, 5)                    # type: ignore[call-arg]
    with pytest.raises(TypeError):
        kv.seq_cp(0, 1, 10, 15)               # type: ignore[call-arg]
    with pytest.raises(ValueError, match="partial seq_rm"):
        ctx.seq_rm(0, 0, 5)
    with pytest.raises(TypeError):
        ctx.seq_cp(0, 1, 10, 15)              # type: ignore[call-arg]
    kv.seq_rm(0, 5)                           # suffix truncation still works
    assert kv.tail(0) == 4


def test_decode_rejects_gap(ctx: Context, kv: KVManager) -> None:
    """A gap is a manager-level error, not llama_decode's opaque -1."""
    with pytest.raises(ValueError) as err:
        kv.decode(0, [TOKENS[0]], 5)
    assert "0" in str(err.value) and "5" in str(err.value)
    assert ctx.seq_get_size(0) == _pristine(ctx), "the rejected decode touched the seq"
    _decode(kv, 20)
    with pytest.raises(ValueError) as err:
        kv.decode(0, [TOKENS[20]], 21)
    assert "20" in str(err.value) and "21" in str(err.value)


def test_restore_rejects_old_epoch_blob(ctx: Context, tmp_path: Path) -> None:
    """A blob from a released lease must not be restored into the new one."""
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "epoch")
    try:
        seq = pool.acquire()
        manager.decode(seq, TOKENS[:20], 0)
        old = manager.snapshot(seq)
        pool.release(seq)
        pool.acquire()                            # epoch 0 -> 1, cells wiped
        assert pool.epoch(seq) == old.epoch + 1
        size = ctx.seq_get_size(seq)
        with pytest.raises(ValueError) as err:
            manager.restore(seq, old)
        message = str(err.value)
        assert "epoch" in message
        assert str(old.epoch) in message and str(pool.epoch(seq)) in message
        assert ctx.seq_get_size(seq) == size, "a stale-epoch restore mutated the lease"
        with pytest.raises(ValueError, match="epoch"):
            manager.resume(seq, old, TOKENS[19], 19)
        assert ctx.seq_get_size(seq) == size
    finally:
        manager.close()


def test_fork_from_blob_is_the_cross_epoch_path(ctx: Context, tmp_path: Path) -> None:
    """fork_from_blob installs cells into a fresh lease; resume then has diff 0."""
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "fork")
    try:
        src = pool.acquire()
        manager.decode(src, TOKENS[:20], 0)
        source_blob = manager.snapshot(src)
        payload = _entry(manager, source_blob).data
        dst = pool.acquire()
        pool.release(dst)
        pool.acquire()                            # fresh lease, next epoch
        assert pool.epoch(dst) == source_blob.epoch + 1
        assert manager.tail(dst) is None
        manager.fork_from_blob(dst, source_blob)
        assert manager.tail(dst) == source_blob.upto_pos == 19
        assert ctx.seq_get_size(dst) == source_blob.raw_bytes
        manager.decode(dst, [TOKENS[20]], 20)     # child continuation
        row_fork = ctx.last_logits().copy()
        child = manager.snapshot(dst, 20)
        assert child.epoch == pool.epoch(dst) and child.seq_id == dst
        resumed = manager.resume(dst, child, TOKENS[20], 20)
        assert np.array_equal(resumed, row_fork), "forked continuation does not replay"
        manager.decode(src, [TOKENS[20]], 20)     # same continuation on the source
        assert np.array_equal(ctx.last_logits(), row_fork), "fork did not copy the cells"
        assert _entry(manager, source_blob).data is payload, \
            "fork_from_blob mutated the source blob"
        assert source_blob.upto_pos == 19 and source_blob.epoch == 0
    finally:
        manager.close()


def test_fork_from_blob_rejects_non_live_destination(ctx: Context, tmp_path: Path,
                                                     monkeypatch) -> None:
    """A fork writes into a lease; an unleased id is not a lease."""
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "fork-live")
    try:
        src = pool.acquire()
        manager.decode(src, TOKENS[:20], 0)
        blob = manager.snapshot(src)
        assert 1 not in pool.live()
        size = ctx.seq_get_size(1)
        calls = _watch_calls(manager, monkeypatch)
        with pytest.raises(ValueError, match="live lease"):
            manager.fork_from_blob(1, blob)
        assert calls == [], f"the refused fork reached the context: {calls}"
        assert ctx.seq_get_size(1) == size
        assert manager.tail(1) is None
    finally:
        manager.close()


def test_fork_from_blob_rejects_non_fresh_lease(ctx: Context, tmp_path: Path,
                                                monkeypatch) -> None:
    """A fork only seeds an empty lease; existing cells are refused, not overwritten."""
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "fork-fresh")
    try:
        src = pool.acquire()
        manager.decode(src, TOKENS[:20], 0)
        blob = manager.snapshot(src)
        dst = pool.acquire()
        manager.decode(dst, OTHER[:5], 0)
        size = ctx.seq_get_size(dst)
        calls = _watch_calls(manager, monkeypatch)
        with pytest.raises(ValueError, match="fresh"):
            manager.fork_from_blob(dst, blob)
        assert calls == []
        assert ctx.seq_get_size(dst) == size
        assert manager.tail(dst) == 4
    finally:
        manager.close()


def test_fork_from_blob_rejects_truncated_blob(ctx: Context, tmp_path: Path,
                                               monkeypatch) -> None:
    """The payload length is checked before the destination is touched."""
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "fork-trunc")
    try:
        src = pool.acquire()
        manager.decode(src, TOKENS[:20], 0)
        blob = manager.snapshot(src)
        entry = _entry(manager, blob)
        entry.data = entry.data[:-1000]
        dst = pool.acquire()
        size = ctx.seq_get_size(dst)
        calls = _watch_calls(manager, monkeypatch)
        with pytest.raises(RuntimeError, match="truncated"):
            manager.fork_from_blob(dst, blob)
        assert calls == []
        assert ctx.seq_get_size(dst) == size
        assert manager.tail(dst) is None
    finally:
        manager.close()


def test_blob_identity_is_immutable(ctx: Context, kv: KVManager) -> None:
    """A blob is an identity, not a mutable handle: geometry cannot be forged."""
    _decode(kv, 20)
    blob = kv.snapshot(0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        blob.upto_pos = 0                        # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        blob.raw_bytes = 1                       # type: ignore[misc]
    assert blob.upto_pos == 19 and blob.n_tokens == 20


def test_forged_capacity_rejected(ctx: Context, tmp_path: Path, monkeypatch) -> None:
    """A self-consistent but impossible identity is refused before any C call."""
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "forged")
    try:
        seq = pool.acquire()
        manager.decode(seq, TOKENS[:20], 0)
        blob = manager.snapshot(seq)
        capacity = ctx.n_ctx // ctx.n_seq_max
        forged = dataclasses.replace(blob, upto_pos=capacity, n_tokens=capacity + 1)
        calls = _watch_calls(manager, monkeypatch)
        with pytest.raises(ValueError, match="capacity"):
            manager.restore(seq, forged)
        assert calls == []
    finally:
        manager.close()


def test_close_is_terminal(ctx: Context, kv: KVManager) -> None:
    """After close() there is no state to answer from: every mutation must refuse."""
    _decode(kv, 20)
    blob = kv.snapshot(0)
    old_id = blob.blob_id
    kv.close()
    for name, call in (
        ("decode", lambda: kv.decode(0, TOKENS[20:21], 20)),
        ("seq_rm", lambda: kv.seq_rm(0, 0)),
        ("seq_cp", lambda: kv.seq_cp(0, 1)),
        ("snapshot", lambda: kv.snapshot(0)),
        ("restore", lambda: kv.restore(0, blob)),
        ("restore_by_id", lambda: kv.restore_by_id(0, old_id)),
        ("resume", lambda: kv.resume(0, blob, TOKENS[19], 19)),
        ("resume_by_id", lambda: kv.resume_by_id(0, old_id, TOKENS[19], 19)),
        ("fork_from_blob", lambda: kv.fork_from_blob(1, blob)),
        ("pin", lambda: kv.pin(old_id)),
        ("unpin", lambda: kv.unpin(old_id)),
        ("drop", lambda: kv.drop(old_id)),
        ("enforce_budget", lambda: kv.enforce_budget()),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            call()
    st = kv.stats()
    assert (st.count, st.live_bytes, st.disk_bytes) == (0, 0, 0)
    assert (st.evictions, st.hits, st.disk_capped) == (0, 0, 0)
    assert kv.get(old_id) is None
    assert kv.tail(0) is None and kv.revision(0) == 0
    assert kv.fingerprint                     # cached, still answerable
    assert kv.telemetry().n_ctx == 512        # cached, still answerable
    kv.close()                                 # idempotent, terminal
    assert ctx._ctx is None and ctx._batch is None, "context was not closed"
    ctx.close()                                # no double llama_free


def test_manager_decode_rejects_past_capacity(ctx: Context, tmp_path: Path) -> None:
    """The manager enforces n_ctx // n_seq_max even where llama.cpp is permissive."""
    small = Context(ctx.model, n_ctx=64, n_batch=64, n_ubatch=64, n_seq_max=1)
    manager = KVManager(small, spill_dir=tmp_path / "cap-decode")
    try:
        manager.decode(0, TOKENS[:64], 0)      # exactly capacity
        assert manager.tail(0) == 63
        with pytest.raises(ValueError, match="capacity"):
            manager.decode(0, [TOKENS[0]], 64)
        assert manager.tail(0) == 63, "the rejected decode changed the tail"
    finally:
        manager.close()
        small.close()


def test_snapshot_rejects_past_capacity(ctx: Context, tmp_path: Path) -> None:
    """A snapshot may not claim more cells than one sequence can hold."""
    small = Context(ctx.model, n_ctx=64, n_batch=64, n_ubatch=64, n_seq_max=1)
    manager = KVManager(small, spill_dir=tmp_path / "cap-snap")
    try:
        manager.decode(0, TOKENS[:64], 0)
        with pytest.raises(ValueError, match="capacity"):
            manager.snapshot(0, 64)            # would be 65 cells
        assert manager.stats().count == 0, "the rejected snapshot registered a blob"
    finally:
        manager.close()
        small.close()


def test_no_pool_restore_rejects_forged_capacity(ctx: Context, kv: KVManager,
                                                 monkeypatch) -> None:
    """Capacity is checked for a pool-less manager too, before any C call."""
    _decode(kv, 20)
    blob = kv.snapshot(0)
    capacity = ctx.n_ctx // ctx.n_seq_max
    forged = dataclasses.replace(blob, upto_pos=capacity, n_tokens=capacity + 1)
    calls = _watch_calls(kv, monkeypatch)
    with pytest.raises(ValueError, match="capacity"):
        kv.restore(0, forged)
    assert calls == [], f"the rejected blob reached the context: {calls}"


def test_manager_exposes_no_ctx_escape_hatch(kv: KVManager) -> None:
    """No public attribute may hand out the live Context; telemetry is frozen scalars."""
    assert not hasattr(kv, "ctx")
    assert not hasattr(kv, "ctx_view")
    leaks = [name for name in dir(kv) if not name.startswith("_")
             and isinstance(getattr(kv, name, None), Context)]
    assert leaks == [], f"public attributes exposing the live Context: {leaks}"
    tele = kv.telemetry()
    assert isinstance(tele, ContextTelemetry)
    assert (tele.n_ctx, tele.n_batch, tele.n_ubatch, tele.n_seq_max, tele.n_threads) == (
        512, 64, 64, 8, 4)
    assert tele.kv_bytes_total == predict_kv_bytes_per_token(24, 2, 64) * 512
    assert tele.model_desc
    with pytest.raises(dataclasses.FrozenInstanceError):
        tele.n_ctx = 1  # type: ignore[misc]


def test_last_logits_delegates_to_the_context(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 20)
    assert np.array_equal(kv.last_logits(), ctx.last_logits())


def test_seq_cp_bookkeeping(ctx: Context, kv: KVManager) -> None:
    """A copy is mutation: both revisions advance, the copy's tail is known."""
    _decode(kv, 20)
    row = ctx.last_logits().copy()
    src_rev, dst_rev = kv.revision(0), kv.revision(1)
    kv.seq_cp(0, 1)
    assert kv.revision(0) == src_rev + 1, "seq_cp must bump the source revision"
    assert kv.revision(1) == dst_rev + 1, "seq_cp must bump the destination revision"
    assert kv.tail(1) == 19
    blob = kv.snapshot(1)
    assert blob.blob_id == "1.0.r1:19" and blob.n_tokens == 20
    assert np.array_equal(kv.resume(1, blob, TOKENS[19], 19), row)


def test_seq_cp_rejects_non_live_destination(ctx: Context, tmp_path: Path) -> None:
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "cp-live")
    try:
        src = pool.acquire()
        manager.decode(src, TOKENS[:20], 0)
        with pytest.raises(ValueError, match="live leases"):
            manager.seq_cp(src, 1)
        assert manager.tail(1) is None
    finally:
        manager.close()


def test_duplicate_snapshot_does_not_duplicate_memory(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 16)
    first = kv.snapshot(0, 15)
    live = kv.stats().live_bytes
    hits = kv.stats().hits
    second = kv.snapshot(0, 15)
    st = kv.stats()
    assert second is first
    assert st.count == 1
    assert st.live_bytes == live
    assert st.hits > hits


def test_consecutive_snapshots_reuse_then_mutation_invalidates(ctx: Context,
                                                               kv: KVManager) -> None:
    """Reuse is an exact (seq, epoch, revision, pos) hit — and nothing more."""
    _decode(kv, 20)
    first = kv.snapshot(0)                           # None == live tail
    assert kv.snapshot(0) is first                   # no mutation in between
    assert kv.snapshot(0, 19) is first
    kv.restore_by_id(0, first.blob_id)               # mutation: revision advances
    again = kv.snapshot(0)
    assert again is not first and again.blob_id != first.blob_id
    assert _entry(kv, again).data == _entry(kv, first).data, \
        "restoring the same cells changed the payload"
    kv.decode(0, [TOKENS[25]], 20)                    # diverged continuation
    diverged = kv.snapshot(0)
    assert diverged.blob_id != first.blob_id and diverged.n_tokens == 21
    assert kv.snapshot(0) is diverged


def test_pooled_seq_reuse_does_not_inherit_kv(ctx: Context, tmp_path: Path) -> None:
    """A reused pooled seq is a new lease: its snapshots must be new blobs."""
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "pool")
    try:
        seq = pool.acquire()
        manager.decode(seq, TOKENS[:16], 0)
        logits_a = ctx.last_logits().copy()
        first = manager.snapshot(seq)
        pool.release(seq)                            # wipe + epoch bump
        assert ctx.seq_get_size(seq) == _pristine(ctx), "release() did not wipe the seq"
        again = pool.acquire()
        assert again == seq and pool.epoch(seq) == first.epoch + 1
        assert manager.tail(seq) is None, "the manager kept the previous lease's tail"
        manager.decode(seq, OTHER[:16], 0)
        logits_b = ctx.last_logits().copy()
        second = manager.snapshot(seq)
        print(f"\nepoch 0 blob {first.blob_id!r}, epoch 1 blob {second.blob_id!r}")
        assert first.blob_id != second.blob_id
        assert first.epoch == 0 and second.epoch == 1
        assert _entry(manager, first).data != _entry(manager, second).data, \
            "the new epoch inherited the old branch's KV"
        assert manager.stats().count == 2
        assert not np.array_equal(logits_a, logits_b)
        assert np.array_equal(manager.resume(seq, second, OTHER[15], 15), logits_b)
    finally:
        manager.close()


def test_lease_release_bumps_epoch_and_resets_tail(ctx: Context, tmp_path: Path) -> None:
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "lease")
    try:
        seq = pool.acquire()
        manager.decode(seq, TOKENS[:16], 0)
        first = manager.snapshot(seq)
        epoch, revision = pool.epoch(seq), manager.revision(seq)
        pool.release(seq)
        assert pool.epoch(seq) == epoch + 1
        assert manager.tail(seq) is None
        assert manager.revision(seq) > revision, "a wiped lease must advance revision"
        assert pool.acquire() == seq
        with pytest.raises(ValueError, match="empty"):
            manager.snapshot(seq)
    finally:
        manager.close()


def test_snapshot_after_foreign_restore_does_not_reuse(ctx: Context, kv: KVManager) -> None:
    """Cells from another blob are a different identity, even at the same position."""
    _decode(kv, 20)
    branch_a = kv.snapshot(0, 19)
    kv.decode(1, OTHER[:20], 0)
    logits_b = ctx.last_logits().copy()
    branch_b = kv.snapshot(1, 19)
    assert branch_a.blob_id != branch_b.blob_id
    kv.restore_by_id(0, branch_b.blob_id)             # lease 0 now holds branch B
    assert ctx.seq_get_size(0) == branch_b.raw_bytes
    after = kv.snapshot(0, 19)
    print(f"\nbranch A {branch_a.blob_id!r}, branch B {branch_b.blob_id!r}, "
          f"after foreign restore {after.blob_id!r}")
    assert after is not branch_a, "snapshot returned the other branch's blob"
    assert after.blob_id != branch_a.blob_id
    assert len(_entry(kv, after).data) == len(_entry(kv, branch_b).data)
    assert _entry(kv, after).data != _entry(kv, branch_a).data, \
        "snapshot did not capture the restored cells"
    assert after.n_tokens == branch_b.n_tokens == 20
    assert np.array_equal(kv.resume_by_id(0, after.blob_id, OTHER[19], 19), logits_b)


def test_truncated_blob_rejected(ctx: Context, tmp_path: Path) -> None:
    resident = KVManager(ctx, spill_dir=tmp_path / "trunc")
    try:
        _decode(resident, 20)
        blob = resident.snapshot(0)
        size = ctx.seq_get_size(0)
        good = _entry(resident, blob).data
        assert good is not None
        _entry(resident, blob).data = good[:-1000]   # resident path, shortened
        with pytest.raises(RuntimeError, match="truncated|expected"):
            resident.restore(0, blob)
        assert ctx.seq_get_size(0) == size, "a rejected blob still touched the sequence"
        _entry(resident, blob).data = good
    finally:
        resident.close()
    # One context at a time: the spilled half gets its own context afterwards.
    other = Context(ctx.model, n_ctx=64, n_batch=64, n_ubatch=64, n_seq_max=2)
    spilled = KVManager(other, budget_bytes=64 * 1024, spill_dir=tmp_path / "trunc-disk")
    try:
        spilled.decode(0, TOKENS[:20], 0)
        disk_blob = spilled.snapshot(0)              # auto-spilled: > 64 KB budget
        disk_entry = _entry(spilled, disk_blob)
        assert disk_entry.disk_path is not None
        payload = disk_entry.disk_path.read_bytes()
        disk_entry.disk_path.write_bytes(payload[:-1000])   # disk path, shortened
        with pytest.raises(RuntimeError):
            spilled.restore(0, disk_blob)
        assert other.seq_get_size(0) == disk_blob.raw_bytes
    finally:
        spilled.close()
        other.close()


def test_foreign_blob_rejected(ctx: Context, kv: KVManager, model: Model,
                               tmp_path: Path) -> None:
    """A blob is valid only for the model, n_ctx and n_seq_max it came from.

    The two foreign contexts are taken one at a time and closed before the main
    assertions, so the default run never holds three contexts at once.
    """
    other_ctx = Context(model, n_ctx=128, n_batch=64, n_ubatch=64, n_seq_max=4)
    foreign = KVManager(other_ctx, spill_dir=tmp_path / "foreign")
    try:
        foreign.decode(0, TOKENS[:20], 0)
        blob = foreign.snapshot(0)
        foreign_fp = foreign.fingerprint
        assert blob.fingerprint == foreign_fp
    finally:
        foreign.close()
        other_ctx.close()

    narrow_ctx = Context(model, n_ctx=256, n_batch=64, n_ubatch=64, n_seq_max=2)
    narrow = KVManager(narrow_ctx, spill_dir=tmp_path / "narrow")
    try:
        narrow_fp = narrow.fingerprint
    finally:
        narrow.close()
        narrow_ctx.close()

    assert foreign_fp != kv.fingerprint        # different n_ctx
    assert narrow_fp != kv.fingerprint         # different n_seq_max
    assert context_fingerprint(ctx) == kv.fingerprint   # derived, not random
    _decode(kv, 20)
    logits = ctx.last_logits().copy()
    size = ctx.seq_get_size(0)
    with pytest.raises(ValueError, match="fingerprint"):
        kv.restore(0, blob)
    with pytest.raises(ValueError, match="fingerprint"):
        kv.resume(0, blob, TOKENS[19], 19)
    assert ctx.seq_get_size(0) == size, "a rejected blob touched the sequence"
    kv.seq_rm(0, 19)
    kv.decode(0, [TOKENS[19]], 19)
    assert np.array_equal(ctx.last_logits(), logits)
    # Same model and dims, deliberately tampered provenance: the check, not
    # llama.cpp's own n_ctx validation, is what must reject it.
    forged = dataclasses.replace(blob, fingerprint="0000000000000000")
    with pytest.raises(ValueError, match="fingerprint"):
        kv.restore(0, forged)
    assert ctx.seq_get_size(0) == size


def test_snapshot_rejects_tail(ctx: Context, kv: KVManager) -> None:
    """snapshot(seq, pos) must equal the live tail, not "whatever fits"."""
    _decode(kv, 32)
    with pytest.raises(ValueError, match="live tail"):
        kv.snapshot(0, 15)
    blob = kv.snapshot(0, 31)
    assert blob.n_tokens == 32


def test_snapshot_rejects_pos_beyond_tail(ctx: Context, kv: KVManager) -> None:
    """The other side: you cannot snapshot a position the sequence has not reached."""
    _decode(kv, 16)
    with pytest.raises(ValueError) as err:
        kv.snapshot(0, 20)
    assert "20" in str(err.value) and "15" in str(err.value)
    assert kv.stats().count == 0, "the rejected snapshot registered a blob"
    assert kv.snapshot(0, 15).n_tokens == 16     # the live tail itself is allowed


def test_bytes_per_token_is_policy_only(ctx: Context, tmp_path: Path) -> None:
    """bytes_per_token feeds budget policy, never snapshot correctness."""
    for i, bpt in enumerate((1, 10**9)):
        small = Context(ctx.model, n_ctx=64, n_batch=64, n_ubatch=64, n_seq_max=2)
        manager = KVManager(small, spill_dir=tmp_path / f"bpt{i}", bytes_per_token=bpt)
        try:
            _decode(manager, 16)
            assert manager.snapshot(0).n_tokens == 16   # tail equality, no arithmetic
        finally:
            manager.close()
            small.close()


def test_foreign_same_fingerprint_blob_rejected(ctx: Context, tmp_path: Path) -> None:
    """Two managers on one Context share a fingerprint; a foreign blob must still be
    rejected before it mutates the context."""
    first = KVManager(ctx, spill_dir=tmp_path / "a")
    second = KVManager(ctx, spill_dir=tmp_path / "b")
    try:
        assert first.fingerprint == second.fingerprint
        _decode(first, 20)
        blob = first.snapshot(0)
        _decode(first, 4, start=20)
        size = ctx.seq_get_size(0)
        with pytest.raises(ValueError, match=blob.blob_id):
            second.restore(0, blob)
        assert ctx.seq_get_size(0) == size, "a rejected blob mutated the context"
        with pytest.raises(ValueError, match=blob.blob_id):
            second.resume(0, blob, TOKENS[19], 19)
        assert ctx.seq_get_size(0) == size
    finally:
        first.close()
        second.close()


def test_fingerprint_includes_model_source(ctx: Context, kv: KVManager, model: Model,
                                           model_path: Path, monkeypatch) -> None:
    """Same dims, same library, different GGUF file => not mutually restorable."""
    assert model.source == (str(model_path), model_path.stat().st_size)
    assert context_fingerprint(ctx) == kv.fingerprint
    path, size = model.source
    monkeypatch.setattr(Model, "source", property(lambda self: (path + ".copy", size)))
    assert context_fingerprint(ctx) != kv.fingerprint, "the file identity is not in the hash"


def test_disk_cap_drops_lru(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=64 * 1024, max_disk_bytes=300_000,
                        spill_dir=tmp_path / "cap")
    try:
        _decode(manager, 16)
        first = manager.snapshot(0, 15)              # ~197 KB payload
        _decode(manager, 8, start=16)
        second = manager.snapshot(0, 23)             # ~296 KB payload
        st = manager.stats()
        files = sorted(p.name for p in (tmp_path / "cap").glob("*.lz4"))
        print(f"\ndisk cap: {st}; files={files}")
        assert st.disk_capped >= 1
        assert st.disk_bytes <= 300_000
        assert manager.get(first.blob_id) is None, "the LRU disk blob should be gone"
        assert manager.get(second.blob_id) is second
    finally:
        manager.close()


def test_get_and_restore_by_id(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 20)
    logits = ctx.last_logits().copy()
    blob = kv.snapshot(0)
    assert kv.get(blob.blob_id) is blob
    assert kv.get("no-such-blob") is None
    _decode(kv, 5, start=20)
    assert np.array_equal(kv.resume_by_id(0, blob.blob_id, TOKENS[19], 19), logits)
    _decode(kv, 5, start=20)
    kv.restore_by_id(0, blob.blob_id)
    with pytest.raises(KeyError):
        kv.restore_by_id(0, "no-such-blob")
    with pytest.raises(KeyError):
        kv.resume_by_id(0, "no-such-blob", TOKENS[19], 19)
    with pytest.raises(ValueError, match="hole"):
        kv.resume_by_id(0, blob.blob_id, TOKENS[24], 24)


def test_stats_reset_on_close(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=tmp_path / "reset")
    _decode(manager, 16)
    manager.snapshot(0, 15)
    assert manager.stats().evictions > 0
    manager.close()
    st = manager.stats()
    assert (st.count, st.live_bytes, st.disk_bytes) == (0, 0, 0)
    assert (st.evictions, st.hits, st.disk_capped) == (0, 0, 0)


def test_measure_rejects_short_sequence(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 15)
    with pytest.raises(ValueError, match=">= 16"):
        measure_kv_bytes_per_token(ctx, 0, 1)
    with pytest.raises(ValueError, match=">= 16"):
        measure_kv_bytes_per_token(ctx, 0, 15)


def test_unpin_below_zero_raises(ctx: Context, kv: KVManager) -> None:
    _decode(kv, 16)
    blob = kv.snapshot(0)
    kv.pin(blob.blob_id)
    kv.unpin(blob.blob_id)
    with pytest.raises(ValueError, match="below zero"):
        kv.unpin(blob.blob_id)
    with pytest.raises(KeyError):
        kv.pin("no-such-blob")


def test_spill_reload_roundtrip(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=128 * 1024, spill_dir=tmp_path / "reload")
    try:
        _decode(manager, 20)
        logits_at_19 = ctx.last_logits().copy()
        blob = manager.snapshot(0)                   # 246 KB blob, 128 KB budget
        manager.enforce_budget()
        assert _entry(manager, blob).data is None and \
            _entry(manager, blob).disk_path is not None
        _decode(manager, 5, start=20)
        resumed = manager.resume(0, blob, TOKENS[19], 19)
        assert _entry(manager, blob).data is not None
        assert np.array_equal(resumed, logits_at_19)
        manager.drop(blob.blob_id)
        assert manager.stats().count == 0
        assert not list((tmp_path / "reload").glob("*.lz4"))
    finally:
        manager.close()


def test_stats_accounting_conserved(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=100 * 1024, spill_dir=tmp_path / "acct")
    try:
        _decode(manager, 16)
        blob = manager.snapshot(0)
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
    _decode(manager, 16)
    manager.snapshot(0)
    manager.enforce_budget()
    assert list(spill.glob("*.lz4"))
    manager.close()
    manager.close()
    assert not list(spill.glob("*.lz4"))
    assert manager.stats().count == 0
