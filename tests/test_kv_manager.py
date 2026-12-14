"""KV manager gate: real restore, blob identity, provenance and the resume contract.

Every number here was measured on ``syntara-draft-0.5b-q8_0.gguf`` (24 layers,
2 KV heads, head_dim 64, vocab 151,936). The contract under test is design §6:
a ``llama_state_seq`` blob carries KV cells but **no logits**, so ``restore`` is
the cheap part (~0.07 ms) and ``resume`` pays one forward pass to rebuild the
logits (~44–84 ms at 0.5B) — and those logits must be bitwise identical to the
ones seen when that token was originally decoded.

The first version of this file only ever restored into a sequence that still
held the cells it was "restoring", so a resident restore that silently did
nothing passed every test. ``test_restore_into_wiped_sequence`` exists so that
bug class cannot come back: upstream ``seq_rm(seq, 0, -1)`` before restoring.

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


def _pristine(ctx: Context) -> int:
    """An untouched sequence's blob size (20 B at n_seq_max=4, 36 B at 8)."""
    return ctx.seq_get_size(ctx.n_seq_max - 1)


def test_snapshot_roundtrip(ctx: Context, kv: KVManager) -> None:
    _decode(ctx, 20)
    logits_at_19 = ctx.last_logits().copy()
    blob = kv.snapshot(0, 19)
    assert blob.raw_bytes == ctx.seq_get_size(0) > 20
    assert blob.n_tokens == 20
    assert blob.epoch == 0
    assert blob.fingerprint == kv.fingerprint
    assert 0.0 <= blob.snapshot_ms < 1000.0
    _decode(ctx, 5, start=20)                       # scribble the KV
    kv_ms = kv.restore(0, blob)
    assert isinstance(kv_ms, float)
    assert ctx.seq_get_size(0) == blob.raw_bytes
    assert np.array_equal(kv.resume(0, blob, TOKENS[19], 19), logits_at_19)


def test_restore_into_wiped_sequence(ctx: Context, kv: KVManager) -> None:
    """The test whose absence let a no-op restore through: wipe before restoring."""
    _decode(ctx, 25)
    logits_at_24 = ctx.last_logits().copy()
    blob = kv.snapshot(0, 24)
    ctx.seq_rm(0, 0, -1)
    assert ctx.seq_get_size(0) == _pristine(ctx), "sequence was not actually wiped"
    kv.restore(0, blob)
    assert ctx.seq_get_size(0) == blob.raw_bytes, "restore() did not put the cells back"
    resumed = kv.resume(0, blob, TOKENS[24], 24)
    diff = int(np.count_nonzero(resumed != logits_at_24))
    print(f"\nwiped-sequence restore: {diff} of {resumed.size} floats differ")
    assert np.array_equal(resumed, logits_at_24), f"{diff} floats differ after restore"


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
    print(f"\nrestore (live hit): median {median * 1e3:.3f} ms, max {worst * 1e3:.3f} ms")
    assert median < 0.015


def test_lz4_framing_not_compression(ctx: Context, tmp_path: Path) -> None:
    # Compression happens only on the way to disk now, so measure the spill file.
    manager = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=tmp_path / "lz4")
    try:
        _decode(ctx, 32)
        blob = manager.snapshot(0, 31)
        manager.enforce_budget()
        assert blob.disk_path is not None and blob.disk_path.exists()
        on_disk = len(blob.disk_path.read_bytes())
        ratio = blob.raw_bytes / on_disk
        print(f"\nLZ4 frame on disk: {blob.raw_bytes:,} B raw -> {on_disk:,} B = {ratio:.4f}x")
        # Framing/integrity only: LZ4 on fp16 KV is not a memory lever.
        assert 1.0 < ratio < 1.15
    finally:
        manager.close()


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


def test_pooled_seq_reuse_does_not_inherit_kv(ctx: Context, tmp_path: Path) -> None:
    """A reused pooled seq is a new branch: its snapshots must be new blobs."""
    pool = SeqPool(ctx.n_seq_max, ctx)
    manager = KVManager(ctx, pool=pool, spill_dir=tmp_path / "pool")
    try:
        seq = pool.acquire()
        _decode(ctx, 16, seq_id=seq)
        logits_a = ctx.last_logits().copy()
        first = manager.snapshot(seq, 15)
        pool.release(seq)                            # wipe + epoch bump
        assert ctx.seq_get_size(seq) == _pristine(ctx), "release() did not wipe the seq"
        again = pool.acquire()
        assert again == seq and pool.epoch(seq) == first.epoch + 1
        ctx.decode(OTHER[:16], 0, seq)
        logits_b = ctx.last_logits().copy()
        second = manager.snapshot(seq, 15)
        print(f"\nepoch 0 blob {first.blob_id!r}, epoch 1 blob {second.blob_id!r}")
        assert first.blob_id != second.blob_id
        assert first.epoch == 0 and second.epoch == 1
        assert first.data != second.data, "the new epoch inherited the old branch's KV"
        assert manager.stats().count == 2
        assert not np.array_equal(logits_a, logits_b)
        ctx.decode(OTHER[16:20], 16, seq)
        assert np.array_equal(manager.resume(seq, second, OTHER[15], 15), logits_b)
    finally:
        manager.close()


def test_lease_release_bumps_epoch_and_clears_lineage(ctx: Context) -> None:
    pool = SeqPool(ctx.n_seq_max, ctx)
    seq = pool.acquire()
    assert pool.lineage(seq) == "own"
    pool.set_lineage(seq, "0.0.o:15")
    assert pool.lineage(seq) == "0.0.o:15"
    epoch = pool.epoch(seq)
    pool.release(seq)
    assert pool.epoch(seq) == epoch + 1
    assert pool.lineage(seq) == "", "a released lease must not keep its lineage"
    assert pool.acquire() == seq
    assert pool.lineage(seq) == "own", "a fresh lease starts its own lineage"
    with pytest.raises(ValueError, match="n_seq_max"):
        SeqPool(ctx.n_seq_max + 1, ctx)


def test_snapshot_after_foreign_restore_does_not_reuse(ctx: Context, kv: KVManager) -> None:
    """Cells from another blob are a different identity, even at the same position."""
    _decode(ctx, 20)
    branch_a = kv.snapshot(0, 19)                     # lineage "own" on lease 0
    ctx.decode(OTHER[:20], 0, 1)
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
    assert after.data == branch_b.data, "snapshot did not capture the restored cells"
    assert after.n_tokens == branch_b.n_tokens == 20
    assert np.array_equal(kv.resume_by_id(0, after.blob_id, OTHER[19], 19), logits_b)


def test_snapshot_reuse_within_lineage_still_works(ctx: Context, kv: KVManager) -> None:
    """The fix must keep genuine reuse, not just disable the cache."""
    _decode(ctx, 20)
    first = kv.snapshot(0, 19)
    assert first.lineage == "own"
    kv.restore_by_id(0, first.blob_id)                # same cells, same identity
    assert kv.snapshot(0, 19) is first
    ctx.decode([TOKENS[25]], 20, 0)                   # diverge *after* the snapshot
    prefix = kv.snapshot(0, 19)
    assert prefix is first, "a diverged tail invalidated the untouched prefix"
    nxt = kv.snapshot(0, 20)
    print(f"\nprefix {prefix.blob_id!r}, next {nxt.blob_id!r}")
    assert nxt.blob_id != first.blob_id and nxt.n_tokens == 21


def test_truncated_blob_rejected(ctx: Context, tmp_path: Path) -> None:
    resident = KVManager(ctx, spill_dir=tmp_path / "trunc")
    spilled = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=tmp_path / "trunc-disk")
    try:
        _decode(ctx, 20)
        blob = resident.snapshot(0, 19)
        size = ctx.seq_get_size(0)
        good = blob.data
        assert good is not None
        blob.data = good[:-1000]                     # resident path, shortened
        with pytest.raises(RuntimeError, match="truncated|expected"):
            resident.restore(0, blob)
        assert ctx.seq_get_size(0) == size, "a rejected blob still touched the sequence"
        blob.data = good
        disk_blob = spilled.snapshot(0, 19)           # auto-spilled: > 64 KB budget
        assert disk_blob.disk_path is not None
        payload = disk_blob.disk_path.read_bytes()
        disk_blob.disk_path.write_bytes(payload[:-1000])   # disk path, shortened
        with pytest.raises(RuntimeError):
            spilled.restore(0, disk_blob)
        assert ctx.seq_get_size(0) == size
    finally:
        resident.close()
        spilled.close()


def test_foreign_blob_rejected(ctx: Context, kv: KVManager, model: Model,
                               tmp_path: Path) -> None:
    """A blob is valid only for the model, n_ctx and n_seq_max it came from."""
    other_ctx = Context(model, n_ctx=128, n_batch=64, n_ubatch=64, n_seq_max=4)
    narrow_ctx = Context(model, n_ctx=256, n_batch=64, n_ubatch=64, n_seq_max=2)
    try:
        foreign = KVManager(other_ctx, spill_dir=tmp_path / "foreign")
        narrow = KVManager(narrow_ctx, spill_dir=tmp_path / "narrow")
        try:
            other_ctx.decode(TOKENS[:20], 0, 0)
            blob = foreign.snapshot(0, 19)
            assert blob.fingerprint == foreign.fingerprint
            assert foreign.fingerprint != kv.fingerprint       # different n_ctx
            assert narrow.fingerprint != kv.fingerprint        # different n_seq_max
            assert context_fingerprint(ctx) == kv.fingerprint   # derived, not random
            _decode(ctx, 20)
            logits = ctx.last_logits().copy()
            size = ctx.seq_get_size(0)
            with pytest.raises(ValueError, match="fingerprint"):
                kv.restore(0, blob)
            with pytest.raises(ValueError, match="fingerprint"):
                kv.resume(0, blob, TOKENS[19], 19)
            assert ctx.seq_get_size(0) == size, "a rejected blob touched the sequence"
            ctx.seq_rm(0, 19, -1)
            ctx.decode([TOKENS[19]], 19, 0)
            assert np.array_equal(ctx.last_logits(), logits)
            # Same model and dims, deliberately tampered provenance: the check, not
            # llama.cpp's own n_ctx validation, is what must reject it.
            blob.fingerprint = "0000000000000000"
            with pytest.raises(ValueError, match="fingerprint"):
                kv.restore(0, blob)
            assert ctx.seq_get_size(0) == size
        finally:
            foreign.close()
            narrow.close()
    finally:
        other_ctx.close()
        narrow_ctx.close()


def test_snapshot_rejects_tail(ctx: Context, kv: KVManager) -> None:
    """snapshot(seq, pos) is a prefix contract, not "whatever the seq holds"."""
    _decode(ctx, 32)
    with pytest.raises(ValueError, match="beyond upto_pos"):
        kv.snapshot(0, 15)
    blob = kv.snapshot(0, 31)
    assert blob.n_tokens == 32


def test_snapshot_rejects_pos_beyond_tail(ctx: Context, kv: KVManager) -> None:
    """The other side: you cannot snapshot a position the sequence has not reached."""
    _decode(ctx, 16)
    with pytest.raises(ValueError, match="fewer than"):
        kv.snapshot(0, 20)
    assert kv.stats().count == 0, "the rejected snapshot registered a blob"
    assert kv.snapshot(0, 15).n_tokens == 16     # the live tail itself is allowed


def test_measured_bpt_drives_snapshot_bounds(ctx: Context, tmp_path: Path) -> None:
    """The session's measured bytes/token is the authority for the bound arithmetic."""
    _decode(ctx, 16)
    measured = measure_kv_bytes_per_token(ctx, 0, 16)
    tuned = KVManager(ctx, spill_dir=tmp_path / "bpt", bytes_per_token=measured)
    wrong = KVManager(ctx, spill_dir=tmp_path / "bpt-wrong", bytes_per_token=1_000)
    try:
        assert tuned.snapshot(0, 15).n_tokens == 16
        with pytest.raises(ValueError, match="beyond upto_pos"):
            wrong.snapshot(0, 15)
    finally:
        tuned.close()
        wrong.close()


def test_foreign_same_fingerprint_blob_rejected(ctx: Context, tmp_path: Path) -> None:
    """Two managers on one Context share a fingerprint; a foreign blob must still be
    rejected before it mutates the context."""
    first = KVManager(ctx, spill_dir=tmp_path / "a")
    second = KVManager(ctx, spill_dir=tmp_path / "b")
    try:
        assert first.fingerprint == second.fingerprint
        _decode(ctx, 20)
        blob = first.snapshot(0, 19)
        _decode(ctx, 4, start=20)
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
        _decode(ctx, 16)
        first = manager.snapshot(0, 15)              # ~197 KB payload
        _decode(ctx, 8, start=16)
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
    _decode(ctx, 20)
    logits = ctx.last_logits().copy()
    blob = kv.snapshot(0, 19)
    assert kv.get(blob.blob_id) is blob
    assert kv.get("no-such-blob") is None
    _decode(ctx, 5, start=20)
    assert np.array_equal(kv.resume_by_id(0, blob.blob_id, TOKENS[19], 19), logits)
    _decode(ctx, 5, start=20)
    kv.restore_by_id(0, blob.blob_id)
    with pytest.raises(KeyError):
        kv.restore_by_id(0, "no-such-blob")
    with pytest.raises(KeyError):
        kv.resume_by_id(0, "no-such-blob", TOKENS[19], 19)
    with pytest.raises(ValueError, match="hole"):
        kv.resume_by_id(0, blob.blob_id, TOKENS[24], 24)


def test_stats_reset_on_close(ctx: Context, tmp_path: Path) -> None:
    manager = KVManager(ctx, budget_bytes=64 * 1024, spill_dir=tmp_path / "reset")
    _decode(ctx, 16)
    manager.snapshot(0, 15)
    assert manager.stats().evictions > 0
    manager.close()
    st = manager.stats()
    assert (st.count, st.live_bytes, st.disk_bytes) == (0, 0, 0)
    assert (st.evictions, st.hits, st.disk_capped) == (0, 0, 0)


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
