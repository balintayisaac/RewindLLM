"""Tests for the explicit, snapshot-able sampler.

Every assertion here is a contract the replay path depends on: float64 math,
one explicit draw per token, an RNG state that can be restored onto a branch
node, and a candidate listing that never walks the 151,936-token vocabulary
in Python.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from engine.sampler import (
    SamplerConfig,
    apply_min_p,
    apply_top_k,
    apply_top_p,
    build_probs,
    candidates,
    entropy_bits,
    make_rng,
    rng_from_state,
    rng_state,
    sample,
    softmax,
)

VOCAB = 151_936


def test_temperature_zero_is_argmax() -> None:
    logits = np.array([0.1, 3.0, 0.2, 3.0, -1.0], dtype=np.float32)
    probs = softmax(logits, 0.0)
    assert probs.dtype == np.float64
    assert probs.sum() == 1.0
    assert probs[1] == 1.0
    assert np.count_nonzero(probs) == 1
    # ties resolve to the lowest token id
    assert softmax(np.zeros(6), 0.0).argmax() == 0
    # build_probs takes the same greedy short-circuit, bypassing every mask
    cfg = SamplerConfig(temperature=0.0, top_k=1, top_p=0.1, min_p=0.9)
    assert np.array_equal(build_probs(logits, cfg), probs)


def test_uniform_entropy() -> None:
    assert entropy_bits(np.full(8, 1.0 / 8.0)) == pytest.approx(3.0, abs=1e-12)


def test_top_k_masks_tail() -> None:
    probs = np.array([0.4, 0.25, 0.2, 0.1, 0.05])
    out = apply_top_k(probs, 3)
    assert np.count_nonzero(out) == 3
    assert out.sum() == pytest.approx(1.0)
    assert np.all(out[3:] == 0.0)
    np.testing.assert_allclose(out[:3], probs[:3] / probs[:3].sum())
    # k <= 0 and k >= n are no-ops that still return a fresh array
    for k in (0, -3, probs.size, probs.size + 4):
        copy = apply_top_k(probs, k)
        assert copy is not probs
        assert np.array_equal(copy, probs)


def test_top_p_keeps_minimal_set() -> None:
    probs = np.array([0.5, 0.3, 0.15, 0.05])
    out = apply_top_p(probs, 0.8)
    assert np.count_nonzero(out) == 2
    np.testing.assert_allclose(out, [0.625, 0.375, 0.0, 0.0])
    # p <= 0 still keeps one token, p >= 1 keeps everything
    assert np.count_nonzero(apply_top_p(probs, 0.0)) == 1
    assert np.count_nonzero(apply_top_p(probs, 1.0)) == 4


def test_top_p_ties_break_by_lowest_id() -> None:
    # 54 tokens: four tiny ids, then a block of fifty exactly equal values.
    # p=0.1 is reached after six of the equal values (5*0.0192 < 0.1 <=
    # 6*0.0192), so the cut lands *inside* the tie block. Stable descending
    # order must keep the six lowest ids of that block; an unstable sort keeps
    # an arbitrary six and the contract silently breaks.
    probs = np.empty(54)
    probs[:4] = 0.01
    probs[4:] = 0.96 / 50
    probs /= probs.sum()
    out = apply_top_p(probs, 0.1)
    assert set(np.flatnonzero(out)) == {4, 5, 6, 7, 8, 9}
    assert np.count_nonzero(out) == 6


def test_min_p_drops_tiny() -> None:
    probs = np.array([0.6, 0.3, 0.05, 0.05])
    out = apply_min_p(probs, 0.1)
    assert np.count_nonzero(out) == 2
    np.testing.assert_allclose(out, [2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0])
    assert np.array_equal(apply_min_p(probs, 0.0), probs)
    assert np.array_equal(apply_min_p(probs, -1.0), probs)


def test_same_seed_same_draw() -> None:
    probs = np.array([0.5, 0.3, 0.2])

    def walk() -> list[int]:
        rng = make_rng(7)
        return [sample(probs, rng) for _ in range(100)]

    assert walk() == walk()


def test_candidates_sorted_descending() -> None:
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    probs = softmax(logits, 1.0)
    got = candidates(logits, probs, k=3)
    assert [c.token_id for c in got] == [0, 1, 2]
    assert [c.rank for c in got] == [0, 1, 2]
    measured = [c.prob for c in got]
    assert measured == sorted(measured, reverse=True)
    for c in got:
        assert c.text == ""
        assert c.logit == pytest.approx(float(logits[c.token_id]))
        assert c.logprob == pytest.approx(np.log(c.prob))


def test_candidates_ties_break_by_lowest_id() -> None:
    # candidates() must select the same tokens apply_top_k() would: exact ties
    # are cut by lowest token id, never by argpartition's arbitrary order.
    all_equal = np.full(6, 1.0 / 6.0)
    assert [c.token_id for c in candidates(np.zeros(6), all_equal, k=3)] == [0, 1, 2]

    # the cut lands inside a tie block: ids 2 and 3 both hold 0.125
    prob_row = np.array([0.5, 0.25, 0.125, 0.125])
    got = [c.token_id for c in candidates(np.zeros(4), prob_row, k=3)]
    assert got == [0, 1, 2]
    assert set(got) == set(np.flatnonzero(apply_top_k(prob_row, 3)))


def test_no_mutation_of_input() -> None:
    probs = np.array([0.5, 0.3, 0.15, 0.05])
    pristine = probs.copy()
    for fn, arg in ((apply_top_k, 2), (apply_top_p, 0.7), (apply_min_p, 0.2)):
        out = fn(probs, arg)
        assert out is not probs
        assert np.array_equal(probs, pristine)
    logits = np.array([1.0, 2.0, 3.0])
    pristine_logits = logits.copy()
    out = softmax(logits, 0.8)
    assert np.array_equal(logits, pristine_logits)
    assert out is not logits and out.dtype == np.float64


def test_stable_softmax_large_logits() -> None:
    logits = np.array([1e4, 1e4 - 1.0, -1e4, 5e3], dtype=np.float64)
    probs = softmax(logits, 1.0)
    assert np.all(np.isfinite(probs))
    assert probs.sum() == pytest.approx(1.0, abs=1e-12)
    # a row of all -inf must not produce NaN; it is the documented degenerate case
    degenerate = softmax(np.full(5, -np.inf), 1.0)
    assert np.array_equal(degenerate, [1.0, 0.0, 0.0, 0.0, 0.0])


def test_rng_state_roundtrip() -> None:
    rng = make_rng(11)
    first = [rng.random() for _ in range(5)]
    state = rng_state(rng)
    assert state["bit_generator"] == "PCG64"
    second = [rng.random() for _ in range(5)]
    restored = rng_from_state(state)
    replay = [restored.random() for _ in range(5)]
    assert first != second
    assert replay == second


def test_build_probs_pipeline_order() -> None:
    # [0.5, 0.3, 0.15, 0.05], top_p=0.6 keeps {0, 1}; min_p=0.35 afterwards
    # compares against the post-top_p max (0.625) and keeps both -> 2 tokens.
    # min_p first would drop the tail, renormalise, and top_p would then keep
    # only token 0 -> 1 token. The documented order must win.
    source = np.array([0.5, 0.3, 0.15, 0.05])
    logits = np.log(source)
    cfg = SamplerConfig(temperature=1.0, top_k=0, top_p=0.6, min_p=0.35)

    documented = build_probs(logits, cfg)
    reversed_order = apply_top_p(apply_min_p(softmax(logits, 1.0), 0.35), 0.6)

    assert np.count_nonzero(documented) == 2
    assert np.count_nonzero(reversed_order) == 1
    np.testing.assert_allclose(documented, [0.625, 0.375, 0.0, 0.0], atol=1e-12)


def _reference_renorm(probs: np.ndarray) -> np.ndarray:
    out = np.array(probs, dtype=np.float64, copy=True)
    total = out.sum()
    if total > 0.0:
        out /= total
    return out


def _reference_top_k(probs: np.ndarray, k: int) -> np.ndarray:
    out = np.array(probs, dtype=np.float64, copy=True)
    n = out.size
    if k <= 0 or k >= n:
        return out
    kth = np.partition(out, n - k)[n - k]
    keep = out > kth
    missing = k - int(np.count_nonzero(keep))
    if missing > 0:
        keep[np.flatnonzero(out == kth)[:missing]] = True
    return _reference_renorm(np.where(keep, out, 0.0))


def _reference_top_p(probs: np.ndarray, p: float) -> np.ndarray:
    out = np.array(probs, dtype=np.float64, copy=True)
    n = out.size
    if n == 0:
        return out
    order = np.argsort(-out, kind="stable")
    cumulative = np.cumsum(out[order])
    n_keep = int(np.searchsorted(cumulative, p, side="left")) + 1
    keep = np.zeros(n, dtype=bool)
    keep[order[: min(max(n_keep, 1), n)]] = True
    return _reference_renorm(np.where(keep, out, 0.0))


def _reference_min_p(probs: np.ndarray, min_p: float) -> np.ndarray:
    out = np.array(probs, dtype=np.float64, copy=True)
    if min_p <= 0.0 or out.size == 0:
        return out
    return _reference_renorm(np.where(out < min_p * out.max(), 0.0, out))


def _reference_build(logits: np.ndarray, cfg: SamplerConfig) -> np.ndarray:
    probs = softmax(logits, cfg.temperature)
    if cfg.temperature <= 0.0:
        return probs
    probs = _reference_top_k(probs, cfg.top_k)
    probs = _reference_top_p(probs, cfg.top_p)
    probs = _reference_min_p(probs, cfg.min_p)
    return _reference_renorm(probs)


def test_compact_masks_match_reference() -> None:
    # The compact-support masks sort only the non-zeros; this proves they are
    # bit-identical to a full-array reference over tie-heavy random rows.
    rows = 600
    rng = np.random.default_rng(20261214)
    for row in range(rows):
        n = int(rng.integers(1, 301))
        temperature = float(rng.uniform(0.1, 2.0))
        if row % 3 == 0:
            logits = rng.integers(-2, 3, n).astype(np.float64)  # heavy ties
        elif row % 3 == 1:
            logits = rng.standard_normal(n)
            logits[int(rng.integers(0, n)) :] = 0.75  # tie block
            rng.shuffle(logits)
        else:
            logits = rng.standard_normal(n)
        probs = softmax(logits, temperature)
        cfg = SamplerConfig(
            temperature=temperature,
            top_k=int(rng.integers(0, n + 5)),
            top_p=float(rng.uniform(0.0, 1.0)),
            min_p=float(rng.uniform(0.0, 1.5)),
        )
        got_p = apply_top_p(probs, cfg.top_p)
        got_m = apply_min_p(probs, cfg.min_p)
        got_build = build_probs(logits, cfg)
        assert np.array_equal(got_p, _reference_top_p(probs, cfg.top_p)), (row, "top_p")
        assert np.array_equal(got_m, _reference_min_p(probs, cfg.min_p)), (row, "min_p")
        assert np.array_equal(got_build, _reference_build(logits, cfg)), (row, "build")
    print(f"\n{rows} rows compared bit-for-bit against the full-array reference")


def test_sample_covers_distribution() -> None:
    probs = np.array([0.5, 0.3, 0.2])
    rng = make_rng(1234)
    n = 100_000
    counts = np.zeros(probs.size, dtype=np.int64)
    for _ in range(n):
        counts[sample(probs, rng)] += 1
    # Standard error at n=1e5 is ~0.0016, so 1% is more than six sigma.
    np.testing.assert_allclose(counts / n, probs, atol=0.01)


def test_sample_rejects_empty_distribution() -> None:
    with pytest.raises(ValueError):
        sample(np.zeros(4), make_rng(0))


def test_entropy_matches_manual() -> None:
    assert entropy_bits(np.array([0.5, 0.5])) == pytest.approx(1.0)
    # zeros are skipped, not fed to log2
    one_hot_entropy = entropy_bits(np.array([1.0, 0.0]))
    assert one_hot_entropy == pytest.approx(0.0, abs=1e-15)
    assert not np.signbit(one_hot_entropy)  # 0.0, not -0.0


def test_softmax_sums_to_one_float32() -> None:
    rng = np.random.default_rng(0)
    logits = rng.standard_normal(VOCAB).astype(np.float32)
    probs = softmax(logits, 0.8)
    assert probs.dtype == np.float64
    assert probs.sum() == pytest.approx(1.0, abs=1e-12)


def test_candidates_perf() -> None:
    rng = np.random.default_rng(0)
    logits = rng.standard_normal(VOCAB).astype(np.float32)
    probs = softmax(logits, 1.0)
    candidates(logits, probs, k=10)  # warm up the partition machinery

    start = time.perf_counter()
    got = candidates(logits, probs, k=10)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    print(f"\ncandidates() over {VOCAB} float32 logits: {elapsed_ms:.3f} ms")
    assert len(got) == 10
    assert elapsed_ms < 5.0
