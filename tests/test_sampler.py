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
    assert entropy_bits(np.array([1.0, 0.0])) == pytest.approx(0.0, abs=1e-15)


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
