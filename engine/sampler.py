"""Explicit, snapshot-able sampler for RewindLLM.

llama.cpp's sampler chain owns an RNG that cannot be serialised, so replay
determinism is impossible with it. This module replaces that chain: raw logits
in, one explicit float64 NumPy distribution out, one ``np.random.Generator``
per branch node whose ``bit_generator.state`` is written onto every TokenNode.

Rules that must not be "improved" without re-measuring: all arithmetic is
float64; ``build_probs`` runs softmax -> top_k -> top_p -> min_p -> renormalise
(``min_p`` compares against the post-mask max); ``temperature == 0`` is the
greedy one-hot path; ``sample`` is one ``rng.random()`` plus a cumulative
search, never ``rng.choice(p=...)``; nothing iterates the vocabulary in Python
(``candidates`` is ``argpartition`` + a k-element sort).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SamplerConfig:
    """One branch's sampling parameters; defaults are the session defaults."""

    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    seed: int = 0


@dataclass(frozen=True)
class Candidate:
    """One inspected token; ``rank`` 0 is the most probable. ``text`` is filled
    by the caller from the vocab; the trailing defaults keep the field order.
    """

    token_id: int
    text: str = ""
    logit: float = 0.0
    prob: float = 0.0
    logprob: float = 0.0
    rank: int = 0


def _f64(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _one_hot(n: int, index: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    out[index] = 1.0
    return out


def _renorm(probs: np.ndarray) -> np.ndarray:
    """Normalise in place and return; an all-zero degenerate row stays zero."""
    total = probs.sum()
    if total > 0.0:
        probs /= total
    return probs


def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax over a float64 copy of ``logits`` (peak-subtracted, stable).

    ``temperature <= 0`` is the greedy path: a one-hot at ``argmax``, ties to
    the lowest id. A non-finite peak (e.g. all ``-inf`` after masking) is a
    degenerate case callers should never hit: a one-hot at id 0, never NaN.
    """
    logits = _f64(logits)
    if logits.size == 0:
        return logits.copy()
    if temperature <= 0.0:
        return _one_hot(logits.size, int(np.argmax(logits)))
    peak = logits.max()
    if not np.isfinite(peak):
        return _one_hot(logits.size, int(np.argmax(logits)))
    weights = np.exp((logits - peak) / temperature)
    return _renorm(weights)


def apply_top_k(probs: np.ndarray, k: int) -> np.ndarray:
    """Zero everything outside the k largest probabilities, then renormalise.

    ``k <= 0`` or ``k >= n`` is a no-op returning a fresh array. Ties at the
    k-th value are cut by lowest token id so exactly ``k`` survive.
    """
    probs = _f64(probs).copy()
    n = probs.size
    if k <= 0 or k >= n:
        return probs
    kth = np.partition(probs, n - k)[n - k]
    keep = probs > kth
    missing = k - int(np.count_nonzero(keep))
    if missing > 0:
        ties = np.flatnonzero(probs == kth)
        keep[ties[:missing]] = True
    return _renorm(np.where(keep, probs, 0.0))


def apply_top_p(probs: np.ndarray, p: float) -> np.ndarray:
    """Keep the smallest descending prefix whose cumulative mass reaches ``p``.

    ``np.argsort(kind="stable")`` breaks probability ties by token id. At least
    one token always survives, even for ``p <= 0``.
    """
    probs = _f64(probs).copy()
    n = probs.size
    if n == 0:
        return probs
    order = np.argsort(-probs, kind="stable")
    cumulative = np.cumsum(probs[order])
    n_keep = int(np.searchsorted(cumulative, p, side="left")) + 1
    keep = np.zeros(n, dtype=bool)
    keep[order[: min(max(n_keep, 1), n)]] = True
    return _renorm(np.where(keep, probs, 0.0))


def apply_min_p(probs: np.ndarray, min_p: float) -> np.ndarray:
    """Drop ``p_i < min_p * max(probs)``, then renormalise.

    ``min_p <= 0`` is a no-op returning a fresh array. Run this after top_k and
    top_p: ``build_probs`` documents that the max is the post-mask max.
    """
    probs = _f64(probs).copy()
    if min_p <= 0.0 or probs.size == 0:
        return probs
    threshold = min_p * probs.max()
    return _renorm(np.where(probs < threshold, 0.0, probs))


def entropy_bits(probs: np.ndarray) -> float:
    """Shannon entropy in bits; zeros are masked out before ``log2``."""
    p = _f64(probs)
    positive = p > 0.0
    if not positive.any():
        return 0.0
    q = p[positive]
    return float(-np.sum(q * np.log2(q)))


def candidates(logit_row: np.ndarray, probs: np.ndarray, k: int = 10) -> list[Candidate]:
    """Top-``k`` candidates by probability, descending, cheap on a full vocab.

    ``argpartition`` selects the k largest in O(n), then only those k are
    sorted (probability desc, token id asc), so a 151,936-wide row never pays
    for a full argsort. ``logprob`` is ``log(prob)``.
    """
    logits = _f64(logit_row)
    p = _f64(probs)
    n = p.size
    k = max(0, min(int(k), n))
    if k == 0:
        return []
    top = np.argpartition(p, n - k)[n - k:]
    top = top[np.lexsort((top, -p[top]))]
    with np.errstate(divide="ignore"):
        logprobs = np.log(p[top])
    return [
        Candidate(
            token_id=int(token_id),
            logit=float(logits[token_id]),
            prob=float(prob),
            logprob=float(logprob),
            rank=rank,
        )
        for rank, (token_id, prob, logprob) in enumerate(zip(top, p[top], logprobs, strict=True))
    ]


def sample(probs: np.ndarray, rng: np.random.Generator) -> int:
    """Draw one token id with a single uniform and a cumulative search.

    Deliberately not ``rng.choice(p=...)``: only this arithmetic is guaranteed
    to reproduce across NumPy versions given the same PCG64 state. Raises
    ``ValueError`` if the distribution sums to zero.
    """
    p = _f64(probs)
    total = float(p.sum())
    if total <= 0.0:
        raise ValueError("cannot sample from an all-zero distribution")
    index = int(np.searchsorted(np.cumsum(p), rng.random() * total, side="left"))
    return min(index, p.size - 1)


def build_probs(logits: np.ndarray, cfg: SamplerConfig) -> np.ndarray:
    """Compose the pipeline: softmax -> top_k -> top_p -> min_p -> renormalise.

    ``cfg.temperature <= 0`` short-circuits the whole stochastic pipeline to the
    greedy one-hot, so the masks cannot change a deterministic branch.
    """
    probs = softmax(logits, cfg.temperature)
    if cfg.temperature <= 0.0:
        return probs
    probs = apply_top_k(probs, cfg.top_k)
    probs = apply_top_p(probs, cfg.top_p)
    probs = apply_min_p(probs, cfg.min_p)
    return _renorm(probs)


def make_rng(seed: int) -> np.random.Generator:
    """PCG64 is pinned: the algorithm, not just the seed, defines replay."""
    return np.random.Generator(np.random.PCG64(seed))


def rng_state(rng: np.random.Generator) -> dict:
    """Snapshot the bit generator state; restore it after the last drawn token."""
    return copy.deepcopy(rng.bit_generator.state)


def rng_from_state(state: dict) -> np.random.Generator:
    """Rebuild a generator exactly where the snapshot was taken."""
    rng = make_rng(0)
    rng.bit_generator.state = copy.deepcopy(state)
    return rng
