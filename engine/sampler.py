"""Explicit, snapshot-able sampler for RewindLLM.

llama.cpp's sampler chain owns an RNG that cannot be serialised, so replay is
impossible with it. This module replaces it: raw logits in, one explicit float64
distribution out, one ``np.random.Generator`` per branch node whose
``bit_generator.state`` is written onto every TokenNode.

Rules not to "improve": float64; softmax -> top_k -> top_p -> min_p ->
renormalise (``min_p`` against the post-mask max); greedy at ``temperature == 0``;
one ``rng.random()`` + cumulative search; no Python vocabulary loop.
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
    """One inspected token; ``rank`` 0 is most probable; ``text`` set by caller."""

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

    ``temperature <= 0`` is greedy: one-hot at ``argmax`` (ties to lowest id).
    A non-finite peak (all ``-inf`` or any NaN) is degenerate: one-hot at
    ``argmax`` (first NaN/inf id, or 0 for all ``-inf``), never a NaN row.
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


def _top_k_indices(values: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest values; exact ties at the cut go to the lowest id."""
    kth = np.partition(values, values.size - k)[values.size - k]
    keep = values > kth
    missing = k - int(np.count_nonzero(keep))
    if missing > 0:
        keep[np.flatnonzero(values == kth)[:missing]] = True
    return np.flatnonzero(keep)


def apply_top_k(probs: np.ndarray, k: int) -> np.ndarray:
    """Zero everything outside the k largest probabilities, then renormalise.

    ``k <= 0`` or ``k >= n`` is a no-op returning a fresh array. Ties at the
    k-th value are cut by lowest token id so exactly ``k`` survive.
    """
    probs = _f64(probs).copy()
    n = probs.size
    if k <= 0 or k >= n:
        return probs
    selected = _top_k_indices(probs, k)
    out = np.zeros(n, dtype=np.float64)
    out[selected] = probs[selected]
    return _renorm(out)


def apply_top_p(probs: np.ndarray, p: float) -> np.ndarray:
    """Keep the smallest descending prefix whose cumulative mass reaches ``p``.
    Expects normalised input; stable order breaks ties by token id, one token
    survives even for ``p <= 0``. Only the non-zero support is sorted (at most
    k entries after ``top_k``), with a dense fast path when nothing was masked.
    """
    out = _f64(probs).copy()
    support = np.flatnonzero(out)
    m = support.size
    if m == 0:
        return out
    dense = m == out.size
    values = out if dense else out[support]
    order = np.argsort(-values, kind="stable")
    cumulative = np.cumsum(values[order])
    n_keep = min(max(int(np.searchsorted(cumulative, p, side="left")) + 1, 1), m)
    out[(order if dense else support[order])[n_keep:]] = 0.0
    return _renorm(out)


def apply_min_p(probs: np.ndarray, min_p: float) -> np.ndarray:
    """Drop ``p_i < min_p * max(probs)``, then renormalise.

    Expects normalised input; must run after top_k/top_p (max is post-mask).
    ``min_p <= 0`` is a no-op returning a fresh array. The max and the
    comparison both need a full pass, so compact indexing only added overhead.
    """
    out = _f64(probs).copy()
    if min_p <= 0.0 or out.size == 0:
        return out
    out[out < min_p * out.max()] = 0.0
    return _renorm(out)


def entropy_bits(probs: np.ndarray) -> float:
    """Shannon entropy in bits over a normalised distribution; zeros skipped.
    A one-hot row returns ``+0.0`` (the ``+ 0.0`` folds the ``-0.0``).
    """
    p = _f64(probs)
    positive = p > 0.0
    q = p[positive]
    return float(-np.sum(q * np.log2(q)) + 0.0)


def candidates(logit_row: np.ndarray, probs: np.ndarray, k: int = 10) -> list[Candidate]:
    """Top-``k`` candidates by probability, descending, cheap on a full vocab.

    Selection matches ``apply_top_k`` (ties at the cut by lowest token id), so
    the inspector lists the tokens sampling considered.
    """
    logits = _f64(logit_row)
    p = _f64(probs)
    k = max(0, min(int(k), p.size))
    if k == 0:
        return []
    top = _top_k_indices(p, k) if k < p.size else np.arange(p.size)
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
    """Draw one id with a single uniform and a cumulative search.

    Not ``rng.choice(p=...)``: only this arithmetic reproduces across NumPy
    versions given the same PCG64 state. Raises ``ValueError`` on all zeros.
    """
    p = _f64(probs)
    total = float(p.sum())
    if total <= 0.0:
        raise ValueError("cannot sample from an all-zero distribution")
    index = int(np.searchsorted(np.cumsum(p), rng.random() * total, side="left"))
    return min(index, p.size - 1)


def build_probs(logits: np.ndarray, cfg: SamplerConfig) -> np.ndarray:
    """Pipeline: softmax -> top_k -> top_p -> min_p -> renormalise; a
    ``temperature <= 0`` config short-circuits to the greedy one-hot.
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
