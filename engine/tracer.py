"""Token-by-token tracer: one distribution per step, frozen telemetry, replay.

The tracer is the only thing that turns a KV decode into a sampling decision, and
it follows the same rule as the KV manager: never expose a capability the state
cannot model, never return success without having done the work.

* ``Tracer(kv, model, cfg)`` — there is no context parameter. ``KVManager`` owns
  every KV mutation, so the tracer can only decode through it.
* ``append(seq_id, token_id)`` — there is no position parameter. The position is
  ``kv.tail(seq_id) + 1``, so a caller cannot put a token in the wrong place.
* ``StepResult`` is frozen and holds no ``ndarray``; the raw row stays behind
  ``last_logits()``. Derived scalars only (logit, prob, logprob, entropy, ids).
* One ``build_probs`` call per step feeds the draw *and* the candidates *and* the
  entropy, so a ``StepResult`` cannot describe a distribution other than the one
  that produced its token.

Measured per step on this box (0.5B, vocab 151,936, one sequence; medians of 30):

* ``build_probs`` (softmax -> top_k -> top_p -> min_p -> renorm): **6.0 ms**
* ``sample`` (cumsum + cumulative search over the full row): **0.6 ms**
* the single-token ``kv.decode`` that precedes them: **~40 ms**

So telemetry is ~15% of a step and the forward pass is the rest. These numbers
are the reason the tracer keeps one row rather than re-running anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from engine.kv_manager import KVManager
from engine.llama_bindings import Model
from engine.sampler import (
    Candidate,
    SamplerConfig,
    build_probs,
    candidates,
    entropy_bits,
    make_rng,
    rng_from_state,
    sample,
)
from engine.sampler import rng_state as snapshot_rng_state


class BlobGone(RuntimeError):
    """A node's KV blob is no longer registered (evicted or dropped)."""


@dataclass(frozen=True)
class StepResult:
    """One sampling decision. Frozen; ``pos`` is where the *next* token goes."""

    token_id: int
    token_text: str
    token_bytes: bytes
    step_index: int
    pos: int
    logit: float
    prob: float
    logprob: float
    candidates: tuple[Candidate, ...]
    entropy: float
    rng_state: dict
    cfg: SamplerConfig


class Tracer:
    """One branch's token loop: decode, one distribution, one draw, telemetry."""

    def __init__(self, kv: KVManager, model: Model, cfg: SamplerConfig) -> None:
        self._kv = kv
        self._model = model
        self._cfg = cfg
        self._rng = make_rng(cfg.seed)
        self._step = 0
        self._row: np.ndarray | None = None

    def set_config(self, cfg: SamplerConfig, reseed: bool = True) -> None:
        """Adopt ``cfg``; ``reseed`` restarts the stream, otherwise it continues."""
        self._cfg = cfg
        if reseed:
            self._rng = make_rng(cfg.seed)

    def last_logits(self) -> np.ndarray:
        """The raw row of the last decision (a copy); the only ndarray exposed."""
        if self._row is None:
            raise RuntimeError("no logits yet: run prefill/append/resume_at first")
        return self._row.copy()

    def prefill(self, seq_id: int, tokens: list[int]) -> StepResult:
        """Decode a prompt from position 0 and decide the first generated token."""
        self._kv.decode(seq_id, tokens, 0)
        self._step = 0
        return self._decide(seq_id, len(tokens))

    def append(self, seq_id: int, token_id: int) -> StepResult:
        """Decode ``token_id`` at the live tail + 1 and decide the next one."""
        tail = self._kv.tail(seq_id)
        if tail is None:
            raise ValueError(f"seq {seq_id} is empty: call prefill() before append()")
        pos = tail + 1
        self._kv.decode(seq_id, [int(token_id)], pos)
        self._step += 1
        return self._decide(seq_id, pos + 1)

    def resume_at(self, seq_id: int, blob_id: str, forced_token_id: int,
                  rng_state: dict) -> StepResult:
        """Fork primitive: restore a node's cells, force its token, replay its draw.

        ``forced_token_id`` is the token that was decoded at the snapshot's
        ``upto_pos + 1``; ``rng_state`` is the parent's post-draw state. Drawing
        from that state then reproduces the sibling branch exactly.
        """
        try:
            self._kv.restore_by_id(seq_id, blob_id)
        except KeyError as exc:
            raise BlobGone(
                f"blob {blob_id} is gone from the manager: cannot resume seq {seq_id}; "
                "recompute it or fork from an older node") from exc
        tail = self._kv.tail(seq_id)
        pos = tail + 1
        self._kv.decode(seq_id, [int(forced_token_id)], pos)
        self._rng = rng_from_state(rng_state)
        self._step = 0
        return self._decide(seq_id, pos + 1)

    def _decide(self, seq_id: int, next_pos: int) -> StepResult:
        """One build_probs, one draw, telemetry from the same arrays."""
        logits = self._kv.last_logits()
        self._row = logits
        probs = build_probs(logits, self._cfg)      # exactly one per step
        token_id = sample(probs, self._rng)
        after = snapshot_rng_state(self._rng)
        prob = float(probs[token_id])
        piece = self._model.vocab.token_to_piece(token_id)
        top = tuple(replace(c, text=self._model.vocab.token_to_piece(c.token_id).decode(
            "utf-8", "replace")) for c in candidates(logits, probs, 10))
        return StepResult(
            token_id=token_id,
            token_text=piece.decode("utf-8", "replace"),
            token_bytes=piece,
            step_index=self._step,
            pos=next_pos,
            logit=float(logits[token_id]),
            prob=prob,
            logprob=float(math.log(prob)),
            candidates=top,
            entropy=entropy_bits(probs),
            rng_state=after,
            cfg=self._cfg,
        )
