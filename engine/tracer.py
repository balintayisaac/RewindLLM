"""Token-by-token tracer: one distribution per step, frozen telemetry, replay.

The tracer is the only thing that turns a KV decode into a sampling decision, and
it follows the same rule as the KV manager: never expose a capability the state
cannot model, never return success without having done the work.

* ``Tracer(kv, model, cfg)`` — there is no context parameter. ``KVManager`` owns
  every KV mutation, so the tracer can only decode through it.
* ``append(seq_id, token_id)`` — there is no position parameter. The position is
  ``kv.tail(seq_id) + 1``, so a caller cannot put a token in the wrong place.
* ``StepResult`` is frozen and holds no ``ndarray``; the raw row stays behind
  ``last_logits()``. Derived scalars only (logit, prob, logprob, entropy, ids),
  and ``rng_state`` is a frozen :class:`RngState` record whose ``asdict`` is the
  wire form (``from_state`` accepts it back).
* One ``build_probs`` call per step produces the draw, so a ``StepResult`` cannot
  describe a distribution other than the one that produced its token.

Telemetry and sampling are deliberately **different distributions**. The draw
uses ``build_probs(logits, cfg)``; ``candidates``, ``entropy`` and the selected
token's ``prob``/``logprob`` come from the model's own temperature-1 softmax
(no masks), which is why the heatmap and the fork candidates are invariant to
``cfg``. ``prob`` is the model's probability, not the sampler's effective one —
the latter is a function of the row and ``cfg`` and is not reported.

Measured per step on this box (median of 30; 0.5B q8_0, 4 threads, vocab
151,936, ``SamplerConfig(temperature=0.8, top_k=64, top_p=1.0, min_p=0.0)``):

* native softmax for telemetry (``softmax(logits, 1.0)``): **1.9 ms**
* ``build_probs`` (softmax -> top_k -> top_p -> min_p -> renorm): **4.1 ms**
* ``sample`` (cumsum + cumulative search over the full row): **0.5 ms**
* ``_decide`` (telemetry + draw, no forward pass): **9.7 ms**
* one-token ``kv.decode`` + ``_decide`` (a full step): **56.0 ms**

So all telemetry is ~17% of a step and ``build_probs``+``sample`` ~8%; the
forward pass is the rest. That is why the tracer keeps one row and computes one
native distribution instead of re-running anything.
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
    softmax,
)
from engine.sampler import rng_state as snapshot_rng_state


class BlobGone(RuntimeError):
    """A node's KV blob is no longer registered (evicted or dropped)."""


@dataclass(frozen=True)
class RngState:
    """Frozen PCG64 state; the sampler's dict is adapted at this boundary.

    ``asdict(RngState(...))`` is the wire form; ``from_state`` accepts that flat
    form or numpy's nested ``bit_generator.state`` dict.
    """

    bit_generator: str
    state: int
    inc: int
    has_uint32: int = 0
    uinteger: int = 0

    def to_state(self) -> dict:
        return {
            "bit_generator": self.bit_generator,
            "state": {"state": int(self.state), "inc": int(self.inc)},
            "has_uint32": int(self.has_uint32),
            "uinteger": int(self.uinteger),
        }

    @classmethod
    def from_state(cls, d: dict) -> "RngState":
        nested = d["state"]
        if isinstance(nested, dict):
            state, inc = int(nested["state"]), int(nested["inc"])
        else:
            state, inc = int(nested), int(d["inc"])
        return cls(bit_generator=str(d["bit_generator"]), state=state, inc=inc,
                   has_uint32=int(d.get("has_uint32", 0)),
                   uinteger=int(d.get("uinteger", 0)))


@dataclass(frozen=True)
class StepResult:
    """One sampling decision. Frozen; ``pos`` is where the *next* token goes.

    ``prob``/``logprob`` are the *model's* temperature-1 values, not the
    sampler's masked probabilities: the effective probability is a function of
    the row (``Tracer.last_logits()``) and ``cfg`` and is deliberately not
    reported, so nobody mistakes it for a fact about the model.
    """

    token_id: int
    token_text: str
    token_bytes: bytes
    pos: int
    logit: float
    prob: float
    logprob: float
    candidates: tuple[Candidate, ...]
    entropy: float
    rng_state: RngState
    cfg: SamplerConfig


class Tracer:
    """One branch's token loop: decode, one distribution, one draw, telemetry."""

    def __init__(self, kv: KVManager, model: Model, cfg: SamplerConfig) -> None:
        self._kv = kv
        self._model = model
        self._cfg = cfg
        self._rng = make_rng(cfg.seed)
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
        return self._decide(len(tokens))

    def append(self, seq_id: int, token_id: int) -> StepResult:
        """Decode ``token_id`` at the live tail + 1 and decide the next one."""
        tail = self._kv.tail(seq_id)
        if tail is None:
            raise ValueError(f"seq {seq_id} is empty: call prefill() before append()")
        pos = tail + 1
        self._kv.decode(seq_id, [int(token_id)], pos)
        return self._decide(pos + 1)

    def resume_at(self, seq_id: int, blob_id: str, forced_token_id: int,
                  rng_state: RngState) -> StepResult:
        """Node primitive: put a node's cells at ``seq_id``, force its token, replay.

        Same sequence rewinds in place; a different sequence is a fork and
        therefore needs a fresh lease (an occupied destination raises
        ``ValueError`` before any C call, so the other branch is untouched).

        ``forced_token_id`` is the token that was decoded at the snapshot's
        ``upto_pos + 1``; ``rng_state`` is the parent's post-draw state. Drawing
        from that state then reproduces the sibling branch exactly.
        """
        blob = self._kv.get(blob_id)
        if blob is None:
            raise BlobGone(
                f"blob {blob_id} is gone from the manager: cannot resume seq {seq_id}; "
                "recompute it or fork from an older node")
        if blob.seq_id == int(seq_id):
            self._kv.restore_by_id(seq_id, blob_id)
        else:
            self._kv.fork_from_blob(seq_id, blob)
        tail = self._kv.tail(seq_id)
        pos = tail + 1
        self._kv.decode(seq_id, [int(forced_token_id)], pos)
        self._rng = rng_from_state(rng_state.to_state())
        return self._decide(pos + 1)

    def _decide(self, next_pos: int) -> StepResult:
        """One draw from the sampler; telemetry from the model's own distribution.

        The draw uses ``build_probs(logits, cfg)`` (the masked sampler array).
        Telemetry uses ``softmax(logits, 1.0)`` — no top-k/top-p/min-p — so it
        describes the model and is invariant to ``cfg``. When ``cfg`` is a no-op
        the mask chain reduces to that same distribution, so the array is reused.
        """
        logits = self._kv.last_logits()
        self._row = logits
        probs = build_probs(logits, self._cfg)          # the draw mechanism
        token_id = sample(probs, self._rng)
        after = RngState.from_state(snapshot_rng_state(self._rng))
        native = probs if _sampling_is_identity(self._cfg) else softmax(logits, 1.0)
        prob = float(native[token_id])
        piece = self._model.vocab.token_to_piece(token_id)
        top = tuple(replace(c, text=self._model.vocab.token_to_piece(c.token_id).decode(
            "utf-8", "replace")) for c in candidates(logits, native, 10))
        return StepResult(
            token_id=token_id,
            token_text=piece.decode("utf-8", "replace"),
            token_bytes=piece,
            pos=next_pos,
            logit=float(logits[token_id]),
            prob=prob,
            logprob=float(math.log(prob)),
            candidates=top,
            entropy=entropy_bits(native),
            rng_state=after,
            cfg=self._cfg,
        )


def _sampling_is_identity(cfg: SamplerConfig) -> bool:
    """True when the mask chain is a no-op, so ``build_probs`` is softmax(1.0)."""
    return (cfg.temperature == 1.0 and cfg.top_k == 0 and cfg.top_p == 1.0
            and cfg.min_p == 0.0)
