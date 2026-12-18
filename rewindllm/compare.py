"""Sampler A/B: one KV state, several sampler configurations, same depth.

A sweep changes *what the model was forced to say*; this changes *how the next token
is drawn* from the same KV state. Each run re-anchors at ``node_id`` by decoding the
node's own token again (a real fork, so the KV cache is the same cells), then samples
``depth`` tokens under its configuration with its own seed. The anchor token is shared
by every run and is not part of the continuation.

The numbers keep the same meaning as in a sweep: log probabilities and entropies are
the native temperature-1 values of the sampled tokens, so a greedy run and a hot run
can be compared on one scale.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from engine.sampler import SamplerConfig


@dataclass(frozen=True)
class SamplerOutcome:
    """One sampler configuration's continuation from the anchor node."""

    cfg: Mapping[str, Any]          # temperature, top_k, top_p, min_p, seed
    tokens: tuple[int, ...]
    text: str
    sum_logprob: float
    mean_logprob: float
    mean_entropy: float
    end_reason: str                 # "depth" | "eog" | "budget"


@dataclass(frozen=True)
class SamplerComparison:
    """Every sampler run from one anchor, in the order requested."""

    node_id: str
    anchor_token_id: int
    anchor_text: str
    depth: int
    runs: tuple[SamplerOutcome, ...]

    def __len__(self) -> int:
        return len(self.runs)

    def to_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "cfg": dict(r.cfg),
                "tokens": list(r.tokens),
                "text": r.text,
                "sum_logprob": r.sum_logprob,
                "mean_logprob": r.mean_logprob,
                "mean_entropy": r.mean_entropy,
                "end_reason": r.end_reason,
            }
            for r in self.runs
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "anchor_token_id": self.anchor_token_id,
            "anchor_text": self.anchor_text,
            "depth": self.depth,
            "runs": self.to_rows(),
        }


def compare_samplers(session: Any, node_id: str, configs: Iterable[Mapping[str, Any]],
                     *, depth: int = 4) -> SamplerComparison:
    """Sample ``depth`` tokens from ``node_id``'s KV under each config in ``configs``.

    ``configs`` items are mappings with any of ``temperature``, ``top_k``, ``top_p``,
    ``min_p``, ``seed`` (missing keys take ``SamplerConfig`` defaults). The session's
    own branch and lease are untouched; every run releases its lease.
    """
    if depth < 0:
        raise ValueError(f"depth must be >= 0, got {depth}")
    items = [dict(c) for c in configs]
    if not items:
        raise ValueError("compare_samplers needs at least one sampler config")
    node = session.node(node_id)
    runs: list[SamplerOutcome] = []
    for raw in items:
        try:
            cfg = SamplerConfig(**raw)
        except TypeError as exc:
            raise ValueError(f"unknown sampler field: {exc}") from None
        child = session.fork(node_id, node.token_id, cfg)
        nodes = session.run(depth) if depth else []
        tip = nodes[-1] if nodes else child
        tokens = tuple(n.token_id for n in nodes)
        n = len(nodes)
        sum_logprob = float(sum(x.logprob for x in nodes))
        if n == depth:
            end_reason = "depth"
        elif session.state == "done" and session.done_reason == "eog":
            end_reason = "eog"
        elif session.state == "done":
            end_reason = "budget"
        else:
            end_reason = "depth"
        runs.append(SamplerOutcome(
            cfg=raw,
            tokens=tokens,
            text="".join(x.token_text for x in nodes),
            sum_logprob=sum_logprob,
            mean_logprob=sum_logprob / n if n else 0.0,
            mean_entropy=float(sum(x.entropy for x in nodes) / n) if n else 0.0,
            end_reason=end_reason,
        ))
        session.release(tip.node_id)
    return SamplerComparison(node_id=node_id, anchor_token_id=node.token_id,
                             anchor_text=node.token_text, depth=depth, runs=tuple(runs))
