"""Counterfactual sweep: fork every top-k candidate at a node, continue, rank.

A sweep answers "what would have happened if the model had said X instead?" for the
k most likely alternatives at one decision. Each candidate is a real fork of the KV
cache (a fresh lease, the forced token decoded, then up to ``depth`` sampled tokens),
and the branch is released afterwards so a sweep of ten candidates needs two leases,
not eleven.

What the numbers mean, stated once:

* ``forced_token_id`` was **chosen**, not sampled. It contributes no log probability
  to the branch — read the parent node's candidates for its probability.
* ``sum_logprob`` / ``mean_logprob`` are the native (temperature-1) log probabilities
  of the tokens that were *sampled after* the forced token, under the session's
  sampler configuration. A mean is used for ranking so branches of different lengths
  (one hit EOG early) compare fairly.
* ``mean_entropy`` is the native entropy (bits) of the model at each sampled step;
  high entropy means the continuation was a coin flip even after the forced token.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BranchOutcome:
    """One candidate's continuation and how likely the model found it."""

    forced_token_id: int
    forced_text: str
    rank: int                       # the candidate's rank at the parent, 0 = most probable
    tokens: tuple[int, ...]         # continuation tokens sampled AFTER the forced token
    text: str                       # forced token text followed by the continuation
    sum_logprob: float
    mean_logprob: float
    mean_entropy: float
    end_reason: str                 # "depth" | "eog" | "budget"


@dataclass(frozen=True)
class SweepResult:
    """Every swept candidate, best mean log probability first."""

    node_id: str
    depth: int
    branches: tuple[BranchOutcome, ...]

    def __len__(self) -> int:
        return len(self.branches)

    def to_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "rank": b.rank,
                "forced_token_id": b.forced_token_id,
                "forced_text": b.forced_text,
                "tokens": list(b.tokens),
                "text": b.text,
                "sum_logprob": b.sum_logprob,
                "mean_logprob": b.mean_logprob,
                "mean_entropy": b.mean_entropy,
                "end_reason": b.end_reason,
            }
            for b in self.branches
        ]

    def to_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, "depth": self.depth, "branches": self.to_rows()}


def sweep(session: Any, node_id: str, *, k: int = 10, depth: int = 4,
          cfg: Any = None) -> SweepResult:
    """Fork ``node_id`` with each of its top ``k`` candidates and continue ``depth`` steps.

    ``session`` is a ``rewindllm.Session`` (anything with ``node``, ``fork``, ``run``,
    ``release``, ``state`` and ``done_reason``). The session's own branch and its lease
    are left untouched; ``cfg`` overrides the sampler for the continuation only and
    defaults to the session's.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if depth < 0:
        raise ValueError(f"depth must be >= 0, got {depth}")
    node = session.node(node_id)
    candidates = node.candidates[:k]
    if not candidates:
        raise ValueError(f"node {node_id} has no candidates to sweep")
    outcomes: list[BranchOutcome] = []
    for cand in candidates:
        child = session.fork(node_id, cand.token_id, cfg)
        nodes = session.run(depth) if depth else []
        tip = nodes[-1] if nodes else child
        tokens = tuple(n.token_id for n in nodes)
        n = len(nodes)
        sum_logprob = float(sum(node_.logprob for node_ in nodes))
        mean_logprob = sum_logprob / n if n else 0.0
        mean_entropy = float(sum(node_.entropy for node_ in nodes) / n) if n else 0.0
        if n == depth:
            end_reason = "depth"
        elif session.state == "done" and session.done_reason == "eog":
            end_reason = "eog"
        elif session.state == "done":
            end_reason = "budget"
        else:
            end_reason = "depth"
        outcomes.append(BranchOutcome(
            forced_token_id=cand.token_id,
            forced_text=cand.text,
            rank=cand.rank,
            tokens=tokens,
            text=cand.text + "".join(node_.token_text for node_ in nodes),
            sum_logprob=sum_logprob,
            mean_logprob=mean_logprob,
            mean_entropy=mean_entropy,
            end_reason=end_reason,
        ))
        session.release(tip.node_id)
    outcomes.sort(key=lambda b: (-b.mean_logprob, b.forced_token_id))
    return SweepResult(node_id=node_id, depth=depth, branches=tuple(outcomes))
