"""Session tree: pure data, derived step ordinals, explicit fork.

Two rules from design §7.7 shape this module:

1. **``SessionTree`` is pure data.** It never stores a ``Context``, ``KVManager``
   or ``Tracer``; the fork is a free function so its dependencies are visible at
   the call site. The unit tests need no model.
2. **Nothing stored is mutable in a way a caller can change.** ``TokenNode`` is
   frozen, ``candidates`` is a tuple, ``rng_state`` is the frozen ``RngState``,
   and ``to_wire()`` emits primitives only (``token_bytes`` as base64, candidates
   as dicts — no ndarray, no ``KVBlob``).

``step_index`` is **derived** (``parent.step_index + 1``, or 0 for a root), never
supplied: the tracer no longer owns an ordinal because it cannot know it after a
resume. Ids are ``n0001``-style, monotonic and never reused.

Forking (``fork_branch``): the parent node's ``kv_blob_id`` is restored through
``tracer.resume_at`` on a *different, fresh* lease, so the manager routes through
``fork_from_blob`` and an occupied destination fails before any C call. The
child node records the draw that follows the forced token; the forced token is
the child's last decoded cell (the child blob's ``upto_pos`` equals
``parent.pos``), and ``child.pos == parent.pos + 1``. That cell is in the KV but
is **not** a node: ``child.forced_token_id`` is how a consumer sees it, and the
token sequence of a branch is the path's ids with that id substituted at the
parent's position. The forced token was never sampled, so no ``prob``/``entropy``
is attached to it — read the parent node's ``candidates`` for that.
"""
from __future__ import annotations

import base64
import time
from dataclasses import asdict, dataclass

from engine.kv_manager import KVManager
from engine.sampler import Candidate, SamplerConfig, make_rng
from engine.sampler import rng_state as snapshot_rng_state
from engine.tracer import BlobGone, RngState, StepResult, Tracer


@dataclass(frozen=True)
class TokenNode:
    """One decision in one branch. Frozen; every field is a primitive or a frozen record."""

    node_id: str
    parent_id: str | None
    step_index: int          # 0-based within its branch: always parent.step_index + 1
    pos: int                 # absolute KV position of this node's token
    token_id: int
    token_text: str
    token_bytes: bytes
    logit: float
    prob: float
    logprob: float
    candidates: tuple[Candidate, ...]
    entropy: float
    rng_state: RngState
    cfg: SamplerConfig
    kv_blob_id: str | None   # None == no durable KV (never snapshotted, or evicted)
    created_ms: float        # wall-clock epoch milliseconds
    # Set only on the first node after a forced token (a fork): it is the id that
    # was decoded at the parent's position. It was never sampled, so it has no
    # prob/entropy of its own — read the parent's ``candidates`` for that.
    forced_token_id: int | None = None


class SessionTree:
    """A branch DAG as plain data: nodes, parent edges, the active tail."""

    def __init__(self, session_id: str, prompt_tokens: list[int]) -> None:
        self._session_id = str(session_id)
        self._prompt_tokens = tuple(int(t) for t in prompt_tokens)
        self._nodes: dict[str, TokenNode] = {}
        self._children: dict[str, list[str]] = {}
        self._active: str | None = None
        self._next_id = 1

    def add_node(self, parent_id: str | None, result: StepResult,
                 blob_id: str | None,
                 forced_token_id: int | None = None) -> TokenNode:
        """Record ``result`` under its parent; ``step_index`` is derived, never passed.

        ``forced_token_id`` is set only by a fork: the token that was decoded at
        the parent's position and is therefore in the child's KV but is not a
        node of its own.
        """
        step_index = 0
        if parent_id is not None:
            step_index = self.get(parent_id).step_index + 1
        node = TokenNode(
            node_id=f"n{self._next_id:04d}",
            parent_id=parent_id,
            step_index=step_index,
            pos=result.pos,
            token_id=result.token_id,
            token_text=result.token_text,
            token_bytes=result.token_bytes,
            logit=result.logit,
            prob=result.prob,
            logprob=result.logprob,
            candidates=tuple(result.candidates),
            entropy=result.entropy,
            rng_state=result.rng_state,
            cfg=result.cfg,
            kv_blob_id=blob_id,
            created_ms=time.time() * 1000.0,
            forced_token_id=forced_token_id,
        )
        self._next_id += 1
        self._nodes[node.node_id] = node
        self._children.setdefault(node.node_id, [])
        if parent_id is not None:
            self._children[parent_id].append(node.node_id)
        return node

    def get(self, node_id: str) -> TokenNode:
        return self._nodes[node_id]

    def path_to(self, node_id: str) -> list[TokenNode]:
        """Root-first path to ``node_id``."""
        path: list[TokenNode] = []
        node = self.get(node_id)
        while True:
            path.append(node)
            if node.parent_id is None:
                break
            node = self.get(node.parent_id)
        return path[::-1]

    def children(self, node_id: str) -> list[str]:
        self.get(node_id)                     # unknown id is an error, not []
        return list(self._children[node_id])

    def active(self) -> TokenNode | None:
        return None if self._active is None else self._nodes[self._active]

    def set_active(self, node_id: str) -> None:
        self.get(node_id)
        self._active = node_id

    def to_wire(self) -> dict:
        """JSON-ready dict: primitives, base64 bytes, dict candidates — no engine objects."""
        nodes = [self._node_wire(node) for node in self._nodes.values()]
        edges = sorted([node.parent_id, node.node_id]
                       for node in self._nodes.values() if node.parent_id is not None)
        return {
            "session_id": self._session_id,
            "prompt_tokens": list(self._prompt_tokens),
            "nodes": nodes,
            "edges": edges,
            "active_node_id": self._active,
        }

    @staticmethod
    def _node_wire(node: TokenNode) -> dict:
        return {
            "node_id": node.node_id,
            "parent_id": node.parent_id,
            "step_index": node.step_index,
            "pos": node.pos,
            "token_id": node.token_id,
            "token_text": node.token_text,
            "token_bytes": base64.b64encode(node.token_bytes).decode("ascii"),
            "logit": node.logit,
            "prob": node.prob,
            "logprob": node.logprob,
            "candidates": [asdict(candidate) for candidate in node.candidates],
            "entropy": node.entropy,
            "rng_state": asdict(node.rng_state),
            "cfg": asdict(node.cfg),
            "kv_blob_id": node.kv_blob_id,
            "created_ms": node.created_ms,
            "forced_token_id": node.forced_token_id,
        }

    def __len__(self) -> int:
        return len(self._nodes)


def fork_branch(tree: SessionTree, kv: KVManager, tracer: Tracer, seq_id: int,
                node_id: str, forced_token_id: int,
                cfg: SamplerConfig | None = None) -> TokenNode:
    """Fork ``node_id`` into a fresh lease: restore its blob, force a token, record.

    ``cfg`` overrides the sampling config and starts the draw from ``cfg.seed``;
    otherwise the tracer keeps its config and the node's post-draw ``rng_state``
    is used. The parent node, its blob and its sequence are never modified: the
    tree is updated only after ``resume_at`` and the child snapshot succeed.

    The returned child records ``forced_token_id``; that token is the child's
    last KV cell (at ``parent.pos``) and has no telemetry of its own — the
    parent's ``candidates`` describe it.
    """
    node = tree.get(node_id)
    if node.kv_blob_id is None:
        raise BlobGone(
            f"node {node_id} has no durable KV snapshot (kv_blob_id is None): fork from "
            "a snapshotted node, or recompute this branch")
    if cfg is not None:
        tracer.set_config(cfg, reseed=True)
        start = RngState.from_state(snapshot_rng_state(make_rng(cfg.seed)))
    else:
        start = node.rng_state
    # Cross-sequence on purpose: resume_at routes this through fork_from_blob, so an
    # occupied destination raises before any C call and this branch stays intact.
    result = tracer.resume_at(seq_id, node.kv_blob_id, forced_token_id, start)
    blob = kv.snapshot(seq_id)
    child = tree.add_node(node_id, result, blob.blob_id, forced_token_id=forced_token_id)
    tree.set_active(child.node_id)
    return child
