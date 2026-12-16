"""Trace diffing: align two root-to-tip paths and name the first divergence.

A trace is a **tree**, so a diff compares two branches — the path from the root to a
chosen node — not two node lists. ``diff_paths`` is pure: it reads the pinned
``rewindllm.trace/1`` payload (exactly what ``engine.export`` writes) and imports
neither the actor nor the llama.cpp bindings, so a diff runs anywhere that can read a
trace. ``diff_files`` is the only function that touches disk.

Two facts the wire forces on this module:

* ``step_index`` is per branch, and a fork child's ``forced_token_id`` is the token in
  its **parent's** cell, not a node of its own (see ``engine.tree``). The step view
  here substitutes that id at the parent's step — the branch's real token sequence —
  instead of inventing a step for it. The forced token's text/prob/logit come from the
  parent's ``candidates`` when it is among them (otherwise the text of any node in the
  trace with the same id, and ``None`` for stats); ``entropy`` is the parent's, the
  distribution the forced token was drawn from.
* Telemetry (``prob``/``entropy``/candidates) is the model's temperature-1
  distribution; the sampler's *effective* masked probability is deliberately not
  recorded (``engine.tracer``). A ``prob`` delta is a fact about the model, not about
  ``cfg``.

Per aligned step, ``kind`` is a priority ladder: ``diverged`` (token ids differ) beats
``text`` (same id, different bytes) beats ``prob`` (prob **or** entropy differs) beats
``logit`` beats ``same``. ``a_ended``/``b_ended`` name the side that has no node at that
step. Floats are compared exactly: one ULP is a real difference when both sides claim
to describe the same decision, so no epsilon is used anywhere.

``sampler_changed`` is independent of token equality: it is true when any aligned step
disagrees on ``temperature``/``top_k``/``top_p``/``min_p``/``seed``, or when the two
paths observed different sets of configs at all (a trailing change on the longer path
has no aligned counterpart). ``rng_diverged_at`` is the first step where both nodes
record an ``rng_state`` and those states differ. That state is post-draw, and one draw
happens per step, so two branches born from the same recorded state keep identical
states even when their distributions — and therefore tokens — diverge; the field fires
only when the **streams** differ (a different seed/reseed, or a different starting
state).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from engine.export import read_sqlite

Kind = Literal["same", "text", "prob", "logit", "diverged", "a_ended", "b_ended"]

CFG_FIELDS = ("temperature", "top_k", "top_p", "min_p", "seed")
_JSON_SUFFIXES = (".json",)
_SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")


@dataclass(frozen=True)
class StepDelta:
    """One aligned step of the two branches (effective tokens; see module docstring)."""

    step_index: int
    pos_a: int | None
    pos_b: int | None
    token_a: int | None          # None: that branch has no token at this step
    token_b: int | None
    text_a: str
    text_b: str
    prob_a: float | None         # None: not recorded for a forced token outside candidates
    prob_b: float | None
    entropy_a: float | None
    entropy_b: float | None
    kind: Kind


@dataclass(frozen=True)
class TraceDiff:
    """A branch comparison; frozen and fully derived from the two payloads."""

    prefix_len: int                     # steps identical in token_id
    first_divergence: StepDelta | None  # first step whose kind is not "same"
    steps: tuple[StepDelta, ...]        # aligned by step_index, up to the longer path
    logit_deltas: tuple[float, ...]     # |a-b| per shared step carrying both logits
    sampler_changed: bool
    rng_diverged_at: int | None          # first recorded rng mismatch, if any
    meta: dict[str, str]                 # header facts (schema, counts, session, tips)


@dataclass(frozen=True)
class _Step:
    """One branch step after forced-token substitution."""

    node: dict
    step_index: int
    pos: int
    token_id: int
    text: str
    prob: float | None
    entropy: float | None
    logit: float | None


# -- payload validation --------------------------------------------------------
def _nodes(trace: dict, side: str) -> tuple[list[dict], dict[str, dict]]:
    nodes = trace.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError(f"{side} trace has no 'nodes' list")
    by_id: dict[str, dict] = {}
    for node in nodes:
        node_id = node.get("node_id")
        if not isinstance(node_id, str):
            raise ValueError(f"{side} trace has a node without a string node_id")
        if node_id in by_id:
            raise ValueError(f"{side} trace repeats node id {node_id!r}")
        by_id[node_id] = node
    return nodes, by_id


def _tips(nodes: list[dict]) -> list[str]:
    parents = {node["parent_id"] for node in nodes
               if node.get("parent_id") is not None}
    return [node["node_id"] for node in nodes if node["node_id"] not in parents]


def _resolve(trace: dict, node_id: str | None, side: str,
             nodes: list[dict], by_id: dict[str, dict]) -> str | None:
    """Given node, else the recorded active node, else the unique tip."""
    if node_id is not None:
        if node_id not in by_id:
            raise KeyError(f"{side} trace has no node {node_id!r}")
        return node_id
    if not nodes:
        return None
    active = trace.get("active_node_id")
    if active is not None:
        if active not in by_id:
            raise ValueError(
                f"{side} trace records active_node_id {active!r}, which is not a node")
        return active
    tips = _tips(nodes)
    if len(tips) == 1:
        return tips[0]
    if not tips:
        raise ValueError(f"{side} trace has no tip (every node has a child: a cycle?)")
    names = ", ".join(sorted(tips))
    raise ValueError(f"{side} trace has {len(tips)} tips ({names}): "
                     f"pass node_id= to choose a branch")


def _path(trace: dict, node_id: str | None, side: str) -> list[dict]:
    nodes, by_id = _nodes(trace, side)
    target = _resolve(trace, node_id, side, nodes, by_id)
    path: list[dict] = []
    seen: set[str] = set()
    current = target
    while current is not None:
        if current in seen:
            raise ValueError(f"{side} trace has a parent cycle through {current!r}")
        node = by_id.get(current)
        if node is None:
            raise ValueError(f"{side} path reaches missing parent {current!r}")
        seen.add(current)
        path.append(node)
        current = node.get("parent_id")
    return path[::-1]


# -- the effective branch view -------------------------------------------------
def _candidate(row: dict, token_id: int) -> dict | None:
    for candidate in row.get("candidates") or ():
        if candidate.get("token_id") == token_id:
            return candidate
    return None


def _text_by_token(nodes: list[dict]) -> dict[int, str]:
    """First recorded text per token id, for a forced id outside the candidates."""
    texts: dict[int, str] = {}
    for node in nodes:
        texts.setdefault(node["token_id"], node["token_text"])
    return texts


def _steps(trace: dict, path: list[dict]) -> list[_Step]:
    texts = _text_by_token(trace["nodes"])
    steps: list[_Step] = []
    for index, node in enumerate(path):
        if node["step_index"] != index:
            raise ValueError(
                f"path step indices are not contiguous: node {node['node_id']!r} says "
                f"{node['step_index']!r} at position {index}")
        child = path[index + 1] if index + 1 < len(path) else None
        forced = None if child is None else child.get("forced_token_id")
        if forced is None:
            steps.append(_Step(node, index, node["pos"], node["token_id"],
                               node["token_text"], node["prob"], node["entropy"],
                               node["logit"]))
            continue
        offered = _candidate(node, forced)
        if offered is not None:
            text = offered.get("text", "")
            prob, logit = offered.get("prob"), offered.get("logit")
        else:
            text, prob, logit = texts.get(forced, ""), None, None
        # entropy belongs to the distribution at this position, i.e. the parent's
        steps.append(_Step(node, index, node["pos"], forced, text, prob,
                           node["entropy"], logit))
    return steps


# -- comparison ----------------------------------------------------------------
def _differs(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return (a is None) != (b is None)
    return a != b


def _kind(a: _Step, b: _Step) -> Kind:
    if a.token_id != b.token_id:
        return "diverged"
    if a.text != b.text:
        return "text"
    if _differs(a.prob, b.prob) or _differs(a.entropy, b.entropy):
        return "prob"
    if _differs(a.logit, b.logit):
        return "logit"
    return "same"


def _sampler_key(node: dict) -> tuple | None:
    cfg = node.get("cfg")
    if not isinstance(cfg, dict):
        return None
    return tuple(cfg.get(field) for field in CFG_FIELDS)


def _rng_key(node: dict) -> tuple | None:
    rng = node.get("rng_state")
    if not isinstance(rng, dict):
        return None
    return (rng.get("bit_generator"), rng.get("state"), rng.get("inc"),
            rng.get("has_uint32"), rng.get("uinteger"))


def _meta(trace_a: dict, trace_b: dict, path_a: list[dict], path_b: list[dict]) -> dict[str, str]:
    def text(value: object) -> str:
        return "" if value is None else str(value)

    def tip(path: list[dict]) -> str:
        return "" if not path else str(path[-1]["node_id"])

    return {
        "schema_a": text(trace_a.get("schema")),
        "schema_b": text(trace_b.get("schema")),
        "session_a": text(trace_a.get("session_id")),
        "session_b": text(trace_b.get("session_id")),
        "nodes_a": str(len(trace_a["nodes"])),
        "nodes_b": str(len(trace_b["nodes"])),
        "steps_a": str(len(path_a)),
        "steps_b": str(len(path_b)),
        "prompt_tokens_a": str(len(trace_a.get("prompt_tokens") or ())),
        "prompt_tokens_b": str(len(trace_b.get("prompt_tokens") or ())),
        "active_a": text(trace_a.get("active_node_id")),
        "active_b": text(trace_b.get("active_node_id")),
        "tip_a": tip(path_a),
        "tip_b": tip(path_b),
    }


def diff_paths(trace_a: dict, trace_b: dict, *, node_a: str | None = None,
               node_b: str | None = None) -> TraceDiff:
    """Diff the branch ending at ``node_a`` against the one ending at ``node_b``.

    A missing ``node_*`` resolves to that trace's recorded active node, else to its
    unique tip; several tips without a recorded active node raise ``ValueError``
    naming them. The payload is read, never mutated.
    """
    path_a = _path(trace_a, node_a, "trace_a")
    path_b = _path(trace_b, node_b, "trace_b")
    steps_a = _steps(trace_a, path_a)
    steps_b = _steps(trace_b, path_b)

    steps: list[StepDelta] = []
    logit_deltas: list[float] = []
    sampler_changed = False
    rng_diverged_at: int | None = None
    for index in range(max(len(steps_a), len(steps_b))):
        a = steps_a[index] if index < len(steps_a) else None
        b = steps_b[index] if index < len(steps_b) else None
        if a is not None and b is not None:
            steps.append(StepDelta(index, a.pos, b.pos, a.token_id, b.token_id,
                                   a.text, b.text, a.prob, b.prob, a.entropy,
                                   b.entropy, _kind(a, b)))
            if a.logit is not None and b.logit is not None:
                logit_deltas.append(abs(a.logit - b.logit))
            if _sampler_key(a.node) != _sampler_key(b.node):
                sampler_changed = True
            rng_a, rng_b = _rng_key(a.node), _rng_key(b.node)
            if rng_diverged_at is None and rng_a is not None and rng_b is not None \
                    and rng_a != rng_b:
                rng_diverged_at = index
        elif a is not None:                        # only A continues: B ended
            steps.append(StepDelta(index, a.pos, None, a.token_id, None, a.text, "",
                                   a.prob, None, a.entropy, None, "b_ended"))
        else:                                      # only B continues: A ended
            steps.append(StepDelta(index, None, b.pos, None, b.token_id, "", b.text,
                                   None, b.prob, None, b.entropy, "a_ended"))

    if not sampler_changed and steps_a and steps_b:
        sampler_changed = ({_sampler_key(step.node) for step in steps_a}
                           != {_sampler_key(step.node) for step in steps_b})

    prefix_len = 0
    for step in steps:
        if step.token_a is None or step.token_b is None \
                or step.token_a != step.token_b:
            break
        prefix_len += 1
    first = next((step for step in steps if step.kind != "same"), None)
    return TraceDiff(prefix_len=prefix_len, first_divergence=first,
                     steps=tuple(steps), logit_deltas=tuple(logit_deltas),
                     sampler_changed=sampler_changed,
                     rng_diverged_at=rng_diverged_at,
                     meta=_meta(trace_a, trace_b, path_a, path_b))


def _payload(path: Path) -> dict:
    path = Path(path)
    if path.suffix in _JSON_SUFFIXES:
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix in _SQLITE_SUFFIXES:
        return read_sqlite(path)
    raise ValueError(f"unsupported trace suffix {path.suffix!r}: use .json or .sqlite")


def diff_files(path_a: Path, path_b: Path) -> TraceDiff:
    """Read two exported traces (``.json`` or ``.sqlite`` by suffix) and diff them."""
    return diff_paths(_payload(path_a), _payload(path_b))


# -- the one-line answer -------------------------------------------------------
def _short(text: str, limit: int = 28) -> str:
    shown = repr(text)
    return shown if len(shown) <= limit else shown[:limit - 1] + "\u2026"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6g}"


def _tok(token: int | None) -> str:
    return "n/a" if token is None else str(token)


def divergence_summary(diff: TraceDiff) -> str:
    """A deterministic at-most-six-line description, for a CLI header or the UI."""
    total = len(diff.steps)
    lines: list[str] = []
    first = diff.first_divergence
    if first is None:
        lines.append(f"trace diff: {total} steps, token paths identical "
                     f"(prefix {diff.prefix_len}/{total})")
    else:
        lines.append(f"trace diff: token prefix {diff.prefix_len}/{total} steps, "
                     f"first difference at step {first.step_index} ({first.kind})")
        lines.append(f"  A step {first.step_index}: token {_tok(first.token_a)} "
                     f"{_short(first.text_a)} | prob {_num(first.prob_a)} | "
                     f"entropy {_num(first.entropy_a)}")
        lines.append(f"  B step {first.step_index}: token {_tok(first.token_b)} "
                     f"{_short(first.text_b)} | prob {_num(first.prob_b)} | "
                     f"entropy {_num(first.entropy_b)}")
    if diff.logit_deltas:
        top = max(range(len(diff.logit_deltas)), key=diff.logit_deltas.__getitem__)
        mean = sum(diff.logit_deltas) / len(diff.logit_deltas)
        lines.append(f"  logit |delta|: max {_num(diff.logit_deltas[top])} at step "
                     f"{top}, mean {_num(mean)} over {len(diff.logit_deltas)} shared steps")
    else:
        lines.append("  logit |delta|: no shared step carries both logits")
    rng = ("no rng divergence recorded" if diff.rng_diverged_at is None
           else f"rng diverged at step {diff.rng_diverged_at}")
    sampler = "sampler changed" if diff.sampler_changed else "sampler unchanged"
    lines.append(f"  {sampler}, {rng}")
    return "\n".join(lines)
