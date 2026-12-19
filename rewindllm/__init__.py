"""The library surface: a synchronous ``Session``, traces, and ``assert_trace``.

This package is the adoption path. ``Session`` is the smallest thing a Python developer
can import to pause, inspect and fork a real generation; ``assert_trace`` is the CI hook
that turns a saved trace into a regression test ("replay it; fail if token 17 changed").

``Session`` wraps ``SessionCore`` directly on the **caller's** thread — no
``EngineActor``, no event loop, no asyncio. Every public method checks that it is being
called from the thread the session was built on, so "single-threaded" is checkable
rather than promised, and no public attribute yields the ``Model``, ``Context``,
``KVManager``, ``Tracer`` or ``SessionCore`` it owns.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from engine.actor import SessionConfig, SessionCore
from engine.export import SCHEMA, read_meta, read_sqlite, write_json, write_sqlite
from engine.llama_bindings import Model, load_libraries
from engine.sampler import SamplerConfig
from engine.tracer import RngState
from engine.tree import SessionTree, TokenNode
from rewindllm.compare import SamplerComparison, SamplerOutcome, compare_samplers
from rewindllm.sweep import BranchOutcome, SweepResult, sweep

__all__ = ["Session", "Trace", "TraceAssertion", "TraceMismatch", "UnsupportedTrace",
           "sweep", "SweepResult", "BranchOutcome",
           "compare_samplers", "SamplerComparison", "SamplerOutcome",
           "trace", "assert_trace", "load_trace", "default_model_path"]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / ".models" / "qwen2.5-0.5b-instruct-q8_0.gguf"
LIB_DIR = ROOT / "third_party" / "llama-b6500" / "lib"
_JSON_SUFFIXES = (".json",)
_SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")


class TraceMismatch(RuntimeError):
    """The trace was recorded against a different model; replaying it would lie."""


class UnsupportedTrace(RuntimeError):
    """The trace cannot be *replayed*, so asserting it would report a false regression.

    Two cases: a node on the checked path is a fork's forced token (decoded, not drawn —
    sampling cannot reproduce it), or the trace predates the metadata that names the
    context geometry its fingerprint was built from.
    """


@dataclass(frozen=True)
class TraceAssertion:
    """The result of replaying a trace. Divergence is *returned*, never raised."""

    ok: bool
    checked: int
    first_step: int | None
    expected: int | None
    actual: int | None
    mismatch: str


HOME_DIR = Path(os.environ.get("REWINDLLM_HOME", Path.home() / ".rewindllm"))
HOME_LIB = HOME_DIR / "llama-b6500" / "lib"
HOME_MODEL = HOME_DIR / "models" / "qwen2.5-0.5b-instruct-q8_0.gguf"


def default_model_path() -> Path:
    """``REWINDLLM_MODEL``, the repo-local gate model, or ``rewindllm setup``'s copy."""
    env = os.environ.get("REWINDLLM_MODEL")
    if env:
        return Path(env)
    if DEFAULT_MODEL.exists():
        return DEFAULT_MODEL
    if HOME_MODEL.exists():
        return HOME_MODEL
    return DEFAULT_MODEL


def _lib_dir() -> Path:
    """``REWINDLLM_LIB``, the repo-local runtime, or ``rewindllm setup``'s copy."""
    env = os.environ.get("REWINDLLM_LIB")
    if env:
        return Path(env)
    if (LIB_DIR / "libllama.so").exists():
        return LIB_DIR
    if (HOME_LIB / "libllama.so").exists():
        return HOME_LIB
    return LIB_DIR


def _ensure_libraries() -> None:
    load_libraries(_lib_dir())


def _resolve_model(model: str | Path | Model | None) -> tuple[Model, bool]:
    """``(model, we own it)``; a caller's Model is never closed by us."""
    if isinstance(model, Model):
        return model, False
    _ensure_libraries()
    return Model(Path(model) if model is not None else default_model_path()), True


def _sampler(cfg: SamplerConfig | dict | None) -> SamplerConfig:
    if cfg is None:
        return SamplerConfig()
    if isinstance(cfg, SamplerConfig):
        return cfg
    return SamplerConfig(**dict(cfg))


def load_trace(path: str | Path) -> dict:
    """Read a trace payload (``.json`` or ``.sqlite`` by suffix)."""
    path = Path(path)
    if path.suffix in _JSON_SUFFIXES:
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix in _SQLITE_SUFFIXES:
        return read_sqlite(path)
    raise ValueError(f"{path}: unsupported trace suffix {path.suffix!r}: "
                     f"use .json or .sqlite")


def _active_path(payload: dict) -> list[dict]:
    """Root-first node dicts of the trace's active branch."""
    nodes = payload.get("nodes") or []
    by_id = {node["node_id"]: node for node in nodes}
    active = payload.get("active_node_id")
    if active is None:
        tips = [node for node in nodes if not any(
            other.get("parent_id") == node["node_id"] for other in nodes)]
        if len(tips) != 1:
            raise ValueError(f"trace has {len(tips)} tips and no active node: "
                             f"{[node['node_id'] for node in tips]}")
        active = tips[0]["node_id"]
    chain: list[dict] = []
    while active is not None:
        if active not in by_id:
            raise ValueError(f"trace's active path names unknown node {active!r}")
        node = by_id[active]
        chain.append(node)
        active = node.get("parent_id")
    return list(reversed(chain))


class Session:
    """A synchronous, single-threaded session: prefill, pause, step, fork, rewind."""

    def __init__(self, model: str | Path | Model | None = None, *,
                 prompt: str | None = None, prompt_tokens: Iterable[int] | None = None,
                 max_tokens: int | None = 32, n_ctx: int = 2048, n_seq_max: int = 4,
                 n_batch: int = 64, n_ubatch: int = 64, n_threads: int = 4,
                 cfg: SamplerConfig | dict | None = None,
                 budget_bytes: int = 512 << 20, spill_dir: str | Path = ".rewind") -> None:
        if (prompt is None) == (prompt_tokens is None):
            raise ValueError("Session needs exactly one of prompt= (text) or "
                             "prompt_tokens= (ids); got "
                             f"prompt={prompt!r}, prompt_tokens={prompt_tokens!r}")
        self._owner = threading.get_ident()
        self._closed = False
        self._n_ctx, self._n_seq_max = int(n_ctx), int(n_seq_max)
        self._cfg = _sampler(cfg)
        self._model, self._owns_model = _resolve_model(model)
        try:
            tokens = (list(int(token) for token in prompt_tokens) if prompt_tokens
                      is not None else self._model.vocab.tokenize(prompt, False))
            if not tokens:
                raise ValueError(f"prompt {prompt!r} tokenized to 0 tokens "
                                 f"({self._model.vocab.n_tokens}-entry vocabulary); "
                                 "add text the tokenizer can encode")
            self._prompt_tokens = tuple(tokens)
            self._core = SessionCore(
                SessionConfig(model_path=Path(self._model.source[0]), n_ctx=n_ctx,
                              n_seq_max=n_seq_max, n_batch=n_batch, n_ubatch=n_ubatch,
                              n_threads=n_threads, budget_bytes=budget_bytes,
                              spill_dir=Path(spill_dir), max_tokens=max_tokens),
                tokens, self._cfg, model=self._model)
            self._core.bind_thread()
            self._core.begin()
            self._core.pause()                  # the caller drives every step
            self._session_id = self._core.snapshot_tree().tree["session_id"]
        except BaseException:
            if getattr(self, "_core", None) is not None:
                with contextlib.suppress(Exception):
                    self._core.close()
            if self._owns_model:
                with contextlib.suppress(Exception):
                    self._model.close()
            raise

    # -- guards -------------------------------------------------------------
    def _check(self, what: str) -> None:
        if self._closed:
            raise RuntimeError(f"Session is closed: {what}() is not allowed")
        ident = threading.get_ident()
        if ident != self._owner:
            raise RuntimeError(
                f"Session {self._session_id} is bound to thread {self._owner}; "
                f"{what}() was called from {ident}")

    def _node(self, event: Any) -> TokenNode:
        return self._core._tree.get(event.node["node_id"])

    # -- generation ---------------------------------------------------------
    def step(self) -> TokenNode:
        """One token on the active branch (legal while paused; stays paused)."""
        self._check("step")
        return self._node(self._core.step())

    def run(self, n: int | None = None) -> list[TokenNode]:
        """Step ``n`` times (or until the budget/EOG); ``[]`` if nothing can be stepped."""
        self._check("run")
        out: list[TokenNode] = []
        while self._core.can_step() and (n is None or len(out) < n):
            out.append(self._node(self._core.step()))
        return out

    def fork(self, node_id: str, token_id: int,
             cfg: SamplerConfig | dict | None = None) -> TokenNode:
        self._check("fork")
        chosen = _sampler(cfg) if cfg is not None else None
        return self._node(self._core.fork(node_id, token_id, chosen))

    def rewind(self, node_id: str) -> None:
        """Move the cursor only: the tree is untouched and the session pauses."""
        self._check("rewind")
        self._core.rewind(node_id)

    def select(self, node_id: str) -> TokenNode:
        """Move the cursor to an existing node (``swap_active``) and return it."""
        self._check("select")
        self._core.swap_active(node_id)
        return self._core._tree.get(node_id)

    def resume_to(self, node_id: str) -> TokenNode:
        """Time travel: restore ``node_id``'s cells and replay one step from it."""
        self._check("resume_to")
        return self._node(self._core.resume_to(node_id))

    def telemetry(self):
        """Frozen KV accounting for this session: bytes/token, budget, last timings."""
        self._check("telemetry")
        return self._core.telemetry()

    def release(self, node_id: str) -> None:
        """Drop the KV lease that holds ``node_id``'s branch; the node stays resumable.

        Used between candidates of a sweep so walking many short branches does not
        need one lease per branch. ``resume_to``/``fork`` restore the node's blob into a
        fresh lease.
        """
        self._check("release")
        self._core.release(node_id)

    # -- inspection ---------------------------------------------------------
    def node(self, node_id: str) -> TokenNode:
        self._check("node")
        return self._core._tree.get(node_id)

    def path(self) -> list[TokenNode]:
        """The active branch, root first."""
        self._check("path")
        active = self._core.active_node_id
        return [] if active is None else self._core._tree.path_to(active)

    def snapshot(self) -> dict:
        """The tree wire the server emits (``SessionTree.to_wire``)."""
        self._check("snapshot")
        return self._core.snapshot_tree().tree

    def export(self, path: str | Path) -> Path:
        """Write the trace (JSON or SQLite by suffix) and return the path.

        Unlike the server's export this records the context geometry in ``meta`` too,
        so ``assert_trace`` can rebuild the exact fingerprint instead of guessing
        ``n_ctx``/``n_seq_max``.
        """
        self._check("export")
        path = Path(path)
        wire = self._core.snapshot_tree().tree
        meta = {"model_desc": self._model.desc,
                "fingerprint": self._core._kv.fingerprint,
                "n_ctx": str(self._n_ctx), "n_seq_max": str(self._n_seq_max)}
        if path.suffix in _JSON_SUFFIXES:
            write_json(wire, path, meta=meta)
        elif path.suffix in _SQLITE_SUFFIXES:
            write_sqlite(wire, path, meta=meta)
        else:
            raise ValueError(f"{path}: unsupported trace suffix {path.suffix!r}: "
                             f"use .json or .sqlite")
        return path

    # -- properties ---------------------------------------------------------
    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def prompt_tokens(self) -> list[int]:
        return list(self._prompt_tokens)

    @property
    def state(self) -> str:
        return self._core.state

    @property
    def done_reason(self) -> str | None:
        return self._core.done_reason

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        """Terminal and idempotent; every other method raises afterwards."""
        if self._closed:
            return
        self._check("close")
        self._closed = True
        try:
            self._core.close()
        finally:
            if self._owns_model:
                self._model.close()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return (f"<rewindllm.Session {self._session_id} state={self._core.state!r} "
                f"nodes={len(self._core._tree)}>")


@dataclass(frozen=True)
class Trace:
    """A frozen generation: the active path plus the model identity that made it."""

    session_id: str
    prompt_tokens: tuple[int, ...]
    nodes: tuple[TokenNode, ...]
    model_desc: str
    fingerprint: str
    cfg: SamplerConfig
    n_ctx: int = 2048
    n_seq_max: int = 4

    def path(self) -> list[TokenNode]:
        return list(self.nodes)

    def to_wire(self) -> dict:
        """The same tree wire the server emits, for these nodes."""
        nodes = [SessionTree._node_wire(node) for node in self.nodes]
        return {
            "session_id": self.session_id,
            "prompt_tokens": list(self.prompt_tokens),
            "nodes": nodes,
            "edges": sorted([node.parent_id, node.node_id]
                            for node in self.nodes if node.parent_id is not None),
            "active_node_id": self.nodes[-1].node_id if self.nodes else None,
        }

    def save(self, path: str | Path) -> Path:
        """Write JSON or SQLite by suffix, carrying the geometry the fingerprint needs."""
        path = Path(path)
        wire = self.to_wire()
        meta = {"model_desc": self.model_desc, "fingerprint": self.fingerprint,
                "n_ctx": str(self.n_ctx), "n_seq_max": str(self.n_seq_max)}
        if path.suffix in _JSON_SUFFIXES:
            write_json(wire, path, meta=meta)
        elif path.suffix in _SQLITE_SUFFIXES:
            write_sqlite(wire, path, meta=meta)
        else:
            raise ValueError(f"{path}: unsupported trace suffix {path.suffix!r}: "
                             f"use .json or .sqlite")
        return path


def trace(prompt_or_tokens: str | Iterable[int], *, n: int | None = 32,
          **session_kwargs: Any) -> Trace:
    """Generate one trace: open a session, run ``n`` tokens, capture and close."""
    if isinstance(prompt_or_tokens, str):
        prompt, tokens = prompt_or_tokens, None
    else:
        prompt, tokens = None, list(prompt_or_tokens)
    with Session(prompt=prompt, prompt_tokens=tokens, **session_kwargs) as session:
        session.run(n)
        nodes = tuple(session.path())
        return Trace(session_id=session.session_id,
                     prompt_tokens=tuple(session.prompt_tokens),
                     nodes=nodes,
                     model_desc=session._model.desc,
                     fingerprint=session._core._kv.fingerprint,
                     cfg=session._cfg,
                     n_ctx=session._n_ctx, n_seq_max=session._n_seq_max)


def assert_trace(path: str | Path, *, model: str | Path | Model | None = None,
                 at: int | None = None) -> TraceAssertion:
    """Replay a saved trace and report the first step that changed.

    The model identity is checked **before** any decode: a trace recorded on another
    model (or another context geometry) raises ``TraceMismatch`` naming both sides,
    because a different model must never look like a changed token. A token or RNG
    divergence is returned in the ``TraceAssertion`` — this is a reporting tool.
    """
    path = Path(path)
    payload = load_trace(path)
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"{path}: unsupported trace schema {payload.get('schema')!r}; "
                         f"this build reads {SCHEMA!r}")
    meta = read_meta(path)
    path_nodes = _active_path(payload)
    if not path_nodes:
        raise ValueError(f"{path}: the trace has no nodes to replay")
    checked = len(path_nodes) if at is None else max(0, min(int(at), len(path_nodes)))
    # Everything below refuses *before* the model is resolved and before any decode:
    # an unverifiable trace must never be reported as a changed token.
    if "n_ctx" not in meta or "n_seq_max" not in meta:
        raise UnsupportedTrace(
            f"{path}: this trace predates the geometry metadata (meta.n_ctx/"
            f"n_seq_max), so the context fingerprint it was recorded under cannot be "
            f"rebuilt and replay would be reported as a model mismatch. Re-export it "
            f"with rewindllm (Session.export / Trace.save) or with "
            f"POST /sessions/{{id}}/export on a current build, then assert again.")
    for index in range(checked):
        node = path_nodes[index]
        if node.get("forced_token_id") is not None:
            raise UnsupportedTrace(
                f"{path}: step {index} (pos {node['pos']}) is the forced token "
                f"{node['forced_token_id']} of a fork. It was decoded, not drawn, so "
                f"replay cannot reproduce it by sampling — asserting this branch would "
                f"report a regression that does not exist. Compare it instead with "
                f"`rewindllm diff <parent-trace> {path}`.")
    missing = [key for key in ("model_desc", "fingerprint") if key not in meta]
    if missing:
        raise UnsupportedTrace(
            f"{path}: the trace is missing meta {missing}, so its model identity cannot "
            f"be verified; re-export it with rewindllm or POST /sessions/{{id}}/export")
    prompt_tokens = list(payload["prompt_tokens"])

    resolved, owns_model = _resolve_model(model)
    core: SessionCore | None = None
    try:
        if meta["model_desc"] != resolved.desc:
            raise TraceMismatch(
                f"trace was recorded on {meta['model_desc']!r} but this model is "
                f"{resolved.desc!r}")
        cfg = SamplerConfig(**path_nodes[0]["cfg"])
        n_ctx, n_seq_max = int(meta["n_ctx"]), int(meta["n_seq_max"])
        spill = Path(tempfile.mkdtemp(prefix="rewindllm-verify-"))
        core = SessionCore(
            SessionConfig(model_path=Path(resolved.source[0]), n_ctx=n_ctx,
                          n_seq_max=n_seq_max, max_tokens=None, spill_dir=spill),
            prompt_tokens, cfg, model=resolved)
        core.bind_thread()
        if core._kv.fingerprint != meta["fingerprint"]:
            raise TraceMismatch(
                f"trace fingerprint {meta['fingerprint']!r} != this context's "
                f"{core._kv.fingerprint!r} (model {resolved.desc!r}, n_ctx={n_ctx}, "
                f"n_seq_max={n_seq_max})")
        core.begin()
        replayed = [core._tree.get(core.active_node_id)]
        for _ in range(1, checked):
            core.step()
            replayed.append(core._tree.get(core.active_node_id))
        for index in range(checked):
            want, got = path_nodes[index], replayed[index]
            expected = int(want["token_id"])
            if expected != got.token_id:
                return TraceAssertion(
                    False, index + 1, index, expected, got.token_id,
                    f"step {index} (pos {want['pos']}): token {expected} != {got.token_id}")
            recorded = RngState.from_state(want["rng_state"])
            if recorded != got.rng_state:
                return TraceAssertion(
                    False, index + 1, index, expected, got.token_id,
                    f"step {index} (pos {want['pos']}): rng state diverged, token "
                    f"{expected} unchanged")
        return TraceAssertion(True, checked, None, None, None, "")
    finally:
        if core is not None:
            with contextlib.suppress(Exception):
                core.close()
        if owns_model:
            with contextlib.suppress(Exception):
                resolved.close()
        if "spill" in locals():
            shutil.rmtree(spill, ignore_errors=True)
