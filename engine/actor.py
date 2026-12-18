"""Single-thread session core and the actor that owns it.

``llama_context`` is not thread-safe. Rather than promise single-thread use in
docstrings, this module enforces it: one worker thread owns the ``Model``,
``Context``, ``KVManager``, ``Tracer`` and ``SessionTree``; every public
``SessionCore`` method refuses to run on any other thread. Everything else talks
to that thread through frozen commands and receives frozen events.

Corollary, and the reason this file exists: no locking is added anywhere else.
Serialization is the actor's job.

Small additions this spec required (flagged in the Task 8 report): ``pause()``
and ``resume()`` (the core had no way to leave/enter the ``paused`` state the
actor's pause needs) and ``done_reason`` (the actor has to say *why* it stopped).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import time
import threading
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from engine.export import write_json, write_sqlite
from engine.kv_manager import KVManager, SeqPool
from engine.llama_bindings import Context, Model
from engine.sampler import SamplerConfig
from engine.tracer import BlobGone, Tracer
from engine.tree import SessionTree, TokenNode, fork_branch

State = Literal["new", "running", "paused", "done", "error"]


# -- frozen events ---------------------------------------------------------
@dataclass(frozen=True)
class NodeEvent:
    node: dict
    seq: int = 0

    def to_wire(self) -> dict:
        return {"type": "node", "node": self.node, "seq": self.seq}


@dataclass(frozen=True)
class StateEvent:
    state: str
    active_node_id: str | None
    seq: int = 0

    def to_wire(self) -> dict:
        return {"type": "state", "state": self.state,
                "active_node_id": self.active_node_id, "seq": self.seq}


@dataclass(frozen=True)
class TreeEvent:
    tree: dict
    seq: int = 0

    def to_wire(self) -> dict:
        return {"type": "tree", "tree": self.tree, "seq": self.seq}


@dataclass(frozen=True)
class TelemetryEvent:
    rss_bytes: int
    kv_live_bytes: int
    kv_disk_bytes: int
    snapshot_count: int
    seq: int = 0
    # KV accounting: what a token of this model costs, what the cache is allowed to
    # use, and how long the last step / last fork-or-resume actually took.
    kv_bytes_per_token: int = 0
    kv_total_bytes: int = 0
    kv_budget_bytes: int = 0
    last_restore_ms: float | None = None
    last_step_ms: float | None = None

    def to_wire(self) -> dict:
        return {"type": "telemetry", "rss_bytes": self.rss_bytes,
                "kv_live_bytes": self.kv_live_bytes,
                "kv_disk_bytes": self.kv_disk_bytes,
                "snapshot_count": self.snapshot_count,
                "kv_bytes_per_token": self.kv_bytes_per_token,
                "kv_total_bytes": self.kv_total_bytes,
                "kv_budget_bytes": self.kv_budget_bytes,
                "last_restore_ms": self.last_restore_ms,
                "last_step_ms": self.last_step_ms,
                "seq": self.seq}


@dataclass(frozen=True)
class ErrorEvent:
    message: str
    kind: str
    seq: int = 0

    def to_wire(self) -> dict:
        return {"type": "error", "message": self.message, "kind": self.kind,
                "seq": self.seq}


@dataclass(frozen=True)
class DoneEvent:
    reason: str
    seq: int = 0

    def to_wire(self) -> dict:
        return {"type": "done", "reason": self.reason, "seq": self.seq}


@dataclass(frozen=True)
class ExportEvent:
    path: str
    format: str
    rows: dict[str, int] | None = None
    seq: int = 0

    def to_wire(self) -> dict:
        return {"type": "export", "path": self.path, "format": self.format,
                "rows": self.rows, "seq": self.seq}


AnyEvent = (NodeEvent | StateEvent | TreeEvent | TelemetryEvent | ErrorEvent
            | DoneEvent | ExportEvent)


@dataclass(frozen=True)
class Command:
    op: Literal["begin", "step", "start", "pause", "fork", "rewind", "swap_active",
                "resume_to", "tree", "export", "stop"]
    node_id: str | None = None
    token_id: int | None = None
    cfg: SamplerConfig | None = None
    path: Path | None = None


@dataclass(frozen=True)
class SessionConfig:
    model_path: Path
    n_ctx: int
    n_seq_max: int
    n_batch: int = 64
    n_ubatch: int = 64
    n_threads: int = 4
    budget_bytes: int = 512 * 2**20
    spill_dir: Path = Path(".rewind")
    max_tokens: int | None = None      # frozen capability: fixed before bind_thread()


def _vm_rss() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


class SessionCore:
    """Owns one session's engine objects; only its bound thread may call it.

    State transitions (``done`` means *generation finished*, not *session closed*):

    **SessionCore methods** (``ok`` may note the state it lands in; ``raises`` is a
    ``RuntimeError``/``KeyError``; ``no-op`` leaves the state unchanged):

    | method      | new           | running      | paused     | done       | error  |
    |-------------|---------------|--------------|------------|------------|--------|
    | begin       | ok->running   | raises       | raises     | raises     | raises |
    | step        | raises        | ok (or done) | ok (or done)| raises     | raises |
    | pause       | no-op         | ok->paused   | no-op      | no-op      | no-op  |
    | resume      | raises        | raises       | ok->running| raises     | raises |
    | fork        | raises        | ok (or done) | ok         | ok         | raises |
    | rewind      | raises(Key)   | ok->paused   | ok->paused | ok->paused | raises |
    | swap_active | same as rewind|              |            |            |        |
    | resume_to   | raises(Key)   | ok           | ok         | ok->running| raises |
    | close       | ok            | ok           | ok         | ok         | ok     |

    ``resume_to`` restores into the node's **own** lease while this session still holds
    it (a live lease at the epoch that wrote the blob), so travelling back after a fork
    never needs a third sequence; only a released or stale-epoch lease is forked into a
    freshly acquired one. ``fork`` always acquires: a fork's destination is new.

    "or done": reaching ``max_tokens`` at that call finishes the session
    (``done_reason="max_tokens"``) instead of leaving a steppable-looking ``running``.

    ``max_tokens`` is a *capability*, not a knob: it comes from ``SessionConfig`` and is
    read-only, so it is fixed before ``bind_thread()`` and cannot be changed mid-stream.
    ``begin()`` spends one token; a budget that is already spent lands in ``done``.

    **Actor commands** (``error`` means one ``ErrorEvent`` and no state change;
    ``state`` is a ``StateEvent`` with the unchanged state):

    | command     | new   | running      | paused      | done            | error      |
    |-------------|-------|--------------|-------------|-----------------|------------|
    | begin       | ok    | error        | error       | error           | error      |
    | start       | error | runs         | resume,runs | state (+Done 1x)| error+state|
    | step        | error | one node     | one node    | error           | error      |
    | pause       | no-op | ok           | no-op       | no-op           | no-op      |
    | fork        | error | ok           | ok          | ok              | error      |
    | rewind/swap | error | ok           | ok          | ok              | error      |
    | resume_to   | error | ok           | ok          | ok              | error      |
    | tree/export | ok    | ok           | ok          | ok              | ok         |
    | stop        | ok    | ok           | ok          | ok              | ok         |
    """

    def __init__(self, cfg: SessionConfig, prompt_tokens: list[int],
                 sampler: SamplerConfig, model: Model | None = None) -> None:
        """``model`` may be caller-owned (shared across sessions); then it is not closed."""
        self._cfg = cfg
        self._prompt_tokens = [int(token) for token in prompt_tokens]
        self._owner: int | None = None
        self._closed = False
        self._state: State = "new"
        self._max_tokens = cfg.max_tokens
        self._done_reason: str | None = None
        self._seq: int | None = None
        self._last_restore_ms: float | None = None
        self._last_step_ms: float | None = None
        self._owns_model = model is None
        self._model = Model(Path(cfg.model_path)) if model is None else model
        self._ctx = Context(self._model, n_ctx=cfg.n_ctx, n_batch=cfg.n_batch,
                            n_ubatch=cfg.n_ubatch, n_seq_max=cfg.n_seq_max,
                            n_threads=cfg.n_threads)
        self._pool = SeqPool(cfg.n_seq_max, self._ctx)
        self._kv = KVManager(self._ctx, budget_bytes=cfg.budget_bytes,
                             spill_dir=Path(cfg.spill_dir), pool=self._pool)
        self._tracer = Tracer(self._kv, self._model, sampler)
        self._tree = SessionTree(f"session-{uuid.uuid4().hex[:8]}", self._prompt_tokens)

    # -- state / ownership --------------------------------------------------
    @property
    def state(self) -> State:
        return self._state

    @property
    def max_tokens(self) -> int | None:
        """The generation budget, fixed at construction (no setter: see SessionConfig)."""
        return self._max_tokens

    @property
    def done_reason(self) -> str | None:
        return self._done_reason

    @property
    def active_node_id(self) -> str | None:
        node = self._tree.active()
        return None if node is None else node.node_id

    def bind_thread(self) -> None:
        """Record the owning thread; the actor calls this once on its worker."""
        if self._closed:
            raise RuntimeError("SessionCore is closed")
        ident = threading.get_ident()
        if self._owner is not None and self._owner != ident:
            raise RuntimeError(f"SessionCore already bound to thread {self._owner}")
        self._owner = ident

    def _require_owner_thread(self) -> None:
        if self._closed:
            raise RuntimeError("SessionCore is closed")
        ident = threading.get_ident()
        if self._owner is None:
            raise RuntimeError("SessionCore.bind_thread() not called")
        if ident != self._owner:
            raise RuntimeError(
                f"SessionCore is owned by thread {self._owner}, called from {ident}")

    @staticmethod
    def _node_wire(node: TokenNode) -> dict:
        return SessionTree._node_wire(node)      # same dict the tree emits on the wire

    # -- generation ---------------------------------------------------------
    def begin(self) -> NodeEvent:
        self._require_owner_thread()
        if self._state != "new":
            raise RuntimeError(f"begin() requires state 'new', got {self._state!r}")
        seq = self._pool.acquire()
        try:
            result = self._tracer.prefill(seq, self._prompt_tokens)
            blob = self._kv.snapshot(seq)
        except BaseException:
            self._pool.release(seq)
            raise
        node = self._tree.add_node(None, result, blob.blob_id)
        self._tree.set_active(node.node_id)
        self._seq = seq
        self._state = "running"
        self._note_eog(node)
        if self._state == "running" and not self.can_step():
            self.finish("max_tokens")          # begin() already spent the whole budget
        return NodeEvent(self._node_wire(node))

    def can_step(self) -> bool:
        """Is one more token allowed on the **active branch**?

        Derived from ``active.step_index`` rather than a counter: a counter is global to
        the session, so after a rewind or a fork the budget would still look spent and a
        legal time-travel gesture would be refused (or, worse, overspent on a branch).
        """
        self._require_owner_thread()
        if self._state not in ("running", "paused"):
            return False
        active = self._tree.active()
        if active is None:
            return False
        if self._max_tokens is None:
            return True
        return active.step_index + 1 < self._max_tokens

    def step(self) -> NodeEvent:
        self._require_owner_thread()
        # Stepping is the one thing a paused session may do: "step one token" is the
        # gesture the UI's Step button performs, and it must not require a resume first
        # (which would let the stream run). The run stays paused afterwards.
        if self._state not in ("running", "paused"):
            raise RuntimeError(f"step() requires state 'running' or 'paused', got {self._state!r}")
        if not self.can_step():
            raise RuntimeError("step() called after max_tokens or end of generation")
        active = self._tree.active()
        if active is None or self._seq is None:
            raise RuntimeError("step() requires a live KV lease on the active node: "
                               "call resume_to() to restore one")
        t0 = time.perf_counter()
        result = self._tracer.append(self._seq, active.token_id)
        node = self._tree.add_node(active.node_id, result,
                                   self._kv.snapshot(self._seq).blob_id)
        self._last_step_ms = (time.perf_counter() - t0) * 1e3
        self._tree.set_active(node.node_id)
        self._note_eog(node)
        if self._state in ("running", "paused") and not self.can_step():
            self._state, self._done_reason = "done", "max_tokens"
        return NodeEvent(self._node_wire(node))

    def _note_eog(self, node: TokenNode) -> None:
        if self._model.vocab.is_eog(node.token_id):
            self._state, self._done_reason = "done", "eog"

    def pause(self) -> StateEvent:
        """Stop being steppable until ``resume()``/``start``; a scheduling pause."""
        self._require_owner_thread()
        if self._state == "running":
            self._state = "paused"
        return StateEvent(self._state, self.active_node_id)

    def resume(self) -> None:
        self._require_owner_thread()
        if self._state != "paused":
            raise RuntimeError(f"resume() requires state 'paused', got {self._state!r}")
        self._state = "running"

    def fail(self, reason: str) -> None:
        """Mark the session unusable after an unrecoverable engine failure."""
        self._require_owner_thread()
        self._state = "error"
        self._done_reason = reason

    def finish(self, reason: str = "max_tokens") -> None:
        """End generation normally (``done``) without closing the session."""
        self._require_owner_thread()
        self._state = "done"
        self._done_reason = reason

    # -- branches -----------------------------------------------------------
    def fork(self, node_id: str, token_id: int,
             cfg: SamplerConfig | None = None) -> NodeEvent:
        self._require_owner_thread()
        if self._state not in ("running", "paused", "done"):
            raise RuntimeError(f"fork() is not allowed in state {self._state!r}")
        self._tree.get(node_id)                     # unknown node is a KeyError
        t0 = time.perf_counter()
        fresh = self._pool.acquire()
        try:
            child = fork_branch(self._tree, self._kv, self._tracer, fresh, node_id,
                                token_id, cfg)
        except BaseException:
            self._pool.release(fresh)
            raise
        self._seq = fresh
        self._last_restore_ms = (time.perf_counter() - t0) * 1e3
        self._note_eog(child)
        if self._state == "running" and not self.can_step():
            self.finish("max_tokens")
        return NodeEvent(self._node_wire(child))

    def rewind(self, node_id: str) -> StateEvent:
        self._require_owner_thread()
        if self._state == "error":
            raise RuntimeError("rewind() is not allowed in state 'error'")
        self._tree.get(node_id)
        self._tree.set_active(node_id)
        self._state = "paused"
        return StateEvent(self._state, node_id)

    def swap_active(self, node_id: str) -> StateEvent:
        return self.rewind(node_id)

    def release(self, node_id: str) -> StateEvent:
        """Drop the KV lease that wrote ``node_id``'s snapshot; the node survives.

        Every node keeps a durable blob, so ``resume_to`` and ``fork`` from it still
        work (they restore the blob into a fresh lease). This exists for sweeps: a
        counterfactual walk touches many short branches and must not hold a lease per
        branch. Releasing a lease that is not the node's own, or was already released,
        is a no-op — enforced by comparing the live epoch with the blob's epoch.
        """
        self._require_owner_thread()
        if self._state == "error":
            raise RuntimeError("release() is not allowed in state 'error'")
        node = self._tree.get(node_id)
        if node.kv_blob_id is None:
            raise BlobGone(f"node {node_id} has no durable KV snapshot (kv_blob_id is None)")
        blob = self._kv.get(node.kv_blob_id)
        if blob is None:
            raise BlobGone(f"blob {node.kv_blob_id} is gone: cannot release node {node_id}")
        seq = blob.seq_id
        if seq in self._pool.live() and self._pool.epoch(seq) == blob.epoch:
            if self._seq == seq:
                self._seq = None
            self._pool.release(seq)
            if self._state == "running":
                self._state = "paused"
        return StateEvent(self._state, self.active_node_id)

    def resume_to(self, node_id: str) -> NodeEvent:
        """Time travel: put ``node_id``'s cells back and replay exactly one step.

        The destination lease is the **node's own**: when ``blob.seq_id`` is still a
        live lease of this session at the epoch that wrote the blob, the cells are
        restored in place and no lease is acquired — a rewind into cells this session
        itself produced. Only a blob from a released lease (or an advanced epoch) is
        forked into a freshly acquired lease. Without this, a fork with
        ``n_seq_max=2`` fills the pool and the branch the user forked *from* becomes
        unreachable; that was Gate 3's defect.

        ``tracer.resume_at`` performs the restore or the fork (``fork_from_blob`` keeps
        its freshness rule); this method only resolves which lease it targets, so a
        fresh lease is never forked twice and ``fork`` itself always acquires.
        """
        self._require_owner_thread()
        if self._state == "error":
            raise RuntimeError("resume_to() is not allowed in state 'error'")
        t0 = time.perf_counter()
        node = self._tree.get(node_id)
        if node.kv_blob_id is None:
            raise BlobGone(f"node {node_id} has no durable KV snapshot (kv_blob_id is None)")
        blob = self._kv.get(node.kv_blob_id)
        if blob is None:
            raise BlobGone(f"blob {node.kv_blob_id} is gone: cannot resume node {node_id}")
        own_lease = blob.seq_id in self._pool.live() \
            and self._pool.epoch(blob.seq_id) == blob.epoch
        if own_lease:
            seq = blob.seq_id                      # rewind inside the lease that wrote it
            result = self._tracer.resume_at(seq, node.kv_blob_id, node.token_id,
                                            node.rng_state)
        else:                                      # released lease / older epoch: fork
            seq = self._pool.acquire()
            try:
                self._kv.fork_from_blob(seq, blob)  # cross-epoch path, freshness intact
                # ``resume_at`` chooses restore-vs-fork by comparing *seq numbers*, and a
                # re-acquired lease reuses its number; hand it an epoch-correct blob of
                # the cells just forked in, so it restores instead of re-forking.
                staged = self._kv.snapshot(seq)
                try:
                    result = self._tracer.resume_at(seq, staged.blob_id, node.token_id,
                                                    node.rng_state)
                finally:
                    self._kv.drop(staged.blob_id)   # the staged copy is not a node
            except BaseException:
                self._pool.release(seq)             # only a lease this call took is ours
                raise
        self._seq = seq
        self._last_restore_ms = (time.perf_counter() - t0) * 1e3
        self._tree.set_active(node_id)
        child = self._tree.add_node(node_id, result,
                                    self._kv.snapshot(self._seq).blob_id)
        self._tree.set_active(child.node_id)
        self._state = "running"
        self._note_eog(child)
        if self._state == "running" and not self.can_step():
            self.finish("max_tokens")
        return NodeEvent(self._node_wire(child))

    # -- reporting ----------------------------------------------------------
    def snapshot_tree(self) -> TreeEvent:
        self._require_owner_thread()
        return TreeEvent(self._tree.to_wire())

    def telemetry(self) -> TelemetryEvent:
        self._require_owner_thread()
        stats = self._kv.stats()
        return TelemetryEvent(rss_bytes=_vm_rss(), kv_live_bytes=stats.live_bytes,
                              kv_disk_bytes=stats.disk_bytes,
                              snapshot_count=stats.count,
                              kv_bytes_per_token=self._kv.bytes_per_token,
                              kv_total_bytes=self._kv.telemetry().kv_bytes_total,
                              kv_budget_bytes=self._kv.budget_bytes,
                              last_restore_ms=self._last_restore_ms,
                              last_step_ms=self._last_step_ms)

    def _meta(self) -> dict[str, str]:
        """What a trace must carry to be verifiable: model identity and geometry."""
        return {"model_desc": self._model.desc,
                "fingerprint": self._kv.fingerprint,
                "n_ctx": str(self._cfg.n_ctx),
                "n_seq_max": str(self._cfg.n_seq_max)}

    def export(self, path: Path) -> ExportEvent:
        """Write the trace: the pinned JSON shape, or the queryable SQLite v1 schema."""
        self._require_owner_thread()
        path = Path(path)
        wire = self._tree.to_wire()
        if path.suffix == ".json":
            write_json(wire, path, meta=self._meta())
            rows = {"node": len(wire["nodes"]),
                    "candidate": sum(len(node["candidates"]) for node in wire["nodes"]),
                    "edge": len(wire["edges"])}
            return ExportEvent(path=str(path), format="json", rows=rows)
        if path.suffix in (".sqlite", ".sqlite3", ".db"):
            rows = write_sqlite(wire, path, meta=self._meta())
            return ExportEvent(path=str(path), format="sqlite", rows=rows)
        raise ValueError(f"unsupported export suffix {path.suffix!r}: use .json or .sqlite")

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        """Terminal, idempotent: release leases, drop blobs, free model/context."""
        if self._closed:
            return
        ident = threading.get_ident()
        if self._owner is not None and ident != self._owner:
            raise RuntimeError(
                f"SessionCore is owned by thread {self._owner}, called from {ident}")
        self._closed = True
        for seq in self._pool.live():
            try:
                self._pool.release(seq)
            except Exception:                     # noqa: BLE001 — closing must finish
                pass
        self._kv.close()                          # drops blobs and closes the context
        if self._owns_model:
            self._model.close()
        self._state = "done"


class EngineActor:
    """The only thing allowed to touch a core: one worker thread, frozen commands.

    Queue policy (bounded on both sides, no silent loss):

    * ``events`` is ``asyncio.Queue(maxsize=event_maxsize)``. The worker applies
      real backpressure: it waits for the consumer before emitting the next event.
    * ``_commands`` is ``queue.Queue(maxsize=command_maxsize)``. ``submit`` never
      blocks a caller; it raises ``RuntimeError("command queue is full")``.
    * ``stop()`` cancels the in-flight put, drains the event queue (counting
      ``events_discarded``), discards queued commands to make room for the
      sentinel, and joins. A consumer that died must never hang ``stop()``.
      ``stop()`` is called from any thread, so the drain is scheduled on the event
      loop and awaited (bounded): no ``asyncio.Queue`` method runs off its loop.
    * After ``_closed`` is set no new event is emitted. A put already scheduled on
      the loop may still land just after ``stop()`` returns, so drain once the
      loop yields if you need a strictly final queue.
    """

    def __init__(self, core: SessionCore, loop: asyncio.AbstractEventLoop,
                 event_maxsize: int = 1024, command_maxsize: int = 1024) -> None:
        if event_maxsize <= 0 or command_maxsize <= 0:
            raise ValueError("queue bounds must be positive")
        self._core = core
        self._loop = loop
        self.events: asyncio.Queue = asyncio.Queue(maxsize=event_maxsize)
        self._commands: queue.Queue = queue.Queue(maxsize=command_maxsize)
        self._pause = threading.Event()
        self._closed = False
        self._thread: threading.Thread | None = None
        self._sentinel = object()
        self._pending: set[concurrent.futures.Future] = set()
        self._emit_lock = threading.Lock()      # closes the check-then-create race
        self._next_seq = 0
        self._done_emitted = False
        self._drain_thread: int | None = None
        self.events_discarded = 0

    def start(self) -> None:
        """Spawn the worker (once). The actor only closes a core it bound itself:
        if this preflight raises (core already bound or closed) the caller still
        owns the core and must close it."""
        if self._closed:
            raise RuntimeError("EngineActor is stopped")
        if self._thread is not None:
            raise RuntimeError("EngineActor already started")
        if self._core._closed or self._core._owner is not None:
            raise RuntimeError("SessionCore is already bound or closed: give this actor a "
                               "fresh core")
        self._thread = threading.Thread(target=self._run, name="rewindllm-actor",
                                        daemon=False)
        self._thread.start()

    def submit(self, cmd: Command) -> None:
        if self._closed:
            raise RuntimeError("EngineActor is stopped")
        if cmd.op == "stop":
            self.stop()
            return
        if cmd.op == "pause":
            self._pause.set()                     # synchronous with submission
        elif cmd.op == "start":
            self._pause.clear()                   # start-after-pause is a resume
        try:
            self._commands.put_nowait(cmd)
        except queue.Full:
            raise RuntimeError("command queue is full") from None

    def stop(self, timeout: float = 10.0) -> None:
        if self._closed:
            return
        self._closed = True
        while True:                               # make room for the sentinel
            try:
                self._commands.put_nowait(self._sentinel)
                break
            except queue.Full:
                try:
                    self._commands.get_nowait()
                except queue.Empty:
                    break
        thread = self._thread
        if thread is None:
            self._drain_on_loop()
            return
        deadline = time.monotonic() + timeout
        while thread.is_alive() and time.monotonic() < deadline:
            with self._emit_lock:                 # cancel a worker blocked on a put
                pending = list(self._pending)
            for future in pending:
                future.cancel()
            self._drain_on_loop()
            thread.join(0.002)
        self._drain_on_loop()
        if thread.is_alive():
            raise RuntimeError(f"EngineActor thread did not stop within {timeout}s")

    def _drain_events(self) -> int:
        """Discard queued events; **loop thread only** (``asyncio.Queue`` wakes waiters).

        ``stop()`` is called from any thread, so it goes through ``_drain_on_loop``.
        Any other caller is a bug: fail loudly rather than wake the worker's put waiter
        and schedule loop callbacks from the wrong thread.
        """
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not self._loop:
            raise RuntimeError("asyncio.Queue must be drained on its own event loop")
        self._drain_thread = threading.get_ident()
        drained = 0
        while True:
            try:
                self.events.get_nowait()
            except asyncio.QueueEmpty:
                return drained
            self.events_discarded += 1
            drained += 1

    def _drain_on_loop(self, timeout: float = 1.0) -> int:
        """Run ``_drain_events`` on the event loop; return how many events it discarded.

        No ``asyncio.Queue`` method is called from here: on a full queue a wrong-thread
        ``get_nowait`` would wake the worker's ``put`` waiter and schedule callbacks off
        the loop. If we *are* the loop thread, drain inline; otherwise hand the routine
        to ``call_soon_threadsafe`` and wait (bounded) for it to finish. A closed loop
        can never be drained, so the count is best effort and returned as 0.
        """
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            return self._drain_events()
        done = threading.Event()
        drained = 0

        def drain() -> None:
            nonlocal drained
            try:
                drained = self._drain_events()
            finally:
                done.set()

        try:
            self._loop.call_soon_threadsafe(drain)
        except RuntimeError:                      # the loop is gone; nowhere to drain
            return 0
        done.wait(timeout)
        return drained

    # -- worker -------------------------------------------------------------
    def _run(self) -> None:
        try:
            self._core.bind_thread()
            while True:
                item = self._commands.get()
                if item is self._sentinel:
                    break
                try:
                    self._dispatch(item)
                except Exception as exc:          # noqa: BLE001 — worker survives
                    self._emit(ErrorEvent(str(exc), type(exc).__name__))
        finally:
            try:
                self._core.close()                # on the worker thread, never the caller's
            except Exception as exc:              # noqa: BLE001
                self._emit(ErrorEvent(str(exc), type(exc).__name__))

    def _emit(self, event: AnyEvent) -> None:
        """Assign the next seq, then block until the consumer has room for it."""
        with self._emit_lock:
            if self._closed:
                return
            event = replace(event, seq=self._next_seq)
            self._next_seq += 1
            future = asyncio.run_coroutine_threadsafe(self.events.put(event), self._loop)
            self._pending.add(future)
        try:
            future.result()
        except concurrent.futures.CancelledError:
            pass                                  # stop() cancelled the in-flight event
        except RuntimeError:
            pass                                  # the loop is gone; nowhere to deliver
        finally:
            with self._emit_lock:
                self._pending.discard(future)

    def _emit_done(self, reason: str) -> None:
        """A terminal DoneEvent is emitted at most once per session."""
        if self._done_emitted:
            return
        self._done_emitted = True
        self._emit(DoneEvent(reason))

    def _step_failed(self, exc: Exception) -> None:
        """``core.step()`` failed: fatal only if it came from the decode path."""
        message, kind = str(exc), type(exc).__name__
        self._emit(ErrorEvent(message, kind))
        core = self._core
        if core.state != "running":
            return                                # a state guard; the session is intact
        if core.can_step():
            core.fail(message)                    # decode/engine failure: unrecoverable
            self._emit(StateEvent(core.state, core.active_node_id))
            self._emit_done("error")
            return
        core.finish("max_tokens")                 # running but nothing left to step
        self._emit(StateEvent(core.state, core.active_node_id))
        self._emit_done(core.done_reason or "max_tokens")

    def _dispatch(self, cmd: Command) -> None:
        core = self._core
        if cmd.op == "begin":
            self._emit(core.begin())
            self._emit(StateEvent(core.state, core.active_node_id))
            if core.state == "done":              # max_tokens <= 1: begin was the whole run
                self._emit_done(core.done_reason or "done")
        elif cmd.op == "step":
            try:
                event = core.step()
            except Exception as exc:              # noqa: BLE001 — from core.step() only
                self._step_failed(exc)
                return
            self._emit(event)
            if core.state != "running":
                self._emit(StateEvent(core.state, core.active_node_id))
                if core.state == "done":
                    self._emit_done(core.done_reason or "done")
        elif cmd.op == "start":
            if core.state == "error":
                self._emit(ErrorEvent(core.done_reason or "session is in error state",
                                      "RuntimeError"))
                self._emit(StateEvent(core.state, core.active_node_id))
                return
            if core.state == "new":
                raise RuntimeError("start requires begin() first")
            if core.state == "paused":
                core.resume()
            if core.state == "done":
                self._emit(StateEvent(core.state, core.active_node_id))
                self._emit_done(core.done_reason or "done")
                return
            # A run must be visible *while* it happens. The client reads `state` to decide
            # whether a stream is in flight, so announcing `running` only when the loop
            # ends is how a session could look paused while it kept emitting tokens.
            self._emit(StateEvent(core.state, core.active_node_id))
            # The state is the authority, not the flag: a command that leaves the session
            # paused stops the run even if the pause flag was never set (or was cleared
            # by a later start). The flag is still what makes pause take effect before
            # the next token boundary-free step.
            while core.state == "running" and core.can_step() \
                    and not self._pause.is_set() and not self._closed:
                try:
                    event = core.step()
                except Exception as exc:          # noqa: BLE001 — from core.step() only
                    self._step_failed(exc)
                    return
                self._emit(event)
            if self._pause.is_set() and core.state == "running":
                core.pause()
            self._emit(StateEvent(core.state, core.active_node_id))
            if core.state == "done":
                self._emit_done(core.done_reason or "done")
        elif cmd.op == "pause":
            self._emit(core.pause())
        elif cmd.op == "fork":
            if cmd.node_id is None or cmd.token_id is None:
                raise ValueError("fork requires node_id and token_id")
            self._emit(core.fork(cmd.node_id, cmd.token_id, cmd.cfg))
            self._emit(core.snapshot_tree())
        elif cmd.op in ("rewind", "swap_active"):
            if cmd.node_id is None:
                raise ValueError(f"{cmd.op} requires node_id")
            self._emit(core.rewind(cmd.node_id) if cmd.op == "rewind"
                       else core.swap_active(cmd.node_id))
        elif cmd.op == "resume_to":
            if cmd.node_id is None:
                raise ValueError("resume_to requires node_id")
            self._emit(core.resume_to(cmd.node_id))
            # resume_to lands in `running` (or `done` when the budget is spent): always
            # report it, or a client keeps showing `paused` while the core is steppable
            # again — a session that silently inherits `running`.
            self._emit(StateEvent(core.state, core.active_node_id))
            if core.state == "done":
                self._emit_done(core.done_reason or "done")
        elif cmd.op == "tree":
            self._emit(core.snapshot_tree())
            self._emit(core.telemetry())
        elif cmd.op == "export":
            if cmd.path is None:
                raise ValueError("export requires path")
            self._emit(core.export(cmd.path))
        else:
            raise ValueError(f"unknown op {cmd.op!r}")
