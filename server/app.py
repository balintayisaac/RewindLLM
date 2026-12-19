"""FastAPI surface over one shared model and one actor per session.

Policies this module exists to enforce:

1. **Nothing decodes on the event loop.** A session is built in
   ``asyncio.to_thread`` (it creates a ``Context``), the actor thread binds the
   core, and every engine call happens on that thread. The loop only ever awaits.
2. **A dropped websocket neither stalls generation nor loses the stream.** Each
   session has a pump task that drains the actor's bounded event queue into a
   ``deque(maxlen=buffer_maxlen)`` ring and into per-client queues. On the last
   disconnect the server submits ``pause``; the pump keeps draining, so the
   worker never blocks. Reconnecting with ``?since_seq=N`` replays buffered
   events with ``seq > N``; the default ``N = -1`` means "everything the ring
   holds". If the ring no longer covers the requested range (including that
   default once it has wrapped) the server sends
   ``{"type": "resync", "reason": "buffer_miss", "oldest_seq": ...}`` and the
   client re-fetches ``/tree``. A client whose own queue overflows is closed with
   code 1008 and logged, never left stranded in ``session.clients``.
3. **Shutdown is orderly.** The lifespan stops every actor (bounded join), then
   closes the one shared ``Model`` exactly once.

The app creates the model at startup; sessions never load their own.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from engine.actor import (
    Command,
    DoneEvent,
    EngineActor,
    ErrorEvent,
    ExportEvent,
    NodeEvent,
    SessionConfig,
    SessionCore,
    StateEvent,
    TelemetryEvent,
    TreeEvent,
)
from engine.diff import diff_paths

AnyEvent = NodeEvent | StateEvent | TreeEvent | TelemetryEvent | ExportEvent | ErrorEvent | DoneEvent
from engine.export import SCHEMA as TRACE_SCHEMA
from engine.kv_manager import (
    available_ram_bytes,
    ceiling_bytes,
    predict_kv_bytes_per_token,
)
from engine.llama_bindings import Model
from engine.sampler import SamplerConfig

logger = logging.getLogger("rewindllm.server")

# Repo-local by default so a checkout is self-contained: scripts/fetch_model.sh puts
# the 644 MiB public GGUF in .models/. REWINDLLM_MODEL wins for any other model.
DEFAULT_MODEL_PATH = Path(os.environ.get(
    "REWINDLLM_MODEL",
    Path(__file__).resolve().parent.parent / ".models" / "qwen2.5-0.5b-instruct-q8_0.gguf"))
# The KV cache is partitioned: one sequence gets n_ctx // n_seq_max. 2048/4 gives every
# branch 512 tokens, which is the smallest geometry that still leaves room for a fork
# while a second branch is paused.
DEFAULT_N_CTX = 2048
DEFAULT_N_SEQ_MAX = 4
DEFAULT_BUDGET_BYTES = 512 * 2**20
BUFFER_MAXLEN = 512
CLIENT_QUEUE_MAXLEN = 1024
REQUEST_TIMEOUT = 10.0

# Client inputs are bounded before anything is allocated: a big Context is a big KV
# cache, and the capacity ceiling would otherwise rise with it.
MAX_N_CTX = 8192
MAX_N_SEQ_MAX = 8
RAM_CEILING_BYTES = 2 * 2**30          # min(2 GiB, 35% of available), via ceiling_bytes
EXPORT_DIRNAME = "exports"             # server-owned; no client-supplied path
ACTOR_THREAD = "rewindllm-actor"

# Commands a websocket client may send. Lifecycle (stop/close) belongs to DELETE,
# and ``export`` belongs to POST /sessions/{id}/export: a websocket op must never be
# able to name a filesystem path.
WIRE_OPS = frozenset({"begin", "step", "start", "pause", "fork", "rewind",
                      "swap_active", "resume_to", "tree"})
WIRE_FIELDS = frozenset({"op", "node_id", "token_id", "cfg"})


class SamplerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    seed: int = 0


class CreateSessionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str
    model_path: str | None = None
    n_ctx: int | None = None
    n_seq_max: int | None = None
    max_tokens: int | None = None
    cfg: SamplerBody = SamplerBody()


class ExportBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["json", "sqlite"]


class TraceDiffBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    a: dict
    b: dict
    node_a: str | None = None
    node_b: str | None = None


class SessionDiffBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_a: str
    node_b: str


#: Traces are held in memory only, read-only, and never touch the model.
MAX_TRACE_BYTES = 8 * 2**20
MAX_TRACES = 8


def _trace_tips(nodes: list[dict]) -> list[str]:
    parents = {n.get("parent_id") for n in nodes}
    return [n["node_id"] for n in nodes if n["node_id"] not in parents]


def _step_wire(s: Any) -> dict:
    return {
        "step_index": s.step_index, "pos_a": s.pos_a, "pos_b": s.pos_b,
        "token_a": s.token_a, "token_b": s.token_b,
        "text_a": s.text_a, "text_b": s.text_b,
        "prob_a": s.prob_a, "prob_b": s.prob_b,
        "entropy_a": s.entropy_a, "entropy_b": s.entropy_b,
        "kind": s.kind,
    }


def _diff_wire(result: Any) -> dict:
    """A ``TraceDiff`` as JSON-native primitives (floats stay floats, no dataclasses).

    ``first_divergence`` is a ``StepDelta`` or ``None``; it is emitted as the same
    step dict used in ``steps`` (so a client reads one shape, not two).
    """
    return {
        "prefix_len": result.prefix_len,
        "first_divergence": (None if result.first_divergence is None
                             else _step_wire(result.first_divergence)),
        "logit_deltas": {"max": max(result.logit_deltas, default=0.0),
                         "mean": (sum(result.logit_deltas) / len(result.logit_deltas)
                                  if result.logit_deltas else 0.0),
                         "count": len(result.logit_deltas)},
        "sampler_changed": result.sampler_changed,
        "rng_diverged_at": result.rng_diverged_at,
        "meta": dict(result.meta),
        "steps": [_step_wire(s) for s in result.steps],
    }


@dataclass(frozen=True)
class ServerSettings:
    model_path: Path
    max_sessions: int = 1
    spill_dir: Path = Path(".rewind/sessions")
    budget_bytes: int = DEFAULT_BUDGET_BYTES
    buffer_maxlen: int = BUFFER_MAXLEN


@dataclass
class Session:
    session_id: str
    core: SessionCore
    actor: EngineActor
    created_ms: float
    model_desc: str
    n_ctx: int
    n_seq_max: int
    buffer: deque = field(default_factory=lambda: deque(maxlen=BUFFER_MAXLEN))
    clients: dict[asyncio.Queue, WebSocket] = field(default_factory=dict)
    sockets: set[WebSocket] = field(default_factory=set)
    tasks: set[asyncio.Task] = field(default_factory=set)
    waiters: list[tuple[Callable[[Any], bool], asyncio.Future, int]] = field(
        default_factory=list)
    pump: asyncio.Task | None = None            # the supervisor
    pump_task: asyncio.Task | None = None       # the pump it is currently running
    last_seq: int = -1
    node_count: int = 0
    telemetry: TelemetryEvent | None = None


class EngineRequestError(RuntimeError):
    """The actor answered a command with an ``ErrorEvent``; no response is coming."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


async def _close_socket(websocket: WebSocket, code: int) -> None:
    with contextlib.suppress(Exception):
        await websocket.close(code=code)


# -- per-session event pump -------------------------------------------------
#: How long the supervisor waits before restarting a pump that died.
PUMP_RESTART_DELAY = 0.01
#: Test hook / self-check: every pump the supervisor started and stopped.
PUMP_RESTARTS: list[str] = []


def _fan_out(session: Session, event: AnyEvent) -> None:
    """Ring buffer, waiters and client queues: never blocks on a slow client."""
    session.buffer.append(event)
    session.last_seq = max(session.last_seq, event.seq)
    if isinstance(event, NodeEvent):
        session.node_count += 1
    elif isinstance(event, TreeEvent):
        session.node_count = len(event.tree["nodes"])
    elif isinstance(event, TelemetryEvent):
        session.telemetry = event
    for waiter in list(session.waiters):
        match, future, baseline = waiter
        if event.seq <= baseline or future.done():
            continue
        if isinstance(event, ErrorEvent):
            # Never wait out the timeout for a command the actor just refused.
            future.set_exception(EngineRequestError(event.kind, event.message))
            session.waiters.remove(waiter)
        elif match(event):
            future.set_result(event)
            session.waiters.remove(waiter)
    for queue, websocket in list(session.clients.items()):
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            session.clients.pop(queue, None)
            logger.warning("session %s: closing a client whose queue is full "
                           "(%d events undelivered)",
                           session.session_id, CLIENT_QUEUE_MAXLEN)
            task = asyncio.create_task(_close_socket(websocket, 1008))
            session.tasks.add(task)
            task.add_done_callback(session.tasks.discard)


async def _pump(session: Session) -> None:
    """Drain the actor's bounded queue forever; never lets the worker block.

    This task is the **only** consumer of ``actor.events``, and it exists for the
    session's whole life — not for as long as a client is connected. If it stopped,
    the worker would eventually block in ``_emit`` (the queue is bounded) and every
    command on the session would time out: "no client" and "consumer died" must never
    be the same thing from the worker's side.
    """
    while True:
        event = await session.actor.events.get()
        try:
            _fan_out(session, event)
        except Exception:                    # noqa: BLE001 — one bad event is not the end
            logger.exception("session %s: dropped event %s after a fan-out failure",
                             session.session_id, getattr(event, "seq", "?"))


async def _supervise(session: Session) -> None:
    """Keep exactly one pump running for the session's life; restart it if it dies."""
    while True:
        task = asyncio.create_task(_pump(session))
        session.pump_task = task
        try:
            await task
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                task.cancel()                # shutting the session down: take the pump too
                raise
            logger.warning("session %s: pump was cancelled; restarting it",
                           session.session_id)
            PUMP_RESTARTS.append(session.session_id)
        except Exception:                    # noqa: BLE001 — the pump must never stay dead
            logger.exception("session %s: pump died; restarting it", session.session_id)
            PUMP_RESTARTS.append(session.session_id)
        else:
            logger.error("session %s: pump returned; restarting it", session.session_id)
            PUMP_RESTARTS.append(session.session_id)
        await asyncio.sleep(PUMP_RESTART_DELAY)


async def _request(session: Session, command: Command, match: Callable[[Any], bool],
                  timeout: float = REQUEST_TIMEOUT) -> Any:
    """Ask the actor for one event matching ``match``; ``seq`` must be newer than now."""
    loop = asyncio.get_running_loop()
    baseline = session.last_seq
    future: asyncio.Future = loop.create_future()
    waiter = (match, future, baseline)
    session.waiters.append(waiter)
    try:
        session.actor.submit(command)
        return await asyncio.wait_for(future, timeout)
    finally:
        with contextlib.suppress(ValueError):
            session.waiters.remove(waiter)


async def _shutdown_session(session: Session) -> None:
    """Close the socket and the pump, then **always** stop the actor (it owns the Context)."""
    try:
        for socket in list(session.sockets):
            with contextlib.suppress(Exception):
                await socket.close(code=1001)
        session.sockets.clear()
        for task in (session.pump, session.pump_task):
            if task is not None:
                task.cancel()
        for task in (session.pump, session.pump_task):
            if task is not None:
                # A pump that already died must not take the shutdown path with it.
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        session.pump = session.pump_task = None
    finally:
        await asyncio.to_thread(session.actor.stop, REQUEST_TIMEOUT)


async def _stop_stray_actors(app: FastAPI) -> None:
    """Stop any actor the request path missed; never close the model under a live one."""
    strays = [actor for actor in app.state.actors
              if actor._thread is not None and actor._thread.is_alive()]
    for _actor in strays:
        logger.warning("stopping an actor that outlived its session")
        with contextlib.suppress(Exception):
            await asyncio.to_thread(_actor.stop, REQUEST_TIMEOUT)
    app.state.actors = [actor for actor in app.state.actors
                        if actor._thread is not None and actor._thread.is_alive()]


def _is(kind: type) -> Callable[[Any], bool]:
    return lambda event: isinstance(event, kind)


def _session_or_404(app: FastAPI, session_id: str) -> Session:
    session = app.state.sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"unknown session {session_id}")
    return session


def _summary(session: Session) -> dict:
    return {"session_id": session.session_id, "state": session.core.state,
            "nodes": session.node_count,
            "active_node_id": session.core.active_node_id,
            "created_ms": session.created_ms,
            "model_desc": session.model_desc, "n_ctx": session.n_ctx,
            "n_seq_max": session.n_seq_max,
            "capacity_per_branch": session.n_ctx // session.n_seq_max}


def create_app(model_path: Path | str | None = None, max_sessions: int = 1,
               spill_dir: Path | str | None = None,
               budget_bytes: int = DEFAULT_BUDGET_BYTES,
               buffer_maxlen: int = BUFFER_MAXLEN) -> FastAPI:
    settings = ServerSettings(
        model_path=Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH,
        max_sessions=int(max_sessions),
        spill_dir=Path(spill_dir) if spill_dir is not None else Path(".rewind/sessions"),
        budget_bytes=int(budget_bytes),
        buffer_maxlen=int(buffer_maxlen))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # A server with no model still serves imported traces: viewing a trace
        # someone sent you must not require 644 MiB of weights.
        try:
            model: Model | None = await asyncio.to_thread(Model, settings.model_path)
        except FileNotFoundError:
            logger.warning("model not found at %s: serving imported traces only",
                           settings.model_path)
            model = None
        app.state.model = model
        app.state.model_desc = model.desc if model is not None else "no model loaded — trace replay only"
        try:
            yield
        finally:
            for session in list(app.state.sessions.values()):
                await _shutdown_session(session)
            app.state.sessions.clear()
            await _stop_stray_actors(app)
            alive = [t for t in threading.enumerate() if t.name == ACTOR_THREAD]
            if alive:
                # Closing the shared model under a live actor is a segfault, not an error.
                logger.error("refusing to close the shared model: %d actor thread(s) "
                             "still alive", len(alive))
            elif model is not None:
                await asyncio.to_thread(model.close)
                app.state.model = None

    app = FastAPI(title="RewindLLM", lifespan=lifespan)
    app.state.settings = settings
    app.state.sessions = {}
    app.state.actors = []
    app.state.model = None
    app.state.model_desc = ""
    app.state.session_lock = asyncio.Lock()
    app.state.traces = {}          # trace_id -> imported payload; read-only, no model

    @app.exception_handler(RequestValidationError)
    async def _bad_body(_request: Request, exc: RequestValidationError) -> Response:
        return Response(status_code=400, content=json.dumps({"detail": str(exc)}),
                        media_type="application/json")

    # -- REST ---------------------------------------------------------------
    @app.post("/sessions", status_code=201)
    async def create_session(body: CreateSessionBody) -> dict:
        settings = app.state.settings
        if app.state.model is None:
            raise HTTPException(
                status_code=503,
                detail=f"no model loaded (looked for {settings.model_path}); this server "
                       f"can only replay imported traces")
        async with app.state.session_lock:
            if len(app.state.sessions) >= settings.max_sessions:
                raise HTTPException(
                    status_code=409,
                    detail=f"max_sessions={settings.max_sessions} reached; delete one first")
            if body.model_path is not None and Path(body.model_path) != settings.model_path:
                raise HTTPException(
                    status_code=400,
                    detail=f"this server serves {settings.model_path}, not {body.model_path}")
            n_ctx = body.n_ctx if body.n_ctx is not None else DEFAULT_N_CTX
            n_seq_max = body.n_seq_max if body.n_seq_max is not None else DEFAULT_N_SEQ_MAX
            if n_ctx <= 0 or n_seq_max <= 0:
                raise HTTPException(status_code=400, detail="n_ctx and n_seq_max must be positive")
            # S3: bound the client's knobs before a Context of that size can exist.
            if n_ctx > MAX_N_CTX:
                raise HTTPException(
                    status_code=400,
                    detail=f"n_ctx={n_ctx} exceeds the server limit n_ctx <= {MAX_N_CTX}")
            if n_seq_max > MAX_N_SEQ_MAX:
                raise HTTPException(
                    status_code=400,
                    detail=f"n_seq_max={n_seq_max} exceeds the server limit "
                           f"n_seq_max <= {MAX_N_SEQ_MAX}")
            capacity = n_ctx // n_seq_max
            model: Model = app.state.model
            prompt_tokens = await asyncio.to_thread(model.vocab.tokenize, body.prompt, False)
            if not prompt_tokens:
                raise HTTPException(
                    status_code=400,
                    detail=f"prompt tokenized to 0 tokens ({model.vocab.n_tokens}-entry "
                           f"vocabulary of {app.state.model_desc}); add text the tokenizer "
                           f"can encode")
            need = len(prompt_tokens) + 2          # the prompt plus a first token plus slack
            if capacity < need:
                raise HTTPException(
                    status_code=400,
                    detail=f"prompt is {len(prompt_tokens)} tokens but capacity per branch "
                           f"is {capacity} (n_ctx={n_ctx} // n_seq_max={n_seq_max}); at "
                           f"least {need} are needed (prompt + 2)")
            # S3: KV estimate before the allocation, against min(2 GiB, 35% of available).
            bpt = predict_kv_bytes_per_token(model.n_layer, model.n_head_kv, model.head_dim)
            available = available_ram_bytes()
            ceiling = ceiling_bytes(bpt, n_ctx, available, RAM_CEILING_BYTES)
            estimate = bpt * n_ctx
            if estimate > ceiling:
                raise HTTPException(
                    status_code=400,
                    detail=f"n_ctx={n_ctx} needs about {estimate:,} B of KV "
                           f"({bpt:,} B/token) but the ceiling is {ceiling:,} B "
                           f"(min(2 GiB, 35% of {available:,} B available))")
            cfg = SamplerConfig(**body.cfg.model_dump())
            session_id = uuid.uuid4().hex[:12]
            # E1: the budget is part of the frozen config, so it is fixed before the
            # actor binds the core and cannot be changed mid-stream.
            session_cfg = SessionConfig(
                model_path=settings.model_path, n_ctx=n_ctx, n_seq_max=n_seq_max,
                budget_bytes=settings.budget_bytes,
                spill_dir=settings.spill_dir / session_id,
                max_tokens=body.max_tokens)
            # Policy 1: building a Context and prefilling both decode. Neither may run
            # on the loop, so the core is built in a worker thread and bound (and used)
            # by the actor's own thread from the first command on.
            core = await asyncio.to_thread(SessionCore, session_cfg, prompt_tokens, cfg,
                                           model)
            actor = EngineActor(core, asyncio.get_running_loop())
            actor.start()
            session = Session(session_id=session_id, core=core, actor=actor,
                              created_ms=time.time() * 1000.0,
                              model_desc=app.state.model_desc, n_ctx=n_ctx,
                              n_seq_max=n_seq_max,
                              buffer=deque(maxlen=settings.buffer_maxlen))
            session.pump = asyncio.create_task(_supervise(session))
            try:
                # Prefill now (the root node is what /tree shows), then park the session in
                # `paused`: cells are ready and nothing is generating. `running` would be a
                # lie that also disables the UI's Play button, since the client reads state
                # to decide whether a stream is in flight.
                await _request(session, Command("begin"), _is(NodeEvent))
                # Match the paused state, not just "a StateEvent": begin() also emits
                # StateEvent("running"), and matching that returned before the pause was
                # applied (the response then reported a state the session was leaving).
                await _request(session, Command("pause"),
                               lambda e: isinstance(e, StateEvent) and e.state == "paused")
            except BaseException:
                await asyncio.to_thread(actor.stop, REQUEST_TIMEOUT)
                raise
            app.state.sessions[session_id] = session
            app.state.actors = [a for a in app.state.actors
                                if a._thread is not None and a._thread.is_alive()]
            app.state.actors.append(actor)
            logger.info("session %s created (n_ctx=%d n_seq_max=%d)", session_id,
                        n_ctx, n_seq_max)
            return {"session_id": session_id, "state": core.state,
                    "model_desc": session.model_desc, "n_ctx": n_ctx,
                    "n_seq_max": n_seq_max, "capacity_per_branch": capacity}

    @app.get("/sessions")
    async def list_sessions() -> dict:
        return {"sessions": [_summary(session)
                             for session in app.state.sessions.values()]}

    @app.get("/sessions/{session_id}")
    async def get_session(session_id: str) -> dict:
        session = _session_or_404(app, session_id)
        return {**_summary(session),
                "stats": {"buffered_events": len(session.buffer),
                          "nodes": session.node_count},
                "telemetry": session.telemetry.to_wire() if session.telemetry else None}

    @app.get("/sessions/{session_id}/tree")
    async def get_tree(session_id: str) -> dict:
        session = _session_or_404(app, session_id)
        try:
            event = await _request(session, Command("tree"), _is(TreeEvent))
        except EngineRequestError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return event.tree

    @app.get("/sessions/{session_id}/nodes/{node_id}")
    async def get_node(session_id: str, node_id: str) -> dict:
        session = _session_or_404(app, session_id)
        try:
            event = await _request(session, Command("tree"), _is(TreeEvent))
        except EngineRequestError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        for node in event.tree["nodes"]:
            if node["node_id"] == node_id:
                return node
        raise HTTPException(status_code=404, detail=f"unknown node {node_id}")

    @app.delete("/sessions/{session_id}", status_code=204)
    async def delete_session(session_id: str) -> Response:
        session = app.state.sessions.pop(session_id, None)
        if session is None:
            raise HTTPException(status_code=404, detail=f"unknown session {session_id}")
        try:
            await _shutdown_session(session)     # stops the actor in its own finally
        finally:
            # The actor stays in app.state.actors on purpose: a DELETE that failed to
            # stop it must remain findable by the lifespan (and by tests), not vanish.
            app.state.actors = [a for a in app.state.actors
                                if a._thread is None or a._thread.is_alive()]
        return Response(status_code=204)

    @app.post("/sessions/{session_id}/export")
    async def export_session(session_id: str, body: ExportBody) -> dict:
        """Write the trace under the server's own directory; the client never names a path."""
        session = _session_or_404(app, session_id)
        directory = app.state.settings.spill_dir / EXPORT_DIRNAME
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        path = directory / f"{session_id}-{stamp}.{body.format}"
        try:
            event = await _request(session, Command("export", path=path), _is(ExportEvent))
        except EngineRequestError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"path": event.path, "format": event.format,
                "bytes": os.path.getsize(event.path), "rows": event.rows}

    # -- imported traces: read-only, never touch the model -------------------
    def _validated_trace(payload: Any, name: str) -> dict:
        if not isinstance(payload, dict) or payload.get("schema") != TRACE_SCHEMA:
            raise HTTPException(
                status_code=400,
                detail=f"{name}: expected schema {TRACE_SCHEMA!r}, "
                       f"got {payload.get('schema') if isinstance(payload, dict) else type(payload).__name__!r}")
        nodes = payload.get("nodes")
        if not isinstance(nodes, list) or not nodes:
            raise HTTPException(status_code=400, detail=f"{name}: a trace needs at least one node")
        for node in nodes:
            if not isinstance(node, dict) or not isinstance(node.get("node_id"), str):
                raise HTTPException(status_code=400, detail=f"{name}: every node needs a string node_id")
        return payload

    @app.post("/traces", status_code=201)
    async def import_trace(request: Request) -> dict:
        """Hold an exported trace in memory for read-only replay. No model is loaded."""
        raw = await request.body()
        if len(raw) > MAX_TRACE_BYTES:
            raise HTTPException(status_code=413, detail=(
                f"trace is {len(raw):,} B; the limit is {MAX_TRACE_BYTES:,} B"))
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail=f"not JSON: {exc}") from exc
        _validated_trace(payload, "trace")
        traces: dict[str, dict] = app.state.traces
        trace_id = uuid.uuid4().hex[:12]
        while len(traces) >= MAX_TRACES:
            traces.pop(next(iter(traces)))
        created_ms = int(time.time() * 1000)
        traces[trace_id] = payload
        nodes = payload["nodes"]
        return {"trace_id": trace_id, "nodes": len(nodes), "tips": _trace_tips(nodes),
                "created_ms": created_ms}

    @app.get("/traces")
    async def list_traces() -> dict:
        return {"traces": [
            {"trace_id": tid, "nodes": len(p.get("nodes", [])),
             "tips": _trace_tips(p.get("nodes", []))}
            for tid, p in app.state.traces.items()]}

    @app.get("/traces/{trace_id}")
    async def get_trace(trace_id: str) -> dict:
        payload = app.state.traces.get(trace_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"unknown trace {trace_id!r}")
        return payload

    @app.get("/traces/{trace_id}/tree")
    async def get_trace_tree(trace_id: str) -> dict:
        payload = app.state.traces.get(trace_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"unknown trace {trace_id!r}")
        return payload

    @app.delete("/traces/{trace_id}", status_code=204)
    async def delete_trace(trace_id: str) -> Response:
        app.state.traces.pop(trace_id, None)
        return Response(status_code=204)

    # -- diff: two branches, pure function over trace payloads ---------------
    @app.post("/diff")
    async def diff_traces(body: TraceDiffBody) -> dict:
        a = _validated_trace(body.a, "a")
        b = _validated_trace(body.b, "b")
        try:
            result = diff_paths(a, b, node_a=body.node_a, node_b=body.node_b)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _diff_wire(result)

    @app.post("/sessions/{session_id}/diff")
    async def diff_session(session_id: str, body: SessionDiffBody) -> dict:
        session = _session_or_404(app, session_id)
        try:
            event = await _request(session, Command("tree"), _is(TreeEvent))
        except EngineRequestError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        try:
            result = diff_paths(event.tree, event.tree,
                                 node_a=body.node_a, node_b=body.node_b)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _diff_wire(result)

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True, "model_desc": app.state.model_desc,
                "sessions": len(app.state.sessions),
                "traces": len(app.state.traces),
                "ram_available_bytes": available_ram_bytes()}

    # -- websocket ----------------------------------------------------------
    @app.websocket("/sessions/{session_id}/stream")
    async def stream(websocket: WebSocket, session_id: str) -> None:
        session = app.state.sessions.get(session_id)
        if session is None:
            await websocket.close(code=1008)
            return
        await websocket.accept()
        queue: asyncio.Queue = asyncio.Queue(maxsize=CLIENT_QUEUE_MAXLEN)
        since_raw = websocket.query_params.get("since_seq")
        session.clients[queue] = websocket
        session.sockets.add(websocket)
        try:
            try:
                since = int(since_raw) if since_raw is not None else -1
            except ValueError:
                await websocket.close(code=1008)
                return
            oldest = session.buffer[0].seq if session.buffer else None
            # The default is -1: "everything the ring still holds". That is the whole
            # stream only while the ring has not wrapped; once it has, an event exists
            # that cannot be replayed, so the client gets ``resync`` and must re-fetch
            # /tree — never a silently gapped replay.
            if since < session.last_seq and (oldest is None or oldest > since + 1):
                await websocket.send_json({"type": "resync", "reason": "buffer_miss",
                                           "oldest_seq": oldest if oldest is not None
                                           else session.last_seq + 1})
            else:
                for event in session.buffer:          # no await: atomic with the pump
                    if event.seq > since:
                        queue.put_nowait(event)
            sender = asyncio.create_task(_send_events(websocket, queue))
            try:
                while True:
                    text = await websocket.receive_text()
                    await _handle_client_message(session, websocket, text)
            except WebSocketDisconnect:
                pass
            finally:
                sender.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await sender
        finally:
            session.clients.pop(queue, None)
            session.sockets.discard(websocket)
            if not session.clients and session.core.state == "running":
                try:
                    session.actor.submit(Command("pause"))   # never generate headless
                except RuntimeError:
                    pass                              # DELETE already stopped the actor

    async def _send_events(websocket: WebSocket, queue: asyncio.Queue) -> None:
        try:
            while True:
                event = await queue.get()
                await websocket.send_json(event.to_wire())
        except (WebSocketDisconnect, RuntimeError):
            return

    async def _handle_client_message(session: Session, websocket: WebSocket,
                                     text: str) -> None:
        try:
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise ValueError("command must be a JSON object")
            extra = sorted(set(payload) - WIRE_FIELDS)
            if extra:
                raise ValueError(f"unknown field(s): {extra}")
            op = payload.get("op")
            if op not in WIRE_OPS:
                raise ValueError(f"unknown op {op!r}")
            node_id = payload.get("node_id")
            token_id = payload.get("token_id")
            cfg_body = payload.get("cfg")
            if node_id is not None and not isinstance(node_id, str):
                raise ValueError("node_id must be a string")
            if token_id is not None and not isinstance(token_id, int):
                raise ValueError("token_id must be an integer")
            cfg = SamplerConfig(**cfg_body) if cfg_body is not None else None
            command = Command(op=op, node_id=node_id, token_id=token_id, cfg=cfg)
        except Exception as exc:              # noqa: BLE001 — bad command keeps the socket
            await websocket.send_json({"type": "error", "kind": "BadCommand",
                                       "message": str(exc), "seq": session.last_seq})
            return
        session.actor.submit(command)

    # Serve the built UI on the same origin, last so /sessions and /healthz win.
    # `ui/dist` is a build artifact; a checkout without `make ui-build` simply has
    # no UI, which must not stop the engine from starting.
    dist = Path(__file__).resolve().parent.parent / "ui" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")

    return app


def main() -> None:                           # pragma: no cover - manual entry point
    logging.basicConfig(level=logging.INFO)
    host = os.environ.get("REWINDLLM_HOST", "127.0.0.1")
    port = int(os.environ.get("REWINDLLM_PORT", "8000"))
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":                    # pragma: no cover
    main()
