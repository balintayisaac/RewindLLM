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
   events with ``seq > N``; if the ring no longer covers that range the server
   sends ``{"type": "resync", "reason": "buffer_miss", "oldest_seq": ...}``.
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
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel

from engine.actor import (
    Command,
    EngineActor,
    NodeEvent,
    SessionConfig,
    SessionCore,
    TelemetryEvent,
    TreeEvent,
)
from engine.kv_manager import available_ram_bytes
from engine.llama_bindings import Model
from engine.sampler import SamplerConfig

logger = logging.getLogger("rewindllm.server")

DEFAULT_MODEL_PATH = Path(os.environ.get(
    "REWINDLLM_MODEL", "/home/isaacb/Syntara/models/syntara-draft-0.5b-q8_0.gguf"))
DEFAULT_N_CTX = 1024
DEFAULT_N_SEQ_MAX = 8
DEFAULT_BUDGET_BYTES = 512 * 2**20
BUFFER_MAXLEN = 512
CLIENT_QUEUE_MAXLEN = 1024
REQUEST_TIMEOUT = 10.0

# Commands a websocket client may send. Lifecycle (stop/close) belongs to DELETE.
WIRE_OPS = frozenset({"begin", "step", "start", "pause", "fork", "rewind",
                      "swap_active", "resume_to", "tree", "export"})
WIRE_FIELDS = frozenset({"op", "node_id", "token_id", "cfg", "path"})


class SamplerBody(BaseModel):
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    seed: int = 0


class CreateSessionBody(BaseModel):
    prompt: str
    model_path: str | None = None
    n_ctx: int | None = None
    n_seq_max: int | None = None
    max_tokens: int | None = None
    cfg: SamplerBody = SamplerBody()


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
    clients: set[asyncio.Queue] = field(default_factory=set)
    sockets: set[WebSocket] = field(default_factory=set)
    waiters: list[tuple[Callable[[Any], bool], asyncio.Future, int]] = field(
        default_factory=list)
    pump: asyncio.Task | None = None
    last_seq: int = -1
    node_count: int = 0
    telemetry: TelemetryEvent | None = None


# -- per-session event pump -------------------------------------------------
async def _pump(session: Session) -> None:
    """Drain the actor's bounded queue forever; never lets the worker block."""
    try:
        while True:
            event = await session.actor.events.get()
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
                if event.seq > baseline and match(event) and not future.done():
                    future.set_result(event)
                    session.waiters.remove(waiter)
            for client in list(session.clients):
                try:
                    client.put_nowait(event)
                except asyncio.QueueFull:         # slow client: drop it, keep the stream
                    session.clients.discard(client)
    except asyncio.CancelledError:
        raise
    except Exception:                     # noqa: BLE001 — a dead pump must be loud
        logger.exception("event pump died for session %s", session.session_id)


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
    for socket in list(session.sockets):
        with contextlib.suppress(Exception):
            await socket.close(code=1001)
    session.sockets.clear()
    if session.pump is not None:
        session.pump.cancel()
        # A pump that already died must not take the shutdown path with it.
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await session.pump
        session.pump = None
    await asyncio.to_thread(session.actor.stop, REQUEST_TIMEOUT)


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
            "created_ms": session.created_ms}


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
        model = await asyncio.to_thread(Model, settings.model_path)
        app.state.model = model
        app.state.model_desc = model.desc
        try:
            yield
        finally:
            for session in list(app.state.sessions.values()):
                await _shutdown_session(session)
            app.state.sessions.clear()
            await asyncio.to_thread(model.close)
            app.state.model = None

    app = FastAPI(title="RewindLLM", lifespan=lifespan)
    app.state.settings = settings
    app.state.sessions = {}
    app.state.model = None
    app.state.model_desc = ""
    app.state.session_lock = asyncio.Lock()

    @app.exception_handler(RequestValidationError)
    async def _bad_body(_request: Request, exc: RequestValidationError) -> Response:
        return Response(status_code=400, content=json.dumps({"detail": str(exc)}),
                        media_type="application/json")

    # -- REST ---------------------------------------------------------------
    @app.post("/sessions", status_code=201)
    async def create_session(body: CreateSessionBody) -> dict:
        settings = app.state.settings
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
            capacity = n_ctx // n_seq_max
            model: Model = app.state.model
            prompt_tokens = await asyncio.to_thread(model.vocab.tokenize, body.prompt, False)
            if len(prompt_tokens) >= capacity:
                raise HTTPException(
                    status_code=400,
                    detail=f"prompt is {len(prompt_tokens)} tokens but capacity per branch "
                           f"is {capacity} (n_ctx={n_ctx} // n_seq_max={n_seq_max})")
            cfg = SamplerConfig(**body.cfg.model_dump())
            session_id = uuid.uuid4().hex[:12]
            session_cfg = SessionConfig(
                model_path=settings.model_path, n_ctx=n_ctx, n_seq_max=n_seq_max,
                budget_bytes=settings.budget_bytes,
                spill_dir=settings.spill_dir / session_id)
            # Policy 1: building a Context and prefilling both decode. Neither may run
            # on the loop, so the core is built in a worker thread and bound (and used)
            # by the actor's own thread from the first command on.
            core = await asyncio.to_thread(SessionCore, session_cfg, prompt_tokens, cfg,
                                           model)
            core.max_tokens = body.max_tokens     # pre-bind: the core has no owner yet
            actor = EngineActor(core, asyncio.get_running_loop())
            actor.start()
            session = Session(session_id=session_id, core=core, actor=actor,
                              created_ms=time.time() * 1000.0,
                              model_desc=app.state.model_desc, n_ctx=n_ctx,
                              n_seq_max=n_seq_max,
                              buffer=deque(maxlen=settings.buffer_maxlen))
            session.pump = asyncio.create_task(_pump(session))
            try:
                # Prefill now (the root node is what /tree shows) and leave the session
                # *steppable*: nothing generates until a client submits "start".
                await _request(session, Command("begin"), _is(NodeEvent))
            except BaseException:
                await _shutdown_session(session)
                raise
            app.state.sessions[session_id] = session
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
        event = await _request(session, Command("tree"), _is(TreeEvent))
        return event.tree

    @app.get("/sessions/{session_id}/nodes/{node_id}")
    async def get_node(session_id: str, node_id: str) -> dict:
        session = _session_or_404(app, session_id)
        event = await _request(session, Command("tree"), _is(TreeEvent))
        for node in event.tree["nodes"]:
            if node["node_id"] == node_id:
                return node
        raise HTTPException(status_code=404, detail=f"unknown node {node_id}")

    @app.delete("/sessions/{session_id}", status_code=204)
    async def delete_session(session_id: str) -> Response:
        session = app.state.sessions.pop(session_id, None)
        if session is None:
            raise HTTPException(status_code=404, detail=f"unknown session {session_id}")
        await _shutdown_session(session)
        return Response(status_code=204)

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"ok": True, "model_desc": app.state.model_desc,
                "sessions": len(app.state.sessions),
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
        session.clients.add(queue)
        session.sockets.add(websocket)
        try:
            try:
                since = int(since_raw) if since_raw is not None else -1
            except ValueError:
                await websocket.close(code=1008)
                return
            oldest = session.buffer[0].seq if session.buffer else None
            # The default is -1: a fresh client gets the whole retained stream, so it
            # can render the session without a second /tree round-trip.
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
            session.clients.discard(queue)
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
            path = payload.get("path")
            if node_id is not None and not isinstance(node_id, str):
                raise ValueError("node_id must be a string")
            if token_id is not None and not isinstance(token_id, int):
                raise ValueError("token_id must be an integer")
            cfg = SamplerConfig(**cfg_body) if cfg_body is not None else None
            command = Command(op=op, node_id=node_id, token_id=token_id, cfg=cfg,
                              path=Path(path) if path is not None else None)
        except Exception as exc:              # noqa: BLE001 — bad command keeps the socket
            await websocket.send_json({"type": "error", "kind": "BadCommand",
                                       "message": str(exc), "seq": session.last_seq})
            return
        session.actor.submit(command)

    return app


def main() -> None:                           # pragma: no cover - manual entry point
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":                    # pragma: no cover
    main()
