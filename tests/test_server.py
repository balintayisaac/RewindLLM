"""HTTP + WebSocket policy tests for ``server.app``.

Three policies carry this task. Each test below names what would break it:

1. **Nothing decodes on the event loop.** ``SessionCore`` is constructed in
   ``asyncio.to_thread`` and every engine call runs on the actor's worker
   thread. Breaks if session construction moves back inline (the loop thread id
   appears in ``built``) or if the actor ever calls ``core.step`` from the loop.
2. **A dropped websocket neither stalls generation nor loses the stream.** The
   per-session pump drains the actor's bounded queue into a ring buffer with or
   without clients, and the last disconnect submits ``pause``. Breaks if the
   pump exits with the socket (the worker blocks on a full queue and the session
   stays ``running``), if disconnect does not pause (state keeps advancing), or
   if reconnect drops/repeats a ``seq`` (the replay below is exact).
3. **Shutdown is orderly.** ``DELETE`` stops the actor and joins its thread, and
   the lifespan stops every actor and closes the one shared model. Breaks if an
   ``rewindllm-actor`` thread outlives the test (the autouse ``_no_sessions``
   fixture fails), or if a thread survives the client context (module teardown).

Every wait is bounded: the whole body of each test runs under ``_deadline``
(SIGALRM), and polling loops have an explicit attempt budget.

Memory: the suite loads this model in several modules, one at a time. The
``mallopt`` calls below make large engine buffers mmap'd (so ``free`` returns
them immediately) and ``_release_heap`` trims the heap between tests and at
module boundaries, which keeps the whole-suite high-water mark at one model.
"""
from __future__ import annotations

import contextlib
import ctypes
import gc
import signal
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server.app as server_app
from server.app import create_app

# Keep large engine buffers out of the heap: map them, so free() returns them at once.
_LIBC = ctypes.CDLL(None)
_LIBC.mallopt(-3, 64 * 1024)      # M_MMAP_THRESHOLD
_LIBC.mallopt(-1, 128 * 1024)     # M_TRIM_THRESHOLD

N_CTX = 128
N_SEQ_MAX = 2
CAPACITY = N_CTX // N_SEQ_MAX            # 64 tokens per branch
MAX_TOKENS = 4                           # begin() spends one, so 3 steps remain
PROMPT = "Once upon a time"
BUFFER_MAXLEN = 512                      # the shipping ring size
WAIT_SECONDS = 30.0                      # per-test alarum


# -- bounded waiting ---------------------------------------------------------
@contextlib.contextmanager
def _deadline(seconds: float = WAIT_SECONDS):
    """Turn any blocking receive/poll into a test failure instead of a hang."""

    def fire(_signum, _frame):
        raise TimeoutError(f"test exceeded its {seconds:.0f}s deadline")

    previous = signal.signal(signal.SIGALRM, fire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _until(predicate, attempts: int = 250, pause: float = 0.02):
    """Poll ``predicate``; the last value is returned (assert on it afterwards)."""
    value = predicate()
    for _ in range(attempts):
        if value:
            return value
        time.sleep(pause)
        value = predicate()
    return value


def _recv(ws, predicate, limit: int = 200) -> dict:
    """First frame matching ``predicate``; the socket is assumed to be alive."""
    for _ in range(limit):
        frame = ws.receive_json()
        if predicate(frame):
            return frame
    raise AssertionError(f"no matching frame within {limit} frames")


def _nodes(frames) -> list[dict]:
    return [frame for frame in frames if frame["type"] == "node"]


def _release_heap() -> None:
    """Return freed session heap to the OS: later modules load the same 576 MiB model."""
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)


# -- fixtures ----------------------------------------------------------------
@pytest.fixture(scope="module")
def client(model_path: Path, tmp_path_factory: pytest.TempPathFactory):
    """One app, one lifespan, therefore one shared ``Model`` for the whole module."""
    _release_heap()          # earlier modules' freed heap, before we map 576 MiB
    spill = tmp_path_factory.mktemp("server-spill")
    app = create_app(model_path=model_path, max_sessions=1, spill_dir=spill,
                     buffer_maxlen=BUFFER_MAXLEN)
    with TestClient(app) as test_client:
        yield test_client
    # Policy 3: the client context stopped every actor; only MainThread remains.
    assert threading.enumerate() == [threading.main_thread()], \
        f"threads after the module: {[t.name for t in threading.enumerate()]}"
    _release_heap()


@pytest.fixture(autouse=True)
def _no_sessions(client: TestClient):
    """Drop whatever a test left behind, and prove no actor thread survived it."""
    yield
    for session_id in list(client.app.state.sessions):
        assert client.delete(f"/sessions/{session_id}").status_code == 204
    leftovers = [t.name for t in threading.enumerate() if t.name == "rewindllm-actor"]
    assert leftovers == [], f"actor threads survived: {leftovers}"
    _release_heap()


def _create(client: TestClient, *, prompt: str = PROMPT,
            max_tokens: int | None = MAX_TOKENS, **extra) -> dict:
    body = {"prompt": prompt, "n_ctx": N_CTX, "n_seq_max": N_SEQ_MAX,
            "max_tokens": max_tokens, **extra}
    response = client.post("/sessions", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def _session(client: TestClient, session_id: str):
    return client.app.state.sessions[session_id]


# -- REST: create / list / tree / node / delete ------------------------------
def test_create_lists_tree_and_node_then_delete(client: TestClient):
    with _deadline():
        created = _create(client)
        session_id = created["session_id"]
        assert created["state"] == "running"
        assert created["n_ctx"] == N_CTX and created["n_seq_max"] == N_SEQ_MAX
        assert created["capacity_per_branch"] == CAPACITY
        assert created["model_desc"], "the model description must be reported"

        listed = client.get("/sessions").json()["sessions"]
        assert [entry["session_id"] for entry in listed] == [session_id]
        assert listed[0]["nodes"] == 1 and listed[0]["state"] == "running"

        detail = client.get(f"/sessions/{session_id}").json()
        assert detail["state"] == "running" and detail["nodes"] == 1
        assert detail["active_node_id"] == "n0001"
        assert detail["stats"]["buffered_events"] >= 2
        assert "telemetry" in detail

        tree = client.get(f"/sessions/{session_id}/tree").json()
        assert len(tree["nodes"]) == 1
        root = tree["nodes"][0]
        assert root["parent_id"] is None and root["step_index"] == 0
        assert root["node_id"] == "n0001" == tree["active_node_id"]

        node = client.get(f"/sessions/{session_id}/nodes/{root['node_id']}").json()
        assert node == root
        assert client.get(f"/sessions/{session_id}/nodes/n9999").status_code == 404

        assert client.delete(f"/sessions/{session_id}").status_code == 204
        assert client.get(f"/sessions/{session_id}").status_code == 404
        assert client.get(f"/sessions/{session_id}/tree").status_code == 404
        assert client.get("/sessions").json()["sessions"] == []


def test_second_session_conflicts_and_succeeds_after_delete(client: TestClient):
    with _deadline():
        first = _create(client)
        conflict = client.post("/sessions", json={"prompt": PROMPT, "n_ctx": N_CTX,
                                                  "n_seq_max": N_SEQ_MAX})
        assert conflict.status_code == 409, conflict.text
        assert client.delete(f"/sessions/{first['session_id']}").status_code == 204
        _create(client)                       # the slot is free again


def test_prompt_longer_than_capacity_is_400(client: TestClient):
    with _deadline():
        response = client.post("/sessions", json={"prompt": "hello " * 200,
                                                  "n_ctx": N_CTX,
                                                  "n_seq_max": N_SEQ_MAX})
        assert response.status_code == 400, response.text
        detail = response.json()["detail"]
        tokens = int(detail.split("prompt is ")[1].split(" ")[0])
        assert tokens >= CAPACITY
        assert str(CAPACITY) in detail and str(tokens) in detail
        # Both numbers must be named: the prompt length and the branch capacity.
        assert f"capacity per branch is {CAPACITY}" in detail


def test_bad_body_and_unknown_session_are_400_and_404(client: TestClient):
    with _deadline():
        assert client.post("/sessions", json={}).status_code == 400
        assert client.post("/sessions", json={"prompt": PROMPT,
                                              "cfg": {"temperature": "hot"}}
                           ).status_code == 400
        for path in ("/sessions/nope", "/sessions/nope/tree", "/sessions/nope/nodes/x"):
            assert client.get(path).status_code == 404
        assert client.delete("/sessions/nope").status_code == 404


def test_healthz_counts_sessions(client: TestClient):
    with _deadline():
        body = client.get("/healthz").json()
        assert body["ok"] is True and body["sessions"] == 0
        assert body["ram_available_bytes"] > 0
        _create(client)
        assert client.get("/healthz").json()["sessions"] == 1


# -- policy 1 ----------------------------------------------------------------
def test_policy1_engine_work_never_runs_on_the_event_loop(client: TestClient,
                                                          monkeypatch: pytest.MonkeyPatch):
    """Breaking this: building the core inline, or dispatching steps on the loop."""
    with _deadline():
        loop_ident = client.portal.call(threading.get_ident)
        built: list[int] = []
        stepped: list[str] = []
        real_core = server_app.SessionCore

        class SpyCore(real_core):             # type: ignore[misc, valid-type]
            def __init__(self, *args, **kwargs):
                built.append(threading.get_ident())
                super().__init__(*args, **kwargs)

            def step(self):
                stepped.append(threading.current_thread().name)
                return super().step()

        monkeypatch.setattr(server_app, "SessionCore", SpyCore)
        session_id = _create(client, max_tokens=None)["session_id"]
        with client.websocket_connect(f"/sessions/{session_id}/stream?since_seq=-1") as ws:
            ws.send_json({"op": "step"})
            node = _recv(ws, lambda f: f["type"] == "node" and f["seq"] > 0)
            assert node["node"]["step_index"] == 1

        assert built, "SessionCore was never constructed"
        assert loop_ident not in built, "a session was built on the event loop"
        assert stepped, "no step reached the engine"
        assert set(stepped) == {"rewindllm-actor"}, f"steps ran on {set(stepped)}"


# -- websocket: streaming ----------------------------------------------------
def test_ws_step_streams_four_nodes_then_done_once(client: TestClient):
    with _deadline():
        session_id = _create(client)["session_id"]
        frames: list[dict] = []
        with client.websocket_connect(f"/sessions/{session_id}/stream?since_seq=-1") as ws:
            for _ in range(4):
                ws.send_json({"op": "step"})
            # Four allows three steps: the root from create() already spent one token.
            while len(_nodes(frames)) < 4 or not any(f["type"] == "done" for f in frames):
                frames.append(ws.receive_json())
            frames.append(_recv(ws, lambda f: f["type"] == "error"))   # the 4th step
        seqs = [frame["seq"] for frame in frames]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        nodes = _nodes(frames)
        assert [node["node"]["step_index"] for node in nodes] == [0, 1, 2, 3]
        assert [frame["type"] for frame in frames].count("done") == 1
        assert frames[-1]["kind"] == "RuntimeError"
        assert client.get(f"/sessions/{session_id}").json()["state"] == "done"


def test_ws_bad_command_keeps_the_socket_usable(client: TestClient):
    with _deadline():
        session_id = _create(client, max_tokens=None)["session_id"]
        with client.websocket_connect(f"/sessions/{session_id}/stream?since_seq=-1") as ws:
            _recv(ws, lambda f: f["type"] == "node")       # drain the replay
            ws.send_json({"op": "explode"})
            error = _recv(ws, lambda f: f["type"] == "error")
            assert error["kind"] == "BadCommand"
            assert "unknown op 'explode'" in error["message"]
            assert isinstance(error["seq"], int)

            ws.send_json({"op": "step", "node_id": 7})
            bad_field = _recv(ws, lambda f: f["type"] == "error")
            assert bad_field["kind"] == "BadCommand"
            assert "node_id must be a string" in bad_field["message"]

            ws.send_json({"op": "step"})                   # socket still works
            node = _recv(ws, lambda f: f["type"] == "node" and f["seq"] > error["seq"])
            assert node["node"]["step_index"] == 1


# -- policy 2 ----------------------------------------------------------------
def _state_of(client: TestClient, session_id: str) -> str:
    return client.get(f"/sessions/{session_id}").json()["state"]


def _wait_state(client: TestClient, session_id: str, wanted: str,
                attempts: int = 250) -> str:
    for _ in range(attempts):
        state = _state_of(client, session_id)
        if state == wanted:
            return state
        time.sleep(0.02)
    return _state_of(client, session_id)


def test_policy2_disconnect_pauses_and_reconnect_replays_without_gap(
        client: TestClient):
    """Breaking this: pump tied to the socket, or no pause on the last disconnect."""
    with _deadline():
        session_id = _create(client, max_tokens=None)["session_id"]   # unbounded
        with client.websocket_connect(f"/sessions/{session_id}/stream") as ws:
            ws.send_json({"op": "start"})
            frames = []
            while len(_nodes(frames)) < 3:
                frames.append(ws.receive_json())
            last_seq = frames[-1]["seq"]

        session = _session(client, session_id)
        assert _wait_state(client, session_id, "paused") == "paused", \
            "disconnect left the session running headless"
        # The pump kept draining while nobody was listening: the pause verdict made it
        # into the ring, and nothing was left stuck in the actor's bounded queue.
        assert session.buffer[-1].to_wire()["type"] == "state"
        assert session.buffer[-1].state == "paused"
        assert _until(lambda: session.actor.events.qsize() == 0)
        assert session.last_seq > last_seq
        paused_at = session.last_seq                  # frozen: the session is paused

        with client.websocket_connect(
                f"/sessions/{session_id}/stream?since_seq={last_seq}") as ws:
            replay = [ws.receive_json() for _ in range(paused_at - last_seq)]
            assert [frame["seq"] for frame in replay] == \
                list(range(last_seq + 1, paused_at + 1)), "replay has a gap"
            assert replay[-1]["type"] == "state" and replay[-1]["state"] == "paused"
            ws.send_json({"op": "start"})                  # still live after replay
            resumed = _recv(ws, lambda f: f["type"] == "node" and f["seq"] > paused_at)
            assert resumed["node"]["step_index"] >= 3

        assert _wait_state(client, session_id, "paused") == "paused"


def test_policy2_stale_since_seq_gets_resync(client: TestClient):
    """Breaking this: replaying a range the ring no longer holds (silent gap)."""
    with _deadline():
        session_id = _create(client, max_tokens=None)["session_id"]
        for _ in range(300):                        # tree+telemetry: two events each
            assert client.get(f"/sessions/{session_id}/tree").status_code == 200
        session = _session(client, session_id)
        assert _until(lambda: session.actor.events.qsize() == 0)   # all emitted events drained
        assert session.last_seq > BUFFER_MAXLEN
        assert session.buffer[0].seq > 1, "the ring did not wrap; resync untested"

        with client.websocket_connect(
                f"/sessions/{session_id}/stream?since_seq=0") as ws:
            frame = ws.receive_json()
            assert frame["type"] == "resync"
            assert frame["reason"] == "buffer_miss"
            # The ring only ever moves forward, so compare against its state now.
            assert frame["oldest_seq"] == session.buffer[0].seq
            assert frame["oldest_seq"] > 1
        assert client.get(f"/sessions/{session_id}/tree").status_code == 200


# -- policy 3 ----------------------------------------------------------------
def test_delete_while_stream_open_closes_socket_and_thread(client: TestClient):
    with _deadline():
        session_id = _create(client, max_tokens=None)["session_id"]
        ws = client.websocket_connect(f"/sessions/{session_id}/stream")
        ws.__enter__()
        try:
            _recv(ws, lambda f: f["type"] == "node")       # socket is live
            ws.send_json({"op": "start"})
            _recv(ws, lambda f: f["type"] == "node" and f["seq"] > 0)
            assert client.delete(f"/sessions/{session_id}").status_code == 204
            with pytest.raises(WebSocketDisconnect):
                for _ in range(200):
                    ws.receive_json()
        finally:
            ws.__exit__(None, None, None)
        assert client.get(f"/sessions/{session_id}").status_code == 404
        assert not [t for t in threading.enumerate() if t.name == "rewindllm-actor"], \
            "DELETE did not join the actor thread"
