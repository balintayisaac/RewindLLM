"""Gate 3: the control plane through a real HTTP/websocket stack.

Gate 1 (engine determinism) and Gate 2 (KV/fork correctness) are closed and prove the
engine in-process. This gate proves the *transport*: a remote client drives a session
token by token, pauses it mid-flight, forks from a historical node, and gets an
independent branch back — over uvicorn + `websockets` + `httpx`, not the in-process
``TestClient`` harness of ``tests/test_server.py``.

The load-bearing step is 3: the tokens the socket delivers are compared against a
direct ``SessionCore`` run on the same model, prompt, sampler and geometry. A
serialization or ordering bug changes what the client sees; the engine's own output is
independently known-good. Step 2 also pins ``pos`` to ``len(prompt_tokens) +
step_index`` so a field that is silently swapped (step_index for pos) cannot pass.

Every read is bounded and fails with the frames seen so far. The server runs on a
non-main thread bound to an ephemeral port; teardown asserts no thread and no stray
file survived it.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI

from engine.actor import SessionConfig, SessionCore
from engine.sampler import SamplerConfig
from server.app import create_app

PROMPT = "Once upon a time"
N_CTX = 256
N_SEQ_MAX = 2
CAPACITY = N_CTX // N_SEQ_MAX             # 128 tokens per branch
MAX_TOKENS = 16
GREEDY = {"temperature": 0}
HARNESS_TIMEOUT = 30.0
FRAME_TIMEOUT = 10.0
IDLE_WINDOW = 0.4
PAUSE_TRIALS = 10
ACTOR_THREAD = "rewindllm-actor"


# -- harness -----------------------------------------------------------------
@dataclass
class LiveServer:
    base_url: str
    ws_url: str
    app: FastAPI
    spill: Path
    server: uvicorn.Server
    thread: threading.Thread


@pytest.fixture(scope="module")
def live_server(model_path: Path, tmp_path_factory: pytest.TempPathFactory):
    """A real uvicorn server on its own thread, bound to an ephemeral loopback port."""
    spill = tmp_path_factory.mktemp("gate3-spill")
    app = create_app(model_path=model_path, max_sessions=1, spill_dir=spill)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning",
                            access_log=False, timeout_graceful_shutdown=5)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="gate3-server", daemon=True)
    thread.start()
    deadline = time.monotonic() + HARNESS_TIMEOUT
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise AssertionError("uvicorn never reported started")
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    live = LiveServer(base_url=f"http://127.0.0.1:{port}",
                      ws_url=f"ws://127.0.0.1:{port}", app=app, spill=spill,
                      server=server, thread=thread)
    while True:                                  # bounded: healthz must answer
        try:
            if httpx.get(live.base_url + "/healthz", timeout=2.0).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            raise AssertionError("/healthz never answered")
        time.sleep(0.05)
    try:
        yield live
    finally:
        server.should_exit = True
        thread.join(15)
        leaked = [t.name for t in threading.enumerate() if t.name == ACTOR_THREAD]
        if leaked:                               # keep the interpreter alive to report
            for actor in list(app.state.actors):
                if actor._thread is not None and actor._thread.is_alive():
                    actor.stop(timeout=5.0)
        assert not thread.is_alive(), "the uvicorn thread outlived the module"
        assert leaked == [], f"actor threads outlived the gate: {leaked}"
        leftovers = [t.name for t in threading.enumerate()
                     if t is not threading.main_thread()]
        assert leftovers == [], f"threads after the gate: {leftovers}"


class Frames:
    """Every frame a socket delivered, with a timeout that says what was seen."""

    SEEN_MAX = 60

    def __init__(self, ws: Any, label: str) -> None:
        self.ws = ws
        self.label = label
        self.seen: list[dict] = []

    def _record(self, frame: dict) -> dict:
        self.seen.append(frame)
        if len(self.seen) > self.SEEN_MAX:      # a bounded log; the tail is what matters
            del self.seen[0]
        return frame

    async def recv(self, timeout: float = FRAME_TIMEOUT) -> dict:
        try:
            raw = await asyncio.wait_for(self.ws.recv(), timeout)
        except asyncio.TimeoutError:
            raise AssertionError(f"{self.label}: no frame in {timeout:.1f}s; "
                                 f"seen={_brief(self.seen)}") from None
        return self._record(json.loads(raw))

    async def until(self, predicate: Callable[[dict], bool],
                    timeout: float = FRAME_TIMEOUT) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"{self.label}: no matching frame in {timeout:.1f}s; "
                                     f"seen={_brief(self.seen)}")
            frame = await self.recv(remaining)
            if predicate(frame):
                return frame

    async def idle(self, window: float = IDLE_WINDOW) -> list[dict]:
        """Collect frames until the socket is silent for ``window`` seconds."""
        collected: list[dict] = []
        while True:
            try:
                raw = await asyncio.wait_for(self.ws.recv(), window)
            except asyncio.TimeoutError:
                return collected
            frame = self._record(json.loads(raw))
            collected.append(frame)


def _brief(frames: list[dict]) -> str:
    return str([(f.get("type"), f.get("seq"), f.get("state")) for f in frames])


def _stream(live: LiveServer, session_id: str, since: int | None = None) -> str:
    suffix = "" if since is None else f"?since_seq={since}"
    return f"{live.ws_url}/sessions/{session_id}/stream{suffix}"


async def _create(http: httpx.AsyncClient, **overrides) -> str:
    body = {"prompt": PROMPT, "n_ctx": N_CTX, "n_seq_max": N_SEQ_MAX,
            "max_tokens": MAX_TOKENS, "cfg": GREEDY, **overrides}
    response = await http.post("/sessions", json=body)
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


def _chain(tree: dict) -> list[dict]:
    """Root-first node list; fails if the tree is not a single chain."""
    by_id = {node["node_id"]: node for node in tree["nodes"]}
    roots = [node for node in tree["nodes"] if node["parent_id"] is None]
    assert len(roots) == 1, f"expected one root, got {[n['node_id'] for n in roots]}"
    chain, cursor = [roots[0]], roots[0]
    while True:
        children = [node for node in tree["nodes"] if node["parent_id"] == cursor["node_id"]]
        if not children:
            return chain
        assert len(children) == 1, f"branch at {cursor['node_id']}: {len(children)} children"
        cursor = children[0]
        chain.append(cursor)
        assert by_id[cursor["node_id"]] is cursor


# -- the gate ----------------------------------------------------------------
def test_gate3_control_plane(live_server: LiveServer, tmp_path: Path) -> None:
    asyncio.run(_gate(live_server, tmp_path))


def _rewind_tree() -> list[str]:
    root = Path.cwd() / ".rewind"
    if not root.exists():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


async def _gate(live: LiveServer, tmp_path: Path) -> None:
    assert httpx.get(live.base_url + "/healthz", timeout=5).json()["ok"] is True
    # A developer may already have a .rewind/ here from running the server by hand; what
    # this gate forbids is *the gate's* server writing outside the configured spill dir.
    rewind_before = _rewind_tree()
    model = live.app.state.model

    async with httpx.AsyncClient(base_url=live.base_url, timeout=20.0) as http:
        # ---- 1. session creation over HTTP ---------------------------------
        session_id = await _create(http)
        tree = (await http.get(f"/sessions/{session_id}/tree")).json()
        assert len(tree["nodes"]) == 1, tree["nodes"]
        root = tree["nodes"][0]
        assert root["parent_id"] is None and root["step_index"] == 0
        assert root["node_id"] == tree["active_node_id"]
        print(f"\nGATE3 1 create: session={session_id} root={root['node_id']} "
              f"pos={root['pos']} token={root['token_id']}")

        # ---- 3a. the independent engine run (same prompt/config/geometry) ---
        prompt_tokens = model.vocab.tokenize(PROMPT, False)
        direct_core = SessionCore(
            SessionConfig(model_path=live.app.state.settings.model_path, n_ctx=N_CTX,
                          n_seq_max=N_SEQ_MAX, max_tokens=MAX_TOKENS,
                          budget_bytes=live.app.state.settings.budget_bytes,
                          spill_dir=tmp_path / "direct"),
            prompt_tokens, SamplerConfig(**GREEDY), model=model)
        direct_core.bind_thread()
        try:
            direct = [direct_core.begin().node["token_id"]]
            for _ in range(8):
                direct.append(direct_core.step().node["token_id"])
        finally:
            direct_core.close()
        print(f"GATE3 3a direct core tokens: root={direct[0]} then {direct[1:]}")

        # ---- 2. step-by-step over the socket -------------------------------
        async with websockets.connect(_stream(live, session_id, -1)) as ws:
            steps = Frames(ws, "steps")
            await steps.idle(0.3)          # whatever the server replays on connect
            for _ in range(8):
                await ws.send(json.dumps({"op": "step"}))
                await steps.until(lambda frame: frame["type"] == "node")
            nodes = [f["node"] for f in steps.seen if f["type"] == "node"][-8:]
            assert len(nodes) == 8, len(nodes)
            seqs = [f["seq"] for f in steps.seen if f["type"] == "node"]
            assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs), seqs
            assert [n["step_index"] for n in nodes] == list(range(1, 9))
            for earlier, later in zip(nodes, nodes[1:]):
                assert later["pos"] == earlier["pos"] + 1, (earlier["pos"], later["pos"])
            # pos is the absolute KV position, not the derived ordinal: pin both.
            for node in nodes:
                assert node["pos"] == len(prompt_tokens) + node["step_index"]
            print("GATE3 2 socket nodes: " +
                  str([(n["step_index"], n["pos"], n["token_id"]) for n in nodes]))

            # ---- 3b. cross-check the transport against the engine ----------
            assert [n["token_id"] for n in nodes] == direct[1:], (
                f"socket tokens {[n['token_id'] for n in nodes]} != engine {direct[1:]}")

            # ---- 7. reconnect mid-stream with no gap -----------------------
            await steps.idle(0.3)                       # drain everything queued
            last_seen = steps.seen[-1]["seq"]
            assert (await http.get(f"/sessions/{session_id}/tree")).status_code == 200
            async with websockets.connect(_stream(live, session_id, last_seen)) as ws2:
                replay_frames = Frames(ws2, "replay")
                replayed_tail = await replay_frames.idle(0.4)
                queued_tail = await steps.idle(0.4)
                assert [f["type"] for f in replayed_tail] == ["tree", "telemetry"], \
                    f"the reconnect did not replay the tail: {_brief(replayed_tail)}"
                seqs2 = [f["seq"] for f in replayed_tail]
                assert seqs2 == list(range(last_seen + 1, last_seen + 1 + len(seqs2))), seqs2
                assert seqs2 == [f["seq"] for f in queued_tail], (
                    "the replayed frames are not the ones the live socket got")
                print(f"GATE3 7 replay since_seq={last_seen}: {seqs2} "
                      f"(live socket got the same {[f['seq'] for f in queued_tail]})")

            # The next connection is the last thing this socket is for: close it before
            # the burst, so 500+ events are not also duplicated into its client queue.
            await ws.close()
            # a stale cursor must resync, never replay a gapped stream
            for _ in range(260):                        # tree+telemetry: > 512 events
                assert (await http.get(f"/sessions/{session_id}/tree")).status_code == 200
            async with websockets.connect(_stream(live, session_id, 0)) as ws3:
                first = json.loads(await asyncio.wait_for(ws3.recv(), FRAME_TIMEOUT))
                assert first["type"] == "resync" and first["reason"] == "buffer_miss", first
                print(f"GATE3 7 stale since_seq=0 -> resync oldest_seq={first['oldest_seq']}")

            # ---- 8. orderly teardown ---------------------------------------
            async with websockets.connect(_stream(live, session_id, last_seen)) as ws4:
                assert (await http.delete(f"/sessions/{session_id}")).status_code == 204
                # Frames already queued are delivered before the close, so drain until
                # the socket actually closes — bounded, and it must close.
                drained = 0
                deadline = time.monotonic() + FRAME_TIMEOUT
                while True:
                    remaining = deadline - time.monotonic()
                    assert remaining > 0, \
                        f"the socket stayed open after DELETE ({drained} frames)"
                    try:
                        await asyncio.wait_for(ws4.recv(), remaining)
                    except websockets.exceptions.ConnectionClosed:
                        break
                    drained += 1
            print(f"GATE3 8 DELETE 204, socket closed after draining {drained} frames")

        # ---- 4. mid-stream pause, ten trials -------------------------------
        late_counts = []
        for trial in range(PAUSE_TRIALS):
            late_counts.append(await _pause_trial(http, live, trial))
        assert max(late_counts) <= 1, f"a pause let {max(late_counts)} nodes through"
        print(f"GATE3 4 pause late-node counts over {PAUSE_TRIALS} trials: {late_counts} "
              f"(max {max(late_counts)})")

        # ---- 5/6. fork from a historical node over the socket --------------
        fork_session = await _create(http)
        try:
            async with websockets.connect(_stream(live, fork_session, -1)) as ws:
                fr = Frames(ws, "fork")
                await fr.idle(0.3)
                # Nine decisions made step-by-step (no `start`), so the 16-token budget
                # still has room for the fork, its three continuations and the rewind.
                for _ in range(8):
                    await ws.send(json.dumps({"op": "step"}))
                    await fr.until(lambda frame: frame["type"] == "node")
                await ws.send(json.dumps({"op": "pause"}))
                await fr.until(lambda frame: frame["type"] == "state" and
                               frame["state"] == "paused")

                before = (await http.get(f"/sessions/{fork_session}/tree")).json()
                chain = _chain(before)
                assert len(chain) == 9, [n["node_id"] for n in chain]
                original_by_pos = {n["pos"]: n["token_id"] for n in before["nodes"]}

                # ---- 5. fork from a historical node over the socket --------
                parent_id = "n0003"                     # mid-branch, not root, not tip
                parent = (await http.get(
                    f"/sessions/{fork_session}/nodes/{parent_id}")).json()
                candidates = parent["candidates"]
                chosen = min(candidates, key=lambda c: (c["prob"], c["token_id"]))
                assert chosen["token_id"] != parent["token_id"], "candidate is the node's own"
                assert len(candidates) > 1 and chosen["rank"] == max(c["rank"] for c in candidates)

                await ws.send(json.dumps({"op": "fork", "node_id": parent_id,
                                          "token_id": chosen["token_id"]}))
                # The REST fetches above queued their own tree events; wait for the one
                # that actually shows two children, not the first tree frame that arrives.
                forked = await fr.until(
                    lambda frame: frame["type"] == "tree" and
                    len([n for n in frame["tree"]["nodes"]
                         if n["parent_id"] == parent_id]) == 2)
                after = forked["tree"]
                children = [n for n in after["nodes"] if n["parent_id"] == parent_id]
                assert len(children) == 2, [n["node_id"] for n in children]
                child = next(n for n in children if n["forced_token_id"] is not None)
                assert child["forced_token_id"] == chosen["token_id"]
                assert child["parent_id"] == parent_id
                assert json.dumps(next(n for n in after["nodes"]
                                       if n["node_id"] == parent_id), sort_keys=True) == \
                    json.dumps(parent, sort_keys=True), "the fork changed the parent node"
                print(f"GATE3 5 fork {parent_id} token={chosen['token_id']} "
                      f"(prob={chosen['prob']:.4f}, rank={chosen['rank']}) -> "
                      f"children={[n['node_id'] for n in children]} "
                      f"forced={child['forced_token_id']}")

                # ---- 6b. the fork is a real independent branch -------------
                await ws.send(json.dumps({"op": "resume_to", "node_id": child["node_id"]}))
                resumed = (await fr.until(lambda frame: frame["type"] == "node"))["node"]
                branch = [resumed]
                for _ in range(3):
                    await ws.send(json.dumps({"op": "step"}))
                    branch.append((await fr.until(lambda f: f["type"] == "node"))["node"])
                branch_tokens = [n["token_id"] for n in branch]
                original = [original_by_pos.get(n["pos"]) for n in branch]
                assert None not in original, "the original branch has no node at that position"
                for new_node, old_token in zip(branch[1:], original[1:]):
                    assert new_node["token_id"] != old_token, (new_node["pos"], old_token)
                print(f"GATE3 6b fork branch tokens at pos "
                      f"{[n['pos'] for n in branch]}: {branch_tokens} vs original {original}")

                # ---- 6c. back to the branch we forked from (no third lease) --
                node4 = next(n for n in before["nodes"] if n["node_id"] == "n0004")
                await ws.send(json.dumps({"op": "resume_to", "node_id": node4["node_id"]}))
                replayed = (await fr.until(lambda f: f["type"] == "node"))["node"]
                first = original_by_pos[node4["pos"] + 1]
                assert replayed["token_id"] == first, (
                    f"resume_to gave {replayed['token_id']}, original had {first}")
                await ws.send(json.dumps({"op": "step"}))
                stepped = (await fr.until(lambda f: f["type"] == "node"))["node"]
                second = original_by_pos[node4["pos"] + 2]
                assert stepped["token_id"] == second, (
                    f"step after resume_to gave {stepped['token_id']}, original had {second}")
                print(f"GATE3 6c resume_to {node4['node_id']} + step after the fork -> "
                      f"[{replayed['token_id']}, {stepped['token_id']}] == original "
                      f"[{first}, {second}]")

                # ... and the original history is untouched by the fork branch
                final = (await http.get(f"/sessions/{fork_session}/tree")).json()
                originals = {n["node_id"]: json.dumps(n, sort_keys=True)
                             for n in before["nodes"]}
                assert all(json.dumps(n, sort_keys=True) == originals[n["node_id"]]
                           for n in final["nodes"] if n["node_id"] in originals), \
                    "the fork branch rewrote an original node"
                still_one_chain = [n for n in final["nodes"]
                                   if n["node_id"] in originals]
                assert len(still_one_chain) == 9
                assert not [f for f in fr.seen if f["type"] == "error"], _brief(
                    [f for f in fr.seen if f["type"] == "error"])
                print(f"GATE3 6d all {len(originals)} original nodes byte-identical after "
                      f"the fork branch")
        finally:
            assert (await http.delete(f"/sessions/{fork_session}")).status_code == 204

    # ---- 8. nothing escaped the configured spill dir -----------------------
    assert not list(Path.cwd().glob("*.lz4")), "an .lz4 blob landed in the repo root"
    assert _rewind_tree() == rewind_before, "the server wrote to the default spill dir .rewind"
    assert not list(Path("/tmp/opencode").glob("gate3-export-*")), "an export escaped"
    print(f"GATE3 8 spill dir: {sorted(p.name for p in Path(live.spill).iterdir())}")


async def _pause_trial(http: httpx.AsyncClient, live: LiveServer, index: int) -> int:
    """start, pause after three nodes, and count nodes that slipped past the pause."""
    session_id = await _create(http)
    try:
        async with websockets.connect(_stream(live, session_id, -1)) as ws:
            frames = Frames(ws, f"pause{index}")
            await frames.idle(0.3)                      # the create replay
            await ws.send(json.dumps({"op": "start"}))
            nodes = 0
            while nodes < 3:
                if (await frames.recv())["type"] == "node":
                    nodes += 1
            await ws.send(json.dumps({"op": "pause"}))
            late = 0
            while True:
                frame = await frames.recv()
                if frame["type"] == "node":
                    late += 1
                elif frame["type"] == "state" and frame["state"] == "paused":
                    break
            tail = await frames.idle(IDLE_WINDOW)
            assert all(f["type"] != "node" for f in tail), (
                f"trial {index}: nodes arrived after the paused state: {_brief(tail)}")
            assert all(f["type"] in ("state", "tree", "telemetry") for f in tail), tail
            assert late <= 1, f"trial {index}: pause let {late} nodes through"
            return late
    finally:
        assert (await http.delete(f"/sessions/{session_id}")).status_code == 204


# -- outside audit of the round-9b claims (report, do not fix) ---------------
def test_round9b_claims_from_the_outside(live_server: LiveServer) -> None:
    asyncio.run(_audit(live_server))


async def _audit(live: LiveServer) -> None:
    async with httpx.AsyncClient(base_url=live.base_url, timeout=20.0) as http:
        started = time.monotonic()
        empty = await http.post("/sessions", json={"prompt": "", "n_ctx": N_CTX,
                                                   "n_seq_max": N_SEQ_MAX})
        elapsed = time.monotonic() - started
        assert empty.status_code == 400, empty.text
        assert elapsed < 2.0, f"the empty prompt took {elapsed:.1f}s (a 10 s wait survived)"
        print(f"\nAUDIT empty prompt -> {empty.status_code} in {elapsed:.3f}s: "
              f"{empty.json()['detail']!r}")

        wide = await http.post("/sessions", json={"prompt": PROMPT, "n_ctx": 8193,
                                                  "n_seq_max": N_SEQ_MAX})
        many = await http.post("/sessions", json={"prompt": PROMPT, "n_ctx": N_CTX,
                                                  "n_seq_max": 9})
        strict = await http.post("/sessions", json={"prompt": PROMPT, "bogus": 1})
        assert (wide.status_code, many.status_code, strict.status_code) == (400, 400, 400)
        print(f"AUDIT n_ctx=8193 -> {wide.json()['detail']!r}")
        print(f"AUDIT n_seq_max=9 -> {many.json()['detail']!r}")
        print(f"AUDIT unknown REST field -> {strict.status_code}")

        sentinel = Path("/tmp/opencode/gate3-export-sentinel.json")
        sentinel.unlink(missing_ok=True)
        session_id = await _create(http)
        try:
            async with websockets.connect(_stream(live, session_id, -1)) as ws:
                frames = Frames(ws, "audit")
                await frames.idle(0.3)
                await ws.send(json.dumps({"op": "export"}))
                bare = await frames.until(lambda f: f["type"] == "error")
                assert bare["kind"] == "BadCommand", bare
                print(f"AUDIT ws export -> {bare['kind']}: {bare['message']}")
                await ws.send(json.dumps({"op": "export", "path": str(sentinel)}))
                with_path = await frames.until(
                    lambda f: f["type"] == "error" and "unknown field" in f["message"])
                assert with_path["kind"] == "BadCommand", with_path
                print(f"AUDIT ws export with a path -> {with_path['kind']}: "
                      f"{with_path['message']}")
        finally:
            assert (await http.delete(f"/sessions/{session_id}")).status_code == 204
        assert not sentinel.exists(), "a websocket export wrote a client-named file"
        assert not list(Path("/tmp/opencode").glob("gate3-export-*"))
        print("AUDIT no export file created")

    # the capability rule, from the same process: the budget has no setter
    core = SessionCore(
        SessionConfig(model_path=live.app.state.settings.model_path, n_ctx=64,
                      n_seq_max=2, max_tokens=4,
                      budget_bytes=live.app.state.settings.budget_bytes,
                      spill_dir=Path("/tmp/opencode/gate3-audit")),
        [11, 12], SamplerConfig(temperature=0.0), model=live.app.state.model)
    try:
        with pytest.raises(AttributeError):
            core.max_tokens = 9
        assert core.max_tokens == 4
        print("AUDIT core.max_tokens = 9 -> AttributeError (read-only, config-fixed)")
    finally:
        core.close()
