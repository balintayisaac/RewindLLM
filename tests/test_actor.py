"""Actor gate: single-thread ownership, frozen commands/events, real streaming.

``SessionCore`` refuses to run on any thread but its owner, and ``EngineActor`` is
the only thing that binds it. These tests drive the actor through its public
surface and assert the wire form of every event.

The prompt is a fixed list of valid token ids: the actor never re-tokenizes, and
keeping a tokenizer model alive alongside each core's own model would double the
suite's memory for no coverage.
"""
from __future__ import annotations

import asyncio
import gc
import json
import threading
import time
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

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
from engine.kv_manager import KVManager
from engine.llama_bindings import Context, Model, load_libraries
from engine.sampler import SamplerConfig
from engine.tracer import Tracer

PROMPT_IDS = [11, 12, 13, 14, 15, 16]      # valid ids; content is irrelevant here
THREAD_NAME = "rewindllm-actor"


@pytest.fixture(scope="module", autouse=True)
def libs(lib_dir: Path) -> None:
    load_libraries(lib_dir)


@pytest.fixture(autouse=True)
def _reclaim() -> None:
    """Each test loads and frees its own model; hand the memory back promptly."""
    yield
    gc.collect()
    leftovers = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
    assert leftovers == [], f"threads left running: {leftovers}"


def _core(model_path: Path, tmp_path: Path,
          max_tokens: int | None = None) -> SessionCore:
    cfg = SessionConfig(model_path=model_path, n_ctx=512, n_seq_max=4,
                        budget_bytes=64 * 2**20, spill_dir=tmp_path / "spill")
    core = SessionCore(cfg, PROMPT_IDS, SamplerConfig(temperature=0.0))
    core.max_tokens = max_tokens
    return core


async def _next(actor: EngineActor, timeout: float = 20.0):
    return await asyncio.wait_for(actor.events.get(), timeout)


async def _until(actor: EngineActor, stop, timeout: float = 20.0) -> list:
    seen = []
    while True:
        event = await _next(actor, timeout)
        seen.append(event)
        if stop(event):
            return seen


def _run(scenario) -> None:
    asyncio.run(scenario())


def test_begin_emits_root_node(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            events = await _until(actor, lambda e: isinstance(e, NodeEvent))
            node = events[-1].node
            assert node["parent_id"] is None
            assert node["step_index"] == 0
            assert node["kv_blob_id"] is not None
            assert core.state == "running"
            assert core.active_node_id == node["node_id"]
        finally:
            actor.stop()

    _run(scenario)


def test_start_streams_nodes_until_max_tokens(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path, max_tokens=6)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            await _until(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("start"))
            events = await _until(actor, lambda e: isinstance(e, DoneEvent))
            nodes = [e for e in events if isinstance(e, NodeEvent)]
            assert len(nodes) == 5          # begin emitted the root, 1 of 6 already
            assert events[-1].reason == "max_tokens"
            assert core.state == "done"
        finally:
            actor.stop()

    _run(scenario)


def test_pause_between_tokens(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path)          # unbounded: paused by the command
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            await _until(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("start"))
            received = 0
            while received < 2:
                if isinstance(await _next(actor), NodeEvent):
                    received += 1
            while not actor.events.empty():         # drop pre-pause backlog
                if isinstance(actor.events.get_nowait(), NodeEvent):
                    received += 1
            actor.submit(Command("pause"))
            events = await _until(
                actor, lambda e: isinstance(e, StateEvent) and e.state == "paused")
            late = sum(1 for e in events if isinstance(e, NodeEvent))
            print(f"\npause latency: {late} token(s) emitted after pause")
            assert late <= 1, "pause split a token"
            assert core.state == "paused"
        finally:
            actor.stop()

    _run(scenario)


def test_pause_submitted_with_start_takes_effect(model_path: Path,
                                                 tmp_path: Path) -> None:
    """start+pause back to back must stop after at most the in-flight token."""
    async def one_trial() -> tuple[bool, int]:
        core = _core(model_path, tmp_path, max_tokens=1000)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            await _until(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("start"))
            actor.submit(Command("pause"))
            nodes_after = 0
            while True:
                try:
                    event = await asyncio.wait_for(actor.events.get(), 5.0)
                except asyncio.TimeoutError:
                    return False, nodes_after
                if isinstance(event, NodeEvent):
                    nodes_after += 1
                elif isinstance(event, StateEvent) and event.state == "paused":
                    return True, nodes_after
                elif isinstance(event, DoneEvent):
                    return False, nodes_after
        finally:
            actor.stop()

    async def scenario() -> None:
        trials = [await one_trial() for _ in range(10)]
        print(f"\npause race over 10 trials (paused?, nodes after pause): {trials}")
        assert all(paused for paused, _ in trials), f"pause lost: {trials}"
        assert all(nodes <= 1 for _, nodes in trials), f"pause split tokens: {trials}"

    _run(scenario)


def test_step_advances_exactly_one(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            root = (await _until(actor, lambda e: isinstance(e, NodeEvent)))[-1].node
            actor.submit(Command("step"))
            child = (await _until(actor, lambda e: isinstance(e, NodeEvent)))[-1].node
            assert child["parent_id"] == root["node_id"]
            assert child["step_index"] == 1
            actor.submit(Command("tree"))
            tree = (await _until(actor, lambda e: isinstance(e, TreeEvent)))[-1].tree
            assert len(tree["nodes"]) == 2, "more than one node was generated"
        finally:
            actor.stop()

    _run(scenario)


def test_fork_mid_stream_emits_tree_with_two_children(model_path: Path,
                                                      tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            await _until(actor, lambda e: isinstance(e, NodeEvent))
            for _ in range(3):
                actor.submit(Command("step"))
                await _until(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("tree"))
            tree = (await _until(actor, lambda e: isinstance(e, TreeEvent)))[-1].tree
            parent = tree["nodes"][1]                     # it already has a child
            child = tree["nodes"][2]
            forced = next(c["token_id"] for c in parent["candidates"]
                          if c["token_id"] != child["token_id"])
            actor.submit(Command("fork", node_id=parent["node_id"], token_id=forced))
            events = await _until(actor, lambda e: isinstance(e, TreeEvent))
            fork_node = [e for e in events if isinstance(e, NodeEvent)][-1].node
            assert fork_node["forced_token_id"] == forced
            after = events[-1].tree
            kids = [child_id for parent_id, child_id in after["edges"]
                    if parent_id == parent["node_id"]]
            assert len(kids) == 2, f"expected two children, got {kids}"
            assert len(after["nodes"]) == len(tree["nodes"]) + 1
        finally:
            actor.stop()

    _run(scenario)


def test_rewind_then_resume_to_replays_exactly(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            await _until(actor, lambda e: isinstance(e, NodeEvent))
            for _ in range(5):
                actor.submit(Command("step"))
                await _until(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("tree"))
            tree = (await _until(actor, lambda e: isinstance(e, TreeEvent)))[-1].tree
            target, original_child = tree["nodes"][3], tree["nodes"][4]

            actor.submit(Command("rewind", node_id=target["node_id"]))
            state = (await _until(actor, lambda e: isinstance(e, StateEvent)))[-1]
            assert state.state == "paused" and state.active_node_id == target["node_id"]

            actor.submit(Command("resume_to", node_id=target["node_id"]))
            replayed = (await _until(actor, lambda e: isinstance(e, NodeEvent)))[-1].node
            assert replayed["token_id"] == original_child["token_id"], \
                "the resumption did not replay the original next token"
            assert replayed["parent_id"] == target["node_id"]
            assert replayed["node_id"] != original_child["node_id"]
            assert core.state == "running"
        finally:
            actor.stop()

    _run(scenario)


def test_stop_joins_thread_and_is_idempotent(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        actor.submit(Command("begin"))
        await _until(actor, lambda e: isinstance(e, NodeEvent))
        actor.stop()
        assert not [t for t in threading.enumerate() if t.name == THREAD_NAME]
        actor.stop()                                    # idempotent
        with pytest.raises(RuntimeError, match="closed"):
            core.begin()                                # core.close() ran on the worker

    _run(scenario)


def test_submit_after_stop_raises(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        actor.stop()
        with pytest.raises(RuntimeError, match="stopped"):
            actor.submit(Command("tree"))

    _run(scenario)


def test_core_rejects_a_foreign_thread(model_path: Path, tmp_path: Path) -> None:
    core = _core(model_path, tmp_path)
    with pytest.raises(RuntimeError, match="bind_thread"):
        core.begin()                                    # not bound yet

    async def scenario() -> None:
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            await _until(actor, lambda e: isinstance(e, NodeEvent))
            with pytest.raises(RuntimeError, match="owned by thread"):
                core.step()                             # this is the test thread
        finally:
            actor.stop()

    _run(scenario)


def test_actor_exposes_no_engine_object(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop())
        engine_types = (SessionCore, Model, Context, KVManager, Tracer)
        leaks = [name for name in dir(actor)
                 if not name.startswith("_")
                 and isinstance(getattr(actor, name, None), engine_types)]
        assert leaks == [], f"public attributes exposing an engine object: {leaks}"
        assert isinstance(actor._core, SessionCore)     # private, on purpose
        actor.stop()                                    # never started: no-op
        core.close()                                    # not bound: allowed, closes

    _run(scenario)


def test_worker_survives_a_bad_command(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("bogus"))              # type: ignore[arg-type]
            error = (await _until(actor, lambda e: isinstance(e, ErrorEvent)))[-1]
            assert error.kind == "ValueError" and "unknown op" in error.message
            actor.submit(Command("tree"))
            await _until(actor, lambda e: isinstance(e, TreeEvent))
            assert actor._thread.is_alive(), "the worker died with the bad command"
        finally:
            actor.stop()

    _run(scenario)


def test_unrecoverable_decode_failure_ends_in_error(model_path: Path,
                                                    tmp_path: Path) -> None:
    """A capacity overflow mid-stream must end the session, not loop forever."""
    async def scenario() -> None:
        cfg = SessionConfig(model_path=model_path, n_ctx=64, n_seq_max=4,
                            budget_bytes=64 * 2**20, spill_dir=tmp_path / "spill")
        core = SessionCore(cfg, PROMPT_IDS, SamplerConfig(temperature=0.0))
        core.max_tokens = 1000
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            await _until(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("start"))
            events = await _until(actor, lambda e: isinstance(e, DoneEvent), timeout=30.0)
            errors = [e for e in events if isinstance(e, ErrorEvent)]
            dones = [e for e in events if isinstance(e, DoneEvent)]
            print(f"\nfailure: {errors[-1].message!r}")
            assert len(dones) == 1 and dones[0].reason == "error"
            assert errors and "capacity" in errors[-1].message
            assert core.state == "error"
            actor.submit(Command("step"))
            error = (await _until(actor, lambda e: isinstance(e, ErrorEvent)))[-1]
            assert "'error'" in error.message, error.message
            assert core.state == "error"
        finally:
            actor.stop()

    _run(scenario)


def test_event_queue_bounds_memory(model_path: Path, tmp_path: Path) -> None:
    """With no consumer the queue stops at its bound and the worker waits."""
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop(), event_maxsize=8)
        actor.start()
        try:
            actor.submit(Command("begin"))
            await _until(actor, lambda e: isinstance(e, NodeEvent))
            for _ in range(20):
                actor.submit(Command("tree"))
            for _ in range(500):
                if actor.events.qsize() == 8:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)
            assert actor.events.qsize() == 8, actor.events.qsize()
            assert actor._thread.is_alive(), "the worker died instead of waiting"
            counts: dict[str, int] = {}
            while counts.get("tree", 0) < 20 or counts.get("telemetry", 0) < 20:
                event = await asyncio.wait_for(actor.events.get(), 10.0)
                kind = event.to_wire()["type"]
                counts[kind] = counts.get(kind, 0) + 1
                assert actor.events.qsize() <= 8, "the bound was exceeded while draining"
            print(f"\nevent queue: bound=8, delivered {counts}")
            assert counts["tree"] == 20 and counts["telemetry"] == 20
        finally:
            actor.stop()

    _run(scenario)


def test_stop_drains_a_full_event_queue(model_path: Path, tmp_path: Path) -> None:
    """A dead consumer must never hang stop(): drain, discard, join."""
    async def scenario() -> None:
        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop(), event_maxsize=8)
        actor.start()
        actor.submit(Command("begin"))
        await _until(actor, lambda e: isinstance(e, NodeEvent))
        for _ in range(12):
            actor.submit(Command("tree"))
        for _ in range(500):
            if actor.events.qsize() == 8:
                break
            await asyncio.sleep(0.01)
        assert actor.events.qsize() == 8
        started = time.perf_counter()
        actor.stop(timeout=5.0)
        elapsed = time.perf_counter() - started
        print(f"\nstop with a full event queue: {elapsed * 1e3:.0f} ms, "
              f"discarded={actor.events_discarded}")
        assert elapsed < 5.0
        assert actor.events_discarded >= 1
        assert not [t for t in threading.enumerate() if t.name == THREAD_NAME]

    _run(scenario)


def test_submit_raises_when_command_queue_is_full(model_path: Path,
                                                  tmp_path: Path) -> None:
    core = _core(model_path, tmp_path)
    loop = asyncio.new_event_loop()
    try:
        actor = EngineActor(core, loop, command_maxsize=1)
        actor.submit(Command("tree"))
        with pytest.raises(RuntimeError, match="command queue is full"):
            actor.submit(Command("tree"))
        actor.stop()                            # not started: drains and returns
    finally:
        loop.close()
        core.close()
    assert not [t for t in threading.enumerate() if t.name == THREAD_NAME]


def test_transition_table(model_path: Path, tmp_path: Path) -> None:
    """Drive the core directly through every cell of the documented table."""
    core = _core(model_path, tmp_path, max_tokens=3)
    core.bind_thread()
    try:
        assert core.state == "new"
        with pytest.raises(RuntimeError, match="state 'running'"):
            core.step()
        with pytest.raises(RuntimeError, match="not allowed"):
            core.fork("nope", 1)
        with pytest.raises(KeyError):
            core.rewind("nope")                 # no nodes yet

        root = core.begin().node
        assert core.state == "running"
        with pytest.raises(RuntimeError, match="begin"):
            core.begin()
        child = core.step().node
        assert child["parent_id"] == root["node_id"]
        core.step()                              # max_tokens=3 reached
        assert core.state == "done" and core.done_reason == "max_tokens"
        with pytest.raises(RuntimeError, match="state 'running'"):
            core.step()

        forked = core.fork(root["node_id"], root["candidates"][1]["token_id"])
        assert forked.node["parent_id"] == root["node_id"]     # fork is legal after done
        state = core.rewind(root["node_id"])
        assert state.state == "paused"                          # rewind too
        with pytest.raises(RuntimeError, match="state 'running'"):
            core.step()                             # step is only legal in running
        resumed = core.resume_to(root["node_id"])
        assert core.state == "running" and resumed.node["parent_id"] == root["node_id"]

        core.fail("boom")
        assert core.state == "error" and core.done_reason == "boom"
        for call in (lambda: core.step(), lambda: core.fork("n", 1),
                     lambda: core.rewind("n"), lambda: core.resume_to("n")):
            with pytest.raises(RuntimeError, match="error"):
                call()
    finally:
        core.close()


def test_start_rejects_a_prebound_core(model_path: Path, tmp_path: Path) -> None:
    core = _core(model_path, tmp_path)
    core.bind_thread()
    loop = asyncio.new_event_loop()
    try:
        actor = EngineActor(core, loop)
        with pytest.raises(RuntimeError, match="bound or closed"):
            actor.start()
        assert actor._thread is None
    finally:
        loop.close()
        core.close()

    closed = _core(model_path, tmp_path)
    closed.close()                              # unbound close is allowed
    loop2 = asyncio.new_event_loop()
    try:
        actor2 = EngineActor(closed, loop2)
        with pytest.raises(RuntimeError, match="bound or closed"):
            actor2.start()
    finally:
        loop2.close()


def test_event_seq_is_monotonic(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        core = _core(model_path, tmp_path, max_tokens=4)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            seen: list = []
            actor.submit(Command("begin"))
            seen += await _until(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("start"))
            seen += await _until(actor, lambda e: isinstance(e, DoneEvent))
            actor.submit(Command("tree"))
            seen += await _until(actor, lambda e: isinstance(e, TreeEvent))
            seen += await _until(actor, lambda e: isinstance(e, TelemetryEvent))
            seqs = [event.seq for event in seen]
            print(f"\nevent seq range: {seqs[0]}..{seqs[-1]} ({len(seqs)} events)")
            assert seqs == list(range(len(seqs))), seqs
            for event in seen:
                assert event.to_wire()["seq"] == event.seq
        finally:
            actor.stop()

    _run(scenario)


def test_events_are_frozen_and_json_native(model_path: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        collected: list = []

        async def take(actor, predicate) -> object:
            events = await _until(actor, predicate)
            collected.extend(events)
            return events[-1]

        core = _core(model_path, tmp_path)
        actor = EngineActor(core, asyncio.get_running_loop())
        actor.start()
        try:
            actor.submit(Command("begin"))
            await take(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("step"))
            await take(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("pause"))
            await take(actor, lambda e: isinstance(e, StateEvent) and e.state == "paused")
            node_id = core.active_node_id
            actor.submit(Command("rewind", node_id=node_id))
            await take(actor, lambda e: isinstance(e, StateEvent))
            actor.submit(Command("resume_to", node_id=node_id))
            await take(actor, lambda e: isinstance(e, NodeEvent))
            actor.submit(Command("tree"))
            tree = (await take(actor, lambda e: isinstance(e, TreeEvent))).tree
            telemetry = await take(actor, lambda e: isinstance(e, TelemetryEvent))
            assert telemetry.snapshot_count >= 1
            target = tree["nodes"][0]
            forced = target["candidates"][1]["token_id"]
            actor.submit(Command("fork", node_id=target["node_id"], token_id=forced))
            await take(actor, lambda e: isinstance(e, TreeEvent))
            path = tmp_path / "trace.json"
            actor.submit(Command("export", path=path))
            export = await take(actor, lambda e: isinstance(e, ExportEvent))
            assert Path(export.path).is_file()
            actor.submit(Command("bogus"))              # type: ignore[arg-type]
            await take(actor, lambda e: isinstance(e, ErrorEvent))
        finally:
            actor.stop()

        done_core = _core(model_path, tmp_path, max_tokens=2)
        done_actor = EngineActor(done_core, asyncio.get_running_loop())
        done_actor.start()
        try:
            done_actor.submit(Command("begin"))
            await take(done_actor, lambda e: isinstance(e, NodeEvent))
            done_actor.submit(Command("start"))
            await take(done_actor, lambda e: isinstance(e, DoneEvent))
        finally:
            done_actor.stop()

        kinds = set()
        for event in collected:
            wire = event.to_wire()
            json.dumps(wire)                            # primitives only
            assert "type" in wire and "seq" in wire
            kinds.add(wire["type"])
        print(f"\nevent types seen: {sorted(kinds)}")
        assert {"node", "state", "tree", "telemetry", "error", "export", "done"} <= kinds
        node_event = next(e for e in collected if isinstance(e, NodeEvent))
        with pytest.raises(FrozenInstanceError):
            node_event.node = {}                        # type: ignore[misc]

    _run(scenario)
