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
            assert "type" in wire
            kinds.add(wire["type"])
        print(f"\nevent types seen: {sorted(kinds)}")
        assert {"node", "state", "tree", "telemetry", "error", "export", "done"} <= kinds
        node_event = next(e for e in collected if isinstance(e, NodeEvent))
        with pytest.raises(FrozenInstanceError):
            node_event.node = {}                        # type: ignore[misc]

    _run(scenario)
