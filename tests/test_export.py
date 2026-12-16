"""Trace export: the pure JSON/SQLite writers, and one end-to-end server path.

Most of this module needs no model: ``engine.export`` is pure functions over
``SessionTree.to_wire()``, so the round-trip tests build a synthetic trace. The one
end-to-end test drives the real ``POST /sessions/{id}/export`` route with a small
geometry and checks the file with raw SQL.

The acceptance test is equality, not closeness: ``read_sqlite(write_sqlite(wire))`` must
equal the wire (which is exactly what ``write_json`` writes), node for node and
candidate for candidate. If a float could not survive the trip, the storage would be
wrong — the test is not allowed to loosen.
"""
from __future__ import annotations

import base64
import json
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from engine.actor import ExportEvent, SessionConfig, SessionCore
from engine.export import (
    SCHEMA,
    read_meta,
    SCHEMA_VERSION,
    export_payload,
    pack_wide,
    read_sqlite,
    unpack_wide,
    write_json,
    write_sqlite,
)
from engine.sampler import SamplerConfig
from server.app import create_app

CFG = {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "seed": 0}


def _node(node_id: str, parent: str | None, step_index: int, pos: int,
          token_id: int, token_text: str, token_bytes: bytes, candidates: list[dict],
          *, forced: int | None = None, kv: str | None = "0.0.r1:4",
          rng_state: int = (1 << 127) + 12_345) -> dict:
    return {
        "node_id": node_id,
        "parent_id": parent,
        "step_index": step_index,
        "pos": pos,
        "token_id": token_id,
        "token_text": token_text,
        "token_bytes": base64.b64encode(token_bytes).decode("ascii"),
        "logit": 18.867626190185547,
        "prob": 0.5537781005212544,
        "logprob": -0.590991213048009,
        "candidates": candidates,
        "entropy": 3.6506208921823116,
        "rng_state": {"bit_generator": "PCG64", "state": rng_state,
                      "inc": (1 << 100) + 7, "has_uint32": 0, "uinteger": 0},
        "cfg": dict(CFG),
        "kv_blob_id": kv,
        "created_ms": 1797329783036.2725 + pos,
        "forced_token_id": forced,
    }


def _candidate(rank: int, token_id: int) -> dict:
    return {"token_id": token_id, "text": f"tok{rank}\u00e9\n", "logit": 16.5 - rank,
            "prob": 0.08 / (rank + 1), "logprob": -2.5 - rank, "rank": rank}


def synthetic_wire() -> dict:
    """Three nodes: a root with ten candidates, a block with none, a forced child."""
    root = _node("n0001", None, 0, 4, 198, "\n", b"\n",
                 [_candidate(rank, 200 + rank) for rank in range(10)])
    child = _node("n0002", "n0001", 1, 5, 271, "\n\n", b"\n\n", [], kv=None)
    forced = _node("n0003", "n0001", 1, 5, 77, "\u00e9", "\u00e9".encode(),
                   [_candidate(0, 77)], forced=77, kv="1.0.r2:5",
                   rng_state=(1 << 126) + 999)
    return {"session_id": "session-abc123",
            "prompt_tokens": [11, 12, 13, 14],
            "nodes": [root, child, forced],
            "edges": sorted([["n0001", "n0002"], ["n0001", "n0003"]]),
            "active_node_id": "n0003"}


# -- JSON ---------------------------------------------------------------------
def test_json_is_the_wire_plus_the_schema_key(tmp_path: Path) -> None:
    wire = synthetic_wire()
    path = tmp_path / "trace.json"
    written = write_json(wire, path)
    assert written == path.stat().st_size
    # without meta the output is byte-identical to the pinned shape (a caller that
    # records nothing gets the same bytes as before the meta block existed)
    assert json.dumps(export_payload(wire), indent=2, ensure_ascii=False) == \
        path.read_text(encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8")) == export_payload(wire)
    # "byte-comparable to to_wire()": every node dict is unchanged, only schema is new
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert list(loaded)[0] == "schema" and loaded["schema"] == SCHEMA
    assert loaded["nodes"] == wire["nodes"]
    assert loaded["edges"] == wire["edges"]
    assert loaded["prompt_tokens"] == wire["prompt_tokens"]
    assert export_payload(export_payload(wire)) == export_payload(wire)


def test_json_meta_sits_after_the_schema_and_carries_the_fingerprint(
        tmp_path: Path) -> None:
    wire = synthetic_wire()
    path = tmp_path / "meta.json"
    write_json(wire, path, meta={"model_desc": "qwen2 1B Q8_0", "fingerprint": "abc123"})
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert list(loaded)[:2] == ["schema", "meta"]
    assert loaded["meta"]["fingerprint"] == "abc123"
    assert loaded["schema"] == SCHEMA and loaded["nodes"] == wire["nodes"]
    assert read_meta(path) == {"model_desc": "qwen2 1B Q8_0", "fingerprint": "abc123"}
    db = tmp_path / "meta.sqlite"
    write_sqlite(wire, db, meta={"model_desc": "qwen2 1B Q8_0", "fingerprint": "abc123"})
    assert read_meta(db)["fingerprint"] == "abc123"


# -- SQLite -------------------------------------------------------------------
def test_sqlite_round_trips_the_wire_exactly(tmp_path: Path) -> None:
    wire = synthetic_wire()
    path = tmp_path / "trace.sqlite"
    rows = write_sqlite(wire, path, meta={"model_desc": "qwen2 1B Q8_0",
                                          "fingerprint": "deadbeef"})
    assert rows == {"session": 1, "node": 3, "candidate": 11, "sampler": 3, "rng": 3,
                    "meta": 5}, rows
    assert read_sqlite(path) == export_payload(wire)
    # order is part of the contract: nodes in insertion order, candidates by rank
    assert [n["node_id"] for n in read_sqlite(path)["nodes"]] == ["n0001", "n0002",
                                                                  "n0003"]
    assert [c["rank"] for c in read_sqlite(path)["nodes"][0]["candidates"]] == \
        list(range(10))
    assert read_sqlite(path)["nodes"][0]["token_bytes"] == \
        wire["nodes"][0]["token_bytes"]


def test_sqlite_keeps_128_bit_rng_words_and_raw_bytes(tmp_path: Path) -> None:
    wire = synthetic_wire()
    path = tmp_path / "rng.sqlite"
    write_sqlite(wire, path)
    for node in wire["nodes"]:
        state, inc = node["rng_state"]["state"], node["rng_state"]["inc"]
        assert state > (1 << 64) and inc > (1 << 64)      # would not fit a signed i64
        assert unpack_wide(pack_wide(state)) == state
        assert pack_wide(state).count(":") == 1
    conn = sqlite3.connect(path)
    try:
        state_text, inc_text = conn.execute(
            "SELECT state, inc FROM rng WHERE node_id = 'n0001'").fetchone()
        blob = conn.execute("SELECT token_bytes FROM node WHERE node_id = 'n0001'"
                            ).fetchone()[0]
    finally:
        conn.close()
    assert state_text == pack_wide(wire["nodes"][0]["rng_state"]["state"])
    assert inc_text == pack_wide(wire["nodes"][0]["rng_state"]["inc"])
    assert blob == base64.b64decode(wire["nodes"][0]["token_bytes"]) == b"\n"


def test_sqlite_schema_is_pinned(tmp_path: Path) -> None:
    path = tmp_path / "schema.sqlite"
    write_sqlite(synthetic_wire(), path)
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 1
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert tables == {"session", "node", "candidate", "sampler", "rng", "meta"}
        columns = [row[1] for row in conn.execute("PRAGMA table_info(node)")]
        assert columns == ["node_id", "parent_id", "step_index", "pos", "token_id",
                           "token_text", "token_bytes", "logit", "prob", "logprob",
                           "entropy", "forced_token_id", "kv_blob_id", "created_ms"]
        indexes = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert "node_parent" in indexes
        assert conn.execute("SELECT created_ms FROM session").fetchone()[0] is None
        assert conn.execute("SELECT node_count FROM session").fetchone()[0] == 3
        meta = dict(conn.execute("SELECT key, value FROM meta"))
        assert meta["schema"] == SCHEMA and "exported_at" in meta
        assert meta["active_node_id"] == json.dumps("n0003")
        # NULL, not "": the wire has no blob for n0002 and no forced token on the root
        assert conn.execute("SELECT kv_blob_id FROM node WHERE node_id = 'n0002'"
                            ).fetchone()[0] is None
        assert conn.execute("SELECT forced_token_id FROM node WHERE node_id = 'n0001'"
                            ).fetchone()[0] is None
    finally:
        conn.close()


def test_sqlite_refuses_an_unknown_version(tmp_path: Path) -> None:
    path = tmp_path / "future.sqlite"
    write_sqlite(synthetic_wire(), path)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA user_version = 99")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(ValueError, match="schema version 99"):
        read_sqlite(path)


def test_five_hundred_nodes_write_in_well_under_a_second(tmp_path: Path) -> None:
    nodes = []
    for index in range(500):
        parent = None if index == 0 else f"n{index:04d}"
        nodes.append(_node(f"n{index + 1:04d}", parent, index, 4 + index, 200 + index,
                           "tok", b"tok", [_candidate(rank, 300 + rank)
                                           for rank in range(10)]))
    wire = {"session_id": "big", "prompt_tokens": [1, 2, 3, 4], "nodes": nodes,
            "edges": [[f"n{i:04d}", f"n{i + 1:04d}"] for i in range(1, 500)],
            "active_node_id": "n0500"}
    path = tmp_path / "big.sqlite"
    started = time.perf_counter()
    rows = write_sqlite(wire, path)
    elapsed = time.perf_counter() - started
    print(f"\nEXPORT 500 nodes: {elapsed * 1000:.1f} ms, {path.stat().st_size:,} B, "
          f"{rows['candidate']} candidate rows")
    assert rows["node"] == 500 and rows["candidate"] == 5000
    assert elapsed < 1.0, f"500 nodes took {elapsed:.2f}s"
    assert read_sqlite(path) == export_payload(wire)


def test_export_event_reports_rows() -> None:
    event = ExportEvent(path="/tmp/x.sqlite", format="sqlite", rows={"node": 5})
    assert event.to_wire() == {"type": "export", "path": "/tmp/x.sqlite",
                               "format": "sqlite", "rows": {"node": 5}, "seq": 0}


# -- end to end through the server --------------------------------------------
def test_server_export_writes_a_queryable_trace(model_path: Path,
                                                tmp_path: Path) -> None:
    """Four steps, then POST /export: 5 nodes x 10 candidates, queryable by pos."""
    app = create_app(model_path=model_path, max_sessions=1,
                     spill_dir=tmp_path / "spill")
    with TestClient(app) as client:
        response = client.post("/sessions", json={
            "prompt": "Once upon a time", "n_ctx": 128, "n_seq_max": 2,
            "max_tokens": 8, "cfg": {"temperature": 0}})
        assert response.status_code == 201, response.text
        session_id = response.json()["session_id"]
        try:
            with client.websocket_connect(
                    f"/sessions/{session_id}/stream?since_seq=-1") as ws:
                ws.receive_json()                          # replayed root
                for _ in range(4):
                    ws.send_json({"op": "step"})
                    while ws.receive_json()["type"] != "node":
                        pass
            tree = client.get(f"/sessions/{session_id}/tree").json()
            assert len(tree["nodes"]) == 5

            exported = client.post(f"/sessions/{session_id}/export",
                                   json={"format": "sqlite"})
            assert exported.status_code == 200, exported.text
            body = exported.json()
            path = Path(body["path"])
            assert path.exists() and body["format"] == "sqlite"
            assert body["bytes"] == path.stat().st_size > 0
            assert body["rows"]["node"] == 5
            # the engine caps candidates at 10 per node (tracer._decide), not at top_k
            assert body["rows"]["candidate"] == 50, body["rows"]
            assert body["rows"]["session"] == 1 and body["rows"]["rng"] == 5

            conn = sqlite3.connect(path)
            try:
                assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
                root = tree["nodes"][0]
                stored = conn.execute("SELECT token_id FROM node WHERE pos = ?",
                                      (root["pos"],)).fetchone()[0]
                assert stored == root["token_id"]
                assert conn.execute(
                    "SELECT COUNT(*) FROM candidate WHERE node_id = ?",
                    (root["node_id"],)).fetchone()[0] == 10
            finally:
                conn.close()
            assert read_sqlite(path)["nodes"] == tree["nodes"]
            # the trace names the tree (the engine's id), not the server's handle
            assert read_sqlite(path)["session_id"] == tree["session_id"]

            as_json = client.post(f"/sessions/{session_id}/export",
                                  json={"format": "json"}).json()
            assert as_json["rows"] == {"node": 5, "candidate": 50, "edge": 4}
            dumped = json.loads(Path(as_json["path"]).read_text(encoding="utf-8"))
            assert dumped["schema"] == SCHEMA and dumped["nodes"] == tree["nodes"]
        finally:
            assert client.delete(f"/sessions/{session_id}").status_code == 204

        # the suffix rule lives in SessionCore.export: an unsupported name raises
        core = SessionCore(
            SessionConfig(model_path=model_path, n_ctx=64, n_seq_max=2,
                          budget_bytes=8 * 2**20, spill_dir=tmp_path / "direct"),
            [11, 12, 13], SamplerConfig(temperature=0.0), model=app.state.model)
        core.bind_thread()
        try:
            core.export(tmp_path / "core.json")
            core.export(tmp_path / "core.sqlite")
            with pytest.raises(ValueError, match="unsupported export suffix"):
                core.export(tmp_path / "core.txt")
        finally:
            core.close()
