"""Imported traces: read-only replay and branch diff over HTTP, with no model loaded.

These tests start the app against a model path that does not exist. If any of these
endpoints touched the model, the server would have to load 644 MiB of weights to serve
a trace someone sent you — so a missing model is the fixture, not an inconvenience.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

from fastapi.testclient import TestClient

from engine.export import SCHEMA
from server.app import MAX_TRACE_BYTES, MAX_TRACES, create_app

CFG = {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "seed": 0}


def _node(node_id: str, parent: str | None, step_index: int, pos: int,
          token_id: int, token_text: str, *, forced: int | None = None,
          rng_state: int = (1 << 127) + 12_345) -> dict:
    text_bytes = token_text.encode()
    return {
        "node_id": node_id, "parent_id": parent, "step_index": step_index,
        "pos": pos, "token_id": token_id, "token_text": token_text,
        "token_bytes": base64.b64encode(text_bytes).decode("ascii"),
        "logit": 18.0, "prob": 0.5, "logprob": -0.69,
        "candidates": [{"token_id": token_id, "text": token_text, "logit": 18.0,
                        "prob": 0.5, "logprob": -0.69, "rank": 0}],
        "entropy": 3.0,
        "rng_state": {"bit_generator": "PCG64", "state": rng_state,
                      "inc": (1 << 100) + 7, "has_uint32": 0, "uinteger": 0},
        "cfg": dict(CFG), "kv_blob_id": f"0.0.r1:{pos}",
        "created_ms": 1797329783036.0 + pos, "forced_token_id": forced,
    }


def _trace() -> dict:
    """Root with two children: a sampled sibling and a forced sibling."""
    root = _node("n0001", None, 0, 4, 198, "\n")
    sampled = _node("n0002", "n0001", 1, 5, 271, " a", rng_state=(1 << 127) + 1)
    forced = _node("n0003", "n0001", 1, 5, 77, " b", forced=77,
                   rng_state=(1 << 127) + 2)
    return {"schema": SCHEMA, "session_id": "session-abc123",
            "prompt_tokens": [11, 12, 13, 14],
            "nodes": [root, sampled, forced],
            "edges": sorted([["n0001", "n0002"], ["n0001", "n0003"]]),
            "active_node_id": "n0003"}


def _client(tmp_path: Path) -> TestClient:
    app = create_app(model_path=tmp_path / "missing-model.gguf", max_sessions=1,
                     spill_dir=tmp_path / "spill")
    return TestClient(app)


def test_imported_trace_replays_without_a_model(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        created = client.post("/traces", content=json.dumps(_trace()))
        assert created.status_code == 201, created.text
        body = created.json()
        assert body["nodes"] == 3 and sorted(body["tips"]) == ["n0002", "n0003"]
        trace_id = body["trace_id"]

        listed = client.get("/traces").json()["traces"]
        assert [t["trace_id"] for t in listed] == [trace_id]
        tree = client.get(f"/traces/{trace_id}/tree")
        assert tree.status_code == 200 and tree.json() == _trace()
        assert client.get(f"/traces/{trace_id}").json() == _trace()
        assert client.get("/healthz").json()["traces"] == 1

        # No model: a session cannot be created, and the message says why.
        session = client.post("/sessions", json={"prompt": "hello"})
        assert session.status_code == 503
        assert "missing-model.gguf" in session.json()["detail"]

        assert client.delete(f"/traces/{trace_id}").status_code == 204
        assert client.delete(f"/traces/{trace_id}").status_code == 204   # idempotent
        assert client.get(f"/traces/{trace_id}").status_code == 404
        assert client.get("/traces").json()["traces"] == []


def test_import_rejects_wrong_schema_garbage_and_oversize(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        bad_schema = client.post("/traces", content=json.dumps({**_trace(), "schema": "x/2"}))
        assert bad_schema.status_code == 400
        assert "rewindllm.trace/1" in bad_schema.json()["detail"]
        assert client.post("/traces", content=b"not json").status_code == 400
        empty = client.post("/traces", content=json.dumps({"schema": SCHEMA, "nodes": []}))
        assert empty.status_code == 400
        big = client.post("/traces", content=b" " * (MAX_TRACE_BYTES + 1))
        assert big.status_code == 413
        assert "limit" in big.json()["detail"]


def test_import_keeps_the_newest_traces_and_drops_the_oldest(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        ids = [client.post("/traces", content=json.dumps(_trace())).json()["trace_id"]
               for _ in range(MAX_TRACES + 1)]
        remaining = [t["trace_id"] for t in client.get("/traces").json()["traces"]]
        assert len(remaining) == MAX_TRACES
        assert ids[0] not in remaining and ids[-1] in remaining
        assert client.get(f"/traces/{ids[0]}").status_code == 404


def test_diff_two_branches_reports_the_first_divergence(tmp_path: Path) -> None:
    trace = _trace()
    with _client(tmp_path) as client:
        identical = client.post("/diff", json={"a": trace, "b": trace,
                                               "node_a": "n0002", "node_b": "n0002"})
        assert identical.status_code == 200, identical.text
        body = identical.json()
        assert body["first_divergence"] is None
        assert body["prefix_len"] == len(body["steps"]) == 2
        assert body["logit_deltas"]["max"] == 0.0
        assert body["sampler_changed"] is False

        siblings = client.post("/diff", json={"a": trace, "b": trace,
                                              "node_a": "n0002", "node_b": "n0003"})
        assert siblings.status_code == 200, siblings.text
        diff = siblings.json()
        # The forced token replaces the decision at its PARENT's step, so the two
        # branches already diverge at the root's slot (step 0): 198 sampled vs 77 forced.
        assert diff["prefix_len"] == 0
        first = diff["first_divergence"]
        assert first["step_index"] == 0 and first["kind"] == "diverged"
        assert first["token_a"] == 198 and first["token_b"] == 77
        assert [s["kind"] for s in diff["steps"]] == ["diverged", "diverged"]
        assert diff["logit_deltas"]["max"] == 0.0     # same logit in the synthetic nodes


def test_diff_refuses_bad_payloads_and_names_the_problem(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        wrong = client.post("/diff", json={"a": {"schema": "nope", "nodes": []},
                                           "b": _trace()})
        assert wrong.status_code == 400
        missing_node = client.post("/diff", json={"a": _trace(), "b": _trace(),
                                                  "node_a": "n9999", "node_b": "n0001"})
        assert missing_node.status_code == 400
