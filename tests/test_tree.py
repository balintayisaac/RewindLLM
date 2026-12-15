"""Session tree unit tests — pure data, no model, no engine handle.

These run without loading a model: the tree stores only frozen records and
primitives, and the fork is a free function in ``engine/tree.py``.
"""
from __future__ import annotations

import base64
import json
import math
from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from engine.kv_manager import KVManager
from engine.llama_bindings import Context
from engine.sampler import Candidate, SamplerConfig
from engine.tracer import RngState, StepResult, Tracer
from engine.tree import SessionTree, TokenNode

GREEDY = SamplerConfig(temperature=0.0)


def _result(token_id: int = 1, pos: int = 0) -> StepResult:
    piece = f"tok{token_id}".encode()
    candidate = Candidate(token_id=token_id, text=piece.decode(), logit=1.5, prob=0.5,
                          logprob=math.log(0.5), rank=0)
    return StepResult(
        token_id=token_id, token_text=piece.decode(), token_bytes=piece, pos=pos,
        logit=1.5, prob=0.5, logprob=math.log(0.5), candidates=(candidate,),
        entropy=0.25, rng_state=RngState("PCG64", 12345 + token_id, 67890),
        cfg=GREEDY)


def _tree() -> SessionTree:
    return SessionTree("session-1", [11, 12, 13])


def test_path_to_root() -> None:
    tree = _tree()
    root = tree.add_node(None, _result(1, 3), "0.0.r1:2")
    child = tree.add_node(root.node_id, _result(2, 4), "0.0.r2:3")
    grand = tree.add_node(child.node_id, _result(3, 5), None)
    path = tree.path_to(grand.node_id)
    assert [n.node_id for n in path] == [root.node_id, child.node_id, grand.node_id]
    assert [n.step_index for n in path] == [0, 1, 2]
    assert len(tree) == 3


def test_two_children_of_one_parent() -> None:
    tree = _tree()
    root = tree.add_node(None, _result(1, 3), None)
    left = tree.add_node(root.node_id, _result(2, 4), None)
    right = tree.add_node(root.node_id, _result(3, 4), None)
    assert left.parent_id == right.parent_id == root.node_id
    assert left.step_index == right.step_index == root.step_index + 1
    assert left.token_id != right.token_id
    assert tree.children(root.node_id) == [left.node_id, right.node_id]
    assert left is not right


def test_fork_from_same_node_is_not_a_cycle() -> None:
    tree = _tree()
    root = tree.add_node(None, _result(1, 3), None)
    branches = [tree.add_node(root.node_id, _result(i, 4), None) for i in (2, 3, 4)]
    for branch in branches:
        path = tree.path_to(branch.node_id)
        assert path[0] is root and path[-1] is branch
        assert len({n.node_id for n in path}) == len(path), "node repeated in path"
    assert len(tree) == 4


def test_to_wire_shape() -> None:
    tree = _tree()
    root = tree.add_node(None, _result(1, 3), "0.0.r1:2")
    tree.add_node(root.node_id, _result(2, 4), None)
    tree.set_active(root.node_id)
    wire = tree.to_wire()
    assert set(wire) == {"session_id", "prompt_tokens", "nodes", "edges",
                         "active_node_id"}
    assert wire["session_id"] == "session-1" and wire["prompt_tokens"] == [11, 12, 13]
    assert wire["active_node_id"] == root.node_id
    assert wire["edges"] == sorted(wire["edges"]) == [[root.node_id, "n0002"]]

    def walk(value) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        else:
            assert isinstance(value, (str, int, float, bool, type(None))), type(value)

    walk(wire)
    encoded = json.dumps(wire)
    assert "KVBlob" not in encoded and "ndarray" not in encoded
    node = wire["nodes"][0]
    assert base64.b64decode(node["token_bytes"]).decode() == node["token_text"]
    assert all(isinstance(c, dict) for c in node["candidates"])
    assert isinstance(node["rng_state"], dict) and isinstance(node["cfg"], dict)


def test_ids_are_monotonic_and_never_reused() -> None:
    tree = _tree()
    roots = [tree.add_node(None, _result(i, i), None) for i in range(1, 4)]
    child = tree.add_node(roots[1].node_id, _result(4, 4), None)
    assert [n.node_id for n in roots] == ["n0001", "n0002", "n0003"]
    assert child.node_id == "n0004"
    assert len({n["node_id"] for n in tree.to_wire()["nodes"]}) == 4
    assert len(tree) == 4


def test_node_is_frozen() -> None:
    node = _tree().add_node(None, _result(1, 3), None)
    assert isinstance(node, TokenNode)
    with pytest.raises(FrozenInstanceError):
        node.token_id = 9                       # type: ignore[misc]
    assert replace(node, token_id=9).token_id == 9   # frozen, still copyable


def test_step_index_derived_from_parent() -> None:
    tree = _tree()
    node = tree.add_node(None, _result(1, 3), None)
    for expected in (1, 2, 3):
        node = tree.add_node(node.node_id, _result(expected, 3 + expected), None)
        assert node.step_index == expected
    sibling = tree.add_node(node.parent_id, _result(9, 6), None)
    assert sibling.step_index == node.step_index


def test_kv_blob_id_none_is_allowed_and_survives_wire() -> None:
    tree = _tree()
    node = tree.add_node(None, _result(1, 3), None)
    assert node.kv_blob_id is None and tree.get(node.node_id).kv_blob_id is None
    wire_node = tree.to_wire()["nodes"][0]
    assert wire_node["kv_blob_id"] is None
    assert '"kv_blob_id": null' in json.dumps(tree.to_wire())


def test_forced_token_survives_wire() -> None:
    tree = _tree()
    root = tree.add_node(None, _result(1, 3), None)
    forked = tree.add_node(root.node_id, _result(2, 4), "b1", forced_token_id=7)
    plain = tree.add_node(root.node_id, _result(3, 4), None)
    wire = json.loads(json.dumps(tree.to_wire()))
    by_id = {node["node_id"]: node for node in wire["nodes"]}
    assert by_id[forked.node_id]["forced_token_id"] == 7
    assert by_id[plain.node_id]["forced_token_id"] is None
    assert by_id[root.node_id]["forced_token_id"] is None


def test_tree_holds_no_engine_object() -> None:
    """No Context/KVManager/Tracer/StepResult is stored, directly or one level down."""
    tree = _tree()
    root = tree.add_node(None, _result(1, 3), "0.0.r1:2")
    tree.add_node(root.node_id, _result(2, 4), None)
    engine_types = (Context, KVManager, Tracer, StepResult)
    assert not [v for v in vars(tree).values() if isinstance(v, engine_types)]
    for node in tree._nodes.values():
        assert not [v for v in vars(node).values() if isinstance(v, engine_types)]


def test_adding_a_node_does_not_mutate_the_parent() -> None:
    tree = _tree()
    parent = tree.add_node(None, _result(1, 3), "0.0.r1:2")
    before = asdict(parent)
    tree.add_node(parent.node_id, _result(2, 4), None)
    assert asdict(tree.get(parent.node_id)) == before
