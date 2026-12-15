"""Model-backed fork tests: the tree's only engine dependency is explicit.

``fork_branch`` restores the parent node's blob through ``tracer.resume_at`` on a
different, fresh lease, so the manager routes the fork through ``fork_from_blob``.
Every test checks that the parent branch (tree, node, sequence bytes) is intact.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from engine.kv_manager import KVManager, SeqPool
from engine.llama_bindings import Context, Model, load_libraries
from engine.sampler import SamplerConfig
from engine.tracer import BlobGone, Tracer
from engine.tree import SessionTree, fork_branch

PROMPT = "<|im_start|>user\nExplain KV cache briefly.<|im_end|>\n<|im_start|>assistant\n"
GREEDY = SamplerConfig(temperature=0.0)
STEPS = 5


@pytest.fixture(scope="module")
def model(lib_dir: Path, model_path: Path) -> Model:
    load_libraries(lib_dir)
    m = Model(model_path)
    yield m
    m.close()


@pytest.fixture(scope="module")
def prompt_ids(model: Model) -> list[int]:
    return model.vocab.tokenize(PROMPT, add_special=False)


@pytest.fixture()
def rig(model: Model, tmp_path: Path):
    ctx = Context(model, n_ctx=512, n_batch=64, n_ubatch=64, n_seq_max=4)
    pool = SeqPool(4, ctx)
    kv = KVManager(ctx, pool=pool, spill_dir=tmp_path / "snap")
    tracer = Tracer(kv, model, GREEDY)
    try:
        yield ctx, kv, pool, tracer
    finally:
        kv.close()          # closes the context exactly once
        ctx.close()         # idempotent


def _grow(tree: SessionTree, tracer: Tracer, kv: KVManager, seq: int,
          prompt_ids: list[int], steps: int = STEPS):
    """Prefill + steps-1 appends on ``seq``, snapshotting every node."""
    node = tree.add_node(None, tracer.prefill(seq, prompt_ids), kv.snapshot(seq).blob_id)
    for _ in range(steps - 1):
        result = tracer.append(seq, node.token_id)
        node = tree.add_node(node.node_id, result, kv.snapshot(seq).blob_id)
    return node


def test_fork_restores_parent_and_creates_child(rig, prompt_ids: list[int]) -> None:
    ctx, kv, pool, tracer = rig
    tree = SessionTree("fork", prompt_ids)
    parent = _grow(tree, tracer, kv, pool.acquire(), prompt_ids)
    parent_bytes, parent_tail = ctx.seq_get_data(0), kv.tail(0)
    parent_wire = tree.to_wire()

    child = fork_branch(tree, kv, tracer, pool.acquire(), parent.node_id,
                        parent.candidates[0].token_id)
    assert child.parent_id == parent.node_id
    assert child.step_index == parent.step_index + 1
    assert child.pos == parent.pos + 1
    child_blob = kv.get(child.kv_blob_id)
    assert child_blob is not None and child_blob.upto_pos == parent.pos
    assert kv.tail(1) == child.pos - 1          # the fresh lease is seq 1

    # the parent branch is untouched: same cells, same tail, same node record
    assert ctx.seq_get_data(0) == parent_bytes
    assert kv.tail(0) == parent_tail
    assert dataclasses.asdict(tree.get(parent.node_id)) == dataclasses.asdict(parent)
    after = tree.to_wire()
    before_ids = {node["node_id"] for node in parent_wire["nodes"]}
    assert {node["node_id"] for node in after["nodes"]} == before_ids | {child.node_id}
    assert after["active_node_id"] == child.node_id


def test_fork_with_evicted_blob_raises_blob_gone(rig, prompt_ids: list[int]) -> None:
    _ctx, kv, pool, tracer = rig
    tree = SessionTree("gone", prompt_ids)
    seq = pool.acquire()
    parent = _grow(tree, tracer, kv, seq, prompt_ids)
    kv.drop(parent.kv_blob_id)
    fresh = pool.acquire()
    before = tree.to_wire()
    with pytest.raises(BlobGone, match=parent.kv_blob_id):
        fork_branch(tree, kv, tracer, fresh, parent.node_id, parent.token_id)
    assert tree.to_wire() == before
    assert kv.tail(fresh) is None, "a failed fork wrote into the fresh lease"

    # a node that was never snapshotted has no durable KV at all
    bare = tree.add_node(parent.node_id, tracer.append(seq, parent.token_id), None)
    with_bare = tree.to_wire()
    with pytest.raises(BlobGone, match=bare.node_id):
        fork_branch(tree, kv, tracer, fresh, bare.node_id, parent.token_id)
    assert tree.to_wire() == with_bare


def test_fork_needs_a_fresh_lease(rig, prompt_ids: list[int]) -> None:
    ctx, kv, pool, tracer = rig
    tree = SessionTree("occupied", prompt_ids)
    parent = _grow(tree, tracer, kv, pool.acquire(), prompt_ids)
    occupied = pool.acquire()
    tracer.prefill(occupied, prompt_ids)          # a different branch now holds seq 1
    occupied_bytes, occupied_tail = ctx.seq_get_data(occupied), kv.tail(occupied)
    before = tree.to_wire()
    with pytest.raises(ValueError, match="fresh lease"):
        fork_branch(tree, kv, tracer, occupied, parent.node_id,
                    parent.candidates[0].token_id)
    assert tree.to_wire() == before
    assert ctx.seq_get_data(occupied) == occupied_bytes
    assert kv.tail(occupied) == occupied_tail


def _branch_tokens(tree: SessionTree, node_id: str) -> list[int]:
    """Token ids the branch's KV holds, root-first.

    A fork child's forced token occupies its *parent's* position in the child's
    blob, so it supersedes the parent node's own token there. Nothing is
    inserted: the forced token is a KV cell, not a node.
    """
    path = tree.path_to(node_id)
    tokens = [node.token_id for node in path]
    for index, node in enumerate(path):
        if index and node.forced_token_id is not None:
            tokens[index - 1] = node.forced_token_id
    return tokens


def test_forced_token_recorded_on_child(rig, prompt_ids: list[int]) -> None:
    _ctx, kv, pool, tracer = rig
    tree = SessionTree("forced", prompt_ids)
    parent = _grow(tree, tracer, kv, pool.acquire(), prompt_ids)
    assert parent.forced_token_id is None, "ordinary generation must not set the field"
    forced = parent.candidates[0].token_id
    child = fork_branch(tree, kv, tracer, pool.acquire(), parent.node_id, forced)
    assert child.forced_token_id == forced


def test_branch_token_sequence_is_reconstructable(rig, prompt_ids: list[int]) -> None:
    _ctx, kv, pool, tracer = rig
    tree = SessionTree("reconstruct", prompt_ids)
    parent = _grow(tree, tracer, kv, pool.acquire(), prompt_ids)
    candidates = parent.candidates
    parent_tokens = [node.token_id for node in tree.path_to(parent.node_id)]
    first = fork_branch(tree, kv, tracer, pool.acquire(), parent.node_id,
                        candidates[1].token_id)
    second = fork_branch(tree, kv, tracer, pool.acquire(), parent.node_id,
                         candidates[2].token_id)
    path_a, path_b = _branch_tokens(tree, first.node_id), _branch_tokens(tree, second.node_id)
    print(f"\nparent candidates: {[c.token_id for c in candidates[:3]]}")
    print(f"parent path:       {parent_tokens}")
    print(f"reconstructed A:   {path_a}")
    print(f"reconstructed B:   {path_b}")
    assert len(path_a) == len(path_b) == len(parent_tokens) + 1
    assert path_a[:-2] == path_b[:-2] == parent_tokens[:-1], "shared prefix changed"
    assert path_a[-2] == candidates[1].token_id
    assert path_b[-2] == candidates[2].token_id
    assert path_a[-2] != path_b[-2], "the forced position does not differ"
    # each branch differs from the parent's own token sequence only at the forced
    # position (the child's own draw is the only other new token)
    for path, forced in ((path_a, candidates[1].token_id),
                         (path_b, candidates[2].token_id)):
        prefix = path[:len(parent_tokens)]
        differing = [i for i in range(len(parent_tokens)) if prefix[i] != parent_tokens[i]]
        assert differing == [len(parent_tokens) - 1], differing
        assert prefix[-1] == forced
    assert first.forced_token_id == candidates[1].token_id
    assert second.forced_token_id == candidates[2].token_id


def test_forced_token_is_a_candidate_of_the_parent(rig, prompt_ids: list[int]) -> None:
    _ctx, kv, pool, tracer = rig
    tree = SessionTree("candidate", prompt_ids)
    parent = _grow(tree, tracer, kv, pool.acquire(), prompt_ids)
    offered = {candidate.token_id for candidate in parent.candidates}
    forced = parent.candidates[2].token_id
    assert forced in offered
    child = fork_branch(tree, kv, tracer, pool.acquire(), parent.node_id, forced)
    assert child.forced_token_id == forced

    # forcing an id the UI would not offer still records it faithfully
    outsider = 7
    while outsider in offered:
        outsider += 1
    other = fork_branch(tree, kv, tracer, pool.acquire(), parent.node_id, outsider)
    assert outsider not in offered
    assert other.forced_token_id == outsider


def test_fork_twice_same_forced_token_is_bit_identical(rig,
                                                       prompt_ids: list[int]) -> None:
    _ctx, kv, pool, tracer = rig
    tree = SessionTree("twice", prompt_ids)
    parent = _grow(tree, tracer, kv, pool.acquire(), prompt_ids)
    forced = parent.candidates[0].token_id
    first = fork_branch(tree, kv, tracer, pool.acquire(), parent.node_id, forced)
    second = fork_branch(tree, kv, tracer, pool.acquire(), parent.node_id, forced)
    print(f"\nchild A: node={first.node_id} token={first.token_id} prob={first.prob!r} "
          f"entropy={first.entropy!r} rng_state={first.rng_state}")
    print(f"child B: node={second.node_id} token={second.token_id} prob={second.prob!r} "
          f"entropy={second.entropy!r} rng_state={second.rng_state}")
    assert first.token_id == second.token_id
    assert first.prob == second.prob
    assert first.entropy == second.entropy
    assert first.rng_state == second.rng_state
    assert first.node_id != second.node_id
    assert first.kv_blob_id != second.kv_blob_id


def test_fork_applies_cfg_override(rig, prompt_ids: list[int]) -> None:
    ctx, kv, pool, tracer = rig
    tree = SessionTree("override", prompt_ids)
    src = pool.acquire()
    parent = _grow(tree, tracer, kv, src, prompt_ids)
    parent_before = dataclasses.asdict(parent)

    # the parent's own continuation: same cells, greedy, the node's post-draw state
    greedy = Tracer(kv, ctx.model, GREEDY)
    step = greedy.append(src, parent.token_id)
    greedy_tokens = [step.token_id]
    for _ in range(2):
        step = greedy.append(src, step.token_id)
        greedy_tokens.append(step.token_id)

    override = SamplerConfig(temperature=1.2, top_k=40, top_p=0.95, min_p=0.05, seed=7)
    fork_seq = pool.acquire()
    child = fork_branch(tree, kv, tracer, fork_seq, parent.node_id,
                        parent.token_id, cfg=override)
    child_tokens = [child.token_id]
    step = child
    for _ in range(2):
        step = tracer.append(fork_seq, step.token_id)
        child_tokens.append(step.token_id)

    print(f"\noverride child: cfg={child.cfg} tokens={child_tokens} | "
          f"parent(greedy) tokens={greedy_tokens}")
    assert child.cfg == override
    assert child.cfg != parent.cfg
    assert child_tokens != greedy_tokens, "the override did not change the continuation"
    assert dataclasses.asdict(tree.get(parent.node_id)) == parent_before
