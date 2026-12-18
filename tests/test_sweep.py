"""Counterfactual sweep: real forks, real ranking, and the leases given back."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from rewindllm import Session, sweep

PROMPT = "A list of three fruits is:"


def _open(**kwargs) -> Session:
    defaults = dict(prompt=PROMPT, max_tokens=None, n_ctx=512, n_seq_max=2,
                    n_batch=64, n_ubatch=64, cfg={"temperature": 0.7, "seed": 7},
                    spill_dir=".rewind-test-sweep")
    defaults.update(kwargs)
    return Session(**defaults)


def test_sweep_forks_every_candidate_and_releases_each_lease():
    with _open() as session:
        session.run(4)
        tip = session.path()[-1]
        assert len(tip.candidates) >= 3
        wanted = [c.token_id for c in tip.candidates[:3]]
        before_nodes = len(session.snapshot()["nodes"])
        before_blob = tip.kv_blob_id

        result = sweep(session, tip.node_id, depth=2, k=3)

        # n_seq_max=2: the session lease plus one free lease. Three candidates only
        # fit because each branch’s lease is released before the next fork.
        by_rank = {b.rank: b.forced_token_id for b in result.branches}
        assert [by_rank[r] for r in range(3)] == wanted
        assert len(result) == 3
        assert all(len(b.tokens) <= 2 for b in result.branches)
        assert all(b.end_reason in ("depth", "eog", "budget") for b in result.branches)
        means = [b.mean_logprob for b in result.branches]
        assert means == sorted(means, reverse=True)
        # The original node survived and kept its snapshot; the tree grew branches.
        assert session.node(tip.node_id).kv_blob_id == before_blob
        assert len(session.snapshot()["nodes"]) > before_nodes


def test_sweep_leaves_the_original_branch_resumable():
    with _open() as session:
        session.run(4)
        path = session.path()
        mid = path[2]
        mid_next = path[3].token_id

        sweep(session, mid.node_id, depth=1, k=3)

        # The base lease was never released, so rewinding to the original node and
        # stepping reproduces the original token.
        session.rewind(mid.node_id)
        session.resume_to(mid.node_id)
        assert session.path()[-1].token_id == mid_next


def test_sweep_depth_zero_records_the_forced_token_alone():
    with _open() as session:
        session.run(2)
        tip = session.path()[-1]
        result = sweep(session, tip.node_id, depth=0, k=2)
        assert len(result) == 2
        for b in result.branches:
            assert b.tokens == ()
            assert b.text == b.forced_text
            assert b.mean_logprob == 0.0
            assert b.mean_entropy == 0.0
            assert b.end_reason == "depth"


def test_release_is_idempotent_and_the_node_stays_resumable():
    with _open() as session:
        session.run(3)
        tip = session.path()[-1]
        session.release(tip.node_id)
        session.release(tip.node_id)          # already released — nothing left to drop
        child = session.resume_to(tip.node_id)
        assert child.parent_id == tip.node_id
        assert child.pos == tip.pos + 1


def test_sweep_rejects_empty_k():
    with _open() as session:
        session.run(2)
        with pytest.raises(ValueError, match="k must be at least 1"):
            sweep(session, session.path()[-1].node_id, k=0)
