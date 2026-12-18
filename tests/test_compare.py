"""Sampler A/B: one KV state, several sampler configurations, same depth."""
from __future__ import annotations

import pytest

from rewindllm import Session, compare_samplers

PROMPT = "A list of three fruits is:"


def _open(**kwargs) -> Session:
    defaults = dict(prompt=PROMPT, max_tokens=None, n_ctx=512, n_seq_max=2,
                    n_batch=64, n_ubatch=64, cfg={"temperature": 0.7, "seed": 7},
                    spill_dir=".rewind-test-compare")
    defaults.update(kwargs)
    return Session(**defaults)


def test_compare_runs_every_config_and_releases_each_lease():
    with _open() as session:
        session.run(4)
        tip = session.path()[-1]
        before_nodes = len(session.snapshot()["nodes"])
        before_blob = tip.kv_blob_id

        result = compare_samplers(session, tip.node_id, [
            {"temperature": 0.0, "seed": 7},
            {"temperature": 0.8, "seed": 7},
            {"temperature": 1.3, "seed": 7},
        ], depth=3)

        # n_seq_max=2: the session lease plus one free lease. Three configs only fit
        # because every run releases its lease before the next fork.
        assert len(result) == 3
        assert result.anchor_token_id == tip.token_id
        assert [r.cfg["temperature"] for r in result.runs] == [0.0, 0.8, 1.3]
        assert all(len(r.tokens) == 3 for r in result.runs)
        assert all(r.end_reason in ("depth", "eog", "budget") for r in result.runs)
        assert all(r.text for r in result.runs)
        # The original node survived and kept its snapshot; the tree grew runs.
        assert session.node(tip.node_id).kv_blob_id == before_blob
        assert len(session.snapshot()["nodes"]) > before_nodes


def test_greedy_is_deterministic_and_others_draw_from_the_same_kv():
    with _open() as session:
        session.run(4)
        tip = session.path()[-1]
        result = compare_samplers(session, tip.node_id, [
            {"temperature": 0.0, "seed": 1},
            {"temperature": 0.0, "seed": 99},
            {"temperature": 1.3, "seed": 7},
        ], depth=3)
        g1, g2, hot = result.runs
        # Temperature 0 ignores the seed: both greedy runs are the same tokens.
        assert g1.tokens == g2.tokens
        # Hot and greedy share the anchor KV; they may differ, and their native
        # log probabilities are on one scale.
        assert g1.tokens and hot.tokens
        assert -20.0 < g1.mean_logprob <= 0.0
        assert -20.0 < hot.mean_logprob <= 0.0
        # The anchor's own probability row is untouched by any of the runs.
        assert session.node(tip.node_id).candidates == tip.candidates


def test_compare_rejects_bad_arguments():
    with _open() as session:
        session.run(2)
        tip = session.path()[-1]
        with pytest.raises(ValueError, match="at least one"):
            compare_samplers(session, tip.node_id, [], depth=2)
        with pytest.raises(ValueError, match="depth"):
            compare_samplers(session, tip.node_id, [{"temperature": 0.0}], depth=-1)
        with pytest.raises(ValueError, match="unknown sampler field"):
            compare_samplers(session, tip.node_id, [{"temprature": 0.5}], depth=1)
