"""Trace diffing: pure path alignment, exact float deltas, both formats, a real fork.

Most of this module builds a synthetic ``rewindllm.trace/1`` payload: the diff is a
pure function of the wire, so the schema is the whole contract and no model is needed.
The last test drives a real one — prefill, a mid node, two low-probability forced
tokens, two exports — because a diff that only works on fixtures proves arithmetic,
not that the exported schema can answer "where did these branches part?".

The branch rule under test (``engine.tree``): a fork child's ``forced_token_id`` is the
token in its *parent's* cell, so it replaces that parent's token in the branch's
sequence. A diff that aligned nodes naively would call two forks identical at the
parent and only diverge one step later; the tests below pin the real behaviour.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import pytest

from engine.diff import diff_files, diff_paths, divergence_summary
from engine.export import SCHEMA, write_json, write_sqlite

CFG = {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "seed": 7}


# -- synthetic payloads --------------------------------------------------------
def _candidate(token_id: int, text: str, *, prob: float, rank: int,
               logit: float) -> dict:
    return {"token_id": token_id, "text": text, "logit": logit, "prob": prob,
            "logprob": math.log(prob), "rank": rank}


def _node(node_id: str, parent_id: str | None, step_index: int, pos: int,
          token_id: int, text: str, *, prob: float = 0.5, entropy: float = 1.5,
          logit: float = 3.0, forced: int | None = None,
          candidates: list[dict] | None = None, cfg: dict | None = None) -> dict:
    return {
        "node_id": node_id,
        "parent_id": parent_id,
        "step_index": step_index,
        "pos": pos,
        "token_id": token_id,
        "token_text": text,
        "token_bytes": base64.b64encode(text.encode("utf-8")).decode("ascii"),
        "logit": logit,
        "prob": prob,
        "logprob": math.log(prob),
        "candidates": list(candidates or ()),
        "entropy": entropy,
        "rng_state": {"bit_generator": "PCG64",
                      "state": (1 << 126) + step_index * 10_000 + token_id,
                      "inc": (1 << 100) + 5, "has_uint32": 0, "uinteger": 0},
        "cfg": dict(CFG if cfg is None else cfg),
        "kv_blob_id": f"0.0.r1:{pos}",
        "created_ms": 1_000.0 + pos,
        "forced_token_id": forced,
    }


def _trace(nodes: list[dict], *, active: str | None = None,
           session: str = "session-a") -> dict:
    edges = sorted([node["parent_id"], node["node_id"]]
                   for node in nodes if node["parent_id"] is not None)
    return {"schema": SCHEMA, "session_id": session, "prompt_tokens": [11, 12, 13],
            "nodes": nodes, "edges": edges, "active_node_id": active}


def _chain(tokens: list[int], *, cfg: dict | None = None,
           session: str = "session-a") -> dict:
    """A linear root-to-tip trace; node ids are n0001.., active is the tip."""
    nodes: list[dict] = []
    parent: str | None = None
    for index, token_id in enumerate(tokens):
        node = _node(f"n{index + 1:04d}", parent, index, 10 + index, token_id,
                     f"t{index}", prob=0.5 - index / 100.0, entropy=1.0 + index,
                     logit=5.0 - index, cfg=cfg)
        nodes.append(node)
        parent = node["node_id"]
    return _trace(nodes, active=nodes[-1]["node_id"], session=session)


def _single(**overrides: object) -> dict:
    """One-node trace; the caller varies exactly one telemetry field."""
    fields: dict = {"token_id": 42, "text": "Q", "prob": 0.5, "entropy": 1.25,
                    "logit": 3.0}
    fields.update(overrides)
    node = _node("n0001", None, 0, 5, fields.pop("token_id"), fields.pop("text"),
                 **fields)
    return _trace([node], active="n0001")


def _fork_trace(*, active: str | None = None) -> dict:
    """root -> mid (step 1), then a normal child and two forced forks of mid.

    ``mid``'s own token is 200 at pos 4. Forks n0004/n0005 force 700/800 into that
    same cell, so each branch's effective sequence ends ``... 200 -> 300/400`` only
    on the unforced child and ``... 700/800 -> 300/400`` on the forks.
    """
    candidates = [
        _candidate(200, " B", prob=0.60, rank=0, logit=4.0),
        _candidate(700, " \u00e9", prob=0.11, rank=1, logit=1.25),
        _candidate(800, " x", prob=0.07, rank=2, logit=0.5),
    ]
    root = _node("n0001", None, 0, 3, 100, "\n", prob=0.9, entropy=0.2, logit=9.5)
    mid = _node("n0002", "n0001", 1, 4, 200, " B", prob=0.6, entropy=2.25,
                logit=4.0, candidates=candidates)
    tail = _node("n0003", "n0002", 2, 5, 201, " C", prob=0.42, entropy=1.1, logit=2.0)
    fork_a = _node("n0004", "n0002", 2, 5, 300, " X", prob=0.31, entropy=0.9,
                   logit=1.5, forced=700)
    fork_b = _node("n0005", "n0002", 2, 5, 400, " Y", prob=0.27, entropy=0.8,
                   logit=0.75, forced=800)
    return _trace([root, mid, tail, fork_a, fork_b], active=active)


# -- rule 1: a trace versus itself ---------------------------------------------
def test_self_diff_is_identical() -> None:
    trace = _fork_trace(active="n0004")
    diff = diff_paths(trace, trace)
    assert diff.prefix_len == 3 == len(diff.steps)
    assert diff.first_divergence is None
    assert [step.kind for step in diff.steps] == ["same", "same", "same"]
    assert diff.logit_deltas == (0.0, 0.0, 0.0)
    assert diff.sampler_changed is False
    assert diff.rng_diverged_at is None


# -- rule 2: two forks of the same node diverge on the forced token ------------
def test_forced_tokens_are_the_divergence_point() -> None:
    trace = _fork_trace()
    by_id = {node["node_id"]: node for node in trace["nodes"]}
    forced_a = by_id["n0004"]["forced_token_id"]
    forced_b = by_id["n0005"]["forced_token_id"]
    assert (forced_a, forced_b) == (700, 800)

    diff = diff_paths(trace, trace, node_a="n0004", node_b="n0005")
    assert diff.prefix_len == 1                 # step 0 only; the forced cell is step 1
    assert diff.first_divergence == diff.steps[1]
    first = diff.first_divergence
    assert first.kind == "diverged"
    assert (first.token_a, first.token_b) == (forced_a, forced_b)
    assert (first.text_a, first.text_b) == (" \u00e9", " x")
    assert (first.prob_a, first.prob_b) == (0.11, 0.07)   # from the parent candidates
    assert first.entropy_a == first.entropy_b == 2.25     # the distribution at that pos
    assert (first.pos_a, first.pos_b) == (4, 4)
    # the child's own draw is a later step, and it differs too
    assert diff.steps[2].kind == "diverged"
    assert (diff.steps[2].token_a, diff.steps[2].token_b) == (300, 400)
    # exact, not approximate: shared step 0 has one logit, step 1 the candidate logit
    assert diff.logit_deltas == (0.0, 0.75, 0.75)
    assert diff.sampler_changed is False
    assert diff.rng_diverged_at == 2            # nodes differ from the fork child on


# -- rule 3: a shorter branch aligns by step_index -----------------------------
def test_shorter_branch_reports_which_side_ended() -> None:
    chain = _chain([10, 20, 30, 40])
    longer = diff_paths(chain, chain, node_a="n0004", node_b="n0002")
    assert len(longer.steps) == 4
    assert longer.prefix_len == 2
    assert [step.kind for step in longer.steps] == ["same", "same", "b_ended", "b_ended"]
    ended = longer.steps[2]
    assert (ended.token_b, ended.pos_b, ended.text_b) == (None, None, "")
    assert (ended.token_a, ended.pos_a) == (30, 12)
    assert longer.first_divergence == ended
    assert longer.logit_deltas == (0.0, 0.0)    # only the two shared steps carry logits

    reverse = diff_paths(chain, chain, node_a="n0002", node_b="n0004")
    assert len(reverse.steps) == 4
    assert reverse.prefix_len == 2
    assert [step.kind for step in reverse.steps] == ["same", "same", "a_ended", "a_ended"]
    assert reverse.steps[2].token_a is None and reverse.steps[2].token_b == 30
    assert reverse.first_divergence == reverse.steps[2]


# -- rule 4: sampler_changed is about cfg, never about tokens ------------------
@pytest.mark.parametrize(("field", "value"), [
    ("temperature", 1.1),
    ("top_k", 7),
    ("top_p", 0.5),
    ("min_p", 0.2),
    ("seed", 99),
])
def test_sampler_changed_tracks_every_field(field: str, value: float) -> None:
    a = _chain([10, 20, 30])
    b = _chain([10, 20, 30], cfg={**CFG, field: value})
    diff = diff_paths(a, b)
    assert diff.sampler_changed is True
    assert diff.prefix_len == 3 and diff.first_divergence is None
    assert {step.kind for step in diff.steps} == {"same"}


def test_sampler_changed_is_independent_of_token_equality() -> None:
    a = _chain([10, 20, 30])
    assert diff_paths(a, _chain([10, 20, 30])).sampler_changed is False
    differing_tokens = diff_paths(a, _chain([10, 20, 99]))
    assert differing_tokens.first_divergence.kind == "diverged"
    assert differing_tokens.sampler_changed is False


# -- rule 5: both file formats produce the same diff ---------------------------
def test_json_and_sqlite_diff_identically(tmp_path: Path) -> None:
    a = _chain([10, 20, 30, 40], session="session-a")
    b = _chain([10, 20, 99, 40], session="session-b")
    for payload, stem in ((a, "a"), (b, "b")):
        write_json(payload, tmp_path / f"{stem}.json")
        write_sqlite(payload, tmp_path / f"{stem}.sqlite")

    expected = diff_paths(a, b)
    assert diff_files(tmp_path / "a.json", tmp_path / "b.json") == expected
    assert diff_files(tmp_path / "a.sqlite", tmp_path / "b.sqlite") == expected
    assert diff_files(tmp_path / "a.json", tmp_path / "b.sqlite") == expected
    assert diff_files(tmp_path / "a.sqlite", tmp_path / "b.json") == expected

    # the forced-token view must also survive SQLite: it comes from candidates,
    # which the normalised schema stores as its own table
    fork = _fork_trace(active="n0004")
    write_json(fork, tmp_path / "fork.json")
    write_sqlite(fork, tmp_path / "fork.sqlite")
    assert diff_files(tmp_path / "fork.json", tmp_path / "fork.sqlite") \
        == diff_paths(fork, fork)


def test_unsupported_suffix_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported trace suffix"):
        diff_files(tmp_path / "a.txt", tmp_path / "b.json")


# -- rule 6: several tips need an explicit node_id -----------------------------
def test_several_tips_require_a_node_id() -> None:
    trace = _fork_trace()                       # active_node_id is None, 3 tips
    with pytest.raises(ValueError) as caught:
        diff_paths(trace, trace)
    message = str(caught.value)
    for tip in ("n0003", "n0004", "n0005"):
        assert tip in message, f"{tip} missing from {message!r}"
    assert "node_id" in message
    explicit = diff_paths(trace, trace, node_a="n0004", node_b="n0005")
    assert explicit.first_divergence is not None


def test_unknown_node_id_is_a_key_error() -> None:
    with pytest.raises(KeyError, match="n9999"):
        diff_paths(_chain([1, 2]), _chain([1, 2]), node_a="n9999")


# -- rule 7: floats are compared exactly ---------------------------------------
def test_prob_and_entropy_deltas_are_exact() -> None:
    p, q = 0.5, math.nextafter(0.5, 1.0)
    diff = diff_paths(_single(prob=p), _single(prob=q))
    first = diff.first_divergence
    assert first is not None and first.kind == "prob"
    assert first.prob_a == p and first.prob_b == q
    assert first.prob_a != first.prob_b, "one ULP must not be swallowed"
    assert first.token_a == first.token_b == 42      # tokens still match
    assert diff.prefix_len == 1
    assert diff.logit_deltas == (0.0,)

    entropy_a, entropy_b = 1.25, math.nextafter(1.25, 2.0)
    entropy_diff = diff_paths(_single(entropy=entropy_a), _single(entropy=entropy_b))
    assert entropy_diff.first_divergence.kind == "prob"
    assert entropy_diff.first_divergence.entropy_a != \
        entropy_diff.first_divergence.entropy_b

    same = diff_paths(_single(), _single())
    assert same.first_divergence is None
    assert same.logit_deltas == (0.0,)


def test_logit_delta_alone_is_logit_kind() -> None:
    bumped = math.nextafter(3.0, 4.0)
    diff = diff_paths(_single(logit=3.0), _single(logit=bumped))
    assert diff.first_divergence.kind == "logit"
    assert diff.logit_deltas == (bumped - 3.0,)
    assert diff.logit_deltas[0] > 0.0


def test_same_token_id_with_different_text_is_text_kind() -> None:
    diff = diff_paths(_single(text="a\nb"), _single(text="a\nc"))
    assert diff.first_divergence.kind == "text"
    assert diff.first_divergence.token_a == diff.first_divergence.token_b == 42


# -- purity --------------------------------------------------------------------
def test_diff_module_imports_no_engine_runtime() -> None:
    """A diff must not need the actor or the llama.cpp bindings, even transitively."""
    import ast

    import engine.diff as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    imported: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert "engine.actor" not in imported
    assert "engine.llama_bindings" not in imported
    assert "engine.export" in imported


def test_diff_does_not_mutate_the_payloads() -> None:
    import copy

    trace = _fork_trace(active="n0004")
    chain = _chain([10, 20, 30])
    before = copy.deepcopy((trace, chain))
    diff_paths(trace, chain, node_a="n0004", node_b="n0003")
    assert (trace, chain) == before


# -- summary and metadata ------------------------------------------------------
def test_summary_is_deterministic_and_bounded() -> None:
    trace = _fork_trace()
    diff = diff_paths(trace, trace, node_a="n0004", node_b="n0005")
    summary = divergence_summary(diff)
    print("\n" + summary)
    assert summary == divergence_summary(diff)
    assert len(summary.splitlines()) <= 6
    assert "step 1" in summary and "diverged" in summary
    assert "max 0.75 at step 1" in summary

    self_summary = divergence_summary(diff_paths(trace, trace, node_a="n0004",
                                                 node_b="n0004"))
    assert len(self_summary.splitlines()) <= 6
    assert "identical" in self_summary

    chain = _chain([10, 20, 30, 40])
    ended = divergence_summary(diff_paths(chain, chain, node_a="n0004", node_b="n0002"))
    assert len(ended.splitlines()) <= 6
    assert "b_ended" in ended


def test_meta_describes_both_sides() -> None:
    trace = _fork_trace(active="n0004")
    meta = diff_paths(trace, trace).meta
    assert meta["schema_a"] == meta["schema_b"] == SCHEMA
    assert meta["session_a"] == meta["session_b"] == "session-a"
    assert meta["nodes_a"] == meta["nodes_b"] == "5"
    assert meta["steps_a"] == meta["steps_b"] == "3"
    assert meta["tip_a"] == meta["tip_b"] == "n0004"
    assert meta["active_a"] == meta["active_b"] == "n0004"
    assert all(isinstance(value, str) for value in meta.values())


# -- the real thing ------------------------------------------------------------
def test_real_model_forks_differ_at_the_forced_token(model_path: Path, lib_dir: Path,
                                                     tmp_path: Path) -> None:
    """Prefill, step to a mid node, force two low-probability tokens, diff the exports."""
    from engine.actor import SessionConfig, SessionCore
    from engine.llama_bindings import Model, load_libraries
    from engine.sampler import SamplerConfig

    load_libraries(lib_dir)
    model = Model(model_path)
    prompt = ("<|im_start|>user\nDescribe the sea in one sentence.<|im_end|>\n"
              "<|im_start|>assistant\n")
    prompt_ids = model.vocab.tokenize(prompt, add_special=False)
    cfg = SamplerConfig(temperature=0.8, top_k=64, top_p=1.0, min_p=0.0, seed=11)
    core = SessionCore(
        SessionConfig(model_path=model_path, n_ctx=256, n_seq_max=4,
                      budget_bytes=64 * 2**20, spill_dir=tmp_path / "spill"),
        prompt_ids, cfg, model=model)
    core.bind_thread()
    path_a, path_b = tmp_path / "real_a.json", tmp_path / "real_b.sqlite"
    try:
        core.begin()
        for _ in range(4):
            if core.state != "running":
                break
            core.step()
        assert core.state == "running", f"ended early: {core.done_reason!r}"

        tree = core.snapshot_tree().tree
        by_id = {node["node_id"]: node for node in tree["nodes"]}
        mid = by_id[core.active_node_id]
        offered = [cand for cand in mid["candidates"]
                   if not model.vocab.is_eog(cand["token_id"])]
        assert len(offered) >= 8, f"only {len(offered)} usable candidates"
        low = offered[5:7]                       # ranks 5 and 6: genuinely unlikely
        assert low[0]["token_id"] != low[1]["token_id"]

        def grow() -> None:
            for _ in range(3):
                if core.state != "running" or not core.can_step():
                    return
                core.step()

        core.fork(mid["node_id"], low[0]["token_id"])
        grow()
        core.export(path_a)
        core.fork(mid["node_id"], low[1]["token_id"])
        grow()
        core.export(path_b)

        exported_a = json.loads(path_a.read_text(encoding="utf-8"))
        forced = [node["forced_token_id"] for node in exported_a["nodes"]
                  if node["forced_token_id"] is not None]
        assert forced == [low[0]["token_id"]]
    finally:
        core.close()
        model.close()

    diff = diff_files(path_a, path_b)
    summary = divergence_summary(diff)
    print("\n" + summary)
    print(f"steps A/B: {diff.meta['steps_a']}/{diff.meta['steps_b']}, "
          f"logit deltas: {len(diff.logit_deltas)}")

    assert diff.first_divergence is not None
    first = diff.first_divergence
    assert first.kind == "diverged"
    assert first.step_index == mid["step_index"]
    assert (first.token_a, first.token_b) == (low[0]["token_id"], low[1]["token_id"])
    assert diff.prefix_len == mid["step_index"]
    assert any(delta > 0.0 for delta in diff.logit_deltas)
    assert diff.sampler_changed is False
    assert diff.rng_diverged_at is None or diff.rng_diverged_at == first.step_index + 1
