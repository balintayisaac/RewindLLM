"""Tracer gate: one step = one distribution, and the result is a frozen fact.

The audit rules this file enforces (Task 4):
1. no engine handle — ``Tracer(kv, model, cfg)`` has no ``ctx``; the manager is the
   only way to touch the cache;
2. no position parameter — ``append(seq_id, token_id)`` derives ``pos`` from
   ``kv.tail(seq_id) + 1``, so a caller cannot state a wrong one;
3. no mutable carrier — ``StepResult`` is frozen and holds no ``ndarray``;
4. no silent success — one ``build_probs`` call per step feeds both the draw and
   the telemetry, so the result cannot describe a different distribution.

Everything here runs on ``syntara-draft-0.5b-q8_0.gguf`` (vocab 151,936); the
prompt is Task 5's ChatML prompt, so the printed 8-token reference can be pinned
as the golden sequence.
"""
from __future__ import annotations

import inspect
import math
import statistics
import time
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from engine.kv_manager import KVManager
from engine.llama_bindings import Context, Model, load_libraries
from engine.sampler import Candidate, SamplerConfig, build_probs, make_rng, sample
from engine.tracer import BlobGone, StepResult, Tracer

GATE_VOCAB = 151_936
PROMPT = "<|im_start|>user\nExplain KV cache briefly.<|im_end|>\n<|im_start|>assistant\n"
GREEDY = SamplerConfig(temperature=0.0)
TELEMETRY_CFG = SamplerConfig(temperature=0.8, top_k=64, top_p=1.0, min_p=0.0, seed=0)
SEEDED = SamplerConfig(temperature=1.0, top_k=40, top_p=1.0, min_p=0.0, seed=7)
# Greedy reference for the 14-token ChatML prompt above. The ids are the
# reference; the text is their human-readable form. A model or tokenizer swap
# must fail this, not silently produce a different-but-deterministic sequence.
GOLDEN_IDS = [32, 1376, 19083, 6500, 10533, 821, 304, 264]
GOLDEN_TEXT = "A key-value cache stores data in a"


@pytest.fixture(scope="module")
def model(lib_dir: Path, model_path: Path) -> Model:
    load_libraries(lib_dir)
    m = Model(model_path)
    yield m
    m.close()


@pytest.fixture()
def ctx(model: Model) -> Context:
    c = Context(model, n_ctx=512, n_batch=64, n_ubatch=64, n_seq_max=8)
    yield c
    c.close()


@pytest.fixture()
def kv(ctx: Context, tmp_path: Path) -> KVManager:
    manager = KVManager(ctx, spill_dir=tmp_path / "snap")
    yield manager
    manager.close()


@pytest.fixture()
def tracer(kv: KVManager, model: Model) -> Tracer:
    return Tracer(kv, model, GREEDY)


@pytest.fixture(scope="module")
def prompt_ids(model: Model) -> list[int]:
    ids = model.vocab.tokenize(PROMPT, add_special=False)
    assert len(ids) < 56, f"prompt of {len(ids)} tokens leaves no room for 10 steps"
    return ids


def _watch_calls(kv: KVManager, monkeypatch) -> list[str]:
    """Record every manager->context C-call wrapper that actually runs."""
    log: list[str] = []
    ctx = kv._ctx
    for name in ("seq_rm", "seq_set_data", "seq_cp", "decode"):
        original = getattr(ctx, name)

        def wrapper(*args, _name=name, _orig=original, **kwargs):
            log.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(ctx, name, wrapper)
    return log


def _run(tracer: Tracer, seq: int, prompt: list[int], steps: int) -> list[StepResult]:
    results = [tracer.prefill(seq, prompt)]
    for _ in range(steps - 1):
        results.append(tracer.append(seq, results[-1].token_id))
    return results


def test_prefill_returns_first_token(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    tracer = Tracer(kv, model, GREEDY)
    result = tracer.prefill(0, prompt_ids)
    assert result.pos == len(prompt_ids)
    assert 0 <= result.token_id < GATE_VOCAB
    assert result.cfg == GREEDY
    assert isinstance(result.candidates, tuple) and len(result.candidates) == 10
    assert kv.tail(0) == len(prompt_ids) - 1


def test_append_derives_position(kv: KVManager, model: Model,
                                 prompt_ids: list[int]) -> None:
    parameters = list(inspect.signature(Tracer.append).parameters)
    assert parameters == ["self", "seq_id", "token_id"], parameters
    tracer = Tracer(kv, model, GREEDY)
    first = tracer.prefill(0, prompt_ids)
    second = tracer.append(0, first.token_id)
    third = tracer.append(0, second.token_id)
    assert second.pos == len(prompt_ids) + 1
    assert third.pos == len(prompt_ids) + 2
    assert kv.tail(0) == len(prompt_ids) + 1


def test_telemetry_fields(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    tracer = Tracer(kv, model, TELEMETRY_CFG)
    result = tracer.prefill(0, prompt_ids)
    assert len(result.candidates) == 10
    assert [c.rank for c in result.candidates] == list(range(10))
    pairs = list(zip(result.candidates, result.candidates[1:]))
    assert all(a.prob > b.prob or (a.prob == b.prob and a.token_id < b.token_id)
               for a, b in pairs), [c.prob for c in result.candidates]
    assert all(isinstance(c, Candidate) for c in result.candidates)
    assert 0.0 < result.entropy <= math.log2(GATE_VOCAB)
    assert result.token_bytes
    assert result.token_text == result.token_bytes.decode("utf-8", "replace")
    assert math.isfinite(result.logit)
    assert result.token_text == model.vocab.token_to_piece(result.token_id).decode(
        "utf-8", "replace")
    assert all(c.text for c in result.candidates), "candidate text not filled"


def test_greedy_telemetry_is_not_one_hot(kv: KVManager, model: Model,
                                         prompt_ids: list[int]) -> None:
    """Telemetry is the model's uncertainty, not the sampler's one-hot mask."""
    tracer = Tracer(kv, model, GREEDY)
    result = tracer.prefill(0, prompt_ids)
    logits = tracer.last_logits()
    assert result.token_id == int(np.argmax(logits)), "greedy must pick the argmax"
    probs = [c.prob for c in result.candidates]
    assert all(a > b for a, b in zip(probs, probs[1:])), probs
    assert result.entropy > 0.5, f"greedy telemetry collapsed to {result.entropy} bits"
    assert sum(1 for prob in probs if prob == 1.0) <= 1
    assert abs(result.prob - probs[0]) < 1e-12, "selected prob is not the native prob"


def test_telemetry_is_invariant_to_sampler_config(kv: KVManager, model: Model,
                                                  prompt_ids: list[int]) -> None:
    """The heatmap factors are facts about the model; the config only moves the draw."""
    cold = Tracer(kv, model, SamplerConfig(temperature=0.0)).prefill(0, prompt_ids)
    warm = Tracer(kv, model, SamplerConfig(temperature=1.2, top_k=40, top_p=0.9,
                                           min_p=0.02, seed=5)).prefill(1, prompt_ids)
    assert [c.token_id for c in cold.candidates] == [c.token_id for c in warm.candidates]
    assert np.allclose([c.prob for c in cold.candidates],
                       [c.prob for c in warm.candidates], rtol=0.0, atol=1e-12)
    assert abs(cold.entropy - warm.entropy) < 1e-12


def test_logprob_is_log_of_prob(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    result = Tracer(kv, model, TELEMETRY_CFG).prefill(0, prompt_ids)
    assert abs(result.logprob - math.log(result.prob)) < 1e-12


def test_result_is_frozen(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    result = Tracer(kv, model, GREEDY).prefill(0, prompt_ids)
    assert not hasattr(result, "logits")
    with pytest.raises(FrozenInstanceError):
        result.token_id = 0                      # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.candidates = ()                   # type: ignore[misc]
    assert isinstance(result, StepResult)


def test_rng_state_is_immutable(kv: KVManager, model: Model,
                                prompt_ids: list[int]) -> None:
    """The record that reproduces a branch must not be mutable after the fact."""
    from engine.tracer import RngState

    state = Tracer(kv, model, SEEDED).prefill(0, prompt_ids).rng_state
    assert isinstance(state, RngState)
    with pytest.raises(FrozenInstanceError):
        state.state = 0                          # type: ignore[misc]
    assert all(not isinstance(value, (dict, list, set, tuple))
               for value in vars(state).values()), \
        "a frozen record holding a container can still be mutated"
    assert isinstance(state.to_state(), dict)


def test_rng_state_json_roundtrip_reproduces_branch(kv: KVManager, model: Model,
                                                    prompt_ids: list[int]) -> None:
    """``asdict`` is the wire form; a JSON round-trip still replays the branch."""
    import json
    from dataclasses import asdict

    from engine.tracer import RngState

    tracer = Tracer(kv, model, SEEDED)
    first = tracer.prefill(0, prompt_ids)
    second = tracer.append(0, first.token_id)
    blob = kv.snapshot(0)
    third = tracer.append(0, second.token_id)
    revived = RngState.from_state(json.loads(json.dumps(asdict(second.rng_state))))
    assert revived == second.rng_state
    branch = Tracer(kv, model, SEEDED).resume_at(
        0, blob.blob_id, second.token_id, revived)
    assert branch.token_id == third.token_id


def test_greedy_is_bit_exact(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    run = _run(Tracer(kv, model, GREEDY), 0, prompt_ids, 8)
    first = [r.token_id for r in run]
    text = "".join(r.token_text for r in run)
    second = [r.token_id for r in _run(Tracer(kv, model, GREEDY), 1, prompt_ids, 8)]
    print(f"\ngreedy 8 tokens: {first} {text!r}")
    assert first == GOLDEN_IDS, f"greedy ids changed: {first}"
    assert text == GOLDEN_TEXT, f"greedy text changed: {text!r}"
    assert first == second


def test_seeded_sampling_reproducible(kv: KVManager, model: Model,
                                      prompt_ids: list[int]) -> None:
    run_a = _run(Tracer(kv, model, SEEDED), 0, prompt_ids, 10)
    run_b = _run(Tracer(kv, model, SEEDED), 1, prompt_ids, 10)
    assert [r.token_id for r in run_a] == [r.token_id for r in run_b]
    assert [r.rng_state for r in run_a] == [r.rng_state for r in run_b]
    other = _run(Tracer(kv, model, replace(SEEDED, seed=8)), 2, prompt_ids, 10)
    assert [r.token_id for r in run_a] != [r.token_id for r in other], \
        "a different seed produced the same 10 tokens"


def test_resume_reproduces_continuation(kv: KVManager, model: Model,
                                        prompt_ids: list[int], monkeypatch) -> None:
    tracer = Tracer(kv, model, SEEDED)
    results = [tracer.prefill(0, prompt_ids)]
    blob = None
    for _ in range(7):
        results.append(tracer.append(0, results[-1].token_id))
        if len(results) == 5:                    # step index 4: snapshot here
            blob = kv.snapshot(0)
    assert blob is not None
    step4 = results[4]
    forks: list[int] = []
    real_fork = kv.fork_from_blob

    def counting_fork(dst_seq: int, blob_arg) -> None:
        forks.append(dst_seq)
        real_fork(dst_seq, blob_arg)

    monkeypatch.setattr(kv, "fork_from_blob", counting_fork)
    forked = Tracer(kv, model, SEEDED)
    branch = forked.resume_at(0, blob.blob_id, step4.token_id, step4.rng_state)
    assert forks == [], "a same-sequence rewind must not fork"
    assert branch.token_id == results[5].token_id, \
        "the parent's post-draw state did not replay the sibling draw"
    replayed = [branch.token_id]
    for _ in range(len(results) - 6):            # steps 6..7 of the original path
        replayed.append(forked.append(0, replayed[-1]).token_id)
    assert replayed == [r.token_id for r in results[5:]], \
        (replayed, [r.token_id for r in results[5:]])


def test_resume_at_rejects_cross_branch_into_occupied_seq(
        ctx: Context, kv: KVManager, model: Model, prompt_ids: list[int],
        monkeypatch) -> None:
    """Restoring another branch's blob into an occupied sequence must refuse."""
    source = Tracer(kv, model, SEEDED)
    source_results = [source.prefill(0, prompt_ids)]
    for _ in range(20):
        source_results.append(source.append(0, source_results[-1].token_id))
    blob0 = kv.snapshot(0)

    other = Tracer(kv, model, SEEDED)
    occupied = [other.prefill(1, prompt_ids)]
    for _ in range(10):
        occupied.append(other.append(1, occupied[-1].token_id))

    before = ctx.seq_get_data(1)
    tail_before = kv.tail(1)
    calls = _watch_calls(kv, monkeypatch)
    step10 = source_results[10]
    with pytest.raises(ValueError, match="fresh lease"):
        Tracer(kv, model, SEEDED).resume_at(
            1, blob0.blob_id, step10.token_id, step10.rng_state)
    assert calls == [], f"the refused resume reached the context: {calls}"
    assert ctx.seq_get_data(1) == before, "the occupied branch was overwritten"
    assert kv.tail(1) == tail_before


def test_resume_at_forks_into_fresh_lease(ctx: Context, model: Model,
                                          prompt_ids: list[int], tmp_path: Path,
                                          monkeypatch) -> None:
    """A different sequence is a fork: a fresh lease gets the cells, the source stays."""
    from engine.kv_manager import SeqPool

    pool = SeqPool(ctx.n_seq_max, ctx)
    kv = KVManager(ctx, pool=pool, spill_dir=tmp_path / "fork")
    try:
        src = pool.acquire()
        tracer = Tracer(kv, model, SEEDED)
        results = [tracer.prefill(src, prompt_ids)]
        blob = None
        for _ in range(7):
            results.append(tracer.append(src, results[-1].token_id))
            if len(results) == 5:
                blob = kv.snapshot(src)
        assert blob is not None and blob.seq_id == src
        step4 = results[4]
        source_before = ctx.seq_get_data(src)
        tail_before = kv.tail(src)
        forks: list[int] = []
        real_fork = kv.fork_from_blob

        def counting_fork(dst_seq: int, blob_arg) -> None:
            forks.append(dst_seq)
            real_fork(dst_seq, blob_arg)

        monkeypatch.setattr(kv, "fork_from_blob", counting_fork)
        fresh = pool.acquire()
        assert kv.tail(fresh) is None
        forked = Tracer(kv, model, SEEDED)
        branch = forked.resume_at(fresh, blob.blob_id, step4.token_id, step4.rng_state)
        assert forks == [fresh], "a cross-sequence resume must go through fork_from_blob"
        assert branch.token_id == results[5].token_id
        replayed = [branch.token_id]
        for _ in range(len(results) - 6):
            replayed.append(forked.append(fresh, replayed[-1]).token_id)
        assert replayed == [r.token_id for r in results[5:]]
        assert ctx.seq_get_data(src) == source_before, "the source branch was touched"
        assert kv.tail(src) == tail_before
    finally:
        kv.close()


def test_blob_gone_raises(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    tracer = Tracer(kv, model, SEEDED)
    first = tracer.prefill(0, prompt_ids)
    tracer.append(0, first.token_id)
    blob = kv.snapshot(0)
    kv.drop(blob.blob_id)
    with pytest.raises(BlobGone) as err:
        Tracer(kv, model, SEEDED).resume_at(0, blob.blob_id, first.token_id, first.rng_state)
    message = str(err.value)
    assert blob.blob_id in message and "seq 0" in message
    assert isinstance(err.value, RuntimeError)


def test_tracer_exposes_no_context(tracer: Tracer) -> None:
    """The tracer may hold the manager and the model, never the engine context."""
    direct = [v for v in vars(tracer).values() if isinstance(v, Context)]
    assert direct == [], f"Tracer attributes are a Context: {direct}"
    nested = []
    for value in vars(tracer).values():
        if isinstance(value, Context) or not hasattr(value, "__dict__"):
            continue
        nested += [f"{name}={attr}" for name, attr in vars(value).items()
                   if not name.startswith("_") and isinstance(attr, Context)]
    assert nested == [], f"a public attribute one level down is a Context: {nested}"


def test_set_config_reseed_controls_the_draw(kv: KVManager, model: Model,
                                             prompt_ids: list[int]) -> None:
    """reseed=True restarts the config's stream; reseed=False keeps sampling onward."""
    seed11 = replace(SEEDED, seed=11)
    reference = Tracer(kv, model, seed11).prefill(0, prompt_ids)

    reseeded = Tracer(kv, model, SEEDED)
    reseeded.prefill(1, prompt_ids)              # consume the SEEDED stream
    reseeded.set_config(seed11, reseed=True)
    assert reseeded.prefill(2, prompt_ids).token_id == reference.token_id

    keep = Tracer(kv, model, SEEDED)
    first = keep.prefill(3, prompt_ids)
    keep.set_config(seed11, reseed=False)        # keep the current stream
    twin = Tracer(kv, model, SEEDED)
    twin_first = twin.prefill(4, prompt_ids)
    assert first.token_id == twin_first.token_id
    assert keep.append(3, first.token_id).token_id == twin.append(
        4, twin_first.token_id).token_id


def test_identity_config_reuses_one_distribution(kv: KVManager, model: Model,
                                                 prompt_ids: list[int],
                                                 monkeypatch) -> None:
    """Native softmax is skipped only when cfg's mask chain is a no-op."""
    import engine.tracer as tracer_module

    real = tracer_module.softmax
    calls: list[int] = []

    def counting_softmax(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(tracer_module, "softmax", counting_softmax)
    identity = SamplerConfig(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, seed=0)
    Tracer(kv, model, identity).prefill(0, prompt_ids)
    assert calls == [], "the no-op config must reuse build_probs' array"
    Tracer(kv, model, GREEDY).prefill(1, prompt_ids)
    assert len(calls) == 1, "a non-identity config needs one native softmax"


def test_step_cost_split(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    """One build_probs per step: measure it against the sampler on the real row."""
    Tracer(kv, model, GREEDY).prefill(0, prompt_ids)
    logits = kv.last_logits()
    assert logits.shape == (GATE_VOCAB,)
    builds, draws = [], []
    probs = None
    for _ in range(20):
        t0 = time.perf_counter()
        probs = build_probs(logits, TELEMETRY_CFG)
        builds.append((time.perf_counter() - t0) * 1e3)
    rng = make_rng(3)
    for _ in range(20):
        t0 = time.perf_counter()
        sample(probs, rng)
        draws.append((time.perf_counter() - t0) * 1e3)
    print(f"\nbuild_probs {statistics.median(builds):.3f} ms, sample "
          f"{statistics.median(draws):.3f} ms over {GATE_VOCAB} tokens")
    assert statistics.median(builds) < 50.0 and statistics.median(draws) < 10.0
