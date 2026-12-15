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


def _run(tracer: Tracer, seq: int, prompt: list[int], steps: int) -> list[StepResult]:
    results = [tracer.prefill(seq, prompt)]
    for _ in range(steps - 1):
        results.append(tracer.append(seq, results[-1].token_id))
    return results


def test_prefill_returns_first_token(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    tracer = Tracer(kv, model, GREEDY)
    result = tracer.prefill(0, prompt_ids)
    assert result.pos == len(prompt_ids)
    assert result.step_index == 0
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
    assert (second.step_index, third.step_index) == (1, 2)
    assert kv.tail(0) == len(prompt_ids) + 1


def test_telemetry_fields(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    tracer = Tracer(kv, model, TELEMETRY_CFG)
    result = tracer.prefill(0, prompt_ids)
    assert len(result.candidates) == 10
    assert [c.rank for c in result.candidates] == list(range(10))
    probs = [c.prob for c in result.candidates]
    assert all(a > b for a, b in zip(probs, probs[1:])), probs
    assert all(isinstance(c, Candidate) for c in result.candidates)
    assert 0.0 < result.entropy <= math.log2(GATE_VOCAB)
    assert result.token_bytes
    assert result.token_text == result.token_bytes.decode("utf-8", "replace")
    assert math.isfinite(result.logit)
    assert result.token_text == model.vocab.token_to_piece(result.token_id).decode(
        "utf-8", "replace")
    assert all(c.text for c in result.candidates), "candidate text not filled"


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


def test_greedy_is_bit_exact(kv: KVManager, model: Model, prompt_ids: list[int]) -> None:
    first = [r.token_id for r in _run(Tracer(kv, model, GREEDY), 0, prompt_ids, 8)]
    second = [r.token_id for r in _run(Tracer(kv, model, GREEDY), 1, prompt_ids, 8)]
    print(f"\ngreedy 8 tokens: {first}")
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
                                        prompt_ids: list[int]) -> None:
    tracer = Tracer(kv, model, SEEDED)
    results = [tracer.prefill(0, prompt_ids)]
    blob = None
    for _ in range(7):
        results.append(tracer.append(0, results[-1].token_id))
        if len(results) == 5:                    # step index 4: snapshot here
            blob = kv.snapshot(0)
    assert blob is not None
    step4 = results[4]
    forked = Tracer(kv, model, SEEDED)
    branch = forked.resume_at(0, blob.blob_id, step4.token_id, step4.rng_state)
    assert branch.step_index == 0
    assert branch.token_id == results[5].token_id, \
        "the parent's post-draw state did not replay the sibling draw"
    replayed = [branch.token_id]
    for _ in range(len(results) - 6):            # steps 6..7 of the original path
        replayed.append(forked.append(0, replayed[-1]).token_id)
    assert replayed == [r.token_id for r in results[5:]], \
        (replayed, [r.token_id for r in results[5:]])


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
