"""The library surface: ``Session``, ``trace`` and ``assert_trace``.

One model for the module; every session is small (n_ctx=256) so the peak stays well
under the budget. The acceptance test for the CI hook is that a one-token edit in a
saved trace is *reported* (step, expected, actual) and that a foreign model is refused
before a single token is decoded.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from engine.llama_bindings import Context, Model, load_libraries
from engine.export import read_meta
from engine.kv_manager import KVManager
from engine.actor import SessionCore
from engine.sampler import SamplerConfig
from engine.tracer import Tracer
from rewindllm import (Session, TraceMismatch, UnsupportedTrace, assert_trace,
                       load_trace, trace)

PROMPT = "Once upon a time"
GEOMETRY = {"n_ctx": 256, "n_seq_max": 2, "max_tokens": 16}


@pytest.fixture(scope="module")
def model(lib_dir: Path, model_path: Path) -> Model:
    load_libraries(lib_dir)
    loaded = Model(model_path)
    yield loaded
    loaded.close()


@pytest.fixture()
def session(model: Model, tmp_path: Path) -> Session:
    made = Session(model=model, prompt=PROMPT, spill_dir=tmp_path / "spill", **GEOMETRY)
    yield made
    made.close()


def _trace(model: Model, tmp_path: Path, n: int = 5):
    return trace(PROMPT, n=n, model=model, spill_dir=tmp_path / "spill", **GEOMETRY)


def _edit(path: Path, mutate) -> Path:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


# -- generation ---------------------------------------------------------------
def test_two_traces_with_the_same_seed_are_identical(model: Model,
                                                     tmp_path: Path) -> None:
    first = _trace(model, tmp_path)
    second = _trace(model, tmp_path)
    assert [node.token_id for node in first.path()] == \
        [node.token_id for node in second.path()]
    assert [node.rng_state for node in first.path()] == \
        [node.rng_state for node in second.path()]
    assert first.fingerprint == second.fingerprint
    assert first.model_desc == model.desc
    assert len(first.path()) == 6                  # the root plus five tokens


def test_step_and_run_build_one_chain(session: Session) -> None:
    one = session.step()
    grown = session.run(3)
    assert [one, *grown] == session.path()[1:]
    for earlier, later in zip([one, *grown], grown):
        assert later.pos == earlier.pos + 1
        assert later.parent_id == earlier.node_id
    assert session.state == "paused"               # stepping never resumes the stream
    assert session.run(0) == []


def test_fork_makes_a_second_child_and_path_shows_the_forced_token(
        session: Session, model: Model) -> None:
    session.run(3)
    parent = session.node("n0002")
    chosen = min(parent.candidates, key=lambda c: (c.prob, c.token_id))
    assert chosen.token_id != parent.token_id
    child = session.fork("n0002", chosen.token_id)
    assert child.parent_id == "n0002"
    assert child.forced_token_id == chosen.token_id
    assert session.path()[-1].node_id == child.node_id
    children = [node for node in session.snapshot()["nodes"]
                if node["parent_id"] == "n0002"]
    assert len(children) == 2


def test_rewind_and_select_move_only_the_cursor(session: Session) -> None:
    session.run(3)
    before = session.snapshot()
    session.rewind("n0002")
    assert session.state == "paused"
    assert [node.node_id for node in session.path()] == ["n0001", "n0002"]
    assert session.select("n0004").node_id == "n0004"
    assert session.snapshot() == before


def test_export_round_trips(session: Session, tmp_path: Path) -> None:
    session.run(2)
    wire = session.snapshot()
    for suffix in (".json", ".sqlite"):
        path = session.export(tmp_path / f"trace{suffix}")
        assert path.is_file()
        loaded = load_trace(path)
        assert loaded["nodes"] == wire["nodes"]
        assert loaded["session_id"] == wire["session_id"]
        assert loaded["edges"] == wire["edges"]


def test_close_is_idempotent_and_terminal(model: Model, tmp_path: Path) -> None:
    session = Session(model=model, prompt=PROMPT, spill_dir=tmp_path / "spill",
                      **GEOMETRY)
    session.close()
    session.close()                                # a second close is a no-op
    for name in ("step", "run", "rewind", "node", "path", "snapshot"):
        with pytest.raises(RuntimeError, match="closed"):
            getattr(session, name)("n0001") if name in ("rewind", "node") else \
                (getattr(session, name)(0) if name == "run" else
                 getattr(session, name)())
    with pytest.raises(RuntimeError, match="closed"):
        session.fork("n0001", 1)
    with pytest.raises(RuntimeError, match="closed"):
        session.export(tmp_path / "nope.json")


def test_a_foreign_thread_is_refused(model: Model, tmp_path: Path) -> None:
    session = Session(model=model, prompt=PROMPT, spill_dir=tmp_path / "spill",
                      **GEOMETRY)
    caught: list[BaseException] = []

    def other() -> None:
        try:
            session.step()
        except BaseException as exc:               # noqa: BLE001 — the test's payload
            caught.append(exc)

    thread = threading.Thread(target=other)
    thread.start()
    thread.join(10)
    assert not thread.is_alive()
    assert len(caught) == 1 and isinstance(caught[0], RuntimeError)
    assert "bound to thread" in str(caught[0])
    session.step()                                 # the owner still works
    session.close()


def test_no_public_attribute_yields_an_engine_object(session: Session) -> None:
    forbidden = (Model, Context, KVManager, Tracer, SessionCore)
    public = [name for name in dir(session) if not name.startswith("_")]
    assert public, "dir() should list the API"
    for name in public:
        value = getattr(session, name)
        if callable(value):
            continue
        assert not isinstance(value, forbidden), f"{name} leaks {type(value).__name__}"
    for name in vars(session):
        # internals may hold the engine objects; what matters is that they are private
        assert name.startswith("_"), f"public instance attribute {name}"


def test_the_context_manager_closes_on_exception(model: Model,
                                                 tmp_path: Path) -> None:
    session: Session
    with pytest.raises(RuntimeError, match="boom"):
        with Session(model=model, prompt=PROMPT, spill_dir=tmp_path / "spill",
                     **GEOMETRY) as session:
            session.step()
            raise RuntimeError("boom")
    with pytest.raises(RuntimeError, match="closed"):
        session.step()


# -- assert_trace --------------------------------------------------------------
def test_assert_trace_passes_on_its_own_trace(model: Model, tmp_path: Path) -> None:
    saved = _trace(model, tmp_path).save(tmp_path / "ok.json")
    result = assert_trace(saved, model=model)
    assert result.ok and result.mismatch == ""
    assert result.checked == len(load_trace(saved)["nodes"])
    assert result.first_step is None and result.expected is None


def test_assert_trace_reports_an_edited_token(model: Model, tmp_path: Path) -> None:
    saved = _trace(model, tmp_path).save(tmp_path / "edited.json")
    payload = load_trace(saved)
    original = payload["nodes"][2]["token_id"]
    edited = _edit(saved, lambda data: data["nodes"][2].__setitem__(
        "token_id", original + 1))
    result = assert_trace(edited, model=model)
    assert not result.ok
    assert result.first_step == 2 and result.checked == 3
    assert result.expected == original + 1 and result.actual == original
    assert "step 2" in result.mismatch and str(original) in result.mismatch


def test_assert_trace_at_checks_only_the_first_steps(model: Model,
                                                     tmp_path: Path) -> None:
    saved = _trace(model, tmp_path).save(tmp_path / "late.json")
    _edit(saved, lambda data: data["nodes"][4].__setitem__(
        "token_id", data["nodes"][4]["token_id"] + 1))
    assert assert_trace(saved, model=model).ok is False
    early = assert_trace(saved, model=model, at=3)
    assert early.ok and early.checked == 3


def test_a_changed_fingerprint_raises_before_any_decode(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved = _trace(model, tmp_path, n=4).save(tmp_path / "guard.json")
    _edit(saved, lambda data: data["meta"].__setitem__("fingerprint", "0" * 16))
    decodes: list[int] = []
    real = KVManager.decode

    def counting(self, *args, **kwargs):
        decodes.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(KVManager, "decode", counting)
    with pytest.raises(TraceMismatch, match="fingerprint"):
        assert_trace(saved, model=model)
    assert decodes == [], "a fingerprint mismatch must be caught before any decode"


def test_a_changed_model_description_names_both(monkeypatch: pytest.MonkeyPatch,
                                                model: Model, tmp_path: Path) -> None:
    saved = _trace(model, tmp_path, n=3).save(tmp_path / "desc.json")
    _edit(saved, lambda data: data["meta"].__setitem__("model_desc", "some other model"))
    with pytest.raises(TraceMismatch, match="some other model") as caught:
        assert_trace(saved, model=model)
    assert model.desc in str(caught.value)


# -- polish: what a trace must be able to prove --------------------------------
def test_assert_trace_refuses_a_forked_trace(model: Model, tmp_path: Path) -> None:
    """A forced token was decoded, not drawn: asserting it would report a false change."""
    with Session(model=model, prompt=PROMPT, spill_dir=tmp_path / "spill",
                 **GEOMETRY) as session:
        session.run(3)
        parent = session.node("n0002")
        chosen = min(parent.candidates, key=lambda c: (c.prob, c.token_id))
        session.fork("n0002", chosen.token_id)
        saved = session.export(tmp_path / "forked.json")
    with pytest.raises(UnsupportedTrace) as caught:
        assert_trace(saved, model=model)
    message = str(caught.value)
    assert "forced token" in message
    assert str(chosen.token_id) in message
    assert "rewindllm diff" in message
    # a prefix that stops before the fork is still checkable
    assert assert_trace(saved, model=model, at=1).ok


def test_assert_trace_uses_the_geometry_recorded_in_meta(model: Model,
                                                         tmp_path: Path) -> None:
    saved = trace(PROMPT, n=3, model=model, n_ctx=512, n_seq_max=2, max_tokens=16,
                  spill_dir=tmp_path / "spill").save(tmp_path / "wide.json")
    result = assert_trace(saved, model=model)          # no geometry passed by the caller
    assert result.ok and result.mismatch == ""
    assert result.checked == 4
    assert read_meta(saved)["n_ctx"] == "512"


def test_a_trace_without_geometry_is_refused_before_any_decode(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved = _trace(model, tmp_path, n=3).save(tmp_path / "old.json")
    _edit(saved, lambda data: (data["meta"].pop("n_ctx"),
                               data["meta"].pop("n_seq_max")))
    decodes: list[int] = []
    real = KVManager.decode

    def counting(self, *args, **kwargs):
        decodes.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(KVManager, "decode", counting)
    with pytest.raises(UnsupportedTrace, match="predates the geometry"):
        assert_trace(saved, model=model)
    assert decodes == [], "a geometry-less trace must be refused before any decode"


def test_an_edited_geometry_fails_the_fingerprint_check(model: Model,
                                                        tmp_path: Path) -> None:
    saved = _trace(model, tmp_path, n=2).save(tmp_path / "edited-geometry.json")
    _edit(saved, lambda data: data["meta"].__setitem__("n_ctx", "512"))
    with pytest.raises(TraceMismatch) as caught:
        assert_trace(saved, model=model)
    message = str(caught.value)
    assert "fingerprint" in message and "n_ctx=512" in message


def test_meta_geometry_does_not_change_a_diff(model: Model, tmp_path: Path) -> None:
    """meta is metadata: two traces that differ only there describe the same tokens."""
    from dataclasses import asdict

    from engine.diff import diff_paths, divergence_summary

    saved = _trace(model, tmp_path, n=3).save(tmp_path / "diff-base.json")
    left = json.loads(saved.read_text(encoding="utf-8"))
    right = json.loads(saved.read_text(encoding="utf-8"))
    right["meta"]["n_ctx"] = "512"
    right["meta"]["n_seq_max"] = "3"
    assert left["meta"] != right["meta"]
    assert asdict(diff_paths(left, right)) == asdict(diff_paths(left, left))
    assert divergence_summary(diff_paths(left, right)) == \
        divergence_summary(diff_paths(left, left))


def test_an_unknown_schema_is_a_clear_error(model: Model, tmp_path: Path) -> None:
    saved = _trace(model, tmp_path, n=2).save(tmp_path / "future.json")
    _edit(saved, lambda data: data.__setitem__("schema", "rewindllm.trace/9"))
    with pytest.raises(ValueError, match="schema"):
        assert_trace(saved, model=model)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        assert_trace(broken, model=model)
