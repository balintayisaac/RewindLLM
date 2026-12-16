"""Bindings gate: the ctypes layer must load, tokenize, decode, and free cleanly.

Every number asserted here was measured on the gate model
(`qwen2.5-0.5b-instruct-q8_0.gguf`, 24 layers, vocab 151,936). If a different model
answers, these assertions fail loudly rather than silently passing (checklist T3).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.llama_bindings import Context, Model, load_libraries

GATE_VOCAB = 151_936
PROMPT = "<|im_start|>user\nhello<|im_end|>"


@pytest.fixture(scope="module")
def model(lib_dir: Path, model_path: Path) -> Model:
    load_libraries(lib_dir)
    m = Model(model_path)
    yield m
    m.close()


@pytest.fixture()
def ctx(model: Model) -> Context:
    c = Context(model, n_ctx=256, n_batch=64)
    yield c
    c.close()


def test_model_dims(model: Model) -> None:
    assert model.n_layer == 24
    assert model.n_head == 14
    assert model.n_head_kv == 2
    assert model.n_embd == 896
    assert model.head_dim == 64
    assert model.n_ctx_train == 32768
    assert model.vocab.n_tokens == GATE_VOCAB
    # derived / descriptive accessors must be self-consistent
    assert model.n_swa == 0  # qwen2 has no sliding window
    assert model.n_params > 0
    assert model.rope_type == 2  # LLAMA_ROPE_TYPE_NEOX — qwen2 rotates non-interleaved
    assert model.desc


def test_meta_roundtrip(model: Model) -> None:
    meta = model.meta
    assert meta, "meta dict is empty"
    print(f"general.architecture = {meta.get('general.architecture')!r} "
          f"({len(meta)} keys)")
    assert "general.architecture" in meta
    assert meta["general.architecture"].strip()
    # architecture dims must come from the C API, not from meta strings
    assert int(meta["qwen2.block_count"]) == model.n_layer


def test_tokenize_detokenize_roundtrip(model: Model) -> None:
    ids = model.vocab.tokenize(PROMPT, add_special=False)
    assert ids, "tokenizer returned no tokens"
    pieces = b"".join(model.vocab.token_to_piece(t) for t in ids)
    assert pieces.decode("utf-8") == PROMPT


def test_decode_single_token(ctx: Context) -> None:
    ctx.decode([11], 0, 0)
    logits = ctx.last_logits()
    assert logits.shape == (GATE_VOCAB,)
    assert logits.dtype == np.float32
    assert np.isfinite(logits).all()
    assert not np.all(logits == logits[0]), "logits are constant — wrong pointer?"


def test_last_logits_is_a_copy(ctx: Context) -> None:
    ctx.decode([11], 0, 0)
    first = ctx.last_logits()
    snapshot = first.copy()
    ctx.decode([12], 1, 0)
    assert np.array_equal(first, snapshot), "last_logits() returned a live view of C memory"


def test_decode_200_tokens_chunks(model: Model) -> None:
    # capacity is n_ctx // n_seq_max, so give the sequence room for 200 tokens
    ctx = Context(model, n_ctx=512, n_batch=64, n_ubatch=64, n_seq_max=2)
    try:
        tokens = [11 + (i % 40) for i in range(200)]
        ctx.decode(tokens, 0, 0)  # must chunk into 64-token slices, not raise
        logits = ctx.last_logits()
        assert logits.shape == (GATE_VOCAB,)
        assert np.isfinite(logits).all()
    finally:
        ctx.close()


def test_seq_cp_config(model: Model) -> None:
    ctx = Context(model, n_ctx=256, n_seq_max=4)
    try:
        # b6500 reports 20 bytes for a pristine sequence — the state header is
        # never zero, so "empty" is measured against an untouched slot, not 0.
        pristine = ctx.seq_get_size(2)
        ctx.decode([11, 12, 13], 0, 0)
        assert ctx.seq_get_size(0) > pristine
        assert ctx.seq_get_size(1) == pristine
        ctx.seq_cp(0, 1)
        assert ctx.seq_get_size(1) == ctx.seq_get_size(0)
        assert ctx.seq_get_size(2) == pristine
    finally:
        ctx.close()


def test_seq_rm_and_blob_roundtrip(model: Model) -> None:
    ctx = Context(model, n_ctx=256, n_seq_max=2)
    try:
        pristine = ctx.seq_get_size(0)
        ctx.decode([11, 12, 13], 0, 0)
        blob = ctx.seq_get_data(0)
        assert len(blob) == ctx.seq_get_size(0) > pristine
        assert ctx.seq_rm(0, 0, -1) is True
        assert ctx.seq_get_size(0) == pristine
        assert ctx.seq_set_data(blob, 0) == len(blob)
        assert ctx.seq_get_size(0) == len(blob)
    finally:
        ctx.close()


def test_seq_set_data_rejects_truncated_buffer(ctx: Context) -> None:
    """A short write from llama.cpp must raise, never be silently ignored.

    `llama_state_seq_set_data` returns the number of bytes consumed and returns 0
    for a truncated buffer. Discarding that return value hid a restore that did
    nothing at all (Task 3 review, BLOCKING 1).
    """
    ctx.decode([11 + (i % 40) for i in range(16)], 0, 0)
    blob = ctx.seq_get_data(0)
    with pytest.raises(RuntimeError, match="truncated"):
        ctx.seq_set_data(blob[:-1000], 1)


def test_context_decode_rejects_past_capacity(model: Model) -> None:
    """b6500 silently accepts a past-capacity decode at small n_ctx (measured at
    32 and 64); the binding must refuse it before llama.cpp touches the cache."""
    ctx = Context(model, n_ctx=64, n_batch=64, n_ubatch=64, n_seq_max=1)
    try:
        ctx.decode([11 + (i % 40) for i in range(64)], 0, 0)
        with pytest.raises(ValueError, match="capacity"):
            ctx.decode([42], 64, 0)
        with pytest.raises(ValueError, match="capacity"):
            ctx.decode([42, 43], 63, 0)
        with pytest.raises(ValueError, match="capacity"):
            ctx.decode([42], -1, 0)
        assert ctx.seq_get_size(0) > 0
    finally:
        ctx.close()


def test_seq_cp_is_full_buffer_only(ctx: Context) -> None:
    """b6500 aborts the process on a partial copy (GGML_ASSERT), so the range
    arguments are gone: only the full-buffer copy can be requested."""
    ctx.decode([11, 12, 13], 0, 0)
    with pytest.raises(TypeError):
        ctx.seq_cp(0, 1, 0, 2)  # type: ignore[call-arg]
    ctx.seq_cp(0, 1)            # the only supported form
    assert ctx.seq_get_size(1) == ctx.seq_get_size(0)


def test_seq_rm_rejects_partial_range(ctx: Context) -> None:
    """The manager's tail invariant needs a suffix truncation, not cell surgery."""
    ctx.decode([11, 12, 13], 0, 0)
    with pytest.raises(ValueError, match="partial seq_rm"):
        ctx.seq_rm(0, 0, 2)
    assert ctx.seq_rm(0, 2, -1) is True
    assert ctx.seq_get_size(0) < 3 * 12_000    # positions 0..1 only


def test_context_close_is_idempotent_and_frees(model: Model) -> None:
    ctx = Context(model, n_ctx=64)
    ctx.decode([11], 0, 0)
    ctx.close()
    ctx.close()  # second close must be a no-op, not a double free
    with pytest.raises(RuntimeError):
        ctx.decode([11], 0, 0)


def _run_isolated(body: str, lib_dir: Path, model_path: Path) -> "subprocess.CompletedProcess[str]":
    """Run `body` in a child process with the model/context imports already done.

    Both lifecycle tests below need a *second* Model while the module-scoped one
    is alive; on this 2 GB box that doubles the suite's RSS (measured 1.18 GB), so
    they run in a child process instead. The assertions are unchanged.
    """
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    script = "\n".join([
        "import sys",
        f"sys.path.insert(0, {str(root)!r})",
        "from pathlib import Path",
        "from engine.llama_bindings import Context, Model, load_libraries",
        f"load_libraries(Path({str(lib_dir)!r}))",
        f"model_path = {str(model_path)!r}",
        body,
    ])
    proc = subprocess.run([sys.executable, "-c", script], cwd=root,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    # A child that prints to stderr and still exits 0 must fail the harness: llama
    # logs are silenced, so any banner (Traceback/Error/error/failed or otherwise)
    # means the assertion inside the child did not really hold.
    assert proc.stderr == "", f"child wrote to stderr: {proc.stderr!r}"
    return proc


def test_isolated_harness_rejects_stderr(lib_dir: Path, model_path: Path) -> None:
    """A child that writes to stderr must fail the harness even when it exits 0."""
    with pytest.raises(AssertionError, match="stderr"):
        _run_isolated("import sys\nprint('oops', file=sys.stderr)\n", lib_dir, model_path)


def test_model_close(lib_dir: Path, model_path: Path) -> None:
    proc = _run_isolated("""
m = Model(model_path)
assert m.vocab.n_tokens == 151_936
m.close()
m.close()  # idempotent
try:
    _ = m.vocab
except RuntimeError:
    print("closed-ok")
else:
    raise SystemExit("Model.vocab survived close()")
""", lib_dir, model_path)
    assert proc.returncode == 0, proc.stderr
    assert "closed-ok" in proc.stdout


def test_context_after_model_close_raises(lib_dir: Path, model_path: Path) -> None:
    """Closing the model under a live context must raise, not segfault.

    llama_context borrows the model's memory, so this was a real use-after-free
    (reviewer reproduced exit 139) until _h() started checking the model. Runs in
    a child process for the same RSS reason as test_model_close.
    """
    proc = _run_isolated("""
m = Model(model_path)
c = Context(m, n_ctx=64, n_batch=64, n_ubatch=8, n_seq_max=1)
c.decode([11], 0, 0)
m.close()
try:
    c.decode([11], 1, 0)
except RuntimeError as exc:
    assert "Model was closed" in str(exc), exc
    print("raised-ok")
else:
    raise SystemExit("decode after Model.close() did not raise")
c.close()
""", lib_dir, model_path)
    assert proc.returncode == 0, proc.stderr
    assert "raised-ok" in proc.stdout


def test_abi_validation_raises_on_drift() -> None:
    """The guard must be a raise, not an assert: `python -O` strips asserts."""
    import engine.llama_bindings as b
    bad = {b.LlamaContextParams: (121, {})}
    with pytest.raises(b.ABIDrift, match="expected 121"):
        b._validate_abi(bad)
    bad_offset = {b.LlamaBatch: (56, {"logits": 47})}
    with pytest.raises(b.ABIDrift, match="offset 48, expected 47"):
        b._validate_abi(bad_offset)


def test_import_survives_optimized_mode() -> None:
    """Importing under -O must still work (and still validate)."""
    import subprocess
    import sys
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, "-O", "-c", "import engine.llama_bindings"],
                          cwd=root, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
