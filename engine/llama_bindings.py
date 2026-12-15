"""ctypes bindings for the prebuilt llama.cpp **b6500** shared libraries.

Everything above trusts that a struct layout is right, a buffer has one owner,
and a decode either succeeds or raises. Measured b6500 rules — do not "improve"
them without re-probing:

* Load order: ``libggml-base.so`` -> ``libggml.so`` (both ``RTLD_GLOBAL``) ->
  ``ggml_backend_load_all_from_path(<lib dir>)`` -> ``libllama.so``; the
  no-arg ``ggml_backend_load_all()`` does not find the backend plugins.
* ``llama_batch_init`` leaves every member uninitialised — zero all
  ``logits[i]``, set 1 only where output is wanted; ``llama_get_logits_ith``
  takes a *batch index*, so with only the final token flagged pass ``-1``
  (``0`` gives "invalid logits id" and a NULL pointer).
* ``llama_tokenize`` returns the negated required length when the buffer is too
  small; ``llama_model_n_vocab`` does not exist — use ``llama_vocab_n_tokens``.

Ownership: one ``llama_batch_free`` per ``llama_batch_init``; idempotent
``close()`` plus a ``__del__`` net on every Model and Context.
"""
from __future__ import annotations

import ctypes
import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

DEFAULT_LIB_DIR = Path(__file__).resolve().parents[1] / "third_party" / "llama-b6500" / "lib"

# Short aliases for the ctypes types used by the b6500 signatures.
i8, i32, u32, i64, u64, sz = (ctypes.c_int8, ctypes.c_int32, ctypes.c_uint32,
                              ctypes.c_int64, ctypes.c_uint64, ctypes.c_size_t)
u8, f32, cbool = ctypes.c_uint8, ctypes.c_float, ctypes.c_bool
vp, cp, P32 = ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)
P32P, PF32 = ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)), ctypes.POINTER(ctypes.c_float)
PU8 = ctypes.POINTER(ctypes.c_uint8)


# Structures, field by field in exact llama.h order; layout is asserted below.
class LlamaBatch(ctypes.Structure):
    _fields_ = [("n_tokens", i32), ("token", P32), ("embd", PF32), ("pos", P32),
                ("n_seq_id", P32), ("seq_id", P32P), ("logits", ctypes.POINTER(i8))]


class LlamaModelParams(ctypes.Structure):
    _fields_ = [("devices", vp), ("tensor_buft_overrides", vp),
                ("n_gpu_layers", i32), ("split_mode", i32), ("main_gpu", i32),
                ("tensor_split", vp), ("progress_callback", vp),
                ("progress_callback_user_data", vp), ("kv_overrides", vp),
                ("vocab_only", cbool), ("use_mmap", cbool), ("use_mlock", cbool),
                ("check_tensors", cbool), ("use_extra_bufts", cbool)]


class LlamaContextParams(ctypes.Structure):
    _fields_ = [("n_ctx", u32), ("n_batch", u32), ("n_ubatch", u32), ("n_seq_max", u32),
                ("n_threads", i32), ("n_threads_batch", i32), ("rope_scaling_type", i32),
                ("pooling_type", i32), ("attention_type", i32), ("flash_attn_type", i32),
                ("rope_freq_base", f32), ("rope_freq_scale", f32), ("yarn_ext_factor", f32),
                ("yarn_attn_factor", f32), ("yarn_beta_fast", f32), ("yarn_beta_slow", f32),
                ("yarn_orig_ctx", u32), ("defrag_thold", f32),
                ("cb_eval", vp), ("cb_eval_user_data", vp), ("type_k", i32), ("type_v", i32),
                ("abort_callback", vp), ("abort_callback_data", vp),
                ("embeddings", cbool), ("offload_kqv", cbool), ("no_perf", cbool),
                ("op_offload", cbool), ("swa_full", cbool), ("kv_unified", cbool)]


class LlamaTokenData(ctypes.Structure):
    _fields_ = [("id", i32), ("logit", f32), ("p", f32)]


class LlamaTokenDataArray(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(LlamaTokenData)), ("size", sz),
                ("selected", i64), ("sorted", cbool)]


class LlamaSamplerChainParams(ctypes.Structure):
    _fields_ = [("no_perf", cbool)]


# ABI guard: numbers from tools/abi_probe.c (real headers, not this file).
# Offsets are checked too — a swapped pair of same-width pointers keeps sizeof
# identical but corrupts every decode.
_ABI: dict[type[ctypes.Structure], tuple[int, dict[str, int]]] = {
    LlamaBatch: (56, {"n_tokens": 0, "token": 8, "embd": 16, "pos": 24, "n_seq_id": 32,
                      "seq_id": 40, "logits": 48}),
    LlamaModelParams: (72, {"devices": 0, "n_gpu_layers": 16, "split_mode": 20,
                            "tensor_split": 32, "progress_callback": 40,
                            "kv_overrides": 56, "vocab_only": 64, "use_extra_bufts": 68}),
    LlamaContextParams: (120, {"n_ctx": 0, "n_batch": 4, "n_ubatch": 8, "n_seq_max": 12,
                               "n_threads": 16, "rope_scaling_type": 24,
                               "flash_attn_type": 36, "rope_freq_base": 40,
                               "yarn_orig_ctx": 64, "defrag_thold": 68, "cb_eval": 72,
                               "type_k": 88, "abort_callback": 96, "embeddings": 112,
                               "offload_kqv": 113, "swa_full": 116, "kv_unified": 117}),
    LlamaTokenData: (12, {}), LlamaTokenDataArray: (32, {}), LlamaSamplerChainParams: (1, {}),
}
class ABIDrift(RuntimeError):
    """The loaded llama.cpp disagrees with this module's struct declarations."""


def _validate_abi(table: dict[type[ctypes.Structure], tuple[int, dict[str, int]]]) -> None:
    """Raise ABIDrift unless every declared size and offset matches our ctypes classes.

    Deliberately not `assert`: under `python -O` an assert vanishes, and a vanished ABI
    check means silent memory corruption instead of a loud error.
    """
    for struct, (size, fields) in table.items():
        got_size = ctypes.sizeof(struct)
        if got_size != size:
            raise ABIDrift(
                f"sizeof({struct.__name__}) = {got_size}, expected {size}. "
                "The fetched headers and the ctypes declaration disagree — re-run "
                "scripts/fetch_llama.sh, or update engine/llama_bindings.py for a new tag."
            )
        for field, off in fields.items():
            got = getattr(struct, field).offset
            if got != off:
                raise ABIDrift(f"{struct.__name__}.{field} is at offset {got}, expected {off}")


_validate_abi(_ABI)

_L: Any = SimpleNamespace()          # bound symbols, filled by load_libraries()
_LOADED_FROM: Path | None = None
_LIBS: tuple[ctypes.CDLL, ...] = ()  # keep the .so files mapped for the process

# b6500 does *not* silence stderr for llama_log_set(NULL, NULL): its header says
# NULL means "everything is output on stderr". Install a real no-op callback;
# REWINDLLM_LLAMA_LOG=1 keeps llama.cpp's logs visible instead.
_LOGCB = ctypes.CFUNCTYPE(None, i32, cp, vp)


@_LOGCB
def _discard_llama_log(level: int, text: bytes, user_data: int) -> None:
    """Swallow llama.cpp/ggml log lines; real errors surface as exceptions."""


# Every symbol this layer touches, with its exact signature. A missing restype
# on a pointer-returning function truncates the address to 32 bits and crashes.
_SIGS: dict[str, tuple[list[Any], Any]] = {
    "llama_backend_init": ([], None), "llama_log_set": ([vp, vp], None),
    "llama_model_default_params": ([], LlamaModelParams),
    "llama_context_default_params": ([], LlamaContextParams),
    "llama_model_load_from_file": ([cp, LlamaModelParams], vp),
    "llama_model_free": ([vp], None), "llama_model_desc": ([vp, cp, sz], i32),
    "llama_model_meta_count": ([vp], i32),
    "llama_model_meta_key_by_index": ([vp, i32, cp, sz], i32),
    "llama_model_meta_val_str_by_index": ([vp, i32, cp, sz], i32),
    "llama_print_system_info": ([], cp),
    "llama_model_get_vocab": ([vp], vp),
    "llama_model_n_ctx_train": ([vp], i32), "llama_model_n_embd": ([vp], i32),
    "llama_model_n_layer": ([vp], i32), "llama_model_n_head": ([vp], i32),
    "llama_model_n_head_kv": ([vp], i32), "llama_model_n_swa": ([vp], i32),
    "llama_model_n_params": ([vp], u64), "llama_model_rope_type": ([vp], i32),
    "llama_vocab_n_tokens": ([vp], i32), "llama_vocab_is_eog": ([vp, i32], cbool),
    "llama_tokenize": ([vp, cp, i32, P32, i32, cbool, cbool], i32),
    "llama_token_to_piece": ([vp, i32, cp, i32, i32, cbool], i32),
    "llama_init_from_model": ([vp, LlamaContextParams], vp),
    "llama_free": ([vp], None), "llama_get_memory": ([vp], vp),
    "llama_batch_init": ([i32, i32, i32], LlamaBatch),
    "llama_batch_free": ([LlamaBatch], None),
    "llama_decode": ([vp, LlamaBatch], i32), "llama_get_logits_ith": ([vp, i32], PF32),
    "llama_memory_seq_rm": ([vp, i32, i32, i32], cbool),
    "llama_memory_seq_cp": ([vp, i32, i32, i32, i32], None),
    "llama_state_seq_get_size": ([vp, i32], sz),
    "llama_state_seq_get_data": ([vp, PU8, sz, i32], sz),
    "llama_state_seq_set_data": ([vp, PU8, sz, i32], sz),
}


def load_libraries(lib_dir: Path) -> None:
    """Load the b6500 ggml + llama libraries in the one order that works; idempotent."""
    global _LOADED_FROM, _LIBS
    if _LOADED_FROM is not None:
        return
    lib_dir = Path(lib_dir)
    missing = [n for n in ("libllama.so", "libggml.so", "libggml-base.so")
               if not (lib_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{missing} not found in {lib_dir} — run scripts/fetch_llama.sh first")
    # RTLD_GLOBAL so the backend plugins resolve ggml symbols against these.
    ggml_base = ctypes.CDLL(str(lib_dir / "libggml-base.so"), mode=ctypes.RTLD_GLOBAL)
    ggml = ctypes.CDLL(str(lib_dir / "libggml.so"), mode=ctypes.RTLD_GLOBAL)
    # ggml loads the backend plugins through its own logger, so silence that too
    # before the plugin scan (llama's logger only covers libllama calls).
    ggml_log_set = ggml.ggml_log_set
    ggml_log_set.argtypes, ggml_log_set.restype = [vp, vp], None
    ggml_log_set(None if os.environ.get("REWINDLLM_LLAMA_LOG")
                 else ctypes.cast(_discard_llama_log, vp), None)
    load_all_from_path = ggml.ggml_backend_load_all_from_path
    load_all_from_path.argtypes, load_all_from_path.restype = [cp], None
    load_all_from_path(str(lib_dir).encode())
    reg_count = ggml.ggml_backend_reg_count
    reg_count.argtypes, reg_count.restype = [], sz
    if reg_count() == 0:
        raise RuntimeError(
            f"no backends are loaded after ggml_backend_load_all_from_path({lib_dir})")
    llama = ctypes.CDLL(str(lib_dir / "libllama.so"), mode=ctypes.RTLD_GLOBAL)
    for name, (argtypes, restype) in _SIGS.items():
        fn = getattr(llama, name)
        fn.argtypes, fn.restype = argtypes, restype
        setattr(_L, name, fn)
    if os.environ.get("REWINDLLM_LLAMA_LOG"):
        _L.llama_log_set(None, None)              # default logger -> stderr
    else:
        _L.llama_log_set(ctypes.cast(_discard_llama_log, vp), None)
    _L.llama_backend_init()                       # no arguments in b6500
    _LIBS = (ggml_base, ggml, llama)
    _LOADED_FROM = lib_dir


def _ensure_loaded() -> None:
    if _LOADED_FROM is None:
        load_libraries(DEFAULT_LIB_DIR)


_LIB_INFO: str | None = None


def library_info() -> str:
    """``llama_print_system_info()`` — the loaded library's build/runtime banner.

    Part of the KV blob fingerprint: a swapped or differently-built `.so` can
    change numerics without changing the model file.
    """
    global _LIB_INFO
    _ensure_loaded()
    if _LIB_INFO is None:
        raw = _L.llama_print_system_info()
        _LIB_INFO = raw.decode("utf-8", errors="replace") if raw else ""
    return _LIB_INFO


def _read_string(read: Any, what: str, size: int = 4096) -> str:
    """Call a `(buf, buf_size) -> length` accessor, growing on truncation."""
    while size <= 1 << 20:
        buf = ctypes.create_string_buffer(size)
        n = read(buf, size)
        if 0 <= n < size:
            return buf.raw[:n].decode("utf-8", errors="replace")
        if n >= size:        # snprintf-style accessor reported the full length
            size = n + 1
        elif n < -1:         # accessor reported the needed size, negated
            size = -n
        else:                # -1: buffer too small, size unknown
            size *= 16
    raise RuntimeError(f"could not read {what} from llama.cpp (buffer {size} bytes)")


class Vocab:
    """A view over `const struct llama_vocab *`, owned by its :class:`Model`."""

    def __init__(self, model: Model, ptr: int) -> None:
        self._model, self._ptr = model, ptr      # keep the owning model alive

    def _h(self) -> int:
        if not self._ptr or not self._model._ptr:
            raise RuntimeError("Vocab is invalid: its Model has been closed")
        return self._ptr

    @property
    def n_tokens(self) -> int:
        return int(_L.llama_vocab_n_tokens(self._h()))

    def tokenize(self, text: str, add_special: bool = True) -> list[int]:
        """Encode `text`. Special tokens (ChatML, BOS) are parsed, not escaped."""
        vocab, data = self._h(), text.encode("utf-8")
        n = _L.llama_tokenize(vocab, data, len(data), None, 0, add_special, True)
        if n == -2**31:
            raise RuntimeError("llama_tokenize reported int32 overflow")
        n = -n if n < 0 else n
        for _ in range(3):  # the second pass can still ask for a bigger buffer
            if n == 0:
                return []
            buf = (i32 * n)()
            got = _L.llama_tokenize(vocab, data, len(data), buf, n, add_special, True)
            if got >= 0:
                return [int(t) for t in buf[:got]]
            if -got <= n:
                raise RuntimeError(f"llama_tokenize failed (need={-got}, cap={n})")
            n = -got
        raise RuntimeError("llama_tokenize did not converge on a buffer size")

    def token_to_piece(self, token_id: int) -> bytes:
        """Token id -> raw bytes; special tokens render as their original text."""
        vocab, size = self._h(), 32
        for _ in range(4):
            buf = ctypes.create_string_buffer(size)
            n = _L.llama_token_to_piece(vocab, int(token_id), buf, size, 0, True)
            if n >= 0:
                return bytes(buf.raw[:n])
            size = -n
            if size <= 0:
                break
        raise RuntimeError(f"llama_token_to_piece({token_id}) failed")

    def is_eog(self, token_id: int) -> bool:
        return bool(_L.llama_vocab_is_eog(self._h(), int(token_id)))


class Model:
    """A loaded GGUF. Owns the model handle; `close()` is idempotent."""

    def __init__(self, path: str | Path, n_gpu_layers: int = 0) -> None:
        _ensure_loaded()
        self._path = str(path)
        if not Path(self._path).is_file():
            raise FileNotFoundError(f"GGUF not found: {self._path}")
        params = _L.llama_model_default_params()   # mutate defaults, never rebuild
        params.n_gpu_layers = n_gpu_layers
        self._ptr = _L.llama_model_load_from_file(self._path.encode(), params)
        self._meta: dict[str, str] | None = None
        if not self._ptr:
            raise RuntimeError(f"llama_model_load_from_file failed for {self._path}")
        self._vocab = Vocab(self, _L.llama_model_get_vocab(self._ptr))
        if not self._vocab._ptr:
            self.close()
            raise RuntimeError("llama_model_get_vocab returned NULL")

    def _h(self) -> int:
        if not self._ptr:
            raise RuntimeError("Model is closed")
        return self._ptr

    @property
    def vocab(self) -> Vocab:
        self._h()
        return self._vocab

    # Architecture dims come from the C API, never from meta strings.
    @property
    def n_layer(self) -> int:
        return int(_L.llama_model_n_layer(self._h()))
    @property
    def n_head(self) -> int:
        return int(_L.llama_model_n_head(self._h()))
    @property
    def n_head_kv(self) -> int:
        return int(_L.llama_model_n_head_kv(self._h()))
    @property
    def n_embd(self) -> int:
        return int(_L.llama_model_n_embd(self._h()))
    @property
    def n_ctx_train(self) -> int:
        return int(_L.llama_model_n_ctx_train(self._h()))
    @property
    def n_params(self) -> int:
        return int(_L.llama_model_n_params(self._h()))
    @property
    def rope_type(self) -> int:
        return int(_L.llama_model_rope_type(self._h()))
    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head
    @property
    def n_swa(self) -> int:
        """Sliding-window size, or 0 when the model has no SWA layers."""
        return int(_L.llama_model_n_swa(self._h()))

    @property
    def desc(self) -> str:
        model = self._h()
        return _read_string(lambda b, s: _L.llama_model_desc(model, b, s), "model description")

    @property
    def source(self) -> tuple[str, int]:
        """``(path, file size)`` — the weights identity a KV blob is only valid for.

        Two GGUFs with identical dimensions produce different logits; without the
        file identity in the KV fingerprint they would be mutually restorable.
        """
        return (self._path, os.stat(self._path).st_size)

    @property
    def meta(self) -> dict[str, str]:
        """Every key/value pair in the GGUF metadata, in file order."""
        model = self._h()
        if self._meta is None:
            self._meta = {}
            for i in range(int(_L.llama_model_meta_count(model))):
                key = _read_string(lambda b, s, i=i: _L.llama_model_meta_key_by_index(
                    model, i, b, s), f"meta key #{i}")
                self._meta[key] = _read_string(
                    lambda b, s, i=i: _L.llama_model_meta_val_str_by_index(model, i, b, s),
                    f"meta value for {key!r}")
        return self._meta

    def close(self) -> None:
        ptr, self._ptr = getattr(self, "_ptr", None), None
        if ptr:
            _L.llama_model_free(ptr)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 — never raise from a finaliser
            pass


class Context:
    """A llama_context with one reusable ``llama_batch``.

    ``decode()`` chunks any token list into slices of at most ``n_batch`` and
    flags a logit only on the last token of the last slice, so a 200-token
    prompt at n_batch=64 becomes four decodes and one output row.
    """

    def __init__(self, model: Model, n_ctx: int = 1024, n_batch: int = 64,
                 n_ubatch: int = 64, n_seq_max: int = 8, n_threads: int = 4) -> None:
        model._h()  # raises if the model is closed
        if n_batch <= 0 or n_ubatch <= 0 or n_batch < n_ubatch:
            raise ValueError(f"invalid batch sizes: n_batch={n_batch} n_ubatch={n_ubatch}")
        self._model, self._n_batch = model, int(n_batch)   # keeps model + vocab alive
        self._n_ctx, self._n_seq_max = int(n_ctx), int(n_seq_max)
        self._n_ubatch, self._n_threads = int(n_ubatch), int(n_threads)
        self._n_vocab = model.vocab.n_tokens
        self._ctx = self._mem = self._batch = None
        self._has_logits = False
        params = _L.llama_context_default_params()   # mutate defaults, never rebuild
        params.n_ctx, params.n_batch = n_ctx, n_batch
        params.n_ubatch, params.n_seq_max = n_ubatch, n_seq_max
        params.n_threads = params.n_threads_batch = n_threads
        self._ctx = _L.llama_init_from_model(model._ptr, params)
        if not self._ctx:
            raise RuntimeError("llama_init_from_model returned NULL")
        self._mem = _L.llama_get_memory(self._ctx)
        if not self._mem:
            self.close()
            raise RuntimeError("llama_get_memory returned NULL")
        self._batch = _L.llama_batch_init(self._n_batch, 0, 1)
        if not self._batch.token:
            self.close()
            raise RuntimeError("llama_batch_init returned an empty batch")

    def _h(self) -> int:
        if not self._ctx:
            raise RuntimeError("Context is closed")
        # llama_context borrows the model's memory; decoding after Model.close() is a
        # use-after-free that segfaults the process (proven by the Task 1 reviewer).
        if not self._model._ptr:
            raise RuntimeError("Context's Model was closed before the Context")
        return self._ctx

    @property
    def model(self) -> Model:
        """The model this context was built from (dims come from its C API)."""
        return self._model

    @property
    def n_ctx(self) -> int:
        return self._n_ctx

    @property
    def n_batch(self) -> int:
        return self._n_batch

    @property
    def n_seq_max(self) -> int:
        return self._n_seq_max

    @property
    def n_ubatch(self) -> int:
        return self._n_ubatch

    @property
    def n_threads(self) -> int:
        return self._n_threads

    @property
    def capacity(self) -> int:
        """Tokens one sequence can hold: ``n_ctx // n_seq_max`` (b6500 partitions the
        cells across sequences). llama.cpp only enforces this once n_ctx is large."""
        return self._n_ctx // self._n_seq_max

    def decode(self, tokens: Sequence[int], pos0: int, seq_id: int,
               logits_last: bool = True) -> None:
        """Decode `tokens` at positions `pos0..` into `seq_id`, chunked by n_batch.

        The request is validated against one sequence's capacity first: b6500 is
        permissive at small ``n_ctx`` (measured at 32 and 64 cells) and would
        otherwise accept an overflow that the KV manager cannot model.
        """
        todo = [int(t) for t in tokens]
        if not todo:
            raise ValueError("decode() requires at least one token")
        capacity = self.capacity
        if int(pos0) < 0 or int(pos0) + len(todo) > capacity:
            raise ValueError(
                f"decode(pos0={pos0}, n_tokens={len(todo)}) does not fit one sequence: "
                f"positions [{pos0}, {int(pos0) + len(todo) - 1}] vs capacity "
                f"{capacity} cells (n_ctx={self._n_ctx} // n_seq_max={self._n_seq_max})")
        ctx, batch = self._h(), self._batch
        assert batch is not None
        self._has_logits = False
        for start in range(0, len(todo), self._n_batch):
            chunk = todo[start:start + self._n_batch]
            is_final = start + len(chunk) == len(todo)
            # llama_batch_init leaves these uninitialised: zero every slot first.
            batch.n_tokens = len(chunk)
            for i in range(self._n_batch):
                batch.logits[i] = 0
            for i, token in enumerate(chunk):
                batch.token[i], batch.pos[i] = token, pos0 + start + i
                batch.n_seq_id[i], batch.seq_id[i][0] = 1, seq_id
            if is_final and logits_last:
                batch.logits[len(chunk) - 1] = 1
            rc = _L.llama_decode(ctx, batch)
            if rc != 0:
                raise RuntimeError(
                    f"llama_decode failed with {rc} (n_tokens={len(chunk)}, "
                    f"pos0={pos0 + start}, seq={seq_id})")
        self._has_logits = bool(logits_last)

    def last_logits(self) -> np.ndarray:
        """The (n_vocab,) float32 logit row of the last decoded token — a copy."""
        ctx = self._h()
        if not self._has_logits:
            raise RuntimeError("no logits: the last decode() used logits_last=False")
        ptr = _L.llama_get_logits_ith(ctx, -1)   # -1: only the final token is flagged
        if not ptr:
            raise RuntimeError("llama_get_logits_ith(ctx, -1) returned NULL")
        return np.ctypeslib.as_array(ptr, shape=(self._n_vocab,)).copy()

    def seq_rm(self, seq_id: int, p0: int, p1: int = -1) -> bool:
        """Remove positions [p0, p1); p1<0 means [p0, inf), p0<0 means [0, p1).

        Only a suffix truncation (``p1 < 0``) is supported. A partial range is a
        legal llama.cpp call but leaves cells that are no longer a prefix, which
        makes the KV manager's ``tail``/``revision`` contract a lie — so it
        raises here instead of silently doing cell surgery.
        """
        self._h()
        if p1 >= 0 and p1 != -1:
            raise ValueError("partial seq_rm is not supported: the manager's tail "
                             "invariant requires truncation to the end")
        return bool(_L.llama_memory_seq_rm(self._mem, int(seq_id), int(p0), int(p1)))

    def seq_cp(self, src: int, dst: int) -> None:
        """Copy all of sequence `src` onto sequence `dst`.

        b6500 asserts — and aborts the process — on a partial copy
        ("seq_cp() is only supported for full KV buffers"), so the range
        arguments are gone rather than validated at runtime.
        """
        self._h()
        _L.llama_memory_seq_cp(self._mem, int(src), int(dst), -1, -1)

    def seq_get_size(self, seq_id: int) -> int:
        return int(_L.llama_state_seq_get_size(self._h(), int(seq_id)))

    def seq_get_data(self, seq_id: int) -> bytes:
        size = self.seq_get_size(seq_id)
        if size == 0:
            return b""
        buf = (u8 * size)()
        written = int(_L.llama_state_seq_get_data(self._h(), buf, size, int(seq_id)))
        if written == 0:
            raise RuntimeError(f"llama_state_seq_get_data failed for seq {seq_id}")
        return bytes(buf[:written])

    def seq_set_data(self, buf: bytes, seq_id: int) -> int:
        data = bytes(buf)
        if not data:
            raise ValueError("seq_set_data() requires a non-empty blob")
        arr = (u8 * len(data)).from_buffer_copy(data)
        written = int(_L.llama_state_seq_set_data(self._h(), arr, len(data), int(seq_id)))
        if written != len(data):
            # llama.cpp returns 0 for a truncated frame; ignoring that return value
            # made a whole-restore a silent no-op (Task 3 review, BLOCKING 1).
            raise RuntimeError(
                f"llama_state_seq_set_data wrote {written} of {len(data)} bytes into seq "
                f"{seq_id}: truncated/corrupt state blob or a version mismatch")
        return written

    def close(self) -> None:
        batch, self._batch = self._batch, None
        if batch is not None:                 # exactly one free per batch_init
            _L.llama_batch_free(batch)
        ctx, self._ctx = self._ctx, None
        if ctx:
            _L.llama_free(ctx)
        self._mem = None
        self._has_logits = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 — never raise from a finaliser
            pass
