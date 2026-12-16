"""Print the measured rewind/snapshot cost table for the gate model.

Every number the README quotes comes from a run of this script. Re-run it after
touching anything in the KV path instead of trusting an older table.

    make bench            # or: .venv/bin/python scripts/bench_restore.py

Restore is measured the way the tracer uses it: the sequence is wiped first, so
a kernel that silently kept the cells (the round-1 bug in this repo's history)
cannot make the timing look better than it is.
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.kv_manager import (  # noqa: E402
    KVManager,
    SeqPool,
    measure_kv_bytes_per_token,
    predict_kv_bytes_per_token,
    snapshot_every_default,
)
from engine.llama_bindings import Context, Model, load_libraries  # noqa: E402
from engine.sampler import SamplerConfig  # noqa: E402
from engine.tracer import Tracer  # noqa: E402

LIB = ROOT / "third_party" / "llama-b6500" / "lib"
MODEL = Path(
    os.environ.get(
        "REWINDLLM_MODEL", ROOT / ".models" / "qwen2.5-0.5b-instruct-q8_0.gguf"
    )
)
PROMPT = "<|im_start|>user\nExplain KV caches.<|im_end|>\n<|im_start|>assistant\n"

N_CTX = 512
N_SEQ_MAX = 2
GENERATE = 20
ITERATIONS = 20
BUDGET = 512 * 1024 * 1024


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def main() -> int:
    if not MODEL.exists():
        print(f"model not found: {MODEL}\nrun `make model` (or set REWINDLLM_MODEL)", file=sys.stderr)
        return 1
    if not (LIB / "libllama.so").exists():
        print(f"libllama.so not found in {LIB}\nrun `make llama`", file=sys.stderr)
        return 1

    load_libraries(LIB)
    model = Model(MODEL)
    ctx = Context(model, n_ctx=N_CTX, n_seq_max=N_SEQ_MAX, n_threads=4)
    pool = SeqPool(N_SEQ_MAX, ctx)
    kv = KVManager(ctx, budget_bytes=BUDGET, spill_dir=ROOT / ".rewind-bench", pool=pool)
    tracer = Tracer(kv, model, SamplerConfig(temperature=0.0, seed=0))
    try:
        prompt_ids = model.vocab.tokenize(PROMPT)
        result = tracer.prefill(0, prompt_ids)
        for _ in range(GENERATE):
            result = tracer.append(0, result.token_id)

        blob = kv.snapshot(0)
        predicted = predict_kv_bytes_per_token(model.n_layer, model.n_head_kv, model.head_dim)
        measured = measure_kv_bytes_per_token(ctx, 0, blob.n_tokens)

        samples: list[float] = []
        for _ in range(ITERATIONS):
            kv.seq_rm(0, 0)
            started = time.perf_counter()
            kv.restore_by_id(0, blob.blob_id)
            samples.append((time.perf_counter() - started) * 1000.0)

        resamples: list[float] = []
        needle = model.vocab.tokenize("cache")[0]
        for _ in range(ITERATIONS):
            started = time.perf_counter()
            tracer.append(0, needle)
            resamples.append((time.perf_counter() - started) * 1000.0)
            kv.seq_rm(0, 0)
            kv.restore_by_id(0, blob.blob_id)

        print(f"model            {MODEL.name}")
        print(f"geometry         n_ctx={N_CTX} n_seq_max={N_SEQ_MAX} (capacity {N_CTX // N_SEQ_MAX}/branch)")
        print(f"prompt           {len(prompt_ids)} tokens, generated {GENERATE}")
        print(f"blob             {blob.blob_id}  n_tokens={blob.n_tokens}  raw={blob.raw_bytes:,} B")
        print(f"bytes/token      predicted {predicted:,}  measured {measured:,}")
        print()
        print("rewind (wipe, then restore)      median   p95      max")
        print(
            f"  {ITERATIONS:>3} iterations                "
            f"{statistics.median(samples):7.4f}  {percentile(samples, 95):7.4f}  {max(samples):7.4f} ms"
        )
        print()
        print("one step (forward + sampler + telemetry, incl. restore)")
        print(
            f"  {ITERATIONS:>3} iterations                "
            f"{statistics.median(resamples):7.2f}  "
            f"{percentile(resamples, 95):7.2f}  {max(resamples):7.2f} ms"
        )
        print()
        print("snapshot interval at a 512 MiB budget (prefixes, so the cost is quadratic):")
        for n_ctx in (256, 512, 1024, 2048, 4096):
            every = snapshot_every_default(measured, n_ctx, BUDGET)
            print(f"  n_ctx={n_ctx:<5} -> every {every:>2} tokens")
        stats = kv.stats()
        print()
        print(f"final stats      {stats}")
        return 0
    finally:
        kv.close()
        ctx.close()
        model.close()


if __name__ == "__main__":
    raise SystemExit(main())
