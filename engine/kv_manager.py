"""KV snapshots, restore and resume over one ``llama_context``.

The measured numbers (0.5B, ``n_ctx=1024``) — do not "improve" them without re-probing:

* A 32-token blob is **394,204 B at ``n_seq_max=4``** = 12,318 B/token, i.e. the
  12,288 B arithmetic prediction plus a ~1 KB state header that grows with
  ``n_seq_max`` (394,220 B at 8). A pristine sequence is **20 B** there (12 B at
  2, 36 B at 8), never 0 — so measure at ``n_tokens >= 16`` or the header dominates.
* ``seq_rm + seq_set_data`` is **0.06 ms** median (0.24 ms max) for 32 tokens.
* LZ4 is **not** a memory lever on fp16 KV: the design probe measured 1.025x,
  this box/lz4 4.4.5 measures 1.0000x at level 1 (data-dependent) — framing and
  integrity only. The budget is enforced at **raw** bytes, as is ``disk_bytes``.
* The blob carries cells, **not logits**. ``restore`` is cheap; ``resume`` pays
  one forward pass (~44–84 ms at 0.5B) and must return the bitwise-identical row.

Restore order is load-bearing (design §7.4): ``seq_rm(pos+1)`` -> ``set_data`` ->
``seq_rm(pos)`` -> decode the last token; restoring over an occupied cell
duplicates a token.
"""
from __future__ import annotations

import time
import warnings
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import lz4.frame
import numpy as np

from engine.llama_bindings import Context

LZ4_LEVEL = 1
DEFAULT_BUDGET_BYTES = 512 * 2**20
DEFAULT_SPILL_DIR = Path(".rewind/snapshots")
MIN_MEASURE_TOKENS = 16          # below this the state header inflates B/token
SNAPSHOT_EVERY_MAX = 64          # usability floor, not a budget guarantee
RAM_FRACTION = 0.35


@dataclass
class KVBlob:
    """One sequence state. ``data`` is an LZ4 frame; ``None`` means disk-only."""

    blob_id: str
    seq_id: int
    upto_pos: int
    raw_bytes: int
    data: bytes | None
    disk_path: Path | None
    pins: int = 0
    last_used: float = 0.0


@dataclass
class SnapshotStats:
    """``live_bytes``/``disk_bytes`` are raw payload bytes, the budget's unit."""

    count: int
    live_bytes: int
    disk_bytes: int
    evictions: int
    hits: int


class MemoryBudgetError(RuntimeError):
    """The budget cannot be met without evicting a pinned blob."""


class SeqPool:
    """The ``n_seq_max`` sequence ids of one context, leased one at a time."""

    def __init__(self, n_seq_max: int = 8) -> None:
        if n_seq_max <= 0:
            raise ValueError(f"n_seq_max must be positive, got {n_seq_max}")
        self._n = int(n_seq_max)
        self._live: set[int] = set()

    def acquire(self) -> int:
        for seq in range(self._n):
            if seq not in self._live:
                self._live.add(seq)
                return seq
        raise RuntimeError(
            f"seq pool exhausted: {self._n}/{self._n} sequences live — rewind or "
            "fork a branch that releases one")

    def release(self, seq: int) -> None:
        try:
            self._live.remove(int(seq))
        except KeyError:
            raise ValueError(f"seq {seq} is not live in this pool") from None

    def live(self) -> list[int]:
        return sorted(self._live)


def predict_kv_bytes_per_token(n_layer: int, n_head_kv: int, head_dim: int) -> int:
    """``2 * n_layer * n_head_kv * head_dim * 2`` (fp16 K and V) — a predictor only."""
    return 2 * n_layer * n_head_kv * head_dim * 2


def effective_ctx(n_ctx: int, n_swa: int) -> int:
    """SWA models discard cells outside the window, so KV is capped at ``n_swa``."""
    return min(n_ctx, n_swa) if n_swa > 0 else n_ctx


def measure_kv_bytes_per_token(ctx: Context, seq_id: int, n_tokens: int) -> int:
    """Measured authority: ``state_seq_get_size / n_tokens``. Needs >= 16 tokens."""
    if n_tokens < MIN_MEASURE_TOKENS:
        raise ValueError(
            f"measure_kv_bytes_per_token needs n_tokens >= {MIN_MEASURE_TOKENS}, got "
            f"{n_tokens}: the state header dominates shorter sequences (20 B pristine)")
    return ctx.seq_get_size(seq_id) // int(n_tokens)


def snapshot_every_default(bpt: int, n_ctx: int, budget_bytes: int) -> int:
    """Snapshot interval for "a full path of snapshots fits half the budget".

    Snapshots are prefixes, so step ``k*e`` costs ``bpt*k*e`` and a full path is
    the quadratic sum ``bpt*n_ctx**2 / (2*e) <= budget/2``, i.e.
    ``ceil(bpt * n_ctx**2 / budget)`` clamped to [1, 64].
    """
    if bpt <= 0 or n_ctx <= 0 or budget_bytes <= 0:
        raise ValueError(f"invalid policy inputs: bpt={bpt} n_ctx={n_ctx} "
                         f"budget_bytes={budget_bytes}")
    raw = -(-(int(bpt) * int(n_ctx) ** 2) // int(budget_bytes))   # integer ceil
    if raw > SNAPSHOT_EVERY_MAX:
        warnings.warn(
            f"snapshot_every capped at {SNAPSHOT_EVERY_MAX} (formula wants {raw}): a full "
            f"{n_ctx}-token path costs {bpt * n_ctx * n_ctx // (2 * SNAPSHOT_EVERY_MAX):,} B "
            f"at the cap and cannot be resident in {budget_bytes:,} B — LRU eviction and "
            "disk spill are what keep the process alive", RuntimeWarning, stacklevel=2)
    return min(SNAPSHOT_EVERY_MAX, max(1, raw))


def ceiling_bytes(bpt: int, n_ctx: int, available_ram: int, config_budget: int) -> int:
    """``min(config_budget, 35% of available RAM)``; ``bpt``/``n_ctx`` keep every policy's
    signature uniform (the caller asserts the measured tuple)."""
    if available_ram <= 0 or config_budget <= 0:
        raise ValueError(f"invalid ceiling inputs: ram={available_ram} "
                         f"config_budget={config_budget}")
    return min(int(config_budget), int(RAM_FRACTION * int(available_ram)))


def available_ram_bytes() -> int:
    """``MemAvailable`` from /proc/meminfo, in bytes."""
    with open("/proc/meminfo", encoding="ascii") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("/proc/meminfo has no MemAvailable line")


_LOGGED_BPT: set[tuple[int, int]] = set()


def resolve_bpt(predicted: int, measured: int | None,
                log: Callable[[str], None] | None = None) -> int:
    """The measured value wins; the predicted/measured delta is logged once per model.

    That delta is the signal that the arithmetic model of KV is wrong (MLA latent
    KV, SWA) without any per-architecture branch.
    """
    if measured is None or measured <= 0:
        if predicted <= 0:
            raise ValueError(f"no usable bytes/token: predicted={predicted} measured={measured}")
        return int(predicted)
    msg = (f"kv bytes/token: predicted={predicted} measured={measured} "
           f"delta={measured - predicted:+d} B — measured wins")
    if measured != predicted and (predicted, measured) not in _LOGGED_BPT:
        _LOGGED_BPT.add((predicted, measured))
        if log is not None:
            log(msg)
        else:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return int(measured)


class KVManager:
    """LRU-managed KV blobs with spill-to-disk, pinning and a raw-size budget."""

    def __init__(self, ctx: Context, budget_bytes: int = DEFAULT_BUDGET_BYTES,
                 spill_dir: Path = DEFAULT_SPILL_DIR) -> None:
        if budget_bytes <= 0:
            raise ValueError(f"budget_bytes must be positive, got {budget_bytes}")
        self._ctx = ctx
        self._budget = int(budget_bytes)
        self._spill_dir = Path(spill_dir)
        self._blobs: OrderedDict[str, KVBlob] = OrderedDict()
        self._evictions = 0
        self._hits = 0

    # -- snapshots ---------------------------------------------------------
    def snapshot(self, seq_id: int, upto_pos: int) -> KVBlob:
        """Capture seq cells ``[0, upto_pos]`` as an LZ4-framed blob."""
        if upto_pos < 0:
            raise ValueError(f"upto_pos must be >= 0, got {upto_pos}")
        blob_id = f"{seq_id}:{upto_pos}"
        existing = self._blobs.get(blob_id)
        if existing is not None:                 # prefix cells are immutable: reuse
            self._hits += 1
            existing.last_used = time.monotonic()
            self._blobs.move_to_end(blob_id)
            return existing
        raw = self._ctx.seq_get_data(seq_id)
        if not raw:
            raise RuntimeError(f"seq {seq_id} produced an empty state blob")
        blob = KVBlob(blob_id=blob_id, seq_id=int(seq_id), upto_pos=int(upto_pos),
                      raw_bytes=len(raw), data=lz4.frame.compress(raw, compression_level=LZ4_LEVEL),
                      disk_path=None, pins=0, last_used=time.monotonic())
        self._blobs[blob_id] = blob
        self.enforce_budget()
        return blob

    # -- restore / resume --------------------------------------------------
    def restore(self, seq_id: int, blob: KVBlob) -> float:
        """Put the blob's cells back; returns seconds spent in the KV calls.

        Disk decompression happens before the timer: it is I/O, not KV restore.
        """
        data = self._materialise(blob)
        t0 = time.perf_counter()
        self._ctx.seq_rm(seq_id, blob.upto_pos + 1, -1)
        self._ctx.seq_set_data(data, seq_id)
        elapsed = time.perf_counter() - t0
        blob.last_used = time.monotonic()
        self._blobs.move_to_end(blob.blob_id)
        return elapsed

    def resume(self, seq_id: int, blob: KVBlob, last_token: int, last_pos: int) -> np.ndarray:
        """Restore, then rebuild logits for ``last_pos`` with exactly one forward pass."""
        if last_pos < 0:
            raise ValueError(f"last_pos must be >= 0, got {last_pos}")
        self.restore(seq_id, blob)               # cells .. upto_pos
        self._ctx.seq_rm(seq_id, int(last_pos), -1)   # free the cell we will re-create
        self._ctx.decode([int(last_token)], int(last_pos), seq_id)
        return self._ctx.last_logits()

    def _materialise(self, blob: KVBlob) -> bytes:
        """Live data (a hit) or a lazy reload of the spill file."""
        if blob.data is not None:
            self._hits += 1
            return blob.data
        path = blob.disk_path
        if path is None or not path.exists():
            raise RuntimeError(f"blob {blob.blob_id} has no live data and no spill file")
        data = lz4.frame.decompress(path.read_bytes())
        if len(data) != blob.raw_bytes:
            raise RuntimeError(f"spill file {path} is {len(data)} B, expected {blob.raw_bytes} B")
        blob.data, blob.disk_path = data, None
        path.unlink(missing_ok=True)
        return data

    # -- lifecycle ---------------------------------------------------------
    def drop(self, blob_id: str) -> None:
        """Forget a blob and delete its spill file; unknown ids are a no-op."""
        blob = self._blobs.pop(blob_id, None)
        if blob is None:
            return
        if blob.disk_path is not None:
            blob.disk_path.unlink(missing_ok=True)
        blob.data = blob.disk_path = None
        blob.pins = 0

    def pin(self, blob_id: str) -> None:
        """A node on the visible path blocks eviction of its blob."""
        blob = self._blobs.get(blob_id)
        if blob is None:
            raise KeyError(blob_id)
        blob.pins += 1

    def unpin(self, blob_id: str) -> None:
        blob = self._blobs.get(blob_id)
        if blob is None:
            raise KeyError(blob_id)
        if blob.pins <= 0:
            raise ValueError(f"unpin({blob_id}) below zero: blob has no pins")
        blob.pins -= 1

    def close(self) -> None:
        """Drop every blob and every spill file we created; idempotent."""
        for blob in self._blobs.values():
            if blob.disk_path is not None:
                blob.disk_path.unlink(missing_ok=True)
            blob.data = blob.disk_path = None
            blob.pins = 0
        self._blobs.clear()

    # -- budget ------------------------------------------------------------
    def enforce_budget(self) -> None:
        """Spill LRU unpinned blobs until live bytes fit; pinned overflow raises."""
        while self._live_bytes() > self._budget:
            victim = next((b for b in self._blobs.values()
                           if b.pins == 0 and b.data is not None), None)
            if victim is None:
                pinned = sorted(b.blob_id for b in self._blobs.values()
                                if b.data is not None and b.pins > 0)
                raise MemoryBudgetError(
                    f"snapshot budget {self._budget:,} B exceeded by "
                    f"{self._live_bytes() - self._budget:,} B and every remaining live "
                    f"blob is pinned: {pinned}")
            self._spill(victim)

    def _spill(self, blob: KVBlob) -> None:
        assert blob.data is not None
        self._spill_dir.mkdir(parents=True, exist_ok=True)
        path = self._spill_dir / f"{blob.blob_id}.lz4"
        path.write_bytes(blob.data)              # already an LZ4 frame
        blob.disk_path, blob.data = path, None
        self._evictions += 1

    def _live_bytes(self) -> int:
        return sum(b.raw_bytes for b in self._blobs.values() if b.data is not None)

    def stats(self) -> SnapshotStats:
        disk = sum(b.raw_bytes for b in self._blobs.values() if b.disk_path is not None)
        return SnapshotStats(count=len(self._blobs), live_bytes=self._live_bytes(),
                             disk_bytes=disk, evictions=self._evictions, hits=self._hits)
