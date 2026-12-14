"""KV snapshots, restore and resume over one ``llama_context``.

Measured on the 0.5B gate model (do not "improve" without re-probing):
* 32 tokens -> **394,204 B at ``n_seq_max=4``** (394,220 B at 8) = 12,318 B/token:
  the 12,288 B arithmetic prediction plus a ~1 KB state header. A pristine
  sequence is 20 B there (36 B at 8), so measure at ``n_tokens >= 16``.
* ``seq_rm + seq_set_data``: ~0.07 ms median, 0.24 ms max for 32 tokens.
* LZ4 is framing/integrity, not a memory lever (design 1.025x, this box 1.0000x).
* A blob carries cells, **not logits**: ``restore`` is cheap, ``resume`` pays one
  forward pass (~44–84 ms) and must return the bitwise-identical row.

Hard-won rule (Task 3 review): **raw cells in memory, an LZ4 frame on disk**, one
place that decodes a frame. ``seq_set_data`` returns 0 for a frame it cannot
read; discarding that return value made ``restore`` a silent no-op. Both the
binding and this manager now raise on any length mismatch.
Restore order is load-bearing (§7.4): ``seq_rm(pos+1)`` -> ``set_data`` ->
``seq_rm(pos)`` -> decode the last token.

Invariant: a blob id identifies the cells under (lease, epoch, lineage, pos), and
lineage changes whenever a different blob's cells are loaded into the lease.
"""
from __future__ import annotations

import hashlib
import shutil
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import lz4.frame
import numpy as np

from engine.llama_bindings import Context, library_info

LZ4_LEVEL = 1
DEFAULT_BUDGET_BYTES = 512 * 2**20
DEFAULT_MAX_DISK_BYTES = 2 * 2**30
DEFAULT_SPILL_DIR = Path(".rewind/snapshots")
DISK_FREE_FRACTION = 0.5         # spill may never use more than half the free space
MIN_MEASURE_TOKENS = 16          # below this the state header inflates B/token
SNAPSHOT_EVERY_MAX = 64          # usability floor, not a budget guarantee
RAM_FRACTION = 0.35
PREFIX_TOLERANCE_DIVISOR = 8     # prefix check slack is 1/8 of one predicted token
STATE_HEADER_BYTES = 588         # fixed state-blob header, measured on b6500
STATE_HEADER_PER_SEQ = 4         # plus 4 B per sequence slot


@dataclass
class KVBlob:
    """One sequence state. ``data`` is **raw** bytes; ``None`` means disk-only.

    ``snapshot_ms`` is how long the snapshot took, in milliseconds (a cost, not a
    wall-clock time: ``TokenNode.created_ms`` is the timestamp and the two names
    must not be confused).
    """

    blob_id: str
    seq_id: int
    upto_pos: int
    raw_bytes: int
    data: bytes | None
    disk_path: Path | None
    pins: int = 0
    last_used: float = 0.0
    epoch: int = 0
    lineage: str = "own"
    fingerprint: str = ""
    n_tokens: int = 0
    snapshot_ms: float = 0.0


@dataclass
class SnapshotStats:
    """``live_bytes``/``disk_bytes`` are raw payload bytes, the budget's unit."""

    count: int
    live_bytes: int
    disk_bytes: int
    evictions: int
    hits: int
    disk_capped: int = 0


class MemoryBudgetError(RuntimeError):
    """The budget or the disk cap cannot be met without evicting a pinned blob."""


class SeqPool:
    """Leases the ``n_seq_max`` sequence ids; every lease is an (epoch, lineage).

    ``release`` wipes the sequence, bumps its epoch and clears its lineage, so no
    cell can leak into the next lease and a snapshot id can never collide with the
    previous branch. ``ctx`` is required: a pool that cannot wipe is a stale-cell
    bug waiting to happen.
    """

    def __init__(self, n_seq_max: int, ctx: Context) -> None:
        if n_seq_max <= 0 or n_seq_max > ctx.n_seq_max:
            raise ValueError(f"n_seq_max must be in 1..{ctx.n_seq_max} for this context, "
                             f"got {n_seq_max}")
        self._n, self._ctx = int(n_seq_max), ctx
        self._live: set[int] = set()
        self._epochs = [0] * self._n
        self._lineages = ["own"] * self._n

    def acquire(self) -> int:
        for seq in range(self._n):
            if seq not in self._live:
                self._live.add(seq)
                self._lineages[seq] = "own"       # decoded from its own start
                return seq
        raise RuntimeError(f"seq pool exhausted: {self._n}/{self._n} sequences live")

    def release(self, seq: int) -> None:
        seq = int(seq)
        if seq not in self._live:
            raise ValueError(f"seq {seq} is not live in this pool")
        self._ctx.seq_rm(seq, 0, -1)              # no stale cells survive a lease
        self._live.discard(seq)
        self._epochs[seq] += 1
        self._lineages[seq] = ""

    def epoch(self, seq: int) -> int:
        return self._epochs[int(seq)]

    def lineage(self, seq: int) -> str:
        """Which cells the lease holds: ``"own"``, a blob id, or ``""`` when released."""
        return self._lineages[int(seq)]

    def set_lineage(self, seq: int, lineage: str) -> None:
        self._lineages[int(seq)] = lineage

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
    """``clamp(ceil(bpt*n_ctx**2/budget), 1, 64)`` — a full path of *prefix* snapshots
    costs the quadratic sum ``bpt*n_ctx**2/(2e)``."""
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
    """``min(config_budget, 35% of available RAM)``; ``bpt``/``n_ctx`` keep the signature."""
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


_LOGGED_BPT: set[tuple[str, int, int]] = set()


def resolve_bpt(predicted: int, measured: int | None,
                log: Callable[[str], None] | None = None, fingerprint: str = "") -> int:
    """The measured value wins; the delta is logged once per model-fingerprint, so two
    models in one process each log their own divergence instead of suppressing it."""
    if measured is None or measured <= 0:
        if predicted <= 0:
            raise ValueError(f"no usable bytes/token: predicted={predicted} measured={measured}")
        return int(predicted)
    msg = (f"kv bytes/token: fingerprint={fingerprint or '?'} predicted={predicted} "
           f"measured={measured} delta={measured - predicted:+d} B — measured wins")
    key = (fingerprint, int(predicted), int(measured))
    if measured != predicted and key not in _LOGGED_BPT:
        _LOGGED_BPT.add(key)
        if log is not None:
            log(msg)
        else:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return int(measured)


def context_fingerprint(ctx: Context) -> str:
    """Short sha256 over everything a state blob must not be portable across."""
    m = ctx.model
    parts = (m.source, m.desc, m.n_layer, m.n_head_kv, m.n_embd, m.head_dim,
             ctx.n_ctx, ctx.n_seq_max, library_info())
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


class KVManager:
    """LRU-managed KV blobs with spill-to-disk, pinning and a raw-size budget."""

    def __init__(self, ctx: Context, budget_bytes: int = DEFAULT_BUDGET_BYTES,
                 spill_dir: Path = DEFAULT_SPILL_DIR, pool: SeqPool | None = None,
                 max_disk_bytes: int = DEFAULT_MAX_DISK_BYTES,
                 fingerprint: str | None = None,
                 bytes_per_token: int | None = None) -> None:
        if budget_bytes <= 0 or max_disk_bytes <= 0:
            raise ValueError(f"invalid budgets: budget_bytes={budget_bytes} "
                             f"max_disk_bytes={max_disk_bytes}")
        self._ctx, self._pool = ctx, pool
        self._budget, self._max_disk = int(budget_bytes), int(max_disk_bytes)
        self._spill_dir = Path(spill_dir)
        self._fingerprint = fingerprint or context_fingerprint(ctx)
        self._bytes_per_token = int(bytes_per_token) if bytes_per_token else None
        self._blobs: OrderedDict[str, KVBlob] = OrderedDict()
        self._own_lineage: dict[int, str] = {}       # used when there is no SeqPool
        self._tags: dict[str, str] = {}              # lineage id -> short unique tag
        self._evictions = self._hits = self._disk_capped = 0

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def _bpt(self) -> int:
        """Measured bytes/token when the session supplied it, else the arithmetic one."""
        if self._bytes_per_token is not None:
            return self._bytes_per_token
        m = self._ctx.model
        return predict_kv_bytes_per_token(m.n_layer, m.n_head_kv, m.head_dim)

    def _lease(self, seq_id: int) -> tuple[int, str]:
        """(epoch, lineage) of the lease: what cells this sequence currently holds."""
        if self._pool is not None:
            return self._pool.epoch(seq_id), self._pool.lineage(seq_id) or "own"
        return 0, self._own_lineage.get(int(seq_id), "own")

    def _set_lineage(self, seq_id: int, lineage: str) -> None:
        if self._pool is not None:
            self._pool.set_lineage(seq_id, lineage)
        else:
            self._own_lineage[int(seq_id)] = lineage

    def _lineage_tag(self, lineage: str) -> str:
        """A short tag that is unique for distinct lineages (hash first, suffix on a clash)."""
        tag = self._tags.get(lineage)
        if tag is None:
            tag = hashlib.sha256(lineage.encode("utf-8")).hexdigest()[:8]
            while tag == "o" or tag in self._tags.values():
                tag += "x"
            self._tags[lineage] = tag
        return tag

    def _blob_id(self, seq_id: int, epoch: int, lineage: str, upto_pos: int) -> str:
        if lineage == "own":
            return f"{seq_id}.{epoch}.o:{upto_pos}"
        same = self._blobs.get(lineage)
        if same is not None and same.upto_pos == upto_pos:
            return lineage                  # the lease holds exactly this blob's cells
        return f"{seq_id}.{epoch}.{self._lineage_tag(lineage)}:{upto_pos}"

    # -- snapshots ---------------------------------------------------------
    def snapshot(self, seq_id: int, upto_pos: int) -> KVBlob:
        """Capture seq cells **``[0, upto_pos]``** (raw in memory, LZ4 on disk)."""
        if upto_pos < 0:
            raise ValueError(f"upto_pos must be >= 0, got {upto_pos}")
        t0 = time.perf_counter()
        epoch, lineage = self._lease(seq_id)
        blob_id = self._blob_id(seq_id, epoch, lineage, upto_pos)
        existing = self._blobs.get(blob_id)
        if existing is not None:           # same cells under (lease, epoch, lineage, pos)
            self._hits += 1
            existing.last_used = time.monotonic()
            self._blobs.move_to_end(blob_id)
            return existing
        raw = self._ctx.seq_get_data(seq_id)
        if not raw:
            raise RuntimeError(f"seq {seq_id} produced an empty state blob")
        bpt = self._bpt()
        header = STATE_HEADER_BYTES + STATE_HEADER_PER_SEQ * self._ctx.n_seq_max
        expected = (upto_pos + 1) * bpt + header
        tolerance = max(64, bpt // PREFIX_TOLERANCE_DIVISOR)
        if len(raw) > expected + tolerance:
            raise ValueError(
                f"sequence {seq_id} has cells beyond upto_pos={upto_pos}: state is {len(raw):,} B, "
                f"a {upto_pos + 1}-token prefix is ~{expected:,} B; truncate first")
        if len(raw) < expected - tolerance:
            raise ValueError(
                f"sequence {seq_id} has fewer than {upto_pos + 1} cells: state is {len(raw):,} B, "
                f"a {upto_pos + 1}-token prefix is ~{expected:,} B; decode the missing tokens "
                "first")
        blob = KVBlob(blob_id=blob_id, seq_id=int(seq_id), upto_pos=int(upto_pos),
                      raw_bytes=len(raw), data=raw, disk_path=None, pins=0,
                      last_used=time.monotonic(), epoch=epoch, lineage=lineage,
                      fingerprint=self._fingerprint, n_tokens=int(upto_pos) + 1,
                      snapshot_ms=(time.perf_counter() - t0) * 1e3)
        self._blobs[blob_id] = blob
        self.enforce_budget()
        return blob

    def restore(self, seq_id: int, blob: KVBlob) -> float:
        """Put the blob's cells back; returns the seconds spent in the KV calls
        (disk decompression is I/O and happens before the timer)."""
        self._check_blob(blob)
        data = self._materialise(blob)
        if len(data) != blob.raw_bytes:
            raise RuntimeError(f"blob {blob.blob_id} is truncated: {len(data):,} B of "
                               f"{blob.raw_bytes:,} B — refusing to restore")
        t0 = time.perf_counter()
        self._ctx.seq_rm(seq_id, blob.upto_pos + 1, -1)
        self._ctx.seq_set_data(data, seq_id)
        elapsed = time.perf_counter() - t0
        self._set_lineage(seq_id, blob.blob_id)     # only after the C call succeeded
        blob.last_used = time.monotonic()
        self._blobs.move_to_end(blob.blob_id)
        return elapsed

    def resume(self, seq_id: int, blob: KVBlob, last_token: int, last_pos: int) -> np.ndarray:
        """Restore, then rebuild logits for ``last_pos`` with exactly one forward pass."""
        if last_pos < 0:
            raise ValueError(f"last_pos must be >= 0, got {last_pos}")
        if last_pos > blob.upto_pos:
            raise ValueError(
                f"last_pos={last_pos} is beyond blob {blob.blob_id} "
                f"(upto_pos={blob.upto_pos}): restoring would leave a hole")
        self.restore(seq_id, blob)               # fingerprint-checked, cells .. upto_pos
        self._ctx.seq_rm(seq_id, int(last_pos), -1)   # free the cell we will re-create
        self._ctx.decode([int(last_token)], int(last_pos), seq_id)
        return self._ctx.last_logits()

    def _check_blob(self, blob: KVBlob) -> None:
        """Provenance and ownership, before anything that can mutate the context."""
        if blob.fingerprint != self._fingerprint:
            raise ValueError(
                f"blob {blob.blob_id} has fingerprint {blob.fingerprint!r} but this manager "
                f"is {self._fingerprint!r}: blobs are not portable across models, contexts, "
                "n_ctx or n_seq_max")
        if self._blobs.get(blob.blob_id) is not blob:
            raise ValueError(
                f"blob {blob.blob_id} is not registered with this manager: it belongs to "
                "another manager, and restoring it would change the context before the "
                "bookkeeping could fail")

    def _materialise(self, blob: KVBlob) -> bytes:
        """Live raw data (a hit) or a lazy reload of the LZ4 spill file."""
        if blob.data is not None:
            self._hits += 1
            return blob.data
        path = blob.disk_path
        if path is None or not path.exists():
            raise RuntimeError(f"blob {blob.blob_id} has no live data and no spill file")
        try:
            data = lz4.frame.decompress(path.read_bytes())
        except RuntimeError as exc:      # lz4 4.4.5 raises bare RuntimeError
            raise RuntimeError(f"spill file {path} is not a valid LZ4 frame: {exc}") from exc
        if len(data) != blob.raw_bytes:
            raise RuntimeError(f"spill file {path} is truncated: {len(data):,} B of "
                               f"{blob.raw_bytes:,} B")
        blob.data, blob.disk_path = data, None
        path.unlink(missing_ok=True)
        return data

    def get(self, blob_id: str) -> KVBlob | None:
        """Blob by id, or ``None`` (Tasks 4/6 should not reach into ``_blobs``)."""
        return self._blobs.get(blob_id)

    def restore_by_id(self, seq_id: int, blob_id: str) -> float:
        if (blob := self._blobs.get(blob_id)) is None:
            raise KeyError(blob_id)
        return self.restore(seq_id, blob)

    def resume_by_id(self, seq_id: int, blob_id: str, last_token: int,
                     last_pos: int) -> np.ndarray:
        """``resume`` by id, so the tracer never has to call ``get`` first."""
        if (blob := self._blobs.get(blob_id)) is None:
            raise KeyError(blob_id)
        return self.resume(seq_id, blob, last_token, last_pos)

    def drop(self, blob_id: str) -> None:
        """Forget a blob and delete its spill file; unknown ids are a no-op."""
        blob = self._blobs.pop(blob_id, None)
        if blob is None:
            return
        if blob.disk_path is not None:
            blob.disk_path.unlink(missing_ok=True)
        blob.data, blob.disk_path, blob.pins = None, None, 0

    def pin(self, blob_id: str) -> None:
        """A node on the visible path blocks eviction of its blob."""
        if (blob := self._blobs.get(blob_id)) is None:
            raise KeyError(blob_id)
        blob.pins += 1

    def unpin(self, blob_id: str) -> None:
        if (blob := self._blobs.get(blob_id)) is None:
            raise KeyError(blob_id)
        if blob.pins <= 0:
            raise ValueError(f"unpin({blob_id}) below zero: blob has no pins")
        blob.pins -= 1

    def close(self) -> None:
        """Drop every blob and spill file we created and reset counters; idempotent."""
        for blob in self._blobs.values():
            if blob.disk_path is not None:
                blob.disk_path.unlink(missing_ok=True)
            blob.data, blob.disk_path, blob.pins = None, None, 0
        self._blobs.clear()
        self._evictions = self._hits = self._disk_capped = 0

    def enforce_budget(self) -> None:
        """Spill LRU unpinned blobs until live bytes fit; pinned overflow raises."""
        while self._payload(True) > self._budget:
            victim = next((b for b in self._blobs.values()
                           if b.pins == 0 and b.data is not None), None)
            if victim is None:
                pinned = sorted(b.blob_id for b in self._blobs.values()
                                if b.data is not None and b.pins > 0)
                live = self._payload(True)
                raise MemoryBudgetError(
                    f"snapshot budget {self._budget:,} B exceeded by "
                    f"{live - self._budget:,} B and every remaining live blob is pinned: "
                    f"{pinned}")
            self._spill(victim)

    def _spill(self, blob: KVBlob) -> None:
        assert blob.data is not None
        self._spill_dir.mkdir(parents=True, exist_ok=True)
        path = self._spill_dir / f"{blob.blob_id}.lz4"
        path.write_bytes(lz4.frame.compress(blob.data, compression_level=LZ4_LEVEL))
        blob.disk_path, blob.data = path, None
        self._evictions += 1
        self._enforce_disk_cap()

    def _enforce_disk_cap(self) -> None:
        cap = self._disk_cap()
        while self._payload(False) > cap:
            victim = next((b for b in self._blobs.values()
                           if b.disk_path is not None and b.pins == 0), None)
            if victim is None:
                pinned = sorted(b.blob_id for b in self._blobs.values()
                                if b.disk_path is not None and b.pins > 0)
                raise MemoryBudgetError(
                    f"spill disk cap {cap:,} B exceeded by {self._payload(False) - cap:,} B; "
                    f"every remaining disk blob is pinned: {pinned}")
            victim.disk_path.unlink(missing_ok=True)
            victim.disk_path = None
            self._blobs.pop(victim.blob_id, None)   # no copy anywhere: it is gone
            self._disk_capped += 1

    def _disk_cap(self) -> int:
        probe = self._spill_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free = shutil.disk_usage(probe).free
        except OSError:
            return self._max_disk
        return min(self._max_disk, int(DISK_FREE_FRACTION * free))

    def _payload(self, live: bool) -> int:
        return sum(b.raw_bytes for b in self._blobs.values() if (b.data is not None) == live)

    def stats(self) -> SnapshotStats:
        return SnapshotStats(count=len(self._blobs), live_bytes=self._payload(True),
                             disk_bytes=self._payload(False), evictions=self._evictions,
                             hits=self._hits, disk_capped=self._disk_capped)
