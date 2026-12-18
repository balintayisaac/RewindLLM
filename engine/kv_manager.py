"""KV snapshots, restore and resume over one ``llama_context``.

Measured on the 0.5B gate model (do not "improve" without re-probing):
* 32 tokens -> **394,204 B at ``n_seq_max=4``** (394,220 B at 8): 12,288 B/token
  of cells plus a header of ``588 + 4·n_seq_max + 12·n`` bytes.
* ``seq_rm + seq_set_data``: ~0.07 ms median, 0.24 ms max for 32 tokens.
* LZ4 is framing/integrity, not a memory lever (design 1.025x, this box 1.0000x).
* A blob carries cells, **not logits**: ``restore`` is cheap, ``resume`` pays one
  forward pass (~44–84 ms) and must return the bitwise-identical row.

Hard-won rule (Task 3 review): **raw cells in memory, an LZ4 frame on disk**, one
place that decodes a frame. ``seq_set_data`` returns 0 for a frame it cannot
read; discarding that return value made ``restore`` a silent no-op.
Restore order is load-bearing (§7.4): ``seq_rm(pos+1)`` -> ``set_data`` ->
``seq_rm(pos)`` -> decode the last token.

This class is the **sole owner of KV mutation**. Cells change on forward decode
as well as on restore, so every mutation this object performs advances a
per-sequence ``revision`` and maintains the exact live ``tail``; a snapshot can
only be taken at that tail. Invariant: a blob id names the cells under (lease,
epoch, revision, position); revision advances on every mutation, so an id can
never describe cells that have since changed.

Only operations whose effect on cells this class can model are exposed:
``decode`` must append at the live tail, ``seq_rm`` truncates a suffix,
``seq_cp`` copies a full buffer (b6500 aborts on a partial copy), and an
old-epoch blob cannot be restored into a re-acquired lease (use
``fork_from_blob``). The context itself is never returned: ``telemetry()`` gives
frozen scalars and ``last_logits()`` is the only row accessor.

Two corollaries of owning the state. **Capacity**: one sequence holds at most
``n_ctx // n_seq_max`` cells, and b6500 accepts an overflow at small ``n_ctx``
only to fail later, so ``decode``, ``snapshot`` and a restored blob are all
checked against that bound before llama.cpp sees them. **Terminality**: after
``close()`` there is no state left to answer from, so every mutating method
raises and the context is closed exactly once.
"""
from __future__ import annotations

import hashlib
import shutil
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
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
PER_CELL_OVERHEAD_BYTES = 12     # measured metadata per cell inside a state blob


@dataclass(frozen=True)
class KVBlob:
    """Immutable identity and measurements of one sequence state.

    Storage (raw bytes, spill path, pin count, LRU stamp) lives in the manager's
    private ``_Entry``; a caller holding a ``KVBlob`` therefore cannot forge its
    geometry. ``snapshot_ms`` is how long the snapshot took, in milliseconds — a
    cost, not a wall-clock time (``TokenNode.created_ms`` is the timestamp and the
    two names must not be confused).
    """

    blob_id: str
    seq_id: int
    epoch: int
    revision: int
    upto_pos: int
    n_tokens: int
    raw_bytes: int
    fingerprint: str
    snapshot_ms: float = 0.0


@dataclass
class _Entry:
    """Mutable storage for a blob identity, owned by the manager and never exposed."""

    data: bytes | None
    disk_path: Path | None
    pins: int = 0
    last_used: float = 0.0


@dataclass(frozen=True)
class ContextTelemetry:
    """Frozen scalars about the context — there is no path back to the live object."""

    n_ctx: int
    n_batch: int
    n_ubatch: int
    n_seq_max: int
    n_threads: int
    kv_bytes_total: int
    model_desc: str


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
    """Leases the ``n_seq_max`` sequence ids; every lease is an epoch.

    ``release`` wipes the sequence and bumps its epoch, so no cell can leak into
    the next lease and a snapshot id can never collide with the previous branch.
    ``ctx`` is required: a pool that cannot wipe is a stale-cell bug waiting to
    happen. The pool does not know the ``KVManager``'s revision/tail state; the
    manager reconciles on the epoch change (see ``KVManager._sync``).
    """

    def __init__(self, n_seq_max: int, ctx: Context) -> None:
        if n_seq_max <= 0 or n_seq_max > ctx.n_seq_max:
            raise ValueError(f"n_seq_max must be in 1..{ctx.n_seq_max} for this context, "
                             f"got {n_seq_max}")
        self._n, self._ctx = int(n_seq_max), ctx
        self._live: set[int] = set()
        self._epochs = [0] * self._n

    def acquire(self) -> int:
        for seq in range(self._n):
            if seq not in self._live:
                self._live.add(seq)
                return seq
        raise RuntimeError(f"seq pool exhausted: {self._n}/{self._n} sequences live")

    def release(self, seq: int) -> None:
        seq = int(seq)
        if seq not in self._live:
            raise ValueError(f"seq {seq} is not live in this pool")
        self._ctx.seq_rm(seq, 0, -1)              # no stale cells survive a lease
        self._live.discard(seq)
        self._epochs[seq] += 1

    def epoch(self, seq: int) -> int:
        return self._epochs[int(seq)]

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
    models in one process each log their own divergence instead of suppressing it.

    Whatever comes back feeds ``snapshot_every_default``/``ceiling_bytes`` — budget
    policy only. Snapshot correctness never uses it.
    """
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
    """Sole owner of KV mutation, snapshots, spill and budget.

    ``last_logits()`` is how the tracer reads the row; ``ctx_view()`` is for
    telemetry only — mutating through it changes cells behind the manager's back,
    which invalidates ``revision``/``tail`` and therefore every blob id. All
    mutation goes through ``decode``/``seq_rm``/``seq_cp``/``restore``/
    ``resume``/``fork_from_blob``.

    ``bytes_per_token`` is **budget policy and telemetry only, never
    correctness** — snapshots are checked against the exact live tail, not
    against arithmetic. Measure it at the longest position you will snapshot:
    the real blob is ``588 + 4·n_seq_max + 12·n + n·cell_bytes``, so a value
    measured at 16 tokens is header-inflated, and a 4096-token snapshot is where
    that inflation used to show up as a bogus bound failure.

    ``close()`` is terminal: it drops every blob and file, forgets the tail and
    revision state (so ``tail()`` is ``None`` and ``revision()`` is ``0``), closes
    the context once, and makes every mutating method raise. ``stats()``,
    ``get()``, ``fingerprint`` and ``telemetry()`` keep answering from cached
    values or zeros.
    """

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
        model = ctx.model
        self._bpt_value = (int(bytes_per_token) if bytes_per_token else
                           predict_kv_bytes_per_token(model.n_layer, model.n_head_kv,
                                                      model.head_dim))
        self._model_desc = model.desc
        self._closed = False
        self._blobs: OrderedDict[str, KVBlob] = OrderedDict()   # identity + LRU order
        self._entries: dict[str, _Entry] = {}                   # storage, keyed alike
        self._revision: dict[int, int] = {}
        self._tail: dict[int, int | None] = {}
        self._epoch_seen: dict[int, int] = {}
        self._evictions = self._hits = self._disk_capped = 0

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def _capacity(self) -> int:
        """Cells one sequence can hold: ``n_ctx // n_seq_max``."""
        return self._ctx.n_ctx // self._ctx.n_seq_max

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("KVManager is closed: its snapshots, tail and revision "
                               "state are gone; build a new manager for the context")

    def last_logits(self) -> np.ndarray:
        """The last decoded row (a copy); the tracer uses this, not the context."""
        return self._ctx.last_logits()

    @property
    def bytes_per_token(self) -> int:
        """The bytes-per-token figure this manager budgets with (measured or predicted)."""
        return self._bpt_value

    @property
    def budget_bytes(self) -> int:
        """The in-memory snapshot budget every store operation is enforced against."""
        return self._budget

    def telemetry(self) -> ContextTelemetry:
        """Frozen scalars about the context; there is no live object to mutate.

        ``kv_bytes_total`` is ``bytes_per_token * n_ctx``: b6500 partitions the
        cells across sequences (one sequence's capacity is ``n_ctx // n_seq_max``)
        but the cache itself is allocated for ``n_ctx`` cells in total.
        """
        ctx = self._ctx
        return ContextTelemetry(
            n_ctx=ctx.n_ctx, n_batch=ctx.n_batch, n_ubatch=ctx.n_ubatch,
            n_seq_max=ctx.n_seq_max, n_threads=ctx.n_threads,
            kv_bytes_total=self._bpt_value * ctx.n_ctx, model_desc=self._model_desc)

    def _sync(self, seq_id: int) -> None:
        """Reconcile with the pool: a new epoch means release wiped the cells."""
        if self._closed or self._pool is None:
            return
        seq_id, epoch = int(seq_id), self._pool.epoch(seq_id)
        seen = self._epoch_seen.get(seq_id)
        if seen is None:
            self._epoch_seen[seq_id] = epoch
        elif seen != epoch:
            self._epoch_seen[seq_id] = epoch
            self._tail[seq_id] = None
            self._revision[seq_id] = self._revision.get(seq_id, 0) + 1

    def _bump(self, seq_id: int) -> None:
        self._revision[int(seq_id)] = self._revision.get(int(seq_id), 0) + 1

    def revision(self, seq_id: int) -> int:
        """How many mutations this manager has performed on the sequence."""
        self._sync(seq_id)
        return self._revision.get(int(seq_id), 0)

    def tail(self, seq_id: int) -> int | None:
        """The last decoded position, or ``None`` when the sequence holds no cells."""
        self._sync(seq_id)
        return self._tail.get(int(seq_id))

    # -- mutation (the only way cells may change) --------------------------
    def decode(self, seq_id: int, tokens: Sequence[int], pos0: int,
               logits_last: bool = True) -> None:
        """Append ``tokens`` at the live tail (``pos0 == tail + 1``, or 0 when empty)."""
        self._require_open()
        self._sync(seq_id)
        current = self._tail.get(int(seq_id))
        expected = 0 if current is None else current + 1
        if int(pos0) != expected:
            raise ValueError(
                f"decode(seq={seq_id}, pos0={pos0}) would leave a gap: the live tail is "
                f"{'empty' if current is None else current}, so the next position is "
                f"{expected}")
        if int(pos0) + len(tokens) > self._capacity:
            raise ValueError(
                f"decode(seq={seq_id}, pos0={pos0}, n_tokens={len(tokens)}) would hold "
                f"{int(pos0) + len(tokens)} tokens, beyond the {self._capacity}-cell "
                f"capacity of one sequence (n_ctx={self._ctx.n_ctx} // "
                f"n_seq_max={self._ctx.n_seq_max})")
        self._ctx.decode(tokens, pos0, seq_id, logits_last=logits_last)
        self._bump(seq_id)
        self._tail[int(seq_id)] = int(pos0) + len(tokens) - 1

    def seq_rm(self, seq_id: int, p0: int) -> bool:
        """Truncate the sequence to ``[0, p0-1]``. Suffix only: the cells must stay a
        prefix, or ``tail``/``n_tokens`` would describe cells that are not there."""
        self._require_open()
        p0 = int(p0)
        if p0 < 0:
            raise ValueError(f"seq_rm needs p0 >= 0 (suffix truncation), got {p0}")
        self._sync(seq_id)
        removed = self._ctx.seq_rm(seq_id, p0, -1)
        self._bump(seq_id)
        tail = self._tail.get(int(seq_id))
        if tail is not None and p0 <= tail:
            self._tail[int(seq_id)] = p0 - 1 if p0 > 0 else None
        return removed

    def seq_cp(self, src: int, dst: int) -> None:
        """Copy all of ``src`` onto ``dst``. b6500 aborts on a partial copy, so a
        range cannot be requested (and the destination becomes an exact copy)."""
        self._require_open()
        self._sync(src)
        self._sync(dst)
        if self._pool is not None:
            dead = sorted({int(src), int(dst)} - set(self._pool.live()))
            if dead:
                raise ValueError(
                    f"seq_cp needs live leases, but seq(s) {dead} are not leased: call "
                    "pool.acquire() first")
        self._ctx.seq_cp(src, dst)
        self._bump(src)
        self._bump(dst)
        source = self._tail.get(int(src))
        self._tail[int(dst)] = source

    # -- snapshots ---------------------------------------------------------
    def snapshot(self, seq_id: int, upto_pos: int | None = None) -> KVBlob:
        """Capture the cells ``[0, live tail]`` (raw in memory, LZ4 on disk)."""
        self._require_open()
        self._sync(seq_id)
        tail = self._tail.get(int(seq_id))
        if tail is None:
            raise ValueError(f"sequence {seq_id} is empty: nothing to snapshot")
        requested = tail if upto_pos is None else int(upto_pos)
        if requested + 1 > self._capacity:
            raise ValueError(
                f"snapshot(seq={seq_id}, upto_pos={requested}) would hold "
                f"{requested + 1} tokens, beyond the {self._capacity}-cell capacity of "
                f"one sequence (n_ctx={self._ctx.n_ctx} // "
                f"n_seq_max={self._ctx.n_seq_max})")
        if upto_pos is not None and requested != tail:
            raise ValueError(
                f"snapshot(seq={seq_id}, upto_pos={upto_pos}) is not the live tail "
                f"({tail}): decode up to {upto_pos} or truncate to it first")
        upto_pos = requested
        t0 = time.perf_counter()
        epoch = self._pool.epoch(seq_id) if self._pool is not None else 0
        revision = self._revision.get(int(seq_id), 0)
        blob_id = f"{seq_id}.{epoch}.r{revision}:{upto_pos}"
        existing = self._blobs.get(blob_id)
        if existing is not None:      # exact (seq, epoch, revision, pos): same cells
            self._hits += 1
            self._entries[blob_id].last_used = time.monotonic()
            self._blobs.move_to_end(blob_id)
            return existing
        raw = self._ctx.seq_get_data(seq_id)
        n_tokens = int(upto_pos) + 1
        if not raw or len(raw) <= PER_CELL_OVERHEAD_BYTES * n_tokens:
            raise RuntimeError(
                f"seq {seq_id} produced {len(raw)} B for {n_tokens} tokens — the live "
                "tail says there should be cells here")
        blob = KVBlob(blob_id=blob_id, seq_id=int(seq_id), epoch=epoch, revision=revision,
                      upto_pos=int(upto_pos), n_tokens=n_tokens, raw_bytes=len(raw),
                      fingerprint=self._fingerprint,
                      snapshot_ms=(time.perf_counter() - t0) * 1e3)
        self._blobs[blob_id] = blob
        self._entries[blob_id] = _Entry(data=raw, disk_path=None, pins=0,
                                        last_used=time.monotonic())
        self.enforce_budget()
        return blob

    # -- restore / resume --------------------------------------------------
    def restore(self, seq_id: int, blob: KVBlob) -> float:
        """Put the blob's cells back; returns the seconds spent in the KV calls
        (disk decompression is I/O and happens before the timer)."""
        self._require_open()
        self._sync(seq_id)
        self._check_blob(blob)
        self._check_epoch(blob, seq_id)
        data = self._materialise(blob)
        self._check_data(blob, data, "restore")
        t0 = time.perf_counter()
        self._ctx.seq_rm(seq_id, blob.upto_pos + 1, -1)
        self._ctx.seq_set_data(data, seq_id)
        elapsed = time.perf_counter() - t0
        self._bump(seq_id)
        self._tail[int(seq_id)] = blob.upto_pos
        self._entries[blob.blob_id].last_used = time.monotonic()
        self._blobs.move_to_end(blob.blob_id)
        return elapsed

    def resume(self, seq_id: int, blob: KVBlob, last_token: int, last_pos: int) -> np.ndarray:
        """Restore, then rebuild logits for ``last_pos`` with exactly one forward pass."""
        self._require_open()
        if last_pos < 0:
            raise ValueError(f"last_pos must be >= 0, got {last_pos}")
        if last_pos > blob.upto_pos:
            raise ValueError(
                f"last_pos={last_pos} is beyond blob {blob.blob_id} "
                f"(upto_pos={blob.upto_pos}): restoring would leave a hole")
        self.restore(seq_id, blob)               # fingerprint-checked, cells .. upto_pos
        self.seq_rm(seq_id, int(last_pos))       # free the cell we will re-create
        self.decode(seq_id, [int(last_token)], int(last_pos))
        return self.last_logits()

    def fork_from_blob(self, dst_seq: int, blob: KVBlob) -> None:
        """Install ``blob``'s cells into a *fresh* lease, across epochs (Task 6's fork).

        ``restore`` refuses a blob from a released lease; a fork is the legitimate
        way to start a new branch from old cells. The destination must be empty
        (a freshly acquired lease), the blob must belong to this manager, and the
        source blob is not modified. The new lease gets the blob's ``tail`` and a
        new ``revision``, so the next snapshot is a fresh, epoch-correct id.
        """
        self._require_open()
        self._sync(dst_seq)
        if self._pool is not None and int(dst_seq) not in self._pool.live():
            raise ValueError(
                f"fork_from_blob destination seq {dst_seq} is not a live lease: call "
                "pool.acquire() first (a fork writes into an existing lease, not a "
                "reserved id)")
        self._check_blob(blob)
        tail = self._tail.get(int(dst_seq))
        if tail is not None:
            raise ValueError(
                f"fork_from_blob needs a fresh lease: seq {dst_seq} already holds cells up "
                f"to {tail}; acquire a new lease instead")
        data = self._materialise(blob)
        self._check_data(blob, data, "fork")
        self._ctx.seq_rm(dst_seq, 0, -1)
        self._ctx.seq_set_data(data, dst_seq)
        self._bump(dst_seq)
        self._tail[int(dst_seq)] = blob.upto_pos

    def _check_blob(self, blob: KVBlob) -> None:
        """Provenance and ownership, before anything that can mutate the context."""
        if blob.fingerprint != self._fingerprint:
            raise ValueError(
                f"blob {blob.blob_id} has fingerprint {blob.fingerprint!r} but this manager "
                f"is {self._fingerprint!r}: blobs are not portable across models, contexts, "
                "n_ctx or n_seq_max")
        if blob.n_tokens != blob.upto_pos + 1:
            raise ValueError(
                f"blob {blob.blob_id} claims n_tokens={blob.n_tokens} at "
                f"upto_pos={blob.upto_pos}: the identity contradicts itself")
        if blob.n_tokens > self._capacity:
            raise ValueError(
                f"blob {blob.blob_id} claims {blob.n_tokens} tokens, beyond the "
                f"{self._capacity}-cell capacity of one sequence (n_ctx={self._ctx.n_ctx} "
                f"// n_seq_max={self._ctx.n_seq_max}): forged or foreign blob")
        if self._blobs.get(blob.blob_id) is not blob:
            raise ValueError(
                f"blob {blob.blob_id} is not registered with this manager: it belongs to "
                "another manager, and restoring it would change the context before the "
                "bookkeeping could fail")

    @staticmethod
    def _check_data(blob: KVBlob, data: bytes, action: str) -> None:
        if len(data) != blob.raw_bytes:
            raise RuntimeError(f"blob {blob.blob_id} is truncated: {len(data):,} B of "
                               f"{blob.raw_bytes:,} B — refusing to {action}")

    def _check_epoch(self, blob: KVBlob, seq_id: int) -> None:
        """A blob from a released lease must never be restored into the new one."""
        if self._pool is None:
            return
        epoch = self._pool.epoch(int(seq_id))
        if blob.epoch != epoch:
            raise ValueError(
                f"blob {blob.blob_id} was snapshot in lease epoch {blob.epoch} but seq "
                f"{seq_id} is in epoch {epoch}: cells from a released lease cannot be "
                "restored into a new one — fork_from_blob(dst_seq, blob) is the "
                "cross-epoch path")

    def _materialise(self, blob: KVBlob) -> bytes:
        """Live raw data (a hit) or a lazy reload of the LZ4 spill file."""
        entry = self._entries[blob.blob_id]
        if entry.data is not None:
            self._hits += 1
            entry.last_used = time.monotonic()
            return entry.data
        path = entry.disk_path
        if path is None or not path.exists():
            raise RuntimeError(f"blob {blob.blob_id} has no live data and no spill file")
        try:
            data = lz4.frame.decompress(path.read_bytes())
        except RuntimeError as exc:      # lz4 4.4.5 raises bare RuntimeError
            raise RuntimeError(f"spill file {path} is not a valid LZ4 frame: {exc}") from exc
        if len(data) != blob.raw_bytes:
            raise RuntimeError(f"spill file {path} is truncated: {len(data):,} B of "
                               f"{blob.raw_bytes:,} B")
        entry.data, entry.disk_path = data, None
        path.unlink(missing_ok=True)
        return data

    # -- lookup / lifecycle ------------------------------------------------
    def get(self, blob_id: str) -> KVBlob | None:
        """Blob by id, or ``None`` (Tasks 4/6 should not reach into ``_blobs``)."""
        return self._blobs.get(blob_id)

    def restore_by_id(self, seq_id: int, blob_id: str) -> float:
        self._require_open()
        if (blob := self._blobs.get(blob_id)) is None:
            raise KeyError(blob_id)
        return self.restore(seq_id, blob)

    def resume_by_id(self, seq_id: int, blob_id: str, last_token: int,
                     last_pos: int) -> np.ndarray:
        """``resume`` by id, so the tracer never has to call ``get`` first."""
        self._require_open()
        if (blob := self._blobs.get(blob_id)) is None:
            raise KeyError(blob_id)
        return self.resume(seq_id, blob, last_token, last_pos)

    def drop(self, blob_id: str) -> None:
        """Forget a blob and delete its spill file; unknown ids are a no-op."""
        self._require_open()
        entry = self._entries.pop(blob_id, None)
        if self._blobs.pop(blob_id, None) is None or entry is None:
            return
        if entry.disk_path is not None:
            entry.disk_path.unlink(missing_ok=True)
        entry.data = entry.disk_path = None
        entry.pins = 0

    def pin(self, blob_id: str) -> None:
        """A node on the visible path blocks eviction of its blob."""
        self._require_open()
        if blob_id not in self._blobs:
            raise KeyError(blob_id)
        self._entries[blob_id].pins += 1

    def unpin(self, blob_id: str) -> None:
        self._require_open()
        if blob_id not in self._blobs:
            raise KeyError(blob_id)
        entry = self._entries[blob_id]
        if entry.pins <= 0:
            raise ValueError(f"unpin({blob_id}) below zero: blob has no pins")
        entry.pins -= 1

    def close(self) -> None:
        """Terminal: drop every blob and file, forget all state, close the context once.

        Idempotent. Afterwards every mutating method raises ``RuntimeError``;
        ``stats()`` is zero, ``get()`` is ``None``, ``tail()`` is ``None``,
        ``revision()`` is ``0``, and ``fingerprint``/``telemetry()`` still answer
        from values cached at construction.
        """
        if self._closed:
            return
        self._closed = True
        for entry in self._entries.values():
            if entry.disk_path is not None:
                entry.disk_path.unlink(missing_ok=True)
            entry.data = entry.disk_path = None
            entry.pins = 0
        self._blobs.clear()
        self._entries.clear()
        self._tail.clear()
        self._revision.clear()
        self._epoch_seen.clear()
        self._evictions = self._hits = self._disk_capped = 0
        self._ctx.close()

    # -- budget ------------------------------------------------------------
    def enforce_budget(self) -> None:
        """Spill LRU unpinned blobs until live bytes fit; pinned overflow raises."""
        self._require_open()
        while self._payload(True) > self._budget:
            victim = next((b for b in self._blobs.values()
                           if self._entries[b.blob_id].pins == 0
                           and self._entries[b.blob_id].data is not None), None)
            if victim is None:
                pinned = sorted(b.blob_id for b in self._blobs.values()
                                if self._entries[b.blob_id].data is not None
                                and self._entries[b.blob_id].pins > 0)
                live = self._payload(True)
                raise MemoryBudgetError(
                    f"snapshot budget {self._budget:,} B exceeded by "
                    f"{live - self._budget:,} B and every remaining live blob is pinned: "
                    f"{pinned}")
            self._spill(victim)

    def _spill(self, blob: KVBlob) -> None:
        entry = self._entries[blob.blob_id]
        assert entry.data is not None
        self._spill_dir.mkdir(parents=True, exist_ok=True)
        path = self._spill_dir / f"{blob.blob_id}.lz4"
        path.write_bytes(lz4.frame.compress(entry.data, compression_level=LZ4_LEVEL))
        entry.disk_path, entry.data = path, None
        self._evictions += 1
        self._enforce_disk_cap()

    def _enforce_disk_cap(self) -> None:
        cap = self._disk_cap()
        while self._payload(False) > cap:
            victim = next((b for b in self._blobs.values()
                           if self._entries[b.blob_id].disk_path is not None
                           and self._entries[b.blob_id].pins == 0), None)
            if victim is None:
                pinned = sorted(b.blob_id for b in self._blobs.values()
                                if self._entries[b.blob_id].disk_path is not None
                                and self._entries[b.blob_id].pins > 0)
                raise MemoryBudgetError(
                    f"spill disk cap {cap:,} B exceeded by {self._payload(False) - cap:,} B; "
                    f"every remaining disk blob is pinned: {pinned}")
            self._entries[victim.blob_id].disk_path.unlink(missing_ok=True)
            self._entries.pop(victim.blob_id, None)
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
        return sum(b.raw_bytes for b in self._blobs.values()
                   if (self._entries[b.blob_id].data is not None) == live)

    def stats(self) -> SnapshotStats:
        return SnapshotStats(count=len(self._blobs), live_bytes=self._payload(True),
                             disk_bytes=self._payload(False), evictions=self._evictions,
                             hits=self._hits, disk_capped=self._disk_capped)
