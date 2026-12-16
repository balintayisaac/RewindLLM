"""Trace export: the pinned JSON shape and a queryable SQLite schema (v1).

Pure functions over ``SessionTree.to_wire()`` — no model, no context, no engine
objects. The JSON file is the tree wire plus a ``schema`` tag and nothing else, so a
consumer can use the same node dicts it already gets over REST. The SQLite file is the
same trace normalised into tables you can query (``SELECT ... FROM node WHERE pos = ?``)
and it round-trips exactly: ``read_sqlite(write_sqlite(wire, p)) == wire`` for the wire
dict the JSON export writes.

Two storage decisions worth naming:

* ``token_bytes`` is a BLOB (base64 only on the wire), so a ``token_bytes`` column is the
  raw token, not its base64 alphabet.
* ``rng.state``/``rng.inc`` are 128-bit PCG64 words and SQLite integers are *signed*
  64-bit, so each is stored as ``"<high>:<low>"`` (two unsigned 64-bit halves) and
  recombined on read. ``has_uint32``/``uinteger`` stay integers.

The writer keeps one transaction and ``journal_mode=MEMORY`` (a 500-node trace writes in
tens of milliseconds); the reader opens read-only and refuses an unknown ``user_version``.
"""
from __future__ import annotations

import base64
import json
import sqlite3
import time
from pathlib import Path

SCHEMA = "rewindllm.trace/1"
SCHEMA_VERSION = 1
PAGE_SIZE = 4096
_MASK64 = (1 << 64) - 1

SCHEMA_SQL = (
    """CREATE TABLE session (
           id TEXT PRIMARY KEY,
           created_ms INTEGER,
           node_count INTEGER,
           prompt_tokens TEXT NOT NULL)""",
    """CREATE TABLE node (
           node_id TEXT PRIMARY KEY,
           parent_id TEXT,
           step_index INTEGER NOT NULL,
           pos INTEGER NOT NULL,
           token_id INTEGER NOT NULL,
           token_text TEXT NOT NULL,
           token_bytes BLOB NOT NULL,
           logit REAL NOT NULL,
           prob REAL NOT NULL,
           logprob REAL NOT NULL,
           entropy REAL NOT NULL,
           forced_token_id INTEGER,
           kv_blob_id TEXT,
           created_ms INTEGER NOT NULL)""",
    """CREATE TABLE candidate (
           node_id TEXT NOT NULL,
           rank INTEGER NOT NULL,
           token_id INTEGER NOT NULL,
           token_text TEXT NOT NULL,
           logit REAL NOT NULL,
           prob REAL NOT NULL,
           logprob REAL NOT NULL,
           PRIMARY KEY (node_id, rank))""",
    """CREATE TABLE sampler (
           node_id TEXT PRIMARY KEY,
           temperature REAL,
           top_k INTEGER,
           top_p REAL,
           min_p REAL,
           seed INTEGER)""",
    """CREATE TABLE rng (
           node_id TEXT PRIMARY KEY,
           bit_generator TEXT NOT NULL,
           state TEXT NOT NULL,
           inc TEXT NOT NULL,
           has_uint32 INTEGER NOT NULL,
           uinteger INTEGER NOT NULL)""",
    """CREATE TABLE meta (
           key TEXT PRIMARY KEY,
           value TEXT NOT NULL)""",
    "CREATE INDEX node_parent ON node(parent_id)",
)

_NODE_SQL = (
    "INSERT INTO node VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
)
_READ_NODE_SQL = (
    "SELECT node_id, parent_id, step_index, pos, token_id, token_text, token_bytes,"
    " logit, prob, logprob, entropy, forced_token_id, kv_blob_id, created_ms"
    " FROM node ORDER BY rowid"
)
_READ_CANDIDATE_SQL = (
    "SELECT token_id, token_text, logit, prob, logprob, rank"
    " FROM candidate WHERE node_id = ? ORDER BY rank"
)


def export_payload(tree_wire: dict) -> dict:
    """The pinned JSON shape: the tree wire with ``schema`` first, nothing else changed.

    Idempotent: a payload that already carries ``schema`` comes back identical, so the
    SQLite reader and the JSON writer agree byte for byte.
    """
    body = {key: value for key, value in tree_wire.items() if key != "schema"}
    return {"schema": SCHEMA, **body}


def pack_wide(value: int) -> str:
    """A 128-bit PCG64 word as two unsigned 64-bit halves, ``"<high>:<low>"``."""
    value = int(value)
    if value < 0 or value > _MASK64 << 64:
        raise ValueError(f"{value!r} does not fit two unsigned 64-bit words")
    return f"{value >> 64}:{value & _MASK64}"


def unpack_wide(text: str) -> int:
    high, sep, low = str(text).partition(":")
    if not sep:
        raise ValueError(f"{text!r} is not a '<high>:<low>' PCG64 word pair")
    return (int(high) << 64) | int(low)


def write_json(tree_wire: dict, path: Path,
               meta: dict[str, str] | None = None) -> int:
    """Write the pinned JSON shape; returns the number of bytes written.

    ``meta`` (``model_desc``/``fingerprint``, plus whatever a caller records) lands
    right after ``schema``. Omitting it keeps the output byte-identical to the pinned
    shape, so an old trace and a new one differ only where a caller asked them to.
    """
    payload = export_payload(tree_wire)
    if meta is not None:
        payload = {"schema": payload["schema"], "meta": dict(meta),
                   **{key: value for key, value in payload.items() if key != "schema"}}
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    path = Path(path)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def read_meta(path: Path) -> dict[str, str]:
    """The trace's metadata: the JSON ``meta`` block or the SQLite ``meta`` table."""
    path = Path(path)
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        meta = payload.get("meta") or {}
        if not isinstance(meta, dict):
            raise ValueError(f"{path}: 'meta' is {type(meta).__name__}, not an object")
        return {str(key): str(value) for key, value in meta.items()}
    if path.suffix in (".sqlite", ".sqlite3", ".db"):
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return dict(conn.execute("SELECT key, value FROM meta").fetchall())
        finally:
            conn.close()
    raise ValueError(f"unsupported trace suffix {path.suffix!r}: use .json or .sqlite")


def write_sqlite(tree_wire: dict, path: Path,
                 meta: dict[str, str] | None = None) -> dict[str, int]:
    """Write the trace as SQLite v1; returns ``{table: rows written}``.

    ``meta`` may carry ``model_desc``/``fingerprint`` (the engine has them, the tree
    wire does not); they land in the ``meta`` table next to ``schema``/``exported_at``.
    """
    payload = export_payload(tree_wire)
    nodes = payload["nodes"]
    extra = dict(meta or {})
    conn = sqlite3.connect(Path(path))
    try:
        conn.execute(f"PRAGMA page_size = {PAGE_SIZE}")
        conn.execute("PRAGMA journal_mode = MEMORY")
        with conn:                                  # exactly one transaction
            for statement in SCHEMA_SQL:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute(
                "INSERT INTO session VALUES (?, ?, ?, ?)",
                (payload["session_id"],
                 None,                              # the wire carries no session timestamp
                 len(nodes),
                 json.dumps(payload["prompt_tokens"])))
            conn.executemany(
                _NODE_SQL,
                [(node["node_id"], node["parent_id"], node["step_index"], node["pos"],
                  node["token_id"], node["token_text"],
                  base64.b64decode(node["token_bytes"]), node["logit"], node["prob"],
                  node["logprob"], node["entropy"], node["forced_token_id"],
                  node["kv_blob_id"], node["created_ms"]) for node in nodes])
            conn.executemany(
                "INSERT INTO candidate VALUES (?,?,?,?,?,?,?)",
                [(node["node_id"], cand["rank"], cand["token_id"], cand["text"],
                  cand["logit"], cand["prob"], cand["logprob"])
                 for node in nodes for cand in node["candidates"]])
            conn.executemany(
                "INSERT INTO sampler VALUES (?,?,?,?,?,?)",
                [(node["node_id"], node["cfg"]["temperature"], node["cfg"]["top_k"],
                  node["cfg"]["top_p"], node["cfg"]["min_p"], node["cfg"]["seed"])
                 for node in nodes])
            conn.executemany(
                "INSERT INTO rng VALUES (?,?,?,?,?,?)",
                [(node["node_id"], node["rng_state"]["bit_generator"],
                  pack_wide(node["rng_state"]["state"]),
                  pack_wide(node["rng_state"]["inc"]),
                  node["rng_state"]["has_uint32"], node["rng_state"]["uinteger"])
                 for node in nodes])
            meta_rows = {
                "schema": SCHEMA,
                "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "active_node_id": json.dumps(payload["active_node_id"]),
            }
            meta_rows.update({key: str(value) for key, value in extra.items()})
            conn.executemany("INSERT INTO meta VALUES (?, ?)", sorted(meta_rows.items()))
    finally:
        conn.close()
    return {"session": 1, "node": len(nodes),
            "candidate": sum(len(node["candidates"]) for node in nodes),
            "sampler": len(nodes), "rng": len(nodes), "meta": len(meta_rows)}


def read_sqlite(path: Path) -> dict:
    """Reconstruct the JSON shape from a v1 database (refuses any other version)."""
    conn = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"{path} is schema version {version}, this build reads {SCHEMA_VERSION}")
        session_id, _created, _count, prompt_tokens = conn.execute(
            "SELECT id, created_ms, node_count, prompt_tokens FROM session").fetchone()
        row = conn.execute(
            "SELECT value FROM meta WHERE key = 'active_node_id'").fetchone()
        active = json.loads(row[0]) if row is not None else None
        nodes = []
        for (node_id, parent_id, step_index, pos, token_id, token_text, token_bytes,
             logit, prob, logprob, entropy, forced_token_id, kv_blob_id,
             created_ms) in conn.execute(_READ_NODE_SQL):
            candidates = [
                {"token_id": cand_id, "text": cand_text, "logit": cand_logit,
                 "prob": cand_prob, "logprob": cand_logprob, "rank": cand_rank}
                for cand_id, cand_text, cand_logit, cand_prob, cand_logprob, cand_rank
                in conn.execute(_READ_CANDIDATE_SQL, (node_id,))]
            sampler = conn.execute(
                "SELECT temperature, top_k, top_p, min_p, seed FROM sampler"
                " WHERE node_id = ?", (node_id,)).fetchone()
            rng = conn.execute(
                "SELECT bit_generator, state, inc, has_uint32, uinteger FROM rng"
                " WHERE node_id = ?", (node_id,)).fetchone()
            nodes.append({
                "node_id": node_id,
                "parent_id": parent_id,
                "step_index": step_index,
                "pos": pos,
                "token_id": token_id,
                "token_text": token_text,
                "token_bytes": base64.b64encode(bytes(token_bytes)).decode("ascii"),
                "logit": logit,
                "prob": prob,
                "logprob": logprob,
                "candidates": candidates,
                "entropy": entropy,
                "rng_state": {"bit_generator": rng[0], "state": unpack_wide(rng[1]),
                              "inc": unpack_wide(rng[2]), "has_uint32": rng[3],
                              "uinteger": rng[4]},
                "cfg": {"temperature": sampler[0], "top_k": sampler[1],
                        "top_p": sampler[2], "min_p": sampler[3], "seed": sampler[4]},
                "kv_blob_id": kv_blob_id,
                "created_ms": created_ms,
                "forced_token_id": forced_token_id,
            })
    finally:
        conn.close()
    edges = sorted([node["parent_id"], node["node_id"]]
                   for node in nodes if node["parent_id"] is not None)
    return export_payload({"session_id": session_id,
                           "prompt_tokens": json.loads(prompt_tokens),
                           "nodes": nodes, "edges": edges,
                           "active_node_id": active})
