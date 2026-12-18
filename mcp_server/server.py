"""A dependency-free MCP server (stdio, newline-delimited JSON-RPC 2.0).

It exposes RewindLLM to an agent as six tools so an agent can debug its own
generations: look at what the model almost said, fork it, sweep the alternatives,
diff two branches, and assert a saved trace still replays.

Use it from an MCP client (Claude Desktop, Claude Code, Cursor, ...) with a command
like::

    {"command": "python", "args": ["-m", "mcp_server.server"],
     "env": {"REWINDLLM_MODEL": "/path/to/model.gguf"}}

Only stdout carries protocol frames; anything a tool prints goes back inside a
``tools/call`` result, and diagnostics go to stderr.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "rewindllm", "version": "0.2.0"}


def _tool_defs() -> list[dict[str, Any]]:
    return [
        {
            "name": "trace",
            "description": "Generate a few tokens with a local GGUF model and show each step's "
                           "chosen token, native probability and entropy (bits). Greedy by default.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "n": {"type": "integer", "default": 8, "minimum": 1},
                    "temperature": {"type": "number", "default": 0.0},
                    "seed": {"type": "integer", "default": 0},
                    "model": {"type": "string"},
                    "save_to": {"type": "string", "description": "optional .json path"},
                },
                "required": ["prompt"],
            },
        },
        {
            "name": "fork",
            "description": "Force a token at a node of a saved trace and continue; returns the new branch.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "trace": {"type": "string"},
                    "node": {"type": "string"},
                    "token": {"type": "integer"},
                    "n": {"type": "integer", "default": 4},
                    "model": {"type": "string"},
                    "out": {"type": "string"},
                },
                "required": ["trace", "node", "token"],
            },
        },
        {
            "name": "sweep",
            "description": "Fork the top-k candidates at a node, continue `depth` steps each, and "
                           "rank them by mean log-probability.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "n": {"type": "integer", "default": 8},
                    "k": {"type": "integer", "default": 5},
                    "depth": {"type": "integer", "default": 3},
                    "temperature": {"type": "number", "default": 0.8},
                    "seed": {"type": "integer", "default": 0},
                    "model": {"type": "string"},
                },
                "required": ["prompt"],
            },
        },
        {
            "name": "compare_samplers",
            "description": "Sample the same KV state under several temperatures and compare their "
                           "continuations on one log-probability / entropy scale.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "n": {"type": "integer", "default": 8},
                    "temps": {"type": "array", "items": {"type": "number"}, "default": [0.0, 0.8, 1.2]},
                    "depth": {"type": "integer", "default": 4},
                    "seed": {"type": "integer", "default": 0},
                    "model": {"type": "string"},
                },
                "required": ["prompt"],
            },
        },
        {
            "name": "diff",
            "description": "Compare two saved traces: shared prefix, first divergence, logit deltas.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "string"},
                    "node_a": {"type": "string"},
                    "node_b": {"type": "string"},
                },
                "required": ["a", "b"],
            },
        },
        {
            "name": "assert_trace",
            "description": "Replay a saved trace's prompt and sampler config and report the first "
                           "token that changed (for CI / regression checks).",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "model": {"type": "string"}},
                "required": ["path"],
            },
        },
    ]


def _text(value: str, *, error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": value}], "isError": error}


def _arg(args: dict[str, Any], key: str, default: Any = None) -> Any:
    return args.get(key, default)


def tool_trace(args: dict[str, Any]) -> dict[str, Any]:
    from engine.sampler import SamplerConfig
    from rewindllm import trace

    cfg = SamplerConfig(temperature=float(_arg(args, "temperature", 0.0)),
                        seed=int(_arg(args, "seed", 0)))
    out = trace(str(args["prompt"]), n=int(_arg(args, "n", 8)), model=_arg(args, "model"),
                cfg=cfg, spill_dir=".rewind-mcp")
    nodes = out.path()[1:]
    lines = [f"step  token                                    prob     entropy  text"]
    for i, node in enumerate(nodes):
        text = node.token_text.replace("\n", "⏎")
        lines.append(f"{i:>4}  {node.token_id:>7} {text!r:<32} {node.prob:8.4f} {node.entropy:7.2f}  ")
    mean = sum(n.entropy for n in nodes) / len(nodes) if nodes else 0.0
    lines.append(f"{len(nodes)} tokens · mean entropy {mean:.2f} bits")
    if args.get("save_to"):
        out.save(Path(str(args["save_to"])))
        lines.append(f"wrote {args['save_to']}")
    return _text("\n".join(lines))


def tool_fork(args: dict[str, Any]) -> dict[str, Any]:
    from rewindllm import load_trace

    payload = load_trace(Path(str(args["trace"])))
    node = str(args["node"])
    token = int(args["token"])
    n = int(_arg(args, "n", 4))
    # Delegate to the CLI implementation semantics: replay the active path, then fork.
    from rewindllm.cli import _active_chain  # local import keeps module import cheap
    chain = _active_chain(payload)
    cfg = payload["nodes"][0]["cfg"]
    from rewindllm import Session
    from engine.sampler import SamplerConfig

    with Session(model=_arg(args, "model"), prompt_tokens=tuple(payload["prompt_tokens"]),
                 cfg=SamplerConfig(**cfg), max_tokens=None, n_ctx=2048, n_seq_max=2,
                 spill_dir=".rewind-mcp") as session:
        session.run(len(chain) - 1)
        child = session.fork(node, token)
        grown = session.run(n)
        if args.get("out"):
            session.export(Path(str(args["out"])))
    parts = [f"{child.forced_token_id} (forced)", *[f"{g.token_id}:{g.token_text.strip()!r}" for g in grown]]
    return _text("branch: " + " ".join(parts))


def tool_sweep(args: dict[str, Any]) -> dict[str, Any]:
    from engine.sampler import SamplerConfig
    from rewindllm import Session, sweep

    cfg = SamplerConfig(temperature=float(_arg(args, "temperature", 0.8)),
                        seed=int(_arg(args, "seed", 0)))
    with Session(model=_arg(args, "model"), prompt=str(args["prompt"]), cfg=cfg, max_tokens=None,
                 n_ctx=2048, n_seq_max=2, spill_dir=".rewind-mcp") as session:
        session.run(int(_arg(args, "n", 8)))
        result = sweep(session, session.path()[-1].node_id, k=int(_arg(args, "k", 5)),
                       depth=int(_arg(args, "depth", 3)))
    lines = [f"sweep {result.node_id}: {len(result)} candidates · depth {result.depth}"]
    for b in result.branches:
        lines.append(f"  rank {b.rank:<2} forced {b.forced_token_id:>6}  "
                     f"mean_logprob {b.mean_logprob:+.3f}  mean_H {b.mean_entropy:.2f}  {b.text!r}")
    return _text("\n".join(lines))


def tool_compare(args: dict[str, Any]) -> dict[str, Any]:
    from engine.sampler import SamplerConfig
    from rewindllm import Session, compare_samplers

    temps = [float(t) for t in _arg(args, "temps", [0.0, 0.8, 1.2])]
    seed = int(_arg(args, "seed", 0))
    configs = [{"temperature": t, "seed": seed} for t in temps]
    with Session(model=_arg(args, "model"), prompt=str(args["prompt"]), cfg=SamplerConfig(temperature=temps[0], seed=seed),
                 max_tokens=None, n_ctx=2048, n_seq_max=2, spill_dir=".rewind-mcp") as session:
        session.run(int(_arg(args, "n", 8)))
        result = compare_samplers(session, session.path()[-1].node_id, configs,
                                  depth=int(_arg(args, "depth", 4)))
    lines = [f"compare {result.node_id} (anchor {result.anchor_token_id}): {len(result)} samplers"]
    for run in result.runs:
        lines.append(f"  T={run.cfg.get('temperature')}  mean_logprob {run.mean_logprob:+.3f}  "
                     f"mean_H {run.mean_entropy:.2f}  {run.text!r}")
    return _text("\n".join(lines))


def tool_diff(args: dict[str, Any]) -> dict[str, Any]:
    from engine.diff import diff_paths, divergence_summary
    from rewindllm import load_trace

    diff = diff_paths(load_trace(Path(str(args["a"]))), load_trace(Path(str(args["b"]))),
                      node_a=args.get("node_a"), node_b=args.get("node_b"))
    return _text(divergence_summary(diff))


def tool_assert(args: dict[str, Any]) -> dict[str, Any]:
    from rewindllm import TraceMismatch, UnsupportedTrace, assert_trace

    try:
        result = assert_trace(Path(str(args["path"])), model=args.get("model"))
    except (TraceMismatch, UnsupportedTrace) as exc:
        return _text(str(exc), error=True)
    if result.ok:
        return _text(f"trace ok: {result.checked} steps replayed, tokens identical")
    return _text(str(result.mismatch), error=True)


TOOLS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "trace": tool_trace,
    "fork": tool_fork,
    "sweep": tool_sweep,
    "compare_samplers": tool_compare,
    "diff": tool_diff,
    "assert_trace": tool_assert,
}


def handle(request: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC message. Returns the response, or None for a notification."""
    method = request.get("method")
    req_id = request.get("id")
    is_notification = "id" not in request
    if method == "initialize":
        result: Any = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                       "serverInfo": SERVER_INFO}
    elif method == "notifications/initialized" or (is_notification and method and method.startswith("notifications/")):
        return None
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": _tool_defs()}
    elif method == "tools/call":
        params = request.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = TOOLS.get(name)
        if fn is None:
            return _error(req_id, -32602, f"unknown tool {name!r}; known: {sorted(TOOLS)}")
        if not isinstance(args, dict):
            return _error(req_id, -32602, "arguments must be an object")
        try:
            result = fn(args)
        except Exception as exc:  # noqa: BLE001 - a tool failure is a result, not a crash
            result = _text(f"{type(exc).__name__}: {exc}", error=True)
    else:
        if is_notification:
            return None
        return _error(req_id, -32601, f"Method not found: {method}")
    if is_notification:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def serve(stdin=None, stdout=None) -> int:  # pragma: no cover - exercised via subprocess
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            stdout.write(json.dumps(_error(None, -32700, f"parse error: {exc}")) + "\n")
            stdout.flush()
            continue
        response = handle(request)
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(serve())
