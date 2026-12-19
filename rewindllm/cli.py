"""The ``rewindllm`` command line: generate, diff, assert, fork.

Exit codes are the contract: **0** success, **1** a difference or a trace mismatch was
found (that is a result, not an error), **2** usage / IO / model failure with the message
on stderr. Argparse only: no new dependency, and ``python -m rewindllm.cli`` behaves
exactly like the console script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from engine.diff import diff_paths, divergence_summary
from engine.export import read_meta
from engine.sampler import SamplerConfig
from rewindllm import (Session, TraceMismatch, UnsupportedTrace, assert_trace,
                       compare_samplers, load_trace, sweep, trace)

DEFAULT_N = 32
DEFAULT_FORK_N = 8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rewindllm",
        description="Deterministic LLM time travel: generate a trace, diff it, "
                    "assert it, fork it.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="generate a trace from a prompt")
    run.add_argument("--prompt", required=True)
    run.add_argument("-n", "--tokens", type=int, default=DEFAULT_N)
    run.add_argument("--out", type=Path, default=None)
    run.add_argument("--model", type=Path, default=None)
    run.add_argument("--temperature", type=float, default=0.8)
    run.add_argument("--top-k", type=int, default=40)
    run.add_argument("--top-p", type=float, default=0.95)
    run.add_argument("--min-p", type=float, default=0.05)
    run.add_argument("--seed", type=int, default=0)
    run.set_defaults(func=_run)

    diff = sub.add_parser("diff", help="compare two traces")
    diff.add_argument("a", type=Path)
    diff.add_argument("b", type=Path)
    diff.add_argument("--node-a", default=None)
    diff.add_argument("--node-b", default=None)
    diff.add_argument("--json", action="store_true")
    diff.set_defaults(func=_diff)

    check = sub.add_parser("assert", help="replay a trace and report the first change")
    check.add_argument("trace", type=Path)
    check.add_argument("--model", type=Path, default=None)
    check.add_argument("--at", type=int, default=None)
    check.set_defaults(func=_assert)

    fork = sub.add_parser("fork", help="fork a saved branch with a forced token")
    fork.add_argument("trace", type=Path)
    fork.add_argument("--node", required=True)
    fork.add_argument("--token", type=int, required=True)
    fork.add_argument("-n", "--tokens", type=int, default=DEFAULT_FORK_N)
    fork.add_argument("--model", type=Path, default=None)
    fork.add_argument("--out", type=Path, default=None)
    fork.set_defaults(func=_fork)

    sweep = sub.add_parser("sweep",
                            help="fork every top-k candidate at a node and rank what follows")
    sweep.add_argument("--prompt", required=True)
    sweep.add_argument("-n", "--tokens", type=int, default=8,
                       help="tokens to replay before sweeping (default: 8)")
    sweep.add_argument("--node", default=None,
                       help="node to sweep from (default: the tip after the replay)")
    sweep.add_argument("-k", type=int, default=10, help="candidates to fork (default: 10)")
    sweep.add_argument("--depth", type=int, default=4,
                       help="continuation steps per candidate (default: 4)")
    sweep.add_argument("--model", type=Path, default=None)
    sweep.add_argument("--json", action="store_true")
    sweep.add_argument("--temperature", type=float, default=0.8)
    sweep.add_argument("--top-k", type=int, default=40)
    sweep.add_argument("--top-p", type=float, default=0.95)
    sweep.add_argument("--min-p", type=float, default=0.05)
    sweep.add_argument("--seed", type=int, default=0)
    sweep.set_defaults(func=_sweep)

    compare = sub.add_parser("compare",
                             help="sample the same node under several sampler configs")
    compare.add_argument("--prompt", required=True)
    compare.add_argument("-n", "--tokens", type=int, default=8,
                         help="tokens to replay before the anchor (default: 8)")
    compare.add_argument("--node", default=None,
                         help="anchor node (default: the tip after the replay)")
    compare.add_argument("--temps", required=True,
                         help="comma-separated temperatures, e.g. 0,0.8,1.2")
    compare.add_argument("--depth", type=int, default=6,
                         help="continuation steps per sampler (default: 6)")
    compare.add_argument("--model", type=Path, default=None)
    compare.add_argument("--json", action="store_true")
    compare.add_argument("--top-k", type=int, default=40)
    compare.add_argument("--top-p", type=float, default=0.95)
    compare.add_argument("--min-p", type=float, default=0.05)
    compare.add_argument("--seed", type=int, default=0)
    compare.set_defaults(func=_compare)

    setup = sub.add_parser("setup", help="download the pinned llama.cpp runtime and test model")
    setup.add_argument("--lib-only", action="store_true", help="only the runtime, no model")
    setup.add_argument("--model-only", action="store_true", help="only the model, no runtime")
    setup.add_argument("--dir", type=Path, default=None,
                       help="install directory (default: ~/.rewindllm)")
    setup.set_defaults(func=_setup)
    return parser


SETUP_ZIP_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b6500/llama-b6500-bin-ubuntu-x64.zip"
SETUP_ZIP_SHA = "716803084e565fe779bc2d01ea576c418be141f8fabac97509bc6d7c3cd786b2"
SETUP_MODEL_URL = ("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/"
                   "qwen2.5-0.5b-instruct-q8_0.gguf")
SETUP_MODEL_SHA = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
SETUP_MODEL_NAME = "qwen2.5-0.5b-instruct-q8_0.gguf"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, sha: str, label: str) -> None:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {label}: {url}")
    with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        next_print = 0.0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total and done / total >= next_print:
                print(f"  {label}: {done * 100 // total}%")
                next_print += 0.1
    got = _sha256(part)
    if got != sha:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{label}: sha256 mismatch\n  expected {sha}\n  got      {got}")
    part.replace(dest)


def _setup(args: argparse.Namespace) -> int:
    import os
    import zipfile

    base = args.dir or Path(os.environ.get("REWINDLLM_HOME", Path.home() / ".rewindllm"))
    lib_dir = base / "llama-b6500" / "lib"
    have_lib = (lib_dir / "libllama.so").exists()
    if not args.model_only:
        if have_lib:
            print(f"runtime already present: {lib_dir}")
        else:
            zpath = base / "downloads" / "llama-b6500-bin-ubuntu-x64.zip"
            if not zpath.exists() or _sha256(zpath) != SETUP_ZIP_SHA:
                _download(SETUP_ZIP_URL, zpath, SETUP_ZIP_SHA, "llama.cpp b6500")
            lib_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf:
                for name in zf.namelist():
                    if name.endswith(".so") and "/bin/" in name:
                        (lib_dir / Path(name).name).write_bytes(zf.read(name))
            print(f"runtime: {lib_dir} ({len(list(lib_dir.glob('*.so')))} libraries)")
    if not args.lib_only:
        model = base / "models" / SETUP_MODEL_NAME
        if model.exists() and _sha256(model) == SETUP_MODEL_SHA:
            print(f"model already present: {model}")
        else:
            _download(SETUP_MODEL_URL, model, SETUP_MODEL_SHA, "Qwen2.5-0.5B-Instruct q8_0")
            print(f"model: {model} ({model.stat().st_size} B)")
    print(f"ready · install dir {base}")
    return 0


def _spill() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="rewindllm-cli-")


def _run(args: argparse.Namespace) -> int:
    cfg = SamplerConfig(temperature=args.temperature, top_k=args.top_k,
                        top_p=args.top_p, min_p=args.min_p, seed=args.seed)
    with _spill() as spill:
        result = trace(args.prompt, n=args.tokens, model=args.model, cfg=cfg,
                       spill_dir=spill)
    generated = result.path()[1:]
    mean = sum(node.entropy for node in generated) / len(generated) if generated else 0.0
    wrote = f" · wrote {args.out}" if args.out else ""
    if args.out:
        result.save(args.out)
    print(f"{len(generated)} tokens · {mean:.2f} bits mean entropy{wrote}")
    return 0


def _diff(args: argparse.Namespace) -> int:
    diff = diff_paths(load_trace(args.a), load_trace(args.b),
                      node_a=args.node_a, node_b=args.node_b)
    if args.json:
        print(json.dumps(asdict(diff), default=str, indent=2))
    else:
        print(divergence_summary(diff))
    return 0 if diff.first_divergence is None else 1


def _assert(args: argparse.Namespace) -> int:
    result = assert_trace(args.trace, model=args.model, at=args.at)
    if result.ok:
        print(f"trace ok: {result.checked} steps replayed, tokens identical")
        return 0
    print(result.mismatch)
    return 1


def _active_chain(payload: dict) -> list[dict]:
    """Root-first node dicts of the trace's active branch (its recorded path)."""
    nodes = payload["nodes"]
    by_id = {node["node_id"]: node for node in nodes}
    cursor = payload.get("active_node_id")
    if cursor is None:
        tips = [node["node_id"] for node in nodes
                if not any(other.get("parent_id") == node["node_id"] for other in nodes)]
        if len(tips) != 1:
            raise ValueError(f"trace has {len(tips)} tips and no active node: {tips}")
        cursor = tips[0]
    chain: list[dict] = []
    while cursor is not None:
        if cursor not in by_id:
            raise ValueError(f"node {cursor!r} names a missing parent")
        chain.append(by_id[cursor])
        cursor = by_id[cursor].get("parent_id")
    return list(reversed(chain))


def _fork(args: argparse.Namespace) -> int:
    payload = load_trace(args.trace)
    replay = _active_chain(payload)
    known = {node["node_id"] for node in payload["nodes"]}
    if args.node not in known:
        raise ValueError(f"trace has no node {args.node!r}; known ids: {sorted(known)[:8]}")
    meta = read_meta(args.trace)
    cfg = SamplerConfig(**payload["nodes"][0]["cfg"])
    n_ctx = int(meta.get("n_ctx", 2048))
    n_seq_max = int(meta.get("n_seq_max", 4))
    with _spill() as spill, Session(model=args.model,
                                    prompt_tokens=payload["prompt_tokens"],
                                    cfg=cfg, max_tokens=None, n_ctx=n_ctx,
                                    n_seq_max=n_seq_max, spill_dir=spill) as session:
        # Replay the whole recorded branch (ids are deterministic), so the exported
        # trace keeps the original continuation and gains the fork beside it.
        session.run(len(replay) - 1)
        child = session.fork(args.node, args.token)
        grown = session.run(args.tokens)
        if args.out:
            session.export(args.out)
    forced = (f"{child.forced_token_id} (forced) "
              if child.forced_token_id is not None else "")
    print("branch: " + forced + " ".join(f"{node.token_id}:{node.token_text.strip()!r}"
                                         for node in [child, *grown]))
    if args.out:
        print(f"wrote {args.out}")
    return 0


def _sweep(args: argparse.Namespace) -> int:
    cfg = SamplerConfig(temperature=args.temperature, top_k=args.top_k,
                        top_p=args.top_p, min_p=args.min_p, seed=args.seed)
    with _spill() as spill, Session(
            model=args.model, prompt=args.prompt, cfg=cfg, max_tokens=None,
            n_ctx=2048, n_seq_max=2, spill_dir=spill) as session:
        session.run(args.tokens)
        node_id = args.node or session.path()[-1].node_id
        result = sweep(session, node_id, k=args.k, depth=args.depth)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0
    print(f"sweep {node_id}: {len(result)} candidates · depth {args.depth} · "
          f"ranked by mean log-prob of the continuation")
    for b in result.branches:
        text = b.text.replace("\n", "⏎")
        print(f"  rank {b.rank:<2} forced {b.forced_token_id:>6}  "
              f"mean_logprob {b.mean_logprob:+.3f}  mean_H {b.mean_entropy:.2f} bits  "
              f"{b.end_reason:<6} {text!r}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    try:
        temps = [float(x) for x in args.temps.split(",") if x.strip() != ""]
    except ValueError:
        raise ValueError(f"--temps expects comma-separated numbers, got {args.temps!r}") from None
    configs = [{"temperature": t, "top_k": args.top_k, "top_p": args.top_p,
                "min_p": args.min_p, "seed": args.seed} for t in temps]
    base = SamplerConfig(temperature=temps[0], top_k=args.top_k, top_p=args.top_p,
                         min_p=args.min_p, seed=args.seed)
    with _spill() as spill, Session(
            model=args.model, prompt=args.prompt, cfg=base, max_tokens=None,
            n_ctx=2048, n_seq_max=2, spill_dir=spill) as session:
        session.run(args.tokens)
        node_id = args.node or session.path()[-1].node_id
        result = compare_samplers(session, node_id, configs, depth=args.depth)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0
    print(f"compare {result.node_id} (anchor {result.anchor_token_id} "
          f"{result.anchor_text.strip()!r}): {len(result)} samplers · depth {result.depth}")
    for run in result.runs:
        text = run.text.replace("\n", "⏎")
        print(f"  T={run.cfg.get('temperature')}  seed {run.cfg.get('seed', 0)}  "
              f"mean_logprob {run.mean_logprob:+.3f}  mean_H {run.mean_entropy:.2f} bits  "
              f"{run.end_reason:<6} {text!r}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (TraceMismatch, UnsupportedTrace) as exc:
        print(f"rewindllm: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"rewindllm: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
