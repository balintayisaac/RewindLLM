"""The ``rewindllm`` CLI, driven as a subprocess — exactly how CI would call it.

Each call loads the repo model in its own process, so these tests never hold a model in
the pytest process (the module's own peak is a few tens of MB). Exit codes are the
contract: 0 success, 1 a difference/mismatch, 2 usage or IO.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".tmp"


def cli(*args: str, timeout: float = 300.0) -> subprocess.CompletedProcess:
    env = {**os.environ, "TMPDIR": str(TMP)}
    return subprocess.run([sys.executable, "-m", "rewindllm.cli", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=timeout, env=env)


def _copy(source: Path, target: Path, mutate=None) -> Path:
    """A new trace file made from ``source`` (optionally edited) at ``target``."""
    payload = json.loads(source.read_text(encoding="utf-8"))
    if mutate is not None:
        mutate(payload)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


@pytest.fixture(scope="module")
def traces(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Two runs of the same prompt/seed, plus a mutated copy and a branch."""
    out = tmp_path_factory.mktemp("cli")
    first = out / "a.json"
    second = out / "b.json"
    ran = cli("run", "--prompt", "Once upon a time", "-n", "4", "--out", str(first))
    assert ran.returncode == 0, ran.stderr
    again = cli("run", "--prompt", "Once upon a time", "-n", "4", "--out", str(second))
    assert again.returncode == 0, again.stderr
    return {"a": first, "b": second, "dir": out}


def test_help_exits_zero() -> None:
    done = cli("--help")
    assert done.returncode == 0
    assert "usage: rewindllm" in done.stdout
    assert {"run", "diff", "assert", "fork"} <= set(re.findall(r"\{(.*?)\}", done.stdout)[0]
                                                   .split(","))


def test_run_prints_a_summary_and_writes_a_trace(traces: dict[str, Path]) -> None:
    first = traces["a"]
    assert first.is_file()
    again = cli("run", "--prompt", "Once upon a time", "-n", "4",
                "--out", str(traces["dir"] / "summary.json"))
    assert again.returncode == 0, again.stderr
    assert re.match(r"^\d+ tokens · \d+\.\d\d bits mean entropy · wrote .+$",
                    again.stdout.strip()), again.stdout
    payload = json.loads(first.read_text(encoding="utf-8"))
    assert payload["schema"] == "rewindllm.trace/1" and payload["meta"]["fingerprint"]
    assert list(payload)[:2] == ["schema", "meta"]


def test_assert_passes_and_reports_an_edit(traces: dict[str, Path]) -> None:
    ok = cli("assert", str(traces["a"]))
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout.startswith("trace ok:")

    mutated = _copy(traces["a"], traces["dir"] / "mutated.json",
                    lambda data: data["nodes"][3].__setitem__(
                        "token_id", data["nodes"][3]["token_id"] + 1))
    failed = cli("assert", str(mutated))
    assert failed.returncode == 1, (failed.stdout, failed.stderr)
    assert "step 3" in failed.stdout
    assert "trace ok" not in failed.stdout


def test_diff_identical_traces_exit_zero(traces: dict[str, Path]) -> None:
    done = cli("diff", str(traces["a"]), str(traces["b"]))
    assert done.returncode == 0, (done.stdout, done.stderr)
    assert "identical" in done.stdout
    as_json = cli("diff", str(traces["a"]), str(traces["b"]), "--json")
    assert as_json.returncode == 0
    assert json.loads(as_json.stdout)["first_divergence"] is None


def test_diff_reports_a_divergence(traces: dict[str, Path]) -> None:
    mutated = _copy(traces["a"], traces["dir"] / "diverged.json",
                    lambda data: data["nodes"][2].__setitem__(
                        "token_id", data["nodes"][2]["token_id"] + 7))
    done = cli("diff", str(traces["a"]), str(mutated))
    assert done.returncode == 1, (done.stdout, done.stderr)
    assert "first difference at step 2" in done.stdout


def test_fork_prints_the_branch_and_writes_it(traces: dict[str, Path]) -> None:
    payload = json.loads(traces["a"].read_text(encoding="utf-8"))
    parent = payload["nodes"][1]
    token = min(parent["candidates"], key=lambda c: c["prob"])["token_id"]
    out = traces["dir"] / "branch.json"
    done = cli("fork", str(traces["a"]), "--node", parent["node_id"],
               "--token", str(token), "-n", "2", "--out", str(out))
    assert done.returncode == 0, (done.stdout, done.stderr)
    assert done.stdout.startswith("branch:")
    assert str(token) in done.stdout                    # the forced token is named
    assert out.is_file()
    branch = json.loads(out.read_text(encoding="utf-8"))
    forced = [node for node in branch["nodes"] if node["forced_token_id"] is not None]
    assert forced and forced[0]["forced_token_id"] == token
    assert forced[0]["parent_id"] == parent["node_id"]
    assert len([node for node in branch["nodes"]
                if node["parent_id"] == parent["node_id"]]) == 2


def test_assert_refuses_a_forked_trace_with_an_explanation(
        traces: dict[str, Path]) -> None:
    payload = json.loads(traces["a"].read_text(encoding="utf-8"))
    parent = payload["nodes"][2]
    token = min(parent["candidates"], key=lambda c: c["prob"])["token_id"]
    forked = traces["dir"] / "forked.json"
    made = cli("fork", str(traces["a"]), "--node", parent["node_id"],
               "--token", str(token), "-n", "1", "--out", str(forked))
    assert made.returncode == 0, made.stderr
    refused = cli("assert", str(forked))
    assert refused.returncode == 2, (refused.stdout, refused.stderr)
    assert refused.stdout == ""
    assert "forced token" in refused.stderr
    assert "rewindllm diff" in refused.stderr


def test_assert_refuses_a_trace_without_geometry(traces: dict[str, Path]) -> None:
    stripped = traces["dir"] / "no-geometry.json"
    data = json.loads(traces["a"].read_text(encoding="utf-8"))
    data["meta"].pop("n_ctx")
    data["meta"].pop("n_seq_max")
    stripped.write_text(json.dumps(data, indent=2), encoding="utf-8")
    refused = cli("assert", str(stripped))
    assert refused.returncode == 2, (refused.stdout, refused.stderr)
    assert "predates the geometry" in refused.stderr
    assert "export" in refused.stderr and refused.stdout == ""


def test_usage_and_io_errors_exit_two(traces: dict[str, Path]) -> None:
    assert cli("run").returncode == 2                   # --prompt is required
    missing = cli("diff", str(traces["a"]), str(traces["dir"] / "nope.json"))
    assert missing.returncode == 2 and "nope" in missing.stderr
    bad = cli("assert", str(traces["dir"] / "nope.json"))
    assert bad.returncode == 2 and bad.stderr.startswith("rewindllm: ")
