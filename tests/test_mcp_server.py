"""The MCP server: protocol frames without a model, and one model-backed tool call."""
from __future__ import annotations

import json
import subprocess
import sys

from mcp_server.server import TOOLS, handle


def test_initialize_list_and_ping_need_no_model():
    init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["protocolVersion"]
    assert init["result"]["serverInfo"]["name"] == "rewindllm"
    assert init["result"]["capabilities"] == {"tools": {}}
    # A notification gets no response at all.
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    listed = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in listed["result"]["tools"]]
    assert names == ["trace", "fork", "sweep", "compare_samplers", "diff", "assert_trace"]
    assert set(names) == set(TOOLS)
    for tool in listed["result"]["tools"]:
        assert tool["inputSchema"]["type"] == "object" and tool["description"]
    assert handle({"jsonrpc": "2.0", "id": 3, "method": "ping"})["result"] == {}


def test_unknown_method_tool_and_failing_tool_are_results_not_crashes():
    assert handle({"jsonrpc": "2.0", "id": 1, "method": "nope"})["error"]["code"] == -32601
    unknown = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                      "params": {"name": "nope", "arguments": {}}})
    assert unknown["error"]["code"] == -32602
    bad = handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                  "params": {"name": "diff", "arguments": {"a": "/no/such/a.json", "b": "/no/b.json"}}})
    assert bad["result"]["isError"] is True
    assert "FileNotFoundError" in bad["result"]["content"][0]["text"]


def test_stdio_frames_roundtrip_through_a_real_subprocess():
    frames = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "assert_trace", "arguments": {"path": "/no/such/trace.json"}}},
    ]
    stdin = "\n".join(json.dumps(f) for f in frames) + "\n"
    proc = subprocess.run([sys.executable, "-m", "mcp_server.server"], input=stdin,
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert [r["id"] for r in lines] == [1, 2, 3]           # notification produced no frame
    assert lines[0]["result"]["serverInfo"]["name"] == "rewindllm"
    assert len(lines[1]["result"]["tools"]) == 6
    assert lines[2]["result"]["isError"] is True


def test_trace_tool_runs_the_model_and_reports_entropy(model_path):
    result = handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                     "params": {"name": "trace",
                                "arguments": {"prompt": "A list of three fruits is:", "n": 3,
                                              "model": str(model_path)}}})
    text = result["result"]["content"][0]["text"]
    assert result["result"]["isError"] is False
    assert "3 tokens · mean entropy" in text
    assert text.count("\n") == 4              # header + 3 steps + summary
