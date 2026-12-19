"""The pytest11 fixture hands tests the package: assert_trace, load_trace, Session."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_rewindllm_fixture_is_the_package(tmp_path: Path) -> None:
    test = tmp_path / "test_fixture.py"
    test.write_text(
        "def test_it(rewindllm):\n"
        "    assert callable(rewindllm.assert_trace)\n"
        "    assert callable(rewindllm.load_trace)\n"
        "    assert rewindllm.TraceMismatch is not None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "rewindllm.pytest_plugin", str(test)],
        cwd=tmp_path,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "1 passed" in proc.stdout
