"""pytest plugin: a `rewindllm` fixture for asserting saved traces in CI.

    def test_generation_did_not_drift(rewindllm):
        result = rewindllm.assert_trace("traces/greeting.json")
        assert result.ok, result.mismatch

The fixture is the package itself, so nothing new to learn: `assert_trace`,
`load_trace`, `diff_files`, `Session`, `trace`, `sweep`. Installed as a pytest11
entry point, so no conftest import is needed once `rewindllm-cli` is installed.
"""
from __future__ import annotations

import pytest

import rewindllm as _sdk


@pytest.fixture
def rewindllm():
    """The rewindllm package: assert_trace, load_trace, diff_files, Session, ..."""
    return _sdk
