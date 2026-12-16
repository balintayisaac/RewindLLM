"""Shared fixtures for the RewindLLM test suite.

Design rule: a missing prerequisite is a *failure* with instructions, never a skip.
The only permitted non-PASS outcome in the suite is Task 18's explicit
BLOCKED-RESOURCE verdict, which is written to reports/ rather than skipped.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LLAMA_DIR = ROOT / "third_party" / "llama-b6500"
LIB_DIR = LLAMA_DIR / "lib"
INCLUDE_DIR = LLAMA_DIR / "include"

# The gate model is a small public GGUF fetched into the repo by
# scripts/fetch_model.sh, so a checkout is self-contained and no test depends on
# the operator's private model directory. Override with REWINDLLM_MODEL.
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / ".models" / "qwen2.5-0.5b-instruct-q8_0.gguf"
MODEL_SHA256 = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"

FETCH_HINT = "run scripts/fetch_llama.sh first (downloads the pinned b6500 bundle)"


def model_path_from_env(var: str = "REWINDLLM_MODEL") -> Path:
    return Path(os.environ.get(var, DEFAULT_MODEL))


@pytest.fixture(scope="session")
def lib_dir() -> Path:
    if not (LIB_DIR / "libllama.so").exists():
        pytest.fail(f"libllama.so not found in {LIB_DIR} — {FETCH_HINT}")
    return LIB_DIR


@pytest.fixture(scope="session")
def include_dir() -> Path:
    if not (INCLUDE_DIR / "llama.h").exists():
        pytest.fail(f"llama.h not found in {INCLUDE_DIR} — {FETCH_HINT}")
    return INCLUDE_DIR


@pytest.fixture(scope="session")
def probe_output(include_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, int]:
    """Compile tools/abi_probe.c against the fetched headers and parse its output."""
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.fail("gcc is required to verify the ctypes ABI guard")

    binary = tmp_path_factory.mktemp("abi_probe") / "abi_probe"
    src = ROOT / "tools" / "abi_probe.c"
    proc = subprocess.run(
        [gcc, "-I", str(include_dir), str(src), "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.fail(f"abi_probe.c failed to compile:\n{proc.stderr}")

    out = subprocess.run([str(binary)], capture_output=True, text=True, check=True).stdout
    result: dict[str, int] = {}
    for line in out.splitlines():
        key, _, value = line.partition("=")
        result[key.strip()] = int(value)
    return result


@pytest.fixture(scope="session")
def model_path() -> Path:
    path = model_path_from_env()
    if not path.exists():
        pytest.fail(f"gate model not found: {path} — run scripts/fetch_model.sh "
                    f"(or set REWINDLLM_MODEL)")
    return path
