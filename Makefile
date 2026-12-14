PY ?= .venv/bin/python
UV ?= uv
MODEL ?= /home/isaacb/Syntara/models/syntara-draft-0.5b-q8_0.gguf

.PHONY: help setup llama test test-all gate bench dev ui-install ui-dev ui-build clean

# NOTE: bench/dev/ui-* target files arrive in Tasks 9, 12 and 17. They are listed here so the
# command surface is fixed early; until then those targets fail with "no such file", which is
# expected and not a defect.

help:
	@echo "setup       create .venv and install dependencies"
	@echo "llama       fetch/verify the pinned llama.cpp b6500 bundle"
	@echo "test        run the suite without the slow gates (default)"
	@echo "test-all    run everything, including the slow 4096-token gate"
	@echo "bench       print snapshot/restore latency table"
	@echo "dev         run the API server"
	@echo "ui-install  npm install for ui/"
	@echo "ui-dev      run the Vite dev server"
	@echo "ui-build    typecheck + build the UI"

setup:
	$(UV) venv --python 3.14
	$(UV) pip install -r requirements.txt

llama:
	bash scripts/fetch_llama.sh

test:
	REWINDLLM_MODEL=$(MODEL) $(PY) -m pytest

test-all:
	REWINDLLM_MODEL=$(MODEL) $(PY) -m pytest -o addopts="--strict-markers"

bench:
	REWINDLLM_MODEL=$(MODEL) $(PY) scripts/bench_restore.py

dev:
	REWINDLLM_MODEL=$(MODEL) $(PY) -m server.main

ui-install:
	cd ui && npm install

ui-dev:
	cd ui && npm run dev

ui-build:
	cd ui && npm run build

clean:
	rm -rf .pytest_cache .ruff_cache engine/__pycache__ server/__pycache__ tests/__pycache__
