PY ?= .venv/bin/python
UV ?= uv
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: help doctor setup all llama model test test-all bench dev e2e gif ui-install ui-dev ui-build demo clean

help:
	@echo "make all        setup + pinned llama.cpp + gate model + UI build (first run)"
	@echo "make doctor     print the environment facts this project depends on"
	@echo "make setup      create .venv and install pinned dependencies"
	@echo "make llama      fetch/verify the pinned llama.cpp b6500 bundle (~12 MB)"
	@echo "make model      fetch the test GGUF (~644 MB, sha256-checked)"
	@echo "make test       run the suite without the slow gates (default)"
	@echo "make test-all   run everything, including the slow 4096-token gate"
	@echo "make bench      print the snapshot/restore latency table (needs the model)"
	@echo "make dev        run the API server on $(HOST):$(PORT)"
	@echo "make ui-install npm install for ui/"
	@echo "make ui-dev     run the Vite dev server (proxies /api to :8000)"
	@echo "make ui-build   typecheck + build the UI into ui/dist"
	@echo "make e2e        Gate 4 in a real browser (needs make demo running + requirements-dev)"
	@echo "make gif        re-record docs/assets/demo.gif (needs make demo running)"
	@echo "make demo       build the UI, then serve app + API from one port"
	@echo "make clean      remove caches and build output"

all: setup llama model ui-build

doctor:
	@echo "python   $(shell $(PY) -V 2>&1 || echo 'missing — run make setup')"
	@echo "uv       $(shell $(UV) --version 2>&1 || echo missing)"
	@echo "node     $(shell node -v 2>&1 || echo 'missing (only needed for the UI)')"
	@echo "libllama $(shell ls -l third_party/llama-b6500/lib/libllama.so 2>/dev/null | awk '{print $$5, $$9}' || echo 'missing — run make llama')"
	@echo "model    $(shell ls -l .models/*.gguf 2>/dev/null | awk '{print $$5, $$9}' || echo 'missing — run make model')"
	@echo "abi      $(shell $(PY) -c 'from engine import llama_bindings as b; print(len(b._ABI), "entries validated")' 2>&1 | tail -1)"
	@echo "ram      $(shell awk '/MemAvailable/{printf "%.0f MiB available", $$2/1024}' /proc/meminfo)"

setup:
	@# --allow-existing so re-running `make setup` is idempotent: plain `uv venv`
	@# exits non-zero when .venv is already there, which made the documented
	@# first-run target fail on every subsequent run.
	$(UV) venv --allow-existing --python 3.14
	$(UV) pip install --python .venv/bin/python -r requirements.txt

llama:
	bash scripts/fetch_llama.sh

model:
	bash scripts/fetch_model.sh

test:
	mkdir -p .tmp
	TMPDIR=$(CURDIR)/.tmp $(PY) -m pytest

test-all:
	mkdir -p .tmp
	TMPDIR=$(CURDIR)/.tmp $(PY) -m pytest -o addopts="--strict-markers"

bench:
	$(PY) scripts/bench_restore.py

dev:
	REWINDLLM_HOST=$(HOST) REWINDLLM_PORT=$(PORT) $(PY) -m server.main

e2e:
	$(PY) scripts/e2e_gate4.py

gif:
	$(PY) scripts/record_demo.py

ui-install:
	cd ui && npm install

ui-dev:
	cd ui && npm run dev

ui-build:
	cd ui && npm run build

demo: ui-build
	@echo "serving the built UI and the API on http://$(HOST):$(PORT)"
	REWINDLLM_HOST=$(HOST) REWINDLLM_PORT=$(PORT) $(PY) -m server.main

clean:
	rm -rf .pytest_cache .ruff_cache .rewind .rewind-bench engine/__pycache__ server/__pycache__ tests/__pycache__ ui/dist
