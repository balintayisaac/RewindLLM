#!/usr/bin/env bash
# Fetch the pinned llama.cpp prebuilt binaries and matching headers.
#
# Pinned to tag b6500 on purpose: master deprecated llama_decode()/llama_batch_init()
# in favour of llama_process()/llama_batch_ext_*, and this project binds the older,
# settled API surface. Do not bump the tag without re-running tests/test_abi.py.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="b6500"
ZIP_NAME="llama-b6500-bin-ubuntu-x64.zip"
ZIP_SHA="716803084e565fe779bc2d01ea576c418be141f8fabac97509bc6d7c3cd786b2"
URL="https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/${ZIP_NAME}"

DEST="$ROOT/third_party/llama-b6500"
DL="$ROOT/third_party/downloads"
ZIP="$DL/$ZIP_NAME"

mkdir -p "$DEST/lib" "$DEST/include" "$DL"

if [[ ! -f "$ZIP" ]]; then
  echo "==> downloading $URL"
  curl -fL --retry 3 --retry-delay 2 -o "$ZIP.part" "$URL"
  mv "$ZIP.part" "$ZIP"
else
  echo "==> using cached $ZIP"
fi

echo "==> verifying sha256"
if ! echo "$ZIP_SHA  $ZIP" | sha256sum -c - >/dev/null 2>&1; then
  echo "ERROR: sha256 mismatch for $ZIP" >&2
  echo "expected $ZIP_SHA" >&2
  echo "got      $(sha256sum "$ZIP" | cut -d' ' -f1)" >&2
  exit 2
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
unzip -q -o "$ZIP" -d "$WORK"
BIN="$(find "$WORK" -type d -name bin -print -quit)"
if [[ -z "$BIN" ]]; then
  echo "ERROR: no bin/ directory inside $ZIP" >&2
  exit 3
fi

echo "==> extracting shared libraries"
# libllama.so links against libggml.so, which loads libggml-cpu-*.so per host CPU.
cp -f "$BIN"/libllama.so "$BIN"/libggml.so "$BIN"/libggml-base.so "$BIN"/libggml-rpc.so "$DEST/lib/"
for cpu in "$BIN"/libggml-cpu-*.so; do
  [[ -e "$cpu" ]] && cp -f "$cpu" "$DEST/lib/"
done

HDRS="include/llama.h ggml/include/ggml.h ggml/include/ggml-cpu.h \
ggml/include/ggml-backend.h ggml/include/ggml-alloc.h ggml/include/ggml-opt.h"

if [[ -n "${REWINDLLM_HEADERS:-}" ]]; then
  echo "==> copying headers from $REWINDLLM_HEADERS"
  for h in $HDRS; do
    cp -f "$REWINDLLM_HEADERS/$(basename "$h")" "$DEST/include/"
  done
else
  echo "==> fetching headers for tag $TAG (the release zip ships binaries only)"
  for h in $HDRS; do
    curl -fsSL --retry 3 -o "$DEST/include/$(basename "$h")" \
      "https://raw.githubusercontent.com/ggml-org/llama.cpp/${TAG}/${h}"
  done
fi

echo "==> done"
printf '   libs:    %s\n' "$(ls "$DEST/lib" | wc -l) files, $(du -sh "$DEST/lib" | cut -f1)"
printf '   headers: %s\n' "$(ls "$DEST/include" | tr '\n' ' ')"
printf '   llama.h: %s\n' "$(grep -m1 -o 'b[0-9]\+' "$DEST/include/llama.h" || echo 'tag not in header')"
