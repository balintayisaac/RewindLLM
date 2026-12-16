#!/usr/bin/env bash
# Fetch the small public GGUF used by the test suite and the demo.
#
# 644 MiB Qwen2.5-0.5B-Instruct q8_0. Pinned by sha256 so a corrupted or
# substituted file fails loudly instead of producing plausible-looking logits.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$here/.models/qwen2.5-0.5b-instruct-q8_0.gguf"
url="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf"
sha="ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"

mkdir -p "$here/.models"

if [[ -f "$dest" ]] && echo "$sha  $dest" | sha256sum -c --status -; then
  echo "model already present and verified: $dest"
  exit 0
fi

echo "downloading $url"
curl -L --retry 3 --continue-at - -o "$dest.part" "$url"
echo "$sha  $dest.part" | sha256sum -c -
mv "$dest.part" "$dest"
echo "ok: $dest"
