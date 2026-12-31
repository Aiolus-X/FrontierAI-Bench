#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
url=https://github.com/Baty2023/PDANS.git
rev=15355e200e8e86658c602951a2751cd9125b2e51
dest=.cache/upstream
if [[ ! -d "$dest" ]]; then
  mkdir -p .cache
  tmp=$(mktemp -d .cache/source.XXXXXX)
  trap 'rm -rf "$tmp"' EXIT
  git init -q "$tmp"
  git -C "$tmp" fetch --depth=1 "$url" "$rev"
  git -C "$tmp" checkout -q --detach FETCH_HEAD
  mv "$tmp" "$dest"
fi
[[ "$(git -C "$dest" rev-parse HEAD)" == "$rev" ]] || { echo "Unexpected upstream revision" >&2; exit 1; }
git -C "$dest" diff --quiet HEAD -- || { echo "Modified upstream source" >&2; exit 1; }
