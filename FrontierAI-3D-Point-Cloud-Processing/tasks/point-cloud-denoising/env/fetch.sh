#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
url=https://github.com/git-guocc/ASDN.git
rev=43704a0b1601b3b2a18d8d0e32cfc9e59638d592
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
