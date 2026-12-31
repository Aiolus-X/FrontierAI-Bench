#!/usr/bin/env bash
set -euo pipefail
dest="${1:?Specify a new directory for the upstream source}"
test ! -e "$dest" || { echo "Directory exists: $dest" >&2; exit 2; }
git init -q "$dest"
git -C "$dest" remote add origin https://github.com/V-DETR/V-DETR.git
ref=9062d75fe2c91e5d4a771b5325483fc330a3e827
git -C "$dest" fetch --depth 1 origin "$ref"
git -C "$dest" checkout -q --detach FETCH_HEAD
test "$(git -C "$dest" rev-parse HEAD)" = "$ref"
