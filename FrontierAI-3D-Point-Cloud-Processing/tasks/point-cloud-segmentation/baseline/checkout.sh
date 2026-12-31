#!/usr/bin/env bash
set -euo pipefail
dest="${1:?Specify a new directory for the upstream source}"
test ! -e "$dest" || { echo "Directory exists: $dest" >&2; exit 2; }
git init -q "$dest"
git -C "$dest" remote add origin https://github.com/Javion1111/PointLiBR.git
ref=cba84bddef3c28fc262a134b3d88709f4a164998
git -C "$dest" fetch --depth 1 origin "$ref"
git -C "$dest" checkout -q --detach FETCH_HEAD
test "$(git -C "$dest" rev-parse HEAD)" = "$ref"
