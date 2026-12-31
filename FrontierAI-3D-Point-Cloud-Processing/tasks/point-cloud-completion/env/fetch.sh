#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
commit=e890be8653af8ac55ee73d573936d50d461e80e5
if [[ ! -d Hyper-PCN/.git ]]; then
    [[ ! -e Hyper-PCN ]] || { echo 'Move existing env/Hyper-PCN aside first' >&2; exit 1; }
    git init -q Hyper-PCN
    git -C Hyper-PCN config core.autocrlf false
    git -C Hyper-PCN remote add origin https://github.com/Rinfly/Hyper-PCN.git
fi
cd Hyper-PCN
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
    git fetch --depth=1 origin "$commit"
    git checkout --detach "$commit"
fi
[[ "$(git rev-parse HEAD)" = "$commit" ]] || { echo 'Wrong Hyper-PCN revision' >&2; exit 1; }
git diff --exit-code --quiet HEAD -- || { echo 'Tracked Hyper-PCN files changed' >&2; exit 1; }
echo "Hyper-PCN $commit"
