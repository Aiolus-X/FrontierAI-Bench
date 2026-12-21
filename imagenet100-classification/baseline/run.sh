#!/usr/bin/env bash
set -euo pipefail
baseline=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
seconds=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["resources"]["timeout_seconds"])' "$baseline/../task.json")
exec timeout --signal=KILL "${seconds}s" python3 "$baseline/train.py" "$@"
