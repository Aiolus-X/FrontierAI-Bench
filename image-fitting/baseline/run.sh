#!/usr/bin/env bash
set -euo pipefail
baseline=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python "$baseline/train.py" "$@"
