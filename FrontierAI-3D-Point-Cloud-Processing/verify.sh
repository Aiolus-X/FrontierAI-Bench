#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
for name in completion registration denoising upsampling segmentation detection; do
    echo "=== point-cloud-$name ==="
    bash "tasks/point-cloud-$name/smoke.sh"
done
echo '6/6 CPU smoke tests passed'
