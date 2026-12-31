#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -r requirements.txt
python -c 'import numpy, scipy; print(numpy.__version__, scipy.__version__)'
