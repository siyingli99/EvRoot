#!/bin/bash
# Install tides_sim into the given Python interpreter (default: the active one).
#   bash setup_env.sh [PYTHON]
set -euo pipefail
cd "$(dirname "$0")"
PY=${1:-python}
"$PY" -m pip install --no-deps --no-build-isolation -e . -q
"$PY" -c "import tides_sim, torch; print('tides_sim ok, torch', torch.__version__)"
