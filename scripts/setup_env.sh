#!/bin/bash
# One-step environment setup: conda env "evroot" (Python 3.10, PyTorch 2.7 + CUDA 12.8, gsplat 1.3 from
# requirements.txt),
# editable install of the package, CUDA extension build and a self-check.
#   bash scripts/setup_env.sh                 # env name "evroot"
#   EVROOT_ENV=myenv bash scripts/setup_env.sh
#   EVROOT_CONDA_CHANNEL=<conda-forge mirror URL> bash scripts/setup_env.sh   # if your conda channels fail
# Requirements: Linux, NVIDIA driver for CUDA 12.8, conda, and the CUDA 12.8 toolkit (nvcc) for the
# extension build (set CUDA_HOME if it is not /usr/local/cuda-12.8 or /usr/local/cuda).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
EVROOT_ENV=${EVROOT_ENV:-evroot}
find_conda() {   # make "conda" available in non-interactive shells
  command -v conda >/dev/null 2>&1 && { eval "$(conda shell.bash hook)"; return 0; }
  local c
  for c in "${CONDA_EXE:-}" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/miniforge3/bin/conda" \
           "$HOME/mambaforge/bin/conda" /opt/conda/bin/conda; do
    [ -n "$c" ] && [ -x "$c" ] && { eval "$("$c" shell.bash hook)"; return 0; }
  done
  return 1
}
find_conda || { echo "conda is required (https://docs.conda.io/en/latest/miniconda.html)"; exit 1; }
create_env() { conda create -y -q -n "$EVROOT_ENV" "$@" python=3.10 pip; }
if ! conda env list | awk '{print $1}' | grep -qx "$EVROOT_ENV"; then
  echo "[setup] creating env $EVROOT_ENV (python 3.10)"
  if [ -n "${EVROOT_CONDA_CHANNEL:-}" ]; then        # e.g. a conda-forge mirror
    create_env --override-channels -c "$EVROOT_CONDA_CHANNEL"
  else
    create_env || { echo "[setup] retrying with conda-forge only"; create_env --override-channels -c conda-forge; }
  fi
fi
conda activate "$EVROOT_ENV"
export PYTHONNOUSERSITE=1
echo "[setup] installing Python packages (PyTorch 2.7.0+cu128, gsplat 1.3.0, ...)"
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .

if [ -z "${CUDA_HOME:-}" ]; then
  for c in /usr/local/cuda-12.8 /usr/local/cuda; do [ -x "$c/bin/nvcc" ] && export CUDA_HOME=$c && break; done
fi
[ -n "${CUDA_HOME:-}" ] || { echo "!! nvcc not found: install the CUDA 12.8 toolkit and set CUDA_HOME"; exit 1; }
echo "[setup] building the CUDA extension with $CUDA_HOME"
(cd evroot/renderer/cuda && python setup.py build_ext --inplace -q && rm -rf build)

python - <<'PY'
import torch, gsplat
from evroot.renderer.cuda_tangent_rasterizer import _try_load_cuda_ext
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), gsplat {gsplat.__version__}, "
      f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
assert torch.cuda.is_available(), "PyTorch does not see a GPU"
assert _try_load_cuda_ext() is not None, "CUDA extension failed to load"
print("[setup] done. Next: bash scripts/download_assets.sh && bash scripts/quick_start.sh")
PY
