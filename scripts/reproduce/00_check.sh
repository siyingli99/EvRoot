#!/bin/bash
# Pre-flight (one GPU, ~20 min): unit tests, baseline check, asset check and a smoke run of the
# synthetic pipeline on one cell (not a paper result).
#   bash scripts/reproduce/00_check.sh
source "$(dirname "$0")/../_common.sh"
export CUDA_VISIBLE_DEVICES=${GPUS%% *}
banner "unit tests"; $PY -m pytest tests -q -p no:cacheprovider
banner "baselines";  $PY experiments/scripts/check_baselines.py --require esim
banner "assets";     $PY experiments/scripts/paper_r5/check_assets.py --only synthetic || echo "!! some assets are missing (see above)"
banner "smoke run (024_w0, 128x96)"
$PY experiments/scripts/paper_r5/synthetic.py main    --config experiments/configs/smoke.yaml --allow-dirty
$PY experiments/scripts/paper_r5/synthetic.py summary --config experiments/configs/smoke.yaml
echo "expected: direct F1@5us ~ 1.000; rgb_16000 and hermite_62.5 ~ 0.998 (outputs/smoke/synthetic/summary.md)"
