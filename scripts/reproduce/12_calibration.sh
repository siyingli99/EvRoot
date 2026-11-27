#!/bin/bash
# Tolerance calibration (supplement): 4 frontier windows against a 4x finer reference (0.98 us).
#   bash scripts/reproduce/12_calibration.sh        # one GPU
# Output: outputs/calibration/summary.md
source "$(dirname "$0")/../_common.sh"
export CUDA_VISIBLE_DEVICES=${GPUS%% *}
$PY experiments/scripts/calibration/calibrate_tolerance.py --cells 024_w0 032_w0 086_w0 120_w0
