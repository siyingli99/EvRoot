#!/bin/bash
# Every paper experiment in order. Each step is resumable; rerun after an interruption.
set -euo pipefail
D=$(dirname "$0")
bash $D/00_check.sh
bash $D/10_synthetic.sh
bash $D/11_frontier.sh
bash $D/12_calibration.sh
bash $D/20_m3ed.sh
bash $D/30_optical_flow.sh
bash $D/40_long_sequences.sh
bash $D/90_tables.sh
