#!/bin/bash
# Event timing accuracy on synthetic driving windows (Table 1) and the ablation study (Table 2).
#   8 PandaSet scenes x 4 windows x 3 motion types x 2 resolutions = 192 cells; dense reference at 3.9 us.
#   (1) EvRoot, frame-driven (1-64 kHz), fixed-step Hermite, ESIM, v2e  + dense references
#   (2) v2e with HDR/log input and TIDES (linear, quadratic, adaptive)   [reuse the references of (1)]
#   (3) TIDES emission-gate variants                                     [reuse the references of (1)]
#   (4) ablations on the development/validation scenes 095/011/058
# Every stage is resumable and sharded over $GPUS.  STAGES="ablation" runs a subset.
# Needs: scripts/download_assets.sh pandaset, scripts/setup_baselines.sh.
# Output: outputs/synthetic/{r5,r6,r7}/ ; merged table: outputs/synthetic/r7/summary.md
source "$(dirname "$0")/../_common.sh"
STAGES=${STAGES:-"base tides tides_variants ablation summary"}
S=experiments/scripts/paper_r5/synthetic.py
for st in $STAGES; do
  case $st in
    base)           banner "synthetic: base methods";     run_sharded syn_base 2 $PY $S main $RF $DIRTY ;;
    tides)          banner "synthetic: v2e-HDR + TIDES";  run_sharded syn_tides 2 $PY $S main --config experiments/configs/paper_r6/synthetic_r6.yaml $RF $DIRTY ;;
    tides_variants) banner "synthetic: TIDES variants";   run_sharded syn_tides_var 2 $PY $S main --config experiments/configs/paper_r7/synthetic_r7.yaml $RF $DIRTY ;;
    ablation)       banner "synthetic: ablation";         run_sharded syn_ablation 1 $PY $S ablation $RF $DIRTY ;;
    summary)
      $PY $S summary
      $PY $S summary --config experiments/configs/paper_r6/synthetic_r6.yaml || true
      $PY $S summary --config experiments/configs/paper_r7/synthetic_r7.yaml || true
      echo "Table 1 / Table 2: outputs/synthetic/r7/summary.md (all rows merged), outputs/synthetic/r5/summary*.md" ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
