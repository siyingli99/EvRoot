#!/bin/bash
# Accuracy-cost frontier (Fig. 4): 8 ego+actor windows at 346x260, all methods, 3 timed repeats.
# TIMING EXPERIMENT: use GPUs that run nothing else (default: the first GPU only).
#   bash scripts/reproduce/11_frontier.sh
#   GPUS="0 1" bash scripts/reproduce/11_frontier.sh      # two exclusive GPUs
# Output: outputs/synthetic/r6/frontier/, outputs/synthetic/r6/summary.md
USER_GPUS=${GPUS:-}
source "$(dirname "$0")/../_common.sh"
GPUS=${USER_GPUS:-${GPUS%% *}}          # default: first GPU only
S=experiments/scripts/paper_r5/synthetic.py
C=experiments/configs/paper_r6/synthetic_r6.yaml
banner "frontier on GPU(s) $GPUS"
run_sharded syn_frontier 1 $PY $S frontier --config $C $RF $DIRTY
$PY $S summary --config $C
