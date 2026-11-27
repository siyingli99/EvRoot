#!/bin/bash
# Scalability (Fig. 8): 16 complete scenes (8 PandaSet + 8 nuScenes), 0.5 s and 5 s each.
#   bash scripts/reproduce/40_long_sequences.sh
#   DURATIONS="0.5" bash scripts/reproduce/40_long_sequences.sh
# Needs: scripts/download_assets.sh (both parts).  Output: outputs/long_sequences/r5/
source "$(dirname "$0")/../_common.sh"
DURATIONS=${DURATIONS:-"0.5 5.0"}
for dur in $DURATIONS; do
  for ds in pandaset nuscenes; do
    banner "long sequences: $ds, $dur s"
    run_sharded long_${ds}_${dur} 1 $PY experiments/scripts/run_long_benchmark.py \
      --config experiments/configs/paper_r5/experiments_r5.yaml --dataset $ds --durations $dur \
      --out outputs/long_sequences/r5 $DIRTY \
      || echo "!! $ds $dur s: some scenes failed (they are retried on the next call)"
  done
done
