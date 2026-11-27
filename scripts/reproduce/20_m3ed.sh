#!/bin/bash
# Generalization to real recordings (Table 3, Fig. 6): M3ED horse + rittenhouse, 1280x720,
# 2 sequences x 12 windows x 3 phase seeds.
#   trajectories  camera motion around every registered window (GT poses + gyro)
#   refine        per-window scene refinement (static and dynamic candidate; training excludes the
#                 window and +-100 ms)
#   select        pre-registered selection rule between the two candidates
#   compare       all simulators on the selected scene, scored against the real events
#   tolerances    EvRoot at relaxed time tolerances (62.5 us - 1 ms) and the TIDES variants
#   fidelity      fidelity to the scene's own continuous-time limit (CPU)
#   summary       tables
# Needs: scripts/download_m3ed.sh, scripts/setup_baselines.sh.
# Output: outputs/m3ed/r6/summary_*.md (main table), outputs/m3ed/r7/summary_full.md
source "$(dirname "$0")/../_common.sh"
STAGES=${STAGES:-"trajectories refine select compare tolerances fidelity summary"}
M=experiments/scripts/paper_r5/m3ed.py;  C6=experiments/configs/paper_r6/m3ed_r6.yaml
M7=experiments/scripts/paper_r7/m3ed_r7.py
for st in $STAGES; do
  case $st in
    trajectories|refine|select|compare)
      banner "M3ED: $st"; run_sharded m3ed_$st 1 $PY $M $st --config $C6 $RF $DIRTY ;;
    tolerances)
      banner "M3ED: tolerance sweep + TIDES variants"; run_sharded m3ed_r7_compare 1 $PY $M7 compare $RF $DIRTY ;;
    fidelity)
      banner "M3ED: scene fidelity (CPU)"; P=${FIDELITY_PROCS:-12}
      for i in $(seq 0 $((P - 1))); do
        CUDA_VISIBLE_DEVICES= $PY $M7 fidelity --shard-index $i --shard-count $P $DIRTY > "$LOGS/m3ed_fidelity_$i.log" 2>&1 &
      done; wait ;;
    summary)
      $PY $M summary --config $C6
      $PY $M7 summary ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
