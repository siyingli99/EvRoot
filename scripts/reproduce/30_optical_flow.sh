#!/bin/bash
# Sim-to-real optical flow (Fig. 7): a U-Net is trained on events simulated from the M3ED penno and
# horse scenes and tested on real rittenhouse events with LiDAR-based flow (5 seeds per simulator).
#   prepare   segment plan, LiDAR depth targets, real events
#   generate  simulated events of the base simulators for the train/val segments
#   flowgt    flow targets from depth and GT poses
#   generate2 event streams of the 10x-camera-rate protocol, v2e-HDR, Voltmeter and TIDES
#   voxels    voxel grids (CPU)
#   gate      pre-registered protocol gate (real events must beat "no events" by >20 %)
#   train     5 seeds per simulator, best checkpoint by simulated validation EPE
#   summary   test EPE table
# Needs: scripts/download_m3ed.sh, scripts/setup_baselines.sh.
# Output: outputs/sim2real_flow/r6/summary.md
source "$(dirname "$0")/../_common.sh"
STAGES=${STAGES:-"prepare generate flowgt generate2 voxels gate train summary"}
D=experiments/scripts/sim2real_depth.py; CD=experiments/configs/paper_r5/sim2real_depth.yaml
F=experiments/scripts/sim2real_flow.py;  CF=experiments/configs/paper_r6/sim2real_flow.yaml
SEEDS=${SEEDS:-"0 1 2 3 4"}
for st in $STAGES; do
  case $st in
    prepare)   banner "flow: prepare";   CUDA_VISIBLE_DEVICES=${GPUS%% *} $PY $D prepare --config $CD $DIRTY ;;
    generate)  banner "flow: generate";  run_sharded flow_generate 1 $PY $D generate --config $CD $DIRTY ;;
    flowgt)    banner "flow: flow targets"; $PY $F check --config $CF $DIRTY; run_sharded flow_flowgt 1 $PY $F flowgt --config $CF $DIRTY ;;
    generate2) banner "flow: generate (protocol 2)"; run_sharded flow_generate2 1 $PY $F generate --config $CF $DIRTY ;;
    voxels)
      banner "flow: voxels (CPU)"; P=${VOXEL_PROCS:-8}
      for i in $(seq 0 $((P - 1))); do
        CUDA_VISIBLE_DEVICES= $PY $F voxels --config $CF --shard-index $i --shard-count $P $DIRTY > "$LOGS/flow_voxels_$i.log" 2>&1 &
      done; wait
      $PY $F voxels --config $CF $DIRTY ;;                 # verifies that every cache exists
    gate)      banner "flow: protocol gate"; CUDA_VISIBLE_DEVICES=${GPUS%% *} $PY $F gate --config $CF $DIRTY ;;
    train)     banner "flow: train ($SEEDS)"; run_sharded flow_train 1 $PY $F train --config $CF --seeds $SEEDS $DIRTY ;;
    summary)   $PY $F summary --config $CF --seeds $SEEDS ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
