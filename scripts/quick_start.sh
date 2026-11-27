#!/bin/bash
# Simulate events on a reconstructed PandaSet scene and visualize them.
#   bash scripts/quick_start.sh                              # scene 032, 0.2 s, 346x260
#   SCENE=120 START=1.0 DURATION=0.5 WIDTH=640 HEIGHT=480 bash scripts/quick_start.sh
# Output: outputs/quick_start/<scene>/events.h5 (x, y, t, p), count_map.png, events.mp4
source "$(dirname "$0")/_common.sh"
SCENE=${SCENE:-032}; START=${START:-5.3}; DURATION=${DURATION:-0.2}
WIDTH=${WIDTH:-346}; HEIGHT=${HEIGHT:-260}
OUT=outputs/quick_start/$SCENE
[ -f data/checkpoints/pandaset/$SCENE/model.pth ] || { echo "!! scene $SCENE missing: run scripts/download_assets.sh pandaset"; exit 1; }
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${GPUS%% *}}
banner "EvRoot on PandaSet $SCENE, t=[$START, $START+$DURATION] s, ${WIDTH}x${HEIGHT}"
$PY experiments/scripts/run_inference.py --dataset pandaset --scene "$SCENE" --scope checkpoint_full --mode ego_actor \
  --start "$START" --duration "$DURATION" --width "$WIDTH" --height "$HEIGHT" \
  --config configs/inference_r5.yaml --output "$OUT"
$PY tools/visualize_events.py "$OUT/events.h5" --out-dir "$OUT"
