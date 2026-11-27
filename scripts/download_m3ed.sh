#!/bin/bash
# M3ED real-event data for the real-recording and optical-flow experiments.
#   1. download the three sequences from the official M3ED bucket (9 files, ~125 GB, resumable)
#   2. preprocess: camera motion, held-out windows, COLMAP-format reconstruction input
#   3. reconstruct each sequence with gsplat (scripts/train/reconstruct_m3ed.sh)
#   bash scripts/download_m3ed.sh
#   STEPS="prepare reconstruct" bash scripts/download_m3ed.sh     # skip the download
# Raw files go to data/raw/m3ed/<sequence>/ (override with EVENTGS_M3ED_RAW_ROOT or a symlink).
source "$(dirname "$0")/_common.sh"
STEPS=${STEPS:-"download prepare reconstruct"}
for s in $STEPS; do
  case $s in
    download)    banner "download M3ED"; $PY experiments/scripts/download_m3ed.py ;;
    prepare)     banner "prepare M3ED"; $PY experiments/scripts/prepare_m3ed.py ;;
    reconstruct) banner "reconstruct M3ED scenes"; bash scripts/train/reconstruct_m3ed.sh ;;
    *) echo "unknown step $s"; exit 1 ;;
  esac
done
