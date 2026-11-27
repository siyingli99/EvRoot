#!/bin/bash
# Download the reconstructed driving scenes used in the paper into data/:
#   data/checkpoints/{pandaset,nuscenes}/<scene>/   OmniRe Gaussian scenes (model.pth, config.yaml)
#   data/trajectories/{pandaset,nuscenes}/<scene>/  front-camera poses, intrinsics and time axis
#   data/subsets/pandaset/<scene>/                  fixed benchmark Gaussian subsets
#   bash scripts/download_assets.sh               # PandaSet + nuScenes (~7.3 GB)
#   bash scripts/download_assets.sh pandaset      # PandaSet only (~4.1 GB; enough for quick start,
#                                                 # synthetic experiments and calibration)
# The archives are verified against data/assets.sha256 after download.
source "$(dirname "$0")/_common.sh"
EVROOT_ASSETS_REPO=${EVROOT_ASSETS_REPO:-mikkochi/EvRoot}     # Hugging Face dataset repository
PARTS=${*:-pandaset nuscenes}
mkdir -p data/.download
for part in $PARTS; do
  f=evroot_assets_${part}.tar
  if [ ! -f "data/.download/$f" ]; then
    banner "download $f"
    $PY - "$EVROOT_ASSETS_REPO" "$f" <<'PY'
import sys, shutil
from huggingface_hub import hf_hub_download
path = hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], repo_type="dataset", local_dir="data/.download")
print(path)
PY
  fi
  (cd data/.download && grep " $f\$" ../assets.sha256 | sha256sum -c -)
  tar -xf "data/.download/$f" -C data
  echo "[assets] $part ready"
done
$PY experiments/scripts/paper_r5/check_assets.py --only synthetic || true
