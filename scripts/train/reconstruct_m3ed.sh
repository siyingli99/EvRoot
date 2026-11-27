#!/bin/bash
# Gaussian reconstruction of the M3ED sequences (input to the real-recording experiments).
# Uses the gsplat v1.3.0 reference trainer (examples/simple_trainer.py, "default" strategy) on the
# COLMAP-format input written by experiments/scripts/prepare_m3ed.py. Frames inside the registered
# evaluation windows (+-100 ms) are excluded from this input, and events are never used here.
# The per-window, event-aware refinement on top of these scenes is part of
# scripts/reproduce/20_m3ed.sh (stages "refine" and "select").
#   bash scripts/train/reconstruct_m3ed.sh                       # all three sequences, 30k steps
#   SEQUENCES="car_urban_day_horse" MAX_STEPS=30000 bash scripts/train/reconstruct_m3ed.sh
#   OUT_ROOT=outputs/recon_test MAX_STEPS=200 ...                # quick test, keeps data/ untouched
source "$(dirname "$0")/../_common.sh"
SEQUENCES=${SEQUENCES:-"car_urban_day_penno_small_loop car_urban_day_rittenhouse car_urban_day_horse"}
MAX_STEPS=${MAX_STEPS:-30000}
OUT_ROOT=${OUT_ROOT:-data/reconstructions/m3ed}
GSPLAT=third_party/gsplat
if [ ! -d $GSPLAT/.git ]; then
  git clone --depth 1 --branch v1.3.0 https://github.com/nerfstudio-project/gsplat.git $GSPLAT
fi
if ! $PY -c "import pycolmap, tyro, nerfview, viser, torchmetrics, fused_ssim" 2>/dev/null; then
  # trainer dependencies (gsplat itself and PyTorch are already in the env)
  grep -v -E "^(torch|gsplat|numpy)" $GSPLAT/examples/requirements.txt > outputs/.gsplat_requirements.txt
  $PY -m pip install --no-build-isolation -r outputs/.gsplat_requirements.txt
fi
for seq in $SEQUENCES; do
  out=$OUT_ROOT/$seq
  last=$((MAX_STEPS - 1))
  if [ -f "$out/ckpts/ckpt_${last}_rank0.pt" ]; then echo "[skip] $seq"; continue; fi
  banner "reconstruct $seq ($MAX_STEPS steps)"
  # trainer input: binary copy of the COLMAP model (its parser cannot read the text format) and
  # 3-channel copies of the grayscale frames
  stage=outputs/m3ed_colmap/$seq; src=data/processed/m3ed/$seq/colmap
  $PY tools/colmap_text_to_binary.py $src/sparse/0 $stage/sparse/0 --rgb-images $src/images $stage/images
  CUDA_VISIBLE_DEVICES=${GPUS%% *} $PY $GSPLAT/examples/simple_trainer.py default \
    --data_dir $stage --data_factor 1 --result_dir "$out" \
    --max_steps $MAX_STEPS --save_steps $MAX_STEPS --eval_steps $MAX_STEPS \
    --init_extent 3.0 --near_plane 0.01 --disable_viewer
done
