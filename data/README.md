# data/

Nothing in this folder except this file and `assets.sha256` is tracked by git.

| path | content | how to get it |
|---|---|---|
| `checkpoints/pandaset/<scene>/` | OmniRe Gaussian scenes of PandaSet 011, 024, 032, 058, 068, 086, 095, 120 (`model.pth`, `config.yaml`) | `scripts/download_assets.sh pandaset` |
| `trajectories/pandaset/<scene>/` | front-camera poses, intrinsics and time axis (`MotionBundle`) | same archive |
| `subsets/pandaset/<scene>/` | fixed benchmark subsets (1024 background + 256 actor Gaussians, chosen from geometry, opacity and visibility only) | same archive |
| `checkpoints/nuscenes/<scene>/`, `trajectories/nuscenes/<scene>/` | nuScenes 025, 034, 050, 088, 176, 189, 300, 407 (long-sequence experiment) | `scripts/download_assets.sh nuscenes` |
| `raw/m3ed/<sequence>/` | M3ED `*_data.h5`, `*_pose_gt.h5`, `*_global.pcd` for `car_urban_day_{penno_small_loop,rittenhouse,horse}` (~125 GB) | `scripts/download_m3ed.sh` (official M3ED bucket) |
| `processed/m3ed/<sequence>/` | camera motion, held-out windows, COLMAP-format reconstruction input | `experiments/scripts/prepare_m3ed.py` |
| `reconstructions/m3ed/<sequence>/` | gsplat reconstructions of the M3ED sequences | `scripts/train/reconstruct_m3ed.sh` |

The driving scenes were reconstructed with [OmniRe](https://github.com/ziyc/drivestudio) (drivestudio,
default OmniRe configuration with 6 cameras, 30k iterations); the `config.yaml` next to every checkpoint is
the full training configuration. Scene windows and motion types of the synthetic benchmark are listed in
`experiments/configs/benchmark_manifest.yaml`. The released assets are derived from PandaSet and nuScenes
and are subject to the licenses of these datasets.

To place raw M3ED files elsewhere, set `EVENTGS_M3ED_RAW_ROOT=/path/to/m3ed` or edit
`experiments/configs/paper_r5/paths.yaml`.
