#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    import gsplat
    import torch
    import yaml

    from evroot.adapters.motion_bundle import MotionBundle
    from evroot.renderer.cuda_tangent_rasterizer import _try_load_cuda_ext

    cfg = yaml.safe_load((ROOT / "configs/method.yaml").read_text())
    required = [
        ROOT / cfg["scene"]["checkpoint"],
        ROOT / cfg["scene"]["motion_bundle"] / "manifest.json",
        ROOT / cfg["subset"]["real_ego_subset_dir"] / "actor" / "uids.json",
        ROOT / "third_party/v2e/v2e.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    bundle = MotionBundle.load(ROOT / cfg["scene"]["motion_bundle"])
    report = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gsplat": gsplat.__version__,
        "cuda_extension_loaded": _try_load_cuda_ext() is not None,
        "camera": {"id": bundle.camera_id, "name": bundle.camera_name},
        "trajectory_frames": int(bundle.times.numel()),
        "missing": missing,
    }
    print(json.dumps(report, indent=2))
    return 0 if not missing and report["cuda_extension_loaded"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
