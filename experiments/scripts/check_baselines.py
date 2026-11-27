#!/usr/bin/env python3
"""Check pinned baseline repositories, interpreters and weights."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {
    "v2ce": {
        "repo": ROOT / "third_party/V2CE-Toolbox",
        "commit": "67f1624f6539eec7ee7df2a73f95198b3d546969",
        "python": ROOT / "third_party/envs/v2ce/bin/python",
        "required": [ROOT / "third_party/V2CE-Toolbox/v2ce.py", ROOT / "third_party/V2CE-Toolbox/weights/v2ce_3d.pt"],
        "import": "import torch,cv2,einops",
        "torch": "2.7.0",
        "cuda": "12.8",
    },
    "esim": {
        "repo": ROOT / "third_party/rpg_vid2e",
        "commit": "ecbb11a9345bb9d31b4b691e7d82965da4401345",
        "python": ROOT / "third_party/envs/esim/bin/python",
        "required": [ROOT / "third_party/rpg_vid2e/esim_torch/scripts/generate_events.py"],
        "import": "import torch,cv2,esim_torch",
        "torch": "2.7.0",
        "cuda": "12.8",
    },
}

RUNTIME_PROBE = """
import json
import sys

import torch

available = torch.cuda.is_available()
probe = False
error = None
if available:
    try:
        probe = bool((torch.ones(1, device="cuda") + 1).cpu().item() == 2)
    except Exception as exception:
        error = repr(exception)
print(
    json.dumps(
        {
            "executable": sys.executable,
            "prefix": sys.prefix,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": available,
            "cuda_probe": probe,
            "cuda_error": error,
        }
    )
)
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require", nargs="*", choices=sorted(EXPECTED), default=[])
    args = parser.parse_args()
    report = {"v2e": {"available": (ROOT / "third_party/v2e/v2e.py").is_file()}}
    failed = not report["v2e"]["available"]
    for name, spec in EXPECTED.items():
        row = {"available": False, "required": name in args.require}
        missing = [str(path) for path in [spec["python"], *spec["required"]] if not path.exists()]
        row["missing"] = missing
        if not missing:
            try:
                commit = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=spec["repo"], text=True
                ).strip()
                row["commit"] = commit
                row["commit_matches"] = commit == spec["commit"]
                subprocess.check_call([str(spec["python"]), "-c", spec["import"]])
                runtime = json.loads(
                    subprocess.check_output(
                        [
                            str(spec["python"]),
                            "-I",
                            "-c",
                            RUNTIME_PROBE,
                        ],
                        text=True,
                    )
                )
                row["runtime"] = runtime
                row["runtime_matches"] = (
                    runtime["torch"].startswith(spec["torch"])
                    and runtime["cuda"] == spec["cuda"]
                    and runtime["cuda_available"]
                    and runtime["cuda_probe"]
                    and Path(runtime["prefix"]).resolve() == spec["python"].parents[1].resolve()
                )
                row["available"] = row["commit_matches"] and row["runtime_matches"]
            except Exception as exception:  # noqa: BLE001
                row["error"] = repr(exception)
        report[name] = row
        if row["required"] and not row["available"]:
            failed = True
    print(json.dumps(report, indent=2))
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
