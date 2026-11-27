from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


def v2e_root(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parents[2]
    return root / "third_party" / "v2e"


def v2e_available(repo_root: Path | None = None) -> bool:
    return (v2e_root(repo_root) / "v2e.py").is_file()


def build_v2e_command(
    frames_dir: Path,
    output_folder: Path,
    *,
    input_fps: float,
    width: int,
    height: int,
    pos_threshold: float,
    neg_threshold: float,
    sigma_threshold: float = 0.0,
    cutoff_hz: float = 0.0,
    leak_rate_hz: float = 0.0,
    shot_noise_rate_hz: float = 0.0,
    refractory_period: float = 0.0,
    seed: int = 42,
    python_exe: str | None = None,
    repo_root: Path | None = None,
) -> List[str]:
    py = python_exe or sys.executable
    v2e_py = v2e_root(repo_root) / "v2e.py"
    cmd = [
        py,
        str(v2e_py),
        "-i",
        str(frames_dir),
        "--input_frame_rate",
        str(input_fps),
        "--disable_slomo",
        "--pos_thres",
        str(pos_threshold),
        "--neg_thres",
        str(neg_threshold),
        "--sigma_thres",
        str(sigma_threshold),
        "--cutoff_hz",
        str(cutoff_hz),
        "--leak_rate_hz",
        str(leak_rate_hz),
        "--shot_noise_rate_hz",
        str(shot_noise_rate_hz),
        "--refractory_period",
        str(refractory_period),
        "--dvs_emulator_seed",
        str(seed),
        "--output_width",
        str(width),
        "--output_height",
        str(height),
        "--dvs_h5",
        "events_v2e_raw.h5",
        "--dvs_aedat2",
        "None",  # custom WxH not supported by AEDAT-2 writer
        "--skip_video_output",
        "--no_preview",
        "--overwrite",
        "--output_folder",
        str(output_folder),
    ]
    return cmd


def run_v2e(cmd: List[str], command_txt: Path) -> None:
    command_txt.parent.mkdir(parents=True, exist_ok=True)
    command_txt.write_text(" ".join(shlex.quote(c) for c in cmd) + "\n")
    if not Path(cmd[1]).is_file():
        raise FileNotFoundError(
            f"v2e not found at {cmd[1]}; run experiments/scripts/setup_v2e.sh or pass --skip-v2e"
        )
    stdout_log = command_txt.parent / "stdout.log"
    with stdout_log.open("w", encoding="utf-8", errors="replace") as logf:
        subprocess.check_call(cmd, stdout=logf, stderr=subprocess.STDOUT)
