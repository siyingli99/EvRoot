from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def rgb_to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    """rgb float [H,W,3] in [0,1] -> uint8 gray."""
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(np.rint(np.clip(y, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def render_v2e_frames(
    scene_or_renderer,
    output_dir: str | Path,
    *,
    start_time: float,
    duration: float,
    fps: float,
    width: int,
    height: int,
) -> Dict[str, Any]:
    """Render grayscale PNG sequence for v2e.

    For synthetic adapters without RGB path, render luminance from reference
    rasterizer and write as gray (baseline-only helper; not used as direct method).
    """
    import imageio.v2 as imageio
    import torch

    from evroot.renderer.tangent_renderer import TangentRenderer

    output_dir = Path(output_dir)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    num_frames = int(np.floor(duration * fps)) + 1
    timestamps = []
    renderer = TangentRenderer(backend="reference")

    for i in range(num_frames):
        t = start_time + i / fps
        timestamps.append(t)
        name = f"{i:09d}.png"
        path = frames_dir / name
        gaussians, tangents, camera, cam_tang = scene_or_renderer.sample_with_tangent(t)
        out = renderer(gaussians, tangents, camera, cam_tang)
        y = out.luminance
        if y is None:
            y = torch.exp(out.log_luminance) - 1e-6
        gray = np.clip(np.rint(np.clip(y.detach().cpu().numpy(), 0, 1) * 255), 0, 255).astype(
            np.uint8
        )
        imageio.imwrite(path, gray)

    (output_dir / "timestamps.txt").write_text("\n".join(f"{t:.9f}" for t in timestamps) + "\n")
    frames_meta = {
        "num_frames": num_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "start_time": start_time,
        "duration": duration,
    }
    (output_dir / "frames.json").write_text(json.dumps(frames_meta, indent=2))
    (output_dir / "render_metadata.json").write_text(json.dumps(frames_meta, indent=2))
    return frames_meta
