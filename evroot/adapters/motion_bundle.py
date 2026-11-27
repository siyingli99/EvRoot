"""Serializable ego / camera motion bundle for EvRoot gates.

Packaged poses live under ``data/trajectories/``. Do not commit raw PandaSet
poses unless the dataset LICENSE has been reviewed for redistribution.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import Tensor


BUNDLE_SCHEMA_VERSION = 1


@dataclass
class MotionBundle:
    """Continuous-time camera motion knots (OpenCV w2c / c2w)."""

    times: Tensor  # [T] seconds, float64
    c2w: Tensor  # [T, 4, 4], preserve native float64 when available
    w2c: Tensor  # [T, 4, 4], same precision as c2w
    intrinsics: Tensor  # [3, 3] at source_width × source_height
    source_width: int
    source_height: int
    frame_dt: float
    camera_id: int = 0
    camera_name: str = "front"
    source: str = "unknown"
    source_path: str = ""
    recentered: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.times = self.times.to(dtype=torch.float64).reshape(-1)
        pose_dtype=torch.float64 if torch.float64 in (self.c2w.dtype,self.w2c.dtype) else torch.float32
        self.c2w = self.c2w.to(dtype=pose_dtype)
        self.w2c = self.w2c.to(dtype=pose_dtype)
        if not self.intrinsics.is_floating_point():self.intrinsics=self.intrinsics.float()
        t = int(self.times.numel())
        if self.c2w.shape != (t, 4, 4) or self.w2c.shape != (t, 4, 4):
            raise ValueError(
                f"pose shape mismatch: times={t}, c2w={tuple(self.c2w.shape)}, w2c={tuple(self.w2c.shape)}"
            )
        if self.intrinsics.shape != (3, 3):
            raise ValueError(f"intrinsics must be 3x3, got {tuple(self.intrinsics.shape)}")
        if t < 2:
            raise ValueError("MotionBundle requires >= 2 knots")
        if not bool(torch.all(self.times[1:] > self.times[:-1])):
            raise ValueError("MotionBundle times must be strictly increasing")

    @property
    def num_frames(self) -> int:
        return int(self.times.numel())

    def scaled_intrinsics(self, width: int, height: int) -> Tensor:
        """Return raster intrinsics, converting pixel centers before resizing.

        OpenCV/Kalibr labels a pixel center with an integer; COLMAP/gsplat
        samples it at x+.5. Keep stored K unchanged for raw undistortion.
        Untagged legacy bundles retain their original rendering convention.
        """
        sx = float(width) / float(self.source_width)
        sy = float(height) / float(self.source_height)
        K = self.intrinsics.clone()
        convention = self.metadata.get("intrinsics_convention", "legacy_as_stored")
        if convention == "opencv":
            K[0, 2] += .5
            K[1, 2] += .5
        elif convention not in ("colmap", "legacy_as_stored"):
            raise ValueError(f"Unknown intrinsics convention: {convention!r}")
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        return K

    def to_dict_summary(self) -> Dict[str, Any]:
        trans = self.c2w[:, :3, 3]
        deltas = (trans[1:] - trans[:-1]).norm(dim=-1)
        return {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "source": self.source,
            "source_path": self.source_path,
            "camera_id": self.camera_id,
            "camera_name": self.camera_name,
            "num_frames": self.num_frames,
            "frame_dt": self.frame_dt,
            "t0": float(self.times[0]),
            "t1": float(self.times[-1]),
            "source_width": self.source_width,
            "source_height": self.source_height,
            "recentered": self.recentered,
            "c2w_translation_delta_mean": float(deltas.mean()),
            "c2w_translation_delta_max": float(deltas.max()),
            "metadata": self.metadata,
        }

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "times.npy", self.times.detach().cpu().numpy())
        np.save(out / "c2w.npy", self.c2w.detach().cpu().numpy())
        np.save(out / "w2c.npy", self.w2c.detach().cpu().numpy())
        np.save(out / "intrinsics.npy", self.intrinsics.detach().cpu().numpy())
        manifest = self.to_dict_summary()
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        # Human-readable note (no large arrays)
        note = (
            "# Motion bundle provenance\n\n"
            f"- source: `{self.source}`\n"
            f"- path: `{self.source_path}`\n"
            f"- frames: {self.num_frames}, frame_dt={self.frame_dt}\n"
            f"- camera: id={self.camera_id} ({self.camera_name})\n"
            f"- recentered: {self.recentered}\n\n"
            "This bundle contains camera calibration and poses only; no source images are included.\n"
        )
        (out / "SOURCE.md").write_text(note)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "MotionBundle":
        d = Path(path)
        if not d.is_dir():
            raise FileNotFoundError(d)
        manifest = json.loads((d / "manifest.json").read_text())
        times = torch.from_numpy(np.load(d / "times.npy")).to(dtype=torch.float64)
        c2w = torch.from_numpy(np.load(d / "c2w.npy"))
        w2c = torch.from_numpy(np.load(d / "w2c.npy"))
        K = torch.from_numpy(np.load(d / "intrinsics.npy"))
        return cls(
            times=times,
            c2w=c2w,
            w2c=w2c,
            intrinsics=K,
            source_width=int(manifest["source_width"]),
            source_height=int(manifest["source_height"]),
            frame_dt=float(manifest["frame_dt"]),
            camera_id=int(manifest.get("camera_id", 0)),
            camera_name=str(manifest.get("camera_name", "front")),
            source=str(manifest.get("source", "unknown")),
            source_path=str(manifest.get("source_path", "")),
            recentered=bool(manifest.get("recentered", True)),
            metadata=dict(manifest.get("metadata") or {}),
        )


def invert_se3_batch(T: Tensor) -> Tensor:
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    out = torch.eye(4, dtype=T.dtype, device=T.device).expand_as(T).clone()
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ t.unsqueeze(-1)).squeeze(-1)
    return out


def validate_motion_bundle(bundle: MotionBundle, *, min_mean_delta: float = 1e-3) -> Dict[str, Any]:
    """Sanity checks for non-degenerate ego motion."""
    trans = bundle.c2w[:, :3, 3]
    deltas = (trans[1:] - trans[:-1]).norm(dim=-1)
    mean_d = float(deltas.mean())
    # Round-trip c2w/w2c
    eye = bundle.w2c @ bundle.c2w
    rt_err = float((eye - torch.eye(4).expand_as(eye)).abs().max())
    dets = torch.linalg.det(bundle.c2w[:, :3, :3])
    ok = (
        mean_d >= min_mean_delta
        and rt_err < 1e-4
        and bool(torch.all(dets > 0.5))
        and bundle.num_frames >= 2
    )
    return {
        "passed": ok,
        "mean_translation_delta": mean_d,
        "max_translation_delta": float(deltas.max()),
        "min_translation_delta": float(deltas.min()),
        "c2w_w2c_roundtrip_max_err": rt_err,
        "rotation_det_min": float(dets.min()),
        "num_frames": bundle.num_frames,
        "source": bundle.source,
    }
