"""PandaSet / DriveStudio time mapping: model time ↔ seconds."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor


@dataclass
class TimeMapping:
    """Map continuous seconds to DriveStudio frame / normalized model time.

    PandaSet DriveStudio scenes are typically ~10 Hz:
      frame_idx ≈ round(t_sec / frame_dt)
      normed_time = frame_idx / (num_frames - 1)   # if used by trainer

    All public derivatives in EvRoot are w.r.t. **seconds**.
    """

    num_frames: int
    frame_dt: float = 0.1  # seconds per dataset frame (PandaSet default 10 Hz)
    t0_sec: float = 0.0

    def __post_init__(self) -> None:
        if self.num_frames < 2:
            raise ValueError("num_frames must be >= 2 for normed time")
        if self.frame_dt <= 0:
            raise ValueError("frame_dt must be > 0")

    @property
    def duration_sec(self) -> float:
        return (self.num_frames - 1) * self.frame_dt

    @property
    def d_model_time_d_second(self) -> float:
        """d(normed_time)/d(t_sec) where normed_time in [0,1]."""
        return 1.0 / self.duration_sec

    def seconds_to_frame_float(self, t_sec: float) -> float:
        return (float(t_sec) - self.t0_sec) / self.frame_dt

    def seconds_to_frame_index(self, t_sec: float) -> int:
        f = int(round(self.seconds_to_frame_float(t_sec)))
        return max(0, min(f, self.num_frames - 1))

    def seconds_to_normed_time(self, t_sec: float) -> float:
        f = self.seconds_to_frame_float(t_sec)
        return float(f / (self.num_frames - 1))

    def frame_index_to_seconds(self, frame_idx: int) -> float:
        return self.t0_sec + float(frame_idx) * self.frame_dt

    def validate_roundtrip(self, t_sec: float, atol: float = 1e-9) -> float:
        """Return |t - frame_to_sec(sec_to_frame(t))| using float frame."""
        f = self.seconds_to_frame_float(t_sec)
        back = self.t0_sec + f * self.frame_dt
        return abs(back - float(t_sec))


def scale_tangent_model_to_seconds(d_dmodel: Tensor, mapping: TimeMapping) -> Tensor:
    """Convert ∂/∂model_time → ∂/∂t_sec."""
    return d_dmodel * mapping.d_model_time_d_second


@dataclass
class PandasetInterval:
    start_sec: float
    end_sec: float
    camera_name: str = "front"
    actor_id: Optional[str] = None
    notes: str = ""

    @property
    def duration(self) -> float:
        return float(self.end_sec - self.start_sec)

    def contains(self, t: float) -> bool:
        return self.start_sec <= t <= self.end_sec

    def to_dict(self) -> dict:
        return {
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "duration": self.duration,
            "camera_name": self.camera_name,
            "actor_id": self.actor_id,
            "notes": self.notes,
        }
