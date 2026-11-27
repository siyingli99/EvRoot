from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass
class GaussianPrimitives:
    means3d: Tensor  # [N, 3]
    scales: Tensor  # [N, 3]
    rotations: Tensor  # [N, 4] wxyz normalized
    opacity: Tensor  # [N, 1]
    sh_coeffs: Tensor  # [N, K, 3] or precomputed RGB as [N, 1, 3]
    object_ids: Tensor  # [N], -1 for static background


@dataclass
class GaussianTangents:
    means3d_dt: Tensor
    scales_dt: Tensor
    rotations_dt: Tensor
    opacity_dt: Tensor
    sh_coeffs_dt: Tensor


@dataclass
class CameraState:
    timestamp: float
    width: int
    height: int
    intrinsics: Tensor  # [3, 3]
    world_to_camera: Tensor  # [4, 4]
    projection_window: Optional[tuple[int,int,int,int]] = None  # native W,H and crop x,y


@dataclass
class CameraTangent:
    d_world_to_camera_dt: Tensor  # [4, 4]


@dataclass
class TangentRenderOutput:
    log_luminance: Tensor  # [H, W]
    dlog_luminance_dt: Tensor  # [H, W]
    alpha: Tensor  # [H, W]
    dalpha_dt: Tensor  # [H, W]
    contributor_count: Tensor  # [H, W]
    luminance: Optional[Tensor] = None  # [H, W] diagnostics only
    dluminance_dt: Optional[Tensor] = None

    dominant_contributor: Optional[Tensor] = None
    visibility_signature: Optional[Tensor] = None
    potential_contributor_count: Optional[Tensor] = None
