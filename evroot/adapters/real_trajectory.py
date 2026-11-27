"""Build CameraTrajectory / SE3 knots from a MotionBundle (real ego)."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from evroot.adapters.camera_trajectory import CameraTrajectory, SE3Trajectory, rotmat_to_quat
from evroot.adapters.motion_bundle import MotionBundle


def motion_bundle_to_se3(bundle: MotionBundle) -> SE3Trajectory:
    """Piecewise SE3 on camera-center + c2w rotation (not w2c translation)."""
    centers = bundle.c2w[:, :3, 3].contiguous()
    quats = rotmat_to_quat(bundle.c2w[:, :3, :3].contiguous())
    return SE3Trajectory(bundle.times.clone(), centers, quats)


def motion_bundle_to_camera_trajectory(
    bundle: MotionBundle,
    width: int,
    height: int,
    *,
    intrinsics: Optional[Tensor] = None,
) -> CameraTrajectory:
    se3 = motion_bundle_to_se3(bundle)
    K = intrinsics if intrinsics is not None else bundle.scaled_intrinsics(width, height)
    return CameraTrajectory(
        se3, K.clone(), int(width), int(height), pose_space="c2w"
    )


def w2c_knots_tuple(bundle: MotionBundle) -> Tuple[Tensor, Tensor, Tensor]:
    """Deprecated name. Returns c2w camera-center knots, not w2c translation.

    Consumers must set ``CameraTrajectory.pose_space='c2w'``.
    """
    times = bundle.times.clone()
    trans = bundle.c2w[:, :3, 3].contiguous()
    quats = rotmat_to_quat(bundle.c2w[:, :3, :3].contiguous())
    return times, trans, quats
