from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from evroot.adapters.camera_trajectory import (
    SE3Trajectory,
    invert_se3,
    rotmat_to_quat,
    se3_from_Rt,
)
from evroot.renderer.render_types import GaussianPrimitives, GaussianTangents


@dataclass
class ActorSE3Knots:
    """Per-instance discrete SE3 knots in world frame (object-to-world)."""

    instance_id: int
    times: Tensor  # [T]
    translations: Tensor  # [T, 3]
    quaternions: Tensor  # [T, 4] wxyz

    def trajectory(self) -> SE3Trajectory:
        return SE3Trajectory(self.times, self.translations, self.quaternions)


def _quat_mul_wxyz(q1: Tensor, q2: Tensor) -> Tensor:
    """Hamilton product for wxyz quaternions (broadcastable)."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def _omega_world_from_dR(dR: Tensor, R: Tensor) -> Tensor:
    """Extract world-frame angular velocity from dR/dt = [ω]_× R."""
    S = dR @ R.transpose(-1, -2)
    wx = 0.5 * (S[..., 2, 1] - S[..., 1, 2])
    wy = 0.5 * (S[..., 0, 2] - S[..., 2, 0])
    wz = 0.5 * (S[..., 1, 0] - S[..., 0, 1])
    return torch.stack([wx, wy, wz], dim=-1)


def apply_rigid_world_tangent(
    means_local: Tensor,
    quats_local: Tensor,
    scales: Tensor,
    opacity: Tensor,
    sh_coeffs: Tensor,
    T_wo: Tensor,
    dT_wo: Tensor,
    object_id: int,
) -> Tuple[GaussianPrimitives, GaussianTangents]:
    """Transform local Gaussians by object-to-world SE3 and its time derivative."""
    R = T_wo[:3, :3]
    t = T_wo[:3, 3]
    dR = dT_wo[:3, :3]
    dt = dT_wo[:3, 3]
    means_pose_precision = means_local.to(R)
    means_w = (R @ means_pose_precision.unsqueeze(-1)).squeeze(-1) + t
    means_w_dt = (dR @ means_pose_precision.unsqueeze(-1)).squeeze(-1) + dt
    # Compose the one object rotation with every fixed local quaternion.  The
    # previous matrix route converted all N world rotations back with an
    # eigendecomposition on every time query, even though the object rotation
    # is shared. Quaternion multiplication is the same rotation and scales
    # linearly with a much smaller constant.
    q_object = rotmat_to_quat(R)
    q_object = q_object.unsqueeze(0).expand(quats_local.shape[0], -1)
    quats_w = _quat_mul_wxyz(q_object, quats_local)
    quats_w = quats_w / quats_w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # Prefer kinematics over a JVP through matrix-to-quaternion conversion:
    # dq/dt = 1/2 * omega_q * q for the shared world-frame angular velocity.
    omega = _omega_world_from_dR(dR, R)
    omega = omega.unsqueeze(0).expand(quats_w.shape[0], -1)
    zeros = torch.zeros(omega.shape[0], 1, dtype=omega.dtype, device=omega.device)
    omega_q = torch.cat([zeros, omega], dim=-1)
    quats_w_dt = 0.5 * _quat_mul_wxyz(omega_q, quats_w)
    n = means_w.shape[0]
    zeros_s = torch.zeros_like(scales)
    zeros_o = torch.zeros_like(opacity)
    zeros_sh = torch.zeros_like(sh_coeffs)
    prim = GaussianPrimitives(
        means3d=means_w,
        scales=scales,
        rotations=quats_w,
        opacity=opacity,
        sh_coeffs=sh_coeffs,
        object_ids=torch.full((n,), object_id, dtype=torch.int64, device=means_w.device),
    )
    tang = GaussianTangents(
        means3d_dt=means_w_dt,
        scales_dt=zeros_s,
        rotations_dt=quats_w_dt,
        opacity_dt=zeros_o,
        sh_coeffs_dt=zeros_sh,
    )
    return prim, tang


def merge_primitives(
    parts: List[Tuple[GaussianPrimitives, GaussianTangents]],
) -> Tuple[GaussianPrimitives, GaussianTangents]:
    if not parts:
        raise ValueError("no gaussians")
    if len(parts) == 1:
        return parts[0]
    prims, tangs = zip(*parts)
    return (
        GaussianPrimitives(
            means3d=torch.cat([p.means3d for p in prims], dim=0),
            scales=torch.cat([p.scales for p in prims], dim=0),
            rotations=torch.cat([p.rotations for p in prims], dim=0),
            opacity=torch.cat([p.opacity for p in prims], dim=0),
            sh_coeffs=torch.cat([p.sh_coeffs for p in prims], dim=0),
            object_ids=torch.cat([p.object_ids for p in prims], dim=0),
        ),
        GaussianTangents(
            means3d_dt=torch.cat([t.means3d_dt for t in tangs], dim=0),
            scales_dt=torch.cat([t.scales_dt for t in tangs], dim=0),
            rotations_dt=torch.cat([t.rotations_dt for t in tangs], dim=0),
            opacity_dt=torch.cat([t.opacity_dt for t in tangs], dim=0),
            sh_coeffs_dt=torch.cat([t.sh_coeffs_dt for t in tangs], dim=0),
        ),
    )


def static_background_tangents(prim: GaussianPrimitives) -> GaussianTangents:
    return GaussianTangents(
        means3d_dt=torch.zeros_like(prim.means3d),
        scales_dt=torch.zeros_like(prim.scales),
        rotations_dt=torch.zeros_like(prim.rotations),
        opacity_dt=torch.zeros_like(prim.opacity),
        sh_coeffs_dt=torch.zeros_like(prim.sh_coeffs),
    )


@dataclass
class ActorTrajectoryBank:
    actors: Dict[int, ActorSE3Knots]

    def sample_pose_tangent(self, instance_id: int, t: float) -> Tuple[Tensor, Tensor]:
        return self.actors[instance_id].trajectory().sample_with_tangent(t)
