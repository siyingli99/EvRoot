from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor

from evroot.adapters.camera_trajectory import (
    CameraTrajectory,
    SE3Trajectory,
    constant_velocity_from_pose,
)
from evroot.renderer.render_types import (
    CameraState,
    CameraTangent,
    GaussianPrimitives,
    GaussianTangents,
)


@dataclass
class SyntheticSceneAdapter:
    """Few-Gaussian synthetic scene for CPU tests and smoke checks."""

    primitives: GaussianPrimitives
    tangents: GaussianTangents
    camera_traj: CameraTrajectory
    t0: float = 0.0
    subset_indices: Optional[Tensor] = None

    def with_subset(self, subset) -> "SyntheticSceneAdapter":
        idx = torch.tensor([int(u.local_index) for u in subset.uids], dtype=torch.long)
        return SyntheticSceneAdapter(
            primitives=self.primitives,
            tangents=self.tangents,
            camera_traj=self.camera_traj,
            t0=self.t0,
            subset_indices=idx,
        )

    def sample_with_tangent(
        self, timestamp: float
    ) -> Tuple[GaussianPrimitives, GaussianTangents, CameraState, CameraTangent]:
        cam, ct = self.camera_traj.sample_with_tangent(timestamp)
        dt = float(timestamp - self.t0)
        prim = GaussianPrimitives(
            means3d=self.primitives.means3d + self.tangents.means3d_dt * dt,
            scales=self.primitives.scales,
            rotations=self.primitives.rotations,
            opacity=self.primitives.opacity,
            sh_coeffs=self.primitives.sh_coeffs,
            object_ids=self.primitives.object_ids,
        )
        tang = self.tangents
        if self.subset_indices is not None:
            i = self.subset_indices.to(device=prim.means3d.device)
            prim = GaussianPrimitives(
                means3d=prim.means3d[i],
                scales=prim.scales[i],
                rotations=prim.rotations[i],
                opacity=prim.opacity[i],
                sh_coeffs=prim.sh_coeffs[i],
                object_ids=prim.object_ids[i],
            )
            tang = GaussianTangents(
                means3d_dt=tang.means3d_dt[i],
                scales_dt=tang.scales_dt[i],
                rotations_dt=tang.rotations_dt[i],
                opacity_dt=tang.opacity_dt[i],
                sh_coeffs_dt=tang.sh_coeffs_dt[i],
            )
        return prim, tang, cam, ct


def make_synthetic_moving_gaussian_scene(
    width: int = 64,
    height: int = 48,
    duration: float = 0.05,
    device: str = "cpu",
) -> SyntheticSceneAdapter:
    """One bright Gaussian translating in camera x; static camera."""
    means = torch.tensor([[0.0, 0.0, 3.0]], dtype=torch.float32, device=device)
    means_dt = torch.tensor([[1.5, 0.0, 0.0]], dtype=torch.float32, device=device)
    scales = torch.tensor([[0.15, 0.15, 0.15]], dtype=torch.float32, device=device)
    rots = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    opacity = torch.tensor([[0.9]], dtype=torch.float32, device=device)
    sh = torch.tensor([[[1.0, 1.0, 1.0]]], dtype=torch.float32, device=device)
    prim = GaussianPrimitives(
        means3d=means,
        scales=scales,
        rotations=rots,
        opacity=opacity,
        sh_coeffs=sh,
        object_ids=torch.tensor([-1], dtype=torch.int64, device=device),
    )
    tang = GaussianTangents(
        means3d_dt=means_dt,
        scales_dt=torch.zeros_like(scales),
        rotations_dt=torch.zeros_like(rots),
        opacity_dt=torch.zeros_like(opacity),
        sh_coeffs_dt=torch.zeros_like(sh),
    )
    K = torch.tensor(
        [[50.0, 0.0, width / 2], [0.0, 50.0, height / 2], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    w2c = torch.eye(4, dtype=torch.float32, device=device)
    se3 = constant_velocity_from_pose(w2c, 0.0, max(duration, 1e-3))
    # bake means motion into trajectory-less tangents; camera static
    cam_traj = CameraTrajectory(se3_w2c=se3, intrinsics=K, width=width, height=height)
    return SyntheticSceneAdapter(prim, tang, cam_traj)


@dataclass
class SyntheticActorSceneAdapter:
    """Static camera + static BG + one rigid actor with SE3 world-frame tangents."""

    bg_local: GaussianPrimitives
    actor_local: GaussianPrimitives
    actor_traj: SE3Trajectory
    camera_traj: CameraTrajectory
    actor_id: int = 0

    def sample_with_tangent(
        self, timestamp: float
    ) -> Tuple[GaussianPrimitives, GaussianTangents, CameraState, CameraTangent]:
        from evroot.adapters.actor_trajectory import (
            apply_rigid_world_tangent,
            merge_primitives,
            static_background_tangents,
        )

        cam, ct = self.camera_traj.sample_with_tangent(timestamp)
        T_wo, dT_wo = self.actor_traj.sample_with_tangent(timestamp)
        actor_prim, actor_tang = apply_rigid_world_tangent(
            self.actor_local.means3d,
            self.actor_local.rotations,
            self.actor_local.scales,
            self.actor_local.opacity,
            self.actor_local.sh_coeffs,
            T_wo,
            dT_wo,
            object_id=self.actor_id,
        )
        bg_tang = static_background_tangents(self.bg_local)
        prim, tang = merge_primitives(
            [(self.bg_local, bg_tang), (actor_prim, actor_tang)]
        )
        return prim, tang, cam, ct


def make_synthetic_actor_scene(
    mode: str = "translation",
    width: int = 64,
    height: int = 48,
    duration: float = 0.05,
    device: str = "cpu",
) -> SyntheticActorSceneAdapter:
    """Static camera/BG with one rigid actor (translation / rotation / both)."""
    import math

    from evroot.adapters.camera_trajectory import SE3Trajectory

    # Static background: dim Gaussians far from actor path (image sides)
    bg_means = torch.tensor(
        [[-1.2, 0.0, 4.0], [1.2, 0.0, 4.0]],
        dtype=torch.float32,
        device=device,
    )
    bg_scales = torch.tensor(
        [[0.2, 0.2, 0.2], [0.2, 0.2, 0.2]], dtype=torch.float32, device=device
    )
    bg_rots = torch.tensor(
        [[1.0, 0, 0, 0], [1.0, 0, 0, 0]], dtype=torch.float32, device=device
    )
    bg_opacity = torch.tensor([[0.85], [0.85]], dtype=torch.float32, device=device)
    bg_sh = torch.tensor(
        [[[0.35, 0.35, 0.35]], [[0.35, 0.35, 0.35]]], dtype=torch.float32, device=device
    )
    bg = GaussianPrimitives(
        means3d=bg_means,
        scales=bg_scales,
        rotations=bg_rots,
        opacity=bg_opacity,
        sh_coeffs=bg_sh,
        object_ids=torch.tensor([-1, -1], dtype=torch.int64, device=device),
    )

    # Actor in local/object frame (offset from object origin)
    actor_means = torch.tensor(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=torch.float32, device=device
    )
    actor_scales = torch.tensor(
        [[0.12, 0.12, 0.12], [0.1, 0.1, 0.1]], dtype=torch.float32, device=device
    )
    actor_rots = torch.tensor(
        [[1.0, 0, 0, 0], [1.0, 0, 0, 0]], dtype=torch.float32, device=device
    )
    actor_opacity = torch.tensor([[0.95], [0.95]], dtype=torch.float32, device=device)
    actor_sh = torch.tensor(
        [[[1.0, 0.9, 0.2]], [[1.0, 0.9, 0.2]]], dtype=torch.float32, device=device
    )
    actor = GaussianPrimitives(
        means3d=actor_means,
        scales=actor_scales,
        rotations=actor_rots,
        opacity=actor_opacity,
        sh_coeffs=actor_sh,
        object_ids=torch.tensor([0, 0], dtype=torch.int64, device=device),
    )

    t0, t1 = 0.0, max(float(duration), 1e-3)
    # Object-to-world SE3: place actor at z=3 in front of camera
    p0 = torch.tensor([0.0, 0.0, 3.0], dtype=torch.float32, device=device)
    q0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    p1 = p0.clone()
    q1 = q0.clone()
    mode_l = mode.lower()
    if mode_l in ("translation", "both"):
        p1 = p0 + torch.tensor([0.8, 0.0, 0.0], dtype=torch.float32, device=device)
    if mode_l in ("rotation", "both"):
        # ~45 deg about y over duration
        ang = math.pi / 4
        q1 = torch.tensor(
            [math.cos(ang / 2), 0.0, math.sin(ang / 2), 0.0],
            dtype=torch.float32,
            device=device,
        )
        if mode_l == "rotation":
            p1 = p0.clone()
    if mode_l not in ("translation", "rotation", "both"):
        raise ValueError(f"unknown actor mode: {mode}")

    actor_traj = SE3Trajectory(
        torch.tensor([t0, t1], dtype=torch.float64),
        torch.stack([p0, p1]),
        torch.stack([q0, q1]),
    )
    K = torch.tensor(
        [[50.0, 0.0, width / 2], [0.0, 50.0, height / 2], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    w2c = torch.eye(4, dtype=torch.float32, device=device)
    cam_se3 = constant_velocity_from_pose(w2c, t0, t1)
    cam_traj = CameraTrajectory(se3_w2c=cam_se3, intrinsics=K, width=width, height=height)
    return SyntheticActorSceneAdapter(
        bg_local=bg,
        actor_local=actor,
        actor_traj=actor_traj,
        camera_traj=cam_traj,
        actor_id=0,
    )
