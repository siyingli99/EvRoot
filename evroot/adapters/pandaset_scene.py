"""PandaSet scene adapter with stable GaussianUID and fixed subset injection."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from evroot.adapters.actor_trajectory import (
    apply_rigid_world_tangent,
    merge_primitives,
    static_background_tangents,
)
from evroot.adapters.camera_trajectory import (
    CameraTrajectory,
    SE3Trajectory,
    constant_velocity_from_pose,
    look_at_w2c,
    rotmat_to_quat,
)
from evroot.adapters.checkpoint_tensors import CheckpointGaussianBank
from evroot.adapters.gaussian_subset import GaussianSubset
from evroot.adapters.gaussian_uid import GaussianUID, assert_unique
from evroot.adapters.pandaset_interval import TimeMapping
from evroot.renderer.render_types import (
    CameraState,
    CameraTangent,
    GaussianPrimitives,
    GaussianTangents,
)


def _activated_rgb_as_sh(rgb: Tensor) -> Tensor:
    if rgb.ndim == 2:
        return rgb.unsqueeze(1)
    return rgb


@dataclass
class PandasetSceneAdapter:
    """Continuous-time PandaSet scene with UID-stable Gaussian sampling."""

    # Geometry can move, but scale, opacity, SH coefficients, object ids and
    # their zero tangents are checkpoint constants for a fixed UID subset.
    static_gaussian_attributes = True

    bank: CheckpointGaussianBank
    camera_traj: CameraTrajectory
    time_mapping: TimeMapping
    subset: Optional[GaussianSubset] = None
    actors_enabled: bool = True
    selected_actor_ids: Optional[List[int]] = None
    freeze_camera_at: Optional[float] = None
    freeze_actors_at: Optional[float] = None
    # Visualization-only options for a complete multi-actor sequence.  The
    # formal gate leaves both disabled, preserving its frozen subset contract.
    interpolate_actor_visibility: bool = False
    extrapolate_invalid_actor_poses: bool = False
    device: str = "cpu"
    _background_cache: Dict[Tuple[int, ...], Tuple[GaussianPrimitives, GaussianTangents]] = field(
        default_factory=dict, repr=False
    )
    _actor_input_cache: Dict[int, Tuple[Tuple[int, ...], Tuple[Tensor, ...]]] = field(
        default_factory=dict, repr=False
    )
    _actor_trajectory_cache: Dict[int, SE3Trajectory] = field(
        default_factory=dict, repr=False
    )
    _frozen_actor_cache: Optional[Tuple[GaussianPrimitives, GaussianTangents]] = field(
        default=None, repr=False
    )
    _subset_partition_cache: Optional[Tuple[List[int], List[GaussianUID]]] = field(
        default=None, repr=False
    )
    _actor_group_cache: Optional[Dict[int, Tuple[int, ...]]] = field(
        default=None, repr=False
    )

    def with_subset(self, subset: GaussianSubset) -> "PandasetSceneAdapter":
        return replace(
            self,
            subset=subset,
            _background_cache={},
            _actor_input_cache={},
            _frozen_actor_cache=None,
            _subset_partition_cache=None,
            _actor_group_cache=None,
        )

    def to_render_device(self,device):
        import os
        if os.environ.get('EVENTGS_RESIDENT_ACTORS','0')!='1':return self
        from evroot.adapters.resident_pandaset_scene import ResidentPandasetScene
        return ResidentPandasetScene(self,device)

    def with_counterfactual(
        self,
        *,
        freeze_camera_at: Optional[float] = None,
        freeze_actors_at: Optional[float] = None,
    ) -> "PandasetSceneAdapter":
        return replace(
            self,
            freeze_camera_at=freeze_camera_at,
            freeze_actors_at=freeze_actors_at,
            _frozen_actor_cache=None,
        )

    def with_camera_looking_at_actor(
        self,
        instance_id: int,
        timestamp: float,
        *,
        distance: float = 8.0,
        height_offset: float = 1.5,
        linear_velocity: Optional[Tensor] = None,
    ) -> "PandasetSceneAdapter":
        """Retarget camera to look at a rigid instance (ego-pose fallback).

        Identity w2c leaves many RigidNodes behind / near the camera; opacity
        force-include then poisons actor_only tangent FD via 1/Z singularities.
        Aiming at the actor keeps Z healthy so SE3 world tangents match FD.
        """
        target = self.actor_opacity_centroid(instance_id, timestamp)
        flat = target.clone()
        flat[2] = 0.0
        if float(flat.norm()) < 1e-3:
            dir_h = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=target.device)
        else:
            dir_h = flat / flat.norm().clamp_min(1e-8)
        eye = target - float(distance) * dir_h
        eye = eye + torch.tensor(
            [0.0, 0.0, float(height_offset)], dtype=torch.float32, device=target.device
        )
        w2c0 = look_at_w2c(eye, target)
        times = self.camera_traj.se3_w2c.times
        t0 = float(times[0])
        t1 = float(times[-1])
        if t1 <= t0:
            t1 = t0 + 1e-3
        se3 = constant_velocity_from_pose(
            w2c0,
            t0,
            t1,
            linear_velocity_world=linear_velocity if linear_velocity is not None else torch.zeros(3),
        )
        cam_traj = CameraTrajectory(
            se3,
            self.camera_traj.intrinsics.clone(),
            self.camera_traj.width,
            self.camera_traj.height,
        )
        return replace(self, camera_traj=cam_traj)

    def actor_opacity_centroid(self, instance_id: int, timestamp: float) -> Tensor:
        assert self.bank.rigid_means_local is not None
        assert self.bank.rigid_point_ids is not None
        device = self.device
        pids = self.bank.rigid_point_ids.view(-1)
        idxs = torch.where(pids == int(instance_id))[0]
        if idxs.numel() == 0:
            raise ValueError(f"no Gaussians for actor instance {instance_id}")
        idx = idxs.to(device)
        means_l = self.bank.rigid_means_local.to(device)[idx]
        scales = self.bank.rigid_scales.to(device)[idx]
        quats_l = self.bank.rigid_quats_local.to(device)[idx]
        opac = self.bank.rigid_opacity.to(device)[idx]
        sh = _activated_rgb_as_sh(self.bank.rigid_rgb.to(device)[idx])
        T, dT = self._actor_pose_tangent(int(instance_id), float(timestamp))
        prim, _ = apply_rigid_world_tangent(
            means_l, quats_l, scales, opac, sh, T, torch.zeros_like(dT), object_id=int(instance_id)
        )
        w = opac.view(-1).clamp_min(1e-6)
        w = w / w.sum()
        return (prim.means3d * w.unsqueeze(-1)).sum(0)

    def get_all_uids(self, timestamp: float | None = None) -> List[GaussianUID]:
        del timestamp
        return self.bank.get_all_uids(
            actors_enabled=self.actors_enabled,
            selected_actor_ids=self.selected_actor_ids,
        )

    def uid_count_summary(self) -> Dict[str, int]:
        uids = self.get_all_uids()
        return {
            "total": len(uids),
            "background": sum(1 for u in uids if u.node_type == "background"),
            "actor": sum(1 for u in uids if u.node_type == "actor"),
        }

    def _camera_at(self, timestamp: float) -> Tuple[CameraState, CameraTangent]:
        t = float(timestamp)
        if self.freeze_camera_at is not None:
            cam, _ = self.camera_traj.sample_with_tangent(float(self.freeze_camera_at))
            ct = CameraTangent(d_world_to_camera_dt=torch.zeros_like(cam.world_to_camera))
            return (
                CameraState(
                    timestamp=t,
                    width=cam.width,
                    height=cam.height,
                    intrinsics=cam.intrinsics,
                    world_to_camera=cam.world_to_camera,
                ),
                ct,
            )
        return self.camera_traj.sample_with_tangent(t)

    def _actor_pose_tangent(self, instance_id: int, timestamp: float) -> Tuple[Tensor, Tensor]:
        assert self.bank.rigid_instances_trans is not None
        assert self.bank.rigid_instances_quats is not None
        t_query = float(self.freeze_actors_at) if self.freeze_actors_at is not None else float(timestamp)
        traj = self._actor_trajectory_cache.get(int(instance_id))
        if traj is None:
            times = (
                torch.arange(self.bank.num_timesteps, dtype=torch.float64)
                * self.time_mapping.frame_dt
                + self.time_mapping.t0_sec
            )
            trans = self.bank.rigid_instances_trans[:, instance_id, :].float()
            quats = self.bank.rigid_instances_quats[:, instance_id, :].float()
            if (
                self.extrapolate_invalid_actor_poses
                and self.bank.rigid_instances_fv is not None
            ):
                valid = self.bank.rigid_instances_fv[:, instance_id].bool()
                valid_indices = torch.where(valid)[0]
                if valid_indices.numel() > 0 and not bool(valid.all()):
                    # DriveStudio stores zero poses when an instance is absent.
                    # Extend the closest measured pose into those knots so a
                    # visibility fade never drags the actor through the origin.
                    all_indices = torch.arange(valid.shape[0])
                    nearest = (
                        all_indices[:, None] - valid_indices[None, :]
                    ).abs().argmin(dim=1)
                    source = valid_indices[nearest]
                    trans = trans[source]
                    quats = quats[source]
            quats = quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            traj = SE3Trajectory(times, trans, quats)
            self._actor_trajectory_cache[int(instance_id)] = traj
        times = traj.times
        t0, t1 = float(times[0]), float(times[-1])
        tq = min(max(t_query, t0), t1)
        T, dT = traj.sample_with_tangent(tq)
        if self.freeze_actors_at is not None:
            dT = torch.zeros_like(dT)
        return T.to(self.device), dT.to(self.device)

    def _actor_visibility_tangent(
        self, instance_id: int, timestamp: float
    ) -> Tuple[float, float]:
        """Linearly interpolate DriveStudio frame visibility and its derivative."""
        if (
            not self.interpolate_actor_visibility
            or self.bank.rigid_instances_fv is None
        ):
            return 1.0, 0.0
        if self.freeze_actors_at is not None:
            timestamp = float(self.freeze_actors_at)
        frame = min(
            max(self.time_mapping.seconds_to_frame_float(timestamp), 0.0),
            float(self.bank.num_timesteps - 1),
        )
        left = int(np.floor(frame))
        right = min(left + 1, self.bank.num_timesteps - 1)
        alpha = frame - left
        visibility = self.bank.rigid_instances_fv[:, instance_id]
        value_left = float(visibility[left].item())
        value_right = float(visibility[right].item())
        value = (1.0 - alpha) * value_left + alpha * value_right
        derivative = (
            0.0
            if right == left or self.freeze_actors_at is not None
            else (value_right - value_left) / self.time_mapping.frame_dt
        )
        return value, derivative

    def _gather_background(self, indices: Optional[Sequence[int]]) -> Tuple[GaussianPrimitives, GaussianTangents]:
        device = self.device
        key = (-1,) if indices is None else tuple(indices)
        cached = self._background_cache.get(key)
        if cached is not None:
            return cached
        if indices is None:
            means = self.bank.bg_means.to(device)
            scales = self.bank.bg_scales.to(device)
            quats = self.bank.bg_quats.to(device)
            opac = self.bank.bg_opacity.to(device)
            sh = _activated_rgb_as_sh(self.bank.bg_rgb.to(device))
        else:
            idx = torch.as_tensor(key, dtype=torch.long, device=self.bank.bg_means.device)
            means = self.bank.bg_means[idx].to(device)
            scales = self.bank.bg_scales[idx].to(device)
            quats = self.bank.bg_quats[idx].to(device)
            opac = self.bank.bg_opacity[idx].to(device)
            sh = _activated_rgb_as_sh(self.bank.bg_rgb[idx].to(device))
        n = means.shape[0]
        prim = GaussianPrimitives(
            means3d=means,
            scales=scales,
            rotations=quats,
            opacity=opac,
            sh_coeffs=sh,
            object_ids=torch.full((n,), -1, dtype=torch.int64, device=device),
        )
        result = (prim, static_background_tangents(prim))
        self._background_cache[key] = result
        return result

    def _gather_actors(
        self, uid_list: Sequence[GaussianUID], timestamp: float
    ) -> Optional[Tuple[GaussianPrimitives, GaussianTangents]]:
        if self.freeze_actors_at is not None and self._frozen_actor_cache is not None:
            return self._frozen_actor_cache
        if not uid_list or self.bank.rigid_means_local is None:
            return None
        device = self.device
        if self.subset is not None and self._actor_group_cache is not None:
            by_inst = self._actor_group_cache
        else:
            grouped: Dict[int, List[int]] = {}
            for u in uid_list:
                grouped.setdefault(int(u.node_id), []).append(int(u.local_index))
            by_inst = {inst: tuple(indices) for inst, indices in grouped.items()}
            if self.subset is not None:
                self._actor_group_cache = by_inst
        parts = []
        f = self.time_mapping.seconds_to_frame_index(timestamp)
        for inst, local_idxs in by_inst.items():
            # When a fixed subset is active, keep listed Gaussians even if fv is false
            # (visibility masks are frame-knotty and can zero actor-only tangents).
            if self.subset is None and self.bank.rigid_instances_fv is not None:
                if not bool(self.bank.rigid_instances_fv[f, inst].item()):
                    continue
            index_key = tuple(local_idxs)
            cached = self._actor_input_cache.get(inst)
            if cached is None or cached[0] != index_key:
                idx = torch.as_tensor(
                    local_idxs,
                    dtype=torch.long,
                    device=self.bank.rigid_means_local.device,
                )
                actor_inputs = (
                    self.bank.rigid_means_local[idx].to(device),
                    self.bank.rigid_scales[idx].to(device),
                    self.bank.rigid_quats_local[idx].to(device),
                    self.bank.rigid_opacity[idx].to(device),
                    _activated_rgb_as_sh(self.bank.rigid_rgb[idx].to(device)),
                )
                self._actor_input_cache[inst] = (index_key, actor_inputs)
            else:
                actor_inputs = cached[1]
            means_l, scales, quats_l, opac, sh = actor_inputs
            T, dT = self._actor_pose_tangent(inst, timestamp)
            prim, tang = apply_rigid_world_tangent(
                means_l, quats_l, scales, opac, sh, T, dT, object_id=int(inst)
            )
            visibility, visibility_dt = self._actor_visibility_tangent(
                inst, timestamp
            )
            if self.interpolate_actor_visibility:
                base_opacity = prim.opacity
                prim.opacity = base_opacity * visibility
                tang.opacity_dt = (
                    tang.opacity_dt * visibility + base_opacity * visibility_dt
                )
            parts.append((prim, tang))
        if not parts:
            return None
        result = merge_primitives(parts)
        if self.freeze_actors_at is not None:
            self._frozen_actor_cache = result
        return result

    def sample_parts_with_tangent(
        self, timestamp: float
    ) -> Tuple[
        List[Tuple[GaussianPrimitives, GaussianTangents]],
        CameraState,
        CameraTangent,
    ]:
        """Return background and actor parts without concatenating large scenes.

        A compact full-scene selection can set ``include_all_background`` in
        subset metadata and list only the selected actor UIDs.  This avoids
        materializing millions of background UID objects while still using
        every checkpoint Background Gaussian.
        """
        cam, ct = self._camera_at(timestamp)
        include_all_background = self.subset is None or bool(
            self.subset.metadata.get("include_all_background", False)
        )
        if self.subset is None:
            uids = self.get_all_uids(timestamp)
            bg_idx = [u.local_index for u in uids if u.node_type == "background"]
            actor_uids = [u for u in uids if u.node_type == "actor"]
        else:
            if self._subset_partition_cache is None:
                self._subset_partition_cache = (
                    [
                        u.local_index
                        for u in self.subset.uids
                        if u.node_type == "background"
                    ],
                    [u for u in self.subset.uids if u.node_type == "actor"],
                )
            bg_idx, actor_uids = self._subset_partition_cache
        parts: List[Tuple[GaussianPrimitives, GaussianTangents]] = []
        if include_all_background:
            parts.append(self._gather_background(None))
        elif bg_idx:
            parts.append(self._gather_background(bg_idx))
        if self.actors_enabled:
            ac = self._gather_actors(actor_uids, timestamp)
            if ac is not None:
                parts.append(ac)
        return parts, cam, ct

    def sample_with_tangent(
        self, timestamp: float
    ) -> Tuple[GaussianPrimitives, GaussianTangents, CameraState, CameraTangent]:
        parts, cam, ct = self.sample_parts_with_tangent(timestamp)
        if not parts:
            device = self.device
            empty = GaussianPrimitives(
                means3d=torch.zeros(0, 3, device=device),
                scales=torch.zeros(0, 3, device=device),
                rotations=torch.zeros(0, 4, device=device),
                opacity=torch.zeros(0, 1, device=device),
                sh_coeffs=torch.zeros(0, 1, 3, device=device),
                object_ids=torch.zeros(0, dtype=torch.int64, device=device),
            )
            return empty, static_background_tangents(empty), cam, ct
        prim, tang = merge_primitives(parts)
        return prim, tang, cam, ct

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        width: int,
        height: int,
        *,
        device: str = "cpu",
        frame_dt: float = 0.1,
        actors_enabled: bool = True,
        selected_actor_ids: Optional[List[int]] = None,
        camera_w2c_knots: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
        motion_bundle: Optional[object] = None,
        motion_bundle_path: Optional[str | Path] = None,
        fx: Optional[float] = None,
        fy: Optional[float] = None,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
        linear_velocity: Optional[Tensor] = None,
        start_time: float = 0.0,
        duration: float = 0.15,
        sh_degree: int = 3,
        appearance_mode: str = "dc_only",
    ) -> "PandasetSceneAdapter":
        bank = CheckpointGaussianBank.load(
            checkpoint,
            frame_dt=frame_dt,
            sh_degree=sh_degree,
            map_location="cpu",
            appearance_mode=appearance_mode,
        )
        tm = bank.time_mapping
        # Optional packaged real-ego MotionBundle.
        mb = motion_bundle
        if mb is None and motion_bundle_path is not None:
            from evroot.adapters.motion_bundle import MotionBundle

            mb = MotionBundle.load(motion_bundle_path)
        pose_space = "w2c"
        if mb is not None:
            from evroot.adapters.real_trajectory import w2c_knots_tuple

            if camera_w2c_knots is None:
                camera_w2c_knots = w2c_knots_tuple(mb)
                pose_space = "c2w"
            if fx is None and fy is None and cx is None and cy is None:
                K_scaled = mb.scaled_intrinsics(width, height)
                fx = float(K_scaled[0, 0])
                fy = float(K_scaled[1, 1])
                cx = float(K_scaled[0, 2])
                cy = float(K_scaled[1, 2])
        fx = float(fx if fx is not None else width)
        fy = float(fy if fy is not None else height)
        cx = float(cx if cx is not None else width / 2)
        cy = float(cy if cy is not None else height / 2)
        K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)
        if camera_w2c_knots is not None:
            times, trans, quats = camera_w2c_knots
            se3 = SE3Trajectory(times, trans, quats)
            cam_traj = CameraTrajectory(se3, K, width, height, pose_space=pose_space)
        elif mb is not None:
            from evroot.adapters.real_trajectory import motion_bundle_to_camera_trajectory

            cam_traj = motion_bundle_to_camera_trajectory(mb, width, height, intrinsics=K)
        else:
            w2c0 = torch.eye(4, dtype=torch.float32)
            se3 = constant_velocity_from_pose(
                w2c0,
                start_time,
                start_time + max(duration, 1e-3),
                linear_velocity_world=linear_velocity,
            )
            cam_traj = CameraTrajectory(se3, K, width, height)
        return cls(
            bank=bank,
            camera_traj=cam_traj,
            time_mapping=tm,
            actors_enabled=actors_enabled,
            selected_actor_ids=selected_actor_ids,
            device=device,
        )


def build_camera_traj_from_ego_poses(
    ego_pose_dir: Path,
    frame_dt: float,
    width: int,
    height: int,
    K: Tensor,
    cam_v2c: Optional[np.ndarray] = None,
) -> CameraTrajectory:
    """Build w2c trajectory from processed PandaSet ego_pose/*.txt if available."""
    files = sorted(ego_pose_dir.glob("*.txt"))
    if len(files) < 2:
        raise FileNotFoundError(f"need >=2 ego poses in {ego_pose_dir}")
    c2ws = []
    for f in files:
        T = np.loadtxt(f).astype(np.float32)
        if T.shape != (4, 4):
            T = T.reshape(4, 4)
        if cam_v2c is not None:
            T = T @ cam_v2c
        c2ws.append(T)
    c2ws_t = torch.from_numpy(np.stack(c2ws))
    times = torch.arange(len(files), dtype=torch.float64) * frame_dt
    centers = c2ws_t[:, :3, 3]
    quats = rotmat_to_quat(c2ws_t[:, :3, :3])
    se3 = SE3Trajectory(times, centers, quats)
    return CameraTrajectory(se3, K, width, height, pose_space="c2w")


def project_gaussians_score(
    means_w: Tensor,
    scales: Tensor,
    opacity: Tensor,
    w2c: Tensor,
    K: Tensor,
    width: int,
    height: int,
    *,
    near: float,
    far: float,
    radius_min: float,
    opacity_min: float,
    roi: Optional[Tuple[int, int, int, int]] = None,
    roi_margin: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Return (keep_mask [N], score [N]) for subset candidate filtering."""
    ones = torch.ones(means_w.shape[0], 1, device=means_w.device, dtype=means_w.dtype)
    cam = (w2c @ torch.cat([means_w, ones], dim=-1).unsqueeze(-1)).squeeze(-1)
    X, Y, Z = cam[:, 0], cam[:, 1], cam[:, 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * X / Z.clamp_min(1e-6) + cx
    v = fy * Y / Z.clamp_min(1e-6) + cy
    rad = (fx / Z.clamp_min(1e-6)) * scales.max(dim=-1).values
    opac = opacity.squeeze(-1)
    keep = (Z > near) & (Z < far) & (rad >= radius_min) & (opac > opacity_min)
    if roi is None:
        x0, y0, x1, y1 = -roi_margin, -roi_margin, width + roi_margin, height + roi_margin
    else:
        x0, y0, x1, y1 = roi
        x0 -= roi_margin
        y0 -= roi_margin
        x1 += roi_margin
        y1 += roi_margin
    keep = keep & (u + rad >= x0) & (u - rad <= x1) & (v + rad >= y0) & (v - rad <= y1)
    score = opac * float(np.pi) * (rad.clamp_min(0) ** 2)
    score = torch.where(keep, score, torch.zeros_like(score))
    return keep, score
