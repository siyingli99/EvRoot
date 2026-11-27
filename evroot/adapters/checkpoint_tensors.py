"""Load Gaussian buffers from a packaged checkpoint without importing gsplat.

DriveStudio ``models.gaussians.basics`` imports gsplat at module level, which
breaks on CPU-only environments. For subset, tangent, and oracle
work we only need means/scales/quats/opacity/SH + RigidNodes poses — those live
as plain tensors in ``model.pth``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from evroot.adapters.gaussian_uid import GaussianUID, assert_unique
from evroot.adapters.pandaset_interval import TimeMapping


def _act_scale(log_scales: Tensor) -> Tensor:
    return torch.exp(log_scales)


def _act_opacity(logit: Tensor) -> Tensor:
    return torch.sigmoid(logit)


def _act_quat(q: Tensor) -> Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _dc_to_rgb(dc: Tensor, sh_degree: int) -> Tensor:
    if sh_degree <= 0:
        return torch.sigmoid(dc)
    C0 = 0.28209479177387814
    return (dc * C0 + 0.5).clamp(0.0, 1.0)


def _raw_sh(node: Dict[str, Any], degree: int) -> Tensor:
    """Return DriveStudio SH coefficients as [N, (degree+1)^2, 3]."""
    dc = node["_features_dc"].float()
    if dc.ndim == 2:
        dc = dc.unsqueeze(1)
    if dc.ndim != 3 or dc.shape[1:] != (1, 3):
        raise ValueError(f"unexpected _features_dc shape={tuple(dc.shape)}")
    need_rest = (int(degree) + 1) ** 2 - 1
    if need_rest == 0:
        return dc
    rest = node.get("_features_rest")
    if rest is None or rest.ndim != 3 or rest.shape[1] < need_rest or rest.shape[2] != 3:
        shape = None if rest is None else tuple(rest.shape)
        raise ValueError(
            f"checkpoint lacks degree-{degree} SH: _features_rest shape={shape}"
        )
    return torch.cat([dc, rest[:, :need_rest, :].float()], dim=1)


def _sh_degree_available(models: Dict[str, Any]) -> int:
    """Infer SH degree from ``_features_rest`` if present. 0 means DC only on disk."""
    best = 0
    for name in ("Background", "RigidNodes", "DeformableNodes"):
        node = models.get(name)
        if not isinstance(node, dict) or "_features_rest" not in node:
            continue
        rest = node["_features_rest"]
        n = int(rest.shape[1]) if rest.ndim >= 2 else 0
        # (degree+1)^2 - 1 = n_rest
        deg = 0
        while (deg + 1) * (deg + 1) - 1 < n:
            deg += 1
        if (deg + 1) * (deg + 1) - 1 == n:
            best = max(best, deg)
        elif n > 0:
            best = max(best, 3)
    return best


@dataclass
class CheckpointGaussianBank:
    """Raw Gaussian buffers from a DriveStudio MultiTrainer checkpoint."""

    path: Path
    num_timesteps: int
    frame_dt: float
    sh_degree: int
    bg_means: Tensor
    bg_scales: Tensor
    bg_quats: Tensor
    bg_opacity: Tensor
    bg_rgb: Tensor
    rigid_means_local: Optional[Tensor]
    rigid_scales: Optional[Tensor]
    rigid_quats_local: Optional[Tensor]
    rigid_opacity: Optional[Tensor]
    rigid_rgb: Optional[Tensor]
    rigid_point_ids: Optional[Tensor]
    rigid_instances_trans: Optional[Tensor]
    rigid_instances_quats: Optional[Tensor]
    rigid_instances_fv: Optional[Tensor]
    rigid_instances_size: Optional[Tensor]
    meta: Dict[str, Any]

    @property
    def time_mapping(self) -> TimeMapping:
        return TimeMapping(num_frames=self.num_timesteps, frame_dt=self.frame_dt)

    def get_all_uids(
        self,
        *,
        actors_enabled: bool = True,
        selected_actor_ids: Optional[List[int]] = None,
    ) -> List[GaussianUID]:
        uids = [GaussianUID("background", "Background", i) for i in range(self.bg_means.shape[0])]
        if actors_enabled and self.rigid_means_local is not None and self.rigid_point_ids is not None:
            pids = self.rigid_point_ids.view(-1).tolist()
            for li, inst in enumerate(pids):
                if selected_actor_ids is not None and int(inst) not in selected_actor_ids:
                    continue
                uids.append(GaussianUID("actor", str(int(inst)), int(li)))
        assert_unique(uids)
        return uids

    @classmethod
    def load(
        cls,
        checkpoint: str | Path,
        *,
        frame_dt: float = 0.1,
        sh_degree: int = 3,
        map_location: str = "cpu",
        appearance_mode: str = "dc_only",
    ) -> "CheckpointGaussianBank":
        path = Path(checkpoint).expanduser().resolve()
        if appearance_mode not in ("dc_only", "full_sh"):
            raise ValueError(
                "appearance_mode must be 'dc_only' (declared simplification) or 'full_sh'"
            )
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        models = ckpt["models"]
        sh_available = _sh_degree_available(models)
        if appearance_mode == "full_sh":
            if int(sh_degree) < 0 or int(sh_degree) > sh_available:
                raise ValueError(
                    f"requested SH degree {sh_degree}, checkpoint provides {sh_available}"
                )
            sh_used = int(sh_degree)
        else:
            sh_used = 0
        bg = models["Background"]
        # num timesteps from rigid poses if present
        num_timesteps = 1
        for k in ("RigidNodes", "SMPLNodes", "DeformableNodes"):
            if k in models and "instances_trans" in models[k]:
                num_timesteps = int(models[k]["instances_trans"].shape[0])
                break
        bg_means = bg["_means"].float()
        bg_scales = _act_scale(bg["_scales"].float())
        bg_quats = _act_quat(bg["_quats"].float())
        bg_op = _act_opacity(bg["_opacities"].float())
        bg_rgb = (
            _raw_sh(bg, sh_used)
            if appearance_mode == "full_sh"
            else _dc_to_rgb(bg["_features_dc"].float(), sh_degree)
        )

        rigid = models.get("RigidNodes")
        if rigid is not None:
            r_means = rigid["_means"].float()
            r_scales = _act_scale(rigid["_scales"].float())
            r_quats = _act_quat(rigid["_quats"].float())
            r_op = _act_opacity(rigid["_opacities"].float())
            r_rgb = (
                _raw_sh(rigid, sh_used)
                if appearance_mode == "full_sh"
                else _dc_to_rgb(rigid["_features_dc"].float(), sh_degree)
            )
            # DriveStudio / AETHER dumps use ``points_ids`` (plural).
            if "points_ids" in rigid:
                r_pids = rigid["points_ids"].long()
            elif "point_ids" in rigid:
                r_pids = rigid["point_ids"].long()
            else:
                raise KeyError(
                    "RigidNodes missing points_ids/point_ids; keys="
                    + str(list(rigid.keys()))
                )
            r_trans = rigid["instances_trans"].float()
            r_iquats = _act_quat(rigid["instances_quats"].float())
            r_fv = rigid.get("instances_fv")
            r_fv = r_fv.bool() if r_fv is not None else None
            r_size = rigid.get("instances_size")
            r_size = r_size.float() if r_size is not None else None
        else:
            r_means = r_scales = r_quats = r_op = r_rgb = None
            r_pids = r_trans = r_iquats = r_fv = r_size = None

        return cls(
            path=path,
            num_timesteps=num_timesteps,
            frame_dt=frame_dt,
            sh_degree=sh_used,
            bg_means=bg_means,
            bg_scales=bg_scales,
            bg_quats=bg_quats,
            bg_opacity=bg_op if bg_op.ndim == 2 else bg_op.unsqueeze(-1),
            bg_rgb=bg_rgb,
            rigid_means_local=r_means,
            rigid_scales=r_scales,
            rigid_quats_local=r_quats,
            rigid_opacity=None if r_op is None else (r_op if r_op.ndim == 2 else r_op.unsqueeze(-1)),
            rigid_rgb=r_rgb,
            rigid_point_ids=r_pids,
            rigid_instances_trans=r_trans,
            rigid_instances_quats=r_iquats,
            rigid_instances_fv=r_fv,
            rigid_instances_size=r_size,
            meta={
                "keys": list(models.keys()),
                "has_rigid": rigid is not None,
                "appearance_mode": appearance_mode,
                "sh_degree_used": sh_used,
                "sh_degree_available": sh_available,
                "nodes_loaded": [k for k in ("Background", "RigidNodes") if k in models],
                "nodes_ignored": [
                    k for k in models.keys() if k not in ("Background", "RigidNodes")
                ],
                "appearance_contract": (
                    (
                        f"degree-{sh_used} SH radiance of Background+RigidNodes; "
                        "Sky, Deformable, and Affine postprocess are not applied"
                    )
                    if appearance_mode == "full_sh"
                    else (
                        "raw DC radiance of Background+RigidNodes; higher-order SH, "
                        "Sky, Deformable, and Affine postprocess are not applied"
                    )
                ),
                "actor_time_protocol": f"uniform frame_dt={frame_dt}s interpolation, not measured timestamps",
            },
        )
