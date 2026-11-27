"""Static gsplat checkpoint + continuous camera trajectory adapter."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import torch

from evroot.adapters.motion_bundle import MotionBundle
from evroot.adapters.real_trajectory import motion_bundle_to_camera_trajectory
from evroot.adapters.actor_trajectory import static_background_tangents
from evroot.renderer.render_types import GaussianPrimitives


@dataclass
class StaticGsplatSceneAdapter:
    primitives: GaussianPrimitives
    camera_traj: object
    static_gaussian_attributes = True
    static_gaussian_geometry = True

    @cached_property
    def _zero_tangents(self):
        return static_background_tangents(self.primitives)

    def sample_with_tangent(self, timestamp: float):
        cam, cam_tangent = self.camera_traj.sample_with_tangent(timestamp)
        return self.primitives, self._zero_tangents, cam, cam_tangent

    def to_render_device(self,device):
        """Retain fitted Gaussian parameters on the render device, poses on CPU."""
        from dataclasses import replace
        primitive=replace(self.primitives,**{key:value.to(device) for key,value in vars(self.primitives).items()})
        extra={key:getattr(self,key).to(device) for key in ('means_velocity','sh0_velocity') if hasattr(self,key)}
        result=replace(self,primitives=primitive,**extra)
        if hasattr(self,'support_metadata'):result.support_metadata=dict(self.support_metadata)
        return result

    def crop_camera(self, x: int, y: int, width: int, height: int):
        """Select native sensor pixels; never resize their threshold states."""
        from dataclasses import replace
        camera = self.camera_traj
        if min(x, y) < 0 or width <= 0 or height <= 0 or x+width > camera.width or y+height > camera.height:
            raise ValueError("crop outside native event sensor")
        return replace(self, camera_traj=camera.crop(x,y,width,height))

    def with_swept_support(self, start: float, end: float, near=.1):
        from dataclasses import replace
        from evroot.renderer.swept_frustum import static_swept_mask
        mask=static_swept_mask(self.primitives,self.camera_traj,start,end,near=near)
        primitives=GaussianPrimitives(**{k:v[mask] for k,v in vars(self.primitives).items()})
        result=replace(self,primitives=primitives)
        result.support_metadata=dict(policy='conservative_static_swept_frustum',start=start,end=end,
            input_gaussians=int(mask.numel()),retained_gaussians=int(mask.sum()))
        return result

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        motion_bundle: str | Path,
        *,
        width: int,
        height: int,
        sh_degree: int = 3,
    ) -> "StaticGsplatSceneAdapter":
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        splats = payload.get("splats", payload)
        required = {"means", "scales", "quats", "opacities", "sh0"}
        missing = sorted(required - set(splats))
        if missing:
            raise KeyError(f"unsupported gsplat checkpoint; missing {missing}")
        sh = splats["sh0"]
        if "shN" in splats and splats["shN"].numel() and sh_degree > 0:
            count = min(splats["shN"].shape[1], (sh_degree + 1) ** 2 - 1)
            sh = torch.cat([sh, splats["shN"][:, :count]], dim=1)
        means = splats["means"].detach().float()
        prim = GaussianPrimitives(
            means3d=means,
            scales=torch.exp(splats["scales"].detach().float()),
            rotations=torch.nn.functional.normalize(splats["quats"].detach().float(), dim=-1),
            opacity=torch.sigmoid(splats["opacities"].detach().float()).reshape(-1, 1),
            sh_coeffs=sh.detach().float(),
            object_ids=torch.full((means.shape[0],), -1, dtype=torch.int64),
        )
        bundle = MotionBundle.load(motion_bundle)
        trajectory = motion_bundle_to_camera_trajectory(bundle, width, height)
        if 'temporal' in payload:
            from evroot.adapters.temporal_gsplat_scene import TemporalGsplatSceneAdapter
            temporal=payload['temporal']
            if temporal.get('model') != 'linear_means_sh0_v1':
                raise ValueError('Unsupported temporal Gaussian model')
            return TemporalGsplatSceneAdapter(prim,trajectory,
                temporal['means_velocity'].detach().float(),
                temporal['sh0_velocity'].detach().float(),temporal['metadata'])
        return cls(prim, trajectory)

