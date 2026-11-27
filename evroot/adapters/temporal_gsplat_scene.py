"""Clip-local linear motion and radiance in a self-contained Gaussian scene.

The RGB-only fitting stage stores Gaussian parameters and time derivatives.
Inference reads these parameters only; it does not read or interpolate images.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import torch

from evroot.adapters.static_gsplat_scene import StaticGsplatSceneAdapter
from evroot.renderer.render_types import GaussianTangents


@dataclass
class TemporalGsplatSceneAdapter(StaticGsplatSceneAdapter):
    means_velocity: torch.Tensor
    sh0_velocity: torch.Tensor
    temporal_metadata: dict
    static_gaussian_attributes = False
    static_gaussian_geometry = False

    def swept_support_geometry(self,start,end):
        """Exact linear-motion envelope anchored at the time-band start."""
        if end<start:raise ValueError('Positive temporal support interval required')
        lo,hi=self.temporal_metadata['valid_time_range']
        if start<lo-1e-9 or end>hi+1e-9:
            raise ValueError('Temporal support outside the fitted clip')
        anchor=replace(self.primitives,means3d=self.primitives.means3d.double()+
            self.means_velocity.double()*(start-self.temporal_metadata['reference_time']))
        displacement=self.means_velocity.double().norm(dim=-1)*(end-start)
        return anchor,displacement

    def sample_with_tangent(self, timestamp):
        lo, hi = self.temporal_metadata['valid_time_range']
        if not lo-1e-9 <= timestamp <= hi+1e-9:
            raise ValueError(f'Temporal scene queried outside its fitted clip [{lo},{hi}]')
        # Validate the certified camera crop, including its native pixel origin.
        allowed = self.temporal_metadata['event_roi']
        native_K = self.temporal_metadata['event_intrinsics']
        x = float(native_K[0][2]-self.camera_traj.intrinsics[0,2])
        y = float(native_K[1][2]-self.camera_traj.intrinsics[1,2])
        if (x < allowed[0]-.001 or y < allowed[1]-.001 or
            x+self.camera_traj.width > allowed[0]+allowed[2]+.001 or
            y+self.camera_traj.height > allowed[1]+allowed[3]+.001):
            raise ValueError('Clip-local checkpoint must be rendered inside its certified native event ROI')
        dt = float(timestamp-self.temporal_metadata['reference_time'])
        prim = replace(self.primitives,
            means3d=self.primitives.means3d.double()+self.means_velocity.double()*dt,
            sh_coeffs=torch.cat((self.primitives.sh_coeffs[:,:1].double()+self.sh0_velocity[:,None].double()*dt,
                                self.primitives.sh_coeffs[:,1:].double()),dim=1))
        zero = self._zero_tangents
        tangent = GaussianTangents(self.means_velocity,zero.scales_dt,zero.rotations_dt,zero.opacity_dt,
            torch.cat((self.sh0_velocity[:,None],zero.sh_coeffs_dt[:,1:]),dim=1))
        camera,camera_tangent=self.camera_traj.sample_with_tangent(timestamp)
        return prim,tangent,camera,camera_tangent

    def with_swept_support(self,start,end,near=.1):
        from evroot.renderer.swept_frustum import static_swept_mask
        dt=max(abs(start-self.temporal_metadata['reference_time']),abs(end-self.temporal_metadata['reference_time']))
        displacement=float(self.means_velocity.norm(dim=-1).max())*dt
        keep=static_swept_mask(self.primitives,self.camera_traj,start,end,near=near,
            max_mean_displacement=displacement)
        prim=replace(self.primitives,**{k:v[keep] for k,v in vars(self.primitives).items()})
        result=replace(self,primitives=prim,means_velocity=self.means_velocity[keep],sh0_velocity=self.sh0_velocity[keep])
        result.support_metadata=dict(policy='bounded_linear_motion_swept_frustum',
            max_mean_displacement=displacement,
            input_gaussians=len(self.primitives.means3d),
            retained_gaussians=int(keep.sum()))
        return result
