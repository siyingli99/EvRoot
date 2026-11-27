"""Bounded C2 camera correction shared by every rig camera and simulator."""
from __future__ import annotations
import math
import torch
from evroot.training.camera_alignment import bounded_body_transform


class BoundedPoseSpline(torch.nn.Module):
    def __init__(self,start,end,spacing,anchor,rotation_bound_rad,translation_bound_m):
        super().__init__()
        if (not all(math.isfinite(x) for x in (start,end,spacing,rotation_bound_rad,translation_bound_m))
                or end<=start or spacing<=0 or min(rotation_bound_rad,translation_bound_m)<0):
            raise ValueError('Invalid bounded pose spline')
        self.start,self.end,self.spacing=float(start),float(end),float(spacing)
        self.rotation_bound,self.translation_bound=float(rotation_bound_rad),float(translation_bound_m)
        self.register_buffer('anchor',anchor.detach().cpu().double().clone())
        if self.anchor.shape!=(4,4):raise ValueError('SE3 anchor required')
        self.register_buffer('anchor_inverse',torch.linalg.inv(self.anchor))
        self.raw=torch.nn.Parameter(torch.zeros(math.ceil((end-start)/spacing)+4,6,dtype=torch.float64))

    def transform(self,timestamp):
        t=float(timestamp)
        if not self.start-1e-8<=t<=self.end+1e-8:raise ValueError('Pose correction outside registered clip')
        z=(min(self.end,max(self.start,t))-self.start)/self.spacing
        i=int(math.floor(z));u=z-i
        weights=self.raw.new_tensor([(1-u)**3,3*u**3-6*u*u+4,-3*u**3+3*u*u+3*u+1,u**3])/6
        value=(self.raw[i:i+4]*weights[:,None]).sum(0)
        local=bounded_body_transform(value[:3],value[3:],self.rotation_bound,self.translation_bound)
        # Rotation is about a fixed clip-local anchor. All rig cameras receive
        # the SAME world transform, preserving their calibrated extrinsics.
        return self.anchor@local@self.anchor_inverse

    def correct_view(self,world_to_camera,timestamp):
        return world_to_camera@torch.linalg.inv(self.transform(timestamp).to(world_to_camera))

    def regularity(self):
        values=self.raw.tanh()
        return 1e-4*values.square().mean()+1e-3*values.diff(n=2,dim=0).square().mean()

    def metadata(self):
        return dict(model='bounded_cubic_bspline_pose',start=self.start,end=self.end,spacing_s=self.spacing,
            rotation_component_bound_rad=self.rotation_bound,translation_component_bound_m=self.translation_bound,
            anchor=self.anchor.detach().tolist(),raw_coefficients=self.raw.detach().tolist(),
            convention='c2w_corrected = world_correction(t) @ c2w_source; same correction for all rig cameras')
