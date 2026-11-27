"""Conservative background support without changing moving actor selections."""
from __future__ import annotations
from dataclasses import replace
import torch
from evroot.adapters.actor_trajectory import merge_primitives,static_background_tangents
from evroot.renderer.swept_frustum import static_swept_mask


class SupportedBackgroundScene:
    def __init__(self,scene,start,end,near=.1):
        self.scene,self.start,self.end=scene,float(start),float(end)
        parts,_,_=scene.sample_parts_with_tangent(start)
        self.part_count=len(parts);self.static_parts={}
        bound_start,bound_end=start,end
        freeze=getattr(scene,'freeze_camera_at',None)
        if freeze is not None:bound_start,bound_end=min(start,freeze),max(end,freeze)
        before=after=0
        for index,(prim,_) in enumerate(parts):
            if not len(prim.means3d) or not bool((prim.object_ids==-1).all()):continue
            keep=static_swept_mask(prim,scene.camera_traj,bound_start,bound_end,near=near)
            retained=replace(prim,**{k:v[keep] for k,v in vars(prim).items()})
            self.static_parts[index]=(retained,static_background_tangents(retained))
            before+=len(keep);after+=int(keep.sum())
        self.support_metadata=dict(policy='conservative_static_background_swept_frustum',
            start=start,end=end,input_background=before,retained_background=after,
            actor_selection='unchanged')

    def __getattr__(self,name):return getattr(self.scene,name)

    def to_render_device(self,device):
        import os
        if os.environ.get('EVENTGS_RESIDENT_ACTORS','0')!='1':return self
        from evroot.adapters.resident_pandaset_scene import ResidentPandasetScene
        return ResidentPandasetScene(self,device)

    def sample_parts_with_tangent(self,timestamp):
        if not self.start-1e-9<=timestamp<=self.end+1e-9:
            raise ValueError('Scene queried outside its conservative support interval')
        parts,camera,tangent=self.scene.sample_parts_with_tangent(timestamp)
        if len(parts)!=self.part_count:raise RuntimeError('Actor partition changed during supported scene interval')
        parts=[self.static_parts.get(i,part) for i,part in enumerate(parts)]
        return parts,camera,tangent

    def sample_with_tangent(self,timestamp):
        parts,camera,tangent=self.sample_parts_with_tangent(timestamp)
        primitives,derivatives=merge_primitives(parts)
        return primitives,derivatives,camera,tangent


def with_supported_background(scene,start,end,near=.1):
    if not hasattr(scene,'sample_parts_with_tangent'):
        raise TypeError('Background support requires a scene with separate static/actor parts')
    return SupportedBackgroundScene(scene,start,end,near)
