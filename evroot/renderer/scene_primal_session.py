"""Cache scene parameters for dense RGB without invoking tangent projection.

The dense baseline receives the same static-attribute transfer optimization as
the direct method. Every timestamp still performs a fresh primal projection,
depth sort, candidate construction and independent RGB compositing.
"""
from __future__ import annotations
from dataclasses import replace
import os
import torch


class ScenePrimalRenderSession:
    def __init__(self,scene,renderer):
        if os.environ.get('EVENTGS_SCENE_DEVICE')=='cuda' and hasattr(scene,'to_render_device'):
            scene=scene.to_render_device('cuda')
        self.scene,self.renderer=scene,renderer
        precision=os.environ.get('EVENTGS_RENDER_PRECISION','stock')
        self.dtype=torch.float64 if precision=='float64' else torch.float32
        self.means_dtype=torch.float64 if precision in {'mixed','float64'} else torch.float32
        self._primitives=None
        self._counts=None
        self._static=None

    def _to_cuda(self,primitive):
        return replace(primitive,**{key:value.to(device='cuda',
            dtype=self.means_dtype if key=='means3d' else self.dtype if value.is_floating_point() else value.dtype)
            for key,value in vars(primitive).items()})

    def sample(self,timestamp):
        if getattr(self.scene,'static_gaussian_attributes',False) and hasattr(self.scene,'sample_parts_with_tangent'):
            parts,camera,_=self.scene.sample_parts_with_tangent(timestamp)
            if not parts:
                primitive,_,camera,_=self.scene.sample_with_tangent(timestamp)
                return self._to_cuda(primitive),camera
            counts=tuple(len(p.means3d) for p,_ in parts)
            if self._primitives is None:
                cuda_parts=[self._to_cuda(p) for p,_ in parts]
                self._primitives=replace(cuda_parts[0],**{
                    key:torch.cat([getattr(p,key) for p in cuda_parts]) if len(parts)>1 else getattr(cuda_parts[0],key)
                    for key in vars(cuda_parts[0])})
                self._counts=counts
                freeze=getattr(self.scene,'freeze_actors_at',None) is not None
                self._static=tuple(bool((p.object_ids==-1).all()) or freeze for p,_ in parts)
            else:
                if counts!=self._counts:
                    raise RuntimeError('Scene partition changed during a primal render session')
                offset=0
                with torch.no_grad():
                    for (primitive,_),count,static in zip(parts,counts,self._static):
                        if not static:
                            stop=offset+count
                            self._primitives.means3d[offset:stop].copy_(primitive.means3d)
                            self._primitives.rotations[offset:stop].copy_(primitive.rotations)
                            if getattr(self.scene,'interpolate_actor_visibility',False):
                                self._primitives.opacity[offset:stop].copy_(primitive.opacity)
                        offset+=count
            return self._primitives,camera
        primitive,_,camera,_=self.scene.sample_with_tangent(timestamp)
        if getattr(self.scene,'static_gaussian_attributes',False) and getattr(self.scene,'static_gaussian_geometry',False):
            if self._primitives is None:self._primitives=self._to_cuda(primitive)
            primitive=self._primitives
        else:
            primitive=self._to_cuda(primitive)
        return primitive,camera

    def __call__(self,timestamp):
        primitive,camera=self.sample(timestamp)
        return self.renderer.render(primitive,camera)
