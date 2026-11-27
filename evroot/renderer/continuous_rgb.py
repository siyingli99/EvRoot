"""Independent dense RGB forward path for the shared continuous signal model."""
from __future__ import annotations
import torch
import os
from dataclasses import replace
from evroot.renderer.gsplat_style_tangent import project_with_tangents_gsplat_style
from evroot.renderer.render_types import GaussianTangents, CameraTangent


def _primal_projection(primitives, camera, alpha_epsilon, elementwise=False, sort_depth=True):
    zero=GaussianTangents(**{name+'_dt':torch.zeros_like(getattr(primitives,name))
        for name in ('means3d','scales','rotations','opacity','sh_coeffs')})
    p=project_with_tangents_gsplat_style(primitives,zero,camera,
        CameraTangent(torch.zeros_like(camera.world_to_camera)),near_plane=.1,
        support_alpha_epsilon=alpha_epsilon,elementwise_projection=elementwise,sort_depth=sort_depth)
    return {k:p[k] for k in ('u','v','Q','rgb','opac','valid','Z','radius','order')}


_compiled_primal=None


class ContinuousRGBBackend:
    def __init__(self,near_plane=.1,eps2d=.3):
        if near_plane != .1 or eps2d != .3:
            raise ValueError('Continuous reference currently uses near=.1 and eps2d=.3')
        global _compiled_primal
        if _compiled_primal is None:
            _compiled_primal=torch.compile(_primal_projection,mode='default',dynamic=True)

    def render(self,primitives,camera):
        from evroot.renderer.cuda import _C
        from evroot.renderer.gsplat_primal_backend import GsplatPrimalOutput
        from evroot.renderer.tile_index import build_tile_index
        if not hasattr(_C,'composite_rgb_tiled'):
            raise RuntimeError('Rebuild CUDA extension: independent RGB compositor missing')
        if getattr(_C,'TILE_INDEX_ABI',None)!=5:
            raise RuntimeError('Rebuild CUDA extension: transmittance compositor ABI changed')
        from evroot.renderer.transmittance import transmittance_settings
        tail_policy,tail_epsilon=transmittance_settings()
        dtype=torch.float64 if os.environ.get('EVENTGS_RENDER_PRECISION')=='float64' else torch.float32
        asynchronous=os.environ.get('EVENTGS_ASYNC_TRANSFERS','0')=='1'
        smooth=os.environ.get('EVENTGS_SUPPORT_POLICY','stock')=='smooth'
        cutoff=float(os.environ.get('EVENTGS_ALPHA_EPS','1e-5')) if smooth else 1/255
        depth_meta=None
        active_sort=os.environ.get('EVENTGS_ACTIVE_DEPTH_SORT','0')=='1' and os.environ.get('EVENTGS_RENDER_PRECISION')=='mixed'
        if os.environ.get('EVENTGS_RENDER_PRECISION')=='mixed':
            from evroot.renderer.gsplat_style_tangent import stable_depth_order
            depth_meta=stable_depth_order(primitives,camera,'cuda',sort=not active_sort)
        primitives=type(primitives)(**{k:v.to(device='cuda',dtype=dtype,non_blocking=asynchronous) if v.is_floating_point()
            else v.cuda(non_blocking=asynchronous) for k,v in vars(primitives).items()})
        camera=replace(camera,intrinsics=camera.intrinsics.to(device='cuda',dtype=dtype,non_blocking=asynchronous),
            world_to_camera=camera.world_to_camera.to(device='cuda',dtype=dtype,non_blocking=asynchronous))
        if os.environ.get('EVENTGS_FUSED_PROJECT','0')=='1':
            from evroot.renderer.fused_projection import project_gaussians_fused
            p=project_gaussians_fused(primitives,None,camera,None,primal_only=True,
                support_alpha_epsilon=cutoff if smooth else None,sort_depth=depth_meta is None)
        else:p=_compiled_primal(primitives,camera,cutoff if smooth else None,
            os.environ.get('EVENTGS_PROJECTION_IMPL','matmul')=='elementwise',depth_meta is None)
        q=p['Q']
        if depth_meta is not None:p['Z'],p['order']=depth_meta
        if active_sort:
            from evroot.renderer.gsplat_style_tangent import active_depth_order
            p['order']=active_depth_order(p,p['Z'],camera.height,camera.width)
        data=torch.stack([p['u'],p['v'],q[:,0,0],q[:,0,1],q[:,1,1],
            *p['rgb'].unbind(-1),p['opac'].reshape(-1)],-1)[p['order']].contiguous()
        index,_=build_tile_index(p,camera.height,camera.width,16)
        rgb,alpha=_C.composite_rgb_tiled(data,index.offsets,index.indices,camera.height,camera.width,cutoff,smooth,
            tail_policy,tail_epsilon)
        return GsplatPrimalOutput(rgb,alpha,{
            'precision':os.environ.get('EVENTGS_RENDER_PRECISION','stock'),
            'support_policy':'smooth' if smooth else 'stock',
            'transmittance_policy':os.environ.get('EVENTGS_TRANSMITTANCE_POLICY','stock'),
            'transmittance_epsilon':tail_epsilon,
            'alpha_epsilon':cutoff, 'temporal_model':'none','tangents':False})
