"""Single-launch Gaussian projection, with a derivative-free RGB specialization."""
from __future__ import annotations
import math
import torch


def project_gaussians_fused(primitives,tangents,camera,camera_tangent,*,near_plane=.1,
                            far_plane=1e10,eps2d=.3,support_alpha_epsilon=None,
                            sort_depth=True,primal_only=False):
    from evroot.renderer.cuda import _C
    if _C is None or not hasattr(_C,'project_gaussians_cuda'):
        raise RuntimeError('Rebuild evroot CUDA extension: fused projection kernel is missing')
    if not primitives.means3d.is_cuda:raise ValueError('Fused projection requires CUDA tensors')
    arrays=[getattr(primitives,key).contiguous() for key in
            ('means3d','scales','rotations','opacity','sh_coeffs')]
    if primal_only:
        empty=arrays[0].new_empty(0);arrays.extend([empty]*5)
        camera_dt=empty
    else:
        arrays.extend(getattr(tangents,key).contiguous() for key in
            ('means3d_dt','scales_dt','rotations_dt','opacity_dt','sh_coeffs_dt'))
        camera_dt=camera_tangent.d_world_to_camera_dt.contiguous()
    arrays.extend([camera.world_to_camera.contiguous(),camera_dt,camera.intrinsics.contiguous()])
    native_W,native_H,ox,oy=camera.projection_window or (camera.width,camera.height,0,0)
    factor=3. if support_alpha_epsilon is None else math.sqrt(-2*math.log(support_alpha_epsilon))
    packed,valid,bounds=_C.project_gaussians_cuda(arrays,camera.height,camera.width,native_H,native_W,
        ox,oy,near_plane,far_plane,eps2d,factor,not primal_only)
    n=len(packed)
    return dict(u=packed[:,0],v=packed[:,1],u_dt=packed[:,2],v_dt=packed[:,3],
        Q=packed[:,20:24].reshape(n,2,2),Q_dt=packed[:,24:28].reshape(n,2,2),
        y=packed[:,10],y_dt=packed[:,11],rgb=packed[:,14:17],
        opac=packed[:,12],opac_dt=packed[:,13],Z=packed[:,17],radius=packed[:,18],
        valid=valid,order=torch.argsort(packed[:,17]) if sort_depth else None,
        packed_projection=packed[:,:14],projected_tile_bounds=bounds)
