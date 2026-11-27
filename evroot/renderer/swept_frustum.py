"""Conservative static-Gaussian support over a piecewise rigid camera path.

Bounds camera-coordinate displacement by ||R(t)-R0||*||P-C0||+||C(t)-C0||.
The covariance radius uses an upper bound on the perspective Jacobian norm,
including gsplat's FOV clamp, eps2d, eigenvalue floor, ceil and tile expansion.
No sampled visibility or event score is used to discard a Gaussian.
"""
from __future__ import annotations
import math
import os
import torch


def static_swept_mask(primitives, trajectory, start, end, *, near=.1, eps2d=.3, max_mean_displacement=0.):
    if end <= start:raise ValueError('Swept interval must be positive')
    if not math.isfinite(max_mean_displacement) or max_mean_displacement < 0:
        raise ValueError('Mean displacement bound must be finite and nonnegative')
    knots=trajectory.se3_w2c.times
    times=[float(start)]+[float(t) for t in knots if start < float(t) < end]+[float(end)]
    views=torch.stack([trajectory.sample_with_tangent(t)[0].world_to_camera.double() for t in times])
    R=views[:,:3,:3]
    centers=-(R.transpose(1,2)@views[:,:3,3,None]).squeeze(-1)
    def angle(a,b):
        return torch.acos(((torch.diagonal(a@b.transpose(-1,-2),dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1))
    # Triangle bound covers SLERP interiors as well as all knots. Inflate for
    # normalized-quaternion and matrix arithmetic roundoff.
    theta=min(math.pi,float(angle(R[0],R).max()+angle(R[:-1],R[1:]).max())+1e-7)
    translation=float((centers-centers[0]).norm(dim=-1).max())+1e-7
    if trajectory.pose_space=='w2c':
        # The interpolated w2c translation is linear; its inverted center is
        # not. Bound the extra rotation of the original translation vector.
        translation=max(translation,2*math.sin(theta/2)*float(views[0,:3,3].norm())+
            float((views[:,:3,3]-views[0,:3,3]).norm(dim=-1).max())+1e-7)
    K=trajectory.intrinsics.double();fx,fy,cx,cy=(float(K[i,j]) for i,j in ((0,0),(1,1),(0,2),(1,2)))
    if fx <= 0 or fy <= 0:raise ValueError('Positive pinhole focal lengths required')
    W,H=trajectory.width,trajectory.height
    PW,PH,ox,oy=trajectory.projection_window or (W,H,0,0)
    limx=max(abs((PW-cx-ox)/fx+.15*PW/fx),abs((cx+ox)/fx+.15*PW/fx))
    limy=max(abs((PH-cy-oy)/fy+.15*PH/fy),abs((cy+oy)/fy+.15*PH/fy))
    jnorm=fx*fx*(1+limx*limx)+fy*fy*(1+limy*limy)
    masks=[]
    for means,scales in zip(primitives.means3d.split(100000),primitives.scales.split(100000)):
        relative=means.double()-centers[0]
        coordinates=relative@R[0].T
        error=2*math.sin(theta/2)*relative.norm(dim=-1)+translation+max_mean_displacement
        x,y,z=coordinates.unbind(-1);zmin=z-error;zmax=z+error
        uncertain=(zmin<=near)|(scales<=0).any(-1)|~torch.isfinite(coordinates).all(-1)
        safe_z=zmin.clamp_min(near)
        u=fx*x/z.clamp_min(near)+cx;v=fy*y/z.clamp_min(near)+cy
        du=fx*(error/safe_z+x.abs()*error/(safe_z*z.clamp_min(near)))
        dv=fy*(error/safe_z+y.abs()*error/(safe_z*z.clamp_min(near)))
        factor=math.sqrt(-2*math.log(float(os.environ.get('EVENTGS_ALPHA_EPS','1e-5')))) if os.environ.get('EVENTGS_SUPPORT_POLICY')=='smooth' else 3.
        radius=factor*torch.sqrt(scales.double().amax(-1).square()*jnorm/safe_z.square()+2*eps2d+.1)+1+16
        visible=(u+du+radius>=0)&(u-du-radius<=W)&(v+dv+radius>=0)&(v-dv-radius<=H)
        masks.append((uncertain|visible)&(zmax>near))
    return torch.cat(masks)


def static_swept_tile_bounds(primitives,trajectory,start,end,*,near=.1,eps2d=.3,max_mean_displacement=0.):
    """Conservative 16-pixel parent-tile rectangles over a rigid camera path.

    Uses the same world/camera displacement bound as static_swept_mask. The
    positive-alpha support is bounded by sqrt(2*lambda_max*log(opacity/epsilon)),
    retaining full-sensor FOV clamping. It need not include stock candidate
    tiles whose alpha is identically below the renderer cutoff. Uncertain
    near-plane splats cover the entire image. Actors are always included by
    the caller. This does not bound the heuristic first-order risk counter.
    """
    if end<start:raise ValueError('Swept bounds require end >= start')
    device=primitives.means3d.device
    if isinstance(max_mean_displacement,torch.Tensor) and max_mean_displacement.ndim:
        motion=max_mean_displacement.to(device=device,dtype=torch.float64)
        if motion.shape!=(len(primitives.means3d),) or not bool((torch.isfinite(motion)&(motion>=0)).all()):
            raise ValueError('Finite nonnegative displacement bound required for every Gaussian')
        motion_chunks=motion.split(100000)
    else:
        from itertools import repeat
        motion=float(max_mean_displacement)
        if not math.isfinite(motion) or motion<0:raise ValueError('Invalid mean displacement bound')
        motion_chunks=repeat(motion)
    knots=trajectory.se3_w2c.times
    times=[float(start)]+[float(t) for t in knots if start<float(t)<end]+[float(end)]
    views=torch.stack([trajectory.sample_with_tangent(t)[0].world_to_camera.double() for t in times])
    rotations=views[:,:3,:3]
    centers=-(rotations.transpose(1,2)@views[:,:3,3,None]).squeeze(-1)
    def angle(a,b):
        return torch.acos(((torch.diagonal(a@b.transpose(-1,-2),dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1))
    theta=min(math.pi,float(angle(rotations[0],rotations).max()+angle(rotations[:-1],rotations[1:]).max())+1e-7)
    translation=float((centers-centers[0]).norm(dim=-1).max())+1e-7
    if trajectory.pose_space=='w2c':
        translation=max(translation,2*math.sin(theta/2)*float(views[0,:3,3].norm())+
            float((views[:,:3,3]-views[0,:3,3]).norm(dim=-1).max())+1e-7)
    R=rotations[0].to(device);center=centers[0].to(device)
    K=trajectory.intrinsics.double();fx,fy,cx,cy=(float(K[i,j]) for i,j in ((0,0),(1,1),(0,2),(1,2)))
    W,H=int(trajectory.width),int(trajectory.height)
    nx,ny=(W+15)//16,(H+15)//16
    PW,PH,ox,oy=trajectory.projection_window or (W,H,0,0)
    limx=max(abs((PW-cx-ox)/fx+.15*PW/fx),abs((cx+ox)/fx+.15*PW/fx))
    limy=max(abs((PH-cy-oy)/fy+.15*PH/fy),abs((cy+oy)/fy+.15*PH/fy))
    jnorm=fx*fx*(1+limx*limx)+fy*fy*(1+limy*limy)
    cutoff=float(os.environ.get('EVENTGS_ALPHA_EPS','1e-5')) if os.environ.get('EVENTGS_SUPPORT_POLICY')=='smooth' else 1/255
    shader_dtype=torch.float64 if os.environ.get('EVENTGS_RENDER_PRECISION')=='float64' else torch.float32
    cutoff=float(torch.tensor(cutoff,dtype=shader_dtype))
    arithmetic_epsilon=torch.finfo(shader_dtype).eps
    center_scale=float(centers.norm(dim=-1).max())
    result=[]
    for means,scales,opacity,displacement in zip(primitives.means3d.split(100000),primitives.scales.split(100000),primitives.opacity.reshape(-1).split(100000),motion_chunks):
        relative=means.double()-center;coordinates=relative@R.T
        error=2*math.sin(theta/2)*relative.norm(dim=-1)+translation+displacement
        error=error+64*arithmetic_epsilon*(means.double().norm(dim=-1)+center_scale+1.)
        x,y,z=coordinates.unbind(-1);zmin=z-error;zmax=z+error
        uncertain=(zmin<=near)|(scales<=0).any(-1)|~torch.isfinite(coordinates).all(-1)|~torch.isfinite(opacity)
        safe_z=zmin.clamp_min(near);base_z=z.clamp_min(near)
        u=fx*x/base_z+cx;v=fy*y/base_z+cy
        du=fx*(error/safe_z+x.abs()*error/(safe_z*base_z))
        dv=fy*(error/safe_z+y.abs()*error/(safe_z*base_z))
        log_ratio=torch.log(opacity.double().clamp_min(cutoff)/cutoff)
        factor=torch.sqrt((2*(log_ratio+64*arithmetic_epsilon*log_ratio.abs().clamp_min(1))).clamp_min(0))
        covariance_bound=(scales.double().amax(-1).square()*jnorm/safe_z.square()+2*eps2d+.1)*(1+512*arithmetic_epsilon)
        # Ill-conditioned FP32 covariance inversions remain globally active.
        uncertain|=covariance_bound>eps2d/(256*arithmetic_epsilon)
        radius=factor*torch.sqrt(covariance_bound)+1
        bounds=torch.stack((torch.floor((u-du-radius)/16).clamp(0,nx),
            torch.floor((v-dv-radius)/16).clamp(0,ny),
            torch.ceil((u+du+radius)/16).clamp(0,nx),
            torch.ceil((v+dv+radius)/16).clamp(0,ny)),dim=-1).to(torch.int32)
        full=bounds.new_tensor([0,0,nx,ny]).expand_as(bounds)
        bounds=torch.where(uncertain[:,None],full,bounds)
        result.append(torch.where(((zmax>near)&~(opacity<cutoff))[:,None],bounds,torch.zeros_like(bounds)))
    return torch.cat(result) if result else torch.zeros((0,4),device=device,dtype=torch.int32)
