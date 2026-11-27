"""Training-image detail seeds lifted onto the current Gaussian depth surface."""
from __future__ import annotations
import torch
from evroot.adapters.camera_trajectory import rotmat_to_quat
from evroot.renderer.render_types import GaussianPrimitives


def depth_surface_seeds(depth,image,alpha,camera,*,stride=1,sigma_pixels=.5,
                        opacity=.1,sh_count=16,max_depth=100.):
    """Return ordinary 3D Gaussians, never a screen-space inference texture.

    The caller must supply a registered TRAINING image only. The existing
    scene supplies expected depth; low-coverage/invalid rays are not seeded.
    Pixel centers, cropped intrinsics and a camera-aligned thin covariance
    preserve the training view under a rotated/translated camera.
    """
    if stride<1 or sigma_pixels<=0 or not 0<opacity<1 or sh_count<1 or max_depth<=.1:
        raise ValueError('Invalid detail seed settings')
    if depth.ndim!=2 or image.shape!=(*depth.shape,3) or alpha.shape!=depth.shape:
        raise ValueError('Expected aligned HxW depth/coverage and HxWx3 training RGB')
    H,W=depth.shape
    if (H,W)!=(camera.height,camera.width):raise ValueError('Seed image does not match its calibrated crop')
    yy,xx=torch.meshgrid(torch.arange(0,H,stride,device=depth.device),
                         torch.arange(0,W,stride,device=depth.device),indexing='ij')
    yy=yy.reshape(-1);xx=xx.reshape(-1);z=depth[yy,xx]
    valid=torch.isfinite(z)&(z>.1)&(z<max_depth)&(alpha[yy,xx]>.5)
    yy,xx,z=yy[valid],xx[valid],z[valid]
    K=camera.intrinsics.to(depth);c2w=torch.linalg.inv(camera.world_to_camera.to(depth))
    points=torch.stack(((xx.to(depth.dtype)+.5-K[0,2])*z/K[0,0],
                        (yy.to(depth.dtype)+.5-K[1,2])*z/K[1,1],z),dim=-1)
    means=points@c2w[:3,:3].T+c2w[:3,3]
    sx=z/K[0,0]*sigma_pixels;sy=z/K[1,1]*sigma_pixels
    scales=torch.stack((sx,sy,.05*torch.minimum(sx,sy)),dim=-1)
    rotations=rotmat_to_quat(c2w[:3,:3]).expand(len(z),4).contiguous()
    sh=depth.new_zeros((len(z),sh_count,3));sh[:,0]=(image[yy,xx]-.5)/.28209479177387814
    return GaussianPrimitives(means,scales,rotations,depth.new_full((len(z),1),opacity),sh,
        torch.full((len(z),),-1,device=depth.device,dtype=torch.int64))
