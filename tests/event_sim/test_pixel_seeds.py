import pytest
import torch
from evroot.renderer.render_types import CameraState
from evroot.training.pixel_seeds import depth_surface_seeds
from evroot.adapters.camera_trajectory import quat_to_rotmat


def test_seeded_gaussians_reproject_to_native_crop_pixel_centers_with_correct_covariance():
    # Rotated/translated camera, cropped principal point, non-square focal length.
    view=torch.tensor([[0.,-1.,0.,2.],[1.,0.,0.,-1.],[0.,0.,1.,.3],[0.,0.,0.,1.]],dtype=torch.float64)
    K=torch.tensor([[500.,0.,-20.],[0.,600.,15.],[0.,0.,1.]],dtype=torch.float64)
    camera=CameraState(0.,4,3,K,view)
    depth=torch.full((3,4),5.,dtype=torch.float64);rgb=torch.full((3,4,3),.25,dtype=torch.float64)
    seeds=depth_surface_seeds(depth,rgb,torch.ones_like(depth),camera,sh_count=4)
    cam=seeds.means3d@view[:3,:3].T+view[:3,3]
    uv=cam[:,:2]/cam[:,2:]*torch.tensor([500.,600.])+K[:2,2]
    yy,xx=torch.meshgrid(torch.arange(3),torch.arange(4),indexing='ij')
    assert torch.allclose(uv,torch.stack((xx.flatten(),yy.flatten()),-1).double()+.5,atol=1e-11)
    assert torch.allclose(quat_to_rotmat(seeds.rotations[0]),view[:3,:3].T,atol=1e-12)
    assert torch.allclose(seeds.sh_coeffs[:,0]*.28209479177387814+.5,torch.full((12,3),.25,dtype=torch.float64))
    assert torch.all(seeds.scales>0) and torch.all(seeds.opacity==.1)


def test_seeds_do_not_fill_unobserved_sky_or_invalid_depth_and_respect_stride():
    camera=CameraState(0.,3,2,torch.eye(3),torch.eye(4))
    depth=torch.tensor([[2.,float('nan'),200.],[3.,4.,0.]])
    alpha=torch.tensor([[1.,1.,1.],[1.,.3,1.]])
    seeds=depth_surface_seeds(depth,torch.zeros(2,3,3),alpha,camera)
    assert len(seeds.means3d)==2
    assert len(depth_surface_seeds(depth,torch.zeros(2,3,3),alpha,camera,stride=2).means3d)==1
    with pytest.raises(ValueError):depth_surface_seeds(depth,torch.zeros(2,3,3),alpha,camera,opacity=1.)
