from dataclasses import replace
import pytest
import torch
from evroot.adapters.actor_trajectory import static_background_tangents
from evroot.adapters.camera_trajectory import CameraTrajectory,SE3Trajectory
from evroot.renderer.render_types import GaussianPrimitives,CameraState,CameraTangent
from evroot.renderer.gsplat_style_tangent import project_with_tangents_gsplat_style


def setup():
    p=GaussianPrimitives(torch.tensor([[.8,0.,4.]],dtype=torch.float64),
        torch.tensor([[.2,.1,2.]],dtype=torch.float64),torch.tensor([[1.,0,0,0.]],dtype=torch.float64),
        torch.full((1,1),.8,dtype=torch.float64),torch.ones(1,1,3,dtype=torch.float64),torch.tensor([-1]))
    camera=CameraState(0.,1280,720,torch.tensor([[1032.,0,640.],[0,1032.,360.],[0,0,1.]],dtype=torch.float64),
        torch.eye(4,dtype=torch.float64))
    K=camera.intrinsics.clone();K[0,2]-=608;K[1,2]-=336
    crop=replace(camera,width=64,height=48,intrinsics=K,projection_window=(1280,720,608,336))
    D=torch.zeros(4,4,dtype=torch.float64);D[0,3]=-.4
    return p,camera,crop,CameraTangent(D)


def test_native_crop_keeps_full_sensor_covariance_and_tangent():
    p,camera,crop,d=setup();zero=static_background_tangents(p)
    project=lambda c:project_with_tangents_gsplat_style(p,zero,c,d,near_plane=.1,support_alpha_epsilon=1e-5)
    full,roi=project(camera),project(crop)
    assert torch.equal(roi['u']+608,full['u']) and torch.equal(roi['v']+336,full['v'])
    for key in ('Q','Q_dt','u_dt','v_dt','radius','order'):
        assert torch.equal(full[key],roi[key]),key
    # The former crop silently narrowed the covariance FOV, by >4x here.
    legacy=project(replace(crop,projection_window=None))
    assert float(legacy['Q'][0,0,0]/roi['Q'][0,0,0])>4.


@pytest.mark.parametrize('precision',['mixed','float64'])
def test_native_crop_rgb_and_scalar_equal_full_sensor_pixels(monkeypatch,precision):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer
    from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend
    from evroot.evaluation.dense_frame_oracle import rgb_to_log_luminance
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION',precision)
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    monkeypatch.setenv('EVENTGS_PROJECTION_IMPL','elementwise')
    p,camera,crop,d=setup();zero=static_background_tangents(p)
    render=CudaTangentRasterizer(require_cuda=True,compile_projection=False,raster_mode='tiled',tile_size=8)
    full,roi=render(p,zero,camera,d),render(p,zero,crop,d)
    for key in ('log_luminance','dlog_luminance_dt','alpha','dalpha_dt'):
        assert torch.equal(getattr(full,key)[336:384,608:672],getattr(roi,key)),key
    rgb_renderer=GsplatPrimalBackend(require_cuda=True)
    full_rgb=rgb_renderer.render(p,camera).rgb
    roi_rgb=rgb_renderer.render(p,crop).rgb
    # The full suite can reach Dynamo's graph limit and use an eager fallback
    # for one view. FMA scheduling then differs by FP64 rounding, not by rays.
    assert torch.allclose(full_rgb[336:384,608:672],roi_rgb,atol=1e-12,rtol=1e-12)
    assert torch.allclose(rgb_to_log_luminance(roi_rgb),roi.log_luminance,atol=2e-6,rtol=1e-6)


def test_nested_native_crop_retains_original_projection_window():
    _,camera,_,_=setup()
    trajectory=CameraTrajectory(SE3Trajectory(torch.tensor([0.,1.]),torch.zeros(2,3),
        torch.tensor([[1.,0,0,0.],[1.,0,0,0.]])),camera.intrinsics,1280,720)
    nested=trajectory.crop(592,320,96,80).crop(16,16,64,48)
    direct=trajectory.crop(608,336,64,48)
    assert nested.projection_window==direct.projection_window==(1280,720,608,336)
    assert torch.equal(nested.intrinsics,direct.intrinsics)
    assert nested.sample_with_tangent(.5)[0].projection_window==nested.projection_window
