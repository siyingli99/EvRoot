from dataclasses import replace
import pytest
import torch

from evroot.renderer.render_types import GaussianPrimitives,GaussianTangents,CameraState,CameraTangent
from evroot.renderer.fused_projection import project_gaussians_fused
from evroot.renderer.gsplat_style_tangent import project_with_tangents_gsplat_style


def inputs(dtype,coefficients,crop=False):
    generator=torch.Generator(device='cuda').manual_seed(615)
    def random(*shape):return torch.randn(*shape,device='cuda',dtype=dtype,generator=generator)
    n=97
    primitive=GaussianPrimitives(random(n,3)*torch.tensor([2.,1.,.4],device='cuda',dtype=dtype)+
        torch.tensor([0.,0.,4.],device='cuda',dtype=dtype),random(n,3).abs()*.1+.02,
        random(n,4),torch.full((n,1),.8,device='cuda',dtype=dtype),
        random(n,coefficients,3)*.1+(0.5 if coefficients==1 else 0.),
        torch.full((n,),-1,device='cuda'))
    tangent=GaussianTangents(random(n,3)*.2,random(n,3)*.01,random(n,4)*.03,
        random(n,1)*.02,random(n,coefficients,3)*.03)
    K=torch.tensor([[60.,0.,64.],[0.,61.,48.],[0.,0.,1.]],device='cuda',dtype=dtype)
    view=torch.eye(4,device='cuda',dtype=dtype);view[:3,3]=torch.tensor([.2,-.1,.3],device='cuda',dtype=dtype)
    derivative=torch.zeros_like(view);derivative[:3,:3]=torch.tensor([[0.,-.2,.1],[.2,0.,-.1],[-.1,.1,0.]],device='cuda',dtype=dtype)
    derivative[:3,3]=torch.tensor([.1,.02,-.04],device='cuda',dtype=dtype)
    camera=CameraState(.2,128,96,K,view)
    if crop:
        camera=replace(camera,width=80,height=64,intrinsics=K.clone(),projection_window=(128,96,16,16))
        camera.intrinsics[0,2]-=16;camera.intrinsics[1,2]-=16
    return primitive,tangent,camera,CameraTangent(derivative)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('coefficients',[1,4,9,16])
@pytest.mark.parametrize('crop',[False,True])
def test_fused_projection_preserves_gaussian_signal_and_analytic_tangents(dtype,coefficients,crop):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    p,dp,c,dc=inputs(dtype,coefficients,crop)
    expected=project_with_tangents_gsplat_style(p,dp,c,dc,near_plane=.1,
        support_alpha_epsilon=1e-5,elementwise_projection=True)
    actual=project_gaussians_fused(p,dp,c,dc,support_alpha_epsilon=1e-5)
    for key in expected:
        if expected[key].is_floating_point():
            assert torch.allclose(expected[key],actual[key],atol=2e-5 if dtype==torch.float32 else 1e-10,
                rtol=5e-5 if dtype==torch.float32 else 1e-10),key
        else:assert torch.equal(expected[key],actual[key]),key
    primal=project_gaussians_fused(p,None,c,None,primal_only=True,support_alpha_epsilon=1e-5)
    for key in ('u','v','Q','rgb','opac','Z','radius'):
        assert torch.allclose(primal[key],actual[key],atol=2e-6 if dtype==torch.float32 else 1e-12,
                              rtol=2e-6 if dtype==torch.float32 else 1e-12),key


def test_fused_projection_derivatives_match_independent_finite_differences():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    p,dp,c,dc=inputs(torch.float64,16,True)
    actual=project_gaussians_fused(p,dp,c,dc,support_alpha_epsilon=1e-5)
    def at(t):
        primitive=replace(p,**{key:getattr(p,key)+t*getattr(dp,key+'_dt') for key in
            ('means3d','scales','rotations','opacity','sh_coeffs')})
        camera=replace(c,world_to_camera=c.world_to_camera+t*dc.d_world_to_camera_dt)
        return project_with_tangents_gsplat_style(primitive,dp,camera,dc,near_plane=.1,
            support_alpha_epsilon=1e-5,elementwise_projection=True)
    h=1e-5;before,after=at(-h),at(h)
    for key in ('u','v','Q','y','opac'):
        derivative=(after[key]-before[key])/(2*h)
        assert torch.allclose(actual[key+'_dt'],derivative,atol=2e-6,rtol=2e-5),key


@pytest.mark.parametrize('precision',['mixed','float64'])
def test_fused_projection_preserves_composited_scalar_signal(monkeypatch,precision):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.adapters.scene_adapter import make_synthetic_actor_scene
    from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer
    scene=make_synthetic_actor_scene(width=32,height=24,duration=.05)
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION',precision)
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    monkeypatch.setenv('EVENTGS_PROJECTION_IMPL','elementwise')
    renderer=CudaTangentRasterizer(compile_projection=False,tile_size=8)
    for t in (.001,.024,.049):
        p,dp,c,dc=scene.sample_with_tangent(t)
        monkeypatch.setenv('EVENTGS_FUSED_PROJECT','0');expected=renderer(p,dp,c,dc)
        monkeypatch.setenv('EVENTGS_FUSED_PROJECT','1');actual=renderer(p,dp,c,dc)
        for key in ('log_luminance','dlog_luminance_dt','alpha','dalpha_dt'):
            a,b=getattr(expected,key),getattr(actual,key)
            if precision=='float64':assert torch.allclose(a,b,atol=1e-10,rtol=1e-10),key
            else:
                # Tail derivatives amplify a few FP32 projection ulps. Judge
                # them in signal units over the fixed 500us query scale,
                # rather than an arbitrary relative tolerance near zero.
                # Event-domain time/count gates are checked separately.
                scale=5e-4 if key in {'dlog_luminance_dt','dalpha_dt'} else 1.
                assert float((a-b).abs().max())*scale<5e-5,key
