import numpy as np
import pytest
import torch


def make_scene():
    from evroot.adapters.camera_trajectory import CameraTrajectory,SE3Trajectory
    from evroot.adapters.static_gsplat_scene import StaticGsplatSceneAdapter
    from evroot.renderer.render_types import GaussianPrimitives
    generator=torch.Generator().manual_seed(205)
    means=torch.rand(400,3,generator=generator,dtype=torch.float64)
    means=means*torch.tensor([60.,40.,40.])+torch.tensor([-30.,-20.,3.])
    primitive=GaussianPrimitives(means,torch.rand(400,3,generator=generator)*.1+.01,
        torch.tensor([[1.,0.,0.,0.]]).expand(400,-1),torch.full((400,1),.8),
        torch.rand(400,1,3,generator=generator),torch.full((400,),-1))
    primitive.object_ids[-1]=7  # Always-included actor partition.
    from dataclasses import replace
    primitive=replace(primitive,**{key:value.double() if value.is_floating_point() else value
        for key,value in vars(primitive).items()})
    path=CameraTrajectory(SE3Trajectory(torch.tensor([0.,.5,1.]),
        torch.tensor([[0.,0.,0.],[.5,.1,0.],[1.,-.1,0.]]),
        torch.tensor([[1.,0.,0.,0.],[.999,0.,.035,0.],[.998,0.,.06,0.]])),
        torch.tensor([[70.,0.,32.],[0.,70.,24.],[0.,0.,1.]]),64,48,pose_space='c2w')
    return StaticGsplatSceneAdapter(primitive,path)


def test_certified_rectangles_contain_all_positive_alpha_pixels(monkeypatch):
    from evroot.renderer.swept_frustum import static_swept_tile_bounds
    from evroot.renderer.gsplat_style_tangent import project_with_tangents_gsplat_style
    scene=make_scene()
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    bounds=static_swept_tile_bounds(scene.primitives,scene.camera_traj,0.,1.)
    for timestamp in np.linspace(0.,1.,23):
        p,dp,c,dc=scene.sample_with_tangent(float(timestamp))
        projection=project_with_tangents_gsplat_style(p,dp,c,dc,near_plane=.1,support_alpha_epsilon=1e-5)
        yy,xx=torch.meshgrid(torch.arange(48,dtype=torch.float64)+.5,
            torch.arange(64,dtype=torch.float64)+.5,indexing='ij')
        dx=xx[None]-projection['u'][:,None,None];dy=yy[None]-projection['v'][:,None,None]
        Q=projection['Q']
        sigma=.5*(Q[:,0,0,None,None]*dx.square()+Q[:,1,1,None,None]*dy.square())+Q[:,0,1,None,None]*dx*dy
        positive=(p.opacity.reshape(-1,1,1)*torch.exp(-sigma)>=1e-5)&projection['valid'][:,None,None]
        identity,y,x=torch.where(positive)
        assert bool((bounds[identity,0]<=x//16).all() and (bounds[identity,2]>x//16).all())
        assert bool((bounds[identity,1]<=y//16).all() and (bounds[identity,3]>y//16).all())


@pytest.mark.parametrize('precision',['float64','mixed'])
def test_sparse_projection_preserves_signal_and_global_contributor_identity(monkeypatch,precision):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION',precision)
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    monkeypatch.setenv('EVENTGS_PROJECTION_IMPL','elementwise')
    monkeypatch.setenv('EVENTGS_SWEPT_CANDIDATES','1')
    scene=make_scene()
    kwargs=dict(backend='analytic_fused_cuda',near_plane=.1,luminance_epsilon=1e-6,
        tile_size=8,compile_projection=False,probe_horizon=.05)
    reference=SceneTangentRenderSession(scene,**kwargs)
    sparse=SceneTangentRenderSession(scene,time_range=(0.,1.),**kwargs)
    sparse._candidate_index.min_gaussians=0
    tiles=torch.tensor([0,10,35],device='cuda')
    for timestamp in (.001,.031,.05,.74,.999):
        expected=reference(timestamp,tile_ids=tiles);actual=sparse(timestamp,tile_ids=tiles)
        for name in ('log_luminance','dlog_luminance_dt','alpha','dalpha_dt'):
            tolerance=2e-5 if precision=='mixed' else 1e-10
            assert torch.allclose(getattr(actual,name),getattr(expected,name),atol=tolerance,rtol=1e-6),name
        for name in ('contributor_count','dominant_contributor','visibility_signature'):
            assert torch.equal(getattr(actual,name),getattr(expected,name)),name
        assert bool((actual.potential_contributor_count>=expected.potential_contributor_count).all())
    index=sparse._candidate_index
    assert index.projected_gaussians<index.full_gaussians
    assert len(index.cache)<=index.max_bands


def test_selection_cache_reuses_only_the_same_spacetime_support(monkeypatch):
    from evroot.renderer.swept_candidate_index import SweptCandidateIndex
    scene=make_scene();monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    index=SweptCandidateIndex(scene,0.,1.,.1,min_gaussians=0,max_selection_bytes=4096)
    tiles=torch.tensor([0,1,2]);key=(0,1,2)
    a=index.select(scene.primitives,.01,tiles,8,tile_key=key)
    b=index.select(scene.primitives,.05,tiles,8,tile_key=key)
    assert a.data_ptr()==b.data_ptr() and index.selection_cache_hits==1
    later=index.select(scene.primitives,.15,tiles,8,tile_key=key)
    fresh=SweptCandidateIndex(scene,0.,1.,.1,min_gaussians=0).select(scene.primitives,.15,tiles,8)
    assert torch.equal(later,fresh) and index.selection_cache_hits==1
    assert sum(v.numel()*v.element_size() for v in index.selections.values())<=4096


def test_large_footprints_are_filtered_only_by_their_certified_request_box(monkeypatch):
    import evroot.renderer.swept_candidate_index as module
    from dataclasses import replace
    scene=make_scene();scene.camera_traj=replace(scene.camera_traj,width=1280,height=720)
    def rectangles(primitive,*args,**kwargs):
        bounds=torch.zeros(len(primitive.means3d),4,dtype=torch.int32)
        bounds[0]=torch.tensor([0,0,20,20])
        bounds[1]=torch.tensor([40,20,80,45])
        return bounds
    monkeypatch.setattr(module,'static_swept_tile_bounds',rectangles)
    monkeypatch.setenv('EVENTGS_FILTER_LARGE_CANDIDATES','1')
    index=module.SweptCandidateIndex(scene,0.,1.,.1,min_gaussians=0)
    ids=index.select(scene.primitives,.01,torch.tensor([60*160+120]),8)
    assert 0 not in ids and 1 in ids and 399 in ids


@pytest.mark.parametrize('precision',['mixed','float64'])
def test_linear_temporal_candidates_preserve_scalar_derivative_and_global_ids(monkeypatch,precision):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.adapters.temporal_gsplat_scene import TemporalGsplatSceneAdapter
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    base=make_scene();base.primitives.object_ids.fill_(-1)
    velocity=torch.zeros_like(base.primitives.means3d);velocity[:,0]=.2;velocity[:,1]=-.1
    scene=TemporalGsplatSceneAdapter(base.primitives,base.camera_traj,velocity,
        torch.full_like(velocity,.03),dict(valid_time_range=[0.,1.],reference_time=.5,
        event_roi=[0,0,64,48],event_intrinsics=base.camera_traj.intrinsics.tolist()))
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION',precision)
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    monkeypatch.setenv('EVENTGS_PROJECTION_IMPL','elementwise')
    monkeypatch.setenv('EVENTGS_SWEPT_CANDIDATES','1')
    kwargs=dict(backend='analytic_fused_cuda',near_plane=.1,luminance_epsilon=1e-6,
        tile_size=8,compile_projection=False,probe_horizon=.1)
    reference=SceneTangentRenderSession(scene,**kwargs)
    sparse=SceneTangentRenderSession(scene,time_range=(0.,1.),**kwargs)
    sparse._candidate_index.min_gaussians=0
    tiles=torch.tensor([0,10,35],device='cuda')
    for timestamp in (.001,.031,.25,.51,.999):
        full=reference(timestamp,tile_ids=tiles);actual=sparse(timestamp,tile_ids=tiles)
        for name in ('log_luminance','dlog_luminance_dt','alpha','dalpha_dt'):
            tolerance=2e-5 if precision=='mixed' else 1e-10
            assert torch.allclose(getattr(full,name),getattr(actual,name),atol=tolerance,rtol=1e-6),name
        for name in ('contributor_count','dominant_contributor','visibility_signature'):
            assert torch.equal(getattr(full,name),getattr(actual,name)),name
        assert bool((actual.potential_contributor_count>=full.potential_contributor_count).all())
    assert sparse._candidate_index.projected_gaussians<sparse._candidate_index.full_gaussians
