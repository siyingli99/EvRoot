from dataclasses import replace
import pytest
import torch


def test_active_depth_sort_preserves_identity_and_stable_ties():
    from evroot.renderer.gsplat_style_tangent import active_depth_order
    p=dict(u=torch.tensor([8.,8.,1000.,8.,8.]),v=torch.tensor([8.]*5),radius=torch.ones(5),
        valid=torch.tensor([True,True,True,False,True]))
    depth=torch.tensor([2.,1.,.1,.01,1.],dtype=torch.float64)
    assert active_depth_order(p,depth,16,16).tolist()==[1,4,0]


@pytest.mark.parametrize('asynchronous',['0','1'])
def test_active_sort_keeps_scalar_jvp_visibility_and_independent_rgb_exact(monkeypatch,asynchronous):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from evroot.adapters.scene_adapter import make_synthetic_actor_scene
    from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer
    from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION','mixed');monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    monkeypatch.setenv('EVENTGS_FUSED_PROJECT','1')
    monkeypatch.setenv('EVENTGS_ASYNC_TRANSFERS',asynchronous)
    scene=make_synthetic_actor_scene(width=32,height=24,duration=.05)
    p,dp,c,dc=scene.sample_with_tangent(.024)
    # Keep original IDs despite offscreen primitives and exact depth ties.
    means=p.means3d.clone();means[::3,0]+=1000.;p=replace(p,means3d=means)
    scalar=[];rgb=[]
    for policy in ('0','1'):
        monkeypatch.setenv('EVENTGS_ACTIVE_DEPTH_SORT',policy)
        renderer=CudaTangentRasterizer(compile_projection=False,tile_size=8)
        scalar.append(renderer(p,dp,c,dc));rgb.append(GsplatPrimalBackend(require_cuda=True).render(p,c))
    for key in ('log_luminance','dlog_luminance_dt','alpha','dalpha_dt','contributor_count',
                'dominant_contributor','visibility_signature','potential_contributor_count'):
        assert torch.equal(getattr(scalar[0],key),getattr(scalar[1],key)),key
    assert torch.equal(rgb[0].rgb,rgb[1].rgb)
