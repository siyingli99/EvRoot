from types import SimpleNamespace
import pytest
import torch


def source_scene():
    from evroot.adapters.scene_adapter import make_synthetic_actor_scene
    from evroot.adapters.actor_trajectory import apply_rigid_world_tangent,merge_primitives,static_background_tangents
    from evroot.renderer.render_types import GaussianPrimitives
    camera=make_synthetic_actor_scene(width=32,height=24,duration=.05).camera_traj
    bank=SimpleNamespace(rigid_means_local=torch.tensor([[.1,.2,.3],[.2,.3,.4],[.3,.2,.1]]),
        rigid_quats_local=torch.tensor([[1.,0.,0.,0.]]).expand(3,-1),rigid_opacity=torch.full((3,1),.8),
        rigid_scales=torch.ones(3,3),rigid_rgb=torch.full((3,1,3),.6))
    background=GaussianPrimitives(torch.tensor([[10000.000123,0.,10.]],dtype=torch.float64),
        torch.ones(1,3),torch.tensor([[1.,0.,0.,0.]]),torch.ones(1,1),torch.ones(1,1,3),torch.tensor([-1]))
    class Base:
        subset=object();actors_enabled=True;interpolate_actor_visibility=True
        _actor_group_cache={3:(0,2),9:(1,)}
        def _camera_at(self,t):return self.camera_traj.sample_with_tangent(t)
        def _actor_pose_tangent(self,instance,t):
            theta=torch.tensor(t*instance,dtype=torch.float64);c,s=theta.cos(),theta.sin()
            T=torch.eye(4,dtype=torch.float64);D=torch.zeros_like(T)
            T[:2,:2]=torch.stack((torch.stack((c,-s)),torch.stack((s,c))))
            D[:2,:2]=instance*torch.stack((torch.stack((-s,-c)),torch.stack((c,-s))))
            T[:3,3]=torch.tensor([10000.+t,instance,10.],dtype=torch.float64);D[0,3]=1.
            return T,D
        def _actor_visibility_tangent(self,instance,t):return 1.-t*instance,-float(instance)
        def sample_parts_with_tangent(self,t):
            actors=[]
            for instance,ids in self._actor_group_cache.items():
                T,D=self._actor_pose_tangent(instance,t)
                p,d=apply_rigid_world_tangent(bank.rigid_means_local[list(ids)],bank.rigid_quats_local[list(ids)],
                    bank.rigid_scales[list(ids)],bank.rigid_opacity[list(ids)],bank.rigid_rgb[list(ids)],T,D,instance)
                v,vd=self._actor_visibility_tangent(instance,t)
                d.opacity_dt=p.opacity*vd;p.opacity=p.opacity*v
                actors.append((p,d))
            return [(background,static_background_tangents(background)),merge_primitives(actors)],*self._camera_at(t)
    source=Base();source.bank=bank;source.camera_traj=camera
    return source


@pytest.mark.parametrize('single_actor',[False,True,'one_gaussian'])
def test_resident_actor_parameters_tangents_and_background_match_cpu(single_actor):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.adapters.resident_pandaset_scene import ResidentPandasetScene
    source=source_scene();resident=ResidentPandasetScene(source)
    if single_actor:
        source._actor_group_cache={3:(0,)} if single_actor=='one_gaussian' else {3:(0,1,2)}
        resident=ResidentPandasetScene(source)
    previous=None
    for timestamp in (0.,.024,.049):
        a,camera,_=source.sample_parts_with_tangent(timestamp)
        b,gpu_camera,_=resident.sample_parts_with_tangent(timestamp)
        assert camera.world_to_camera.device.type=='cpu' and torch.equal(camera.world_to_camera,gpu_camera.world_to_camera)
        pointer=b[0][0].means3d.data_ptr()
        if previous is not None:assert pointer==previous
        previous=pointer
        for (pa,da),(pb,db) in zip(a,b):
            for name,v in vars(pa).items():
                target=getattr(pb,name).cpu()
                if v.is_floating_point():assert torch.allclose(v.double(),target.double(),atol=1e-7,rtol=1e-8),name
                else:assert torch.equal(v,target),name
            for name,v in vars(da).items():
                assert torch.allclose(v.double(),getattr(db,name).cpu().double(),atol=1e-7,rtol=1e-8),name


def test_resident_background_retains_supported_domain_and_crop():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.adapters.resident_pandaset_scene import ResidentPandasetScene
    class Supported:
        start=0.;end=.05
        def __init__(self,scene):self.scene=scene
        def __getattr__(self,name):return getattr(self.scene,name)
        def sample_parts_with_tangent(self,t):return self.scene.sample_parts_with_tangent(t)
    source=source_scene();resident=ResidentPandasetScene(Supported(source))
    with pytest.raises(ValueError,match='outside its conservative support'):
        resident.sample_parts_with_tangent(.06)


def test_rigid_motion_envelope_contains_intermediate_means_and_opacity(monkeypatch):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.adapters.resident_pandaset_scene import ResidentPandasetScene
    source=source_scene()
    source._actor_trajectory_cache={instance:SimpleNamespace(times=torch.tensor([0.,.025,.05]))
                                   for instance in source._actor_group_cache}
    source._actor_visibility_tangent=lambda instance,t:(t*10.,10.)
    resident=ResidentPandasetScene(source)
    anchor,bound=resident.swept_support_geometry(0.,.05)
    assert torch.equal(bound[:1],torch.zeros_like(bound[:1]))
    for t in torch.linspace(0.,.05,19,dtype=torch.float64):
        p,_,_,_=resident.sample_with_tangent(float(t))
        assert bool(((p.means3d-anchor.means3d).norm(dim=-1)<=bound+1e-8).all())
        assert bool((p.opacity<=anchor.opacity+1e-7).all())


@pytest.mark.parametrize('precision',['mixed','float64'])
def test_rigid_candidate_bounds_preserve_rendered_signal_during_visibility_fade(monkeypatch,precision):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.adapters.resident_pandaset_scene import ResidentPandasetScene
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    source=source_scene();source.bank.rigid_scales.fill_(.06)
    original=source._actor_pose_tangent
    def visible_pose(instance,t):
        pose,derivative=original(instance,t)
        pose[0,3]-=10000.;pose[1,3]=instance*.03;pose[2,3]=4.
        return pose,derivative
    source._actor_pose_tangent=visible_pose
    source._actor_visibility_tangent=lambda instance,t:(t*10.,10.)
    source._actor_trajectory_cache={instance:SimpleNamespace(times=torch.tensor([0.,.025,.05]))
                                   for instance in source._actor_group_cache}
    monkeypatch.setenv('EVENTGS_RIGID_CANDIDATES','1')
    monkeypatch.setenv('EVENTGS_SWEPT_CANDIDATES','1')
    monkeypatch.setenv('EVENTGS_SCENE_DEVICE','cuda')
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION',precision)
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    resident=ResidentPandasetScene(source)
    options=dict(backend='analytic_fused_cuda',near_plane=.1,luminance_epsilon=1e-6,
                 tile_size=8,compile_projection=False,probe_horizon=.03)
    reference=SceneTangentRenderSession(resident,**options)
    sparse=SceneTangentRenderSession(resident,time_range=(0.,.05),**options)
    sparse._candidate_index.min_gaussians=0
    tiles=torch.tensor([0,1,4,5,8,9],device='cuda')
    for t in (.001,.024,.026,.049):
        a=reference(t,tile_ids=tiles);b=sparse(t,tile_ids=tiles)
        for name in ('log_luminance','dlog_luminance_dt','alpha','dalpha_dt'):
            assert torch.allclose(getattr(a,name),getattr(b,name),atol=2e-5 if precision=='mixed' else 1e-10,rtol=1e-6),name
        for name in ('dominant_contributor','visibility_signature','contributor_count'):
            assert torch.equal(getattr(a,name),getattr(b,name)),name
        assert bool((b.potential_contributor_count>=a.potential_contributor_count).all())
    assert float(a.alpha.max())>0
