import numpy as np
import pytest
import torch
from evroot.sensor.event_state import EventBatch, EventState


@pytest.mark.parametrize('mode', ['ego_actor','ego_only','actor_only'])
@pytest.mark.parametrize('entry',['production','validator'])
def test_production_full_scope_keeps_every_actor_without_gate_files(monkeypatch,tmp_path,mode,entry):
    from types import SimpleNamespace
    from experiments.scripts.run_inference import pandaset_scene
    from evroot.adapters.pandaset_scene import PandasetSceneAdapter
    from evroot.adapters.gaussian_subset import GaussianSubset
    class Scene:
        bank=SimpleNamespace(rigid_point_ids=torch.tensor([3,9,3]))
        selected_actor_ids=[3]
        def with_subset(self,subset):self.subset=subset;return self
        def with_counterfactual(self,**kwargs):self.frozen=kwargs;return self
    scene=Scene()
    monkeypatch.setattr(PandasetSceneAdapter,'from_checkpoint',lambda *a,**k:scene)
    def fail_gate(*a,**k):raise AssertionError('Full checkpoint must not require a gate subset')
    monkeypatch.setattr(GaussianSubset,'load',fail_gate)
    args=SimpleNamespace(asset_root=tmp_path,scene='032',width=32,height=24,
        start=1.,duration=.02,scope='checkpoint_full',mode=mode)
    if entry=='production':
        result=pandaset_scene(args)
    else:
        from experiments.scripts.validate_inference import build_scene
        result=build_scene(tmp_path,'032',mode,1.,.02,32,24,full_scene=True)
        assert result.interpolate_actor_visibility and result.extrapolate_invalid_actor_poses
    assert result.selected_actor_ids is None
    assert {(u.node_id,u.local_index) for u in result.subset.uids} == {('3',0),('9',1),('3',2)}
    assert result.subset.metadata['include_all_background'] is (mode!='actor_only')
    if mode=='actor_only':assert result.frozen['freeze_camera_at']==1.
    if mode=='ego_only':assert result.frozen['freeze_actors_at']==1.


def test_v2ce_official_sampler_handles_empty_windows_after_debug_guard():
    import importlib.util
    from pathlib import Path
    from experiments.scripts.run_v2ce_entry import guard_empty_debug_reductions
    path=Path(__file__).resolve().parents[2]/'third_party/V2CE-Toolbox/scripts/LDATI.py'
    if not path.is_file():pytest.skip('Optional pinned V2CE source is absent')
    spec=importlib.util.spec_from_file_location('v2ce_empty_sampler_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    guard_empty_debug_reductions(module)
    result=module.sample_voxel_statistical(torch.zeros(2,2,10,4,4))
    assert len(result)==2
    assert all(value.size==0 for value in result)


@pytest.mark.parametrize('start',[0.,17.070893,234.188251])
def test_dense_grid_has_one_end_point_even_at_large_absolute_times(start):
    from evroot.evaluation.time_grid import regular_time_grid
    times=regular_time_grid(start,start+.06,.00025)
    assert len(times)==241
    assert (np.diff(np.rint((times-times[0])*1e9).astype(np.int64))>0).all()
    assert times[0]==start and times[-1]==start+.06
    assert np.allclose(np.diff(times),.00025,atol=1e-13,rtol=0)


def test_nested_reference_grids_can_falsely_agree_on_an_aliased_pulse():
    from evroot.evaluation.time_grid import shifted_time_grid
    from evroot.evaluation.dense_frame_oracle import events_from_log_sequence
    def generate(step,phase):
        times=shifted_time_grid(0.,.001,step,phase)
        values=torch.from_numpy((np.abs(times-.0005)<1e-6).astype(np.float64)*.4).reshape(-1,1,1)
        return events_from_log_sequence(values,times)
    coarse=generate(.0001,0.);nested=generate(.00005,0.);shifted=generate(.0001,.5)
    assert len(coarse)==len(nested)==4
    assert len(shifted)==0  # Nested event-count convergence alone is insufficient.


@pytest.mark.parametrize('start',[0.,234.188251])
def test_shifted_reference_preserves_endpoints_and_linear_crossings(start):
    from evroot.evaluation.time_grid import shifted_time_grid
    from evroot.evaluation.dense_frame_oracle import events_from_log_sequence
    times=shifted_time_grid(start,start+.002,.00025,.5)
    assert times[0]==start and times[-1]==start+.002 and (np.diff(times)>0).all()
    events=events_from_log_sequence(torch.from_numpy((times-start)*1000).reshape(-1,1,1),times)
    assert len(events)==10
    assert torch.allclose(events.t,torch.arange(1,11,dtype=torch.float64)*.0002+start,atol=1e-10,rtol=0)


@pytest.mark.parametrize('sign',[-1,1])
def test_dense_reference_state_does_not_accumulate_float32_threshold_drift(sign):
    from evroot.evaluation.dense_frame_oracle import events_from_log_sequence
    events=events_from_log_sequence(torch.tensor([0.,sign*100.]).reshape(2,1,1),[0.,1.])
    assert len(events)==500
    assert bool((events.p==sign).all())
    assert torch.allclose(events.t,torch.arange(1,501,dtype=torch.float64)/500,atol=1e-12,rtol=0)


def test_dense_reference_capacity_and_invalid_timestamps_fail_explicitly():
    from evroot.evaluation.dense_frame_oracle import events_from_log_sequence
    signals=torch.tensor([0.,1.]).reshape(2,1,1)
    assert len(events_from_log_sequence(signals,[0.,1.],max_events_per_pixel=5))==5
    with pytest.raises(RuntimeError,match='capacity'):
        events_from_log_sequence(signals,[0.,1.],max_events_per_pixel=4)
    with pytest.raises(ValueError,match='strictly increasing'):
        events_from_log_sequence(signals,[1.,1.])


def test_primal_parameter_cache_updates_actors_and_retains_mixed_precision(monkeypatch):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION','mixed')
    from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
    from evroot.renderer.render_types import GaussianPrimitives
    from evroot.adapters.actor_trajectory import static_background_tangents
    class Scene:
        static_gaussian_attributes=True
        interpolate_actor_visibility=True
        def sample_parts_with_tangent(self,t):
            parts=[]
            for object_id,x,opacity in ((-1,10000.000123,1.),(1,1.+t,.8-.2*t)):
                p=GaussianPrimitives(torch.tensor([[x,0.,10.]],dtype=torch.float64),
                    torch.ones(1,3),torch.tensor([[1.,0.,0.,0.]]),
                    torch.tensor([[opacity]]),torch.ones(1,1,3),torch.tensor([object_id]))
                parts.append((p,static_background_tangents(p)))
            return parts,None,None
    scene=Scene();session=ScenePrimalRenderSession(scene,None)
    session.sample(0.)
    actual,_=session.sample(.25)
    expected=scene.sample_parts_with_tangent(.25)[0]
    for key,value in vars(actual).items():
        target=torch.cat([getattr(p,key) for p,_ in expected]).to(value)
        assert torch.equal(value,target),key
    assert actual.means3d.dtype==torch.float64
    assert abs(float(actual.means3d[0,0])-10000.000123)<1e-9


def test_temporal_scene_device_transfer_preserves_trajectory_and_values():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.adapters.temporal_gsplat_scene import TemporalGsplatSceneAdapter
    base=make_synthetic_moving_gaussian_scene(width=32,height=24)
    metadata=dict(valid_time_range=[0.,.05],reference_time=.025,event_roi=[0,0,32,24],
        event_intrinsics=base.camera_traj.intrinsics.tolist())
    cpu=TemporalGsplatSceneAdapter(base.primitives,base.camera_traj,torch.tensor([[.2,.1,-.01]]),
        torch.tensor([[.01,.02,.03]]),metadata)
    gpu=cpu.to_render_device('cuda')
    assert gpu.camera_traj is cpu.camera_traj
    for timestamp in (.001,.024,.049):
        a,da,_,_=cpu.sample_with_tangent(timestamp);b,db,_,_=gpu.sample_with_tangent(timestamp)
        for key,value in vars(a).items():
            assert torch.allclose(value.to(getattr(b,key)),getattr(b,key),atol=1e-12,rtol=0),key
        for key,value in vars(da).items():
            assert torch.allclose(value.to(getattr(db,key)),getattr(db,key),atol=1e-12,rtol=0),key


@pytest.mark.parametrize('shape',[(3,3,3),(2,3,2),(2,2,2),(4,4,1)])
def test_fused_small_matrix_products_preserve_broadcast_algebra(shape):
    from evroot.renderer.gsplat_style_tangent import _small_matmul
    m,k,n=shape
    generator=torch.Generator().manual_seed(227)
    a=torch.randn(11,m,k,generator=generator,dtype=torch.float64)
    b=torch.randn(k,n,generator=generator,dtype=torch.float64)
    assert torch.allclose(_small_matmul(a,b),a@b,atol=2e-15,rtol=2e-14)
    assert torch.allclose(_small_matmul(a[0],b.expand(11,-1,-1)),a[0]@b.expand(11,-1,-1),
        atol=2e-15,rtol=2e-14)


def test_elementwise_projection_matches_matrix_reference_and_time_derivative():
    from evroot.adapters.scene_adapter import make_synthetic_actor_scene
    from evroot.renderer.gsplat_style_tangent import project_with_tangents_gsplat_style
    scene=make_synthetic_actor_scene(width=32,height=24,duration=.05)
    def project(t,elementwise):
        p,dp,c,dc=scene.sample_with_tangent(t)
        from dataclasses import replace
        p=replace(p,**{k:v.double() if v.is_floating_point() else v for k,v in vars(p).items()})
        dp=replace(dp,**{k:v.double() for k,v in vars(dp).items()})
        return project_with_tangents_gsplat_style(p,dp,c,dc,near_plane=.1,
            support_alpha_epsilon=1e-5,elementwise_projection=elementwise)
    reference=project(.024,False);actual=project(.024,True)
    for key in reference:
        if reference[key].is_floating_point():
            assert torch.allclose(reference[key],actual[key],atol=1e-9,rtol=1e-10),key
        else:
            assert torch.equal(reference[key],actual[key]),key
    h=1e-6
    before,after=project(.024-h,True),project(.024+h,True)
    for key in ('u','v','Q','y','opac'):
        assert torch.allclose(actual[key+'_dt'],(after[key]-before[key])/(2*h),atol=2e-6,rtol=2e-5),key


def test_pose_interpolation_is_monotone_at_large_world_coordinates():
    from evroot.adapters.camera_trajectory import SE3Trajectory
    trajectory=SE3Trajectory(torch.tensor([0.,.1]),
        torch.tensor([[10000.,0.,0.],[10000.01,0.,0.]]),
        torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]]))
    positions=torch.stack([trajectory.sample(i*1e-6)[:3,3] for i in range(100)])[:,0]
    assert positions.dtype==torch.float64
    assert torch.all(positions[1:]>positions[:-1])
    for t in (.001, .02):
        value,tangent=trajectory.sample_with_tangent(t)
        difference=(trajectory.sample(t+1e-5)-trajectory.sample(t-1e-5))/(2e-5)
        assert torch.allclose(tangent,difference,atol=1e-7,rtol=1e-6)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_low_slope_crossing_uses_time_accuracy(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.time_models.gpu_hermite import solve_hermite_gpu
    a=torch.tensor([[.2-1e-8]],dtype=torch.float64,device=device)
    slope=torch.full_like(a,2e-8)
    state=EventState(torch.zeros_like(a),torch.zeros_like(a),True)
    result=solve_hermite_gpu(a,slope,a+slope,slope,state,0.,1.)
    assert len(result.events)==1
    assert abs(float(result.events.t[0])-.5)<1e-8


def test_isi_is_grouped_by_pixel_and_polarity():
    from evroot.evaluation.real_event_metrics import _pixel_isi
    ev=EventBatch(torch.tensor([0,1,0,0,1,0]),torch.zeros(6,dtype=torch.int32),
        torch.tensor([0.,1.,2.,3.,4.,7.],dtype=torch.float64),torch.tensor([1,1,-1,1,1,-1]))
    assert sorted(_pixel_isi(ev,2))==[3.,3.,5.]


def test_native_roi_does_not_merge_physical_pixel_states(tmp_path):
    import h5py
    from evroot.io.m3ed import read_events
    path=tmp_path/'events.h5'
    with h5py.File(path,'w') as f:
        b=f.create_group('/prophesee/left')
        for k,v in dict(x=[1,2,1,2],y=[1,1,2,2],t=[1,2,3,4],p=[0,1,0,1]).items():b[k]=v
        c=b.create_group('calib');c['intrinsics']=[2,2,2,2];c['resolution']=[4,4]
        c['distortion_coeffs']=[0,0,0,0];c['distortion_model']=np.bytes_('radtan')
    ev=read_events(path,0,5,origin_us=0,rectify=False,roi=(1,1,2,2))
    assert len(set(zip(ev.x.tolist(),ev.y.tolist())))==4


def test_double_cuda_matches_independent_torch_composite(monkeypatch):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION','float64')
    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer
    from evroot.renderer.gsplat_style_tangent import composite_luminance_tangent_torch
    scene=make_synthetic_moving_gaussian_scene(width=32,height=24,duration=.05,device='cpu')
    renderer=CudaTangentRasterizer(compile_projection=False,tile_size=8)
    prepared=renderer.prepare(*scene.sample_with_tangent(.02))
    actual=renderer.render_prepared(prepared)
    expected=composite_luminance_tangent_torch(prepared[0],H=24,W=32,eps=1e-6)
    assert actual.log_luminance.dtype==torch.float64
    assert torch.allclose(actual.log_luminance,expected.log_luminance,atol=1e-10,rtol=0)
    assert torch.allclose(actual.dlog_luminance_dt,expected.dlog_luminance_dt,atol=1e-7,rtol=1e-9)


@pytest.mark.parametrize('precision,policy', [('float64','stock'),('float64','smooth'),('stock','smooth'),('mixed','smooth')])
def test_independent_rgb_matches_scalar_signal(monkeypatch, precision, policy):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION',precision)
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY',policy)
    from evroot.adapters.scene_adapter import make_synthetic_actor_scene
    from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer
    from evroot.renderer.continuous_rgb import ContinuousRGBBackend
    scene=make_synthetic_actor_scene(width=32,height=24,duration=.05)
    renderer=CudaTangentRasterizer(compile_projection=False)
    primal=ContinuousRGBBackend()
    for t in (.001,.024,.049):
        primitives,tangents,camera,camera_tangent=scene.sample_with_tangent(t)
        scalar=renderer(primitives,tangents,camera,camera_tangent)
        rgb=primal.render(primitives,camera)
        y=.299*rgb.rgb[...,0]+.587*rgb.rgb[...,1]+.114*rgb.rgb[...,2]
        atol=2e-14 if precision=='float64' else 2e-7
        assert torch.allclose(scalar.luminance,y,atol=atol,rtol=1e-6)
        assert torch.allclose(scalar.alpha,rgb.alpha,atol=atol,rtol=1e-6)


def test_support_fade_is_continuous_with_correct_time_derivative(monkeypatch):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION','float64')
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    cutoff=1e-5
    monkeypatch.setenv('EVENTGS_ALPHA_EPS',str(cutoff))
    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer
    scene=make_synthetic_moving_gaussian_scene(width=1,height=1)
    primitives,tangents,camera,camera_tangent=scene.sample_with_tangent(0.)
    primitives.opacity=primitives.opacity.double()
    tangents.opacity_dt=torch.full_like(primitives.opacity,cutoff*.2)
    tangents.means3d_dt.zero_()
    renderer=CudaTangentRasterizer(compile_projection=False)
    def evaluate(alpha):
        primitives.opacity.fill_(alpha)
        return renderer(primitives,tangents,camera,camera_tangent)
    for alpha in (cutoff,1.25*cutoff,1.5*cutoff,1.75*cutoff,2*cutoff):
        value=evaluate(alpha)
        delta=1e-4
        numeric=(evaluate(alpha+cutoff*.2*delta).luminance-
                 evaluate(alpha-cutoff*.2*delta).luminance)/(2*delta)
        assert torch.allclose(value.dluminance_dt,numeric,atol=3e-10,rtol=1e-4)
    assert float(evaluate(cutoff).luminance)==0.
    assert float(evaluate(cutoff).dluminance_dt)==0.


def test_swept_support_contains_projection_at_intermediate_poses():
    from evroot.adapters.camera_trajectory import SE3Trajectory, CameraTrajectory
    from evroot.renderer.render_types import GaussianPrimitives, GaussianTangents
    from evroot.renderer.swept_frustum import static_swept_mask
    from evroot.renderer.gsplat_style_tangent import project_with_tangents_gsplat_style
    g=torch.Generator().manual_seed(71)
    means=torch.randn(200,3,generator=g,dtype=torch.float64)*10;means[:,2]+=15
    prim=GaussianPrimitives(means,torch.rand(200,3,generator=g,dtype=torch.float64)*.3,
        torch.tensor([1.,0.,0.,0.],dtype=torch.float64).expand(200,-1),
        torch.ones(200,1,dtype=torch.float64),torch.ones(200,1,3,dtype=torch.float64),torch.full((200,),-1))
    trajectory=CameraTrajectory(SE3Trajectory(torch.tensor([0.,.5,1.]),
        torch.tensor([[0.,0.,0.],[.4,0.,0.],[.4,.2,0.]]),
        torch.tensor([[1.,0.,0.,0.],[.999,0.,.04,0.],[.999,0.,0.,.04]])),
        torch.tensor([[100.,0.,32.],[0.,100.,24.],[0.,0.,1.]]),64,48,pose_space='c2w')
    mask=static_swept_mask(prim,trajectory,0,1)
    assert int(mask.sum())<200
    zero=GaussianTangents(**{k+'_dt':torch.zeros_like(getattr(prim,k)) for k in ('means3d','scales','rotations','opacity','sh_coeffs')})
    for t in np.linspace(0,1,17):
        camera,dt=trajectory.sample_with_tangent(float(t))
        p=project_with_tangents_gsplat_style(prim,zero,camera,dt,near_plane=.1)
        assert not bool((p['valid']&~mask).any())


def test_temporal_checkpoint_tangents_and_domain_are_consistent():
    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.adapters.temporal_gsplat_scene import TemporalGsplatSceneAdapter
    base=make_synthetic_moving_gaussian_scene(width=32,height=24)
    velocity=torch.tensor([[.2,.1,-.01]])
    radiance_velocity=torch.tensor([[.01,.02,.03]])
    metadata=dict(valid_time_range=[0.,.05],reference_time=.025,event_roi=[0,0,32,24],
        event_intrinsics=base.camera_traj.intrinsics.tolist())
    scene=TemporalGsplatSceneAdapter(base.primitives,base.camera_traj,velocity,radiance_velocity,metadata)
    a,tangent,_,_=scene.sample_with_tangent(.02)
    before=scene.sample_with_tangent(.02-1e-5)[0];after=scene.sample_with_tangent(.02+1e-5)[0]
    assert torch.allclose((after.means3d-before.means3d)/2e-5,tangent.means3d_dt.double(),atol=1e-10,rtol=0)
    assert torch.allclose((after.sh_coeffs-before.sh_coeffs)/2e-5,tangent.sh_coeffs_dt.double(),atol=1e-10,rtol=0)
    with pytest.raises(ValueError,match='outside its fitted clip'):
        scene.sample_with_tangent(.1)


def test_mixed_scene_buffer_preserves_depth_order_before_projection(monkeypatch):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION','mixed')
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    from dataclasses import replace
    from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
    from evroot.renderer.render_types import GaussianPrimitives,GaussianTangents
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    from evroot.renderer.continuous_rgb import ContinuousRGBBackend
    camera=make_synthetic_moving_gaussian_scene(width=16,height=16).camera_traj
    prim=GaussianPrimitives(torch.tensor([[0.,0.,10000.0002],[0.,0.,10000.0001]],dtype=torch.float64),
        torch.full((2,3),1000.),torch.tensor([[1.,0,0,0]]).expand(2,-1),torch.full((2,1),.9),
        torch.tensor([[[1.,0.,0.]],[[0.,1.,0.]]]),torch.zeros(2,dtype=torch.long))
    velocity=torch.tensor([[0.,0.,0.],[0.,0.,.01]],dtype=torch.float64)
    class PartsScene:
        static_gaussian_attributes=True
        def sample_parts_with_tangent(self,t):
            p=replace(prim,means3d=prim.means3d+velocity*t)
            tangent=GaussianTangents(velocity,*[torch.zeros_like(getattr(p,k)) for k in
                ('scales','rotations','opacity','sh_coeffs')])
            cam,dt=camera.sample_with_tangent(t)
            return [(p,tangent)],cam,dt
    scene=PartsScene();session=SceneTangentRenderSession(scene,backend='analytic_fused_cuda',near_plane=.1,luminance_epsilon=1e-6)
    rgb=ContinuousRGBBackend()
    for t in (0.,.02):
        out=session(t);parts,cam,_=scene.sample_parts_with_tangent(t)
        reference=rgb.render(parts[0][0],cam).rgb
        value=.299*reference[...,0]+.587*reference[...,1]+.114*reference[...,2]
        assert torch.allclose(out.luminance,value,atol=2e-7,rtol=1e-6)
