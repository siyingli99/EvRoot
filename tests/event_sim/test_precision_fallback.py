import pytest
import torch
from evroot.renderer.render_types import TangentRenderOutput
from evroot.sensor.event_state import EventState
from evroot.time_models.event_time import EventTimeConfig,simulate_event_time
from evroot.time_models.hermite import hermite_eval,hermite_eval_derivative


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('integrated',['0','1'])
def test_floor_precision_retry_preserves_sensor_memory_and_strict_acceptance(monkeypatch,device,integrated):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    monkeypatch.setenv('EVENTGS_GPU_INTERVAL_CONTROL',integrated)
    h=1.220703125e-7
    values=(-1.2607169151306152,-1.2607171535491943,-1.260720133781433)
    derivatives=(.4606633484363556,.4607526659965515,.45974576473236084)
    class Renderer:
        fixed=True
        def __call__(self,t,*,tile_ids=None):
            half=int(t>=h/2);s=(t-half*h/2)/(h/2)
            args=[torch.tensor([[v]],device=device,dtype=torch.float64) for v in
                (values[half],derivatives[half],values[half+1],derivatives[half+1])]
            L=hermite_eval(s,*args,h/2);D=hermite_eval_derivative(s,*args,h/2)/(h/2)
            z=torch.zeros_like(L)
            return TangentRenderOutput(L,D,z,z,z.int(),dominant_contributor=z.int(),visibility_signature=z.int())
        def render_precise(self,t,*,tile_ids=None):
            if not self.fixed:return self(t,tile_ids=tile_ids)
            L=torch.tensor([[-1.2607177167425823+.4603*t]],device=device,dtype=torch.float64)
            z=torch.zeros_like(L)
            return TangentRenderOutput(L,z+.4603,z,z,z.int(),dominant_contributor=z.int(),visibility_signature=z.int())
    renderer=Renderer()
    R=torch.tensor([[-1.4607155323028564]],device=device,dtype=torch.float64)
    state=EventState(R.clone(),torch.zeros_like(R),True)
    cfg=EventTimeConfig(base_dt=h,min_dt=h,zero_event_guard=True)
    with pytest.raises(RuntimeError,match='quality unresolved'):
        simulate_event_time(renderer,start_time=0,end_time=h,cfg=cfg,initial_state=state)
    cfg.precision_fallback=True
    events,result,diag=simulate_event_time(renderer,start_time=0,end_time=h,cfg=cfg,initial_state=state)
    assert len(events)==0 and torch.equal(result.reference_signal,R)
    assert torch.equal(result.last_event_time,state.last_event_time)
    assert diag.n_quality_unresolved_pixels==0 and diag.n_forced_by_error==0
    assert diag.n_precision_resolved_pixels==diag.n_precision_fallback_pixels==1
    assert diag.n_precision_queries==3 and diag.n_precision_fallback_intervals==1
    # Every reevaluation is billed, including endpoints already in the cache.
    assert diag.n_queries==6 and diag.endpoint_query_ffe==6
    assert sum(diag.query_ffe_by_time_bin)==5
    renderer.fixed=False
    with pytest.raises(RuntimeError,match='quality unresolved'):
        simulate_event_time(renderer,start_time=0,end_time=h,cfg=cfg,initial_state=state)


def test_precision_fallback_requires_explicit_renderer_support():
    with pytest.raises(ValueError,match='render_precise'):
        simulate_event_time(lambda t:None,start_time=0,end_time=.001,cfg=EventTimeConfig(precision_fallback=True))


def test_scene_precision_retry_uses_fp64_without_global_mode_or_primal_changes(monkeypatch):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.adapters.scene_adapter import make_synthetic_actor_scene
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION','mixed')
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    monkeypatch.setenv('EVENTGS_TRANSMITTANCE_POLICY','smooth')
    monkeypatch.setenv('EVENTGS_FUSED_PROJECT','1')
    scene=make_synthetic_actor_scene(width=32,height=24,duration=.05)
    session=SceneTangentRenderSession(scene,backend='analytic_fused_cuda',near_plane=.1,
        luminance_epsilon=1e-6,tile_size=8,compile_projection=False)
    initial=session(.024).log_luminance.clone()
    output=session.render_precise(.024)
    assert output.log_luminance.dtype==output.dlog_luminance_dt.dtype==torch.float64
    assert session._fused.precision=='mixed' and session._precise_session._fused.precision=='float64'
    assert torch.equal(session(.024).log_luminance,initial)
    assert float((output.log_luminance-initial).abs().max())<2e-4
