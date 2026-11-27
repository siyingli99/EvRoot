import math
import pytest
import torch
from evroot.renderer.render_types import TangentRenderOutput
from evroot.time_models.event_time import EventTimeConfig,simulate_event_time


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('integrated',['0','1'])
def test_small_visibility_step_is_refined_on_the_event_time_scale(device,integrated,monkeypatch):
    """A weak occlusion step far below C*signal_error_ratio can still move a
    crossing by J/|L'|. The time-consistent gate must localize it."""
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    monkeypatch.setenv('EVENTGS_GPU_INTERVAL_CONTROL',integrated)
    slope,J,ts,w=30.,3e-4,6.0e-3,2e-7
    def sig(x):
        x=max(-700.,min(700.,x));return 1/(1+math.exp(-x))
    def f(t):return slope*t-J*sig((t-ts)/w)
    def df(t):
        q=sig((t-ts)/w);return slope-J*q*(1-q)/w
    def render(t,*,tile_ids=None):
        value=torch.tensor([[f(t)]],device=device,dtype=torch.float64);z=torch.zeros_like(value)
        ids=torch.full_like(value,int(t>=ts),dtype=torch.int32)
        return TangentRenderOutput(value,torch.full_like(value,df(t)),z,z,ids,
            dominant_contributor=z.int(),visibility_signature=ids)
    # Exact crossing of the true signal (after the step), by bisection.
    lo,hi=ts+20*w,8e-3
    for _ in range(200):
        mid=.5*(lo+hi)
        if f(mid)<.2:lo=mid
        else:hi=mid
    truth=hi
    def run(gate):
        cfg=EventTimeConfig(base_dt=8e-3,min_dt=1e-7,max_subdivision_depth=17,time_error_tolerance=2e-6,
            visibility_bracket_dt=2e-6,zero_event_guard=True,visibility_time_gate=gate)
        events,_,diag=simulate_event_time(render,start_time=0.,end_time=8e-3,cfg=cfg)
        assert len(events)==1 and diag.n_quality_unresolved_pixels==0
        return float(events.t[0]),diag
    (old,dold),(new,dnew)=run(False),run(True)
    assert abs(new-truth)<=2e-6
    # The gate may only add refinement relative to the legacy signal-scale rule.
    assert dnew.n_queries>=dold.n_queries


def test_time_gate_is_off_by_default():
    assert EventTimeConfig().visibility_time_gate is False
