import numpy as np
import pytest
import torch
from evroot.renderer.render_types import TangentRenderOutput
from evroot.time_models.event_time import EventTimeConfig,simulate_event_time


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('integrated',['0','1'])
def test_empty_embedded_curves_do_not_miss_a_grazing_threshold_peak(device,integrated,monkeypatch):
    monkeypatch.setenv('EVENTGS_GPU_INTERVAL_CONTROL',integrated)
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    peak=.43;maximum=.20005;B=.1
    A=maximum/peak**2-B*(1-peak)*(-1+3*peak)
    D=-A*(1-2*peak)-2*B*peak*(1-peak)*(1-2*peak)
    def f(t):
        s=t/.004;return A*s*(1-s)+D*s+B*s*s*(1-s)**2
    def derivative(t):
        s=t/.004;return (A*(1-2*s)+D+2*B*s*(1-s)*(1-2*s))/.004
    def render(t,*,tile_ids=None):
        value=torch.tensor([[f(t)]],device=device,dtype=torch.float64);z=torch.zeros_like(value)
        return TangentRenderOutput(value,torch.full_like(value,derivative(t)),z,z,z.int(),
            dominant_contributor=z.int(),visibility_signature=z.int())
    def run(guard):return simulate_event_time(render,start_time=0,end_time=.004,
        cfg=EventTimeConfig(base_dt=.004,max_subdivision_depth=12,min_dt=1e-6,zero_event_guard=guard))
    old,_,_=run(False);new,_,diag=run(True)
    assert len(old)==0 and len(new)==2 and new.p.tolist()==[1,-1]
    # Independent dense search brackets the analytic roots. It does not use
    # Hermite interpolation to construct the expected crossing times.
    grid=np.linspace(0,.004,100001);values=np.array([f(t) for t in grid])
    expected=[grid[np.flatnonzero(values>=.2)[0]],grid[np.flatnonzero((grid>.004*peak)&(values<=0))[0]]]
    assert np.allclose(new.t.cpu(),expected,atol=1e-5,rtol=0)
    assert diag.n_zero_event_refined_pixels>0 and diag.n_quality_unresolved_pixels==0
    if device=='cuda' and integrated=='1':assert diag.n_gpu_control_intervals>0


@pytest.mark.parametrize('native_cue',[False,True])
def test_subthreshold_jump_away_from_threshold_is_not_an_unresolved_smooth_defect(native_cue):
    from evroot.sensor.event_state import EventState
    def render(t,*,tile_ids=None):
        value=torch.tensor([[.19985+61*t-(.001 if t>=1.2e-6 else 0.)]],dtype=torch.float64)
        zero=torch.zeros_like(value);ids=torch.full_like(value,int(t>=1.2e-6) if native_cue else 0,dtype=torch.int32)
        return TangentRenderOutput(value,torch.full_like(value,61),zero,zero,ids,
            dominant_contributor=ids,visibility_signature=ids)
    events,_,diag=simulate_event_time(render,start_time=0,end_time=2e-6,
        cfg=EventTimeConfig(base_dt=2e-6,min_dt=2e-6,zero_event_guard=True),
        initial_state=EventState(torch.zeros(1,1,dtype=torch.float64),torch.zeros(1,1,dtype=torch.float64),True))
    assert len(events)==0 and diag.n_quality_unresolved_pixels==0


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('integrated',['0','1'])
def test_monotone_bracket_must_not_extrapolate_a_future_threshold_crossing(device,integrated,monkeypatch):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    monkeypatch.setenv('EVENTGS_GPU_INTERVAL_CONTROL',integrated)
    from evroot.sensor.event_state import EventState
    from evroot.time_models.hermite import hermite_eval,hermite_eval_derivative
    h=1.953125e-6
    values=(-.9603745937347412,-.9604048728942871,-.9604449272155762)
    derivatives=(-34.9559211730957,-34.958675384521484,-34.96212387084961)
    def render(t,*,tile_ids=None):
        half=int(t>=h/2);a,b=half,half+1;s=(t-half*h/2)/(h/2)
        arrays=[torch.tensor([[v]],device=device,dtype=torch.float64) for v in (values[a],derivatives[a],values[b],derivatives[b])]
        L=hermite_eval(s,*arrays,h/2);D=hermite_eval_derivative(s,*arrays,h/2)/(h/2);z=torch.zeros_like(L)
        return TangentRenderOutput(L,D,z,z,z.int(),dominant_contributor=z.int(),visibility_signature=z.int(),potential_contributor_count=z.int())
    reference=torch.tensor([[-.7604461908340454]],device=device,dtype=torch.float64)
    events,_,diag=simulate_event_time(render,start_time=0,end_time=h,
        cfg=EventTimeConfig(base_dt=h,min_dt=h,zero_event_guard=True),
        initial_state=EventState(reference,torch.zeros_like(reference),True))
    assert len(events)==0 and diag.n_quality_unresolved_pixels==0
