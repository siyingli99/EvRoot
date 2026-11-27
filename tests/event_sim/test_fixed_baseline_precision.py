"""A long constant slope must not accumulate reference quantization drift."""
import torch
import pytest


def test_fixed_euler_long_ramp_preserves_threshold_times_with_float_renderer(monkeypatch):
    from evroot.renderer import scene_tangent_session
    from experiments.scripts.evaluation_core import _run_fixed_euler_memory
    from types import SimpleNamespace
    class Session:
        def __init__(self,*args,**kwargs):pass
        def __call__(self,t):
            return SimpleNamespace(log_luminance=torch.tensor([[1.+1000*t]],dtype=torch.float32),
                dlog_luminance_dt=torch.tensor([[1000.]],dtype=torch.float32))
    monkeypatch.setattr(scene_tangent_session,'SceneTangentRenderSession',Session)
    # Stop between thresholds so FP32 rendering cannot decide an exact-end tie.
    events,_,_=_run_fixed_euler_memory(None,0.,.010005,Cp=.02,Cn=.02,eps=1e-6,dt=1e-5,
        dt_ref=1e-6,backend='analytic_fused_cuda',near=.1)
    expected=torch.arange(1,501,dtype=torch.float64)*.02/1000
    assert len(events)==len(expected) and torch.all(events.p==1)
    # Signal was sampled in FP32, so preserve that quantization allowance.
    assert (events.t-expected).abs().max()<1e-9


@pytest.mark.parametrize('bad_value',[float('nan'),float('inf')])
def test_gpu_root_validation_rejects_nonfinite_endpoint_before_launch(bad_value):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from evroot.sensor.event_state import EventState
    from evroot.time_models.gpu_hermite import solve_hermite_gpu
    z=torch.zeros((1,1),device='cuda',dtype=torch.float64)
    with pytest.raises(ValueError,match='non-finite'):
        solve_hermite_gpu(z,z,z+bad_value,z,EventState(z,z,True),0.,.001)
