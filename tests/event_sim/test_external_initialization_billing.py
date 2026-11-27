import torch
from evroot.renderer.render_types import TangentRenderOutput


def test_benchmark_bills_its_fresh_initialization_once_and_preserves_amortized_q(monkeypatch):
    from experiments.scripts.evaluation_core import _run_event_time
    from evroot.renderer import scene_tangent_session
    class FakeSession:
        calls=0
        def __init__(self,*args,**kwargs):FakeSession.calls=0
        def __call__(self,t,**kwargs):
            FakeSession.calls+=1
            z=torch.zeros(8,8,dtype=torch.float64);ids=torch.zeros_like(z,dtype=torch.int32)
            return TangentRenderOutput(z,z,z,z,ids,None,None,ids,ids,ids)
    monkeypatch.setattr(scene_tangent_session,'SceneTangentRenderSession',FakeSession)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    events,elapsed,diag=_run_event_time(None,0.,.001,{},'analytic_fused_cuda',.1,1e-6,.2,.2)
    assert len(events)==0 and elapsed>=0 and diag.renderer_setup_wall_s>=0
    assert diag.n_queries==FakeSession.calls
    assert diag.n_initialization_queries==1 and diag.initialization_query_ffe==1.
    assert diag.n_full_frame_renders==diag.n_queries
    assert abs(sum(diag.query_ffe_by_time_bin)-diag.billed_total_query_ffe)<1e-12
