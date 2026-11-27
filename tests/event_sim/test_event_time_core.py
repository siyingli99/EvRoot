from dataclasses import replace
import math
import pytest
import torch

from evroot.renderer.render_types import TangentRenderOutput
from evroot.sensor.event_state import EventState, EventBatch, sort_events_stable
from evroot.time_models.hermite import solve_hermite_interval
from evroot.time_models.gpu_hermite import solve_hermite_gpu
from evroot.time_models.event_time import EventTimeConfig, simulate_event_time


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_gpu_roots_match_cpu_nonmonotone_and_anchors(dtype):
    if not torch.cuda.is_available():pytest.skip("CUDA required")
    g=torch.Generator().manual_seed(73)
    vals=[torch.randn(4,37,generator=g,dtype=dtype)*v for v in (.2,2000.,.2,2000.)]
    state=EventState(torch.randn(4,37,generator=g,dtype=dtype)*.4,
                     torch.full((4,37),.2,dtype=torch.float64),True)
    cpu=solve_hermite_interval(*vals,state,.2,.201,max_events_per_pixel=64)
    gpu=solve_hermite_gpu(*[a.cuda() for a in vals],
        EventState(state.reference_signal.cuda(),state.last_event_time.cuda(),True),
        .2,.201,max_events_per_pixel=64)
    # Group by pixel/time; global near-tie order is not part of scalar accuracy.
    def rows(ev):
        order=torch.argsort(ev.y.long()*100+ev.x.long(),stable=True)
        return ev.x[order].cpu(),ev.y[order].cpu(),ev.p[order].cpu(),ev.t[order].cpu()
    a,b=rows(cpu.events),rows(gpu.events)
    for aa,bb in zip(a[:3],b[:3]):assert torch.equal(aa,bb)
    assert torch.allclose(a[3],b[3],atol=2e-9,rtol=0)
    assert torch.allclose(cpu.reference_signal,gpu.reference_signal.cpu(),atol=1e-6,rtol=0)
    assert torch.equal(cpu.overflow_mask,gpu.overflow_mask.cpu())


def test_gpu_capacity_reports_overflow_without_claiming_completion():
    if not torch.cuda.is_available():pytest.skip("CUDA required")
    z=torch.zeros(1,1,device="cuda",dtype=torch.float64)
    state=EventState(z.clone(),z.clone(),True)
    result=solve_hermite_gpu(z,z+10,z+10,z+10,state,0,1,
                             max_events_per_pixel=3,complete_polynomial=True)
    assert len(result.events)==3 and result.unresolved and result.overflow


@pytest.mark.parametrize('cap',[2,64])
def test_fused_embedded_solver_matches_three_independent_solves(cap):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.time_models.gpu_hermite import solve_embedded_hermite_gpu
    from evroot.time_models.event_time import _compare_crossings,_ordered_events
    generator=torch.Generator().manual_seed(81)
    arrays=[(torch.randn(1,57,generator=generator,dtype=torch.float64)*scale).cuda()
        for scale in (.4,2000.,.4,2000.,.4,2000.)]
    a,ad,m,md,b,bd=arrays
    state=EventState(torch.full_like(a,-.2),torch.full_like(a,.1999),True)
    options=dict(max_events_per_pixel=cap,complete_polynomial=True,sort_output=False,validate_inputs=False)
    coarse=solve_hermite_gpu(a,ad,b,bd,state,.2,.201,**options)
    first=solve_hermite_gpu(a,ad,m,md,state,.2,.2005,**options)
    second=solve_hermite_gpu(m,md,b,bd,EventState(first.reference_signal,first.last_event_time,True),.2005,.201,**options)
    expected=_ordered_events(EventBatch.concat([first.events,second.events]))
    actual,error=solve_embedded_hermite_gpu(*arrays,state,.2,.201,max_events_per_pixel=cap)
    for key in ('x','y','p'):assert torch.equal(getattr(actual.events,key),getattr(expected,key))
    assert torch.allclose(actual.events.t,expected.t,atol=2e-11,rtol=0)
    assert torch.equal(actual.reference_signal,second.reference_signal)
    assert torch.allclose(actual.last_event_time,second.last_event_time,atol=2e-11,rtol=0)
    assert torch.equal(actual.overflow_mask,coarse.overflow_mask|first.overflow_mask|second.overflow_mask)
    expected_error=_compare_crossings(coarse.events,expected,a.numel())
    assert torch.equal(torch.isinf(error),torch.isinf(expected_error))
    finite=torch.isfinite(error)
    assert torch.allclose(error[finite],expected_error[finite],atol=2e-11,rtol=0)
    assert actual.anchor_correction_count==first.anchor_correction_count+second.anchor_correction_count


class Signal:
    def __init__(self,fun,deriv,shape=(1,1),visibility=None,device="cpu"):
        self.fun,self.deriv,self.shape,self.visibility,self.device=fun,deriv,shape,visibility,device
    def __call__(self,t,*,tile_ids=None):
        L=torch.zeros(self.shape,dtype=torch.float64,device=self.device)
        D=torch.zeros_like(L)
        L.reshape(-1)[0]=self.fun(t);D.reshape(-1)[0]=self.deriv(t)
        z=torch.zeros_like(L);ids=torch.zeros_like(L,dtype=torch.int32)
        if self.visibility is not None:ids.reshape(-1)[0]=self.visibility(t)
        return TangentRenderOutput(L,D,z,z,ids,None,None,ids,ids)


def test_single_active_pixel_is_not_lost_in_spatial_quantile():
    signal=Signal(lambda t:.4*(t/.001)**5,lambda t:2000*(t/.001)**4,(64,64))
    cfg=EventTimeConfig(base_dt=.001,max_subdivision_depth=10,min_dt=1e-6,
                        time_error_tolerance=5e-6,visibility_bracket_dt=5e-6)
    ev,state,diag=simulate_event_time(signal,start_time=0,end_time=.001,cfg=cfg)
    expected=torch.tensor([.001*.5**.2,.001],dtype=torch.float64)
    assert len(ev)==2 and torch.equal(ev.p,torch.ones(2,dtype=torch.int8))
    assert torch.allclose(ev.t,expected,atol=5e-6,rtol=0)
    assert diag.n_quality_unresolved_pixels==0
    assert diag.max_depth>0


def test_quarter_probe_detects_endpoint_and_midpoint_alias():
    # This pulse and its derivative vanish at t=0, 0.5 ms, 1 ms.
    f=lambda t:.3*math.sin(2*math.pi*t/.001)**2
    d=lambda t:.3*(2*math.pi/.001)*math.sin(4*math.pi*t/.001)
    ev,_,diag=simulate_event_time(Signal(f,d),start_time=0,end_time=.001,
                                 cfg=EventTimeConfig(base_dt=.001,max_subdivision_depth=10,min_dt=1e-6))
    assert len(ev)==4
    assert ev.p.tolist()==[1,-1,1,-1]
    assert diag.n_alias_refined_pixels>0


@pytest.mark.parametrize('policy',['bracket','embedded_quarters'])
@pytest.mark.parametrize('cues',['all','dominant'])
def test_visibility_jump_is_bracketed_without_cubic_overshoot(policy,cues):
    jump=.00037
    sig=Signal(lambda t:.7 if t>=jump else 0.,lambda t:0.,visibility=lambda t:int(t>=jump))
    ev,_,diag=simulate_event_time(sig,start_time=0,end_time=.001,
                                 cfg=EventTimeConfig(base_dt=.001,max_subdivision_depth=10,min_dt=1e-6,
                                     visibility_acceptance=policy,visibility_cues=cues))
    assert len(ev)==3 and ev.p.tolist()==[1,1,1]
    assert float((ev.t-jump).abs().max())<=1e-5
    assert diag.n_visibility_bracket_pixels>0


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_verified_visibility_matches_analytic_crossings_with_state_continuation(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    sig=Signal(lambda t:.6*(t/.001)**5,lambda t:3000*(t/.001)**4,
        shape=(8,8),visibility=lambda t:int(t>=.00031),device=device)
    cfg=EventTimeConfig(base_dt=.001,max_subdivision_depth=10,min_dt=1e-6,
        visibility_acceptance='embedded_quarters')
    full,state,_=simulate_event_time(sig,start_time=0,end_time=.002,cfg=cfg)
    expected=torch.tensor([.001*(i/3)**.2 for i in range(1,97)],dtype=torch.float64,device=device)
    assert len(full)==96
    assert torch.allclose(full.t,expected,atol=1e-5,rtol=0)
    a,part,_=simulate_event_time(sig,start_time=0,end_time=.001,cfg=cfg)
    b,part,_=simulate_event_time(sig,start_time=.001,end_time=.002,cfg=cfg,
        initial_state=part,initial_output=sig(.001))
    joined=sort_events_stable(EventBatch.concat([a,b]))
    assert torch.equal(joined.t,full.t) and torch.equal(joined.p,full.p)
    assert torch.equal(part.reference_signal,state.reference_signal)


def test_chunk_continuation_keeps_reference_and_has_no_boundary_duplicates():
    sig=Signal(lambda t:800*t,lambda t:800.)
    cfg=EventTimeConfig()
    full,full_state,_=simulate_event_time(sig,start_time=0,end_time=.002,cfg=cfg)
    a,state,_=simulate_event_time(sig,start_time=0,end_time=.001,cfg=cfg)
    b,state,_=simulate_event_time(sig,start_time=.001,end_time=.002,cfg=cfg,
                                 initial_state=state,initial_output=sig(.001))
    split=sort_events_stable(EventBatch.concat([a,b]))
    assert torch.equal(split.p,full.p)
    assert torch.allclose(split.t,full.t,atol=1e-10,rtol=0)
    assert torch.equal(state.reference_signal,full_state.reference_signal)
    assert len(torch.unique(split.t))==len(split)


def test_unresolved_quality_is_not_silently_accepted():
    sig=Signal(lambda t:.4*(t/.001)**5,lambda t:2000*(t/.001)**4)
    cfg=EventTimeConfig(base_dt=.001,min_dt=.0005,max_subdivision_depth=1,
                        time_error_tolerance=1e-9,visibility_bracket_dt=1e-9)
    with pytest.raises(RuntimeError,match="quality unresolved"):
        simulate_event_time(sig,start_time=0,end_time=.001,cfg=cfg)


def test_signal_fit_error_without_crossing_is_not_a_false_failure():
    ref = -.2
    sig=Signal(lambda t:-.01+53*t+2e6*t*t,lambda t:53+4e6*t)
    cfg=EventTimeConfig(base_dt=2e-6,min_dt=2e-6,max_subdivision_depth=1,
                        time_error_tolerance=1e-6,visibility_bracket_dt=1e-6)
    state=EventState(torch.tensor([[ref]],dtype=torch.float64),
                     torch.zeros(1,1,dtype=torch.float64),True)
    ev,_,diag=simulate_event_time(sig,start_time=0,end_time=2e-6,cfg=cfg,
                                 initial_state=state,initial_output=sig(0))
    assert len(ev)==0
    assert diag.n_quality_unresolved_pixels==0


def test_cache_is_bounded_over_long_empty_signal():
    cfg=EventTimeConfig(max_cached_times=4)
    ev,_,diag=simulate_event_time(Signal(lambda t:0.,lambda t:0.),start_time=0,end_time=.01,cfg=cfg)
    assert len(ev)==0
    assert diag.max_cache_entries<=4


@pytest.mark.parametrize('base_dt',[.0005,.002,.004])
def test_query_cost_uses_fixed_time_bins_and_conserves_all_render_area(base_dt):
    cfg=EventTimeConfig(base_dt=base_dt)
    _,_,diag=simulate_event_time(Signal(lambda t:0.,lambda t:0.),start_time=.1,end_time=.12,cfg=cfg)
    assert len(diag.query_ffe_by_time_bin)==40
    assert sum(diag.query_ffe_by_time_bin)==pytest.approx(diag.billed_total_query_ffe)
    assert diag.total_Q==pytest.approx(diag.billed_total_query_ffe/40)
    assert diag.p95_total_Q==sorted(diag.query_ffe_by_time_bin)[37]


def test_disabling_sparse_queries_preserves_events():
    signal=Signal(lambda t:.4*(t/.001)**5,lambda t:2000*(t/.001)**4,(32,32))
    sparse=EventTimeConfig(base_dt=.001,max_subdivision_depth=10,min_dt=1e-6)
    dense=replace(sparse,sparse_queries=False)
    a,state_a,diag_a=simulate_event_time(signal,start_time=0,end_time=.001,cfg=sparse)
    b,state_b,diag_b=simulate_event_time(signal,start_time=0,end_time=.001,cfg=dense)
    assert torch.equal(a.x,b.x) and torch.equal(a.y,b.y) and torch.equal(a.p,b.p)
    assert torch.equal(a.t,b.t)
    assert torch.equal(state_a.reference_signal,state_b.reference_signal)
    assert diag_b.total_Q>=diag_a.total_Q
