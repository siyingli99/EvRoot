import pytest
import torch
from evroot.time_models.event_time import EventTimeConfig
from evroot.time_models.gpu_interval_control import control_interval
from evroot.time_models.gpu_hermite import solve_embedded_hermite_gpu
from evroot.sensor.event_state import EventState


@pytest.mark.parametrize('capacity',[2,64])
def test_integrated_gpu_acceptance_matches_embedded_events_state_overflow_and_masks(capacity):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    generator=torch.Generator().manual_seed(194)
    arrays=[(torch.randn(1,57,dtype=torch.float64,generator=generator)*scale).cuda()
        for scale in (.4,2000.,.4,2000.,.4,2000.)]
    a,ad,m,md,b,bd=arrays;reference=torch.full_like(a,-.2);last=torch.full_like(a,.1999)
    alias=(torch.arange(57,device='cuda')%5)==0;defect=(torch.arange(57,device='cuda')%7)==0
    visibility=defect|(torch.arange(57,device='cuda')%2==0)
    cfg=EventTimeConfig(max_events_per_pixel=capacity)
    expected,error=solve_embedded_hermite_gpu(*arrays,EventState(reference,last,True),.2,.201,
        max_events_per_pixel=capacity)
    timed=cfg.error_safety_factor*error>cfg.time_error_tolerance
    split=timed|alias|defect|expected.overflow_mask.reshape(-1)
    def sample(x,dx):return dict(log_luminance=x,dlog_luminance_dt=dx)
    actual,new_ref,new_last,split_ids,new_error,packet=control_interval(sample(a,ad),sample(m,md),sample(b,bd),
        reference,last,alias,defect,visibility,.2,.201,cfg)
    event_keep=~split[expected.events.x.long()]
    for key in ('x','y','t','p'):assert torch.equal(getattr(actual,key),getattr(expected.events,key)[event_keep]),key
    assert torch.equal(new_error,error)
    assert torch.equal(split_ids,torch.where(split)[0])
    assert torch.equal(new_ref,torch.where(split,reference.reshape(-1),expected.reference_signal.reshape(-1)))
    assert torch.equal(new_last,torch.where(split,last.reshape(-1),expected.last_event_time.reshape(-1)))
    assert packet[:7]==[len(actual),int(split.sum()),int((~split).sum()),int((timed&split).sum()),
        int((visibility&split).sum()),int((alias&split).sum()),expected.anchor_correction_count]
    assert packet[7]==(float(error[~split].max()) if bool((~split).any()) else 0.)
    assert packet[8]==0


def test_guard_rejects_empty_grazing_trial_without_committing_state():
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    # Both half-curves are subthreshold, but their measured interpolation
    # defect exceeds threshold clearance. Also exercise a small downward
    # step which cannot reach a threshold in the tiny bracket.
    device='cuda';z=torch.zeros((1,1),device=device,dtype=torch.float64)
    def sample(value):return dict(log_luminance=value,dlog_luminance_dt=z)
    cfg=EventTimeConfig(zero_event_guard=True,visibility_bracket_dt=1e-5)
    mask=torch.zeros(1,device=device,dtype=torch.bool)
    for a,m,b,h,expected in ((.1998,.1999,.1998,.001,[0]),(.1999,.1989,.1989,2e-6,[])):
        events,reference,last,split,_,packet=control_interval(sample(z+a),sample(z+m),sample(z+b),z,z,
            mask,mask,mask,0.,h,cfg,uncertainty=z.reshape(-1)+.001)
        assert len(events)==0 and split.tolist()==expected
        assert torch.equal(reference,z.reshape(-1)) and torch.equal(last,z.reshape(-1))
        assert packet[8]==len(expected)
