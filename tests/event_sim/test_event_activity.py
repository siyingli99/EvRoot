import pytest
import torch
from evroot.sensor.event_state import EventBatch
from evroot.training.event_supervision import unsigned_event_counts,signed_event_counts,event_variation_loss


def test_opposite_events_cancel_signed_but_retain_activity_and_reversal_gradient():
    events=EventBatch(torch.zeros(4,dtype=torch.int32),torch.zeros(4,dtype=torch.int32),
        torch.arange(4,dtype=torch.float64),torch.tensor([1,1,-1,-1],dtype=torch.int8))
    signed=signed_event_counts(events,4,4);activity=unsigned_event_counts(events,4,4)
    assert signed.sum()==0 and activity.sum()==4
    # A brightness rise and fall has zero endpoint contrast, but four total
    # threshold units. It must outperform the half-amplitude approximation.
    samples=torch.zeros(3,4,4);samples[1,0,0]=.4
    good=event_variation_loss(samples,activity,.2,scales=(1,2,4))
    weak=(samples*.5).requires_grad_()
    bad=event_variation_loss(weak,activity,.2,scales=(1,2,4));bad.backward()
    assert good==0 and bad>0 and weak.grad[1,0,0]<0
    assert torch.isfinite(weak.grad).all()


def test_activity_target_rejects_negative_count_map():
    with pytest.raises(ValueError,match='nonnegative'):
        event_variation_loss(torch.zeros(3,8,8),torch.full((8,8),-1.),.2)
