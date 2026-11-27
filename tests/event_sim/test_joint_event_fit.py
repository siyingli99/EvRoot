import pytest
import torch

from evroot.sensor.event_state import EventBatch
from evroot.training.event_supervision import (
    event_training_plan,signed_event_counts,event_contrast_loss,selection_intervals)


def test_joint_partitions_exclude_every_test_window_and_separate_selection_time():
    tests=[(10.4,10.45),(11.1,11.15)]
    plan=event_training_plan(10.,11.5,tests)
    train=[r for r in plan if r['role']=='training']
    val=[r for r in plan if r['role']=='validation']
    assert train and val
    for r in plan:
        assert all(r['end_s']<=a-.1+1e-9 or r['start_s']>=b+.1-1e-9 for a,b in tests)
    assert all(a['end_s']<=b['start_s']-1e-9 or a['start_s']>=b['end_s']+1e-9
               for a in train for b in val)
    assert plan==event_training_plan(10.,11.5,tests)
    with pytest.raises(ValueError):event_training_plan(10.,10.5,tests,margin=.05)


def test_event_contrast_target_respects_polarity_cancellation_and_non_event_pixels():
    e=EventBatch(torch.tensor([1,1,2]),torch.tensor([0,0,2]),
        torch.tensor([0.,.01,.02]),torch.tensor([1,-1,-1]))
    target=signed_event_counts(e,8,8)
    assert target[0,1]==0 and target[2,2]==-1 and target.sum()==-1
    exact=(target*.1).requires_grad_()
    assert event_contrast_loss(exact,target,.1)==0
    wrong=torch.full_like(target,.2,requires_grad=True)
    loss=event_contrast_loss(wrong,target,.1)
    loss.backward()
    assert loss>0 and torch.isfinite(wrong.grad).all() and wrong.grad[6,6]>0


def test_joint_partition_can_be_built_without_loading_test_events():
    plan=event_training_plan(233.6,234.8,[(234.198251,234.248251)])
    assert len(plan)>20
    # The complete margin, not only the evaluation duration, is inaccessible.
    assert not any(r['start_s']<234.348251 and r['end_s']>234.098251 for r in plan)


def test_expected_contrast_loss_does_not_collapse_sparse_observations_to_zero():
    # Four independent unknown-memory observations of a 1/4-threshold change.
    # Zero is the count median, but a quarter is the physical expectation.
    observations=[torch.full((8,8),count) for count in [0.,0.,0.,1.]]
    def loss(value,kind):
        delta=torch.full((8,8),value*.1,requires_grad=True)
        objective=torch.stack([event_contrast_loss(delta,counts,.1,loss_kind=kind)
                               for counts in observations]).mean()
        objective.backward()
        return float(objective),float(delta.grad.sum())
    zero=loss(0.,'expected_huber');mean=loss(.25,'expected_huber')
    assert zero[1]<0 and abs(mean[1])<1e-6 and mean[0]<zero[0]
    assert loss(0.,'l1')[0]<loss(.25,'l1')[0]


def test_sensor_selection_intervals_cannot_access_benchmark_time():
    plan=event_training_plan(0.,1.2,[(.575,.625)],bin_s=.005)
    metadata=dict(event_supervision=dict(partitions=plan,excluded_intervals=[(.475,.725)]))
    intervals=selection_intervals(metadata)
    assert len(intervals)==2 and all(b-a>=.03 for a,b in intervals)
    plan.append(dict(role='validation',start_s=.5,end_s=.55))
    with pytest.raises(ValueError,match='test exclusion'):selection_intervals(metadata)
