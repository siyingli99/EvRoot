import pytest
import torch
from evroot.sensor.event_state import EventBatch
from evroot.training.event_pairs import partitioned_event_pairs,pair_contrast_loss


def batch(t,p=None):
    return EventBatch(torch.zeros(len(t),dtype=torch.int32),torch.zeros(len(t),dtype=torch.int32),
        torch.tensor(t,dtype=torch.float64),torch.tensor(p or [1]*len(t),dtype=torch.int8))


def test_pairs_join_observed_bins_but_never_bridge_selection_or_an_unobserved_gap():
    bins=[dict(start_s=0.,end_s=.1,role='training',events=batch([.02,.08])),
          dict(start_s=.1,end_s=.2,role='training',events=batch([.12])),
          dict(start_s=.2,end_s=.3,role='validation',events=batch([.22,.28])),
          dict(start_s=.4,end_s=.5,role='training',events=batch([.42,.48]))]
    pairs=partitioned_event_pairs(bins,8,8)
    assert [(p['t0'],p['t1']) for p in pairs['training']]==[(.02,.08),(.08,.12),(.42,.48)]
    assert [(p['t0'],p['t1']) for p in pairs['validation']]==[(.22,.28)]
    with pytest.raises(ValueError,match='outside'):
        partitioned_event_pairs([bins[0]|{'events':batch([.2])}],8,8)


def test_consecutive_event_target_uses_later_polarity_and_cancels_unknown_initial_memory():
    # A triangular log signal: events at .1,.2 on the upward slope, .8 on
    # the downward slope. The unknown initial reference does not enter any
    # consecutive contrast constraint, including the polarity reversal.
    pairs=partitioned_event_pairs([dict(start_s=0.,end_s=1.,role='training',
        events=batch([.1,.2,.8],[1,1,-1]))],2,2)['training']
    assert [p['polarity'] for p in pairs]==[1,-1]
    before=torch.tensor([.34,.44],dtype=torch.float64,requires_grad=True)
    after=torch.tensor([.44,.34],dtype=torch.float64)
    target=torch.tensor([1.,-1.])
    loss=pair_contrast_loss(before,after,target,.1)
    loss.backward()
    assert float(loss)<1e-25 and torch.isfinite(before.grad).all()
    assert pair_contrast_loss(before,before,target,.1)>.8


def test_empty_bins_preserve_observation_but_simultaneous_events_are_not_valid_pairs():
    pairs=partitioned_event_pairs([
        dict(start_s=0.,end_s=.1,role='training',events=batch([.02,.02])),
        dict(start_s=.1,end_s=.2,role='training',events=batch([])),
        dict(start_s=.2,end_s=.3,role='training',events=batch([.28]))],2,2)
    assert len(pairs['training'])==1 and pairs['training'][0]['t1']==.28
