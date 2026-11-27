import torch
import pytest
from evroot.sensor.event_state import EventBatch
from experiments.scripts.run_scale import _event_sanity


def test_quantized_native_multiplicity_preserves_counts_and_time_without_relaxing_direct_check():
    events=EventBatch(torch.tensor([0,0],dtype=torch.int32),torch.tensor([0,0],dtype=torch.int32),
        torch.tensor([1.000001,1.000001],dtype=torch.float64),torch.tensor([1,1],dtype=torch.int8))
    before=events.t.clone()
    assert not _event_sanity(events)['ok']
    audit=_event_sanity(events,native_timestamp_resolution_s=1e-6,native_timestamp_origin_s=1.)
    assert audit['ok'] and audit['n']==2 and audit['exact_dup_events']==1
    assert audit['native_multiplicity_preserved'] and torch.equal(events.t,before)


def test_false_quantization_declaration_does_not_exempt_duplicates():
    events=EventBatch(torch.tensor([0,0]),torch.tensor([0,0]),torch.tensor([1.0000015]*2,dtype=torch.float64),torch.tensor([1,1]))
    result=_event_sanity(events,native_timestamp_resolution_s=1e-6,native_timestamp_origin_s=1.)
    assert not result['ok'] and not result['native_timestamp_grid_valid']


def test_native_grid_metadata_requires_positive_finite_resolution():
    empty=EventBatch(*(torch.empty(0,dtype=dtype) for dtype in (torch.int32,torch.int32,torch.float64,torch.int8)))
    with pytest.raises(ValueError,match='timestamp tick'):_event_sanity(empty,native_timestamp_resolution_s=0.)
