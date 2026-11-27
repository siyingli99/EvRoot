import pytest
import torch
from evroot.time_models.signal_cache_ops import signal_take


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_signal_gather_keeps_exact_integer_identities_and_mixed_precision_fields(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    ids=torch.tensor([2**62+1,2**62+3,2**62+5,2**62+7],device=device,dtype=torch.int64)
    fields=dict(signal=torch.arange(4,device=device,dtype=torch.float64).reshape(2,2),
        derivative=torch.arange(4,device=device,dtype=torch.float32),signature=ids,missing=None)
    index=torch.tensor([3,0,2],device=device)
    eager=signal_take(fields,index)
    compiled=signal_take(fields,index,compiled=True)
    for key in fields:
        if eager[key] is None:assert compiled[key] is None
        else:assert torch.equal(eager[key],compiled[key]) and eager[key].dtype==fields[key].dtype
    mask=torch.tensor([False,True,False,True],device=device)
    assert torch.equal(signal_take(fields,mask,compiled=True)['signature'],ids[mask])


def test_sparse_cache_merges_noncontiguous_renderer_outputs_without_losing_unqueried_tiles():
    from evroot.renderer.render_types import TangentRenderOutput
    from evroot.time_models.event_time import SparseSignalCache,EventTimeConfig,EventTimeDiagnostics
    expected=torch.arange(128,dtype=torch.float64).reshape(8,16)
    def render(t,tile_ids=None):
        # A valid renderer can return transposed views; reshape may copy them.
        signal=(expected+t).T.contiguous().T
        zeros=torch.zeros_like(signal)
        return TangentRenderOutput(signal,zeros,zeros,zeros,zeros.long())
    config=EventTimeConfig(tile_size=8);diagnostics=EventTimeDiagnostics()
    cache=SparseSignalCache(render,render(0.),config,diagnostics)
    left=cache.query(1.,torch.tensor([0]));right=cache.query(1.,torch.tensor([15]))
    both=cache.query(1.,torch.tensor([0,15]))
    assert left['log_luminance'].item()==1 and right['log_luminance'].item()==16
    assert torch.equal(both['log_luminance'],torch.tensor([1.,16.],dtype=torch.float64))
    assert diagnostics.n_queries==2
