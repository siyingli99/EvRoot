import torch
import pytest

from evroot.renderer.tile_index import build_tile_index_from_bounds
from evroot.renderer.render_types import TangentRenderOutput
from evroot.time_models.event_time import SparseSignalCache,EventTimeConfig,EventTimeDiagnostics


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_sorted_key_offsets_exact_for_empty_and_sparse_parent_tiles(monkeypatch,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    bounds=torch.tensor([[0,0,2,2],[2,0,3,1],[0,0,0,0],[0,1,1,2]],dtype=torch.int32,device=device)
    order=torch.tensor([8,4,10,3],device=device)
    for selected in (None,torch.tensor([0,2,4],device=device),torch.tensor([],device=device,dtype=torch.int64)):
        monkeypatch.setenv('EVENTGS_INDEX_OFFSETS','bincount')
        a=build_tile_index_from_bounds(bounds,order,32,48,8,selected_parents=selected)
        monkeypatch.setenv('EVENTGS_INDEX_OFFSETS','searchsorted')
        b=build_tile_index_from_bounds(bounds,order,32,48,8,selected_parents=selected)
        assert torch.equal(a.offsets,b.offsets) and torch.equal(a.indices,b.indices)


def test_compact_cache_handles_partial_tiles_and_merge_without_changing_values_or_q(monkeypatch):
    H,W=13,18
    def render(t,tile_ids=None):
        base=torch.arange(H*W).reshape(H,W).float()+t
        return TangentRenderOutput(base,base+1,base+2,base+3,base.long(),
            dominant_contributor=base.long()+2**40,visibility_signature=base.long()+2**41)
    results=[]
    for policy in ('legacy','compact'):
        monkeypatch.setenv('EVENTGS_QUERY_CACHE',policy)
        diag=EventTimeDiagnostics();cache=SparseSignalCache(render,render(0),EventTimeConfig(tile_size=8),diag,0.,1.)
        samples=[]
        for idx in (torch.tensor([0,8,17]),torch.tensor([W*12+17,W*9+10]),torch.arange(H*W)):
            samples.append(cache.query(.1,idx))
        results.append((samples,diag.endpoint_query_ffe,diag.n_queries))
    for a,b in zip(results[0][0],results[1][0]):
        for field in a:
            if a[field] is not None:assert torch.equal(a[field],b[field])
    assert results[0][1:]==results[1][1:]


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('visibility_policy',['bracket','embedded_quarters'])
@pytest.mark.parametrize('integrated',['0','1'])
@pytest.mark.parametrize('zero_guard',[False,True])
def test_reused_controller_indices_preserve_events_state_and_diagnostics(monkeypatch,device,visibility_policy,integrated,zero_guard):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from evroot.time_models.event_time import simulate_event_time
    def render(t,*,tile_ids=None):
        index=torch.arange(13*18,device=device,dtype=torch.float64).reshape(13,18)
        amplitude=.25+.05*index.remainder(7)
        L=amplitude*(t/.001)**5;D=amplitude*5/.001*(t/.001)**4
        ids=(index.long()+int(t>=.00031)).int()
        return TangentRenderOutput(L,D,torch.ones_like(L),torch.zeros_like(L),ids,
            dominant_contributor=ids,visibility_signature=ids)
    cfg=EventTimeConfig(base_dt=.001,min_dt=1e-6,max_subdivision_depth=10,
        visibility_acceptance=visibility_policy,zero_event_guard=zero_guard)
    outputs=[]
    for policy in ('legacy','compact'):
        monkeypatch.setenv('EVENTGS_CONTROLLER_INDEX',policy)
        monkeypatch.setenv('EVENTGS_QUERY_CACHE',policy)
        monkeypatch.setenv('EVENTGS_GPU_INTERVAL_CONTROL',integrated if policy=='compact' else '0')
        outputs.append(simulate_event_time(render,start_time=0,end_time=.002,cfg=cfg))
    (a,sa,da),(b,sb,db)=outputs
    for key in ('x','y','t','p'):assert torch.equal(getattr(a,key),getattr(b,key))
    assert torch.equal(sa.reference_signal,sb.reference_signal) and torch.equal(sa.last_event_time,sb.last_event_time)
    for key in ('n_queries','n_time_refined_pixels','n_visibility_refined_pixels','n_alias_refined_pixels',
                'n_visibility_verified_pixels','anchor_correction_count','max_accepted_embedded_time_error',
                'n_quality_unresolved_pixels','total_Q','p95_total_Q'):
        assert getattr(da,key)==getattr(db,key)
    assert da.n_zero_event_refined_pixels==db.n_zero_event_refined_pixels
    if integrated=='1' and device=='cuda' and visibility_policy=='bracket':assert db.n_gpu_control_intervals>0
