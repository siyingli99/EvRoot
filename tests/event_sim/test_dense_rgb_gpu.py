import pytest
import torch

from evroot.baselines.dense_rgb_gpu import events_from_dense_rgb_gpu
from evroot.evaluation.dense_frame_oracle import events_from_log_sequence
from evroot.sensor.event_state import EventBatch,sort_events_stable
from evroot.sensor.initial_phase import phase_reference


def grouped(events,width):
    # Global equal-time row ordering does not affect scalar sensor semantics.
    order=torch.argsort(events.y.long()*width+events.x.long(),stable=True)
    return [getattr(events,key)[order].cpu() for key in ('x','y','p','t')]


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('phase',[None,73])
def test_gpu_rgb_baseline_matches_independent_cpu_recurrence(dtype,phase):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    generator=torch.Generator().manual_seed(783)
    values=torch.randn(19,5,7,generator=generator,dtype=dtype)*.5
    times=(torch.arange(19,dtype=torch.float64)*.00025+234.188251).tolist()
    initial=phase_reference(values[0],.2,.13,seed=phase) if phase is not None else None
    expected=events_from_log_sequence(values,times,contrast_positive=.2,contrast_negative=.13,initial_reference=initial)
    actual,terminal=events_from_dense_rgb_gpu(values.cuda(),times,contrast_positive=.2,contrast_negative=.13,
        initial_reference=initial.cuda() if initial is not None else None)
    a,b=grouped(expected,7),grouped(actual,7)
    for aa,bb in zip(a[:3],b[:3]):assert torch.equal(aa,bb)
    assert torch.allclose(a[3],b[3],atol=1e-12,rtol=0)
    reference=values[0].double().clone() if initial is None else initial.clone()
    for x,y,p in zip(expected.x,expected.y,expected.p):reference[y,x]+= .2 if int(p)>0 else -.13
    assert torch.allclose(reference,terminal.cpu(),atol=1e-12,rtol=0)


def test_gpu_rgb_baseline_capacity_never_truncates_and_flat_signal_is_empty():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    values=torch.tensor([0.,1.],device='cuda').reshape(2,1,1)
    assert len(events_from_dense_rgb_gpu(values,[0.,1.],max_events_per_pixel=5)[0])==5
    with pytest.raises(RuntimeError,match='capacity'):
        events_from_dense_rgb_gpu(values,[0.,1.],max_events_per_pixel=4)
    with pytest.raises(RuntimeError,match='capacity'):
        events_from_dense_rgb_gpu(values,[0.,1.],max_total_events=4)
    flat=values[:1].expand(5,-1,-1).contiguous()
    assert len(events_from_dense_rgb_gpu(flat,[0.,.1,.2,.3,.4])[0])==0


def test_gpu_rgb_baseline_packet_continuation_preserves_pixel_memory():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    values=torch.tensor([0.,.4,.8,.1,-.5,-.1,.5],device='cuda',dtype=torch.float64).reshape(-1,1,1)
    times=[0.,.1,.2,.3,.4,.5,.6]
    full,final=events_from_dense_rgb_gpu(values,times)
    first,state=events_from_dense_rgb_gpu(values[:4],times[:4])
    second,state=events_from_dense_rgb_gpu(values[3:],times[3:],initial_reference=state)
    joined=sort_events_stable(EventBatch.concat([first,second]))
    for key in ('x','y','p'):assert torch.equal(getattr(full,key),getattr(joined,key))
    assert torch.allclose(full.t,joined.t,atol=1e-12,rtol=0)
    assert torch.equal(state,final)
