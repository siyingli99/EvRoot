import pytest
import torch
from evroot.sensor.initial_phase import phase_reference
from evroot.evaluation.dense_frame_oracle import events_from_log_sequence


def test_phase_reference_is_crop_and_device_invariant():
    signal=torch.zeros(48,64)
    full=phase_reference(signal,.1,.15,seed=42,origin=(608,336))
    crop=phase_reference(signal[8:20,16:32],.1,.15,seed=42,origin=(624,344))
    assert torch.equal(full[8:20,16:32],crop)
    if torch.cuda.is_available():
        assert torch.equal(full,phase_reference(signal.cuda(),.1,.15,seed=42,origin=(608,336)).cpu())
    assert bool(((signal-full)>-.15).all() & ((signal-full)<.1).all())


def test_unknown_memory_does_not_emit_noise_but_allows_subthreshold_crossings():
    signal=torch.zeros(64,64)
    reference=phase_reference(signal,.1,.1,seed=42)
    constant=events_from_log_sequence(torch.stack([signal,signal]),[0.,.01],
        contrast_positive=.1,contrast_negative=.1,initial_reference=reference)
    assert len(constant)==0
    moving=events_from_log_sequence(torch.stack([signal,signal+.02]),[0.,.01],
        contrast_positive=.1,contrast_negative=.1,initial_reference=reference)
    expected=int(((signal.double()-reference)>.08).sum())
    assert len(moving)==expected
    assert abs(len(moving)/signal.numel()-.1)<.02
    assert bool((moving.p==1).all())


def test_invalid_dense_initial_memory_is_not_silently_corrected():
    signal=torch.zeros(2,1,1)
    with pytest.raises(ValueError,match='strictly inside'):
        events_from_log_sequence(signal,[0.,1.],initial_reference=torch.ones(1,1))


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_direct_crossings_with_unknown_memory_match_independent_linear_signal(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.renderer.render_types import TangentRenderOutput
    from evroot.sensor.event_state import EventState
    from evroot.time_models.event_time import EventTimeConfig,simulate_event_time
    shape=(16,16)
    def render(t,**kwargs):
        L=torch.full(shape,20*t,device=device,dtype=torch.float64)
        D=torch.full_like(L,20.)
        z=torch.zeros_like(L);ids=torch.zeros_like(L,dtype=torch.int32)
        return TangentRenderOutput(L,D,z,z,ids,None,None,ids,ids,ids)
    initial=render(0.)
    reference=phase_reference(initial.log_luminance,.1,.1,seed=42,origin=(608,336))
    state=EventState(reference,torch.zeros_like(reference),True)
    cfg=EventTimeConfig(base_dt=.001,contrast_positive=.1,contrast_negative=.1)
    ev,_,_=simulate_event_time(render,start_time=0.,end_time=.001,cfg=cfg,initial_state=state)
    expected=events_from_log_sequence(torch.stack([render(0.).log_luminance,render(.001).log_luminance]),
        [0.,.001],contrast_positive=.1,contrast_negative=.1,initial_reference=reference)
    assert torch.equal(ev.x,expected.x) and torch.equal(ev.y,expected.y) and torch.equal(ev.p,expected.p)
    assert torch.allclose(ev.t,expected.t,atol=1e-10,rtol=0)
