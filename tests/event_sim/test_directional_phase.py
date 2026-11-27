import pytest
import torch
from evroot.sensor.initial_phase import phase_reference


def test_directional_prior_has_correct_monotone_expected_count_without_reading_events():
    signal=torch.zeros((200,200),dtype=torch.float64);direction=torch.ones_like(signal)
    reference=phase_reference(signal,.1,.2,seed=42,direction=direction)
    residual=signal-reference
    assert torch.all((residual>=0)&(residual<.1))
    # For a continuing monotone signal, uniform residual modulo Cp gives
    # E[N]=delta/Cp even below one threshold. A two-sided state prior describes
    # different initial-history uncertainty and is not this stationary prior.
    count=torch.floor((residual+.03)/.1)
    assert abs(float(count.mean())-.3)<.01
    negative=phase_reference(signal,.1,.2,seed=42,direction=-direction)
    assert torch.all((signal-negative>-.2)&(signal-negative<=0))
    down_count=torch.floor((negative+.06)/.2)
    assert abs(float(down_count.mean())-.3)<.01


def test_directional_phase_is_native_crop_consistent_and_zero_slope_preserves_old_prior():
    signal=torch.arange(96,dtype=torch.float64).reshape(8,12)*.01
    direction=torch.sin(signal*100)
    full=phase_reference(signal,.1,.2,seed=7,direction=direction)
    crop=phase_reference(signal[2:6,3:9],.1,.2,seed=7,origin=(3,2),direction=direction[2:6,3:9])
    assert torch.equal(full[2:6,3:9],crop)
    old=phase_reference(signal,.1,.2,seed=7)
    assert torch.equal(old,phase_reference(signal,.1,.2,seed=7,direction=torch.zeros_like(signal)))
    with pytest.raises(ValueError):phase_reference(signal,.1,.2,seed=7,direction=torch.ones(2,2))
