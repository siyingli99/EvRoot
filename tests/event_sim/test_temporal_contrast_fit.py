import pytest
import torch
from experiments.scripts.refine_m3ed_clip import log_brightness,temporal_log_residual


def test_temporal_contrast_detects_wrong_motion_despite_identical_average_brightness():
    a=torch.full((1,3,4,3),.2,dtype=torch.float64)
    b=torch.full_like(a,.4)
    zero=temporal_log_residual(b,a,b,a,.01)
    assert torch.equal(zero,torch.zeros_like(zero))
    wrong=temporal_log_residual(a,b,b,a,.01)
    assert float(wrong.abs().mean())>1.


def test_temporal_contrast_loss_has_finite_brightness_gradients_in_dark_regions():
    a=torch.zeros((1,2,2,3),requires_grad=True)
    b=torch.full_like(a,.2)
    loss=temporal_log_residual(a,b,b,a,.01).square().mean()
    loss.backward()
    assert torch.isfinite(a.grad).all() and bool((a.grad!=0).any())
    with pytest.raises(ValueError,match='Positive log'):
        log_brightness(a,0.)
