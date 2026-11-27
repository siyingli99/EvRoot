import pytest
import torch
from evroot.training.pose_spline import BoundedPoseSpline


def spline():
    anchor=torch.eye(4,dtype=torch.float64);anchor[:3,3]=torch.tensor([169.,-30.,4.])
    return BoundedPoseSpline(2.,3.,.08,anchor,.003,.01)


def test_pose_spline_preserves_rig_extrinsics_and_has_identity_gradients():
    model=spline();left=model.anchor.clone();right=left.clone();right[0,3]+=.2
    assert torch.allclose(model.transform(2.3),torch.eye(4,dtype=torch.float64),atol=1e-12,rtol=0)
    with torch.no_grad():model.raw.normal_(0,.3)
    a=model.correct_view(torch.linalg.inv(left),2.3);b=model.correct_view(torch.linalg.inv(right),2.3)
    assert torch.allclose(a@torch.linalg.inv(b),torch.linalg.inv(left)@right,atol=1e-10,rtol=0)
    model.raw.data.zero_()
    (model.correct_view(torch.linalg.inv(left),2.3)*torch.arange(16).reshape(4,4)).sum().backward()
    assert torch.isfinite(model.raw.grad).all() and model.raw.grad.abs().sum()>0


def test_pose_spline_is_smooth_at_knots_and_bounds_anchor_motion():
    model=spline()
    generator=torch.Generator().manual_seed(45)
    with torch.no_grad():model.raw.copy_(torch.randn(model.raw.shape,generator=generator,dtype=torch.float64))
    for t in (2.,2.079999,2.08,2.7,3.):
        correction=model.transform(t)
        local=model.anchor_inverse@correction@model.anchor
        assert bool((local[:3,3].abs()<=.01+1e-10).all())
        angle=torch.acos(((torch.trace(local[:3,:3])-1)/2).clamp(-1,1))
        assert angle<=3**.5*.003+1e-9
        assert torch.allclose(correction[:3,:3].T@correction[:3,:3],torch.eye(3,dtype=torch.float64),atol=1e-12,rtol=0)
    t=2.32;h=1e-6
    before=(model.transform(t)-model.transform(t-h))/h
    after=(model.transform(t+h)-model.transform(t))/h
    assert torch.allclose(before,after,atol=1e-4,rtol=1e-3)
    assert model.regularity().isfinite()
    with pytest.raises(ValueError,match='outside'):model.transform(3.1)
