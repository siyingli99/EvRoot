import torch
from evroot.training.camera_alignment import bounded_body_transform,corrected_view


def test_event_view_transform_preserves_se3_bounds_and_has_finite_identity_gradients():
    r=torch.zeros(3,dtype=torch.float64,requires_grad=True);t=torch.zeros_like(r,requires_grad=True)
    transform=bounded_body_transform(r,t,.005,.02)
    assert torch.equal(transform,torch.eye(4,dtype=torch.float64))
    view=torch.eye(4,dtype=torch.float64);view[:3,3]=torch.tensor([.1,.2,.3])
    actual=corrected_view(view,transform)
    assert torch.equal(actual,view)
    (actual[:3,:3]*torch.arange(9,dtype=torch.float64).reshape(3,3)).sum().backward(retain_graph=True)
    actual[:3,3].sum().backward()
    assert torch.isfinite(r.grad).all() and torch.isfinite(t.grad).all()
    assert r.grad.abs().sum()>0 and t.grad.abs().sum()>0
    offset=bounded_body_transform(torch.tensor([9.,-8.,7.],dtype=torch.float64),
        torch.tensor([3.,-4.,5.],dtype=torch.float64),.005,.02)
    assert torch.allclose(offset[:3,:3].T@offset[:3,:3],torch.eye(3,dtype=torch.float64),atol=1e-12,rtol=0)
    assert bool((offset[:3,3].abs()<=.02).all())


def test_body_alignment_uses_the_same_world_frame_for_every_simulator():
    source=torch.eye(4,dtype=torch.float64);source[:3,3]=torch.tensor([3.,-2.,8.])
    transform=bounded_body_transform(torch.tensor([.2,.1,-.3],dtype=torch.float64),
        torch.tensor([.3,-.1,.2],dtype=torch.float64),.005,.02)
    actual=corrected_view(torch.linalg.inv(source),transform)
    assert torch.allclose(torch.linalg.inv(actual),source@transform,atol=1e-12,rtol=0)
