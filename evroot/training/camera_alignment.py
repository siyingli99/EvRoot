"""Bounded event-view alignment fitted only on registered training time."""
from __future__ import annotations
import torch


def bounded_body_transform(rotation_raw,translation_raw,rotation_bound_rad,translation_bound_m):
    if rotation_raw.shape!=(3,) or translation_raw.shape!=(3,):raise ValueError('Expected two 3-vector pose parameters')
    if min(rotation_bound_rad,translation_bound_m)<0:raise ValueError('Nonnegative alignment bounds required')
    r=rotation_raw.tanh()*rotation_bound_rad;t=translation_raw.tanh()*translation_bound_m
    zero=r.new_zeros(())
    skew=torch.stack([zero,-r[2],r[1],r[2],zero,-r[0],-r[1],r[0],zero]).reshape(3,3)
    upper=torch.cat((torch.matrix_exp(skew),t[:,None]),dim=1)
    return torch.cat((upper,upper.new_tensor([[0.,0.,0.,1.]])),dim=0)


def corrected_view(world_to_camera,body_transform):
    """c2w_corrected = c2w_source @ body_transform, in one world frame."""
    return torch.linalg.solve(body_transform,world_to_camera)
