import json

import numpy as np
import pytest
import torch

from evroot.training.event_view_teacher import load_teacher,teacher_structure_loss


def test_teacher_spatial_loss_preserves_exposure_and_rejects_flat_solution():
    image=torch.linspace(.2,.8,64).reshape(8,8)
    assert teacher_structure_loss(image,image)==0
    assert teacher_structure_loss(image*.7,image)<1e-6
    assert teacher_structure_loss(image.pow(.6),image)<1e-6
    flat=torch.full_like(image,.5,requires_grad=True)
    loss=teacher_structure_loss(flat,image);loss.backward()
    assert loss>.1 and torch.isfinite(flat.grad).all() and flat.grad.abs().sum()>0


def test_teacher_rejects_context_leakage_even_when_output_time_is_safe(tmp_path):
    plan=[dict(start_s=0.,end_s=.2,role='training'),dict(start_s=.4,end_s=.6,role='validation')]
    manifest=dict(sequence='s',event_roi=[0,0,8,8],warmup_ms=40,
        independent_blocks=plan.copy())
    np.savez(tmp_path/'teacher.npz',times=np.array([.1,.5]),roles=np.array(['training','validation']),
        images=np.full((2,8,8),.5))
    def write():(tmp_path/'manifest.json').write_text(json.dumps(manifest))
    write();rows,_=load_teacher(tmp_path,'s',[0,0,8,8],plan,[(.25,.35)])
    assert len(rows)==2
    manifest['independent_blocks']=[dict(start_s=0.,end_s=.5,role='training'),plan[1]]
    write()
    with pytest.raises(ValueError,match='context enters'):load_teacher(tmp_path,'s',[0,0,8,8],plan,[(.25,.35)])
    manifest['independent_blocks']=[dict(start_s=0.,end_s=.24,role='training'),plan[1]]
    write()
    with pytest.raises(ValueError,match='unobserved gap'):load_teacher(tmp_path,'s',[0,0,8,8],plan,[(.25,.35)])
