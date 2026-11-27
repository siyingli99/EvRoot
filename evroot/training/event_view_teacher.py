"""Optional frozen event-view pseudo supervision, restricted to fitting time.

E2VID gray values have unknown exposure and contrast. Standardized log images
provide a spatial shape target; measured training events still set contrast.
This is neither real RGB ground truth nor an input to event inference.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_teacher(directory, sequence, roi, partitions, excluded_intervals):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['sequence']!=sequence or list(manifest['event_roi'])!=list(roi):
        raise ValueError('Teacher sequence/ROI does not match joint fitting')
    with np.load(directory/'teacher.npz',allow_pickle=False) as data:
        times=data['times'].copy();images=data['images'].copy();roles=data['roles'].copy()
    if (times.ndim!=1 or roles.shape!=times.shape or images.shape!=(len(times),roi[3],roi[2])
            or not len(times) or not np.isfinite(times).all() or not np.isfinite(images).all()
            or np.any(images<0) or np.any(images>1) or np.any(np.diff(times)<=0)):
        raise ValueError('Invalid frozen event-view teacher arrays')
    if set(roles)!={'training','validation'}:raise ValueError('Teacher requires both independent roles')
    rows=[]
    for t,image,role in zip(times,images,roles):
        if any(a-1e-9<=t<=b+1e-9 for a,b in excluded_intervals):
            raise ValueError('Teacher frame enters a benchmark exclusion')
        if not any(r['role']==role and r['start_s']-1e-9<=t<r['end_s']-1e-9 for r in partitions):
            raise ValueError('Teacher frame outside its registered observation role')
        # The recurrent context must ALSO stay in the corresponding role.
        matching=[g for g in manifest['independent_blocks'] if g['role']==role and
            g['start_s']+manifest['warmup_ms']/1000-1e-9<=t<g['end_s']-1e-9]
        if not matching:raise ValueError('Teacher lacks isolated recurrent context')
        for block in matching:
            a,b=block['start_s'],block['end_s']
            if any(a<hi-1e-9 and b>lo+1e-9 for lo,hi in excluded_intervals):
                raise ValueError('Teacher recurrent context enters a benchmark exclusion')
            covered=sum(max(0,min(b,r['end_s'])-max(a,r['start_s']))
                for r in partitions if r['role']==role)
            if abs(covered-(b-a))>1e-8:raise ValueError('Teacher context crosses a role or unobserved gap')
        rows.append(dict(time=float(t),role=str(role),image=torch.from_numpy(image).float()))
    return rows,manifest


def teacher_structure_loss(prediction,target,epsilon=1e-3):
    """Exposure/power-law invariant spatial loss with bounded flat predictions.

    Normalize each pooled log image, retaining a finite denominator near zero
    contrast. A constant prediction cannot satisfy a structured target. Pooling
    reduces the teacher's high-frequency reconstruction noise. No fitted affine
    coefficient is allowed to collapse the pseudo target to zero.
    """
    if (prediction.shape!=target.shape or prediction.ndim!=2 or min(prediction.shape)<4
            or epsilon<=0):raise ValueError('Expected matching >=4x4 gray images')
    losses=[]
    for scale in (1,2,4):
        if min(prediction.shape)//scale<2:continue
        a=torch.log(prediction.clamp_min(epsilon))[None,None]
        b=torch.log(target.clamp_min(epsilon))[None,None]
        if scale>1:a=F.avg_pool2d(a,scale);b=F.avg_pool2d(b,scale)
        def normalize(v):
            centered=v-v.mean()
            return centered/centered.square().mean().clamp_min(.02**2).sqrt()
        a,b=normalize(a),normalize(b)
        dx=(a[...,1:]-a[...,:-1])-(b[...,1:]-b[...,:-1])
        dy=(a[...,1:,:]-a[...,:-1,:])-(b[...,1:,:]-b[...,:-1,:])
        losses.append(.5*F.smooth_l1_loss(a,b,beta=.5)+.25*(dx.abs().mean()+dy.abs().mean()))
    return torch.stack(losses).mean()
