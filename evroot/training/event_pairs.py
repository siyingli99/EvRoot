"""Initial-memory-free contrast observations from consecutive pixel events.

Pairs never cross a partition boundary or unobserved gap. Under an ideal
threshold sensor, L(t_i)-L(t_{i-1}) = p_i*C, regardless of the unknown reference
at the beginning of the recording. Real noise/threshold variation makes this
an approximate robust fitting target, not an identity for every real event.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from evroot.sensor.event_state import EventBatch


def partitioned_event_pairs(bins, width, height):
    """Build pairs inside connected same-role half-open observations only.

    Each bin contains start_s, end_s, role, events. Event coordinates are
    already rectified/cropped. Empty bins retain continuity; an absent bin or
    change of role breaks continuity, even when the pixel has no event there.
    """
    if width < 1 or height < 1:raise ValueError('Positive sensor dimensions required')
    groups=[]
    for item in sorted(bins,key=lambda r:r['start_s']):
        a,b=float(item['start_s']),float(item['end_s'])
        if item['role'] not in {'training','validation'} or not np.isfinite(a+b) or b<=a:
            raise ValueError('Invalid event pair observation partition')
        e=item['events'];x=e.x.cpu().numpy();y=e.y.cpu().numpy();t=e.t.cpu().numpy();p=e.p.cpu().numpy()
        if (not np.isfinite(t).all() or np.any(t<a-1e-9) or np.any(t>=b-1e-9)
                or np.any((x<0)|(x>=width)|(y<0)|(y>=height)) or np.any((p!=1)&(p!=-1))):
            raise ValueError('Events outside registered observation partition')
        if groups and a<groups[-1]['end_s']-1e-9:raise ValueError('Overlapping observation partitions')
        if groups and item['role']==groups[-1]['role'] and abs(a-groups[-1]['end_s'])<1e-9:
            groups[-1]['events'].append(e);groups[-1]['end_s']=b
        else:groups.append(dict(role=item['role'],start_s=a,end_s=b,events=[e]))
    result={'training':[],'validation':[]}
    for group in groups:
        e=EventBatch.concat(group['events'])
        x=e.x.cpu().numpy();y=e.y.cpu().numpy();t=e.t.cpu().numpy();p=e.p.cpu().numpy()
        pixel=y.astype(np.int64)*width+x
        order=np.lexsort((t,pixel));pixel=pixel[order];t=t[order];p=p[order]
        valid=(pixel[1:]==pixel[:-1])&(np.diff(t)>1e-6)
        for index in np.flatnonzero(valid):
            result[group['role']].append(dict(x=int(pixel[index]%width),y=int(pixel[index]//width),
                t0=float(t[index]),t1=float(t[index+1]),polarity=int(p[index+1])))
    return result


def pair_contrast_loss(before,after,polarity,contrast):
    if contrast<=0:raise ValueError('Positive contrast required')
    if before.shape!=after.shape or before.shape!=polarity.shape or not before.numel():
        raise ValueError('Expected matching nonempty pixel brightness/polarity vectors')
    return F.smooth_l1_loss((after-before)/contrast,polarity.to(after),beta=.25)
