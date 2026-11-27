"""Training-only event contrast constraints with explicit temporal partitions.

These functions never inspect held-out benchmark events.  Integrated signed
contrast is an expectation under unknown pixel memory, not an exact equality
for a finite interval.  Spatial averaging reduces its residual quantization
noise; no synthetic event matching score is used as a training target.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F


def event_training_plan(start, end, test_intervals, *, margin=.1, bin_s=.02,
                        validation_fraction=.2, gap_s=.02):
    if not (end > start and margin >= .1 and bin_s > 0 and
            0 < validation_fraction < .5 and gap_s >= 0):
        raise ValueError('Invalid event training partition')
    blocked = sorted((max(start, a-margin), min(end, b+margin))
                     for a,b in test_intervals if a-margin < end and b+margin > start)
    available=[]; cursor=start
    for a,b in blocked:
        if a > cursor:available.append((cursor,a))
        cursor=max(cursor,b)
    if cursor < end:available.append((cursor,end))
    plan=[]
    for a,b in available:
        count=int(math.floor((b-a)/bin_s+1e-8))
        if count < 4:continue
        n_validation=max(1,int(math.floor(count*validation_fraction)))
        # Reserve the outer end of each connected context segment.  Keep a
        # physical gap so endpoints of training and selection bins do not touch.
        outer_left=abs(a-start) < 1e-8
        val=(a,a+n_validation*bin_s) if outer_left else (b-n_validation*bin_s,b)
        train=(val[1]+gap_s,b) if outer_left else (a,val[0]-gap_s)
        for role,(lo,hi) in [('validation',val),('training',train)]:
            n=int(math.floor((hi-lo)/bin_s+1e-8))
            for i in range(n):
                left=lo+i*bin_s;right=left+bin_s
                if any(left < tb+margin-1e-10 and right > ta-margin+1e-10
                       for ta,tb in test_intervals):
                    raise AssertionError('Event training interval overlaps a held-out exclusion')
                plan.append(dict(role=role,start_s=left,end_s=right))
    if not any(r['role']=='training' for r in plan) or not any(r['role']=='validation' for r in plan):
        raise ValueError('Insufficient non-held-out time for joint event fitting')
    return sorted(plan,key=lambda r:r['start_s'])


def _event_counts(events,width,height,*,signed):
    x=events.x.detach().cpu().numpy().astype(np.int64)
    y=events.y.detach().cpu().numpy().astype(np.int64)
    p=events.p.detach().cpu().numpy().astype(np.float32)
    if np.any((x<0)|(x>=width)|(y<0)|(y>=height)):
        raise ValueError('Training event coordinates outside the certified crop')
    if np.any((p!=-1)&(p!=1)):raise ValueError('Training event polarity must be -1/+1')
    return torch.from_numpy(np.bincount(y*width+x,weights=p if signed else np.ones_like(p),
        minlength=width*height).reshape(height,width).astype(np.float32))


def signed_event_counts(events,width,height):
    return _event_counts(events,width,height,signed=True)


def unsigned_event_counts(events,width,height):
    return _event_counts(events,width,height,signed=False)


def event_variation_loss(log_samples,unsigned_counts,contrast,scales=(1,4,8)):
    """Expected activity from sampled total variation, including reversals.

    A finite observation with unknown threshold memory does NOT exactly obey
    N=TV(log I)/C. Spatial averaging/Huber only make this an approximate
    activity constraint. It is never used to generate events at inference.
    """
    if (log_samples.ndim!=3 or len(log_samples)<3 or unsigned_counts.shape!=log_samples.shape[1:]
            or torch.any(unsigned_counts<0)):
        raise ValueError('Expected >=3 log samples and a nonnegative HxW activity map')
    variation=log_samples.diff(dim=0).abs().sum(dim=0)
    return event_contrast_loss(variation,unsigned_counts,contrast,scales=scales)


def selection_intervals(metadata,*,minimum_duration=.03):
    """Recover only registered selection time; never infer it from test scores."""
    supervision=metadata['event_supervision']
    blocked=supervision['excluded_intervals']
    bins=sorted((float(r['start_s']),float(r['end_s'])) for r in supervision['partitions']
                if r['role']=='validation')
    merged=[]
    for a,b in bins:
        if not (math.isfinite(a+b) and b>a):raise ValueError('Invalid calibration time interval')
        if any(a<hi-1e-9 and b>lo+1e-9 for lo,hi in blocked):
            raise ValueError('Calibration would access a registered test exclusion')
        if merged and abs(a-merged[-1][1])<1e-8:merged[-1]=(merged[-1][0],b)
        elif merged and a<merged[-1][1]-1e-9:raise ValueError('Overlapping selection bins')
        else:merged.append((a,b))
    result=[(a,b) for a,b in merged if b-a>=minimum_duration-1e-9]
    if not result:raise ValueError('No sufficiently long independent selection interval')
    return result


def event_contrast_loss(prediction_delta,signed_counts,contrast,scales=(1,4,8),
                        loss_kind='expected_huber'):
    """Multiscale signed-count loss, in contrast-threshold units.

    Empty pixels participate too. Huber's quadratic region preserves the
    expectation of sparse quantized observations around zero. In contrast,
    absolute error targets their median, often the empty stream. A fixed beta
    of two threshold units limits hot-pixel influence without changing the
    relative weight of empty and active training bins. The old L1 objective
    remains an explicitly named ablation, not the default training target.
    """
    if contrast <= 0:raise ValueError('Positive training contrast required')
    if prediction_delta.shape != signed_counts.shape or prediction_delta.ndim != 2:
        raise ValueError('Expected matching H x W log-contrast and event count maps')
    if loss_kind not in {'expected_huber','l1'}:raise ValueError('Unknown event fitting objective')
    predicted=prediction_delta[None,None]/contrast
    target=signed_counts.to(predicted)[None,None]
    losses=[]
    for scale in scales:
        if scale < 1 or scale > min(prediction_delta.shape):
            raise ValueError('Invalid spatial event loss scale')
        a,b=(predicted,target) if scale==1 else (
            F.avg_pool2d(predicted,scale,scale,ceil_mode=True),
            F.avg_pool2d(target,scale,scale,ceil_mode=True))
        # At coarse scales retain the mean signed contrast, not sum-pooled
        # counts, and use an identical normalization for all scenes.
        if loss_kind=='l1':losses.append((a-b).abs().mean()/(b.abs().mean().detach()+1.))
        else:losses.append(F.smooth_l1_loss(a,b,beta=2.))
    return torch.stack(losses).mean()
