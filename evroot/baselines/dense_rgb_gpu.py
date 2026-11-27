"""GPU implementation of the independent dense RGB threshold baseline."""
from __future__ import annotations
import math
import numpy as np
import torch
from evroot.sensor.event_state import EventBatch,sort_events_stable


def events_from_dense_rgb_gpu(signals,times,*,contrast_positive=.2,contrast_negative=.2,
                              initial_reference=None,max_events_per_pixel=4096,max_total_events=20_000_000):
    from evroot.renderer.cuda import _C
    if _C is None or not hasattr(_C,'dense_linear_events_cuda'):
        raise RuntimeError('Rebuild evroot CUDA extension: independent GPU RGB comparator missing')
    if not signals.is_cuda or signals.ndim!=3 or signals.shape[0]<2 or min(signals.shape[1:])<1:
        raise ValueError('Expected CUDA [T,H,W] log signals')
    if len(times)!=len(signals) or not np.isfinite(times).all() or not (np.diff(times)>0).all():
        raise ValueError('Finite strictly increasing RGB timestamps required')
    cp,cn=float(contrast_positive),float(contrast_negative)
    if min(cp,cn)<=0 or not math.isfinite(cp+cn) or min(max_events_per_pixel,max_total_events)<1:
        raise ValueError('Positive contrast and explicit event capacities required')
    if not bool(torch.isfinite(signals).all()):raise ValueError('Nonfinite RGB log signal')
    reference=signals[0].double().clone() if initial_reference is None else initial_reference.to(signals.device).double()
    if reference.shape!=signals.shape[1:] or not bool(torch.isfinite(reference).all()):raise ValueError('Invalid RGB reference state')
    residual=signals[0].double()-reference
    if bool(((residual<=-cn)|(residual>=cp)).any()):raise ValueError('Reference lies outside its initial contrast interval')
    pixel,stamp,polarity,terminal=_C.dense_linear_events_cuda(signals.contiguous(),
        torch.as_tensor(times,device=signals.device,dtype=torch.float64).contiguous(),reference.contiguous(),
        cp,cn,int(max_events_per_pixel),int(max_total_events))
    width=signals.shape[2]
    events=EventBatch(pixel.remainder(width).int(),(pixel//width).int(),stamp,polarity)
    return sort_events_stable(events),terminal
