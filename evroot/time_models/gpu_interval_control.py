"""GPU acceptance/state commit for the existing embedded crossing controller."""
from __future__ import annotations
import torch
from evroot.sensor.event_state import EventBatch


def control_interval(a,m,b,reference,last,alias,visibility_defect,visibility,t0,t1,cfg,*,uncertainty=None):
    from evroot.renderer.cuda import _C
    if _C is None or not hasattr(_C,'control_embedded_hermite_cuda'):
        raise RuntimeError('Rebuild evroot CUDA extension: integrated interval control is missing')
    if cfg.zero_event_guard and uncertainty is None:
        raise ValueError('Threshold clearance guard requires the measured signal uncertainty')
    uncertainty=uncertainty if cfg.zero_event_guard else torch.full_like(reference,-1.)
    bracket=torch.full_like(reference,cfg.visibility_bracket_dt,dtype=torch.float64)
    packed=torch.stack([v.reshape(-1).double() for v in (a['log_luminance'],a['dlog_luminance_dt'],
        m['log_luminance'],m['dlog_luminance_dt'],b['log_luminance'],b['dlog_luminance_dt'],reference,last,
        uncertainty,bracket)])
    flags=torch.stack((alias,visibility_defect,visibility)).contiguous()
    pix,ts,pol,ref,end_last,split,error,packet=_C.control_embedded_hermite_cuda(packed,flags,t0,t1,
        cfg.contrast_positive,cfg.contrast_negative,cfg.max_events_per_pixel,cfg.error_safety_factor,cfg.time_error_tolerance)
    return EventBatch(pix,torch.zeros_like(pix),ts,pol),ref,end_last,split,error,packet.tolist()
