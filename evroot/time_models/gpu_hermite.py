"""CUDA implementation of the reference Hermite crossing semantics."""
from __future__ import annotations

import torch
from evroot.sensor.event_state import EventBatch, sort_events_stable
from evroot.time_models.hermite import HermiteSolveResult, solve_hermite_interval


def solve_embedded_hermite_gpu(a,ad,m,md,b,bd,state,t0,t1,*,contrast_positive=.2,
                               contrast_negative=.2,max_events_per_pixel=4096,defer_statistics=False):
    """Compare coarse/fine ordinal crossings and emit fine events in two passes.

    All state is FP64, as required by the event-time controller. No tentative
    reference update is committed to the caller by this function.
    """
    arrays=(ad,m,md,b,bd,state.reference_signal,state.last_event_time)
    if a.ndim!=2 or a.shape[0]!=1 or any(v.shape!=a.shape or v.device!=a.device for v in arrays):
        raise ValueError('Embedded crossing arrays must share one packed pixel row and device')
    if state.reference_signal.dtype!=torch.float64:
        raise ValueError('Embedded event-time state must be float64')
    if not a.is_cuda:
        from evroot.sensor.event_state import EventState
        from evroot.time_models.event_time import _compare_crossings
        options=dict(contrast_positive=contrast_positive,contrast_negative=contrast_negative,
            max_events_per_pixel=max_events_per_pixel,complete_polynomial=True,sort_output=False)
        coarse=solve_hermite_gpu(a,ad,b,bd,state,t0,t1,**options)
        first=solve_hermite_gpu(a,ad,m,md,state,t0,(t0+t1)/2,**options)
        second=solve_hermite_gpu(m,md,b,bd,EventState(first.reference_signal,first.last_event_time,True),
            (t0+t1)/2,t1,**options)
        events=EventBatch.concat([first.events,second.events])
        overflow=coarse.overflow_mask|first.overflow_mask|second.overflow_mask
        result=HermiteSolveResult(events,second.reference_signal,second.last_event_time,
            max(first.max_events_in_pixel,second.max_events_in_pixel),bool(overflow.any()),overflow,
            first.event_risk_mask|second.event_risk_mask,first.anchor_correction_count+second.anchor_correction_count,
            bool(overflow.any()))
        return result,_compare_crossings(coarse.events,events,a.numel())
    from evroot.renderer.cuda import _C
    if _C is None or not hasattr(_C,'solve_embedded_hermite_cuda'):
        raise RuntimeError('Rebuild evroot CUDA extension: embedded crossing solver missing')
    packed=torch.stack([v.reshape(-1).double() for v in
        (a,ad,m,md,b,bd,state.reference_signal,state.last_event_time)]).contiguous()
    pix,ts,pol,ref,last,counts,anchors,overflow,error=_C.solve_embedded_hermite_cuda(
        packed,float(t0),float(t1),float(contrast_positive),float(contrast_negative),int(max_events_per_pixel))
    width=a.shape[1]
    events=EventBatch(pix.remainder(width).int(),(pix//width).int(),ts,pol)
    stats=torch.stack((counts.max() if counts.numel() else counts.new_zeros(()),
        anchors.sum(),overflow.any().long()))
    if defer_statistics:
        result=HermiteSolveResult(events,ref.reshape_as(a),last.reshape_as(a),stats[0],stats[2].bool(),
            overflow.reshape_as(a),counts.reshape_as(a)>0,stats[1],stats[2].bool())
        return result,error
    stats=stats.cpu().tolist()
    result=HermiteSolveResult(events,ref.reshape_as(a),last.reshape_as(a),int(stats[0]),bool(stats[2]),
        overflow.reshape_as(a),counts.reshape_as(a)>0,int(stats[1]),bool(stats[2]))
    return result,error


def solve_hermite_gpu(L0, Ld0, L1, Ld1, state, t0, t1, *, contrast_positive=0.2,
                      contrast_negative=0.2, max_events_per_pixel=16, do_anchor=True,
                      complete_polynomial=False, sort_output=True, validate_inputs=True):
    if not L0.is_cuda:
        return solve_hermite_interval(L0,Ld0,L1,Ld1,state,t0,t1,
            contrast_positive=contrast_positive, contrast_negative=contrast_negative,
            max_events_per_pixel=max_events_per_pixel, do_anchor=do_anchor,
            complete_polynomial=complete_polynomial, sort_output=sort_output)
    from evroot.renderer.cuda import _C
    if _C is None or not hasattr(_C, "solve_hermite_cuda"):
        raise RuntimeError("Rebuild evroot CUDA extension: solve_hermite_cuda is missing")
    arrays=(L0,Ld0,L1,Ld1,state.reference_signal,state.last_event_time)
    if any(a.shape!=L0.shape or a.device!=L0.device for a in arrays):
        raise ValueError("Hermite arrays must share shape and device")
    packed=torch.stack([a.reshape(-1).double() for a in arrays]).contiguous()
    # One joint check preserves the same validation while avoiding six host
    # synchronizations for every fixed-step numerical baseline interval.
    if validate_inputs and not bool(torch.isfinite(packed).all()):
        raise ValueError("Hermite arrays contain non-finite values")
    pix,ts,pol,ref,last,counts,anchors,overflow,risk=_C.solve_hermite_cuda(
        packed,float(t0),float(t1),float(contrast_positive),float(contrast_negative),
        int(max_events_per_pixel),bool(do_anchor),state.reference_signal.dtype==torch.float32)
    width=L0.shape[1]
    ev=EventBatch(pix.remainder(width).int(),torch.div(pix,width,rounding_mode="floor").int(),ts,pol)
    if sort_output:
        ev=sort_events_stable(ev)
    stats=torch.stack([counts.max() if counts.numel() else counts.new_zeros(()),
                       anchors.sum(),overflow.any().long()]).cpu().tolist()
    return HermiteSolveResult(ev,ref.reshape_as(L0).to(state.reference_signal.dtype),last.reshape_as(L0),
                              int(stats[0]),bool(stats[2]),overflow.reshape_as(L0),
                              risk.reshape_as(L0),int(stats[1]),
                              bool(complete_polynomial and stats[2]))
