"""An explicit prior for unknown threshold memory at the start of a real clip.

This is a sensor-model ablation, not a claim to recover the actual pixel phase.
It generates no events under a constant signal. Native pixel coordinates and a
fixed seed determine the same admissible reference for any crop or device.
"""
from __future__ import annotations
import math
import torch


def phase_reference(log_signal, cp, cn, *, seed, origin=(0,0),direction=None):
    if log_signal.ndim != 2 or not bool(torch.isfinite(log_signal).all()):
        raise ValueError('Finite [H,W] starting log signal required')
    if min(cp,cn)<=0 or not math.isfinite(cp+cn):
        raise ValueError('Positive finite contrast required')
    if not isinstance(seed,int) or not 0<=seed<2**31 or min(origin)<0:
        raise ValueError('Nonnegative native origin and seed < 2^31 required')
    h,w=log_signal.shape
    x=torch.arange(w,device=log_signal.device,dtype=torch.int64)[None,:]+int(origin[0])
    y=torch.arange(h,device=log_signal.device,dtype=torch.int64)[:,None]+int(origin[1])
    bits=((x*73856093) ^ (y*19349663) ^ (seed*83492791)) & 0xffffffff
    for _ in range(2):
        bits=((bits ^ (bits>>16))*0x45d9f3b) & 0xffffffff
    bits=bits ^ (bits>>16)
    uniform=(bits.double()+.5)/2**32
    residual=uniform*(float(cp)+float(cn))-float(cn)
    if direction is not None:
        if direction.shape!=log_signal.shape or not bool(torch.isfinite(direction).all()):
            raise ValueError('Finite direction map matching the sensor is required')
        # Optional stationary-monotone prior: increasing brightness has a
        # residual in [0,Cp), decreasing brightness in (-Cn,0]. The original
        # two-sided admissible-state prior remains the zero-direction fallback.
        # This is an explicit hypothesis, not recovery of the real pixel state.
        direction=direction.to(log_signal.device)
        residual=torch.where(direction>0,uniform*float(cp),
            torch.where(direction<0,-uniform*float(cn),residual))
    return log_signal.double()-residual
