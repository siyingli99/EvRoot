"""Radiometric response: map rendered display luminance to log irradiance.

3DGS colours are fitted to tone-mapped (sRGB / camera-encoded) images, but a
DVS pixel responds to the logarithm of linear irradiance plus a dark-current
floor. Taking log of display luminance compresses mid-tone contrast by ~1/2.2
and lets roundoff dominate near-black pixels. This transform is applied in
one place for every simulator (direct scalar/JVP outputs and the RGB
log-luminance used by the RGB/ESIM/v2e baselines), so it changes the shared
signal definition, never the comparison.

Selected via environment so that every process (including native baseline
subprocesses reading cached log frames) sees one definition:
  EVENTGS_RADIOMETRY = none | linear | srgb | gamma:<g>   (default none = legacy;
                       linear = display value with a dark floor instead of eps)
  EVENTGS_DARK_LEVEL = linear-irradiance floor in [0,1] units (default 1e-3)
Display luminance is recovered from the legacy L=log(Y+eps) exactly.
"""
from __future__ import annotations
import os
import torch


def settings():
    mode=os.environ.get('EVENTGS_RADIOMETRY','none').strip().lower()
    dark=float(os.environ.get('EVENTGS_DARK_LEVEL','1e-3'))
    if mode not in ('none','linear','srgb') and not mode.startswith('gamma:'):
        raise ValueError(f'Unknown EVENTGS_RADIOMETRY={mode!r}')
    if mode!='none' and not dark>0:raise ValueError('Positive dark level required')
    return mode,dark


def _inverse_response(y,mode):
    """Linear irradiance e(y) and de/dy for display value y in [0,1]."""
    y=y.clamp(0.,1.)
    if mode=='linear':return y,torch.ones_like(y)
    if mode=='srgb':
        low=y<=0.04045
        e=torch.where(low,y/12.92,((y+0.055)/1.055)**2.4)
        de=torch.where(low,torch.full_like(y,1/12.92),2.4/1.055*((y+0.055)/1.055)**1.4)
        return e,de
    g=float(mode.split(':',1)[1])
    yy=y.clamp_min(1e-12)
    return yy**g,g*yy**(g-1)


def apply(log_luminance,dlog_dt=None,*,eps=1e-6,mode=None,dark=None):
    """Return (L', dL'/dt) for legacy (L, dL/dt) = (log(Y+eps), dY/dt/(Y+eps))."""
    if mode is None:mode,dark=settings()
    if mode=='none':return log_luminance,dlog_dt
    dtype=log_luminance.dtype
    L=log_luminance.double()
    y=(torch.exp(L)-eps)
    e,de=_inverse_response(y,mode)
    out=torch.log(e+dark).to(dtype)
    if dlog_dt is None:return out,None
    dy=dlog_dt.double()*(y+eps)
    # Outside [0,1] the response is clamped: zero sensitivity, as for a saturated pixel.
    inside=(y>=0)&(y<=1)
    dout=torch.where(inside,de*dy/(e+dark),torch.zeros_like(dy)).to(dlog_dt.dtype)
    return out,dout


def describe():
    mode,dark=settings()
    return dict(radiometry=mode,dark_level=dark if mode!='none' else None)
