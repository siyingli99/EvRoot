"""Event-timing structure metrics (shared by all simulators).

These complement count/voxel/time-surface similarity, which bin time at
milliseconds and cannot see timestamp structure. Definitions follow the
families used by TIDES (arXiv:2606.02058): inter-spike-interval likelihood,
spatio-temporal Chamfer distance, same-timestamp batching, ISI spikes and
Fano-factor error. Constants are fixed here, before any evaluation.
"""
from __future__ import annotations
import math
import numpy as np

TIME_SCALE_PX_PER_S = 1000.0   # 1 ms of time error == 1 pixel in the Chamfer embedding
NATIVE_RESOLUTION_S = 1e-6     # sensor timestamp quantum used for batching statistics
ISI_SPIKE_S = 2e-6             # ISIs at or below this are counted as spikes
FANO_BIN_PX = 4
FANO_BIN_S = 5e-3
# Round-6 robust variants (fixed before any round-6 evaluation).
ROBUST_ISI_FLOOR_S = 1e-5      # ISIs are floored at 10 us on both sides (sensor refractory scale)
ROBUST_NLL_CLIP = 20.0         # per-event NLL clipped at 20 nats


def _arrays(ev):
    if hasattr(ev,'x'):
        g=lambda v:v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
        return g(ev.x).astype(np.int64),g(ev.y).astype(np.int64),g(ev.t).astype(np.float64),g(ev.p).astype(np.int64)
    return (np.asarray(ev[k]) for k in ('x','y','t','p'))


def pixel_isi(x,y,t,p,width):
    if len(t)<2:return np.zeros(0)
    g=((y*width+x)*2+(p>0)).astype(np.int64);o=np.lexsort((t,g))
    d=np.diff(t[o]);return d[np.diff(g[o])==0]


def inverse_gaussian_nll(sample,model):
    """Mean NLL of `sample` ISIs (ms) under an inverse-Gaussian MLE fit to `model` ISIs (ms)."""
    s=np.asarray(sample)*1e3;m=np.asarray(model)*1e3
    s=s[s>0];m=m[m>0]
    if len(s)==0 or len(m)<2:return float('nan')
    mu=m.mean();denominator=float(np.sum(1.0/m-1.0/mu))
    # A degenerate model (e.g. all ISIs equal to one frame period) has zero
    # variance; cap lambda at the variance of timestamp quantisation so the
    # NLL is large but finite instead of NaN.
    var_floor=(NATIVE_RESOLUTION_S*1e3)**2/12.0
    lam_cap=mu**3/var_floor
    lam=len(m)/denominator if denominator>0 else lam_cap
    lam=min(lam,lam_cap)
    if not np.isfinite(lam) or lam<=0:return float('nan')
    nll=0.5*np.log(2*np.pi*s**3/lam)+lam*(s-mu)**2/(2*mu**2*s)
    return float(np.mean(nll))


def robust_inverse_gaussian_nll(sample,model):
    """IG-NLL with ISIs floored at ROBUST_ISI_FLOOR_S and per-event NLL clipped.

    The unfloored version diverges (1e4-1e11) whenever one side has frame-
    quantised or sub-microsecond ISIs; flooring at the sensor refractory scale
    and clipping keeps it a bounded likelihood score comparable across methods."""
    s=np.maximum(np.asarray(sample,dtype=np.float64),ROBUST_ISI_FLOOR_S)*1e3
    m=np.maximum(np.asarray(model,dtype=np.float64),ROBUST_ISI_FLOOR_S)*1e3
    if len(s)==0 or len(m)<2:return float('nan')
    mu=m.mean();denominator=float(np.sum(1.0/m-1.0/mu))
    if denominator<=0:return float(ROBUST_NLL_CLIP)
    lam=len(m)/denominator
    nll=0.5*np.log(2*np.pi*s**3/lam)+lam*(s-mu)**2/(2*mu**2*s)
    return float(np.mean(np.minimum(nll,ROBUST_NLL_CLIP)))


def log_isi_w1(sample,model):
    """1-Wasserstein distance between log10 ISI distributions (decades), floored as above."""
    from scipy.stats import wasserstein_distance
    s=np.asarray(sample,dtype=np.float64);m=np.asarray(model,dtype=np.float64)
    if len(s)==0 or len(m)==0:return float('nan')
    return float(wasserstein_distance(np.log10(np.maximum(s,ROBUST_ISI_FLOOR_S)),np.log10(np.maximum(m,ROBUST_ISI_FLOOR_S))))


def chamfer_xyt(pred,ref,start,time_scale=TIME_SCALE_PX_PER_S):
    """Symmetric mean nearest-neighbour distance in (x, y, v*t), polarity matched."""
    from scipy.spatial import cKDTree
    total=[]
    for pol in (-1,1):
        pm=pred[3]==pol if pol>0 else pred[3]<=0
        rm=ref[3]==pol if pol>0 else ref[3]<=0
        A=np.stack([pred[0][pm],pred[1][pm],(pred[2][pm]-start)*time_scale],1)
        B=np.stack([ref[0][rm],ref[1][rm],(ref[2][rm]-start)*time_scale],1)
        if len(A)==0 or len(B)==0:
            if len(A)+len(B):total.append(float('inf'))
            continue
        da,_=cKDTree(B).query(A);db,_=cKDTree(A).query(B)
        total.append(0.5*(da.mean()+db.mean()))
    return float(np.mean(total)) if total else 0.0


def same_timestamp_fraction(t):
    if len(t)==0:return 0.0
    q=np.rint(np.asarray(t)/NATIVE_RESOLUTION_S).astype(np.int64)
    _,inv,counts=np.unique(q,return_inverse=True,return_counts=True)
    return float(np.mean(counts[inv]>1))


def fano(x,y,t,width,height,start,end):
    nx=int(math.ceil(width/FANO_BIN_PX));ny=int(math.ceil(height/FANO_BIN_PX));nt=max(1,int(round((end-start)/FANO_BIN_S)))
    if len(t)==0:return float('nan')
    b=np.clip(((t-start)/(end-start)*nt).astype(int),0,nt-1)
    h=np.zeros((nt,ny,nx));np.add.at(h,(b,y//FANO_BIN_PX,x//FANO_BIN_PX),1)
    m=h.mean();return float(h.var()/m) if m>0 else float('nan')


def timing_structure(prediction,reference,*,width,height,start,end,motion_px_per_s=None):
    """motion_px_per_s: image-motion speed of the shared scene in this window
    (median normal-flow magnitude |dL/dt|/|grad L|, computed once from the
    shared start state, identical for every simulator).  When given, an extra
    motion-scaled Chamfer uses it as the time scale, so 1 px of spatial error
    and the time the scene needs to move 1 px weigh equally."""
    P=tuple(_arrays(prediction));R=tuple(_arrays(reference))
    pi=pixel_isi(*P,width);ri=pixel_isi(*R,width)
    fp=fano(P[0],P[1],P[2],width,height,start,end);fr=fano(R[0],R[1],R[2],width,height,start,end)
    return dict(
        ig_nll_ms=inverse_gaussian_nll(ri,pi),
        chamfer_xyt=chamfer_xyt(P,R,start),
        ig_nll_robust=robust_inverse_gaussian_nll(ri,pi),
        log_isi_w1=log_isi_w1(pi,ri),
        chamfer_motion=(chamfer_xyt(P,R,start,float(motion_px_per_s)) if motion_px_per_s and np.isfinite(motion_px_per_s) and motion_px_per_s>0 else float('nan')),
        motion_px_per_s=(float(motion_px_per_s) if motion_px_per_s else float('nan')),
        same_ts_fraction=same_timestamp_fraction(P[2]),
        same_ts_fraction_reference=same_timestamp_fraction(R[2]),
        isi_spike_ratio=float(np.mean(pi<=ISI_SPIKE_S)) if len(pi) else 0.0,
        isi_spike_ratio_reference=float(np.mean(ri<=ISI_SPIKE_S)) if len(ri) else 0.0,
        fano_log_error=float(abs(math.log(fp/fr))) if fp and fr and np.isfinite(fp) and np.isfinite(fr) and fp>0 and fr>0 else float('nan'),
        constants=dict(time_scale_px_per_s=TIME_SCALE_PX_PER_S,native_resolution_s=NATIVE_RESOLUTION_S,
            isi_spike_s=ISI_SPIKE_S,fano_bin_px=FANO_BIN_PX,fano_bin_s=FANO_BIN_S,
            robust_isi_floor_s=ROBUST_ISI_FLOOR_S,robust_nll_clip=ROBUST_NLL_CLIP))


def timing_structure_metrics(prediction,reference,*,width,height,start,end,motion_px_per_s=None):
    """Backward-compatible name used by real_event_metrics.evaluate_real_events."""
    return timing_structure(prediction,reference,width=width,height=height,start=start,end=end,motion_px_per_s=motion_px_per_s)


def motion_scale(log_luminance,dlog_dt,grad_quantile=0.75):
    """Median normal-flow speed |dL/dt|/|grad L| (px/s) over pixels whose
    spatial gradient is in the top quartile (well-defined normal flow)."""
    import torch
    L=log_luminance.detach().double();D=dlog_dt.detach().double()
    if L.ndim==3:L=L.mean(0);D=D.mean(0) if D.ndim==3 else D
    gx=torch.zeros_like(L);gy=torch.zeros_like(L)
    gx[:,1:-1]=0.5*(L[:,2:]-L[:,:-2]);gy[1:-1,:]=0.5*(L[2:,:]-L[:-2,:])
    g=torch.sqrt(gx**2+gy**2)[1:-1,1:-1];d=D.abs()[1:-1,1:-1]
    keep=g>=torch.quantile(g.flatten().float(),grad_quantile).double()
    keep&=g>1e-6
    if int(keep.sum())==0:return float('nan')
    return float(torch.median(d[keep]/g[keep]))
