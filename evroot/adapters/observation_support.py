"""Event-observation support of a clip-local Gaussian scene (no test data).

Event simulation queries the representation at arbitrary times, but a
reconstruction is only constrained where it was observed. RGB frames are
temporally sparse (25 Hz on M3ED); registered training/selection event bins
are temporally dense. A Gaussian whose footprint reaches the simulated event
ROI only during event-unobserved intervals (e.g. the protected test margin)
has a time behaviour no dense observation ever constrained. Such Gaussians
produced the w1 activity burst (detail seeds anchored at a test-time RGB frame
with degenerate depth and linear velocity). This module identifies them using
geometry only: model parameters, the shared trajectory and the registered
training/selection time partition.
"""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
import torch


def event_observed_times(metadata, step_s=0.0025):
    """Sample times inside training/selection event bins (never test bins)."""
    parts=metadata.get('event_supervision',{}).get('partitions',[])
    times=[]
    for p in parts:
        if p.get('role') not in ('training','validation'):continue
        a,b=float(p['start_s']),float(p['end_s'])
        n=max(1,int(math.ceil((b-a)/step_s)))
        times.extend(np.linspace(a,b,n+1).tolist())
    if not times:raise ValueError('No registered training/selection event bins in metadata')
    excl=metadata.get('event_supervision',{}).get('excluded_intervals',[])
    times=[t for t in times if not any(e0<=t<e1 for e0,e1 in excl)]
    return np.unique(np.asarray(times,dtype=np.float64))


def unobserved_times(metadata,step_s=0.0025):
    """Times inside the fitted clip that lie in no training/selection event bin."""
    lo,hi=metadata['valid_time_range']
    grid=np.arange(lo,hi,step_s)
    parts=[(float(p['start_s']),float(p['end_s'])) for p in metadata['event_supervision']['partitions']
           if p.get('role') in ('training','validation')]
    observed=np.zeros(len(grid),bool)
    for a,b in parts:observed|=(grid>=a)&(grid<=b)
    return grid[~observed]


@torch.no_grad()
def footprint_visible(scene,times,*,margin_px=8.,near=.1,device='cuda',chunk=64):
    """Boolean [N]: footprint (3 sigma) of each Gaussian intersects the camera
    image (expanded by margin) at any of the given times."""
    prim=scene.primitives
    means=prim.means3d.to(device,torch.float64)
    vel=getattr(scene,'means_velocity',None)
    vel=vel.to(device,torch.float64) if vel is not None else None
    tref=float(scene.temporal_metadata['reference_time']) if vel is not None else 0.
    radius3=3.*prim.scales.to(device,torch.float64).max(dim=-1).values
    vis=torch.zeros(len(means),dtype=torch.bool,device=device)
    for t in times:
        cam,_=scene.camera_traj.sample_with_tangent(float(t))
        w2c=cam.world_to_camera.to(device,torch.float64);K=cam.intrinsics.to(device,torch.float64)
        m=means+vel*(float(t)-tref) if vel is not None else means
        pc=m@w2c[:3,:3].T+w2c[:3,3]
        z=pc[:,2];ok=z>near
        zc=z.clamp_min(near)
        u=K[0,0]*pc[:,0]/zc+K[0,2];v=K[1,1]*pc[:,1]/zc+K[1,2]
        r=K[0,0]*radius3/zc+margin_px
        hit=ok&(u+r>=0)&(u-r<=cam.width)&(v+r>=0)&(v-r<=cam.height)
        vis|=hit
    return vis.cpu()


def observation_supported(scene,*,margin_px=8.,step_s=0.0025,near=.1,device='cuda'):
    """Keep Gaussians that are event-observed, or never reach the ROI at all.

    Removes exactly those whose footprint reaches the event ROI during
    event-unobserved times but never during registered training/selection
    event bins. Returns (scene, report)."""
    meta=scene.temporal_metadata if hasattr(scene,'temporal_metadata') else None
    if meta is None:raise ValueError('Observation support requires clip metadata (training plan)')
    obs=event_observed_times(meta,step_s);gap=unobserved_times(meta,step_s)
    seen=footprint_visible(scene,obs,margin_px=margin_px,near=near,device=device)
    in_gap=footprint_visible(scene,gap,margin_px=margin_px,near=near,device=device) if len(gap) else torch.zeros_like(seen)
    drop=in_gap&~seen
    keep=~drop
    prim=replace(scene.primitives,**{k:v[keep] for k,v in vars(scene.primitives).items()})
    extra={k:getattr(scene,k)[keep] for k in ('means_velocity','sh0_velocity') if hasattr(scene,k)}
    out=replace(scene,primitives=prim,**extra)
    report=dict(policy='event_observation_support_v1',margin_px=margin_px,step_s=step_s,
        observed_samples=int(len(obs)),unobserved_samples=int(len(gap)),input_gaussians=int(len(keep)),
        visible_observed=int(seen.sum()),visible_unobserved=int(in_gap.sum()),removed=int(drop.sum()))
    out.support_metadata=report
    return out,report


@torch.no_grad()
def activity_profile(scene,times,*,device='cuda',eps=1e-6):
    """Mean |dL/dt| over the ROI from the independent RGB render (finite
    differences between consecutive times), used only for model selection."""
    from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
    from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend
    from evroot.evaluation.dense_frame_oracle import rgb_to_log_luminance
    session=ScenePrimalRenderSession(scene,GsplatPrimalBackend(near_plane=.1,require_cuda=True))
    logs=torch.stack([rgb_to_log_luminance(session(float(t)).rgb,eps=eps).double() for t in times])
    dt=np.diff(np.asarray(times));rate=(logs[1:]-logs[:-1]).abs().mean((1,2)).cpu().numpy()/dt
    return 0.5*(np.asarray(times[1:])+np.asarray(times[:-1])),rate


def gap_plausibility(scene,*,step_s=0.002,window_s=0.25,neighbourhood_s=0.35,kappa=1.5):
    """Render-only check that activity inside event-unobserved intervals stays
    within kappa x the busiest event-observed window nearby. No measurements.

    Returns dict(ratio, max_observed_window, gap_activity, passes)."""
    meta=scene.temporal_metadata
    gaps=[e for e in meta['event_supervision']['excluded_intervals']
          if meta['valid_time_range'][0]<e[1] and e[0]<meta['valid_time_range'][1]]
    lo,hi=meta['valid_time_range']
    rows=[]
    for g0,g1 in gaps:
        a=max(lo,g0-neighbourhood_s);b=min(hi,g1+neighbourhood_s)
        times=np.arange(a,b,step_s);tm,rate=activity_profile(scene,times)
        inside=(tm>=g0)&(tm<g1)
        obs=np.zeros(len(tm),bool)
        for p in meta['event_supervision']['partitions']:
            if p.get('role') in ('training','validation'):obs|=(tm>=p['start_s'])&(tm<=p['end_s'])
        n=max(1,int(round(window_s/step_s)))
        kernel=np.ones(n)/n
        smooth=np.convolve(rate,kernel,mode='same')
        valid=np.convolve(obs.astype(float),kernel,mode='same')>.999
        ref=float(smooth[valid].max()) if valid.any() else float(rate[obs].mean())
        gap=float(rate[inside].mean())
        rows.append(dict(gap=[g0,g1],gap_activity=gap,max_observed_window=ref,ratio=gap/max(ref,1e-12)))
    worst=max(rows,key=lambda r:r['ratio'])
    return dict(rule=f'gap activity <= {kappa} x busiest fully event-observed {window_s}s window within {neighbourhood_s}s',
        kappa=kappa,gaps=rows,ratio=worst['ratio'],passes=bool(worst['ratio']<=kappa))
