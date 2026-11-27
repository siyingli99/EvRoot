"""Tensor-only interval classification, shared by eager and fused execution."""
from functools import lru_cache
import torch
from evroot.time_models.hermite import hermite_eval,hermite_eval_derivative,hermite_value_bounds


def interval_features(a,b,m,reference,h,controls,visibility_aware,visibility_cues='all'):
    cp,cn,safety,signal_ratio,flat_ratio=(controls[i] for i in range(5))
    C=torch.minimum(cp,cn) if isinstance(cp,torch.Tensor) else min(cp,cn)
    la,lb,lm=(s['log_luminance'].double() for s in (a,b,m))
    da,db,dm=(s['dlog_luminance_dt'].double() for s in (a,b,m))
    hm=hermite_eval(.5,la,da,lb,db,h)
    hdm=hermite_eval_derivative(.5,la,da,lb,db,h)/h
    defect=(lm-hm).abs()+h/8*(dm-hdm).abs()
    eps=safety*defect
    lo,hi=hermite_value_bounds(la,da,lb,db,h)
    risk=(hi+eps>=reference+cp-2e-6)|(lo-eps<=reference-cn+2e-6)
    risk|=(lm>=reference+cp-2e-6)|(lm<=reference-cn+2e-6)
    visibility=torch.zeros_like(risk)
    if visibility_aware:
        # Experimental dominant-only policy avoids treating every smoothly
        # entering tail as an occlusion jump. Signal, alpha and embedded
        # event-time checks stay active. The default preserves all cues.
        keys=('dominant_contributor','visibility_signature','contributor_count') if visibility_cues=='all' else ('dominant_contributor',)
        for key in keys:
            if a[key] is not None and m[key] is not None and b[key] is not None:
                visibility|=(a[key]!=m[key])|(m[key]!=b[key])
        visibility|=(m['alpha']-.5*(a['alpha']+b['alpha'])).abs()>.05
        jump=torch.maximum((lm-la-h/4*(da+dm)).abs(),(lb-lm-h/4*(dm+db)).abs())
        visibility|=jump>C*.1
    flat=torch.maximum(torch.maximum(da.abs(),db.abs()),dm.abs())*h<C*flat_ratio
    flat&=torch.maximum((lm-la).abs(),(lb-la).abs())<C*flat_ratio
    available=all(s['potential_contributor_count'] is not None for s in (a,m,b))
    latent=torch.ones_like(flat)
    if available:
        latent=((a['potential_contributor_count']>a['contributor_count'])|
            (m['potential_contributor_count']>m['contributor_count'])|
            (b['potential_contributor_count']>b['contributor_count']))
    return eps,risk,visibility,flat,latent,available,la,lb,lm,da,db,dm


@lru_cache(maxsize=1)
def compiled_interval_features():
    # Dynamic pixel counts and tensor-valued h prevent recompiling at every
    # bisection depth. No persistent CUDA graph may overwrite cached signals.
    return torch.compile(interval_features,fullgraph=True,dynamic=True,
        options={'triton.cudagraphs':False})
