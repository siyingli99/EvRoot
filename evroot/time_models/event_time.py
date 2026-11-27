"""Local event-time error control using embedded continuous-time crossings.

The coarse cubic and two midpoint cubics must agree on crossing multiplicity,
polarity and timing. This is an empirical embedded error estimator, not an
unconditional bound on an arbitrary renderer between queried times.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields, field
from typing import Optional

import torch
from torch import Tensor

from evroot.renderer.render_types import TangentRenderOutput
from evroot.sensor.event_state import EventBatch, EventState, sort_events_stable
from evroot.time_models.adaptive import AdaptiveDiagnostics
from evroot.time_models.hermite import hermite_eval, hermite_eval_derivative, hermite_value_bounds
from evroot.time_models.gpu_hermite import solve_hermite_gpu,solve_embedded_hermite_gpu
from evroot.time_models.signal_cache_ops import signal_take


@dataclass
class EventTimeConfig:
    base_dt: float = 5e-4
    min_dt: float = 1.953125e-6
    max_subdivision_depth: int = 8
    contrast_positive: float = 0.2
    contrast_negative: float = 0.2
    time_error_tolerance: float = 1e-5
    error_safety_factor: float = 2.0
    signal_error_ratio: float = 0.025
    flat_probe_ratio: float = 0.01
    quarter_probe: bool = True
    visibility_aware: bool = True
    visibility_cues: str = 'all'
    visibility_acceptance: str = 'bracket'
    visibility_bracket_dt: float = 1e-5
    max_events_per_pixel: int = 4096
    fail_on_unresolved: bool = True
    tile_size: int = 16
    sparse_queries: bool = True
    record_leaves: bool = False
    max_cached_times: int = 64
    fused_crossings: bool = True
    compile_interval_features: bool = False
    zero_event_guard: bool = False
    precision_fallback: bool = False
    # Time-consistent visibility gate: a renderer-native visibility change
    # whose measured signal defect, divided by the local log-signal slope,
    # can shift a crossing by more than the time tolerance is refined even
    # when the defect is below the signal-scale ratio C*signal_error_ratio.
    visibility_time_gate: bool = False
    # Proactive conditioning guard: when the estimated FP32 log-signal noise
    # divided by the local slope already exceeds the time tolerance, the
    # interval is re-evaluated in FP64 BEFORE acceptance (not only after the
    # subdivision budget is exhausted). sigma_L = rel + abs * exp(-L).
    precision_condition_guard: bool = False
    precision_noise_rel: float = 1e-6
    precision_noise_abs: float = 1e-7
    precision_condition_dt: float = 1e-4
    # Execution switches formerly selected only through environment variables.
    # None keeps the environment / legacy default; True/False overrides it for
    # this process (they change speed, never the accepted events).
    # Rule at the time-resolution floor (interval width <= min_dt AND the FP64
    # precision fallback already tried).  'raise' (legacy) aborts the run.
    # 'record_and_continue' accepts the two-half (finer) embedded solution for
    # those pixels -- its event times lie inside an interval of width <= min_dt,
    # far below time_error_tolerance; what cannot be certified there is the
    # coarse/fine agreement (typically a grazing crossing) -- and records every
    # such pixel in diagnostics.floor_accepted.  More than
    # max_floor_accepted_pixels in one run still aborts, so a systematic failure
    # is never absorbed.  Depth-limit (h > min_dt) and capacity failures,
    # and runs without precision_fallback, always raise.
    floor_policy: str = 'raise'
    max_floor_accepted_pixels: int = 64
    fast_endpoints: Optional[bool] = None
    eager_take: Optional[bool] = None

    def validate(self):
        positive=(self.base_dt,self.min_dt,self.time_error_tolerance,
                  self.contrast_positive,self.contrast_negative,self.signal_error_ratio)
        if not all(math.isfinite(x) and x>0 for x in positive):
            raise ValueError("event-time intervals, thresholds and tolerances must be positive finite")
        if self.min_dt>self.base_dt or self.max_subdivision_depth<1 or self.tile_size not in {8,16}:
            raise ValueError("invalid event-time grid or tile size")
        if self.error_safety_factor<1 or self.max_events_per_pixel<1 or self.max_cached_times<3:
            raise ValueError("invalid event-time safety/capacity/cache limit")
        if not 0<self.visibility_bracket_dt<=self.time_error_tolerance:
            raise ValueError("visibility bracket cannot exceed the requested time tolerance")
        if self.visibility_acceptance not in {'bracket','embedded_quarters'}:
            raise ValueError('Unknown visibility acceptance policy')
        if self.floor_policy not in {'raise','record_and_continue'} or self.max_floor_accepted_pixels<0:
            raise ValueError('floor_policy must be raise|record_and_continue and max_floor_accepted_pixels >= 0')
        if self.visibility_cues not in {'all','dominant'}:
            raise ValueError('Unknown visibility cue policy')

    @classmethod
    def from_mapping(cls, mapping):
        names={f.name for f in fields(cls)}
        unknown=set(mapping)-names
        if unknown:
            raise ValueError(f"unknown event_time keys: {sorted(unknown)}")
        cfg=cls(**mapping);cfg.validate();return cfg


@dataclass
class EventTimeDiagnostics(AdaptiveDiagnostics):
    accept_policy: str = "per_pixel_embedded_crossings_with_visibility_brackets"
    error_estimator: str = "empirical_not_certified"
    n_time_refined_pixels: int = 0
    n_visibility_refined_pixels: int = 0
    n_alias_refined_pixels: int = 0
    n_visibility_bracket_pixels: int = 0
    n_visibility_verification_pixels: int = 0
    n_visibility_verified_pixels: int = 0
    n_quality_unresolved_pixels: int = 0
    n_gpu_control_intervals: int = 0
    n_zero_event_refined_pixels: int = 0
    n_precision_fallback_intervals: int = 0
    n_precision_fallback_pixels: int = 0
    n_precision_resolved_pixels: int = 0
    n_precision_queries: int = 0
    n_precision_condition_pixels: int = 0
    n_floor_accepted_pixels: int = 0
    floor_accepted: list = field(default_factory=list)
    max_accepted_embedded_time_error: float = 0.0
    max_cache_entries: int = 0
    query_reference_dt: float = 5e-4
    query_ffe_by_time_bin: list = field(default_factory=list)
    query_timeline: list = field(default_factory=list)

    @property
    def p95_Q(self):
        if not self.query_ffe_by_time_bin:return float('nan')
        values=sorted(self.query_ffe_by_time_bin)
        return float(values[max(0,math.ceil(.95*len(values))-1)])

    @property
    def p95_total_Q(self):
        return self.p95_Q


def _empty(device):
    return EventBatch(torch.empty(0,device=device,dtype=torch.int32),
                      torch.empty(0,device=device,dtype=torch.int32),
                      torch.empty(0,device=device,dtype=torch.float64),
                      torch.empty(0,device=device,dtype=torch.int8))


class SparseSignalCache:
    """GPU tile coverage and exact timestamp cache, bounded independently of duration."""
    names=("log_luminance","dlog_luminance_dt","alpha","dalpha_dt",
           "contributor_count","dominant_contributor","visibility_signature",
           "potential_contributor_count")

    def __init__(self, render, initial, cfg, diag, start_time=None, end_time=None):
        self.render,self.cfg,self.diag=render,cfg,diag
        self.H,self.W=initial.log_luminance.shape
        self.device=initial.log_luminance.device
        self.nx=(self.W+cfg.tile_size-1)//cfg.tile_size
        self.ny=(self.H+cfg.tile_size-1)//cfg.tile_size
        yy=torch.arange(self.H,device=self.device)[:,None]
        xx=torch.arange(self.W,device=self.device)[None,:]
        self.pixel_tile=(yy//cfg.tile_size*self.nx+xx//cfg.tile_size).reshape(-1)
        self.areas=torch.bincount(self.pixel_tile,minlength=self.nx*self.ny)
        self.entries={}
        self.coverage_counts={}
        self.compact=os.environ.get('EVENTGS_QUERY_CACHE','legacy')=='compact'
        if self.compact:
            local=torch.arange(cfg.tile_size**2,device=self.device)
            tiles=torch.arange(self.nx*self.ny,device=self.device)[:,None]
            px=tiles.remainder(self.nx)*cfg.tile_size+local.remainder(cfg.tile_size)
            py=tiles.div(self.nx,rounding_mode='floor')*cfg.tile_size+local.div(cfg.tile_size,rounding_mode='floor')
            self.tile_pixels=torch.where((px<self.W)&(py<self.H),py*self.W+px,-1)
        self.start_time=start_time
        # Endpoints of every pending (ancestor) interval are protected from
        # eviction. A child interval's pixels are a subset of its parent's,
        # and its endpoints are parent endpoints/midpoints, so a protected
        # entry is guaranteed to cover them (no coverage test or sync needed).
        self.protected={}
        self.fast_endpoints=os.environ.get('EVENTGS_FAST_ENDPOINTS','0')=='1'
        self._invalid=None
        if start_time is not None:
            diag.query_ffe_by_time_bin=[0.]*int(math.ceil((end_time-start_time)/diag.query_reference_dt-1e-10))

    def seed(self,t,out):
        self.entries[float(t)]=(out,torch.ones(self.nx*self.ny,device=self.device,dtype=torch.bool))
        self.coverage_counts[float(t)]=self.nx*self.ny

    def protect(self,*times):
        for t in times:self.protected[float(t)]=self.protected.get(float(t),0)+1

    def release(self,*times):
        for t in times:
            k=float(t);c=self.protected.get(k,0)-1
            if c>0:self.protected[k]=c
            else:self.protected.pop(k,None)

    def check_valid(self):
        if self._invalid is not None:
            bad=bool(self._invalid);self._invalid=None
            if bad:raise ValueError('invalid sparse render detected in deferred finite check')

    def _evict_one(self):
        for k in self.entries:
            if k not in self.protected:
                self.entries.pop(k);self.coverage_counts.pop(k,None);return
        # Every cached time is an active endpoint: grow (bounded by depth).

    def query(self,t,idx,*,ensure_only=False,known=False):
        key=float(t)
        entry=self.entries.get(key)
        if known and self.fast_endpoints and entry is not None and key in self.protected and not ensure_only:
            return signal_take({name:getattr(entry[0],name) for name in self.names},idx,
                compiled=self.cfg.compile_interval_features)
        if entry is not None and self.coverage_counts.get(key)==self.nx*self.ny:
            if ensure_only:return
            out=entry[0]
            return signal_take({name:getattr(out,name) for name in self.names},idx,
                compiled=self.cfg.compile_interval_features)
        desired=torch.zeros(self.nx*self.ny,device=self.device,dtype=torch.bool)
        if self.cfg.sparse_queries:
            desired[self.pixel_tile[idx]]=True
        else:
            desired.fill_(True)
        missing=desired if entry is None else desired & ~entry[1]
        tiles=torch.where(missing)[0]
        if tiles.numel():
            out=self.render(t,tile_ids=tiles)
            coverage=missing[self.pixel_tile].reshape(self.H,self.W)
            if self.compact:
                pixels=self.tile_pixels[tiles].reshape(-1)
                pixel_indices=pixels[pixels>=0]
                source=signal_take({name:getattr(out,name) for name in self.names},pixel_indices,
                    compiled=self.cfg.compile_interval_features)
                if out.log_luminance.shape!=(self.H,self.W) or out.dlog_luminance_dt.shape!=(self.H,self.W):
                    raise ValueError(f'invalid sparse render at {t}')
                finite=torch.isfinite(source['log_luminance']).all() & torch.isfinite(source['dlog_luminance_dt']).all()
                if self.fast_endpoints:
                    # Same finiteness requirement, checked once per base
                    # interval instead of synchronizing after every render.
                    self._invalid=~finite if self._invalid is None else self._invalid|~finite
                elif not bool(finite):
                    raise ValueError(f'invalid sparse render at {t}')
            else:
                pixel_indices=torch.where(coverage.reshape(-1))[0]
                for name in ("log_luminance","dlog_luminance_dt"):
                    value=getattr(out,name)
                    if value.shape!=(self.H,self.W) or not bool(torch.isfinite(value[coverage]).all()):
                        raise ValueError(f"invalid sparse render {name} at {t}")
            if entry is None:
                entry=(out,missing.clone())
                if len(self.entries)>=self.cfg.max_cached_times:
                    # Exact cache eviction only affects cost, never substitutes values.
                    if self.fast_endpoints:self._evict_one()
                    else:
                        evicted=next(iter(self.entries))
                        self.entries.pop(evicted)
                        self.coverage_counts.pop(evicted,None)
                self.entries[key]=entry
                self.coverage_counts[key]=int(tiles.numel())
            else:
                if not self.compact:
                    source=signal_take({name:getattr(out,name) for name in self.names},pixel_indices,
                        compiled=self.cfg.compile_interval_features)
                for name in self.names:
                    dest,src=getattr(entry[0],name),source[name]
                    if dest is not None and src is not None:
                        if dest.is_contiguous():dest.view(-1).index_copy_(0,pixel_indices,src)
                        else:dest[coverage]=src
                entry[1].logical_or_(missing)
                self.coverage_counts[key]+=int(tiles.numel())
            area=int(pixel_indices.numel())
            if self.cfg.record_leaves:
                self.diag.query_timeline.append(dict(time=float(t),tiles=int(tiles.numel()),pixels=area))
            self.diag.n_queries+=1
            self.diag.endpoint_query_ffe+=area/(self.H*self.W)
            if self.start_time is not None:
                # An endpoint belongs to the preceding fixed 500us bin;
                # this keeps Q independent of the controller's chosen step.
                slot=max(0,min(len(self.diag.query_ffe_by_time_bin)-1,
                    math.ceil((t-self.start_time)/self.diag.query_reference_dt-1e-10)-1))
                self.diag.query_ffe_by_time_bin[slot]+=area/(self.H*self.W)
            self.diag.n_full_frame_renders+=int(area==self.H*self.W)
            self.diag.n_roi_renders+=int(area!=self.H*self.W)
            self.diag.max_cache_entries=max(self.diag.max_cache_entries,len(self.entries))
        out=entry[0]
        if ensure_only:return
        return signal_take({name:getattr(out,name) for name in self.names},idx,
            compiled=self.cfg.compile_interval_features)

    def retain(self,t):
        entry=self.entries.get(float(t))
        count=self.coverage_counts.get(float(t),0)
        self.entries.clear()
        self.coverage_counts.clear()
        if entry is not None:
            self.entries[float(t)]=entry
            self.coverage_counts[float(t)]=count

    def query_precise(self,t,idx):
        """Bill every FP64 tile reevaluation; never overwrite the FP32 cache.

        Sensor reference/ordinal state is carried unchanged into the retry.
        FP64 approximates the same mathematical GS signal, rather than using
        an increased event tolerance or a different threshold definition.
        """
        tiles=torch.unique(self.pixel_tile[idx]) if self.cfg.sparse_queries else torch.arange(
            self.nx*self.ny,device=self.device)
        out=self.render.render_precise(t,tile_ids=tiles)
        sample=signal_take({name:getattr(out,name) for name in self.names},idx,
            compiled=self.cfg.compile_interval_features)
        for name in ('log_luminance','dlog_luminance_dt'):
            value=sample[name]
            if value.dtype!=torch.float64 or not bool(torch.isfinite(value).all()):
                raise ValueError('Precision fallback requires finite FP64 scalar/JVP reevaluation')
        area=int(self.areas[tiles].sum());ffe=area/(self.H*self.W)
        self.diag.n_queries+=1;self.diag.n_precision_queries+=1
        self.diag.endpoint_query_ffe+=ffe
        self.diag.n_full_frame_renders+=int(area==self.H*self.W)
        self.diag.n_roi_renders+=int(area!=self.H*self.W)
        if self.cfg.record_leaves:
            self.diag.query_timeline.append(dict(time=float(t),tiles=int(tiles.numel()),pixels=area,precision='float64'))
        if self.start_time is not None:
            slot=max(0,min(len(self.diag.query_ffe_by_time_bin)-1,
                math.ceil((t-self.start_time)/self.diag.query_reference_dt-1e-10)-1))
            self.diag.query_ffe_by_time_bin[slot]+=ffe
        return sample


def _ordered_events(ev):
    if not ev.t.numel():return ev
    order=torch.argsort(ev.x,stable=True)
    return EventBatch(ev.x[order],ev.y[order],ev.t[order],ev.p[order])


def _compare_crossings(coarse, fine, n):
    """Compare every same-pixel ordinal, not just matched/surviving events."""
    coarse,fine=_ordered_events(coarse),_ordered_events(fine)
    cc=torch.bincount(coarse.x.long(),minlength=n)
    fc=torch.bincount(fine.x.long(),minlength=n)
    same=cc==fc
    err=torch.zeros(n,device=cc.device,dtype=torch.float64)
    bad=~same
    if coarse.t.numel() and fine.t.numel():
        ckeep=same[coarse.x.long()];fkeep=same[fine.x.long()]
        ci=coarse.x[ckeep].long()
        dt=(coarse.t[ckeep]-fine.t[fkeep]).abs()
        err.scatter_reduce_(0,ci,dt,reduce="amax",include_self=True)
        pol=coarse.p[ckeep]!=fine.p[fkeep]
        bad[ci[pol]]=True
    err[bad]=float("inf")
    return err


def simulate_event_time(render, *, start_time, end_time, cfg: EventTimeConfig,
                        initial_state: Optional[EventState]=None,
                        initial_output: Optional[TangentRenderOutput]=None):
    """Generate events directly from scalar/tangent sparse renders.

    render(t, tile_ids=...) returns full-shaped scalar arrays with the requested
    tiles filled. No RGB intermediate is used. State is committed per pixel
    only after local acceptance; rejected trial events never leak into output.
    """
    cfg.validate()
    for key,env in (('fast_endpoints','EVENTGS_FAST_ENDPOINTS'),('eager_take','EVENTGS_EAGER_TAKE')):
        if getattr(cfg,key) is not None:os.environ[env]='1' if getattr(cfg,key) else '0'
    if cfg.precision_fallback and not callable(getattr(render,'render_precise',None)):
        raise ValueError('precision_fallback requires a renderer with render_precise')
    if not math.isfinite(start_time+end_time) or end_time<=start_time:
        raise ValueError("invalid simulation interval")
    diag=EventTimeDiagnostics(query_cost_mode="full_frame_equivalent")
    init=render(start_time) if initial_output is None else initial_output
    if not bool(torch.isfinite(init.log_luminance).all() & torch.isfinite(init.dlog_luminance_dt).all()):
        raise ValueError("invalid initial scalar signal")
    if initial_output is None:
        diag.n_queries=diag.n_initialization_queries=diag.n_full_frame_renders=1
        diag.endpoint_query_ffe=diag.initialization_query_ffe=1.
    cache=SparseSignalCache(render,init,cfg,diag,start_time,end_time);cache.seed(start_time,init)
    H,W=init.log_luminance.shape;device=init.log_luminance.device
    all_idx=torch.arange(H*W,device=device)
    if initial_state is None:
        state=EventState(init.log_luminance.double().clone(),
                         torch.full((H,W),start_time,device=device,dtype=torch.float64),True)
    else:
        if initial_state.reference_signal.shape!=(H,W):raise ValueError("state shape mismatch")
        state=EventState(initial_state.reference_signal.to(device=device,dtype=torch.float64).clone(),
                         initial_state.last_event_time.to(device=device,dtype=torch.float64).clone(),True)
    ref,last=state.reference_signal.reshape(-1),state.last_event_time.reshape(-1)
    parts=[]
    C=min(cfg.contrast_positive,cfg.contrast_negative)
    from evroot.time_models.interval_features import interval_features,compiled_interval_features
    feature_fn=compiled_interval_features() if cfg.compile_interval_features and device.type=='cuda' else interval_features
    controls=(cfg.contrast_positive,cfg.contrast_negative,cfg.error_safety_factor,cfg.signal_error_ratio,cfg.flat_probe_ratio)
    reuse_indices=os.environ.get('EVENTGS_CONTROLLER_INDEX','legacy')=='compact'
    defer_statistics=reuse_indices and device.type=='cuda'
    pending_statistics={}
    def add_statistic(name,value):
        if defer_statistics and isinstance(value,Tensor):
            pending_statistics.setdefault(name,[]).append(value.reshape(()).double())
        else:setattr(diag,name,getattr(diag,name)+int(value))
    def record_error(value):
        if defer_statistics:pending_statistics.setdefault('max_accepted_embedded_time_error',[]).append(value.double())
        else:diag.max_accepted_embedded_time_error=max(diag.max_accepted_embedded_time_error,float(value))
    def flush_statistics():
        if not pending_statistics:return
        names=list(pending_statistics)
        values=torch.stack([torch.stack(pending_statistics[name]).max() if name=='max_accepted_embedded_time_error'
            else torch.stack(pending_statistics[name]).sum() for name in names]).cpu().tolist()
        for name,value in zip(names,values):
            if name=='max_accepted_embedded_time_error':setattr(diag,name,max(getattr(diag,name),value))
            else:setattr(diag,name,getattr(diag,name)+int(value))
        pending_statistics.clear()
    if cfg.compile_interval_features and device.type=='cuda':
        controls=torch.tensor(controls,device=device,dtype=torch.float64)

    def visibility_gate(eps_v,la_v,lm_v,lb_v,da_v,dm_v,db_v,h_v):
        """Signal defect large enough to move a crossing beyond the tolerance.

        The defect already includes the safety factor. Dividing by a robust
        local slope converts it to a time displacement J/|L'|; the original
        signal-scale ratio remains as an additional (OR) trigger."""
        signal=eps_v>C*cfg.signal_error_ratio
        if not cfg.visibility_time_gate:return signal
        slope=torch.maximum((lb_v-la_v).abs()/h_v,torch.minimum(torch.minimum(da_v.abs(),dm_v.abs()),db_v.abs())).clamp_min(1e-6)
        return signal|(eps_v/slope>cfg.time_error_tolerance)

    def solve(a,b,local,t0,t1,linear=False):
        la,lb=a["log_luminance"].double(),b["log_luminance"].double()
        da=a["dlog_luminance_dt"].double();db=b["dlog_luminance_dt"].double()
        if linear:da=db=(lb-la)/(t1-t0)
        return solve_hermite_gpu(la[None],da[None],lb[None],db[None],local,t0,t1,
            contrast_positive=cfg.contrast_positive,contrast_negative=cfg.contrast_negative,
            max_events_per_pixel=cfg.max_events_per_pixel,complete_polynomial=True,sort_output=False,validate_inputs=False)

    def select(sample,mask):return signal_take(sample,mask,compiled=cfg.compile_interval_features)
    def indices(mask):return torch.where(mask)[0] if reuse_indices else mask
    def nonempty(selection):return bool(selection.numel()) if selection.dtype!=torch.bool else bool(selection.any())

    def commit(result, idx, keep):
        if reuse_indices:
            positions=torch.where(keep)[0]
            kept=idx[positions]
            event_positions=torch.where(keep[result.events.x.long()])[0]
            local=result.events.x[event_positions].long()
            glob=idx[local]
            if glob.numel():parts.append(EventBatch(glob.remainder(W).int(),(glob//W).int(),
                result.events.t[event_positions],result.events.p[event_positions]))
            ref[kept]=result.reference_signal.reshape(-1)[positions]
            last[kept]=result.last_event_time.reshape(-1)[positions]
            return
        ev=result.events;take=keep[ev.x.long()]
        glob=idx[ev.x[take].long()]
        if glob.numel():parts.append(EventBatch(glob.remainder(W).int(),(glob//W).int(),ev.t[take],ev.p[take]))
        ref[idx[keep]]=result.reference_signal.reshape(-1)[keep]
        last[idx[keep]]=result.last_event_time.reshape(-1)[keep]

    reference_only=[False]   # force the reference (non-integrated) solver for floor re-solves

    def floor_ok(count,h,precise):
        return (cfg.floor_policy=='record_and_continue' and precise and h<=cfg.min_dt*1.01
                and diag.n_floor_accepted_pixels+count<=cfg.max_floor_accepted_pixels)

    def refine(idx,t0,t1,depth,precise=False):
        if not idx.numel():return
        diag.max_depth=max(diag.max_depth,depth)
        h=t1-t0;mid=.5*(t0+t1)
        if precise:
            query=cache.query_precise
            a,b=query(t0,idx),query(t1,idx)
            m=query(mid,idx)
            return _refine_body(idx,t0,t1,depth,precise,h,mid,query,a,b,m)
        query=cache.query
        a,b=query(t0,idx,known=True),query(t1,idx,known=True)
        m=query(mid,idx)
        cache.protect(t0,mid,t1)
        try:
            return _refine_body(idx,t0,t1,depth,precise,h,mid,query,a,b,m)
        finally:
            cache.release(t0,mid,t1)

    def _refine_body(idx,t0,t1,depth,precise,h,mid,query,a,b,m):
        feature_h=(torch.full((),h,device=device,dtype=torch.float64) if reuse_indices else
            torch.tensor(h,device=device,dtype=torch.float64)) if cfg.compile_interval_features and device.type=='cuda' else h
        eps,risk,visibility,flat,latent,potential_available,la,lb,lm,da,db,dm=feature_fn(
            a,b,m,ref[idx],feature_h,controls,cfg.visibility_aware,cfg.visibility_cues)
        if (cfg.precision_condition_guard and not precise and cfg.precision_fallback
                and h<=cfg.precision_condition_dt):
            sigma=cfg.precision_noise_rel+cfg.precision_noise_abs*torch.exp(-torch.minimum(la,lb))
            slope=torch.maximum((lb-la).abs()/h,torch.minimum(da.abs(),db.abs())).clamp_min(1e-12)
            ill=risk&(sigma/slope>cfg.time_error_tolerance)
            if bool(ill.any()):
                diag.n_precision_condition_pixels+=int(ill.sum())
                refine(idx[ill],t0,t1,depth,precise=True)
                rest=idx[~ill]
                if rest.numel():refine(rest,t0,t1,depth)
                return
        alias=torch.zeros_like(risk)
        probed_event_risk=torch.zeros_like(risk)
        # Visibility defects already trigger local bisection below. Reserve
        # extra quarter queries for the aliasing case that midpoint tests
        # cannot see, rather than paying twice for an observed change.
        probe=(flat & latent) if cfg.quarter_probe else torch.zeros_like(risk)
        if depth==0 and not potential_available and hasattr(render,"interval_support_tiles"):
            support=render.interval_support_tiles(t0,t1,changed_only=True)
            if support is not None:
                # This fallback applies only to renderers that do not expose
                # per-pixel potential contributors.  Native contributor cues
                # are more local and must never be masked by tile membership.
                probe |= flat & support[cache.pixel_tile[idx]]
        if depth==0 and bool(probe.any()) and h>2*cfg.min_dt:
            ip=idx[probe]
            for fraction in (.25,.75):
                q=query(t0+fraction*h,ip)
                s=torch.tensor(fraction,device=device,dtype=torch.float64)
                pred=hermite_eval(s,la[probe],da[probe],lb[probe],db[probe],h)
                observed=q["log_luminance"].double()
                delta=(observed-pred).abs()
                alias[probe]|=delta>C*cfg.signal_error_ratio
                local_reference=ref[ip]
                probed_event_risk[probe]|=(
                    (observed>=local_reference+cfg.contrast_positive-2e-6)
                    | (observed<=local_reference-cfg.contrast_negative+2e-6)
                )
        # A large interpolation defect is relevant to event generation only
        # when the interval or an actual safety sample can reach a threshold.
        # This avoids recursively fitting harmless sub-threshold appearance
        # changes while retaining probes that reveal a hidden crossing.
        risk |= probed_event_risk
        alias &= risk
        # Only explicitly risky pixels incur root solving or finer-time queries.
        candidate=risk|alias
        can_split=h>cfg.min_dt*1.01 and depth<cfg.max_subdivision_depth
        preliminary=alias.clone()
        if cfg.visibility_acceptance=='bracket':
            preliminary|=(visibility & visibility_gate(eps,la,lm,lb,da,dm,db,h) & (h>cfg.visibility_bracket_dt) & risk)
        deferred=idx[:0]
        preliminary_selection=indices(preliminary) if can_split else idx[:0]
        if can_split and nonempty(preliminary_selection):
            add_statistic('n_visibility_refined_pixels',(preliminary & visibility).sum())
            add_statistic('n_alias_refined_pixels',(preliminary & alias).sum())
            deferred=idx[preliminary_selection]
            candidate &= ~preliminary
        candidate_selection=indices(candidate)
        if not nonempty(candidate_selection):
            if deferred.numel():
                refine(deferred,t0,mid,depth+1)
                refine(deferred,mid,t1,depth+1)
            diag.n_accepted_intervals+=1
            return
        monotone_mid=(lm>=torch.minimum(la,lb)-2e-6)&(lm<=torch.maximum(la,lb)+2e-6)
        direct_bracket=candidate & visibility & monotone_mid & (h<=cfg.visibility_bracket_dt)
        bracket_selection=indices(direct_bracket)
        if nonempty(bracket_selection):
            bi=idx[bracket_selection]
            linear=solve(select(a,bracket_selection),select(b,bracket_selection),
                EventState(ref[bi].reshape(1,-1).clone(),last[bi].reshape(1,-1).clone(),True),
                t0,t1,linear=True)
            if linear.unresolved:raise RuntimeError('event capacity exhausted in visibility bracket')
            commit(linear,bi,torch.ones(bi.numel(),device=device,dtype=torch.bool))
            diag.n_visibility_bracket_pixels+=int(bi.numel())
            candidate &= ~direct_bracket
            candidate_selection=indices(candidate)
            if not nonempty(candidate_selection):
                if deferred.numel():
                    refine(deferred,t0,mid,depth+1)
                    refine(deferred,mid,t1,depth+1)
                return
        ii=idx[candidate_selection];aa,bb,mm=(select(s,candidate_selection) for s in (a,b,m))
        local=EventState(ref[ii].reshape(1,-1).clone(),last[ii].reshape(1,-1).clone(),True)
        integrated=(device.type=='cuda' and cfg.fused_crossings and cfg.visibility_acceptance=='bracket'
            and cfg.fail_on_unresolved and not cfg.record_leaves
            and os.environ.get('EVENTGS_GPU_INTERVAL_CONTROL','0')=='1' and not reference_only[0])
        if integrated:
            diag.n_gpu_control_intervals+=1
            from evroot.time_models.gpu_interval_control import control_interval
            vis=visibility[candidate_selection]
            cs=candidate_selection
            defect=vis & visibility_gate(eps[cs],la[cs],lm[cs],lb[cs],da[cs],dm[cs],db[cs],h) & (h>cfg.visibility_bracket_dt)
            events,new_ref,new_last,split_indices,error,packet=control_interval(aa,mm,bb,local.reference_signal,
                local.last_event_time,alias[candidate_selection],defect,vis,t0,t1,cfg,
                uncertainty=eps[candidate_selection])
            if len(events):
                glob=ii[events.x.long()]
                parts.append(EventBatch(glob.remainder(W).int(),(glob//W).int(),events.t,events.p))
            ref[ii]=new_ref;last[ii]=new_last
            if packet[2]:
                diag.n_accepted_intervals+=1
                diag.anchor_correction_count+=int(packet[6])
                diag.max_accepted_embedded_time_error=max(diag.max_accepted_embedded_time_error,packet[7])
            if packet[1] and not can_split:
                if cfg.precision_fallback and not precise:
                    retry=ii[split_indices]
                    diag.n_precision_fallback_intervals+=1
                    diag.n_precision_fallback_pixels+=int(retry.numel())
                    refine(retry,t0,t1,depth,precise=True)
                    diag.n_precision_resolved_pixels+=int(retry.numel())
                    return
                if floor_ok(int(packet[1]),h,precise):
                    # Re-solve only these pixels with the reference solver, which
                    # applies (and records) the floor rule pixel by pixel.
                    reference_only[0]=True
                    try:refine(ii[split_indices],t0,t1,depth,precise=True)
                    finally:reference_only[0]=False
                    return
                diag.n_quality_unresolved_pixels+=int(packet[1]);diag.n_forced_by_error+=1
                raise RuntimeError(f'event-time quality unresolved: {int(packet[1])} pixels on [{t0},{t1}]')
            if packet[1]:
                diag.n_time_refined_pixels+=int(packet[3]);diag.n_visibility_refined_pixels+=int(packet[4])
                diag.n_alias_refined_pixels+=int(packet[5])
                diag.n_zero_event_refined_pixels+=int(packet[8])
            children=torch.cat((deferred,ii[split_indices]))
            if children.numel():
                refine(children,t0,mid,depth+1);refine(children,mid,t1,depth+1)
            return
        if cfg.fused_crossings:
            fine,error=solve_embedded_hermite_gpu(aa['log_luminance'].double()[None],aa['dlog_luminance_dt'].double()[None],
                mm['log_luminance'].double()[None],mm['dlog_luminance_dt'].double()[None],
                bb['log_luminance'].double()[None],bb['dlog_luminance_dt'].double()[None],local,t0,t1,
                contrast_positive=cfg.contrast_positive,contrast_negative=cfg.contrast_negative,
                max_events_per_pixel=cfg.max_events_per_pixel,defer_statistics=defer_statistics)
            coarse_overflow=fine.overflow_mask
        else:
            coarse=solve(aa,bb,local,t0,t1)
            first=solve(aa,mm,local,t0,mid)
            second=solve(mm,bb,EventState(first.reference_signal,first.last_event_time,True),mid,t1)
            fine_events=EventBatch.concat([first.events,second.events]) if (len(first.events)+len(second.events)) else _empty(device)
            fine=type(second)(fine_events,second.reference_signal,second.last_event_time,
                max(first.max_events_in_pixel,second.max_events_in_pixel),first.overflow or second.overflow,
                first.overflow_mask|second.overflow_mask,first.event_risk_mask|second.event_risk_mask,
                first.anchor_correction_count+second.anchor_correction_count,first.unresolved or second.unresolved)
            error=_compare_crossings(coarse.events,fine.events,ii.numel())
            coarse_overflow=coarse.overflow_mask
        timed=cfg.error_safety_factor*error>cfg.time_error_tolerance
        # For actual crossings, compare their times directly. A large signal
        # defect alone is not evidence of a large event-time error.
        vis=visibility[candidate_selection]
        # Event-time agreement is the primary acceptance criterion. Signal
        # defect alone must not reject an interval when both embedded solvers
        # agree that no threshold is reached. It remains a refinement trigger
        # when renderer-native visibility cues indicate a regime change.
        cs=candidate_selection
        visibility_defect=vis & visibility_gate(eps[cs],la[cs],lm[cs],lb[cs],da[cs],dm[cs],db[cs],h) & (h>cfg.visibility_bracket_dt)
        verified=torch.zeros_like(timed)
        quarter_result=None
        split=timed|alias[candidate_selection]
        zero_ambiguous=torch.zeros_like(timed)
        if cfg.zero_event_guard:
            lo,hi=hermite_value_bounds(aa['log_luminance'].double(),aa['dlog_luminance_dt'].double(),
                bb['log_luminance'].double(),bb['dlog_luminance_dt'].double(),h)
            clearance=torch.minimum(local.reference_signal.reshape(-1)+cfg.contrast_positive-hi,
                lo-(local.reference_signal.reshape(-1)-cfg.contrast_negative)).clamp_min(0)
            if cfg.fused_crossings:zero=~fine.event_risk_mask.reshape(-1)
            else:
                counts=torch.zeros(ii.numel(),device=device,dtype=torch.int32)
                counts.scatter_add_(0,fine.events.x.long(),torch.ones_like(fine.events.x,dtype=torch.int32))
                zero=counts==0
            # Both embedded event lists being empty does not establish that
            # the true curve stays on one side of a nearby threshold. The
            # existing signal uncertainty must also clear that threshold.
            # The 2e-6 guard is the same log-signal roundoff guard as risk.
            zero_ambiguous=zero & (eps[candidate_selection]>clearance+2e-6)
            # A numerical/visibility step can make the symmetric defect
            # non-vanishing even while moving AWAY from the threshold.
            # Inside the configured small time bracket also require the
            # sampled range plus local motion to reach a threshold. This is
            # empirical; it does not bound arbitrary unobserved pulses.
            if h<=cfg.visibility_bracket_dt:
                # Expanding endpoint values by h*|L'| extrapolates a future
                # crossing into a monotone subthreshold interval. Certify
                # both fine cubics' monotonicity with the sufficient
                # Fritsch--Carlson disk condition before using that dilation.
                def monotone_half(y0,d0,y1,d1):
                    secant=(y1-y0)/(h/2)
                    flat=(secant==0)&(d0==0)&(d1==0)
                    safe=torch.where(secant!=0,secant,torch.ones_like(secant))
                    alpha,beta=d0/safe,d1/safe
                    return flat|((secant!=0)&(alpha>=0)&(beta>=0)&(alpha.square()+beta.square()<=9))
                y0,ym,y1=(v['log_luminance'].double() for v in (aa,mm,bb))
                d0,dm_,d1=(v['dlog_luminance_dt'].double() for v in (aa,mm,bb))
                monotone=monotone_half(y0,d0,ym,dm_)&monotone_half(ym,dm_,y1,d1)&((ym-y0)*(y1-ym)>=0)
                local_motion=h/4*torch.maximum(torch.maximum(da[candidate_selection].double().abs(),
                    dm[candidate_selection].double().abs()),db[candidate_selection].double().abs())
                upper=torch.maximum(torch.maximum(la[candidate_selection].double(),lm[candidate_selection].double()),lb[candidate_selection].double())+local_motion
                lower=torch.minimum(torch.minimum(la[candidate_selection].double(),lm[candidate_selection].double()),lb[candidate_selection].double())-local_motion
                possible=(upper>=local.reference_signal.reshape(-1)+cfg.contrast_positive-2e-6)|(
                    lower<=local.reference_signal.reshape(-1)-cfg.contrast_negative+2e-6)
                zero_ambiguous &= possible
                zero_ambiguous &= ~monotone
            split|=zero_ambiguous
        if cfg.visibility_acceptance=='bracket':
            split|=visibility_defect
        else:
            # Contributor changes can be smooth and harmless. Before forcing
            # a tiny time bracket, independently verify the event ordinals at
            # a second embedded level. This remains an empirical estimator;
            # disagreement still bisects and actual jumps retain the small
            # monotone bracket path above.
            verified=visibility_defect & ~split & ~fine.overflow_mask.reshape(-1) & ~coarse_overflow.reshape(-1)
            if bool(verified.any()):
                jj=ii[verified]
                qa,qm,qb=(select(s,verified) for s in (aa,mm,bb))
                q1=query(t0+h*.25,jj);q3=query(t0+h*.75,jj)
                state_q=EventState(ref[jj].reshape(1,-1).clone(),last[jj].reshape(1,-1).clone(),True)
                def embedded(left,center,right,state,left_t,right_t):
                    return solve_embedded_hermite_gpu(
                        left['log_luminance'].double()[None],left['dlog_luminance_dt'].double()[None],
                        center['log_luminance'].double()[None],center['dlog_luminance_dt'].double()[None],
                        right['log_luminance'].double()[None],right['dlog_luminance_dt'].double()[None],
                        state,left_t,right_t,contrast_positive=cfg.contrast_positive,
                        contrast_negative=cfg.contrast_negative,max_events_per_pixel=cfg.max_events_per_pixel)
                first,_=embedded(qa,q1,qm,state_q,t0,mid)
                second,_=embedded(qm,q3,qb,EventState(first.reference_signal,first.last_event_time,True),mid,t1)
                quartet=EventBatch.concat([first.events,second.events]) if len(first.events)+len(second.events) else _empty(device)
                event_keep=verified[fine.events.x.long()]
                local_ids=verified.long().cumsum(0)-1
                original=EventBatch(local_ids[fine.events.x[event_keep].long()].int(),fine.events.y[event_keep],
                    fine.events.t[event_keep],fine.events.p[event_keep])
                quarter_error=_compare_crossings(original,quartet,jj.numel())
                overflow=first.overflow_mask|second.overflow_mask
                error[verified]=torch.maximum(error[verified],quarter_error)
                split[verified]|=(cfg.error_safety_factor*quarter_error>cfg.time_error_tolerance)|overflow.reshape(-1)
                quarter_result=type(fine)(quartet,second.reference_signal,second.last_event_time,
                    max(first.max_events_in_pixel,second.max_events_in_pixel),bool(overflow.any()),overflow,
                    first.event_risk_mask|second.event_risk_mask,
                    first.anchor_correction_count+second.anchor_correction_count,bool(overflow.any()))
                diag.n_visibility_verification_pixels+=int(jj.numel())
        split|=fine.overflow_mask.reshape(-1)|coarse_overflow.reshape(-1)
        keep=~split
        keep_selection=indices(keep)
        if nonempty(keep_selection):
            commit(fine,ii,keep & ~verified)
            if quarter_result is not None:
                commit(quarter_result,ii[verified],keep[verified])
                add_statistic('n_visibility_verified_pixels',keep[verified].sum())
            record_error(error[keep_selection].max())
            add_statistic('anchor_correction_count',fine.anchor_correction_count)
            diag.n_accepted_intervals+=1
        if cfg.record_leaves:
            diag.leaves.append(dict(t0=t0,t1=t1,depth=depth,pixels=int(ii.numel()),
                refine_pixels=int(split.sum()),visibility_pixels=int(vis.sum()),
                max_time_error=float(error.max()),max_signal_error=float(eps.max())))
        split_selection=indices(split)
        if not nonempty(split_selection):
            if deferred.numel():
                refine(deferred,t0,mid,depth+1)
                refine(deferred,mid,t1,depth+1)
            return
        can_split=h>cfg.min_dt*1.01 and depth<cfg.max_subdivision_depth
        if not can_split:
            if cfg.precision_fallback and not precise:
                retry=ii[split_selection]
                diag.n_precision_fallback_intervals+=1
                diag.n_precision_fallback_pixels+=int(retry.numel())
                refine(retry,t0,t1,depth,precise=True)
                diag.n_precision_resolved_pixels+=int(retry.numel())
                return
            if cfg.fail_on_unresolved and floor_ok(int(split.sum()),h,precise):
                rows=torch.where(split)[0]
                counts=torch.bincount(fine.events.x.long(),minlength=ii.numel())
                for r in rows.tolist():
                    if len(diag.floor_accepted)<256:
                        g=int(ii[r])
                        diag.floor_accepted.append(dict(pixel=g,x=g%W,y=g//W,t0=float(t0),t1=float(t1),width_s=float(h),
                            fine_events=int(counts[r]),embedded_time_error_s=float(error[r])))
                diag.n_floor_accepted_pixels+=int(rows.numel())
                commit(fine,ii,split)
                return
            diag.n_quality_unresolved_pixels+=int(split.sum())
            diag.n_forced_by_error+=1
            if cfg.fail_on_unresolved:
                bad=torch.where(split)[0][:4]
                detail=dict(pixel=ii[bad].cpu().tolist(),error=error[bad].cpu().tolist(),
                    La=aa["log_luminance"][bad].cpu().tolist(),Lm=mm["log_luminance"][bad].cpu().tolist(),
                    Lb=bb["log_luminance"][bad].cpu().tolist(),Ld0=aa["dlog_luminance_dt"][bad].cpu().tolist(),
                    Ldm=mm["dlog_luminance_dt"][bad].cpu().tolist(),Ld1=bb["dlog_luminance_dt"][bad].cpu().tolist(),
                    reference=local.reference_signal.reshape(-1)[bad].cpu().tolist(),
                    fine_count=torch.bincount(fine.events.x.long(),minlength=ii.numel())[bad].cpu().tolist())
                raise RuntimeError(f"event-time quality unresolved: {int(split.sum())} pixels on [{t0},{t1}]; {detail}")
            commit(fine,ii,split)
            return
        add_statistic('n_time_refined_pixels',(split & (cfg.error_safety_factor*error>cfg.time_error_tolerance)).sum())
        add_statistic('n_visibility_refined_pixels',(split & vis).sum())
        add_statistic('n_alias_refined_pixels',(split & alias[candidate_selection]).sum())
        add_statistic('n_zero_event_refined_pixels',(split & zero_ambiguous).sum())
        children=torch.cat((deferred,ii[split_selection]))
        refine(children,t0,mid,depth+1)
        refine(children,mid,t1,depth+1)

    n=int(math.ceil((end_time-start_time)/cfg.base_dt-1e-10))
    for k in range(n):
        t0=start_time+k*cfg.base_dt;t1=min(end_time,start_time+(k+1)*cfg.base_dt)
        if t1<=t0:continue
        before=diag.endpoint_query_ffe;calls=diag.n_queries
        # Base endpoint queries ensure all pixels have a carried terminal signal.
        cache.query(t0,all_idx,ensure_only=True);cache.query(t1,all_idx,ensure_only=True)
        refine(all_idx,t0,t1,0)
        diag.n_base_intervals+=1;diag.base_weight+=(t1-t0)/diag.query_reference_dt
        q=diag.endpoint_query_ffe-before;raw=diag.n_queries-calls
        diag.base_interval_endpoint_ffe.append(q);diag.base_interval_probe_ffe.append(0.)
        diag.base_interval_total_ffe.append(q)
        diag.base_interval_new_queries.append(raw);diag.base_interval_probe_queries.append(0)
        diag.base_interval_total_queries.append(raw)
        # Bound deferred bookkeeping by one base interval, independently of
        # sequence duration. Acceptance decisions never depend on these sums.
        flush_statistics()
        cache.check_valid()
        cache.retain(t1)
    terminal=cache.query(end_time,all_idx)
    flush_statistics()
    cache.check_valid()
    diag.terminal_L=terminal["log_luminance"].reshape(H,W)
    diag.terminal_Ld=terminal["dlog_luminance_dt"].reshape(H,W)
    out=sort_events_stable(EventBatch.concat(parts)) if parts else _empty(device)
    return out,state,diag
