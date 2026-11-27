#!/usr/bin/env python3
"""Small, reproducible old/new inference comparison. Never launches a scale run."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import yaml

from evroot.adapters.gaussian_subset import GaussianSubset
from evroot.adapters.pandaset_scene import PandasetSceneAdapter
from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
from evroot.sensor.event_state import EventBatch
from evroot.time_models.adaptive import AdaptiveConfig
from evroot.time_models.tiled_adaptive import adaptive_tiled_hermite_simulate
from evroot.time_models.event_time import EventTimeConfig, simulate_event_time
from evroot.evaluation.event_matching import match_events


def save_events(path,ev):
    np.savez_compressed(path,**{k:getattr(ev,k).detach().cpu().numpy() for k in ("x","y","t","p")})


def load_events(path):
    with np.load(path) as a:return EventBatch(**{k:torch.from_numpy(a[k].copy()) for k in ("x","y","t","p")})


def build_scene(assets,scene_id,mode,start,duration,W,H,full_scene=False):
    scene=PandasetSceneAdapter.from_checkpoint(assets/f"data/checkpoints/pandaset/{scene_id}/model.pth",
        width=W,height=H,device="cpu",frame_dt=.1,actors_enabled=True,start_time=start,duration=duration,
        motion_bundle_path=assets/f"data/trajectories/pandaset/{scene_id}",sh_degree=3,appearance_mode="full_sh")
    if full_scene:
        from evroot.adapters.gaussian_uid import GaussianUID
        ids=scene.bank.rigid_point_ids
        if ids is None:raise ValueError('Full-scene pilot requires RigidNodes identities')
        scene.selected_actor_ids=None
        scene.interpolate_actor_visibility=True
        scene.extrapolate_invalid_actor_poses=True
        subset=GaussianSubset([GaussianUID('actor',str(int(actor)),i)
            for i,actor in enumerate(ids.reshape(-1).tolist())],
            dict(include_all_background=mode!='actor_only',selection_policy='all Background and RigidNodes'))
        scene=scene.with_subset(subset)
    else:
        subset=GaussianSubset.load(assets/f"data/subsets/pandaset/{scene_id}/benchmark/actor")
        scene.selected_actor_ids=[int(subset.metadata["selected_actor_id"])]
        if mode=="actor_only":
            subset=GaussianSubset([u for u in subset.uids if u.node_type=="actor"],subset.metadata)
        scene=scene.with_subset(subset)
    if mode=="actor_only":scene=scene.with_counterfactual(freeze_camera_at=start,freeze_actors_at=None)
    if mode=="ego_only":scene=scene.with_counterfactual(freeze_camera_at=None,freeze_actors_at=start)
    return scene


def oracle(scene,start,end,dt,Cp,Cn,eps,phase_fraction=0.,*,primal_session=None,gpu_comparator=False,
           independent_projection=False):
    previous=os.environ.get('EVENTGS_FUSED_PROJECT')
    try:
        if independent_projection:os.environ['EVENTGS_FUSED_PROJECT']='0'
        return _oracle_frames(scene,start,end,dt,Cp,Cn,eps,phase_fraction,
            primal_session=primal_session,gpu_comparator=gpu_comparator)
    finally:
        if previous is None:os.environ.pop('EVENTGS_FUSED_PROJECT',None)
        else:os.environ['EVENTGS_FUSED_PROJECT']=previous


def _oracle_frames(scene,start,end,dt,Cp,Cn,eps,phase_fraction=0.,*,primal_session=None,gpu_comparator=False):
    from evroot.evaluation.dense_frame_oracle import events_from_log_sequence,rgb_to_log_luminance
    from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend
    renderer=GsplatPrimalBackend(near_plane=.1,require_cuda=True)
    from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
    session=primal_session or ScenePrimalRenderSession(scene,renderer)
    from evroot.evaluation.time_grid import shifted_time_grid
    times=shifted_time_grid(start,end,dt,phase_fraction).tolist()
    frames=[]
    for t in times:
        frame=rgb_to_log_luminance(session(t).rgb,eps=eps)
        frames.append(frame if gpu_comparator else frame.cpu())
    if gpu_comparator:
        from evroot.baselines.dense_rgb_gpu import events_from_dense_rgb_gpu
        return events_from_dense_rgb_gpu(torch.stack(frames),times,contrast_positive=Cp,contrast_negative=Cn)[0]
    return events_from_log_sequence(torch.stack(frames),times,contrast_positive=Cp,contrast_negative=Cn)


def run(scene,start,end,variant,settings):
    if variant.startswith('rgb_'):
        gpu_comparator=variant.startswith('rgb_gpu_')
        fps=float(variant.removeprefix('rgb_gpu_' if gpu_comparator else 'rgb_'))
        cfg=settings['event_time'];eps=settings['renderer']['luminance_epsilon']
        setup_started=time.perf_counter()
        from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend
        from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
        session=ScenePrimalRenderSession(scene,GsplatPrimalBackend(near_plane=.1,require_cuda=True))
        session(start);torch.cuda.synchronize();setup_wall=time.perf_counter()-setup_started
        baseline_memory=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        ev=oracle(scene,start,end,1/fps,cfg['contrast_positive'],cfg['contrast_negative'],eps,
            primal_session=session,gpu_comparator=gpu_comparator)
        torch.cuda.synchronize();elapsed=time.perf_counter()-begin
        return ev, type('State',(),dict(reference_signal=torch.zeros(1),last_event_time=torch.zeros(1)))(),dict(
            total_Q=math.ceil((end-start)*fps-1e-10)/((end-start)/5e-4),
            q_reference_dt=5e-4,
            wall_seconds=elapsed,renderer_setup_wall_s=setup_wall,pipeline_wall_s=elapsed+setup_wall,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            inference_incremental_peak_bytes=max(0,torch.cuda.max_memory_allocated()-baseline_memory),
            temporal_model='linear_float_log',gpu_comparator=gpu_comparator,rgb_frames=math.ceil((end-start)*fps)+1)
    renderer=settings["renderer"]
    setup_started=time.perf_counter()
    session=SceneTangentRenderSession(scene,backend="analytic_fused_cuda",near_plane=renderer["near_plane"],
        luminance_epsilon=renderer["luminance_epsilon"],raster_mode="legacy" if variant=="legacy" else "tiled",
        tile_size=16 if variant.startswith('fixed_hermite_') else int(settings["event_time"]["tile_size"]),compile_projection=renderer["compile_projection"],
        probe_horizon=float(variant.removeprefix('event_time_'))*1e-6 if variant.startswith('event_time_')
            else settings['event_time']['base_dt'],time_range=(start,end))
    # Warm kernel/projection before measured inference, separately from sensor initialization.
    session(start);session.clear(keep_scene_buffers=True);torch.cuda.synchronize()
    setup_wall=time.perf_counter()-setup_started
    candidate_before={key:getattr(session._candidate_index,key,0) for key in
        ('full_gaussians','projected_gaussians','builds','selection_cache_hits')}
    before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
    if variant.startswith('fixed_hermite_'):
        from evroot.time_models.gpu_hermite import solve_hermite_gpu
        from evroot.sensor.event_state import EventState,sort_events_stable
        dt=float(variant.removeprefix('fixed_hermite_'))*1e-6
        out=session(start)
        state=EventState(out.log_luminance.double().clone(),torch.full_like(out.log_luminance,start,dtype=torch.float64),True)
        events=[];n=int(math.ceil((end-start)/dt-1e-10));c=settings['event_time']
        for i in range(n):
            t0=start+i*dt;t1=min(end,start+(i+1)*dt);next_out=session(t1)
            result=solve_hermite_gpu(out.log_luminance,out.dlog_luminance_dt,next_out.log_luminance,
                next_out.dlog_luminance_dt,state,t0,t1,contrast_positive=c['contrast_positive'],
                contrast_negative=c['contrast_negative'],max_events_per_pixel=4096,
                complete_polynomial=True,sort_output=False)
            if result.overflow:raise RuntimeError('Fixed Hermite capacity exhausted')
            events.append(result.events);state=EventState(result.reference_signal,result.last_event_time,True);out=next_out
        torch.cuda.synchronize()
        return sort_events_stable(EventBatch.concat(events)),state,dict(wall_seconds=time.perf_counter()-t,
            renderer_setup_wall_s=setup_wall,total_Q=n/((end-start)/5e-4),q_reference_dt=5e-4,renderer='shared',step=dt)
    if variant in {"legacy","tiled_only"}:
        def render(t,roi=None):
            out=session(t,roi)
            return out.log_luminance.cpu(),out.dlog_luminance_dt.cpu()
        cfg=AdaptiveConfig(error_ratio=.05,curve_ratio=.05,midpoint_probe_mode="split_verify",
            spatial_refinement="event_risk_tiles_v1",contrast_positive=settings["event_time"]["contrast_positive"],
            contrast_negative=settings["event_time"]["contrast_negative"])
        ev,state,diag=adaptive_tiled_hermite_simulate(lambda t:render(t),lambda t,roi:render(t,roi),
            start_time=start,end_time=end,cfg=cfg)
    else:
        params=dict(settings["event_time"])
        if variant.startswith('event_time_'):
            params['base_dt']=float(variant.removeprefix('event_time_'))*1e-6
            params['max_subdivision_depth']=max(params['max_subdivision_depth'],
                math.ceil(math.log2(params['base_dt']/params['min_dt'])))
        if variant=="no_visibility":params["visibility_aware"]=False
        if variant=="no_quarter_probe":params["quarter_probe"]=False
        if variant=="no_sparse":params["sparse_queries"]=False
        cfg=EventTimeConfig.from_mapping(params)
        ev,state,diag=simulate_event_time(session,start_time=start,end_time=end,cfg=cfg)
    torch.cuda.synchronize();elapsed=time.perf_counter()-t
    peak=torch.cuda.max_memory_allocated()
    info={k:v for k,v in vars(diag).items() if not isinstance(v,torch.Tensor)}
    reference_q_dt=5e-4
    query_ffe=diag.billed_total_query_ffe
    info.update(total_Q=query_ffe/((end-start)/reference_q_dt),
                renderer_setup_wall_s=setup_wall,pipeline_wall_s=setup_wall+elapsed,
                p95_total_Q=diag.p95_total_Q,
                q_reference_dt=reference_q_dt,wall_seconds=elapsed,
                peak_allocated_bytes=peak,inference_incremental_peak_bytes=max(0,peak-before),
                tile_index_reuses=session._fused.tile_index_reuses,
                tile_index_builds=session._fused.tile_index_builds,
                prepared_projection_cache_hits=session.prepared_cache_hits)
    if session._candidate_index is not None:
        info['candidate_projection']={key:getattr(session._candidate_index,key)-candidate_before[key]
            for key in candidate_before}
    return ev,state,info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset-root",type=Path,default=ROOT)
    p.add_argument("--config",type=Path,default=ROOT/"configs/inference.yaml")
    p.add_argument("--output",type=Path,default=ROOT/"outputs/inference_pilot")
    p.add_argument("--scenes",nargs="+",default=["095"])
    p.add_argument("--modes",nargs="+",default=["actor_only","ego_only","ego_actor"])
    p.add_argument("--windows",nargs="+",default=["w0"])
    p.add_argument("--variants",nargs="+",default=["legacy","tiled_only","event_time"])
    p.add_argument("--width",type=int,default=128);p.add_argument("--height",type=int,default=96)
    p.add_argument("--duration",type=float,default=.02)
    p.add_argument("--oracle-dt",type=float,default=3.125e-5)
    p.add_argument("--check-oracle-convergence",action="store_true")
    p.add_argument('--oracle-phase-fraction',type=float,help='Additional independent reference grid phase in (0,1)')
    p.add_argument("--full-scene",action="store_true")
    p.add_argument('--projection-precision', choices=['stock','mixed','float64'], default='stock')
    p.add_argument('--support-policy',choices=['stock','smooth'],default='stock')
    p.add_argument('--support-epsilon',type=float,default=1e-5)
    p.add_argument('--projection-implementation',choices=['matmul','elementwise'])
    p.add_argument("--repeats",type=int,default=1)
    args=p.parse_args();torch.set_num_threads(2)
    if args.oracle_phase_fraction is not None and not 0<args.oracle_phase_fraction<1:
        raise ValueError('Reference phase fraction must be in (0,1)')
    os.environ['EVENTGS_RENDER_PRECISION'] = args.projection_precision
    os.environ['EVENTGS_SUPPORT_POLICY'] = args.support_policy
    os.environ['EVENTGS_ALPHA_EPS'] = str(args.support_epsilon)
    settings=yaml.safe_load(args.config.read_text())
    os.environ['EVENTGS_TRANSMITTANCE_POLICY']=str(settings['renderer'].get('transmittance_policy','stock'))
    os.environ['EVENTGS_TRANSMITTANCE_EPS']=str(settings['renderer'].get('transmittance_epsilon',1e-5))
    from evroot.renderer.transmittance import transmittance_settings
    transmittance_settings()
    implementation=args.projection_implementation or settings.get('renderer',{}).get('projection_implementation','matmul')
    os.environ['EVENTGS_PROJECTION_IMPL']=implementation
    os.environ['EVENTGS_SWEPT_CANDIDATES']='1' if settings['renderer'].get('conservative_sparse_candidates',False) else '0'
    os.environ['EVENTGS_SPARSE_TILE_INDEX']='1' if settings['renderer'].get('sparse_tile_index',False) else '0'
    os.environ['EVENTGS_RESIDENT_ACTORS']='1' if settings['renderer'].get('resident_actors',False) else '0'
    os.environ['EVENTGS_SCENE_DEVICE']=settings['renderer'].get('scene_device','cpu')
    os.environ['EVENTGS_FUSED_PROJECT']='1' if settings['renderer'].get('fused_projection',False) else '0'
    os.environ['EVENTGS_ACTIVE_DEPTH_SORT']='1' if settings['renderer'].get('active_depth_sort',False) else '0'
    os.environ['EVENTGS_ASYNC_TRANSFERS']='1' if settings['renderer'].get('async_transfers',False) else '0'
    os.environ['EVENTGS_GPU_INTERVAL_CONTROL']='1' if settings['renderer'].get('fused_interval_control',False) else '0'
    os.environ['EVENTGS_DEFER_PRUNED_POTENTIAL']='1' if settings['renderer'].get('defer_pruned_potential',False) else '0'
    os.environ['EVENTGS_CPU_POSE_BACKEND']=settings['renderer'].get('cpu_pose_backend','torch')
    for setting,variable,default in (('query_cache','EVENTGS_QUERY_CACHE','legacy'),
            ('tile_offsets','EVENTGS_INDEX_OFFSETS','bincount'),('controller_indices','EVENTGS_CONTROLLER_INDEX','legacy')):
        os.environ[variable]=settings['renderer'].get(setting,default)
    os.environ['EVENTGS_RIGID_CANDIDATES']='1' if settings['renderer'].get('rigid_candidate_bounds',False) else '0'
    os.environ['EVENTGS_FILTER_LARGE_CANDIDATES']='1' if settings['renderer'].get('filter_large_candidates',False) else '0'
    manifest=yaml.safe_load((args.asset_root/"experiments/configs/benchmark_manifest.yaml").read_text())
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    rows=[]
    from evroot.evaluation.provenance import content_fingerprint
    assets=[args.asset_root/'experiments/configs/benchmark_manifest.yaml']
    assets += [args.asset_root/'data/checkpoints/pandaset'/sid/name for sid in args.scenes for name in ('model.pth','config.yaml')]
    assets=[p for p in assets if p.is_file()]
    for sid in args.scenes:
        assets.extend(p for folder in ('trajectories','subsets') for p in
            (args.asset_root/'data'/folder/'pandaset'/sid).rglob('*') if p.is_file() and '.ipynb_checkpoints' not in p.parts)
    oracle_hash=content_fingerprint(ROOT,assets)
    execution_signature=content_fingerprint(ROOT,[*assets,args.config])
    for sid in args.scenes:
        windows={w["id"]:w for w in manifest["scenes"][sid]["windows"]}
        for wid in args.windows:
            start=float(windows[wid]["start"]);end=start+args.duration
            for mode in args.modes:
                key=f"{sid}_{wid}_{mode}_{args.width}x{args.height}"
                cell=output/key;cell.mkdir(parents=True,exist_ok=True)
                print(f"[pilot] {key}",flush=True)
                scene=build_scene(args.asset_root,sid,mode,start,args.duration,args.width,args.height,args.full_scene)
                c=settings["event_time"];eps=settings["renderer"]["luminance_epsilon"]
                ref_key=dict(scene=sid,window=wid,start=start,end=end,mode=mode,W=args.width,H=args.height,
                    dt=args.oracle_dt,Cp=c["contrast_positive"],Cn=c["contrast_negative"],eps=eps,
                    full_scene=args.full_scene,projection_precision=args.projection_precision,support_policy=args.support_policy,
                    projection_implementation=implementation,
                    reference_projection='independent_torch_projection_and_RGB_compositor',
                    support_epsilon=args.support_epsilon,oracle_code_hash=oracle_hash,subset_hash=manifest["scenes"][sid]["subset_uid_hash"])
                tag=hashlib.sha256(json.dumps(ref_key,sort_keys=True).encode()).hexdigest()[:16]
                ref_path=cell/f"oracle_{tag}.npz"
                if ref_path.exists():ref=load_events(ref_path)
                else:
                    ref=oracle(scene,start,end,args.oracle_dt,c["contrast_positive"],c["contrast_negative"],eps,independent_projection=True)
                    save_events(ref_path,ref)
                (cell/"oracle_protocol.json").write_text(json.dumps(ref_key,indent=2))
                if args.check_oracle_convergence:
                    fine=oracle(scene,start,end,args.oracle_dt/2,c["contrast_positive"],c["contrast_negative"],eps,independent_projection=True)
                    save_events(cell/"oracle_half_step.npz",fine)
                    convergence=match_events(ref,fine,time_tolerance=6.25e-5,protocol="maximum_v2")
                    (cell/"oracle_convergence.json").write_text(json.dumps(convergence,indent=2))
                if args.oracle_phase_fraction is not None:
                    shifted=oracle(scene,start,end,args.oracle_dt,c['contrast_positive'],c['contrast_negative'],eps,args.oracle_phase_fraction,independent_projection=True)
                    save_events(cell/'oracle_shifted_phase.npz',shifted)
                    phase_audit=dict(phase_fraction=args.oracle_phase_fraction,
                        comparison=match_events(ref,shifted,time_tolerance=6.25e-5,protocol='maximum_v2'))
                    (cell/'oracle_phase_convergence.json').write_text(json.dumps(phase_audit,indent=2))
                for variant in args.variants:
                    for repeat in range(args.repeats):
                        row=dict(cell=key,variant=variant,repeat=repeat)
                        try:
                            ev,state,diag=run(scene,start,end,variant,settings)
                            save_events(cell/f"{variant}_{repeat}.npz",ev)
                            pred=EventBatch(**{k:getattr(ev,k).cpu() for k in ("x","y","t","p")})
                            row.update(status="complete",n_pred=len(ev),n_ref=len(ref),
                                metrics=match_events(pred,ref,time_tolerance=6.25e-5,protocol="maximum_v2"),diagnostics=diag)
                            row["tolerance_curve"]={str(t):match_events(pred,ref,time_tolerance=t,protocol="maximum_v2")["f1"]
                                for t in (3.125e-5,6.25e-5,1.25e-4,2.5e-4)}
                            np.savez_compressed(cell/f"{variant}_{repeat}_state.npz",reference=state.reference_signal.cpu().numpy(),
                                                last_time=state.last_event_time.cpu().numpy())
                            print(f"  {variant}: F1={row['metrics']['f1']:.6f} Q={diag['total_Q']:.3f} "
                                  f"p95Q={diag.get('p95_total_Q',float('nan')):.3f} time={diag['wall_seconds']:.3f}s",flush=True)
                        except Exception as e:
                            row.update(status="failed",error=str(e),traceback=traceback.format_exc())
                            print(f"  {variant}: FAILED {e}",flush=True)
                        rows.append(row)
                        (cell/f"{variant}_{repeat}.json").write_text(json.dumps(row,indent=2))
                        (output/"summary.json").write_text(json.dumps(dict(config=settings,rows=rows,
                            environment=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())),indent=2))
                del scene
    unchanged=execution_signature==content_fingerprint(ROOT,[*assets,args.config])
    (output/'summary.json').write_text(json.dumps(dict(config=settings,rows=rows,
        environment=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()),
        execution_signature=execution_signature,source_unchanged=unchanged,
        status='complete' if unchanged and all(r['status']=='complete' for r in rows) else 'incomplete'),indent=2))
    if not unchanged:raise RuntimeError('Source/config/assets changed during numerical pilot; outputs are not certified')
    return int(any(r["status"]!="complete" for r in rows))


if __name__=="__main__":raise SystemExit(main())
