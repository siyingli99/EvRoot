#!/usr/bin/env python3
"""Real-event comparison of simulators on a frozen shared M3ED clip scene.

Extends compare_real_float_baselines.py (kept unchanged) with:
  * --observation-support : all simulators use the event-observation-supported scene;
  * three baseline protocols, every one applied identically to RGB / ESIM / v2e:
      dense   : float frames at --fps (the previous fair protocol),
      budget  : frame count equal to the direct method's full-frame-equivalent
                rendered area in the same window (equal rendered-area budget,
                NOT equal GPU time),
      native  : frames at the RGB camera rate (--native-fps, M3ED OVC 25 Hz),
                i.e. how video-driven simulators are used in practice;
      tides10x: frames at 10x the camera rate (TIDES' "10x query schedule"; round 6 main table);
  * DVS-Voltmeter (official API, 8-bit frames) at the dense rate (--voltmeter) or at any
    listed protocol (--voltmeter-protocols);
  * v2e with its HDR (log-input) option at every protocol (--v2e-hdr);
  * TIDES re-implementation variants on the same scene (--tides-variants, e.g. tides_250);
  * a per-window motion scale (median normal-flow speed of the shared start state) used
    for the motion-scaled Chamfer, plus robust IG-NLL and log-ISI W1;
  * timing-structure metrics (IG-NLL, xyt Chamfer, same-timestamp, ISI spikes, Fano).
Test events are read only after every prediction is frozen.
"""
from __future__ import annotations
import argparse,json,math,subprocess,sys,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import yaml
from evroot.adapters.static_gsplat_scene import StaticGsplatSceneAdapter
from evroot.evaluation.provenance import configure_renderer,content_fingerprint
from evroot.evaluation.time_grid import regular_time_grid
from evroot.evaluation.dense_frame_oracle import rgb_to_log_luminance,events_from_log_sequence
from evroot.evaluation.real_event_metrics import evaluate_real_events
from evroot.evaluation.timing_structure import timing_structure
from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend
from evroot.sensor.initial_phase import phase_reference
from evroot.sensor.event_state import EventBatch
from evroot.sensor import radiometry
from evroot.io.m3ed import read_events
from experiments.scripts.run_m3ed_benchmark import _scene_checkpoint,_shared_trajectory
from experiments.scripts.evaluation_core import _run_event_time


def render_logs(scene,times,eps):
    session=ScenePrimalRenderSession(scene,GsplatPrimalBackend(near_plane=.1,require_cuda=True))
    return torch.stack([rgb_to_log_luminance(session(float(t)).rgb,eps=eps).cpu() for t in times])


def native(method,cell,tag,logs,times,residual,contrast,epsilon,hdr=False):
    """hdr=True: v2e's published HDR option (log-luminance input), reported as v2ehdr."""
    input_file=cell/f'input_{tag}.npz'
    if not input_file.is_file():np.savez_compressed(input_file,log_luminance=logs.numpy(),times=times,initial_residual=residual)
    destination=cell/f'{method}{"hdr" if hdr else ""}_{tag}'
    python=ROOT/'third_party/envs/esim/bin/python' if method=='esim' else Path(sys.executable)
    command=[str(python),str(ROOT/'experiments/scripts/run_float_native.py'),'--method',method,'--input',str(input_file.resolve()),
        '--output',str(destination.resolve()),'--cp',str(contrast),'--cn',str(contrast),'--epsilon',str(epsilon)]+(['--hdr'] if hdr else [])
    with (cell/f'{method}{"hdr" if hdr else ""}_{tag}.log').open('w') as log:subprocess.check_call(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=os.environ.copy())
    with np.load(destination/'events.npz') as data:return EventBatch(**{key:torch.from_numpy(data[key]) for key in ('x','y','t','p')})


def voltmeter(cell,logs,times,epsilon):
    import cv2
    frames=cell/'voltmeter_frames';frames.mkdir(exist_ok=True)
    for i,l in enumerate(logs.numpy()):
        gray=np.clip(np.rint((np.exp(l.astype(np.float64))-epsilon)*255),0,255).astype(np.uint8)
        cv2.imwrite(str(frames/f'{i:06d}.png'),gray)
    np.savetxt(cell/'voltmeter_times.txt',times)
    out=cell/'voltmeter'
    command=[sys.executable,str(ROOT/'evroot/baselines/voltmeter_bridge.py'),'--repository',str(ROOT/'third_party/DVS-Voltmeter'),
        '--frames',str(frames),'--timestamps',str(cell/'voltmeter_times.txt'),'--output',str(out)]
    with (cell/'voltmeter.log').open('w') as log:subprocess.check_call(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
    with np.load(out/'events.npz') as d:
        t=d['t'].astype(np.float64)*1e-6+times[0]
        return EventBatch(torch.from_numpy(d['x'].astype(np.int32)),torch.from_numpy(d['y'].astype(np.int32)),
            torch.from_numpy(t),torch.from_numpy(np.where(d['p']>0,1,-1).astype(np.int8)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sequences',nargs='+');p.add_argument('--contrast',type=float,default=.1)
    p.add_argument('--fps',type=int,default=4000);p.add_argument('--native-fps',type=float,default=25.)
    p.add_argument('--protocols',nargs='*',default=['dense','budget','native'],choices=('dense','budget','native','tides10x'))
    p.add_argument('--phase-seed',type=int,default=0)
    p.add_argument('--phase-policy',choices=('two_sided','directional'),default='directional')
    p.add_argument('--warmup-s',type=float,default=.01)
    p.add_argument('--window',default='w2',help='window id from the manifest / EVENTGS_M3ED_WINDOW_REGISTRY')
    p.add_argument('--observation-support',action='store_true')
    p.add_argument('--voltmeter',action='store_true')
    p.add_argument('--voltmeter-protocols',nargs='*',default=[])
    p.add_argument('--v2e-hdr',action='store_true')
    p.add_argument('--tides-variants',nargs='*',default=[],help='e.g. tides_250 tidesq_250 tidesadapt_250 (rate in Hz)')
    p.add_argument('--roi',type=int,nargs=4,default=None,help='override native_roi (x y w h), e.g. 0 0 1280 720')
    p.add_argument('--direct-tolerances-us',type=float,nargs='*',default=[],
        help='round 7: extra operating points of the direct method (time_error_tolerance in us), rows street_event_gs_tol<us>')
    p.add_argument('--direct-name',default='street_event_gs',help='row name of the default direct method')
    args=p.parse_args();torch.set_num_threads(2)
    if (args.output/'summary.json').exists():raise FileExistsError('Choose a new output')
    config=yaml.safe_load(args.config.read_text());real=config['real_event_benchmark']
    method_path=ROOT/config['method_config'];method=yaml.safe_load(method_path.read_text());configure_renderer(method)
    sequences=args.sequences or list(real['scene_checkpoints']);roi=tuple(args.roi or real['native_roi']);W,H=roi[2:]
    if args.voltmeter and 'dense' not in args.voltmeter_protocols:args.voltmeter_protocols=['dense',*args.voltmeter_protocols]
    for proto in args.voltmeter_protocols:
        if proto not in args.protocols:raise ValueError(f'voltmeter protocol {proto} not in --protocols')
    if args.tides_variants:
        from experiments.scripts.paper_r6.tides_bridge import is_tides,tides_settings
        for v in args.tides_variants:
            if not is_tides(v):raise ValueError(v)

    epsilon=float(method['event_camera']['luminance_epsilon']);assets=[args.config,method_path,Path(__file__)]
    if args.tides_variants:
        troot,_,_=tides_settings();assets.extend(sorted(troot.glob('tides_sim/*.py'))+[troot/'tides_run.py',ROOT/'experiments/configs/paper_r6/tides.yaml'])
    inputs={}
    for sequence in sequences:
        checkpoint=_scene_checkpoint(ROOT/real['reconstruction_root'],sequence,args.window,real);trajectory=_shared_trajectory(sequence,args.window,real)
        meta=torch.load(checkpoint,map_location='cpu',weights_only=True)['temporal']['metadata']
        manifest_path=ROOT/'data/processed/m3ed'/sequence/'manifest.json';from evroot.io.m3ed_windows import load_manifest;manifest=load_manifest(sequence)
        inputs[sequence]=(checkpoint,trajectory,meta,manifest);assets.extend([checkpoint,manifest_path,*sorted(trajectory.glob('*'))])
    source=content_fingerprint(ROOT,assets);rows=[];args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'run_config.yaml').write_text(args.config.read_text())
    for sequence,(checkpoint,trajectory,metadata,manifest) in inputs.items():
        interval=next(r for r in manifest['windows'] if r['id']==args.window);start,end=interval['start_s'],interval['end_s'];warm=start-args.warmup_s
        scene=StaticGsplatSceneAdapter.from_checkpoint(checkpoint,trajectory,width=1280,height=720).crop_camera(*roi)
        support=None
        if args.observation_support:
            from evroot.adapters.observation_support import observation_supported
            scene,support=observation_supported(scene)
        scene=scene.with_swept_support(warm,end)
        startup=SceneTangentRenderSession(scene,backend='analytic_fused_cuda',near_plane=.1,luminance_epsilon=epsilon,
            tile_size=int(method['event_time']['tile_size']),time_range=(warm,end))(warm)
        reference=phase_reference(startup.log_luminance,args.contrast,args.contrast,seed=args.phase_seed,origin=roi[:2],
            direction=startup.dlog_luminance_dt if args.phase_policy=='directional' else None).cpu()
        residual=(startup.log_luminance.cpu().double()-reference).numpy()
        from evroot.evaluation.timing_structure import motion_scale
        motion=motion_scale(startup.log_luminance,startup.dlog_luminance_dt)
        del startup
        cell=args.output/sequence;cell.mkdir(parents=True,exist_ok=True)
        predictions={};extra={}
        t0=time.perf_counter()
        predictions[args.direct_name],wall,diag=_run_event_time(scene,warm,end,method['event_time'],'analytic_fused_cuda',.1,epsilon,
            args.contrast,args.contrast,phase_seed=args.phase_seed,phase_origin=roi[:2],phase_policy=args.phase_policy)
        ffe=float(diag.billed_total_query_ffe) if hasattr(diag,'billed_total_query_ffe') else float(diag.endpoint_query_ffe)
        extra[args.direct_name]=dict(wall_s=wall,full_frame_equivalent_renders=ffe)
        for tol_us in args.direct_tolerances_us:
            et=dict(method['event_time']);et['time_error_tolerance']=tol_us*1e-6
            et['visibility_bracket_dt']=min(float(et['visibility_bracket_dt']),et['time_error_tolerance'])
            name=f'street_event_gs_tol{tol_us:g}'
            predictions[name],w2,d2=_run_event_time(scene,warm,end,et,'analytic_fused_cuda',.1,epsilon,
                args.contrast,args.contrast,phase_seed=args.phase_seed,phase_origin=roi[:2],phase_policy=args.phase_policy)
            f2=float(d2.billed_total_query_ffe) if hasattr(d2,'billed_total_query_ffe') else float(d2.endpoint_query_ffe)
            extra[name]=dict(wall_s=w2,full_frame_equivalent_renders=f2,time_error_tolerance_s=tol_us*1e-6)
        rates={}
        if 'dense' in args.protocols:rates['dense']=float(args.fps)
        if 'budget' in args.protocols:rates['budget']=max(2.,ffe)/(end-warm)
        if 'native' in args.protocols:rates['native']=float(args.native_fps)
        if 'tides10x' in args.protocols:rates['tides10x']=10.*float(args.native_fps)
        for tag,fps in rates.items():
            times=regular_time_grid(warm,end,1/fps)
            if len(times)<2:times=np.asarray([warm,end])
            # The initial residual is defined on the shared start frame.
            logs=render_logs(scene,times,epsilon)
            label=lambda m:m if tag=='dense' else f'{m}@{tag}'
            predictions[label('rgb_float')]=events_from_log_sequence(logs,times,contrast_positive=args.contrast,contrast_negative=args.contrast,
                initial_reference=logs[0].double()-torch.from_numpy(residual))
            for nat in ('esim','v2e'):
                predictions[label(nat+'_float')]=native(nat,cell,tag,logs,times,residual,args.contrast,epsilon)
            if args.v2e_hdr:
                predictions[label('v2ehdr_float')]=native('v2e',cell,tag,logs,times,residual,args.contrast,epsilon,hdr=True)
            for m in ('rgb_float','esim_float','v2e_float')+(('v2ehdr_float',) if args.v2e_hdr else ()):extra[label(m)]=dict(fps=fps,frames=len(times),protocol=tag)
            if tag in args.voltmeter_protocols:
                vcell=cell if tag=='dense' else cell/f'voltmeter_{tag}';vcell.mkdir(exist_ok=True)
                predictions[label('dvs_voltmeter')]=voltmeter(vcell,logs,times,epsilon);extra[label('dvs_voltmeter')]=dict(fps=fps,frames=len(times),protocol=f'{tag}, official 8-bit API')
            del logs;torch.cuda.empty_cache()
        if args.tides_variants:
            from experiments.scripts.paper_r6.tides_bridge import run_tides
            recipe=dict(kind='m3ed',checkpoint=str(checkpoint),trajectory=str(trajectory),roi=list(roi),
                observation_support=bool(args.observation_support),warm=warm,end=end)
            sess=dict(near_plane=.1,luminance_epsilon=epsilon,tile_size=int(method['event_time']['tile_size']))
            for v in args.tides_variants:
                ev,tdiag=run_tides(v,recipe,sess,warm,end,args.contrast,args.contrast,cell/'tides',initial_reference=reference.numpy())
                predictions[v]=EventBatch(torch.from_numpy(ev['x'].astype(np.int32)),torch.from_numpy(ev['y'].astype(np.int32)),
                    torch.from_numpy(ev['t'].astype(np.float64)),torch.from_numpy(ev['p'].astype(np.int8)))
                extra[v]=dict(protocol='tides (re-implementation)',**{k:tdiag.get(k) for k in ('queries','steps','total_Q','wall_seconds','min_dt','mean_dt')})
        # ---- predictions frozen; read test events only now ----
        raw=Path(metadata['event_supervision']['raw_source']['path']);origin=manifest['origin_us']
        target=read_events(raw,origin+round(start*1e6),origin+round(end*1e6),origin_us=origin,roi=roi)
        for name,events in predictions.items():
            mask=(events.t>=start)&(events.t<end);events=EventBatch(**{key:getattr(events,key)[mask] for key in ('x','y','t','p')})
            metrics=evaluate_real_events(events,target,width=W,height=H,start=start,end=end)
            metrics['timing_structure']=timing_structure(events,target,width=W,height=H,start=start,end=end,motion_px_per_s=motion)
            rows.append(dict(sequence=sequence,window=args.window,method=name,metrics=metrics,contrast=args.contrast,roi=list(roi),motion_px_per_s=motion,
                phase_seed=args.phase_seed,warmup_s=args.warmup_s,run=extra.get(name,{}),observation_support=support,
                radiometry=radiometry.describe(),phase_policy=args.phase_policy))
            np.savez_compressed(cell/f'{name.replace("@","_")}.npz',**{key:getattr(events,key).numpy() for key in ('x','y','t','p')})
            ts=metrics['timing_structure']
            print(f'{sequence} {name}: {len(events)}/{len(target)} voxel={metrics["voxel_grid"]["cosine"]:.4f} '
                  f'chamfer={ts["chamfer_xyt"]:.3f} chamfer_motion={ts["chamfer_motion"]:.3f} ignll_r={ts["ig_nll_robust"]:.3f} '
                  f'w1={ts["log_isi_w1"]:.3f} same_ts={ts["same_ts_fraction"]:.3f}',flush=True)
    if source!=content_fingerprint(ROOT,assets):raise RuntimeError('Source changed during comparison')
    (args.output/'summary.json').write_text(json.dumps(dict(source_fingerprint=source,rows=rows),indent=2,default=float)+'\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
