#!/usr/bin/env python3
"""Fit a bounded temporal Gaussian clip with RGB or RGB + training events.

Evaluation event windows and their exclusion margin are fixed before training.
The explicit known_scene policy permits RGB observations at event test times;
the default temporal_holdout keeps the original RGB exclusions.
Event supervision is opt-in and restricted to registered
training/selection intervals outside every benchmark exclusion window.
The resulting checkpoint is self-contained and shared by every simulator.
"""
from __future__ import annotations
import argparse,os
from dataclasses import replace
import json
import hashlib
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import h5py
import numpy as np
import torch
import torch.nn.functional as F

from evroot.adapters.static_gsplat_scene import StaticGsplatSceneAdapter
from evroot.adapters.camera_trajectory import CameraTrajectory,SE3Trajectory,rotmat_to_quat
from evroot.renderer.swept_frustum import static_swept_mask
from evroot.renderer.reference_rasterizer import evaluate_sh_with_tangent
from experiments.scripts.prepare_m3ed import _calibration,_undistort,_timestamps


def log_brightness(image,epsilon):
    if epsilon<=0:raise ValueError('Positive log fitting epsilon required')
    return torch.log((image*image.new_tensor([.299,.587,.114])).sum(-1).clamp_min(0)+epsilon)


def event_log_brightness(image,epsilon):
    """Log signal seen by the event sensor: shared radiometric response applied to display luminance."""
    from evroot.sensor.radiometry import apply
    return apply(log_brightness(image,epsilon),eps=epsilon)[0]


def temporal_log_residual(prediction,previous,target,previous_target,epsilon):
    return ((log_brightness(prediction,epsilon)-log_brightness(previous,epsilon))-
            (log_brightness(target,epsilon)-log_brightness(previous_target,epsilon)))


def load_context(sequence,window,roi,context_s,warmup_s,margin_s,raw_file=None,trajectory=None,stereo_rgb=False,
                 rgb_observation_policy='temporal_holdout'):
    processed=ROOT/'data/processed/m3ed'/sequence
    from evroot.io.m3ed_windows import load_manifest
    manifest=load_manifest(sequence)
    interval=next(w for w in manifest['windows'] if w['id']==window)
    origin=int(manifest['origin_us'])
    center=(interval['start_s']+interval['end_s'])/2
    start,end=center-context_s/2,center+context_s/2
    from evroot.adapters.motion_bundle import MotionBundle
    trajectory=trajectory or processed/'trajectory'
    bundle=MotionBundle.load(trajectory)
    if start < float(bundle.times[0]) or end > float(bundle.times[-1]):
        raise ValueError('Context falls outside available trajectory')
    event_scene_path=ROOT/'data/reconstructions/m3ed'/sequence/'ckpts'
    candidates=sorted(event_scene_path.glob('ckpt_*_rank0.pt'),key=lambda p:int(p.name.split('_')[1]))
    checkpoint=candidates[-1]
    scene=StaticGsplatSceneAdapter.from_checkpoint(checkpoint,trajectory,width=1280,height=720)
    raw=raw_file or ROOT/'data/raw/m3ed'/sequence/f'{sequence}_data.h5'
    camera_specs={};camera_paths={};rows=[]
    with h5py.File(raw,'r') as f:
        ts=_timestamps(f['ovc/ts'][...]);relative=(ts-origin)*1e-6
        available=np.flatnonzero((relative>=start)&(relative<=end))
        for side in ('left','right') if stereo_rgb else ('left',):
            Kvalues,resolution,distortion,model,event_T_image=_calibration(f,'ovc/'+side)
            fx,fy,cx,cy=Kvalues
            K=torch.tensor([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=torch.float64)
            if bundle.metadata.get('intrinsics_convention')=='opencv':
                K[0,2]+=.5;K[1,2]+=.5
            poses=bundle.c2w.double()@torch.from_numpy(event_T_image)
            image_path=CameraTrajectory(SE3Trajectory(bundle.times,poses[:,:3,3],rotmat_to_quat(poses[:,:3,:3])),
                K,resolution[0],resolution[1],pose_space='c2w')
            x,y,w,h=roi
            event_K=scene.camera_traj.intrinsics
            ox=max(0,math.floor((x+float(K[0,2])-float(event_K[0,2])-64)/16)*16)
            oy=max(0,math.floor((y+float(K[1,2])-float(event_K[1,2])-96)/16)*16)
            ow=min(resolution[0]-ox,math.ceil((w+128)/16)*16)
            oh=min(resolution[1]-oy,math.ceil((h+192)/16)*16)
            camera_paths[side]=image_path.crop(ox,oy,ow,oh)
            camera_specs[side]=dict(roi=[ox,oy,ow,oh],intrinsics=K.tolist(),
                sensor_resolution=list(resolution),event_from_ovc=event_T_image.tolist())
            for index in available:
                t=float(relative[index])
                excluded=any(wi['start_s']-margin_s<=t<wi['end_s']+margin_s for wi in manifest['windows'])
                image=np.asarray(f['ovc/'+side+'/data'][int(index)]).squeeze(-1)
                image=_undistort(image,Kvalues,distortion,model)[oy:oy+oh,ox:ox+ow]
                rows.append(dict(time=t,camera=side,camera_path=camera_paths[side],source_index=int(index),excluded=excluded,
                    image=torch.from_numpy(image.copy()).float()[None,...,None].expand(-1,-1,-1,3)/255))
    rows.sort(key=lambda r:(r['time'],r['camera']))
    from evroot.training.rgb_observations import partition_rgb_rows
    training,validation,heldout=partition_rgb_rows(rows,observation_policy=rgb_observation_policy)
    left=camera_specs['left']
    return scene,camera_paths['left'],training,validation,heldout,dict(
        sequence=sequence,window=window,reference_time=center,valid_time_range=[start,end],
        event_roi=list(roi),event_intrinsics=scene.camera_traj.intrinsics.tolist(),
        intrinsics_convention=bundle.metadata.get('intrinsics_convention','legacy_as_stored'),
        raster_intrinsics_convention='colmap',
        event_interval=[interval['start_s'],interval['end_s']],warmup_s=warmup_s,
        image_exclusion_margin_s=margin_s,ovc_roi=left['roi'],
        rgb_observation_policy=rgb_observation_policy,
        rgb_exclusion_applied=rgb_observation_policy=='temporal_holdout',
        event_exclusion_margin_s=margin_s,
        test_time_rgb_metrics_are_heldout=rgb_observation_policy=='temporal_holdout',
        ovc_intrinsics=left['intrinsics'],ovc_sensor_resolution=left['sensor_resolution'],event_from_ovc=left['event_from_ovc'],
        rgb_cameras=camera_specs,
        events_used_for_training=False,source_checkpoint=str(checkpoint.relative_to(ROOT)),
        shared_trajectory=str(trajectory),trajectory_policy=bundle.source,
        roi_projection_policy='native_sensor_fov_then_crop',
        training_image_times=[r['time'] for r in training],
        validation_image_times=[r['time'] for r in validation],
        heldout_image_times=[r['time'] for r in rows if r['excluded']] if rgb_observation_policy=='temporal_holdout' else [],
        event_test_time_rgb_image_times=[r['time'] for r in rows if r['excluded']])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequence',required=True)
    p.add_argument('--window',default='w2')
    p.add_argument('--raw-file',type=Path,help='Optional external raw H5; outputs remain self-contained')
    p.add_argument('--trajectory',type=Path,help='Shared trajectory override, also required for all test simulators')
    p.add_argument('--roi',type=int,nargs=4,default=[480,272,320,176])
    p.add_argument('--context-s',type=float,default=1.)
    p.add_argument('--warmup-s',type=float,default=.1)
    p.add_argument('--image-exclusion-margin-s',type=float,default=.1)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--eval-every',type=int,default=50)
    p.add_argument('--max-offset-m',type=float,default=.1)
    p.add_argument('--max-speed-mps',type=float,default=2.)
    p.add_argument('--max-scale-factor',type=float,default=1.,help='Bounded covariance refinement; 1 freezes scales')
    p.add_argument('--opacity-logit-bound',type=float,default=0.,help='Bounded opacity refinement; 0 freezes opacity')
    p.add_argument('--log-weight',type=float,default=0.)
    p.add_argument('--temporal-weight',type=float,default=0.)
    p.add_argument('--fit-log-epsilon',type=float,default=.01)
    p.add_argument('--max-pair-gap-s',type=float,default=.25)
    p.add_argument('--selection-metric',choices=('photometric','contrast'),default='photometric')
    p.add_argument('--event-weight',type=float,default=0.,help='Enable joint RGB/event fitting when positive')
    p.add_argument('--event-bin-ms',type=float,default=20.)
    p.add_argument('--event-contrast',type=float,default=.1,help='Training-only sensor contrast, fixed before testing')
    p.add_argument('--event-log-epsilon',type=float,default=1e-6)
    p.add_argument('--event-loss',choices=('expected_huber','l1'),default='expected_huber')
    p.add_argument('--event-normalization',choices=('unit','training_variance'),default='unit')
    p.add_argument('--event-appearance-bound',type=float,default=0.,
        help='Optional bounded per-Gaussian event-camera SH0 residual; exported for EVERY simulator')
    p.add_argument('--event-rotation-bound-mrad',type=float,default=0.,help='Componentwise event-view rotation residual bound')
    p.add_argument('--event-translation-bound-m',type=float,default=0.,help='Componentwise event-view translation residual bound')
    p.add_argument('--event-pair-weight',type=float,default=0.,help='Additional phase-free consecutive pixel event constraint')
    p.add_argument('--event-pair-batch',type=int,default=8)
    p.add_argument('--event-pair-validation-size',type=int,default=64,help='Fixed selection subset, chosen before fitting')
    p.add_argument('--event-activity-weight',type=float,default=0.,help='Training-only sampled total-variation activity constraint')
    p.add_argument('--event-activity-segments',type=int,default=4,help='Uniform subdivisions per registered activity observation')
    p.add_argument('--event-view-teacher',type=Path,help='Optional frozen training-only E2VID spatial targets')
    p.add_argument('--event-view-weight',type=float,default=0.)
    p.add_argument('--seed-pixel-stride',type=int,default=0,help='Optional training-image detail seeds; zero disables')
    p.add_argument('--seed-sigma-pixels',type=float,default=.5)
    p.add_argument('--seed-opacity',type=float,default=.1)
    p.add_argument('--static-only',action='store_true')
    p.add_argument('--stereo-rgb',action='store_true',help='Use synchronized left/right training images with shared time exclusions')
    p.add_argument('--rgb-observation-policy',choices=('temporal_holdout','known_scene'),default='temporal_holdout',
        help='known_scene permits RGB at event test times; real test events remain strictly excluded')
    p.add_argument('--trajectory-refinement',choices=('none','spline'),default='none')
    p.add_argument('--pose-knot-ms',type=float,default=80.)
    p.add_argument('--pose-rotation-bound-mrad',type=float,default=3.)
    p.add_argument('--pose-translation-bound-m',type=float,default=.01)
    p.add_argument('--seed-time-policy',choices=('nearest_center','event_observed'),default='nearest_center',
        help='event_observed: detail seeds come only from an RGB frame inside registered training/selection event time')
    p.add_argument('--gap-activity-weight',type=float,default=0.,
        help='Penalize rendered log-signal activity inside event-unobserved intervals above kappa x nearby observed activity')
    p.add_argument('--gap-activity-kappa',type=float,default=1.5)
    p.add_argument('--gap-activity-every',type=int,default=2)
    p.add_argument('--output',type=Path)
    args=p.parse_args();torch.set_num_threads(2);torch.manual_seed(42)
    if args.image_exclusion_margin_s < .1:
        raise ValueError('The registered image exclusion margin cannot be reduced')
    if args.steps<1 or args.eval_every<1 or args.context_s<=.4 or args.max_offset_m<0 or args.max_speed_mps<0:
        raise ValueError('Invalid clip optimization settings')
    if args.max_scale_factor<1 or args.opacity_logit_bound<0:
        raise ValueError('Scale factor must be >=1 and opacity bound nonnegative')
    if args.pose_knot_ms<10 or min(args.pose_rotation_bound_mrad,args.pose_translation_bound_m)<0:
        raise ValueError('Invalid pose spline spacing or correction bounds')
    if (args.log_weight<0 or args.temporal_weight<0 or args.fit_log_epsilon<=0 or args.max_pair_gap_s<=0):
        raise ValueError('Invalid contrast fitting settings')
    if args.selection_metric=='contrast' and args.log_weight+args.temporal_weight==0:
        raise ValueError('Contrast checkpoint selection requires an active contrast loss')
    if args.event_weight<0 or args.event_bin_ms<=0 or args.event_contrast<=0 or args.event_log_epsilon<=0:
        raise ValueError('Invalid joint event fitting settings')
    if args.event_appearance_bound<0 or (args.event_appearance_bound>0 and args.event_weight==0):
        raise ValueError('Event appearance fitting requires joint training and a nonnegative bound')
    align_event_view=args.event_rotation_bound_mrad>0 or args.event_translation_bound_m>0
    if min(args.event_rotation_bound_mrad,args.event_translation_bound_m)<0 or (align_event_view and args.event_weight==0):
        raise ValueError('Event-view alignment requires nonnegative bounds and independent training events')
    if (args.event_pair_weight<0 or args.event_pair_batch<1 or args.event_pair_validation_size<1
            or (args.event_pair_weight and args.event_weight==0)):
        raise ValueError('Event pairs require joint training and positive batch/subset sizes')
    if args.seed_pixel_stride<0 or args.seed_sigma_pixels<=0 or not 0<args.seed_opacity<1:
        raise ValueError('Invalid training-image Gaussian seed settings')
    if (args.event_activity_weight<0 or not 2<=args.event_activity_segments<=8
            or (args.event_activity_weight and not args.event_weight)):
        raise ValueError('Activity constraint requires joint fitting and 2..8 uniform segments')
    if (args.event_view_weight<0 or bool(args.event_view_teacher)!=bool(args.event_view_weight)
            or (args.event_view_weight and not args.event_weight)):
        raise ValueError('Event-view pseudo supervision requires a directory, positive weight and joint event fitting')
    output=args.output or ROOT/'data/reconstructions/m3ed_temporal'/args.sequence/args.window
    if (output/'refined.pt').exists():raise FileExistsError(f'Refusing to replace existing clip: {output}')
    output.mkdir(parents=True,exist_ok=True)
    scene,path,training,validation,heldout,metadata=load_context(args.sequence,args.window,args.roi,
        args.context_s,args.warmup_s,args.image_exclusion_margin_s,args.raw_file,args.trajectory,args.stereo_rgb,
        args.rgb_observation_policy)
    rgb_test_key='known_scene_test_time_rgb' if args.rgb_observation_policy=='known_scene' else 'heldout'
    center=metadata['reference_time'];start,end=metadata['valid_time_range']
    event_rows=[];event_pair_bins=[];event_pairs={'training':[],'validation':[]}
    event_normalizer=1.
    if args.event_weight:
        from evroot.training.event_supervision import event_training_plan,signed_event_counts,unsigned_event_counts
        from evroot.io.m3ed import read_events
        from evroot.io.m3ed_windows import load_manifest
        manifest=load_manifest(args.sequence)
        intervals=[(r['start_s'],r['end_s']) for r in manifest['windows']]
        plan=event_training_plan(start,end,intervals,margin=args.image_exclusion_margin_s,
            bin_s=args.event_bin_ms/1000)
        raw=args.raw_file or ROOT/'data/raw/m3ed'/args.sequence/f'{args.sequence}_data.h5'
        for item in plan:
            # Read each approved half-open interval independently.  In
            # particular, never load a contiguous context spanning test events.
            events=read_events(raw,int(round(item['start_s']*1e6))+manifest['origin_us'],
                int(round(item['end_s']*1e6))+manifest['origin_us'],
                origin_us=manifest['origin_us'],roi=tuple(args.roi))
            event_rows.append(item|{'signed_counts':signed_event_counts(events,args.roi[2],args.roi[3]).cuda(),
                                   'events':len(events.x)})
            if args.event_activity_weight:
                event_rows[-1]['unsigned_counts']=unsigned_event_counts(events,args.roi[2],args.roi[3]).cuda()
            if args.event_pair_weight:event_pair_bins.append(item|{'events':events})
        val_intervals=[(r['start_s'],r['end_s']) for r in plan if r['role']=='validation']
        # RGB training must not reuse event-selection timestamps either.
        available_images=sorted(training+validation,key=lambda r:r['time'])
        from evroot.training.rgb_observations import joint_rgb_rows
        training,validation=joint_rgb_rows(available_images,val_intervals,observation_policy=args.rgb_observation_policy)
        if len(training)<4 or len(validation)<2:
            raise ValueError('Too few RGB frames after joint temporal partition')
        if args.event_normalization=='training_variance':
            # One scalar from training bins only; using per-bin normalization
            # would reweight zero/active observations and bias their mean.
            event_normalizer=max(.01,float(torch.stack([
                r['signed_counts'].square().mean() for r in event_rows if r['role']=='training']).mean()))
        metadata.update(events_used_for_training=True,event_supervision=dict(
            objective='multiscale_signed_contrast_'+args.event_loss,contrast=args.event_contrast,
            epsilon=args.event_log_epsilon,bin_s=args.event_bin_ms/1000,
            normalization=args.event_normalization,normalizer=event_normalizer,
            partitions=[{k:v for k,v in r.items() if k not in {'signed_counts','unsigned_counts'}} for r in event_rows],
            excluded_intervals=[[a-args.image_exclusion_margin_s,b+args.image_exclusion_margin_s] for a,b in intervals],
            raw_source=dict(path=str(raw),bytes=raw.stat().st_size),
            selection='RGB validation + independent event validation; benchmark events inaccessible'),
            training_image_times=[r['time'] for r in training],validation_image_times=[r['time'] for r in validation])
        if args.event_activity_weight:
            metadata['event_supervision']['activity']=dict(weight=args.event_activity_weight,
                segments=args.event_activity_segments,objective='multiscale sampled log total variation / contrast; expected activity only')
        if args.event_pair_weight:
            from evroot.training.event_pairs import partitioned_event_pairs
            event_pairs=partitioned_event_pairs(event_pair_bins,args.roi[2],args.roi[3])
            if not all(event_pairs.values()):raise ValueError('Need consecutive pixel events in training AND independent selection time')
            rng=np.random.default_rng(42)
            pair_counts={role:len(rows) for role,rows in event_pairs.items()}
            for role,rows in event_pairs.items():
                indices=rng.permutation(len(rows))
                if role=='validation':indices=indices[:args.event_pair_validation_size]
                event_pairs[role]=[rows[int(i)] for i in indices]
            metadata['event_supervision']['consecutive_pairs']=dict(weight=args.event_pair_weight,
                counts=pair_counts,selection_pairs=len(event_pairs['validation']),seed=42,
                target='L(t_i)-L(t_(i-1))=p_i*C; robust approximate sensor constraint',
                boundary_policy='connected same-role observed intervals only; gaps and test exclusions break pairs')
            del event_pair_bins
    teacher_rows=[]
    if args.event_view_teacher:
        from evroot.training.event_view_teacher import load_teacher
        teacher_rows,teacher_manifest=load_teacher(args.event_view_teacher,args.sequence,args.roi,
            plan,metadata['event_supervision']['excluded_intervals'])
        from evroot.evaluation.provenance import file_sha256
        metadata['event_supervision']['pseudo_spatial_teacher']=dict(directory=str(args.event_view_teacher),
            weight=args.event_view_weight,manifest=teacher_manifest,
            arrays_sha256=file_sha256(args.event_view_teacher/'teacher.npz'),
            objective='multiscale standardized log gray shape and gradients; no test events, no inference images')
    measurements=hashlib.sha256()
    for role,rows in [('training',training),('validation',validation)]:
        for row in rows:
            measurements.update(f'{role}:{row["source_index"]}:{row["time"]:.9f}'.encode())
            if args.stereo_rgb:measurements.update(row['camera'].encode())
            measurements.update(row['image'].contiguous().numpy().tobytes())
    for row in event_rows:
        measurements.update(f'{row["role"]}:{row["start_s"]:.9f}:{row["end_s"]:.9f}'.encode())
        measurements.update(row['signed_counts'].cpu().contiguous().numpy().tobytes())
        if 'unsigned_counts' in row:
            measurements.update(row['unsigned_counts'].cpu().contiguous().numpy().tobytes())
    if args.event_pair_weight:measurements.update(json.dumps(event_pairs,sort_keys=True).encode())
    for row in teacher_rows:
        measurements.update(f"teacher:{row['role']}:{row['time']:.9f}".encode())
        measurements.update(row['image'].numpy().tobytes())
    metadata['training_and_selection_measurements_sha256']=measurements.hexdigest()
    # This mask remains conservative throughout fitting: each learned center
    # stays within offset + speed*half-duration of its original center.
    bound=math.sqrt(3)*(args.max_offset_m+args.max_speed_mps*args.context_s/2)
    event_path=scene.crop_camera(*args.roi).camera_traj
    pose_spline=None;world_pose_margin=0.
    if args.trajectory_refinement=='spline':
        from evroot.training.pose_spline import BoundedPoseSpline
        cam,_=event_path.sample_with_tangent(center)
        anchor=torch.linalg.inv(cam.world_to_camera.double())
        pose_spline=BoundedPoseSpline(start,end,args.pose_knot_ms/1000,anchor,
            args.pose_rotation_bound_mrad*1e-3,args.pose_translation_bound_m)
        travel=float((event_path.se3_w2c.translations-anchor[:3,3]).norm(dim=-1).max())
        distance=float((scene.primitives.means3d.double()-anchor[:3,3]).norm(dim=-1).max())+travel
        angle=math.sqrt(3)*args.pose_rotation_bound_mrad*1e-3
        world_pose_margin=math.sqrt(3)*args.pose_translation_bound_m+2*math.sin(min(math.pi,angle)/2)*distance
        metadata['trajectory_refinement']=dict(policy='shared_rgb_event_pose_spline',
            observations='RGB policy above plus registered training/selection events only; no test events',
            **pose_spline.metadata())
    pose_margin=0.
    if align_event_view:
        cam,_=event_path.sample_with_tangent(center);camera_center=torch.linalg.inv(cam.world_to_camera.double())[:3,3]
        travel=float((event_path.se3_w2c.translations-camera_center).norm(dim=-1).max())
        distance=float((scene.primitives.means3d.double()-camera_center).norm(dim=-1).max())+travel
        angle=math.sqrt(3)*args.event_rotation_bound_mrad*1e-3
        pose_margin=math.sqrt(3)*args.event_translation_bound_m+2*math.sin(min(math.pi,angle)/2)*distance
    envelope=replace(scene.primitives,scales=scene.primitives.scales*args.max_scale_factor)
    keep=static_swept_mask(envelope,path,start,end,max_mean_displacement=bound+world_pose_margin)
    for row in training:
        if row.get('camera')=='right':
            keep|=static_swept_mask(envelope,row['camera_path'],start,end,max_mean_displacement=bound+world_pose_margin)
            break
    keep|=static_swept_mask(envelope,event_path,start,end,max_mean_displacement=bound+pose_margin+world_pose_margin)
    prim=replace(scene.primitives,**{k:v[keep].cuda() for k,v in vars(scene.primitives).items()})
    del scene
    for row in training+validation+heldout:row['image']=row['image'].cuda()
    if args.seed_pixel_stride:
        from gsplat import rasterization
        from evroot.training.pixel_seeds import depth_surface_seeds
        # This frame is selected by timestamp only, AFTER the strict training
        # partition. Never seed from a held-out image or real test event map.
        seed_pool=training
        if args.seed_time_policy=='event_observed':
            excluded=metadata.get('event_supervision',{}).get('excluded_intervals',[])
            seed_pool=[row for row in training if not any(a<=row['time']<b for a,b in excluded)]
            if not seed_pool:raise ValueError('No event-observed RGB training frame available for seeding')
        seed_row=min(seed_pool,key=lambda row:abs(row['time']-center))
        camera,_=seed_row.get('camera_path',path).sample_with_tangent(seed_row['time'])
        native=camera.projection_window;render_K=camera.intrinsics.cuda().float().clone()
        rw,rh=camera.width,camera.height
        if native is not None:
            rw,rh,ox,oy=native;render_K[0,2]+=ox;render_K[1,2]+=oy
        with torch.no_grad():
            rgbd,coverage,_=rasterization(means=prim.means3d,quats=prim.rotations,scales=prim.scales,
                opacities=prim.opacity.reshape(-1),colors=torch.zeros_like(prim.means3d),
                viewmats=camera.world_to_camera.cuda().float()[None],Ks=render_K[None],width=rw,height=rh,
                near_plane=.1,eps2d=.3,packed=False,render_mode='RGB+ED')
            depth=rgbd[0,...,-1];alpha=coverage[0,...,0]
            if native is not None:
                depth=depth[oy:oy+camera.height,ox:ox+camera.width];alpha=alpha[oy:oy+camera.height,ox:ox+camera.width]
            seeds=depth_surface_seeds(depth,seed_row['image'][0],alpha,camera,
                stride=args.seed_pixel_stride,sigma_pixels=args.seed_sigma_pixels,
                opacity=args.seed_opacity,sh_count=prim.sh_coeffs.shape[1])
            prim=replace(prim,**{key:torch.cat((getattr(prim,key),getattr(seeds,key))) for key in vars(prim)})
        metadata['training_detail_seeds']=dict(source_index=seed_row['source_index'],time_s=seed_row['time'],
            time_policy=args.seed_time_policy,
            count=len(seeds.means3d),stride=args.seed_pixel_stride,sigma_pixels=args.seed_sigma_pixels,
            opacity=args.seed_opacity,depth='current shared Gaussian expected depth, alpha > .5',
            input_partition=('RGB training only; known-scene test-time RGB permitted, selection time excluded'
                if args.rgb_observation_policy=='known_scene' else
                'RGB training only; time-nearest frame outside all exclusions and selection time'))
        print(json.dumps(dict(training_detail_seeds=metadata['training_detail_seeds'])),flush=True)
    metadata.update(input_gaussians=len(keep),retained_base_gaussians=int(keep.sum()),retained_gaussians=len(prim.means3d),
        displacement_bound_m=bound,event_view_margin_m=pose_margin,model='linear_means_sh0_v1',static_only=args.static_only,
        optimization=vars(args)|{'output':str(output),'raw_file':str(args.raw_file) if args.raw_file else None,
            'trajectory':str(args.trajectory) if args.trajectory else None,
            'event_view_teacher':str(args.event_view_teacher) if args.event_view_teacher else None},
        checkpoint_selection=f'minimum {args.selection_metric} RGB validation loss'+
            (' + independent training-context event validation' if args.event_weight else '')+' outside exclusion windows')
    metadata.update(inference_appearance='event_refined_sh0' if args.event_appearance_bound else 'shared_rgb',
        rgb_training_report_head='OVC branch; inference branch is reported separately when different')
    from evroot.evaluation.provenance import content_fingerprint
    fingerprint_files=[ROOT/metadata['source_checkpoint'],ROOT/'data/processed/m3ed'/args.sequence/'manifest.json',
        *sorted(Path(metadata['shared_trajectory']).glob('*'))]
    if args.event_view_teacher:fingerprint_files.extend([args.event_view_teacher/'teacher.npz',args.event_view_teacher/'manifest.json'])
    if os.environ.get('EVENTGS_M3ED_WINDOW_REGISTRY'):
        reg=Path(os.environ['EVENTGS_M3ED_WINDOW_REGISTRY']);reg=reg if reg.is_absolute() else ROOT/reg
        fingerprint_files.append(reg);metadata['window_registry']=str(reg)
    source_at_start=content_fingerprint(ROOT,fingerprint_files)
    metadata['source_fingerprint']=source_at_start
    (output/'training_plan.json').write_text(json.dumps(metadata,indent=2)+'\n')
    n=len(prim.means3d)
    offset=torch.nn.Parameter(torch.zeros(n,3,device='cuda'))
    velocity=torch.nn.Parameter(torch.zeros_like(offset),requires_grad=not args.static_only)
    dc=torch.nn.Parameter(torch.zeros_like(offset))
    dc_velocity=torch.nn.Parameter(torch.zeros_like(offset),requires_grad=not args.static_only)
    scale_delta=torch.nn.Parameter(torch.zeros_like(offset),requires_grad=args.max_scale_factor>1)
    opacity_delta=torch.nn.Parameter(torch.zeros_like(prim.opacity.reshape(-1)),requires_grad=args.opacity_logit_bound>0)
    event_dc=torch.nn.Parameter(torch.zeros(n,1,device='cuda'),requires_grad=args.event_appearance_bound>0)
    event_rotation=torch.nn.Parameter(torch.zeros(3,dtype=torch.float64),requires_grad=args.event_rotation_bound_mrad>0)
    event_translation=torch.nn.Parameter(torch.zeros(3,dtype=torch.float64),requires_grad=args.event_translation_bound_m>0)
    base_logit=torch.logit(prim.opacity.reshape(-1).clamp(1e-7,1-1e-7))
    optimizer=torch.optim.Adam([{'params':[offset],'lr':.01},{'params':[velocity],'lr':.005},
        {'params':[dc],'lr':.01},{'params':[dc_velocity],'lr':.01},
        {'params':[scale_delta],'lr':.01},{'params':[opacity_delta],'lr':.01},
        {'params':[event_dc],'lr':.01},{'params':[event_rotation,event_translation],'lr':.01}])
    if pose_spline is not None:optimizer.add_param_group({'params':pose_spline.parameters(),'lr':.003})
    from gsplat import rasterization
    from evroot.training.camera_alignment import bounded_body_transform,corrected_view
    def parameters():
        return (prim.means3d+args.max_offset_m*offset.tanh(),
                args.max_speed_mps*velocity.tanh(),prim.sh_coeffs[:,:1]+dc[:,None],dc_velocity,
                prim.scales*torch.exp(math.log(args.max_scale_factor)*scale_delta.tanh()) if args.max_scale_factor>1 else prim.scales,
                torch.sigmoid(base_logit+args.opacity_logit_bound*opacity_delta.tanh()) if args.opacity_logit_bound else prim.opacity.reshape(-1),
                prim.sh_coeffs[:,:1]+dc[:,None]+args.event_appearance_bound*event_dc.tanh()[:,None],
                bounded_body_transform(event_rotation,event_translation,args.event_rotation_bound_mrad*1e-3,args.event_translation_bound_m))
    def render(row,render_path=None,use_event_head=False):
        means,speed,sh0,sh_speed,scales,opacity,event_sh0,body_transform=parameters();dt=row['time']-center
        if use_event_head:sh0=event_sh0
        means=means+speed*dt
        sh=torch.cat((sh0+sh_speed[:,None]*dt,prim.sh_coeffs[:,1:]),1)
        camera,_=(render_path or row.get('camera_path',path)).sample_with_tangent(row['time'])
        view=camera.world_to_camera
        if pose_spline is not None:view=pose_spline.correct_view(view,row['time'])
        if align_event_view and render_path is event_path:view=corrected_view(view,body_transform)
        view=view.cuda().float()
        c2w=torch.linalg.inv(view);dirs=F.normalize(means-c2w[:3,3],dim=-1)
        # Use the same activated SH convention as the inference signal.
        colors,_=evaluate_sh_with_tangent(sh,torch.zeros_like(sh),dirs,torch.zeros_like(dirs))
        native=camera.projection_window
        render_K=camera.intrinsics.cuda().float().clone()
        render_width,render_height=camera.width,camera.height
        if native is not None:
            render_width,render_height,ox,oy=native
            render_K[0,2]+=ox;render_K[1,2]+=oy
        rgb,_,_=rasterization(means=means,quats=prim.rotations,scales=scales,
            opacities=opacity,colors=colors,viewmats=view[None],
            Ks=render_K[None],width=render_width,height=render_height,
            near_plane=.1,eps2d=.3,packed=False,render_mode='RGB')
        if native is not None:rgb=rgb[:,oy:oy+camera.height,ox:ox+camera.width]
        return rgb
    def event_objective(row):
        from evroot.training.event_supervision import event_contrast_loss
        before=render({'time':row['start_s']},event_path,True)
        after=render({'time':row['end_s']},event_path,True)
        delta=(event_log_brightness(after,args.event_log_epsilon)-event_log_brightness(before,args.event_log_epsilon))[0]
        return event_contrast_loss(delta,row['signed_counts'],args.event_contrast,loss_kind=args.event_loss)/event_normalizer
    def pair_objective(rows):
        from evroot.training.event_pairs import pair_contrast_loss
        before=[];after=[]
        for row in rows:
            a=event_log_brightness(render({'time':row['t0']},event_path,True),args.event_log_epsilon)[0,row['y'],row['x']]
            b=event_log_brightness(render({'time':row['t1']},event_path,True),args.event_log_epsilon)[0,row['y'],row['x']]
            before.append(a);after.append(b)
        return pair_contrast_loss(torch.stack(before),torch.stack(after),
            torch.tensor([r['polarity'] for r in rows],device='cuda'),args.event_contrast)
    def activity_objective(row):
        from evroot.training.event_supervision import event_variation_loss
        times=np.linspace(row['start_s'],row['end_s'],args.event_activity_segments+1)
        samples=torch.stack([event_log_brightness(render({'time':float(t)},event_path,True),args.event_log_epsilon)[0]
                             for t in times])
        return event_variation_loss(samples,row['unsigned_counts'],args.event_contrast)/event_normalizer
    def evaluate_activity(rows):
        if not args.event_activity_weight:return None
        with torch.no_grad():return float(torch.stack([activity_objective(r) for r in rows]).mean())
    def evaluate_pairs(rows):
        if not rows:return None
        # Evaluate in bounded batches so selection never retains hundreds of
        # full sensor rasterization graphs or accumulates training gradients.
        with torch.no_grad():
            losses=[pair_objective(rows[i:i+args.event_pair_batch])*len(rows[i:i+args.event_pair_batch])
                for i in range(0,len(rows),args.event_pair_batch)]
            return float(torch.stack(losses).sum()/len(rows))
    teacher_training=[r for r in teacher_rows if r['role']=='training']
    teacher_validation=[r for r in teacher_rows if r['role']=='validation']
    def teacher_objective(row):
        from evroot.training.event_view_teacher import teacher_structure_loss
        prediction=render(row,event_path,True)[0]
        gray=(prediction*prediction.new_tensor([.299,.587,.114])).sum(-1)
        return teacher_structure_loss(gray,row['image'].to(gray))
    def evaluate_teacher(rows):
        if not rows:return None
        with torch.no_grad():return float(torch.stack([teacher_objective(r) for r in rows]).mean())
    event_training=[r for r in event_rows if r['role']=='training']
    event_validation=[r for r in event_rows if r['role']=='validation']
    def evaluate_events(rows):
        if not rows:return None
        with torch.no_grad():return float(torch.stack([event_objective(r) for r in rows]).mean())
    def evaluate(rows,use_event_head=False):
        if not rows:return None
        with torch.no_grad():
            predictions=[render(row,use_event_head=use_event_head) for row in rows]
            errors=[pred-row['image'] for pred,row in zip(predictions,rows)]
            log_errors=[log_brightness(pred,args.fit_log_epsilon)-log_brightness(row['image'],args.fit_log_epsilon)
                        for pred,row in zip(predictions,rows)]
            from evroot.training.rgb_observations import temporal_rgb_pairs
            pairs=[(log_errors[b]-log_errors[a]).abs().mean() for a,b in temporal_rgb_pairs(rows,args.max_pair_gap_s)]
            result=dict(l1=float(torch.stack([d.abs().mean() for d in errors]).mean()),
                psnr=-10*math.log10(max(1e-12,float(torch.stack([d.square().mean() for d in errors]).mean()))),
                log_l1=float(torch.stack([d.abs().mean() for d in log_errors]).mean()),
                temporal_log_mae=float(torch.stack(pairs).mean()) if pairs else None,
                temporal_pairs=len(pairs),prediction_min=float(torch.stack([v.min() for v in predictions]).min()),
                prediction_max=float(torch.stack([v.max() for v in predictions]).max()),
                prediction_fraction_above_one=float(torch.stack([(v>1).float().mean() for v in predictions]).mean()))
            result['per_camera']={side:dict(l1=float(torch.stack([d.abs().mean() for d,r in zip(errors,rows) if r.get('camera','left')==side]).mean()),
                psnr=-10*math.log10(max(1e-12,float(torch.stack([d.square().mean() for d,r in zip(errors,rows) if r.get('camera','left')==side]).mean()))))
                for side in sorted({r.get('camera','left') for r in rows})}
            return result
    def selection_score(metrics,event_metrics=None,pair_metrics=None,teacher_metrics=None,activity_metrics=None):
        value=metrics['l1']
        if args.selection_metric=='contrast':
            if args.temporal_weight and metrics['temporal_log_mae'] is None:
                raise ValueError('No RGB validation pair satisfies the maximum time gap')
            value+=args.log_weight*metrics['log_l1']+args.temporal_weight*(metrics['temporal_log_mae'] or 0.)
        return (value+args.event_weight*(event_metrics or 0.)+args.event_pair_weight*(pair_metrics or 0.)
            +args.event_view_weight*(teacher_metrics or 0.)+args.event_activity_weight*(activity_metrics or 0.))
    baseline=dict(training=evaluate(training),validation=evaluate(validation),**{rgb_test_key:evaluate(heldout)})
    if event_rows:baseline.update(event_training=evaluate_events(event_training),event_validation=evaluate_events(event_validation))
    if args.event_pair_weight:baseline['event_pair_validation']=evaluate_pairs(event_pairs['validation'])
    if teacher_rows:baseline['teacher_validation']=evaluate_teacher(teacher_validation)
    if args.event_activity_weight:baseline['activity_validation']=evaluate_activity(event_validation)
    print(json.dumps(dict(frames=[len(training),len(validation),len(heldout)],gaussians=n,baseline=baseline)),flush=True)
    best=selection_score(baseline['validation'],baseline.get('event_validation'),baseline.get('event_pair_validation'),baseline.get('teacher_validation'),baseline.get('activity_validation'));best_values=tuple(v.detach().cpu().clone() for v in parameters())
    gap_intervals=[]
    if args.gap_activity_weight:
        for a,b in metadata.get('event_supervision',{}).get('excluded_intervals',[]):
            a,b=max(a,start+0.025),min(b,end-0.025)
            if b-a>0.005:gap_intervals.append((a,b))
        metadata['gap_activity_prior']=dict(weight=args.gap_activity_weight,kappa=args.gap_activity_kappa,
            every=args.gap_activity_every,intervals=gap_intervals,
            rule='render-only: activity inside event-unobserved intervals <= kappa x activity 20ms outside them')
    best_step=0;history=[];began=time.perf_counter()
    best_pose=pose_spline.raw.detach().clone() if pose_spline is not None else None
    for step in range(1,args.steps+1):
        row=training[(step-1)%len(training)]
        prediction=render(row);target=row['image']
        photometric=(prediction-target).abs().mean()
        dx=(prediction[:,:,1:]-prediction[:,:,:-1])-(target[:,:,1:]-target[:,:,:-1])
        dy=(prediction[:,1:]-prediction[:,:-1])-(target[:,1:]-target[:,:-1])
        regularity=1e-4*offset.tanh().square().mean()+1e-4*velocity.tanh().square().mean()+1e-4*dc_velocity.square().mean()
        regularity+=1e-4*scale_delta.tanh().square().mean()+1e-4*opacity_delta.tanh().square().mean()
        regularity+=1e-4*event_dc.tanh().square().mean()
        if pose_spline is not None:regularity+=pose_spline.regularity().to(regularity)
        if align_event_view:
            regularity+=(1e-4*(event_rotation.tanh().square().mean()+event_translation.tanh().square().mean())).to(regularity)
        loss=photometric+.1*(dx.abs().mean()+dy.abs().mean())+regularity
        if args.log_weight:
            loss+=args.log_weight*(log_brightness(prediction,args.fit_log_epsilon)-
                log_brightness(target,args.fit_log_epsilon)).abs().mean()
        if args.temporal_weight:
            index=(step-1)%len(training)
            same_camera=[r for r in training if r.get('camera','left')==row.get('camera','left')]
            local_index=next(i for i,r in enumerate(same_camera) if r is row)
            adjacent=same_camera[local_index-1 if local_index else 1]
            if 0<abs(row['time']-adjacent['time'])<=args.max_pair_gap_s:
                previous=render(adjacent)
                loss+=args.temporal_weight*temporal_log_residual(prediction,previous,target,
                    adjacent['image'],args.fit_log_epsilon).abs().mean()
        event_loss=None
        if event_training:
            # Fixed traversal covers every bin without selecting examples by
            # benchmark scores or event density.
            event_loss=event_objective(event_training[(step-1)%len(event_training)])
            loss+=args.event_weight*event_loss
        pair_loss=None
        optimizer.zero_grad(set_to_none=True);loss.backward()
        teacher_loss=None
        if teacher_training:
            teacher_loss=teacher_objective(teacher_training[(step-1)%len(teacher_training)])
            (args.event_view_weight*teacher_loss).backward()
        activity_loss=None
        if args.event_activity_weight:
            activity_loss=activity_objective(event_training[(step-1)%len(event_training)])
            (args.event_activity_weight*activity_loss).backward()
        if args.event_pair_weight:
            rows=event_pairs['training'];position=(step-1)*args.event_pair_batch;pair_values=[]
            # Accumulate the same mean gradient without retaining 2*batch
            # native-resolution rasterization graphs. Never step parameters
            # between samples of this effective minibatch.
            for i in range(args.event_pair_batch):
                value=pair_objective([rows[(position+i)%len(rows)]])
                (args.event_pair_weight/args.event_pair_batch*value).backward()
                pair_values.append(value.detach())
            pair_loss=torch.stack(pair_values).mean()
        gap_loss=None
        if args.gap_activity_weight and step%max(1,args.gap_activity_every)==0 and gap_intervals:
            g0,g1=gap_intervals[(step//max(1,args.gap_activity_every))%len(gap_intervals)]
            delta=1e-3
            def activity(t):
                first=event_log_brightness(render({'time':float(t)},event_path,True),args.event_log_epsilon)
                second=event_log_brightness(render({'time':float(t)+delta},event_path,True),args.event_log_epsilon)
                return (second-first).abs().mean()/delta
            with torch.no_grad():
                reference=max(float(activity(max(start,g0-0.02))),float(activity(min(end-delta,g1+0.02))))
            tg=g0+(g1-g0-delta)*float(torch.rand(()))
            gap_loss=torch.relu(activity(tg)-args.gap_activity_kappa*reference)/max(reference,1e-3)
            (args.gap_activity_weight*gap_loss).backward()
        if align_event_view:
            for parameter in (event_rotation,event_translation):
                if parameter.requires_grad and (parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())):
                    raise RuntimeError('Event-view projection did not produce finite calibration gradients')
        if pose_spline is not None and (pose_spline.raw.grad is None or not bool(torch.isfinite(pose_spline.raw.grad).all())):
            raise RuntimeError('Pose spline did not produce finite calibration gradients')
        optimizer.step()
        if step%args.eval_every==0 or step==args.steps:
            val=evaluate(validation)
            event_val=evaluate_events(event_validation)
            pair_val=evaluate_pairs(event_pairs['validation'])
            teacher_val=evaluate_teacher(teacher_validation)
            activity_val=evaluate_activity(event_validation)
            history.append(dict(step=step,training_l1=float(photometric.detach()),validation=val,
                event_training_loss=float(event_loss.detach()) if event_loss is not None else None,
                event_validation_loss=event_val))
            history[-1].update(event_pair_training_loss=float(pair_loss.detach()) if pair_loss is not None else None,
                event_pair_validation_loss=pair_val,teacher_training_loss=float(teacher_loss.detach()) if teacher_loss is not None else None,
                teacher_validation_loss=teacher_val)
            history[-1].update(gap_activity_loss=float(gap_loss.detach()) if gap_loss is not None else None)
            history[-1].update(activity_training_loss=float(activity_loss.detach()) if activity_loss is not None else None,
                activity_validation_loss=activity_val)
            score=selection_score(val,event_val,pair_val,teacher_val,activity_val)
            history[-1]['selection_score']=score
            if score<best:
                best=score;best_step=step;best_values=tuple(v.detach().cpu().clone() for v in parameters())
                if pose_spline is not None:best_pose=pose_spline.raw.detach().clone()
            print(json.dumps(history[-1]),flush=True)
    means,speed,sh0,sh_speed,scales,opacity,event_sh0,body_transform=best_values
    splats=dict(means=means,scales=scales.log(),quats=prim.rotations.cpu(),
        opacities=torch.logit(opacity.clamp(1e-7,1-1e-7)),
        sh0=event_sh0,shN=prim.sh_coeffs[:,1:].cpu())
    if content_fingerprint(ROOT,fingerprint_files)!=source_at_start:
        raise RuntimeError('Source or input changed during training; refusing to certify this checkpoint')
    metadata['best_step']=best_step
    if pose_spline is not None:
        with torch.no_grad():pose_spline.raw.copy_(best_pose)
        metadata['trajectory_refinement'].update(pose_spline.metadata())
    if align_event_view or pose_spline is not None:
        from evroot.adapters.motion_bundle import MotionBundle,invert_se3_batch
        original=MotionBundle.load(metadata['shared_trajectory'])
        export_times=original.times
        if pose_spline is not None:
            export_times=torch.unique(torch.cat((export_times[(export_times>start)&(export_times<end)],
                torch.tensor([start,end],dtype=torch.float64))),sorted=True)
            with torch.no_grad():
                poses=torch.stack([pose_spline.transform(float(t))@
                    torch.linalg.inv(event_path.sample_with_tangent(float(t))[0].world_to_camera.double())@body_transform
                    for t in export_times])
        else:poses=original.c2w.double()@body_transform
        alignment=dict(body_transform=body_transform.tolist(),rotation_component_bound_mrad=args.event_rotation_bound_mrad,
            translation_component_bound_m=args.event_translation_bound_m,source_trajectory=metadata['shared_trajectory'],
            observations='registered training/selection events only; no benchmark event access')
        corrected=replace(original,times=export_times,c2w=poses,w2c=invert_se3_batch(poses),source='m3ed_shared_pose_spline_refinement' if pose_spline is not None else 'm3ed_training_event_view_alignment',
            metadata={**original.metadata,'event_view_alignment':alignment,
                      **({'trajectory_refinement':metadata['trajectory_refinement']} if pose_spline is not None else {}),
                      'training_measurements':metadata['training_and_selection_measurements_sha256']})
        corrected.save(output/'trajectory')
        metadata.update(event_view_alignment=alignment,shared_trajectory=str((output/'trajectory').resolve()))
    torch.save(dict(splats=splats,temporal=dict(model='linear_means_sh0_v1',means_velocity=speed,
        sh0_velocity=sh_speed,metadata=metadata),training_only_rgb_head=sh0 if args.event_appearance_bound else None),output/'refined.pt')
    # Strict mode reports held-out RGB. Known-scene RGB at event test times
    # is explicitly a reconstruction diagnostic, not an unseen-RGB score.
    with torch.no_grad():
        offset.copy_(torch.atanh(((means.cuda()-prim.means3d)/max(args.max_offset_m,1e-12)).clamp(-.999999,.999999)))
        velocity.copy_(torch.atanh((speed.cuda()/max(args.max_speed_mps,1e-12)).clamp(-.999999,.999999)))
        dc.copy_(sh0.cuda().squeeze(1)-prim.sh_coeffs[:,0]);dc_velocity.copy_(sh_speed.cuda())
        if args.max_scale_factor>1:
            scale_delta.copy_(torch.atanh(((scales.cuda()/prim.scales).log()/math.log(args.max_scale_factor)).clamp(-.999999,.999999)))
        if args.opacity_logit_bound:
            opacity_delta.copy_(torch.atanh(((torch.logit(opacity.cuda().clamp(1e-7,1-1e-7))-base_logit)/args.opacity_logit_bound).clamp(-.999999,.999999)))
        if args.event_appearance_bound:
            event_dc.copy_(torch.atanh(((event_sh0-sh0).mean(-1).cuda()/args.event_appearance_bound).clamp(-.999999,.999999)))
        if align_event_view:
            from scipy.spatial.transform import Rotation
            if args.event_rotation_bound_mrad:
                vector=torch.from_numpy(Rotation.from_matrix(body_transform[:3,:3].numpy()).as_rotvec())
                event_rotation.copy_(torch.atanh((vector/(args.event_rotation_bound_mrad*1e-3)).clamp(-.999999,.999999)))
            if args.event_translation_bound_m:
                event_translation.copy_(torch.atanh((body_transform[:3,3]/args.event_translation_bound_m).clamp(-.999999,.999999)))
    report=dict(metadata=metadata,baseline=baseline,selected=dict(training=evaluate(training),
        validation=evaluate(validation),**{rgb_test_key:evaluate(heldout)}),history=history,wall_s=time.perf_counter()-began)
    if event_rows:report['selected'].update(event_training=evaluate_events(event_training),event_validation=evaluate_events(event_validation))
    if args.event_pair_weight:report['selected']['event_pair_validation']=evaluate_pairs(event_pairs['validation'])
    if teacher_rows:report['selected']['teacher_validation']=evaluate_teacher(teacher_validation)
    if args.event_activity_weight:report['selected']['activity_validation']=evaluate_activity(event_validation)
    if args.event_appearance_bound:report['selected']['inference_head_'+rgb_test_key+'_RGB']=evaluate(heldout,True)
    (output/'refinement.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),best_step=best_step,selected=report['selected'])),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
