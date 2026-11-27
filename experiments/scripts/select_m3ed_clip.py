#!/usr/bin/env python3
"""Freeze a common scene using independent selection losses, never test events."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from evroot.evaluation.provenance import file_sha256


def selected_score(report):
    meta=report['metadata'];step=meta['best_step']
    if step:
        return float(next(row['selection_score'] for row in report['history'] if row['step']==step))
    base=report['baseline'];opt=meta['optimization'];rgb=base['validation'];score=rgb['l1']
    if opt['selection_metric']=='contrast':
        score+=opt['log_weight']*rgb['log_l1']+opt['temporal_weight']*(rgb['temporal_log_mae'] or 0.)
    for weight,key in [('event_weight','event_validation'),('event_pair_weight','event_pair_validation'),
                       ('event_view_weight','teacher_validation'),('event_activity_weight','activity_validation')]:
        score+=opt[weight]*(base.get(key) or 0.)
    return float(score)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates',nargs='+',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--gap-plausibility',action='store_true',
        help='Render-only gate: reject candidates whose activity inside event-unobserved intervals '
             'exceeds kappa x the busiest event-observed window nearby (no measurements read)')
    parser.add_argument('--gap-kappa',type=float,default=1.5)
    parser.add_argument('--method-config',type=Path,default=ROOT/'experiments/configs/paper_r5/method_r5.yaml')
    parser.add_argument('--observation-support',action='store_true',
        help='Evaluate the gate on the event-observation-supported scene (the scene all simulators will use)')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Preserve the frozen selection; choose a new output')
    rows=[];identity=None
    for directory in args.candidates:
        report_path=directory/'refinement.json';checkpoint=directory/'refined.pt'
        report=json.loads(report_path.read_text());meta=report['metadata']
        current=(meta['sequence'],meta['window'],meta['training_and_selection_measurements_sha256'],
                 meta['rgb_observation_policy'],meta.get('intrinsics_convention','legacy_as_stored'),
                 meta['source_fingerprint'])
        if identity is not None and current!=identity:raise ValueError('Candidate data/calibration/partition mismatch')
        identity=current;score=selected_score(report)
        if not math.isfinite(score):raise ValueError('Nonfinite independent selection loss')
        rows.append(dict(directory=str(directory.resolve()),checkpoint=str(checkpoint.resolve()),
            trajectory=meta['shared_trajectory'],selection_loss=score,best_step=meta['best_step'],
            checkpoint_sha256=file_sha256(checkpoint),report_sha256=file_sha256(report_path),
            source_fingerprint=meta['source_fingerprint'],static_only=meta['static_only']))
        if args.gap_plausibility:
            import yaml
            from evroot.evaluation.provenance import configure_renderer
            configure_renderer(yaml.safe_load(args.method_config.read_text()))
            from evroot.adapters.static_gsplat_scene import StaticGsplatSceneAdapter
            from evroot.adapters.observation_support import gap_plausibility,observation_supported
            roi=tuple(meta['event_roi'])
            scene=StaticGsplatSceneAdapter.from_checkpoint(checkpoint,Path(meta['shared_trajectory']),width=1280,height=720).crop_camera(*roi)
            if args.observation_support:scene,support=observation_supported(scene);rows[-1]['observation_support']=support
            rows[-1]['gap_plausibility']=gap_plausibility(scene,kappa=args.gap_kappa)
    eligible=[i for i,r in enumerate(rows) if r.get('gap_plausibility',{'passes':True})['passes']]
    if not eligible:
        # Strict pre-registered rule: selection happens only among candidates
        # that pass the render-only gate. If none passes, no scene is selected;
        # the window is reported as a method failure (never silently repaired).
        result=dict(rule='minimum independent selection objective among gap-plausible candidates',
            status='no_candidate_passes_gate',gap_plausibility_gate=True,observation_support=bool(args.observation_support),
            sequence=identity[0],window=identity[1],measurement_sha256=identity[2],
            rgb_observation_policy=identity[3],intrinsics_convention=identity[4],
            test_events_used=False,candidates=rows,selected=None)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
        return 3
    winner=min(eligible,key=lambda i:rows[i]['selection_loss'])
    result=dict(status='selected',rule='minimum independent selection objective among gap-plausible candidates; ties keep candidate argument order'
        if args.gap_plausibility else 'minimum independent selection objective; ties keep candidate argument order',
        gap_plausibility_gate=bool(args.gap_plausibility),observation_support=bool(args.observation_support),
        sequence=identity[0],window=identity[1],measurement_sha256=identity[2],
        rgb_observation_policy=identity[3],intrinsics_convention=identity[4],
        test_events_used=False,candidates=rows,selected=rows[winner])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
