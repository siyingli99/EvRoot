#!/usr/bin/env python3
"""Calibrate on M3ED calibration clips and evaluate held-out real events."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evroot.adapters.static_gsplat_scene import StaticGsplatSceneAdapter  # noqa: E402
from evroot.baselines.open_source import render_gray_frames, run_esim_baseline, run_v2e_baseline, run_voltmeter_baseline, run_v2ce_baseline  # noqa: E402
from evroot.evaluation.real_event_metrics import evaluate_real_events  # noqa: E402
from evroot.io.m3ed import read_events  # noqa: E402
from evroot.evaluation.provenance import content_fingerprint
from experiments.scripts.evaluation_core import _oracle, _run_event_time  # noqa: E402
from experiments.scripts.run_scale import _event_sanity, _leaf_q_stats, _save_event_batch  # noqa: E402


def _checkpoint(root: Path, sequence: str, step: int, window=None) -> Path:
    if window is not None:
        temporal=root/sequence/window/'refined.pt'
        if temporal.is_file():return temporal
    preferred = root / sequence / "ckpts" / f"ckpt_{step}_rank0.pt"
    if preferred.is_file():
        return preferred
    candidates = sorted((root / sequence / "ckpts").glob("ckpt_*_rank0.pt"))
    if not candidates:
        raise FileNotFoundError(f"no M3ED gsplat checkpoint for {sequence}: {preferred}")
    return candidates[-1]


def _scene_checkpoint(root,sequence,window,real):
    configured=real.get('scene_checkpoints',{}).get(sequence,{}).get(window)
    if configured:
        path=ROOT/configured
        if not path.is_file():raise FileNotFoundError(f'Configured shared clip is missing: {path}')
        return path
    return _checkpoint(root,sequence,int(real['reconstruction_step']),window)


def _shared_trajectory(sequence,window,real):
    configured=real.get('trajectories',{}).get(sequence,{}).get(window)
    return ROOT/configured if configured else ROOT/'data/processed/m3ed'/sequence/'trajectory'


def _score(metrics: dict) -> float:
    return (
        0.30 * metrics["voxel_grid"]["cosine"]
        + 0.25 * metrics["count_map"]["cosine"]
        + 0.25 * metrics["time_surface"]["cosine"]
        - 0.10 * min(metrics["event_count_relative_error"], 2.0)
        - 0.10 * metrics["positive_ratio_absolute_error"]
    )


def _run_method(method, scene, reference, case_dir, *, start, end, width, height, cp, cn,
                method_cfg, experiment_cfg, signature):
    destination = case_dir / method
    destination.mkdir(parents=True, exist_ok=True)
    near = float(method_cfg["scene"].get("near_plane", 0.1))
    eps = float(method_cfg["event_camera"]["luminance_epsilon"])
    backend = str(method_cfg["renderer_backend"]["name"])
    started = time.perf_counter()
    score_start = start
    earliest = float(scene.camera_traj.se3_w2c.times[0])
    start = max(earliest, start-float(experiment_cfg['real_event_benchmark'].get('warmup_s', 0.1)))
    extra = {'warmup_s': score_start-start}
    extra['projection_window']=scene.camera_traj.projection_window
    phase_seed=experiment_cfg['real_event_benchmark'].get('initial_phase_seed')
    roi=experiment_cfg['real_event_benchmark'].get('native_roi')
    phase_origin=tuple(roi[:2]) if roi else (0,0)
    phase_args=dict(phase_seed=phase_seed,phase_origin=phase_origin)
    extra['initial_phase']=dict(policy='uniform_unknown_memory' if phase_seed is not None else 'zero_residual',
        seed=phase_seed,native_origin=list(phase_origin))
    if experiment_cfg['real_event_benchmark'].get('swept_support', True):
        scene=scene.with_swept_support(start,end,near=near)
        extra['support']=scene.support_metadata
    print(f'[real] {method} C={cp:g} [{score_start:.6f},{end:.6f}) support={extra.get("support",{}).get("retained_gaussians","all")}',flush=True)
    if method == "street_event_gs":
        prediction, compute, diagnostics = _run_event_time(
            scene, start, end, method_cfg["event_time"], backend, near, eps, cp, cn, **phase_args
        )
        extra["q"] = _leaf_q_stats(diagnostics)
        extra['renderer_setup_wall_s']=float(diagnostics.renderer_setup_wall_s)
        extra['pipeline_wall_s']=compute+extra['renderer_setup_wall_s']
    elif method.startswith("rgb_threshold_"):
        fps = float(method.split("_")[-1].removesuffix("hz"))
        t0 = time.perf_counter()
        prediction = _oracle(scene, start, end, 1.0 / fps, width, height, cp, cn, eps, near, **phase_args)
        compute = time.perf_counter() - t0
        extra["rgb_frames"] = int(math.ceil((end - start) * fps)) + 1
    elif (experiment_cfg['real_event_benchmark'].get('native_float_input',False)
            and len(method.split('_'))==2 and method.startswith(('esim_','v2e_'))):
        from evroot.baselines.float_native import render_float_cache,run_float_native_baseline
        native_name=method.split('_')[0];fps=float(method.split('_')[-1].removesuffix('hz'))
        cache=case_dir.parent/'float_rgb_inputs'/f'{fps:g}hz'
        frame_meta=render_float_cache(scene,cache,start=start,end=end,fps=fps,epsilon=eps,near=near,signature=signature)
        native_output=destination/f'float_api_{signature[:16]}'
        python=experiment_cfg.get('methods',{}).get(native_name,{}).get('python')
        prediction,meta=run_float_native_baseline(native_name,cache,native_output,root=ROOT,cp=cp,cn=cn,
            epsilon=eps,phase_seed=phase_seed,phase_origin=phase_origin,python=ROOT/python if python else None)
        compute=float(meta['event_conversion_wall_s'])
        extra.update(rgb_input=frame_meta,baseline=meta,input_encoding='float32',
            native_process_wall_s=meta['process_wall_s'],
            pipeline_wall_s=frame_meta['generation_render_wall_s']+meta['process_wall_s'])
    elif method.startswith(("v2e_", "v2ce_", "esim_", "voltmeter_")):
        fps = float(method.split("_")[-1].removesuffix("hz"))
        frames_root = case_dir / "rgb_inputs" / f"{int(fps)}hz"
        frame_meta = render_gray_frames(scene, frames_root / "frames", start=start, end=end, fps=fps,
                                        near=near, cache_signature=signature)
        if method.startswith("v2e_"):
            sensor_settings = None
            if method.startswith("v2e_sensor_"):
                sensor_settings = {
                    "sigma_threshold": 0.03, "cutoff_hz": 300.0,
                    "leak_rate_hz": 0.01, "shot_noise_rate_hz": 0.001,
                    "refractory_period": 0.0005,
                }
            prediction, meta = run_v2e_baseline(
                frames_root / "frames", destination, fps=fps, width=width, height=height,
                start=start, end=end, cp=cp, cn=cn, root=ROOT, sensor_settings=sensor_settings,
            )
        elif method.startswith('v2ce_'):
            prediction,meta=run_v2ce_baseline(frames_root/'frames',destination,
                fps=fps,start=start,width=width,height=height,root=ROOT,
                settings=experiment_cfg['methods']['v2ce'])
            extra['calibration_parameter']='fixed pretrained model; nominal contrast not applied'
        elif method.startswith('voltmeter_'):
            prediction, meta = run_voltmeter_baseline(frames_root/'frames',frames_root/'timestamps.txt',destination,
                start=start,cp=cp,cn=cn,root=ROOT)
        else:
            prediction, meta = run_esim_baseline(
                frames_root / "frames", frames_root / "timestamps.txt", destination,
                start=start, cp=cp, cn=cn, root=ROOT, settings=experiment_cfg["methods"]["esim"],
            )
        compute = float(meta["event_conversion_wall_s"])
        extra.update({"rgb_input": frame_meta, "baseline": meta,
                      "pipeline_wall_s": float(frame_meta["generation_render_wall_s"]) + compute})
    else:
        raise ValueError(f"unknown M3ED method: {method}")
    from evroot.sensor.event_state import EventBatch
    take = (prediction.t >= score_start) & (prediction.t < end)
    prediction = EventBatch(**{k: getattr(prediction, k)[take] for k in ('x', 'y', 't', 'p')})
    start = score_start
    metrics = evaluate_real_events(prediction, reference, width=width, height=height,
                                   start=start, end=end, voxel_bins=10, time_surface_tau=0.03)
    result = {
        "status": "complete", "method": method, "contrast_positive": cp, "contrast_negative": cn,
        "config_signature": signature,
        "compute_wall_s": compute, "pipeline_wall_s": extra.get("pipeline_wall_s", compute),
        "end_to_end_wall_s": time.perf_counter() - started,
        "metrics": metrics, "score": _score(metrics),
        "sanity": _event_sanity(prediction, width=width, height=height, t_start=start, t_end=end,
            native_timestamp_resolution_s=extra.get('baseline',{}).get('native_timestamp_resolution_s'),
            native_timestamp_origin_s=extra.get('baseline',{}).get('native_timestamp_origin_s',start)),
        "events": _save_event_batch(destination / "events.npz", prediction, start=start, end=end), **extra,
    }
    (destination / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["calibrate", "evaluate", "all"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/configs/paper_r5/experiments_r5.yaml")
    parser.add_argument("--sequences", nargs="*")
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--windows", nargs="*", help="Explicit diagnostic subset; recorded in calibration signature")
    parser.add_argument('--duration-ms',type=float,help='Diagnostic prefix length; never replaces the complete-window protocol')
    parser.add_argument('--scene-checkpoint',type=Path,help='Diagnostic shared scene override; requires exactly one sequence and window')
    parser.add_argument('--raw-file',type=Path,help='Read a raw H5 from another location; requires exactly one sequence')
    parser.add_argument('--phase-seed',type=int,help='Separate unknown-initial-memory ablation; direct/float RGB only')
    parser.add_argument('--warmup-s',type=float,help='Separate shared warmup ablation; does not overwrite the configured protocol')
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.scene_checkpoint and (not args.sequences or len(args.sequences)!=1 or not args.windows or len(args.windows)!=1):
        raise ValueError('--scene-checkpoint requires exactly one --sequences and --windows selection')
    if args.raw_file and (not args.sequences or len(args.sequences)!=1):
        raise ValueError('--raw-file requires exactly one --sequences selection')
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("require 0 <= shard-index < shard-count")
    if args.stage in ("calibrate", "all") and args.shard_count != 1:
        raise ValueError("M3ED calibration must run unsharded; shard only --stage evaluate")
    config = yaml.safe_load(args.config.read_text())
    real = config["real_event_benchmark"]
    if args.warmup_s is not None:
        if not math.isfinite(args.warmup_s) or args.warmup_s<0:raise ValueError('Warmup must be nonnegative finite')
        real['warmup_s']=args.warmup_s
    if args.phase_seed is not None:
        if not 0<=args.phase_seed<2**31:raise ValueError('phase seed must be in [0,2^31)')
        real['initial_phase_seed']=args.phase_seed
    method_path = ROOT / config["method_config"]
    method_cfg = yaml.safe_load(method_path.read_text())
    from evroot.evaluation.provenance import configure_renderer
    configure_renderer(method_cfg)
    manifest_path = ROOT / real["manifest"]
    if not manifest_path.is_file() and not args.dry_run:
        raise FileNotFoundError("run python experiments/scripts/prepare_m3ed.py first")
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    else:
        dataset = config["datasets"]["m3ed"]
        manifest = {"sequences": []}
        for role, key in (("calibration", "calibration"), ("validation", "validation"), ("test", "test")):
            for sequence in dataset[key]:
                manifest["sequences"].append(
                    {"sequence": sequence, "role": role,
                     "windows": [{"id": f"w{i}"} for i in range(4)]}
                )
    rows = {row["sequence"]: row for row in manifest["sequences"]}
    if args.duration_ms is not None:
        if not 0 < args.duration_ms <= 50:raise ValueError('Diagnostic duration must be in (0,50] ms')
        for row in rows.values():
            for w in row['windows']:
                w['end_us']=min(w['end_us'],w['start_us']+int(round(args.duration_ms*1000)))
                w['end_s']=(w['end_us']-int(row['origin_us']))*1e-6
    native_width, native_height = int(real['resolution']['width']), int(real['resolution']['height'])
    roi = tuple(real['native_roi']) if real.get('native_roi') else None
    width, height = roi[2:] if roi else (native_width, native_height)
    if not roi and (native_width, native_height) != (1280, 720):
        raise ValueError('Real event benchmark requires native sensor generation; set native_roi for a smaller pilot')
    methods = args.methods or list(real["methods"])
    phase_seed=real.get('initial_phase_seed')
    if phase_seed is not None and (not isinstance(phase_seed,int) or not 0<=phase_seed<2**31):
        raise ValueError('phase seed must be an integer in [0,2^31)')
    if phase_seed is not None:
        allowed=lambda m:(m=='street_event_gs' or m.startswith('rgb_threshold_') or
            (real.get('native_float_input',False) and len(m.split('_'))==2 and m.startswith(('esim_','v2e_'))))
        if any(not allowed(m) for m in methods):
            raise ValueError('The shared phase protocol supports direct/RGB and float native ESIM/v2e; other generators require their own registered initialization protocol')
    reconstruction_root = ROOT / real["reconstruction_root"]
    output = ROOT / config["output_root"] / "m3ed"
    if args.duration_ms is not None:
        output=output/f'diagnostic_{args.duration_ms:g}ms'
    if args.warmup_s is not None:output=output/f'warmup_{args.warmup_s*1000:g}ms'
    if phase_seed is not None:output=output/f'phase_{phase_seed}'
    if args.scene_checkpoint:
        output=output/f'scene_{hashlib.sha256(str(args.scene_checkpoint).encode()).hexdigest()[:12]}'
    output.mkdir(parents=True, exist_ok=True)
    manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else json.dumps(manifest).encode()
    assets = [args.config, method_path, manifest_path]
    if any(method.startswith('v2ce_') for method in methods):
        assets.append(ROOT/config['methods']['v2ce']['weight'])
    if args.scene_checkpoint:assets.append(args.scene_checkpoint)
    for name in rows:
        for w in rows[name]['windows']:
            if not args.windows or w['id'] in args.windows:
                try:
                    assets.append(_scene_checkpoint(reconstruction_root,name,w['id'],real))
                except FileNotFoundError:
                    if not args.dry_run and (not args.sequences or name in args.sequences):raise
                trajectory=_shared_trajectory(name,w['id'],real)
                if not trajectory.is_dir() and not args.dry_run:
                    raise FileNotFoundError(f'Shared trajectory missing: {trajectory}')
                assets.extend(sorted(trajectory.glob('*')))
    code_and_assets = content_fingerprint(ROOT, [p for p in assets if p.is_file()])
    signature = hashlib.sha256((code_and_assets+json.dumps(dict(windows=args.windows,
        duration_ms=args.duration_ms,phase_seed=phase_seed,warmup_s=real.get('warmup_s',.1)))).encode()+manifest_bytes).hexdigest()
    calibration_file = output / "calibrated_thresholds.json"
    stages = ["calibrate", "evaluate"] if args.stage == "all" else [args.stage]
    failures = []
    for stage in stages:
        selected = args.sequences or [name for name, row in rows.items()
                                      if (row["role"] == "calibration") == (stage == "calibrate")]
        if stage=='calibrate' and any(rows[name]['role']!='calibration' for name in selected):
            raise ValueError('Threshold calibration may only use the registered calibration sequences')
        if stage == "evaluate" and not calibration_file.is_file() and not args.dry_run:
            raise FileNotFoundError("calibrated_thresholds.json missing; run --stage calibrate first")
        threshold_pairs = [(float(v), float(v)) for v in real["calibration_thresholds"]]
        if stage == "evaluate" and calibration_file.is_file():
            calibrated = json.loads(calibration_file.read_text())
            if calibrated.get("signature") != signature and not args.dry_run:
                raise RuntimeError("M3ED calibration signature does not match current config/manifest; recalibrate")
            threshold_pairs = None  # Each method gets its own calibration budget.
        elif stage == "evaluate" and args.dry_run:
            threshold_pairs = [(float("nan"), float("nan"))]
        plan = []
        for sequence in selected:
            if sequence not in rows:
                raise KeyError(f"sequence absent from prepared manifest: {sequence}")
            for window in rows[sequence]["windows"]:
                if args.windows and window['id'] not in args.windows:
                    continue
                for method in methods:
                    pairs = threshold_pairs if stage == 'calibrate' else [(
                        float(calibrated['methods'][method]['contrast_positive']),
                        float(calibrated['methods'][method]['contrast_negative']))] if not args.dry_run else [(float('nan'), float('nan'))]
                    for cp, cn in pairs:
                        # V2CE exposes a fixed pretrained model, not a contrast
                        # control. Do not pretend three identical repetitions
                        # constitute a parameter search.
                        if stage=='calibrate' and method.startswith('v2ce_') and (cp,cn)!=pairs[0]:
                            continue
                        plan.append((sequence, window, cp, cn, method))
        plan = [cell for i, cell in enumerate(plan) if i % args.shard_count == args.shard_index]
        print(json.dumps({"stage": stage, "cells": len(plan), "sequences": selected, "methods": methods,
                          "resolution": [width, height]}, indent=2))
        if args.dry_run:
            continue
        results = []
        active_sequence = None
        scene = None
        reference_cache = {}
        for sequence, window, cp, cn, method in plan:
            scene_key=(sequence,window['id'])
            if scene_key != active_sequence:
                checkpoint = args.scene_checkpoint or _scene_checkpoint(reconstruction_root,sequence,window['id'],real)
                trajectory = _shared_trajectory(sequence,window['id'],real)
                scene = StaticGsplatSceneAdapter.from_checkpoint(
                    checkpoint, trajectory, width=native_width, height=native_height,
                    sh_degree=int(method_cfg["appearance"]["sh_degree"])
                )
                if roi:
                    scene = scene.crop_camera(*roi)
                active_sequence = scene_key
            start, end = float(window["start_s"]), float(window["end_s"])
            reference_key = (sequence, window["id"])
            if reference_key not in reference_cache:
                cache = ROOT/'data/processed/m3ed'/sequence/'reference_events'
                cache.mkdir(exist_ok=True, parents=True)
                ref_tag = hashlib.sha256(json.dumps(dict(window=window, roi=roi,
                    native=[native_width,native_height], origin=rows[sequence]['origin_us'],
                    reader=hashlib.sha256((ROOT/'evroot/io/m3ed.py').read_bytes()).hexdigest()), sort_keys=True).encode()).hexdigest()[:20]
                ref_path = cache/f'{ref_tag}.npz'
                from experiments.scripts.validate_inference import load_events, save_events
                if ref_path.is_file():
                    reference_cache[reference_key] = load_events(ref_path)
                else:
                    reference_cache[reference_key] = read_events(
                        args.raw_file or ROOT / 'data/raw/m3ed'/sequence/f'{sequence}_data.h5',
                        int(window['start_us']), int(window['end_us']),
                        origin_us=int(rows[sequence]['origin_us']), roi=roi)
                    save_events(ref_path, reference_cache[reference_key])
            ref = reference_cache[reference_key]
            tag = f"cp{cp:.3f}_cn{cn:.3f}" if stage == "calibrate" else "fixed_threshold"
            case = output / stage / sequence / window["id"] / tag
            result_path = case / method / "metrics.json"
            if args.resume and result_path.is_file():
                prior = json.loads(result_path.read_text())
                result = prior if prior.get("config_signature") == signature else None
            else:
                result = None
            if result is None:
                try:
                    result = _run_method(method, scene, ref, case, start=start, end=end, width=width, height=height,
                                         cp=cp, cn=cn, method_cfg=method_cfg, experiment_cfg=config, signature=signature)
                except Exception as exception:  # noqa: BLE001
                    result = {"status": "failed", "method": method, "error": repr(exception),
                              "traceback": traceback.format_exc(), "contrast_positive": cp, "contrast_negative": cn}
                    result_path.parent.mkdir(parents=True, exist_ok=True)
                    result_path.write_text(json.dumps(result, indent=2) + "\n")
                    failures.append(f"{sequence}/{window['id']}/{method}: {exception}")
            results.append({"sequence": sequence, "window": window["id"], **result})
        if stage == "calibrate" and args.shard_count == 1:
            if code_and_assets!=content_fingerprint(ROOT,[p for p in assets if p.is_file()]):
                raise RuntimeError('Source or assets changed during calibration; freeze edits and recalibrate')
            grouped = {}
            for row in results:
                if row.get("status") == "complete":
                    key = (row['method'], row["contrast_positive"], row["contrast_negative"])
                    grouped.setdefault(key, []).append(float(row["score"]))
            if not grouped:
                raise RuntimeError("no successful M3ED calibration cells")
            selected_thresholds = {}
            expected = sum(len([w for w in rows[s]['windows'] if not args.windows or w['id'] in args.windows]) for s in selected)
            for method in methods:
                eligible = {k: v for k,v in grouped.items() if k[0] == method and len(v) == expected}
                if not eligible:
                    raise RuntimeError(f'No complete calibration grid point for {method}; do not evaluate test data')
                best, scores = max(eligible.items(), key=lambda item: sum(item[1])/len(item[1]))
                selected_thresholds[method] = dict(contrast_positive=best[1], contrast_negative=best[2],
                    mean_score=sum(scores)/len(scores),parameter_applied=not method.startswith('v2ce_'))
            calibration_file.write_text(json.dumps({'methods': selected_thresholds,
                                                     "selection": "calibration sequences only; equal grid for tunable contrast; V2CE frozen", "signature": signature},
                                                    indent=2) + "\n")
        if code_and_assets!=content_fingerprint(ROOT,[p for p in assets if p.is_file()]):
            raise RuntimeError('Source, runtime binary or assets changed during M3ED execution; results are not certified')
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
