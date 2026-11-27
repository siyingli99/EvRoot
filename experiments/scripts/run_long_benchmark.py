#!/usr/bin/env python3
"""Run restartable complete-scene PandaSet scale experiments."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.scripts.render_event_videos import _build_complete_supported_scene  # noqa: E402
from experiments.scripts.event_time_scale import run_event_time_scale  # noqa: E402


def _git_dirty() -> bool:
    import subprocess

    try:
        return bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=ROOT,
                text=True,
            ).strip()
        )
    except Exception:  # noqa: BLE001
        return True


def _git_head() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _scene_config(base: Dict[str, Any], experiments: Dict[str, Any], dataset_name: str, scene_id: str) -> Dict[str, Any]:
    config = copy.deepcopy(base)
    dataset = experiments["datasets"][dataset_name]
    config["scene"]["checkpoint"] = dataset["checkpoint_pattern"].format(scene=scene_id)
    config["scene"]["scene_config"] = f"data/checkpoints/{dataset_name}/{scene_id}/config.yaml"
    config["scene"]["motion_bundle"] = dataset["trajectory_pattern"].format(scene=scene_id)
    return config


def _motion_mode(scene, mode: str, start: float):
    if mode == "actor_only":
        return scene.with_counterfactual(freeze_camera_at=start, freeze_actors_at=None)
    if mode == "ego_only":
        return scene.with_counterfactual(freeze_camera_at=None, freeze_actors_at=start)
    if mode == "ego_actor":
        return scene
    raise ValueError(f"unknown mode {mode!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/configs/paper_r5/experiments_r5.yaml")
    parser.add_argument("--dataset", choices=["pandaset", "nuscenes"], default="pandaset")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--modes", nargs="*", default=None)
    parser.add_argument("--durations", nargs="*", type=float, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("require 0 <= shard-index < shard-count")
    experiments = yaml.safe_load(args.config.read_text())
    method_path = ROOT / experiments["method_config"]
    method = yaml.safe_load(method_path.read_text())
    from evroot.evaluation.provenance import configure_renderer
    configure_renderer(method)
    git_commit = _git_head()
    scale = experiments["scale"]
    default_scenes = scale["scenes"] if args.dataset == "pandaset" else scale["nuscenes_scenes"]
    scenes = [str(value).zfill(3) for value in (args.scenes or default_scenes)]
    from evroot.evaluation.provenance import content_fingerprint
    dataset=experiments['datasets'][args.dataset]
    assets=[ROOT/dataset['checkpoint_pattern'].format(scene=s) for s in scenes]
    for s in scenes:
        assets.extend(p for p in (ROOT/dataset['trajectory_pattern'].format(scene=s)).rglob('*')
            if p.is_file() and '.ipynb_checkpoints' not in p.parts)
    config_signature=hashlib.sha256((content_fingerprint(ROOT,[args.config,method_path]+[p for p in assets if p.is_file()])
        +git_commit).encode()).hexdigest()
    modes = args.modes or scale["modes"]
    durations = args.durations or scale["durations"]
    cells = [
        {"dataset": args.dataset, "scene": scene, "mode": mode, "duration": float(duration)}
        for scene in scenes for mode in modes for duration in durations
    ]
    cells = [cell for index, cell in enumerate(cells) if index % args.shard_count == args.shard_index]
    output = args.out or ROOT / experiments["output_root"] / "scale"
    output.mkdir(parents=True, exist_ok=True)
    plan = {
        "protocol_version": experiments["protocol_version"],
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "cells": cells,
        "scope": "all Background and all RigidNodes Gaussians",
        "git_commit": git_commit,
        "config_signature": config_signature,
    }
    (output / f"plan_shard_{args.shard_index:03d}.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return 0
    if _git_dirty() and not args.allow_dirty:
        raise RuntimeError(
            "formal scale benchmark requires a clean Git worktree; commit changes or pass --allow-dirty for a non-formal run"
        )

    from evroot.adapters.motion_bundle import MotionBundle
    from evroot.renderer.backend_registry import render_backend_key

    resolution = scale["resolution"]
    width, height = int(resolution["width"]), int(resolution["height"])
    backend = render_backend_key(method["renderer_backend"]["name"])
    event_time = dict(method["event_time"])
    event = method["event_camera"]
    event_time["contrast_positive"] = float(event["contrast_positive"])
    event_time["contrast_negative"] = float(event["contrast_negative"])
    failures = 0
    rows: List[Dict[str, Any]] = []
    for index, cell in enumerate(cells):
        scene_id, mode, duration = cell["scene"], cell["mode"], cell["duration"]
        config = _scene_config(method, experiments, args.dataset, scene_id)
        bundle = MotionBundle.load(ROOT / config["scene"]["motion_bundle"])
        # Actor transforms and camera poses must share the temporal grid used
        # by the checkpoint.  nuScenes release checkpoints contain both native
        # 2 Hz and interpolated 10 Hz scenes.
        config["scene"]["frame_dt"] = float(bundle.frame_dt)
        start = float(bundle.times[0]) + 0.02
        available = float(bundle.times[-1]) - start
        if duration > available + 1e-12:
            raise ValueError(f"{scene_id}: duration {duration} exceeds available {available}")
        label = f"{args.dataset}_{scene_id}/{mode}/{duration:g}s_{width}x{height}"
        case_dir = output / label
        result_path = case_dir / "result.json"
        if args.resume and result_path.is_file():
            prior = json.loads(result_path.read_text())
            if prior.get("status") == "complete" and prior.get("config_signature") == config_signature:
                prior["resumed"] = True
                rows.append(prior)
                print(f"[scale] resume {label}", flush=True)
                continue
        case_dir.mkdir(parents=True, exist_ok=True)
        print(f"[scale] {index + 1}/{len(cells)} {label}", flush=True)
        started = time.perf_counter()
        try:
            def factory(t0: float, span: float):
                full = _build_complete_supported_scene(
                    config, width=width, height=height, start=t0, duration=span
                )
                return _motion_mode(full, mode, t0)

            scene = factory(start, duration)
            if scale.get('conservative_background_support',False):
                from evroot.adapters.supported_scene import with_supported_background
                scene=with_supported_background(scene,start,start+duration,
                    float(method['scene'].get('near_plane',.1)))
            metrics = run_event_time_scale(
                scene,
                case_dir,
                width=width,
                height=height,
                start=start,
                duration=duration,
                chunk=min(float(scale["chunk"]), duration),
                config=event_time,
                backend=backend,
                near=float(method["scene"].get("near_plane", 0.1)),
                eps=float(event["luminance_epsilon"]),
                checkpoint=config["scene"]["checkpoint"],
                scene_name=f"{args.dataset}_{scene_id}_{mode}",
                resume=args.resume,
                mean_q_max=float(method["pass_rules"]["mean_Q_max"]),
                p95_q_max=float(method["pass_rules"]["p95_Q_max"]),
            )
            row = {
                **cell,
                "label": label,
                "config_signature": config_signature,
                "status": "complete",
                "resolution": resolution,
                "scene_scope": "complete_supported_scene",
                "nodes_included": ["Background", "RigidNodes"],
                "nodes_not_supported": ["DeformableNodes", "SMPLNodes", "Sky", "Affine"],
                "quality_claim": "sanity_and_stability_only_no_dense_oracle",
                "end_to_end_wall_s": time.perf_counter() - started,
                **metrics,
                'support':getattr(scene,'support_metadata',None),
            }
        except Exception as exception:  # noqa: BLE001
            failures += 1
            row = {
                **cell,
                "label": label,
                "config_signature": config_signature,
                "status": "failed",
                "error": repr(exception),
                "traceback": traceback.format_exc(),
                "end_to_end_wall_s": time.perf_counter() - started,
            }
        result_path.write_text(json.dumps(row, indent=2, allow_nan=True) + "\n")
        rows.append(row)
        (output / f"progress_shard_{args.shard_index:03d}.json").write_text(
            json.dumps({"plan": plan, "results": rows, "failures": failures}, indent=2) + "\n"
        )
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
