#!/usr/bin/env python3
"""Run production EvRoot inference on PandaSet or a static gsplat scene."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evroot.inference import run_event_time_inference


def pandaset_scene(args):
    from evroot.adapters.gaussian_subset import GaussianSubset
    from evroot.adapters.gaussian_uid import GaussianUID
    from evroot.adapters.pandaset_scene import PandasetSceneAdapter

    checkpoint = args.asset_root / f"data/checkpoints/pandaset/{args.scene}/model.pth"
    trajectory = args.asset_root / f"data/trajectories/pandaset/{args.scene}"
    subset_root = args.asset_root / f"data/subsets/pandaset/{args.scene}/benchmark"
    scene = PandasetSceneAdapter.from_checkpoint(
        checkpoint,
        width=args.width,
        height=args.height,
        device="cpu",
        frame_dt=.1,
        actors_enabled=True,
        start_time=args.start,
        duration=args.duration,
        motion_bundle_path=trajectory,
        sh_degree=3,
        appearance_mode="full_sh",
    )
    if args.scope == "checkpoint_full":
        point_ids = scene.bank.rigid_point_ids
        if point_ids is None:
            raise ValueError("checkpoint has no RigidNodes point ids")
        ids=point_ids.view(-1).tolist()
        scene.selected_actor_ids=None
        subset = GaussianSubset(
            [GaussianUID("actor",str(int(actor_id)),int(i)) for i,actor_id in enumerate(ids)],
            {
                "role": "checkpoint_full",
                "include_all_background": True,
                "selected_actor_id": None,
                "selection_policy": "all Background and RigidNodes Gaussians",
            },
        )
    else:
        subset=GaussianSubset.load(subset_root/'actor')
        actor=subset.metadata.get('selected_actor_id')
        if actor is None:raise ValueError('PandaSet benchmark subset has no selected_actor_id')
        scene.selected_actor_ids=[int(actor)]
    if args.mode == "actor_only":
        subset = GaussianSubset([u for u in subset.uids if u.node_type == "actor"],
            dict(subset.metadata,include_all_background=False))
        return scene.with_subset(subset).with_counterfactual(freeze_camera_at=args.start)
    if args.mode == "ego_only":
        return scene.with_subset(subset).with_counterfactual(freeze_actors_at=args.start)
    if args.mode == "ego_actor":
        return scene.with_subset(subset)
    raise ValueError(f"unknown PandaSet mode {args.mode!r}")


def static_scene(args):
    from evroot.adapters.static_gsplat_scene import StaticGsplatSceneAdapter

    if args.checkpoint is None or args.motion_bundle is None:
        raise ValueError("static_gsplat requires --checkpoint and --motion-bundle")
    width,height=args.width,args.height
    if args.native_roi:
        from evroot.adapters.motion_bundle import MotionBundle
        bundle=MotionBundle.load(args.motion_bundle)
        width,height=bundle.source_width,bundle.source_height
    scene=StaticGsplatSceneAdapter.from_checkpoint(
        args.checkpoint,
        args.motion_bundle,
        width=width,
        height=height,
        sh_degree=3,
    )
    if args.native_roi:
        scene=scene.crop_camera(*args.native_roi)
        args.width,args.height=args.native_roi[2:]
    return scene


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("pandaset", "static_gsplat"), required=True)
    parser.add_argument("--asset-root", type=Path, default=ROOT)
    parser.add_argument("--scene", default="095")
    parser.add_argument("--mode", choices=("actor_only", "ego_only", "ego_actor"), default="ego_actor")
    parser.add_argument("--scope", choices=("gate_subset", "checkpoint_full"), default="checkpoint_full")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--motion-bundle", type=Path)
    parser.add_argument('--native-roi',type=int,nargs=4,metavar=('X','Y','W','H'),
        help='static_gsplat only: crop native sensor pixels without resizing')
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--width", type=int, default=346)
    parser.add_argument("--height", type=int, default=260)
    parser.add_argument("--chunk-duration", type=float, default=.1)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/inference.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="reject an existing output directory instead of resuming validated chunks",
    )
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    from evroot.evaluation.provenance import configure_renderer
    configure_renderer({'renderer_backend':settings['renderer']})
    if args.native_roi and args.dataset!='static_gsplat':
        raise ValueError('--native-roi is supported for static_gsplat scenes')
    scene = pandaset_scene(args) if args.dataset == "pandaset" else static_scene(args)
    checkpoint_id = (
        str(args.asset_root/f"data/checkpoints/pandaset/{args.scene}/model.pth")
        if args.dataset == "pandaset"
        else str(args.checkpoint)
    )
    result = run_event_time_inference(
        scene,
        args.output,
        start_time=args.start,
        end_time=args.start + args.duration,
        width=args.width,
        height=args.height,
        chunk_duration=args.chunk_duration,
        event_time=settings["event_time"],
        near_plane=settings["renderer"]["near_plane"],
        luminance_epsilon=settings["renderer"]["luminance_epsilon"],
        checkpoint=checkpoint_id,
        scene_name=f"{args.dataset}_{args.scene}",
        compile_projection=bool(settings["renderer"]["compile_projection"]),
        resume=not args.no_resume,
    )
    print(yaml.safe_dump({k: result[k] for k in ("status", "event_count", "runtime_seconds", "peak_gpu_memory_bytes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
